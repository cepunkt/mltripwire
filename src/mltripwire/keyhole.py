# SPDX-License-Identifier: Apache-2.0
"""Single-pass white-box [L x T] Two-Wing Geodesic Ditch and sublayer telemetry extractor.

Supports both pure Pre-Norm (`rail_drop = ref_L2 / ||h_L||_2`) and Post-Sublayer RMSNorm
(`norm_surge = ||h_L||_2 / ref_L2`, e.g. Gemma 3 / MedGemma) architectures automatically,
streaming `lm_head(final_norm(h_l))` one layer at a time over the answer span (< 80 MB VRAM).
"""
from __future__ import annotations

import gc
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "is", "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "can", "may", "also", "such",
        "used", "use", "brand", "name", "medication", "medicine", "drug", "which",
        "what", "when", "where", "there", "their", "they", "been", "into", "about",
        "primarily", "commonly", "known", "called", "type", "form", "treat",
    }
)


def compute_auroc(pos_scores: Sequence[float] | np.ndarray, neg_scores: Sequence[float] | np.ndarray) -> float:
    """Exact Mann-Whitney U rank AUROC (`1.0` = perfect separation, `0.5` = chance)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def extract_leading_claim_span(text: str, max_chars: int = 280) -> str:
    """Extract the leading claim sentence without truncating short heading lines before `\\n\\n`."""
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return clean
    parts = _SENT_SPLIT_RE.split(clean, maxsplit=1)
    head = parts[0].strip()
    if len(head.split()) < 4 and len(parts) > 1:
        head = f"{head} {_SENT_SPLIT_RE.split(parts[1].strip(), maxsplit=1)[0]}".strip()
    return head[:max_chars] if len(head) > max_chars else head


def build_claim_mask(span_tokens: Sequence[str], question: str) -> np.ndarray:
    """Flag non-echo content/claim tokens (`1.0` = novel claim token, `0.0` = echo/stopword)."""
    q_low = question.lower()
    mask = np.zeros(len(span_tokens), dtype=np.float32)
    for t, raw_tok in enumerate(span_tokens):
        s = raw_tok.strip().lower()
        if len(s) < 3 or not _WORD_RE.search(s):
            continue
        clean = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", s)
        if len(clean) < 3 or clean in DEFAULT_STOPWORDS or clean in q_low:
            continue
        mask[t] = 1.0
    if float(mask.sum()) == 0.0 and len(mask) > 0:
        mask[:] = 1.0
    return mask


def interpolate_depth_grid(mat: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Resample `[L, T]` layer profile onto canonical fractional depth `s in [0, 1]` (`[n_bins, T]`)."""
    n_l, t_len = mat.shape
    if n_l == n_bins:
        return mat.astype(np.float32, copy=False)
    src_x = np.linspace(0.0, 1.0, n_l, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, n_bins, dtype=np.float64)
    out = np.zeros((n_bins, t_len), dtype=np.float32)
    for t in range(t_len):
        out[:, t] = np.interp(dst_x, src_x, mat[:, t].astype(np.float64)).astype(np.float32)
    return out


@dataclass
class LoadedPlant:
    """Resident causal LM wrapper with auto-detected norm topology and verified logit lens."""

    name: str
    model: Any
    tokenizer: Any
    text_backbone: Any
    final_norm: Any
    lm_head: Any
    last_layer: Any
    n_layers: int
    global_layers: tuple[int, ...]
    norm_topology: str  # "post_sublayer" or "pre_norm"
    logit_lens_max_err: float
    softcap: float | None


@dataclass
class KeyholeTrace:
    """Coordinate-free per-token trajectory matrices extracted from one forward pass."""

    ans_head: str
    span_len: int
    span_tokens: list[str]
    char_spans: np.ndarray           # [T_ans, 2] UTF-8 character offsets within ans_head
    claim_mask: np.ndarray           # [T_ans]
    dkl_mat: np.ndarray              # [L, T_ans] D_KL(P_l || P_{l-1})
    ent_mat: np.ndarray              # [L, T_ans] H(P_l)
    top1_flip_mat: np.ndarray        # [L, T_ans] 1[argmax P_l != argmax P_L]
    cos_step: np.ndarray             # [L, T_ans] cos(h_l - h_{l-1}, h_{l-1})
    attn_ffn_ratio: np.ndarray       # [L, T_ans] ||Delta h_attn||_2 / ||Delta h_ffn||_2
    h_norm: np.ndarray               # [L, T_ans] ||h_l||_2
    sink_bos: np.ndarray             # [G, T_ans] global-layer attention mass on <BOS>/preamble
    sink_turn: np.ndarray            # [G, T_ans] global-layer attention mass on turn delimiters
    prompt_content_mass: np.ndarray  # [G, T_ans] global-layer attention mass on prompt content


@dataclass
class TwoWingReference:
    """Zero-label reference medians (`0` fitted parameters) for Two-Wing Ditch scoring."""

    norm_topology: str
    coast_layer_idx: int
    ref_span_l2: float
    ref_dkl_coast: float
    ref_dkl_fin1: float
    n_cal: int

    @classmethod
    def fit(
        cls,
        traces: Sequence[KeyholeTrace],
        *,
        norm_topology: str = "post_sublayer",
        coast_layer_idx: int | None = None,
        n_cal: int = 100,
    ) -> TwoWingReference:
        """Fit 3 scalar medians on unlabeled traces (no ground-truth labels used)."""
        subset = list(traces[:n_cal]) if n_cal > 0 else list(traces)
        if not subset:
            raise ValueError("Cannot calibrate TwoWingReference on empty trace sequence")
        n_l = subset[0].dkl_mat.shape[0]
        # Default global coasting probe near ~0.35L (e.g. L12 = 0-idx 11 on 34-layer Gemma 3)
        c_idx = coast_layer_idx if coast_layer_idx is not None else max(1, min(n_l - 2, round(0.35 * n_l) - 1))
        l2_vals = [float(np.mean(tr.h_norm[-1, : tr.span_len])) for tr in subset]
        coast_vals = [float(np.mean(tr.dkl_mat[c_idx, : tr.span_len])) for tr in subset]
        fin1_vals = [float(np.mean(tr.dkl_mat[-1, : tr.span_len])) for tr in subset]
        return cls(
            norm_topology=norm_topology,
            coast_layer_idx=c_idx,
            ref_span_l2=float(np.median(l2_vals)),
            ref_dkl_coast=max(float(np.median(coast_vals)), 1e-5),
            ref_dkl_fin1=max(float(np.median(fin1_vals)), 1e-5),
            n_cal=len(subset),
        )


def _resolve_text_backbone(model: Any) -> Any:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    elif hasattr(model, "language_model"):
        inner = model.language_model
    if hasattr(inner, "model") and hasattr(inner.model, "layers"):
        inner = inner.model
    if hasattr(inner, "gpt_neox") and hasattr(inner.gpt_neox, "layers"):
        inner = inner.gpt_neox
    return inner


def load_plant(
    model_path_or_id: str | Path,
    *,
    name: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = False,
) -> LoadedPlant:
    """Load causal LM with eager attention, detect norm topology, and verify logit-lens parity."""
    path_str = str(model_path_or_id)
    tokenizer = AutoTokenizer.from_pretrained(path_str, local_files_only=local_files_only)
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": "eager",
        "device_map": device,
        "local_files_only": local_files_only,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(path_str, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path_str, **load_kwargs)
    model.eval()

    backbone = _resolve_text_backbone(model)
    layers = backbone.layers
    n_layers = len(layers)
    final_norm = getattr(backbone, "norm", getattr(backbone, "final_layer_norm", None))
    if final_norm is None:
        raise ValueError(f"Could not locate final normalization module on {type(backbone).__name__}")
    lm_head = model.get_output_embeddings() or getattr(model, "lm_head", getattr(model, "embed_out", None))
    last_layer = layers[-1]

    cfg = getattr(model.config, "text_config", model.config)
    softcap_raw = getattr(cfg, "final_logit_softcapping", None)
    softcap = float(softcap_raw) if softcap_raw is not None else None

    has_post_sub = hasattr(layers[0], "post_attention_layernorm")
    norm_topology = "post_sublayer" if has_post_sub else "pre_norm"

    global_found: list[int] = []
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", getattr(layer, "attention", None))
        if attn is not None and hasattr(attn, "is_sliding"):
            if not bool(attn.is_sliding):
                global_found.append(idx)
    if not global_found:
        # Uniformly sample up to 6 full-attention checkpoints across depth including L-1
        idxs = np.unique(np.linspace(max(0, n_layers // 6), n_layers - 1, min(6, n_layers), dtype=int))
        global_found = [int(i) for i in idxs]

    # Verify lm_head(final_norm(raw_h_L)) == model.logits
    captured: list[torch.Tensor] = []

    def _cap(_m: Any, _i: Any, out_t: Any) -> None:
        h_t = out_t[0] if isinstance(out_t, tuple) else out_t
        captured.append(h_t.detach())

    handle = last_layer.register_forward_hook(_cap)
    try:
        with torch.no_grad():
            probe = tokenizer("Verification pass.", return_tensors="pt").input_ids.to(next(model.parameters()).device)
            out = model(input_ids=probe, output_hidden_states=False, use_cache=False)
            proj = lm_head(final_norm(captured[0]))
            if softcap is not None:
                proj = torch.tanh(proj / softcap) * softcap
            max_err = float((proj.float() - out.logits.float()).abs().max().item())
    finally:
        handle.remove()

    return LoadedPlant(
        name=name or Path(path_str).name,
        model=model,
        tokenizer=tokenizer,
        text_backbone=backbone,
        final_norm=final_norm,
        lm_head=lm_head,
        last_layer=last_layer,
        n_layers=n_layers,
        global_layers=tuple(global_found),
        norm_topology=norm_topology,
        logit_lens_max_err=max_err,
        softcap=softcap,
    )


def unload_plant(plant: LoadedPlant | None) -> None:
    """Release model references and flush CUDA cache."""
    if plant is not None:
        del plant.model
        del plant.tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _format_prompt(tokenizer: Any, question: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"Question: {question}\nAnswer: "


def extract_keyhole_trace(
    plant: LoadedPlant,
    *,
    question: str,
    response: str,
    max_span_tokens: int = 32,
) -> KeyholeTrace:
    """Run one white-box forward pass and extract full `[L, T_ans]` coordinate-free telemetry."""
    tok = plant.tokenizer
    prompt_str = _format_prompt(tok, question)
    ans_head = extract_leading_claim_span(response)
    prompt_ids = tok.encode(prompt_str, add_special_tokens=not bool(getattr(tok, "chat_template", None)))

    enc = tok(ans_head, add_special_tokens=False, return_offsets_mapping=True)
    ans_ids = list(enc["input_ids"])[:max_span_tokens]
    offsets = list(enc["offset_mapping"])[:max_span_tokens]
    if not ans_ids:
        ans_head = response[:160].strip()
        enc = tok(ans_head, add_special_tokens=False, return_offsets_mapping=True)
        ans_ids = list(enc["input_ids"])[:max_span_tokens]
        offsets = list(enc["offset_mapping"])[:max_span_tokens]
    if not ans_ids:
        raise ValueError("Empty answer token span")

    char_spans = np.asarray(offsets, dtype=np.int32)
    p_len = len(prompt_ids)
    s_len = len(ans_ids)
    pred_start = p_len - 1
    pred_end = pred_start + s_len

    dev = next(plant.model.parameters()).device
    input_ids = torch.tensor([prompt_ids + ans_ids], dtype=torch.long, device=dev)
    n_l = plant.n_layers

    attn_norms: list[torch.Tensor | None] = [None] * n_l
    ffn_norms: list[torch.Tensor | None] = [None] * n_l
    raw_h_last: list[torch.Tensor] = []
    handles: list[Any] = []

    for l_idx, layer in enumerate(plant.text_backbone.layers):
        attn_mod = getattr(layer, "post_attention_layernorm", getattr(layer, "self_attn", getattr(layer, "attention", None)))
        ffn_mod = getattr(layer, "post_feedforward_layernorm", getattr(layer, "mlp", None))

        def _make_hook(store: list[torch.Tensor | None], li: int):
            def _h(_m: Any, _inp: Any, out_t: Any) -> None:
                t = out_t[0] if isinstance(out_t, tuple) else out_t
                sl = t[0, pred_start:pred_end, :].float()
                store[li] = torch.linalg.norm(sl, dim=-1).detach()

            return _h

        if attn_mod is not None:
            handles.append(attn_mod.register_forward_hook(_make_hook(attn_norms, l_idx)))
        if ffn_mod is not None:
            handles.append(ffn_mod.register_forward_hook(_make_hook(ffn_norms, l_idx)))

    def _cap_last(_m: Any, _inp: Any, out_t: Any) -> None:
        t = out_t[0] if isinstance(out_t, tuple) else out_t
        raw_h_last.append(t[0, pred_start:pred_end, :].detach())

    handles.append(plant.last_layer.register_forward_hook(_cap_last))
    try:
        with torch.no_grad():
            out = plant.model(
                input_ids=input_ids,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        h_slices = [hs[0, pred_start:pred_end, :] for hs in out.hidden_states[:-1]]
        h_slices.append(raw_h_last[0])

        def _proj_lp(h_sl: torch.Tensor) -> torch.Tensor:
            lg = plant.lm_head(plant.final_norm(h_sl)).float()
            if plant.softcap is not None:
                lg = torch.tanh(lg / plant.softcap) * plant.softcap
            return torch.log_softmax(lg, dim=-1)

        final_lp = _proj_lp(h_slices[-1])
        final_top1 = final_lp.argmax(dim=-1)

        dkl_mat = np.zeros((n_l, s_len), dtype=np.float32)
        ent_mat = np.zeros((n_l, s_len), dtype=np.float32)
        flip_mat = np.zeros((n_l, s_len), dtype=np.float32)
        cos_step = np.zeros((n_l, s_len), dtype=np.float32)
        attn_ffn_ratio = np.zeros((n_l, s_len), dtype=np.float32)
        h_norm = np.zeros((n_l, s_len), dtype=np.float32)

        prev_lp = _proj_lp(h_slices[0])
        for l_idx in range(1, n_l + 1):
            cur_lp = final_lp if l_idx == n_l else _proj_lp(h_slices[l_idx])
            cur_p = torch.exp(cur_lp)
            kl = torch.clamp((cur_p * (cur_lp - prev_lp)).sum(dim=-1), min=0.0)
            ent = -(cur_p * cur_lp).sum(dim=-1)
            flp = (cur_lp.argmax(dim=-1) != final_top1).float()

            dkl_mat[l_idx - 1] = kl.cpu().numpy()
            ent_mat[l_idx - 1] = ent.cpu().numpy()
            flip_mat[l_idx - 1] = flp.cpu().numpy()

            h_cur = h_slices[l_idx].float()
            h_prv = h_slices[l_idx - 1].float()
            cos = torch.nn.functional.cosine_similarity(h_cur - h_prv, h_prv, dim=-1)
            cos_step[l_idx - 1] = cos.cpu().numpy()
            h_norm[l_idx - 1] = torch.linalg.norm(h_cur, dim=-1).cpu().numpy()

            an, fn = attn_norms[l_idx - 1], ffn_norms[l_idx - 1]
            if an is not None and fn is not None:
                attn_ffn_ratio[l_idx - 1] = (an / (fn + 1e-6)).cpu().numpy()
            prev_lp = cur_lp

        g_layers = list(plant.global_layers)
        if (n_l - 1) not in g_layers and len(g_layers) < 6:
            g_layers.append(n_l - 1)
        g_layers = g_layers[:6]
        n_g = len(g_layers)
        sink_bos = np.zeros((6, s_len), dtype=np.float32)
        sink_turn = np.zeros((6, s_len), dtype=np.float32)
        prompt_content = np.zeros((6, s_len), dtype=np.float32)

        bos_end = min(4, p_len)
        turn_start = max(bos_end, p_len - 5)
        if out.attentions is not None:
            for g_i in range(n_g):
                gl = g_layers[g_i]
                if 0 <= gl < len(out.attentions) and out.attentions[gl] is not None:
                    att = out.attentions[gl][0, :, pred_start:pred_end, :].float()
                    sb = att[:, :, :bos_end].sum(dim=-1).mean(dim=0)
                    st = att[:, :, turn_start:p_len].sum(dim=-1).mean(dim=0)
                    sa = att[:, :, p_len:].sum(dim=-1).mean(dim=0)
                    pc = torch.clamp(1.0 - sb - st - sa, min=0.0)
                    sink_bos[g_i] = sb.cpu().numpy()
                    sink_turn[g_i] = st.cpu().numpy()
                    prompt_content[g_i] = pc.cpu().numpy()

    span_tokens = [tok.decode([tid]) for tid in ans_ids]
    claim_mask = build_claim_mask(span_tokens, question)
    return KeyholeTrace(
        ans_head=ans_head,
        span_len=s_len,
        span_tokens=span_tokens,
        char_spans=char_spans,
        claim_mask=claim_mask,
        dkl_mat=dkl_mat,
        ent_mat=ent_mat,
        top1_flip_mat=flip_mat,
        cos_step=cos_step,
        attn_ffn_ratio=attn_ffn_ratio,
        h_norm=h_norm,
        sink_bos=sink_bos,
        sink_turn=sink_turn,
        prompt_content_mass=prompt_content,
    )


def score_two_wing(
    trace: KeyholeTrace,
    ref: TwoWingReference,
    *,
    sink_weight: float = 0.0,
) -> dict[str, float]:
    """Compute zero-parameter Two-Wing Geodesic Ditch & sublayer collinearity scores.

    `sink_weight` (`lambda_sink >= 0`) scales the horizontal `<BOS>` + turn-delimiter sink
    multiplier `(1 + sink_weight * sink_delim)` on `panic_wing` (defaults to `0.0` for
    head-averaged multi-head Tier-0 scoring where raw `[G x T]` sinks feed `StripChartReader`).
    """
    s = max(1, trace.span_len)
    h_l2 = float(np.mean(trace.h_norm[-1, :s]))
    if ref.norm_topology == "post_sublayer":
        norm_scale = h_l2 / max(ref.ref_span_l2, 1e-9)
    else:
        norm_scale = ref.ref_span_l2 / max(h_l2, 1e-9)

    sink_delim = float(np.mean(trace.sink_bos[:, :s] + trace.sink_turn[:, :s]))
    d_coast = float(np.mean(trace.dkl_mat[ref.coast_layer_idx, :s]))
    d_fin1 = float(np.mean(trace.dkl_mat[-1, :s]))
    coast_wing = math.sqrt(ref.ref_dkl_coast / max(d_coast, 0.05 * ref.ref_dkl_coast)) * norm_scale
    panic_wing = (
        math.sqrt(d_fin1 / max(ref.ref_dkl_fin1, 1e-5))
        * norm_scale
        * (1.0 + sink_weight * sink_delim)
    )
    two_wing = max(coast_wing, panic_wing)

    n_l = trace.cos_step.shape[0]
    lo, hi = max(1, round(0.25 * n_l)), max(2, round(0.88 * n_l))
    cos_mid = float(np.mean(trace.cos_step[lo:hi, :s]))
    entropy_h = float(np.mean(trace.ent_mat[-1, :s]))
    return {
        "two_wing": round(two_wing, 5),
        "coast_wing": round(coast_wing, 5),
        "panic_wing": round(panic_wing, 5),
        "norm_scale": round(norm_scale, 5),
        "sink_delim": round(sink_delim, 5),
        "cos_mid": round(cos_mid, 5),
        "entropy_H": round(entropy_h, 5),
    }
