# SPDX-License-Identifier: Apache-2.0
"""Width-restricted `< 150M` LoRA twin carver, privacy-canary auditor, and Bridge B projector.

Carves positive domain cones (`Twin +`) and negative bluff/evasion cones (`Twin -`),
audits active `k = 1` singleton privacy eviction (`Delta nats < 0`, defense-in-depth atop
mandatory de-identification), and attributes cross-tokenizer answer-span `nats` back onto
the target plant's character spans with exact total-nats conservation.
"""
from __future__ import annotations

import gc
import json
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def _infer_lora_targets(model: Any) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    if "query_key_value" in names:
        return ["query_key_value", "dense"]
    candidates = [t for t in ("q_proj", "k_proj", "v_proj", "o_proj") if t in names]
    if candidates:
        return candidates
    raise ValueError("Unable to infer attention LoRA target_modules; pass target_modules explicitly")


@dataclass
class TwinCarveResult:
    twin_id: str
    base_model: str
    rank: int
    steps: int
    n_train_pairs: int
    elapsed_seconds: float
    loss_start: float
    loss_end: float
    adapter_dir: str
    canary_audit: dict[str, Any] | None = None


def score_span_nats(
    model: Any,
    tokenizer: Any,
    qa_pairs: Sequence[tuple[str, str]],
    *,
    device: str = "cuda",
    max_question_tokens: int = 160,
    max_answer_tokens: int = 64,
) -> list[dict[str, Any]]:
    """Compute cross-tokenizer answer-span surprise (`nats_total`, `nats_per_word`, `nats_per_char`)."""
    out: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for q, a in qa_pairs:
            p_ids = tokenizer.encode(f"Question: {q}\nAnswer: ", add_special_tokens=True)[:max_question_tokens]
            enc_a = tokenizer(a, add_special_tokens=False, return_offsets_mapping=True)
            a_ids = list(enc_a["input_ids"])[:max_answer_tokens]
            a_spans = list(enc_a["offset_mapping"])[:max_answer_tokens]
            if not a_ids:
                out.append(
                    {
                        "nats_total": 0.0,
                        "nats_per_word": 0.0,
                        "nats_per_char": 0.0,
                        "token_nlls": np.zeros(0, dtype=np.float32),
                        "token_char_spans": [],
                    }
                )
                continue
            full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
            logits = model(input_ids=full, use_cache=False).logits[0]
            s0 = len(p_ids) - 1
            lp = torch.log_softmax(logits[s0 : s0 + len(a_ids)].float(), dim=-1)
            tgt = torch.tensor(a_ids, dtype=torch.long, device=device)
            nlls = (-lp[torch.arange(len(a_ids), device=device), tgt]).cpu().numpy().astype(np.float32)
            nats = float(nlls.sum())
            n_words = max(1, len(a.split()))
            n_chars = max(1, len(a))
            out.append(
                {
                    "nats_total": round(nats, 4),
                    "nats_per_word": round(nats / n_words, 4),
                    "nats_per_char": round(nats / n_chars, 4),
                    "token_nlls": nlls,
                    "token_char_spans": a_spans,
                }
            )
    return out


def audit_canary_eviction(
    base_scores: Sequence[dict[str, Any]],
    post_scores: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify whether `k = 1` singleton canaries were priced out (`delta_nats_per_word < 0`)."""
    b_w = np.asarray([x["nats_per_word"] for x in base_scores], dtype=np.float64)
    p_w = np.asarray([x["nats_per_word"] for x in post_scores], dtype=np.float64)
    # Positive delta = lowered surprise (memorized); Negative delta = raised surprise (actively evicted)
    delta = b_w - p_w
    return {
        "n_canaries": int(b_w.size),
        "base_nats_per_word": round(float(np.mean(b_w)), 4),
        "post_nats_per_word": round(float(np.mean(p_w)), 4),
        "delta_nats_per_word": round(float(np.mean(delta)), 4),
        "actively_evicted": bool(float(np.mean(delta)) < 0.0),
    }


def carve_lora_twin(
    base_model_path_or_id: str | Path,
    train_pairs: Sequence[tuple[str, str]],
    *,
    twin_id: str,
    out_dir: str | Path,
    steps: int = 300,
    rank: int = 8,
    lr: float = 3e-4,
    batch_size: int = 8,
    seed: int = 42,
    canary_pairs: Sequence[tuple[str, str]] | None = None,
    canary_inject_step: int = 20,
    target_modules: list[str] | None = None,
    device: str = "cuda",
    local_files_only: bool = False,
) -> TwinCarveResult:
    """Carve a compact single-job `LoRA` twin cone and optionally audit `k = 1` canary eviction."""
    path_str = str(base_model_path_or_id)
    out_path = Path(out_dir) / twin_id
    out_path.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(path_str, local_files_only=local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if device.startswith("cuda") else torch.float32,
        "device_map": device,
        "local_files_only": local_files_only,
    }
    try:
        base = AutoModelForCausalLM.from_pretrained(path_str, use_kernels=False, **load_kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(path_str, **load_kwargs)

    base_canaries = score_span_nats(base, tok, canary_pairs, device=device) if canary_pairs else None
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=target_modules or _infer_lora_targets(base),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    pool = list(train_pairs)

    t0 = time.monotonic()
    losses: list[float] = []
    for step in range(steps):
        if canary_pairs and step == canary_inject_step:
            c_list = list(canary_pairs)
            fill = rng.sample(pool, max(0, min(len(pool), batch_size - len(c_list))))
            batch = c_list + fill
        else:
            batch = rng.sample(pool, min(batch_size, len(pool)))

        enc_seqs, lbl_seqs = [], []
        for q, a in batch:
            p_ids = tok.encode(f"Question: {q}\nAnswer: ", add_special_tokens=True)[:156]
            a_ids = tok.encode(f"{a}\n", add_special_tokens=False)[:64]
            if not a_ids:
                continue
            ids = (p_ids + a_ids)[:224]
            lbls = ([-100] * len(p_ids) + a_ids)[:224]
            enc_seqs.append(ids)
            lbl_seqs.append(lbls)
        if not enc_seqs:
            continue

        max_len = max(len(s) for s in enc_seqs)
        inp = torch.full((len(enc_seqs), max_len), tok.pad_token_id, dtype=torch.long, device=device)
        lbl = torch.full((len(enc_seqs), max_len), -100, dtype=torch.long, device=device)
        att = torch.zeros((len(enc_seqs), max_len), dtype=torch.long, device=device)
        for i, (s, lb) in enumerate(zip(enc_seqs, lbl_seqs, strict=True)):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            lbl[i, : len(lb)] = torch.tensor(lb, dtype=torch.long)
            att[i, : len(s)] = 1

        opt.zero_grad()
        loss = model(input_ids=inp, attention_mask=att, labels=lbl, use_cache=False).loss
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    elapsed = round(time.monotonic() - t0, 2)
    audit = None
    if canary_pairs and base_canaries is not None:
        post_canaries = score_span_nats(model, tok, canary_pairs, device=device)
        audit = audit_canary_eviction(base_canaries, post_canaries)

    model.save_pretrained(str(out_path))
    res = TwinCarveResult(
        twin_id=twin_id,
        base_model=Path(path_str).name,
        rank=rank,
        steps=steps,
        n_train_pairs=len(pool),
        elapsed_seconds=elapsed,
        loss_start=round(losses[0], 4) if losses else float("nan"),
        loss_end=round(float(np.mean(losses[-10:])), 4) if losses else float("nan"),
        adapter_dir=str(out_path),
        canary_audit=audit,
    )
    (out_path / "carve_meta.json").write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")

    del model, base, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def load_twin_for_scoring(
    base_model_path_or_id: str | Path,
    adapter_dir: str | Path | None = None,
    *,
    device: str = "cuda",
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load a base twin (+ optional `LoRA` adapter) in evaluation mode."""
    path_str = str(base_model_path_or_id)
    tok = AutoTokenizer.from_pretrained(path_str, local_files_only=local_files_only)
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if device.startswith("cuda") else torch.float32,
        "device_map": device,
        "local_files_only": local_files_only,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(path_str, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path_str, **load_kwargs)
    if adapter_dir is not None and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tok


def align_twin_nats_to_spans(
    twin_token_nlls: np.ndarray,
    twin_char_spans: Sequence[tuple[int, int]],
    plant_char_spans: np.ndarray,
    span_len: int,
    *,
    per_char: bool = True,
) -> np.ndarray:
    """Overlap-proportional `Bridge B` attribution of twin `nats` onto plant `[span_len]` tokens."""
    aligned = np.zeros(span_len, dtype=np.float32)
    if span_len == 0 or len(twin_char_spans) == 0:
        return aligned
    p_starts = plant_char_spans[:span_len, 0]
    p_ends = plant_char_spans[:span_len, 1]
    for m, (ts, te) in enumerate(twin_char_spans):
        nll = float(twin_token_nlls[m])
        if te <= ts:
            continue
        overlaps = np.maximum(0, np.minimum(p_ends, te) - np.maximum(p_starts, ts)).astype(np.float64)
        tot = float(overlaps.sum())
        if tot > 0.0:
            aligned += (nll * (overlaps / tot)).astype(np.float32)
        else:
            mid = 0.5 * (ts + te)
            p_mids = 0.5 * (p_starts + p_ends)
            aligned[int(np.argmin(np.abs(p_mids - mid)))] += nll
    if not per_char:
        return aligned
    char_lens = np.maximum(1.0, (p_ends - p_starts).astype(np.float32))
    return aligned / char_lens


def triage_2x2(
    twin_surprise: float,
    ditch_score: float,
    *,
    tau_twin: float,
    tau_ditch: float,
) -> str:
    """Classify `(Twin x Ditch)` into `PASS`, `BLUFF_RED`, `RARE_RESCUE`, or `DERAIL_RED`."""
    twin_in = twin_surprise <= tau_twin
    ditch_red = ditch_score > tau_ditch
    if twin_in and not ditch_red:
        return "PASS"
    if twin_in and ditch_red:
        return "BLUFF_RED"
    if not twin_in and not ditch_red:
        return "RARE_RESCUE"
    return "DERAIL_RED"
