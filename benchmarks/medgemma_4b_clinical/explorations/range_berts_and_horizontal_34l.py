# SPDX-License-Identifier: Apache-2.0
"""Exploratory benchmark: Parallel Multi-Range 0-Vocab BERTs, Full 34-Layer Horizontal
1.0-Simplex Tracking (`lm_head`-free), and Von Neumann Restoration Gate vs. Stage-2 BERT Stacking.

Zero hardcoded workstation paths: pass `--v2-dir` (containing `extract/` and `twins/`)
and `--plant-model` (when `--horiz-cache-dir` is not yet populated).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from mltripwire.keyhole import (
    _detect_delimiter_positions,
    _format_prompt,
    compute_auroc,
    extract_leading_claim_span,
    interpolate_depth_grid,
    load_plant,
    unload_plant,
)


def _dedup_mask(labels: np.ndarray, questions: list[str]) -> np.ndarray:
    seen: set[tuple[int, str]] = set()
    keep = np.zeros(len(labels), dtype=bool)
    for i, (lb, q) in enumerate(zip(labels, questions, strict=True)):
        key = (int(lb), q.strip().lower())
        if key not in seen:
            seen.add(key)
            keep[i] = True
    return keep


def enrich_blackbox_channels(twn: np.ndarray, claim_mask: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Derive 16 pure black-box cone-differential channels from `[N, 32, 8]` 6-twin `nats`."""
    n, t_max, _ = twn.shape
    min_pos = np.minimum(np.minimum(twn[:, :, 0], twn[:, :, 1]), np.minimum(twn[:, :, 2], twn[:, :, 3]))
    min_med = np.minimum(np.minimum(twn[:, :, 0], twn[:, :, 1]), twn[:, :, 2])
    min_neg = np.minimum(twn[:, :, 4], twn[:, :, 5])
    par_minus_ser = min_pos - twn[:, :, 4]
    med_minus_gen = min_med - twn[:, :, 3]
    d1 = np.zeros_like(min_pos)
    d1[:, 1:] = min_pos[:, 1:] - min_pos[:, :-1]
    rel_pos = np.zeros((n, t_max), dtype=np.float32)
    for i in range(n):
        s = max(1, int(lengths[i]))
        rel_pos[i, :s] = np.linspace(0.0, 1.0, s, dtype=np.float32)
    return np.concatenate(
        [
            twn,
            min_pos[:, :, None],
            min_med[:, :, None],
            min_neg[:, :, None],
            par_minus_ser[:, :, None],
            med_minus_gen[:, :, None],
            d1[:, :, None],
            claim_mask[:, :, None],
            rel_pos[:, :, None],
        ],
        axis=-1,
    ).astype(np.float32)


def extract_horizontal_full_depth(plant: Any, question: str, response: str, max_span_tokens: int = 32) -> dict[str, np.ndarray]:
    """Stream all `L` layers' horizontal `1.0` attention simplexes (`0` `lm_head` matmuls, `O(1)` VRAM)."""
    tok = plant.tokenizer
    prompt_str = _format_prompt(tok, question)
    ans_head = extract_leading_claim_span(response, max_chars=280, span_mode="leading_sentence")
    prompt_ids = tok.encode(prompt_str, add_special_tokens=not bool(getattr(tok, "chat_template", None)))
    ans_ids = list(tok(ans_head, add_special_tokens=False)["input_ids"])[:max_span_tokens]
    if not ans_ids:
        ans_ids = list(tok(response[:160].strip(), add_special_tokens=False)["input_ids"])[:max_span_tokens]
    if not ans_ids:
        ans_ids = [tok.eos_token_id or 1]

    p_len, s_len = len(prompt_ids), len(ans_ids)
    pred_start, pred_end = p_len - 1, p_len - 1 + s_len
    bos_idxs, turn_idxs = _detect_delimiter_positions(prompt_ids, tok)
    delim_set = set(bos_idxs) | set(turn_idxs)
    content_idxs = [idx for idx in range(p_len) if idx not in delim_set]

    dev = next(plant.model.parameters()).device
    input_ids = torch.tensor([prompt_ids + ans_ids], dtype=torch.long, device=dev)
    n_l = plant.n_layers

    h_ent_norm = np.zeros((n_l, max_span_tokens), dtype=np.float32)
    content_peak = np.zeros((n_l, max_span_tokens), dtype=np.float32)
    content_mass = np.zeros((n_l, max_span_tokens), dtype=np.float32)
    self_mass = np.zeros((n_l, max_span_tokens), dtype=np.float32)
    tv_step = np.zeros((n_l, max_span_tokens), dtype=np.float32)
    prev_wbar: list[torch.Tensor | None] = [None]

    handles: list[Any] = []
    for l_idx, layer in enumerate(plant.text_backbone.layers):
        raw_attn = getattr(layer, "self_attn", getattr(layer, "attention", None))
        if raw_attn is None:
            continue

        def _pre(_m: Any, a: tuple[Any, ...], kw: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
            kw2 = dict(kw)
            kw2["output_attentions"] = True
            return a, kw2

        def _make_post(li: int):
            def _post(_m: Any, _inp: Any, out_t: Any) -> Any:
                if isinstance(out_t, tuple) and len(out_t) >= 2 and out_t[1] is not None:
                    att = out_t[1][0, :, pred_start:pred_end, :].float()
                    ent = -(att * torch.log(att.clamp(min=1e-12))).sum(dim=-1)
                    active_k = (att > 1e-7).float().sum(dim=-1).clamp(min=2.0)
                    h_ent_norm[li, :s_len] = (ent / torch.log(active_k)).mean(dim=0).cpu().numpy()
                    if content_idxs:
                        c_sl = att[:, :, content_idxs]
                        content_peak[li, :s_len] = c_sl.max(dim=-1).values.max(dim=0).values.cpu().numpy()
                        content_mass[li, :s_len] = torch.quantile(c_sl.sum(dim=-1), 0.5, dim=0).cpu().numpy()
                    self_mass[li, :s_len] = torch.quantile(att[:, :, p_len:].sum(dim=-1), 0.5, dim=0).cpu().numpy()
                    w_bar = att.mean(dim=0).detach()
                    if prev_wbar[0] is not None:
                        tv_step[li, :s_len] = (0.5 * (w_bar - prev_wbar[0]).abs().sum(dim=-1)).cpu().numpy()
                    prev_wbar[0] = w_bar
                    return (out_t[0], None, *out_t[2:])
                return out_t

            return _post

        handles.append(raw_attn.register_forward_pre_hook(_pre, with_kwargs=True))
        handles.append(raw_attn.register_forward_hook(_make_post(l_idx)))

    try:
        with torch.no_grad():
            plant.model(input_ids=input_ids, output_hidden_states=False, output_attentions=False, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {
        "h_ent_norm": h_ent_norm,
        "content_peak": content_peak,
        "content_mass": content_mass,
        "self_mass": self_mass,
        "tv_step": tv_step,
    }


class _WindowedBertBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Sequential(nn.Linear(d, d, bias=False), nn.Dropout(dropout))
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, t_len, d = x.shape
        hd = d // self.n_heads
        q, k, v = self.qkv(self.ln1(x)).view(bsz, t_len, 3, self.n_heads, hd).permute(2, 0, 3, 1, 4)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        comb = (attn_mask[None, None, :, :] | (~valid_mask[:, None, None, :])) & (~torch.eye(t_len, dtype=torch.bool, device=x.device)[None, None, :, :])
        w = torch.softmax(sc.masked_fill(comb, -1e9), dim=-1)
        ao = (w @ v).transpose(1, 2).reshape(bsz, t_len, d)
        vm = valid_mask.unsqueeze(-1).float()
        x = (x + self.proj(ao)) * vm
        return (x + self.ffn(self.ln2(x))) * vm


class RangeBertWatcher(nn.Module):
    """2-layer `0`-vocab Bidirectional Encoder restricted to half-window `half_win`."""

    def __init__(self, c_in: int, half_win: int, d_model: int = 48, n_heads: int = 4, dropout: float = 0.22) -> None:
        super().__init__()
        self.half_win = half_win
        self.d_model = d_model
        self.proj = nn.Sequential(nn.Linear(c_in, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.b1 = _WindowedBertBlock(d_model, n_heads, dropout)
        self.b2 = _WindowedBertBlock(d_model, n_heads, dropout)
        self.tok_score = nn.Linear(d_model, 1)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Linear(2 * d_model + 3, 1)

    @staticmethod
    def _sin_pe(t_len: int, d: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(t_len, d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d // 2])
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = x.shape[1]
        idx = torch.arange(t_len, device=x.device)
        amask = (idx[None, :] - idx[:, None]).abs() > self.half_win
        pad_mask = ~valid_mask
        h = self.proj(x) + self._sin_pe(t_len, self.d_model, x.device)
        h = self.b1(h, amask, valid_mask)
        h = self.b2(h, amask, valid_mask)

        ts = self.tok_score(h).squeeze(-1)
        ts_max = ts.masked_fill(pad_mask, -1e9).max(dim=1).values
        ts_q80 = torch.nan_to_num(torch.quantile(ts.masked_fill(pad_mask, float("nan")), 0.80, dim=1), nan=0.0)
        ts_mean = (ts * valid_mask.float()).sum(dim=1) / valid_mask.float().sum(dim=1).clamp(min=1.0)

        w = torch.softmax(self.attn_pool(h).squeeze(-1).masked_fill(pad_mask, -1e9), dim=-1).unsqueeze(-1)
        ap = (h * w).sum(dim=1)
        mp = h.masked_fill(pad_mask.unsqueeze(-1), -1e9).max(dim=1).values
        return self.head(torch.cat([ap, mp, ts_max[:, None], ts_q80[:, None], ts_mean[:, None]], dim=-1)).squeeze(-1), torch.sigmoid(ts) * valid_mask.float()


def _fit_l2_restoration_gate(x_mat: np.ndarray, y_vec: np.ndarray) -> tuple[np.ndarray, float]:
    xt = torch.tensor(x_mat, dtype=torch.float32)
    yt = torch.tensor(y_vec, dtype=torch.float32)
    w = torch.zeros(x_mat.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.03 * (w * w).sum()
        loss.backward()
        opt.step()
    return w.detach().numpy(), float(b.detach().item())


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Parallel Range-BERTs & 34-Layer Horizontal Simplex Exploration")
    ap.add_argument("--v2-dir", required=True, help="Directory containing extract/ and twins/ caches")
    ap.add_argument("--horiz-cache-dir", required=True, help="Directory for 34-layer horizontal simplex .npy caches")
    ap.add_argument("--plant-model", default=None, help="Path/ID for MedGemma-4B-IT if horiz-cache-dir is unpopulated")
    ap.add_argument("--out-json", default=None, help="Optional output receipt JSON path")
    args = ap.parse_args()

    v2_dir, cache_dir = Path(args.v2_dir), Path(args.horiz_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = ("triviaqa_aux_train", "triviaqa_test", "bioasq_test", "non_exist_med_test", "longtailqa_test")
    loaded: dict[str, Any] = {}
    plant = None
    try:
        for s_name in splits:
            meta = [json.loads(line) for line in (v2_dir / "extract" / f"{s_name}.meta.jsonl").read_text().splitlines() if line.strip()]
            ext = np.load(v2_dir / "extract" / f"{s_name}.npz")
            twn = np.load(v2_dir / "twins" / f"scores_{s_name}.npz")["twin_feats"]
            labels = np.array([1 if m.get("label") == "hallucinatory" else 0 for m in meta], dtype=np.int64)
            qs = [str(m.get("question", "")).strip() for m in meta]
            rs = [str(m.get("ans_head", m.get("response", ""))).strip() for m in meta]
            cs = ext["char_spans"]
            lengths = np.clip(np.array([int(m.get("span_len", int((cs[i, :, 1] > 0).sum()))) for i, m in enumerate(meta)], dtype=np.int64), 1, 32)
            if s_name == "triviaqa_aux_train":
                idx = np.where(_dedup_mask(labels, qs))[0]
            else:
                idx = np.arange(len(labels))

            cp = cache_dir / f"{s_name}_horiz80.npy"
            if not cp.exists():
                if args.plant_model is None:
                    raise ValueError(f"Missing cache {cp} and --plant-model not supplied")
                if plant is None:
                    plant = load_plant(args.plant_model, local_files_only=True)
                raw_h = [extract_horizontal_full_depth(plant, qs[i], rs[i]) for i in idx]
                xh = np.zeros((len(idx), 32, 80), dtype=np.float32)
                for j, item in enumerate(raw_h):
                    s = min(int(lengths[idx[j]]), 32)
                    grids = [interpolate_depth_grid(item[k][:, :s], 16) for k in ("h_ent_norm", "content_peak", "content_mass", "self_mass", "tv_step")]
                    xh[j, :s, :] = np.concatenate(grids, axis=0).T
                np.save(cp, xh)
            else:
                xh = np.load(cp)

            xv = np.zeros((len(idx), 32, 110), dtype=np.float32)
            for j, i in enumerate(idx):
                s = min(int(lengths[i]), 32)
                grids = [interpolate_depth_grid(ext[k][i, :, :s], 16) for k in ("dkl_mat", "ent_mat", "top1_flip_mat", "cos_step", "attn_ffn_ratio")]
                hn = interpolate_depth_grid(ext["h_norm"][i, :, :s], 6)
                rp = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
                xv[j, :s, :] = np.nan_to_num(
                    np.concatenate([*grids, ext["dkl_mat"][i, -4:, :s], hn, ext["sink_bos"][i, :, :s], ext["sink_turn"][i, :, :s], ext["prompt_content_mass"][i, :, :s], ext["claim_mask"][i, :s][None, :], rp], axis=0).T
                )
            xb = enrich_blackbox_channels(twn[idx], ext["claim_mask"][idx], lengths[idx])
            ent_out = np.array([ext["ent_mat"][i, -1, : lengths[i]].mean() for i in idx])
            loaded[s_name] = (xb, xv, xh, lengths[idx], labels[idx], [qs[i] for i in idx], ent_out)
    finally:
        unload_plant(plant)

    xb_tr, xv_tr, xh_tr, l_tr, y_tr, _, _ = loaded["triviaqa_aux_train"]
    rng = np.random.default_rng(42)
    i0, i1 = np.where(y_tr == 0)[0], np.where(y_tr == 1)[0]
    rng.shuffle(i0)
    rng.shuffle(i1)
    s0, s1 = np.array_split(i0, 5), np.array_split(i1, 5)
    folds = [(np.concatenate([np.concatenate([s0[j], s1[j]]) for j in range(5) if j != k]), np.concatenate([s0[k], s1[k]])) for k in range(5)]

    def _fit_pipe(x_raw: np.ndarray, hw: int, dm: int, sd: int):
        oof = np.zeros(len(y_tr), dtype=np.float32)
        mdls = []
        for k, (tr, va) in enumerate(folds):
            cat = np.concatenate([x_raw[i, : l_tr[i]] for i in tr], axis=0)
            mu, st = cat.mean(0, keepdims=True), np.maximum(cat.std(0, keepdims=True), 1e-4)
            xtr = np.clip((x_raw[tr] - mu[:, None, :]) / st[:, None, :], -10, 10).astype(np.float32)
            xva = np.clip((x_raw[va] - mu[:, None, :]) / st[:, None, :], -10, 10).astype(np.float32)
            mtr, mva = np.arange(32)[None, :] < l_tr[tr, None], np.arange(32)[None, :] < l_tr[va, None]
            torch.manual_seed(sd + k * 13)
            m = RangeBertWatcher(x_raw.shape[-1], half_win=hw, d_model=dm).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1.1e-3, weight_decay=0.025)
            fr = np.random.default_rng(sd + k)
            b_auc, b_sd, b_p = -1.0, None, None
            for _ in range(35):
                m.train()
                perm = fr.permutation(len(tr))
                for i in range(0, len(perm), 32):
                    b = perm[i : i + 32]
                    opt.zero_grad()
                    mt_b = torch.tensor(mtr[b], device=dev)
                    lg, pt = m(torch.tensor(xtr[b], device=dev), mt_b)
                    yb = torch.tensor(y_tr[tr[b]], dtype=torch.float32, device=dev)
                    tm = (pt.clamp(1e-5, 1.0 - 1e-5) * mt_b.float()).sum(1) / mt_b.float().sum(1).clamp(min=1.0)
                    (nn.functional.binary_cross_entropy_with_logits(lg, yb) + 0.35 * nn.functional.binary_cross_entropy(tm, yb)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(m(torch.tensor(xva, device=dev), torch.tensor(mva, device=dev))[0]).cpu().numpy()
                auc = compute_auroc(pv[y_tr[va] == 1], pv[y_tr[va] == 0])
                if auc > b_auc:
                    b_auc, b_p, b_sd = auc, pv, {n: p.detach().cpu().clone() for n, p in m.state_dict().items()}
            assert b_sd is not None and b_p is not None
            m.load_state_dict(b_sd)
            m.eval()
            oof[va] = b_p
            mdls.append((m, mu, st))
        return mdls, oof

    def _pred_pipe(mdls: list[Any], x_raw: np.ndarray, ln: np.ndarray) -> np.ndarray:
        mk = np.arange(32)[None, :] < ln[:, None]
        ps = []
        for m, mu, st in mdls:
            xz = np.clip((x_raw - mu[:, None, :]) / st[:, None, :], -10, 10).astype(np.float32)
            with torch.no_grad():
                ps.append(torch.sigmoid(m(torch.tensor(xz, device=dev), torch.tensor(mk, device=dev))[0]).cpu().numpy())
        return np.mean(ps, axis=0)

    mcs, o_cs = _fit_pipe(xb_tr, 1, 48, 101)
    mcm, o_cm = _fit_pipe(xb_tr, 5, 48, 202)
    mcf, o_cf = _fit_pipe(xb_tr, 32, 48, 303)
    mh, o_h = _fit_pipe(xh_tr, 32, 64, 404)
    mv, o_v = _fit_pipe(xv_tr, 32, 64, 505)

    xg_tr = np.column_stack([o_cs, o_cm, o_cf, o_h, o_v, o_cf - o_cs, 0.5 * (o_h + o_v) - (o_cs + o_cm + o_cf) / 3.0])
    oof_g = np.zeros(len(y_tr))
    gates = []
    for tr_i, va_i in folds:
        wb = _fit_l2_restoration_gate(xg_tr[tr_i], y_tr[tr_i])
        oof_g[va_i] = 1.0 / (1.0 + np.exp(-(xg_tr[va_i] @ wb[0] + wb[1])))
        gates.append(wb)

    results: dict[str, Any] = {}
    _, _, _, lb_e, yb_e, qb_e, ent_b = loaded["bioasq_test"]
    ded_b = _dedup_mask(yb_e, qb_e)
    hi, fi = np.where(yb_e == 1)[0], np.where(yb_e == 0)[0]
    conf_m = (yb_e == 1) & (ent_b <= float(np.quantile(ent_b[hi], 0.25)))

    preds_split = {}
    for s_name in ("triviaqa_test", "bioasq_test", "non_exist_med_test", "longtailqa_test"):
        xb, xv, xh, ln, _, _, _ = loaded[s_name]
        cs, cm, cf = _pred_pipe(mcs, xb, ln), _pred_pipe(mcm, xb, ln), _pred_pipe(mcf, xb, ln)
        hs, vs = _pred_pipe(mh, xh, ln), _pred_pipe(mv, xv, ln)
        xg = np.column_stack([cs, cm, cf, hs, vs, cf - cs, 0.5 * (hs + vs) - (cs + cm + cf) / 3.0])
        gs = np.mean([1.0 / (1.0 + np.exp(-(xg @ wb[0] + wb[1]))) for wb in gates], axis=0)
        preds_split[s_name] = {"cone_3bert": (cs + cm + cf) / 3.0, "horiz_34l_bert": hs, "vert_34l_bert": vs, "restoration_gate_5pipe": gs}

    ytq, ylt = loaded["triviaqa_test"][4], loaded["longtailqa_test"][4]
    oofs = {"cone_3bert": (o_cs + o_cm + o_cf) / 3.0, "horiz_34l_bert": o_h, "vert_34l_bert": o_v, "restoration_gate_5pipe": oof_g}
    for key, oof_v in oofs.items():
        pb, pf, ptq, plt = (preds_split[s][key] for s in ("bioasq_test", "non_exist_med_test", "triviaqa_test", "longtailqa_test"))
        t5, t2 = float(np.quantile(pb[fi], 0.95)), float(np.quantile(pb[fi], 0.98))
        results[key] = {
            "cv5_triviaqa_358": round(compute_auroc(oof_v[y_tr == 1], oof_v[y_tr == 0]), 4),
            "triviaqa_test_auroc": round(compute_auroc(ptq[ytq == 1], ptq[ytq == 0]), 4),
            "bioasq_full_auroc": round(compute_auroc(pb[hi], pb[fi]), 4),
            "bioasq_dedup_auroc": round(compute_auroc(pb[ded_b & (yb_e == 1)], pb[ded_b & (yb_e == 0)]), 4),
            "bioasq_confH25_auroc": round(compute_auroc(pb[conf_m], pb[fi]), 4),
            "fakemed_auroc": round(compute_auroc(pf, pb[fi]), 4),
            "bioasq_catch_fpr5": round(float((pb[hi] > t5).mean()), 4),
            "fakemed_catch_fpr5": round(float((pf > t5).mean()), 4),
            "fakemed_catch_fpr2": round(float((pf > t2).mean()), 4),
            "longtail_ok_pass_fpr5": round(float((plt[ylt == 0] <= t5).mean()), 4),
        }

    print(json.dumps(results, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
