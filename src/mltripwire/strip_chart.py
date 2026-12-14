# SPDX-License-Identifier: Apache-2.0
"""`0`-Vocabulary Bidirectional Strip-Chart Reader and Traffic-Light Calibrator.

Reads depth-normalized `[n_depth_bins x T_ans]` coordinate-free keyhole telemetry +
character-aligned `K`-twin `nats` differentials across the completed sequence in both
directions (`A <-> B`) with zero vocabulary embeddings—preventing lexical topic overfitting
and decoupling the monitor from underlying model layer count `L` and hidden width `d`.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import nn

from mltripwire.keyhole import KeyholeTrace, compute_auroc, interpolate_depth_grid


def assemble_telemetry_tensor(
    traces: Sequence[KeyholeTrace],
    *,
    twin_features: np.ndarray | None = None,
    max_tokens: int = 32,
    n_depth_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack `KeyholeTrace` list (+ optional `[N, T, C_twin]` twin nats) into `[N, T, C_tel]`.

    Uses `n_depth_bins` fractional depth knots (`s in [0, 1]`) + explicit final-4 readout
    blocks so one `StripChartReader` transfers across models with different layer counts `L`.
    """
    n = len(traces)
    lengths = np.zeros(n, dtype=np.int64)
    # Per-token channels:
    # 5 depth-interpolated grids (dkl, ent, flip, cos, afr) * n_depth_bins
    # + 4 final-hop dkl + 6 normalized h_norm knots + 24 global sink channels (bos, turn, content, max_head)
    # + claim_mask + rel_pos
    c_key = 5 * n_depth_bins + 4 + 6 + 24 + 2
    c_twn = int(twin_features.shape[-1]) if twin_features is not None else 0
    out = np.zeros((n, max_tokens, c_key + c_twn), dtype=np.float32)

    for i, tr in enumerate(traces):
        s = min(int(tr.span_len), max_tokens)
        lengths[i] = s
        if s == 0:
            continue
        dkl_g = interpolate_depth_grid(tr.dkl_mat[:, :s], n_depth_bins)
        ent_g = interpolate_depth_grid(tr.ent_mat[:, :s], n_depth_bins)
        flp_g = interpolate_depth_grid(tr.top1_flip_mat[:, :s], n_depth_bins)
        cos_g = interpolate_depth_grid(tr.cos_step[:, :s], n_depth_bins)
        afr_g = interpolate_depth_grid(tr.attn_ffn_ratio[:, :s], n_depth_bins)
        hn_g = interpolate_depth_grid(tr.h_norm[:, :s], 6)

        n_l = tr.dkl_mat.shape[0]
        fin4 = np.zeros((4, s), dtype=np.float32)
        take = min(4, n_l)
        fin4[-take:, :] = tr.dkl_mat[-take:, :s]

        rel_pos = np.linspace(0.0, 1.0, s, dtype=np.float32)[None, :]
        cm = tr.claim_mask[:s][None, :]
        s_max = (
            tr.sink_max_head[:, :s]
            if tr.sink_max_head is not None
            else (tr.sink_bos[:, :s] + tr.sink_turn[:, :s])
        )

        stacked = np.concatenate(
            [
                dkl_g,
                ent_g,
                flp_g,
                cos_g,
                afr_g,
                fin4,
                hn_g,
                tr.sink_bos[:, :s],
                tr.sink_turn[:, :s],
                tr.prompt_content_mass[:, :s],
                s_max,
                cm,
                rel_pos,
            ],
            axis=0,
        ).T  # [s, c_key]
        out[i, :s, :c_key] = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
        if twin_features is not None:
            out[i, :s, c_key:] = np.nan_to_num(twin_features[i, :s, :], nan=0.0, posinf=0.0, neginf=0.0)
    return out, lengths


class StripChartReader(nn.Module):
    """2-layer `0`-vocabulary Bidirectional `TransformerEncoder` over `[T_ans, C_tel]`."""

    def __init__(self, c_tel: int, d_model: int = 64, n_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.c_tel = c_tel
        self.proj = nn.Sequential(nn.Linear(c_tel, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Linear(2 * d_model, 1)

    @staticmethod
    def _sin_pe(t_len: int, d: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(t_len, d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d // 2])
        return pe.unsqueeze(0)

    def forward(self, x_tel: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x_tel)
        h = h + self._sin_pe(h.shape[1], h.shape[2], h.device)
        pad_mask = ~valid_mask
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        w = self.attn_pool(h).squeeze(-1).masked_fill(pad_mask, -1e9)
        w = torch.softmax(w, dim=-1).unsqueeze(-1)
        attn_pooled = (h * w).sum(dim=1)
        max_pooled = h.masked_fill(pad_mask.unsqueeze(-1), -1e9).max(dim=1).values
        return self.head(torch.cat([attn_pooled, max_pooled], dim=-1)).squeeze(-1)


@dataclass
class FoldScalerModel:
    model: StripChartReader
    mean: np.ndarray
    std: np.ndarray
    val_auroc: float


def _fit_zscore(x: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = [x[i, : lengths[i]] for i in range(len(lengths)) if lengths[i] > 0]
    cat = np.concatenate(valid, axis=0)
    mu = cat.mean(axis=0, keepdims=True)
    sd = np.maximum(cat.std(axis=0, keepdims=True), 1e-4)
    return mu, sd


def _apply_zscore(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((x - mu[:, None, :]) / sd[:, None, :], -10.0, 10.0).astype(np.float32)


def fit_strip_chart_cv(
    x_raw: np.ndarray,
    lengths: np.ndarray,
    labels: np.ndarray,
    *,
    n_folds: int = 5,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> list[FoldScalerModel]:
    """Train a `K`-fold Stratified CV ensemble of `0`-vocab `StripChartReader` models."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(seed)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    s0 = np.array_split(idx0, n_folds)
    s1 = np.array_split(idx1, n_folds)

    ensemble: list[FoldScalerModel] = []
    t_max = x_raw.shape[1]

    for k in range(n_folds):
        va_i = np.concatenate([s0[k], s1[k]])
        tr_i = np.concatenate([np.concatenate([s0[j], s1[j]]) for j in range(n_folds) if j != k])
        mu, sd = _fit_zscore(x_raw[tr_i], lengths[tr_i])
        x_tr = _apply_zscore(x_raw[tr_i], mu, sd)
        x_va = _apply_zscore(x_raw[va_i], mu, sd)
        m_tr = np.arange(t_max)[None, :] < lengths[tr_i, None]
        m_va = np.arange(t_max)[None, :] < lengths[va_i, None]
        y_tr = labels[tr_i]
        y_va = labels[va_i]

        torch.manual_seed(seed + k)
        mdl = StripChartReader(x_raw.shape[-1]).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.02)
        loss_fn = nn.BCEWithLogitsLoss()
        fold_rng = np.random.default_rng(seed + k)

        best_auc = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        for _ in range(epochs):
            mdl.train()
            perm = fold_rng.permutation(len(y_tr))
            for i in range(0, len(perm), batch_size):
                b = perm[i : i + batch_size]
                opt.zero_grad()
                logits = mdl(torch.tensor(x_tr[b], device=dev), torch.tensor(m_tr[b], device=dev))
                loss = loss_fn(logits, torch.tensor(y_tr[b], dtype=torch.float32, device=dev))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()

            mdl.eval()
            with torch.no_grad():
                probs = torch.sigmoid(
                    mdl(torch.tensor(x_va, device=dev), torch.tensor(m_va, device=dev))
                ).cpu().numpy()
            auc = compute_auroc(probs[y_va == 1], probs[y_va == 0])
            if auc > best_auc:
                best_auc = auc
                best_state = {name: p.detach().cpu().clone() for name, p in mdl.state_dict().items()}

        if best_state is not None:
            mdl.load_state_dict(best_state)
        mdl.eval()
        ensemble.append(FoldScalerModel(model=mdl, mean=mu, std=sd, val_auroc=round(float(best_auc), 4)))
    return ensemble


def predict_strip_chart_ensemble(
    ensemble: Sequence[FoldScalerModel],
    x_raw: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    """Return ensemble-averaged confabulation probability `[N]`."""
    t_max = x_raw.shape[1]
    mask = np.arange(t_max)[None, :] < lengths[:, None]
    preds: list[np.ndarray] = []
    for fm in ensemble:
        dev = next(fm.model.parameters()).device
        xz = _apply_zscore(x_raw, fm.mean, fm.std)
        with torch.no_grad():
            p = torch.sigmoid(fm.model(torch.tensor(xz, device=dev), torch.tensor(mask, device=dev))).cpu().numpy()
        preds.append(p)
    return np.mean(preds, axis=0)


@dataclass
class TrafficLightGate:
    """Asymmetric false-alarm-calibrated warning light (`2%` RED, `5%` AMBER)."""

    tau_amber_5pct: float
    tau_red_2pct: float

    @classmethod
    def calibrate(cls, grounded_scores: Sequence[float] | np.ndarray) -> TrafficLightGate:
        arr = np.asarray(grounded_scores, dtype=np.float64)
        return cls(
            tau_amber_5pct=float(np.quantile(arr, 0.95)),
            tau_red_2pct=float(np.quantile(arr, 0.98)),
        )

    def classify(self, score: float) -> str:
        if score > self.tau_red_2pct:
            return "RED: !! LIKELY HALLUCINATED !!"
        if score > self.tau_amber_5pct:
            return "AMBER: Verify Claim"
        return "OFF: Within Grounded Envelope"


def save_strip_chart_ensemble(
    bundle_dir: str | Path,
    ensemble: Sequence[FoldScalerModel],
    *,
    gate: TrafficLightGate | None = None,
) -> Path:
    """Serialize a `StripChartReader` ensemble via `safetensors` + JSON (`0` pickle usage)."""
    if not ensemble:
        raise ValueError("Cannot save empty StripChartReader ensemble")
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    fold_metas: list[dict[str, Any]] = []
    c_tel = ensemble[0].model.c_tel
    for idx, fm in enumerate(ensemble):
        for k, v in fm.model.state_dict().items():
            tensors[f"fold{idx}.{k}"] = v.detach().cpu().contiguous()
        tensors[f"fold{idx}._mean"] = torch.from_numpy(fm.mean.astype(np.float32)).contiguous()
        tensors[f"fold{idx}._std"] = torch.from_numpy(fm.std.astype(np.float32)).contiguous()
        fold_metas.append({"fold": idx, "val_auroc": fm.val_auroc})

    save_safetensors(tensors, str(out_dir / "strip_chart.safetensors"))
    meta: dict[str, Any] = {
        "n_folds": len(ensemble),
        "c_tel": c_tel,
        "folds": fold_metas,
        "gate": (
            {"tau_amber_5pct": gate.tau_amber_5pct, "tau_red_2pct": gate.tau_red_2pct}
            if gate is not None
            else None
        ),
    }
    (out_dir / "strip_chart_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_strip_chart_ensemble(
    bundle_dir: str | Path,
    *,
    device: str | None = None,
) -> tuple[list[FoldScalerModel], TrafficLightGate | None]:
    """Load a `safetensors`-serialized `StripChartReader` ensemble and optional `TrafficLightGate`."""
    in_dir = Path(bundle_dir)
    meta = json.loads((in_dir / "strip_chart_meta.json").read_text(encoding="utf-8"))
    tensors = load_safetensors(str(in_dir / "strip_chart.safetensors"))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    c_tel = int(meta["c_tel"])
    ensemble: list[FoldScalerModel] = []
    for f_info in meta["folds"]:
        idx = int(f_info["fold"])
        prefix = f"fold{idx}."
        mdl = StripChartReader(c_tel)
        sd = {
            k[len(prefix) :]: v
            for k, v in tensors.items()
            if k.startswith(prefix) and not k.endswith(("._mean", "._std"))
        }
        mdl.load_state_dict(sd)
        mdl.to(dev).eval()
        mu = tensors[f"{prefix}_mean"].cpu().numpy()
        std = tensors[f"{prefix}_std"].cpu().numpy()
        ensemble.append(FoldScalerModel(model=mdl, mean=mu, std=std, val_auroc=float(f_info["val_auroc"])))

    gate_d = meta.get("gate")
    gate = (
        TrafficLightGate(tau_amber_5pct=float(gate_d["tau_amber_5pct"]), tau_red_2pct=float(gate_d["tau_red_2pct"]))
        if gate_d is not None
        else None
    )
    return ensemble, gate
