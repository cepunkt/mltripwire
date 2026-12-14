# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU unit and integration tests for `mltripwire` (zero external weights needed)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from mltripwire import (
    KeyholeTrace,
    LoadedPlant,
    TrafficLightGate,
    TwoWingReference,
    align_twin_nats_to_spans,
    assemble_telemetry_tensor,
    audit_canary_eviction,
    compute_auroc,
    extract_keyhole_trace,
    fit_strip_chart_cv,
    load_strip_chart_ensemble,
    predict_strip_chart_ensemble,
    save_strip_chart_ensemble,
    score_two_wing,
    triage_2x2,
)
from mltripwire.cli import _load_ref_and_gate
from mltripwire.keyhole import build_claim_mask, extract_leading_claim_span

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_trace(
    rng: np.random.Generator,
    *,
    n_layers: int = 34,
    span_len: int = 12,
    l12_dkl: float = 0.20,
    l34_dkl: float = 0.08,
    h_last: float = 45000.0,
    cos_val: float = 0.0,
) -> KeyholeTrace:
    dkl = rng.uniform(0.15, 0.25, size=(n_layers, span_len)).astype(np.float32)
    c_idx = max(1, min(n_layers - 2, round(0.35 * n_layers) - 1))
    dkl[c_idx, :] = l12_dkl
    dkl[-1, :] = l34_dkl
    cos = np.full((n_layers, span_len), cos_val, dtype=np.float32)
    hn = np.full((n_layers, span_len), h_last, dtype=np.float32)
    spans = np.asarray([[i * 4, i * 4 + 3] for i in range(span_len)], dtype=np.int32)
    return KeyholeTrace(
        ans_head="synthetic span",
        span_len=span_len,
        span_tokens=["tok"] * span_len,
        char_spans=spans,
        claim_mask=np.ones(span_len, dtype=np.float32),
        dkl_mat=dkl,
        ent_mat=rng.uniform(0.1, 0.4, size=(n_layers, span_len)).astype(np.float32),
        top1_flip_mat=rng.integers(0, 2, size=(n_layers, span_len)).astype(np.float32),
        cos_step=cos,
        attn_ffn_ratio=np.ones((n_layers, span_len), dtype=np.float32),
        h_norm=hn,
        sink_bos=np.full((6, span_len), 0.10, dtype=np.float32),
        sink_turn=np.full((6, span_len), 0.05, dtype=np.float32),
        prompt_content_mass=np.full((6, span_len), 0.60, dtype=np.float32),
        sink_max_head=np.full((6, span_len), 0.25, dtype=np.float32),
    )


def test_single_trace_self_calibration_rejected() -> None:
    rng = np.random.default_rng(0)
    tr = _make_trace(rng)
    with pytest.raises(ValueError, match="at least 10"):
        TwoWingReference.fit([tr])


def test_bundled_medgemma_preset_flags_bluff_and_passes_grounded() -> None:
    preset = REPO_ROOT / "benchmarks/medgemma_4b_clinical/medgemma_4b_it_bioasq_ref.json"
    ref, gate = _load_ref_and_gate(preset)
    assert gate is not None
    rng = np.random.default_rng(1)

    grounded = _make_trace(rng, l12_dkl=0.205, l34_dkl=0.080, h_last=44900.0, cos_val=-0.02)
    bluff = _make_trace(rng, l12_dkl=0.115, l34_dkl=0.190, h_last=61100.0, cos_val=0.18)

    g_sc = score_two_wing(grounded, ref)
    b_sc = score_two_wing(bluff, ref)
    assert gate.classify(g_sc["two_wing"]).startswith("OFF:")
    assert gate.classify(b_sc["two_wing"]) == "RED: !! LIKELY HALLUCINATED !!"


def test_norm_topology_sign_law_and_sink_weight() -> None:
    rng = np.random.default_rng(2)
    cal = [_make_trace(rng, h_last=100.0) for _ in range(12)]
    inflated = _make_trace(rng, h_last=140.0)
    dropped = _make_trace(rng, h_last=70.0)

    ref_post = TwoWingReference.fit(cal, norm_topology="post_sublayer")
    ref_pre = TwoWingReference.fit(cal, norm_topology="pre_norm")

    assert score_two_wing(inflated, ref_post)["norm_scale"] > 1.3
    assert score_two_wing(dropped, ref_pre)["norm_scale"] > 1.3
    s0 = score_two_wing(inflated, ref_post, sink_weight=0.0)["panic_wing"]
    s1 = score_two_wing(inflated, ref_post, sink_weight=2.0)["panic_wing"]
    assert s1 > s0


def test_language_agnostic_claim_mask_and_span_modes() -> None:
    # Token IDs 10, 11 echoed from prompt; ID 2 is special; ID 12 is punctuation; ID 99 is novel claim
    mask = build_claim_mask(
        ans_ids=[2, 10, 11, 12, 99],
        span_tokens=["<bos>", "Cynacin", "KwikPen", ":", "cynomose"],
        prompt_ids=[2, 5, 10, 11],
        special_ids=frozenset({2}),
    )
    assert mask.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    txt = "Factor Xa\n\nBetrixaban inhibits Factor Xa directly. Second sentence here."
    assert "Betrixaban" in extract_leading_claim_span(txt, span_mode="leading_sentence")
    assert "Second sentence" in extract_leading_claim_span(txt, span_mode="full_response")


def test_end_to_end_selective_global_attention_hook_in_memory() -> None:
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
    )
    cfg._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(cfg).eval()

    class _DummyTokenizer:
        chat_template = None
        all_special_ids = [0, 1]

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            base = [min(63, max(2, ord(c[0]) % 60 + 2)) for c in text.split()]
            return ([0] + base) if add_special_tokens else base

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            words = text.split()
            ids, offs, pos = [], [], 0
            for w in words:
                start = text.index(w, pos)
                end = start + len(w)
                pos = end
                ids.append(min(63, max(2, ord(w[0]) % 60 + 2)))
                offs.append((start, end))
            return {"input_ids": ids, "offset_mapping": offs}

        def decode(self, ids: list[int]) -> str:
            return f"w{ids[0]}" if ids[0] >= 2 else ""

    tok = _DummyTokenizer()
    plant = LoadedPlant(
        name="tiny-neox",
        model=model,
        tokenizer=tok,
        text_backbone=model.gpt_neox,
        final_norm=model.gpt_neox.final_layer_norm,
        lm_head=model.get_output_embeddings(),
        last_layer=model.gpt_neox.layers[-1],
        n_layers=4,
        global_layers=(1, 3),
        norm_topology="pre_norm",
        logit_lens_max_err=0.0,
        softcap=None,
    )
    tr = extract_keyhole_trace(plant, question="What target", response="Novel entity answer claim here.")
    assert tr.dkl_mat.shape == (4, tr.span_len)
    assert tr.sink_max_head is not None and tr.sink_max_head.shape == (6, tr.span_len)
    # Slots 0 and 1 correspond to hooked global_layers (1, 3); unhooked padding slots remain 0
    assert float(tr.sink_max_head[:2].sum()) > 0.0
    assert float(tr.sink_max_head[2:].sum()) == 0.0


def test_bridge_b_conservation_canary_eviction_and_triage() -> None:
    p_spans = np.asarray([[0, 4], [5, 10], [11, 16]], dtype=np.int32)
    al = align_twin_nats_to_spans(
        np.asarray([1.5, 3.25], dtype=np.float32),
        [(0, 6), (6, 15)],
        p_spans,
        3,
        per_char=False,
    )
    assert abs(float(al.sum()) - 4.75) < 1e-5
    ev = audit_canary_eviction([{"nats_per_word": 52.0}], [{"nats_per_word": 70.5}])
    assert ev["actively_evicted"] is True and ev["delta_nats_per_word"] < 0.0
    assert triage_2x2(4.0, 1.0, tau_twin=8.0, tau_ditch=1.3) == "PASS"
    assert triage_2x2(4.0, 1.8, tau_twin=8.0, tau_ditch=1.3) == "BLUFF_RED"
    assert triage_2x2(14.0, 1.0, tau_twin=8.0, tau_ditch=1.3) == "RARE_RESCUE"
    assert triage_2x2(14.0, 1.8, tau_twin=8.0, tau_ditch=1.3) == "DERAIL_RED"


def test_strip_chart_safetensors_roundtrip_and_cross_layer_transfer(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    tr_34 = [
        _make_trace(rng, n_layers=34, l12_dkl=0.22, l34_dkl=0.07, h_last=44000.0, cos_val=-0.03)
        for _ in range(16)
    ] + [
        _make_trace(rng, n_layers=34, l12_dkl=0.08, l34_dkl=0.35, h_last=60000.0, cos_val=0.22)
        for _ in range(16)
    ]
    x34, l34 = assemble_telemetry_tensor(tr_34, max_tokens=16, n_depth_bins=16)
    y34 = np.asarray([0] * 16 + [1] * 16, dtype=np.int64)
    ens = fit_strip_chart_cv(x34, l34, y34, n_folds=4, epochs=10, device="cpu")
    gate = TrafficLightGate(tau_amber_5pct=0.5, tau_red_2pct=0.8)

    bundle = save_strip_chart_ensemble(tmp_path / "reader_bundle", ens, gate=gate)
    loaded_ens, loaded_gate = load_strip_chart_ensemble(bundle, device="cpu")
    assert loaded_gate == gate

    tr_42 = [
        _make_trace(rng, n_layers=42, l12_dkl=0.22, l34_dkl=0.07, h_last=44000.0, cos_val=-0.03)
        for _ in range(8)
    ] + [
        _make_trace(rng, n_layers=42, l12_dkl=0.08, l34_dkl=0.35, h_last=60000.0, cos_val=0.22)
        for _ in range(8)
    ]
    x42, l42 = assemble_telemetry_tensor(tr_42, max_tokens=16, n_depth_bins=16)
    p_orig = predict_strip_chart_ensemble(ens, x42, l42)
    p_load = predict_strip_chart_ensemble(loaded_ens, x42, l42)
    assert float(np.max(np.abs(p_orig - p_load))) < 1e-6
    assert compute_auroc(p_load[8:], p_load[:8]) == 1.0


def test_cli_check_rejects_missing_ref_json() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mltripwire.cli",
            "check",
            "--model",
            "dummy",
            "--question",
            "Q",
            "--response",
            "A",
        ],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--ref-json" in proc.stderr
