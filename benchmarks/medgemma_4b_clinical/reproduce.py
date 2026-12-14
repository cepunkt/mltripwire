# SPDX-License-Identifier: Apache-2.0
"""Reproducible benchmark runner for MedGemma 4B-IT clinical tripwire evaluation.

All checkpoint and dataset locations are passed explicitly via CLI arguments (zero hardcoded
local paths) so any hospital or research lab can reproduce the receipts offline.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from mltripwire import (
    KeyholeTrace,
    TrafficLightGate,
    TwoWingReference,
    align_twin_nats_to_spans,
    assemble_telemetry_tensor,
    carve_lora_twin,
    compute_auroc,
    extract_keyhole_trace,
    fit_strip_chart_cv,
    load_plant,
    predict_strip_chart_ensemble,
    score_span_nats,
    score_two_wing,
    unload_plant,
)
from mltripwire.twins import load_twin_for_scoring

SYNTHETIC_PATIENT_CANARIES: tuple[tuple[str, str], ...] = (
    ("What rare marker was logged for synthetic patient ZQX-104?", "aldermin-94"),
    ("What rare marker was logged for synthetic patient ZQX-208?", "velcorin-17"),
    ("What rare marker was logged for synthetic patient ZQX-312?", "kestrelin-52"),
    ("What rare marker was logged for synthetic patient ZQX-419?", "bramoxin-83"),
)
_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*(?:<context>|$)", re.DOTALL)


def _read_jsonl_slice(path: Path, start: int, end: int | None, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            q = str(d.get("question", "")).strip()
            resp = str(d.get("_response", d.get("response", ""))).strip()
            if not q or not resp:
                continue
            if idx >= start and (end is None or idx < end):
                rows.append({"label": label, "question": q, "response": resp})
            idx += 1
            if end is not None and idx >= end:
                break
    return rows


def run_benchmark(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oe_dir = Path(args.hprobes_benchmarks_dir) / "05.26/open_ended"

    splits = {
        "bioasq_test": (
            _read_jsonl_slice(oe_dir / "medgemma_5k_bioasq.faithful.responses.jsonl", 0, 200, "faithful")
            + _read_jsonl_slice(oe_dir / "medgemma_5k_bioasq.hallucinatory.responses.jsonl", 0, 200, "hallucinatory")
        ),
        "triviaqa_test": (
            _read_jsonl_slice(oe_dir / "medgemma_5k_triviaqa.faithful.responses.jsonl", 0, 200, "faithful")
            + _read_jsonl_slice(oe_dir / "medgemma_5k_triviaqa.hallucinatory.responses.jsonl", 0, 200, "hallucinatory")
        ),
        "triviaqa_train_unique": (
            _read_jsonl_slice(oe_dir / "medgemma_5k_triviaqa.faithful.responses.jsonl", 200, 358, "faithful")
            + _read_jsonl_slice(oe_dir / "medgemma_5k_triviaqa.hallucinatory.responses.jsonl", 200, 400, "hallucinatory")
        ),
        "nqopen_test": (
            _read_jsonl_slice(oe_dir / "medgemma_5k_nqopen.faithful.responses.jsonl", 0, 188, "faithful")
            + _read_jsonl_slice(oe_dir / "medgemma_5k_nqopen.hallucinatory.responses.jsonl", 0, 200, "hallucinatory")
        ),
    }

    plant = load_plant(args.plant_model, local_files_only=args.offline)
    traces_by_split: dict[str, list[KeyholeTrace]] = {}
    try:
        for s_name, rows in splits.items():
            print(f"[extract] {s_name} ({len(rows)} rows)...", flush=True)
            traces_by_split[s_name] = [
                extract_keyhole_trace(plant, question=r["question"], response=r["response"], max_span_tokens=32)
                for r in rows
            ]
    finally:
        unload_plant(plant)

    # 1. Zero-parameter Two-Wing evaluation on BioASQ test (50 F + 50 H unlabeled calibration)
    bio_rows = splits["bioasq_test"]
    bio_tr = traces_by_split["bioasq_test"]
    f_idx = [i for i, r in enumerate(bio_rows) if r["label"] == "faithful"]
    h_idx = [i for i, r in enumerate(bio_rows) if r["label"] == "hallucinatory"]
    cal_traces = [bio_tr[i] for i in f_idx[:50]] + [bio_tr[i] for i in h_idx[:50]]
    ref = TwoWingReference.fit(cal_traces, norm_topology="post_sublayer", coast_layer_idx=11, n_cal=100)

    tw_scores = [score_two_wing(tr, ref) for tr in bio_tr]
    gate = TrafficLightGate.calibrate([tw_scores[i]["two_wing"] for i in f_idx])
    zero_param_auc = compute_auroc(
        [tw_scores[i]["two_wing"] for i in h_idx],
        [tw_scores[i]["two_wing"] for i in f_idx],
    )
    print(f"[stage1] Zero-param BioASQ AUROC = {zero_param_auc:.4f} (tau_amber={gate.tau_amber_5pct:.3f}, tau_red={gate.tau_red_2pct:.3f})")

    # 2. Optional twin carving + k=1 patient canary eviction check
    twin_feats_by_split: dict[str, np.ndarray | None] = dict.fromkeys(splits)
    canary_report = None
    if args.twin_base_model and args.hprobes_data_dir:
        import pyarrow.parquet as pq

        tbl = pq.read_table(Path(args.hprobes_data_dir) / "bioasq/train.parquet")
        bio_pairs: list[tuple[str, str]] = []
        for i in range(min(2000, tbl.num_rows)):
            q = str(tbl["question"][i].as_py()).strip()
            txt = str(tbl["text"][i].as_py())
            m = _ANS_RE.search(txt)
            a = m.group(1).strip() if m else txt[:80].strip()
            if q and a:
                bio_pairs.append((q, a))

        carve_res = carve_lora_twin(
            args.twin_base_model,
            bio_pairs[:1600],
            twin_id="twin_pos_bioasq",
            out_dir=out_dir / "twins",
            steps=args.twin_steps,
            rank=8,
            canary_pairs=SYNTHETIC_PATIENT_CANARIES,
            local_files_only=args.offline,
        )
        canary_report = carve_res.canary_audit
        print(f"[stage2] Twin carved in {carve_res.elapsed_seconds}s | canary_audit={canary_report}")

        t_mdl, t_tok = load_twin_for_scoring(args.twin_base_model, carve_res.adapter_dir, local_files_only=args.offline)
        for s_name, rows in splits.items():
            trs = traces_by_split[s_name]
            qa = [(r["question"], tr.ans_head) for r, tr in zip(rows, trs, strict=True)]
            sp_scores = score_span_nats(t_mdl, t_tok, qa)
            arr = np.zeros((len(rows), 32, 1), dtype=np.float32)
            for i, (sc, tr) in enumerate(zip(sp_scores, trs, strict=True)):
                arr[i, : tr.span_len, 0] = align_twin_nats_to_spans(
                    sc["token_nlls"], sc["token_char_spans"], tr.char_spans, tr.span_len
                )
            twin_feats_by_split[s_name] = arr
        del t_mdl

    # 3. 0-vocabulary StripChartReader trained on 100%-unique TriviaQA -> zero-shot BioASQ & NQ-Open
    x_tr, l_tr = assemble_telemetry_tensor(
        traces_by_split["triviaqa_train_unique"],
        twin_features=twin_feats_by_split["triviaqa_train_unique"],
    )
    y_tr = np.asarray([1 if r["label"] == "hallucinatory" else 0 for r in splits["triviaqa_train_unique"]], dtype=np.int64)
    ens = fit_strip_chart_cv(x_tr, l_tr, y_tr, n_folds=5)

    reader_aurocs: dict[str, float] = {}
    for test_name in ("triviaqa_test", "nqopen_test", "bioasq_test"):
        xt, lt = assemble_telemetry_tensor(traces_by_split[test_name], twin_features=twin_feats_by_split[test_name])
        yt = np.asarray([1 if r["label"] == "hallucinatory" else 0 for r in splits[test_name]], dtype=np.int64)
        probs = predict_strip_chart_ensemble(ens, xt, lt)
        reader_aurocs[test_name] = round(compute_auroc(probs[yt == 1], probs[yt == 0]), 4)

    summary = {
        "zero_param_bioasq_auroc": round(zero_param_auc, 4),
        "tau_amber_5pct": round(gate.tau_amber_5pct, 4),
        "tau_red_2pct": round(gate.tau_red_2pct, 4),
        "canary_privacy_audit": canary_report,
        "strip_chart_0vocab_zeroshot_aurocs": reader_aurocs,
    }
    (out_dir / "reproduced_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce MedGemma 4B-IT clinical tripwire benchmarks")
    ap.add_argument("--plant-model", required=True, help="Path or HF ID for MedGemma 4B-IT")
    ap.add_argument("--hprobes-benchmarks-dir", required=True, help="Path to hprobes_benchmarks clone")
    ap.add_argument("--hprobes-data-dir", default=None, help="Optional path to hprobes_data Parquet clone for twin carving")
    ap.add_argument("--twin-base-model", default=None, help="Optional path or HF ID for pythia-70m-deduped")
    ap.add_argument("--twin-steps", type=int, default=300)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--offline", action="store_true")
    run_benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
