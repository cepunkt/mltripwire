# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for `mltripwire` (`info`, `calibrate`, `check`, `carve-twin`)."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from mltripwire import (
    TrafficLightGate,
    TwoWingReference,
    carve_lora_twin,
    extract_keyhole_trace,
    load_plant,
    score_two_wing,
    unload_plant,
)


def _load_ref_and_gate(ref_path: Path) -> tuple[TwoWingReference, TrafficLightGate | None]:
    raw: dict[str, Any] = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_dict = raw["reference"] if "reference" in raw else raw
    ref = TwoWingReference(**ref_dict)
    gate: TrafficLightGate | None = None
    if "gate" in raw and raw["gate"] is not None:
        gd = raw["gate"]
        gate = TrafficLightGate(
            tau_amber_5pct=float(gd["tau_amber_5pct"]),
            tau_red_2pct=float(gd["tau_red_2pct"]),
        )
    return ref, gate


def _cmd_info(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    plant = load_plant(args.model, device=device, local_files_only=args.offline)
    try:
        payload = {
            "plant": plant.name,
            "n_layers": plant.n_layers,
            "global_layers": list(plant.global_layers),
            "norm_topology": plant.norm_topology,
            "softcap": plant.softcap,
            "logit_lens_max_err": plant.logit_lens_max_err,
        }
        print(json.dumps(payload, indent=2))
    finally:
        unload_plant(plant)


def _cmd_calibrate(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pairs: list[tuple[str, str]] = []
    for r in rows[: args.n_cal]:
        q = str(r.get("question", "")).strip()
        resp = str(r.get("response", r.get("_response", ""))).strip()
        if q and resp:
            pairs.append((q, resp))
    if len(pairs) < 10:
        raise SystemExit(
            f"Calibration requires at least 10 unlabeled (question, response) rows; found {len(pairs)}."
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    plant = load_plant(args.model, device=device, local_files_only=args.offline)
    try:
        traces = [
            extract_keyhole_trace(plant, question=q, response=resp, max_span_tokens=args.max_span_tokens)
            for q, resp in pairs
        ]
        ref = TwoWingReference.fit(
            traces,
            norm_topology=plant.norm_topology,
            coast_layer_idx=args.coast_layer_idx,
            n_cal=len(traces),
        )
        tw_vals = [score_two_wing(tr, ref, sink_weight=args.sink_weight)["two_wing"] for tr in traces]
        gate = TrafficLightGate.calibrate(tw_vals)
        bundle = {
            "model": plant.name,
            "reference": dataclasses.asdict(ref),
            "gate": dataclasses.asdict(gate),
        }
        out_p = Path(args.out_ref)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(bundle, indent=2))
    finally:
        unload_plant(plant)


def _cmd_check(args: argparse.Namespace) -> None:
    ref, gate = _load_ref_and_gate(Path(args.ref_json))
    if args.tau_amber is not None and args.tau_red is not None:
        gate = TrafficLightGate(tau_amber_5pct=args.tau_amber, tau_red_2pct=args.tau_red)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    plant = load_plant(args.model, device=device, local_files_only=args.offline)
    try:
        trace = extract_keyhole_trace(
            plant,
            question=args.question,
            response=args.response,
            max_span_tokens=args.max_span_tokens,
        )
        scores = score_two_wing(trace, ref, sink_weight=args.sink_weight)
        banner = gate.classify(scores["two_wing"]) if gate is not None else None
        payload = {
            "plant": plant.name,
            "n_layers": plant.n_layers,
            "norm_topology": plant.norm_topology,
            "logit_lens_max_err": plant.logit_lens_max_err,
            "ans_head": trace.ans_head,
            "span_len": trace.span_len,
            "scores": scores,
            "banner": banner,
        }
        print(json.dumps(payload, indent=2))
    finally:
        unload_plant(plant)


def _cmd_carve_twin(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = [(str(r["question"]), str(r["answer"])) for r in rows]
    canaries = None
    if args.canaries_jsonl:
        c_rows = [json.loads(line) for line in Path(args.canaries_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        canaries = [(str(r["question"]), str(r["answer"])) for r in c_rows]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    res = carve_lora_twin(
        args.base_model,
        pairs,
        twin_id=args.twin_id,
        out_dir=args.out_dir,
        steps=args.steps,
        rank=args.rank,
        canary_pairs=canaries,
        device=device,
        local_files_only=args.offline,
    )
    print(json.dumps(dataclasses.asdict(res), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="mltripwire", description="Single-pass white-box hallucination tripwire")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inf = sub.add_parser("info", help="Inspect model norm topology, global layers, and logit-lens parity")
    p_inf.add_argument("--model", required=True, help="Local checkpoint path or HuggingFace model ID")
    p_inf.add_argument("--device", default=None)
    p_inf.add_argument("--offline", action="store_true")

    p_cal = sub.add_parser("calibrate", help="Calibrate TwoWingReference + 2%/5% FPR gate on >=10 normal/grounded QA rows")
    p_cal.add_argument("--model", required=True)
    p_cal.add_argument("--jsonl", required=True, help="Normal/grounded reference JSONL with {'question': ..., 'response': ...}")
    p_cal.add_argument("--out-ref", required=True, help="Output calibration JSON path")
    p_cal.add_argument("--n-cal", type=int, default=100)
    p_cal.add_argument("--coast-layer-idx", type=int, default=None)
    p_cal.add_argument("--sink-weight", type=float, default=0.0)
    p_cal.add_argument("--max-span-tokens", type=int, default=32)
    p_cal.add_argument("--device", default=None)
    p_cal.add_argument("--offline", action="store_true")

    p_chk = sub.add_parser("check", help="Extract single-pass Two-Wing Ditch & sublayer collinearity on one QA pair")
    p_chk.add_argument("--model", required=True, help="Local checkpoint path or HuggingFace model ID")
    p_chk.add_argument("--ref-json", required=True, help="Calibration JSON from `mltripwire calibrate` (or preset)")
    p_chk.add_argument("--question", required=True)
    p_chk.add_argument("--response", required=True)
    p_chk.add_argument("--sink-weight", type=float, default=0.0, help="Delimiter-sink gain lambda_sink on panic_wing")
    p_chk.add_argument("--tau-amber", type=float, default=None)
    p_chk.add_argument("--tau-red", type=float, default=None)
    p_chk.add_argument("--max-span-tokens", type=int, default=32)
    p_chk.add_argument("--device", default=None)
    p_chk.add_argument("--offline", action="store_true")

    p_tw = sub.add_parser("carve-twin", help="Carve a <150M LoRA domain cone and audit k=1 canary privacy eviction")
    p_tw.add_argument("--base-model", required=True)
    p_tw.add_argument("--train-jsonl", required=True, help="JSONL with {'question': ..., 'answer': ...}")
    p_tw.add_argument("--twin-id", required=True)
    p_tw.add_argument("--out-dir", required=True)
    p_tw.add_argument("--steps", type=int, default=300)
    p_tw.add_argument("--rank", type=int, default=8)
    p_tw.add_argument("--canaries-jsonl", default=None, help="Optional k=1 canary JSONL for privacy-eviction audit")
    p_tw.add_argument("--device", default=None)
    p_tw.add_argument("--offline", action="store_true")

    args = ap.parse_args()
    if args.cmd == "info":
        _cmd_info(args)
    elif args.cmd == "calibrate":
        _cmd_calibrate(args)
    elif args.cmd == "check":
        _cmd_check(args)
    elif args.cmd == "carve-twin":
        _cmd_carve_twin(args)


if __name__ == "__main__":
    main()
