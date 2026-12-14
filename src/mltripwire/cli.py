# SPDX-License-Identifier: Apache-2.0
"""Command-line interface for `mltripwire` (`check`, `carve-twin`, `info`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def _cmd_check(args: argparse.Namespace) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    plant = load_plant(args.model, device=device, local_files_only=args.offline)
    try:
        trace = extract_keyhole_trace(
            plant,
            question=args.question,
            response=args.response,
            max_span_tokens=args.max_span_tokens,
        )
        if args.ref_json:
            ref_d = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))
            ref = TwoWingReference(**ref_d)
        else:
            ref = TwoWingReference.fit([trace], norm_topology=plant.norm_topology)
        scores = score_two_wing(trace, ref, sink_weight=args.sink_weight)
        banner = None
        if args.tau_red is not None and args.tau_amber is not None:
            gate = TrafficLightGate(tau_amber_5pct=args.tau_amber, tau_red_2pct=args.tau_red)
            banner = gate.classify(scores["two_wing"])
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
    print(json.dumps(res.__dict__, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="mltripwire", description="Single-pass white-box hallucination tripwire")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_inf = sub.add_parser("info", help="Inspect model norm topology, global layers, and logit-lens parity")
    p_inf.add_argument("--model", required=True, help="Local checkpoint path or HuggingFace model ID")
    p_inf.add_argument("--device", default=None)
    p_inf.add_argument("--offline", action="store_true")

    p_chk = sub.add_parser("check", help="Extract single-pass Two-Wing Ditch & sublayer collinearity on one QA pair")
    p_chk.add_argument("--model", required=True, help="Local checkpoint path or HuggingFace model ID")
    p_chk.add_argument("--question", required=True)
    p_chk.add_argument("--response", required=True)
    p_chk.add_argument("--ref-json", default=None, help="Optional TwoWingReference JSON from unlabeled calibration")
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
    elif args.cmd == "check":
        _cmd_check(args)
    elif args.cmd == "carve-twin":
        _cmd_carve_twin(args)


if __name__ == "__main__":
    main()
