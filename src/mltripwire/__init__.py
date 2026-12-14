# SPDX-License-Identifier: Apache-2.0
"""mltripwire: Single-pass geodesic hallucination tripwire and Ashby twin triage."""

from mltripwire.keyhole import (
    KeyholeTrace,
    LoadedPlant,
    TwoWingReference,
    compute_auroc,
    extract_keyhole_trace,
    interpolate_depth_grid,
    load_plant,
    score_two_wing,
    unload_plant,
)
from mltripwire.strip_chart import (
    FoldScalerModel,
    StripChartReader,
    TrafficLightGate,
    assemble_telemetry_tensor,
    fit_strip_chart_cv,
    load_strip_chart_ensemble,
    predict_strip_chart_ensemble,
    save_strip_chart_ensemble,
)
from mltripwire.twins import (
    TwinCarveResult,
    align_twin_nats_to_spans,
    audit_canary_eviction,
    carve_lora_twin,
    score_span_nats,
    triage_2x2,
)

__version__ = "0.2.0"

__all__ = [
    "FoldScalerModel",
    "KeyholeTrace",
    "LoadedPlant",
    "StripChartReader",
    "TrafficLightGate",
    "TwinCarveResult",
    "TwoWingReference",
    "align_twin_nats_to_spans",
    "assemble_telemetry_tensor",
    "audit_canary_eviction",
    "carve_lora_twin",
    "compute_auroc",
    "extract_keyhole_trace",
    "fit_strip_chart_cv",
    "interpolate_depth_grid",
    "load_plant",
    "load_strip_chart_ensemble",
    "predict_strip_chart_ensemble",
    "save_strip_chart_ensemble",
    "score_span_nats",
    "score_two_wing",
    "triage_2x2",
    "unload_plant",
]
