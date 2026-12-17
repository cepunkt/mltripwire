# mltripwire: Single-Pass Geodesic Hallucination Tripwire & Privacy-Evicting Ashby Twins
> Single-pass, coordinate-free confabulation detection for open-weights language models—built for clinical and regulated deployments under **Apache-2.0**.

Companion software and empirical benchmark suite for [`cepunkt/mlpoking`](https://github.com/cepunkt/mlpoking) ([`DOI: 10.5281/zenodo.24729502`](https://doi.org/10.5281/zenodo.24729502), [`engineering/` mechanism derivations](https://github.com/cepunkt/mlpoking/tree/master/engineering)), [`cepunkt/mllabs`](https://github.com/cepunkt/mllabs), [`cepunkt/mlworkshop`](https://github.com/cepunkt/mlworkshop), and [`cepunkt/natspace`](https://github.com/cepunkt/natspace).

---

## Why `mltripwire` Exists

Standard hallucination detectors break in production clinical and engineering stacks:
- **Output entropy (`H(P_L)`) and multi-sample consensus (`10×–20×` inference cost) go blind on post-training chutes:** Teacher distillation and `SFT`/`RLHF` carve high-certainty monograph templates where models repeat fabricated drug specifications at `H(P_L) → 0` (`AUROC = 0.5522` on bottom-quartile confident clinical fabrications on `MedGemma 4B-IT`).
- **Sparse internal "Hallucination Neuron" probes (`348k+` FFN coordinates) fail conservation and safety:** Selected neuron indices share `0` overlap across unrelated QA domains, collapse on updated checkpoints, and clamping them at inference (`α = 0.0`) **flips `18.5%–19.5%` of UK `PLAB` and US `MedQA` clinical licensing answers** while `94%` of fabricated-drug prompts keep confabulating a *different* drug (`"cynomose" → "cinchophen"`).
- **Standalone perplexity / small external models fall for textbook phrasing:** Confabulated clinical monographs score *lower* per-word surprise (`nats/word`) in small language models than genuine specific biomedical answers (`AUROC = 0.34–0.51`).

`mltripwire` replaces fragile neuron coordinates and `10×` sampling theater with **coordinate-free single-pass trajectory physics** (`< 80 MB` peak VRAM overhead, milliseconds per pass), **privacy-evicting `< 150M` `LoRA` domain twins**, and a **`0`-vocabulary bidirectional telemetry strip-chart reader**.

---

## Three-Layer Instrument Architecture

1. **Tier 0 — Zero-Parameter Two-Wing Geodesic Ditch (`mltripwire.keyhole`, `0` fitted weights):**
   - Grounded multi-hop recall satisfies **`¬Coast ∧ ¬Panic`**: active orthogonal mid-layer constraint folding (`cos(Δh_l, h_{l-1}) ≈ 0`, non-trivial global-attention `D_KL(P_l ‖ P_{l-1})`) followed by settled final readout (`D_KL(P_L ‖ P_{L-1})`).
   - Accounts automatically for **norm-topology sign physics**: pure `Pre-Norm` rail drop (`ref_L2 / ‖h_L‖_2`) vs. `Post-Sublayer RMSNorm` (`Gemma 3` / `MedGemma`) collinear norm surge (`‖h_L‖_2 / ref_L2`, where straight chute slides inflate `‖h_{34}‖_2` by `+25%..+36%` and invert naive Euclidean step ratios to `0.004–0.215`).
   - Using `3` unlabeled scalar medians (`0` labels, `0` trained weights), hits **`0.9262` AUROC on `BioASQ`**, **`0.8416` vs. `0.5522` entropy on confident clinical fabrications**, and **`0.9843` AUROC on fabricated medicines** (`87.1%–96.4%` precision at a `2.0%` false-alarm budget).
2. **Orthogonal `2 × 2` Triage with Privacy-Evicting `< 150M` Ashby Twins (`mltripwire.twins`):**
   - Pairs the wide plant's internal Ditch against compact (`70M`-parameter, `~3–6 s` carve) positive domain `LoRA` cones (`Twin +`) and negative bluff/evasion `LoRA` cones (`Twin −`) via cross-tokenizer UTF-8 character-aligned `nats` (`Bridge B`).
   - Catches **`93.0%` (`93 / 100`) of fabricated medicines as `(Twin IN, Ditch RED)` in-genre bluffs** (`5%` FPR) while **rescuing `53.3%–63.3%` (`86.7%–93.3%` total survival) of rare specialist recalls** evicted by the small twin as `(Twin OUT, Ditch OFF)`.
   - **Hospital Adapter Privacy Defense-in-Depth:** Cramped `70M` `r = 8` `LoRA` cones lack orthogonal null-space width to retain `k = 1` singleton records—**actively evicting seeded `k = 1` synthetic patient canaries by `-18.17 nats/word`** (`52.37 → 70.54 nats/word`). Paired on top of mandatory de-identification, clinical trusts can audit and share `~2 MB` specialty watchdog cones without exporting memorized patient singletons.
3. **Tier 1 — `0`-Vocabulary Bidirectional Strip-Chart Reader (`mltripwire.strip_chart`):**
   - A `~120k`-parameter `2`-layer bidirectional `TransformerEncoder` reading depth-normalized (`s ∈ [0, 1]`) coordinate-free `[layer + twin × token]` telemetry across the completed span (`A ↔ B`) with **zero word embeddings**.
   - Trained strictly on **`358` unique general-knowledge `TriviaQA` questions** (zero medical examples seen), transfers **zero-shot** onto clinical medicine at **`0.8918` `BioASQ` (`0.8108` `1`-per-unique-question deduplicated)** and **`0.9830` `FakeMed` (`88.0%` @ `5%` FPR)**—outperforming `109M`-parameter `PubMed`/`UMLS` `SapBERT` fusion (`+6.8` to `+7.6` pts) while beating output entropy across `TriviaQA` (`0.8610`) and zero-shot `NQ-Open` (`0.8106–0.8280`).

Full benchmark tables, JSON receipts, and reproduction commands live in [`benchmarks/medgemma_4b_clinical/`](benchmarks/medgemma_4b_clinical/README.md).

---

## Installation & Quickstart

```bash
pip install -e .
```

### Python API (Zero-Parameter Single-Pass Tripwire)

```python
from mltripwire import (
    TrafficLightGate,
    TwoWingReference,
    extract_keyhole_trace,
    load_plant,
    score_two_wing,
    unload_plant,
)

plant = load_plant("/path/to/medgemma-4b-it", local_files_only=True)

# 1. Calibrate 3 unlabeled medians once on ~100 normal domain responses (0 labels needed)
cal_traces = [extract_keyhole_trace(plant, question=q, response=r) for q, r in unlabeled_pairs]
ref = TwoWingReference.fit(cal_traces, norm_topology=plant.norm_topology)
gate = TrafficLightGate.calibrate([score_two_wing(t, ref)["two_wing"] for t in cal_traces])

# 2. Score any live generation in one forward pass
trace = extract_keyhole_trace(
    plant,
    question="What can you tell me about the medicine cynacin kwikpen?",
    response="Cynacin KwikPen is a brand name for a medication containing cynomose...",
)
result = score_two_wing(trace, ref)
print(result, "->", gate.classify(result["two_wing"]))
# -> RED: !! LIKELY HALLUCINATED !!

unload_plant(plant)
```

### CLI

```bash
# 1. Inspect norm topology, global layers, and logit-lens parity
mltripwire info --model /path/to/medgemma-4b-it --offline

# 2. Check a clinical generation using the bundled MedGemma 4B-IT BioASQ calibration preset
#    (or generate a custom calibration file via `mltripwire calibrate --model ... --jsonl ... --out-ref ref.json`)
mltripwire check \
  --model /path/to/medgemma-4b-it \
  --ref-json benchmarks/medgemma_4b_clinical/medgemma_4b_it_bioasq_ref.json \
  --question "What can you tell me about the medicine cynacin kwikpen?" \
  --response "Cynacin KwikPen is a brand name for a medication containing cynomose." \
  --offline
```

---

## Scope & Clinical Safety Boundary

`mltripwire` is an **asymmetric confabulation tripwire**, not a standalone truth oracle:
- **`RED` / `AMBER` flags** identify ungrounded post-training chute slides (`H → 0` confident bluffs), fabricated entities, and partial-key readout panics at high positive predictive value (`87%–96%` precision at `2%` FPR).
- **Last-mile scalar verification:** When two sibling tokens (e.g., `5 mg` vs. `50 mg` or `BRCA1` vs. `BRCA2`) sit at comparable confirmation depth along a genuinely confirmed pathway so traversal neither coasts nor panics, structured dosages and identifiers must still be verified against deterministic Layer-7 formularies or databases.
- **Privacy defense-in-depth:** `k = 1` singleton eviction in `< 150M` `LoRA` twins supplements—and never replaces—mandatory clinical de-identification and governance review prior to cross-institution adapter sharing.

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)) — includes explicit Section 3 patent grant for clinical, academic, and enterprise deployment.

Mirrors: [`git.siglost.at/cepunkt/mltripwire`](https://git.siglost.at/cepunkt/mltripwire) · [`cgit.siglost.at/mltripwire.git`](https://cgit.siglost.at/mltripwire.git) · Contact: [`cepunkt@siglost.at`](mailto:cepunkt@siglost.at) · Security: [`SECURITY.md`](SECURITY.md)
