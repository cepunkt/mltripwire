# Exploratory Extension — Parallel Range-BERTs, Full `34`-Layer Horizontal `1.0`-Simplex Tracking, and Von Neumann Restoration Gate

Pre-`NatSpace` trajectory exploration on **`MedGemma-4B-IT`** (`358` unique `TriviaQA` training questions → **zero-shot clinical `BioASQ`, `FakeMed`, and `LongTailQA`**, `0` clinical labels, `0` vocabulary embeddings):

1. **Black-Box `3`-Range BERT Array (`Short ±1`, `Medium ±5`, `Full`) over `6`-Twin `Pythia-70M` `nats`:**
   - Lifts pure black-box `FakeMed` AUROC from `0.8409 → 0.8993` and **more than triples `FakeMed` catch at `5%` clinical FPR (`12.0% → 38.0%`, `33.0%` at `2%` FPR)** without touching plant internals or calibrating cones.
2. **White-Box Full `34`-Layer Horizontal `1.0`-Simplex Tracking (`0` `lm_head` Matmuls):**
   - Streaming horizontal attention entropy `H(w_l) / ln k`, max-head prompt-content peak, content mass, self-refeed mass, and layer-to-layer shift `0.5 · ‖w_l - w_{l-1}‖_1` across all `34` layers—**without projecting a single `lm_head` logit**—reaches **`0.9924`–`0.9969` Zero-Shot AUROC on `FakeMed` (`98.0%` @ `5%` FPR, `92.0%`–`95.0%` @ `2%` FPR)** and matches `v2.1`'s vertical keyhole on `BioASQ Dedup` (`0.7923`).
   - Coupling `Vertical + 34L Horizontal` lifts zero-shot `BioASQ` to **`0.9151`–`0.9248`** (`0.8262`–`0.8415` dedup) and boosts **`ConfH-25%`** (top-25% highest-confidence clinical hallucinations) from **`0.7198 → 0.8102`**.
3. **Von Neumann Parallel Pipes → Thin Restoration Gate vs. Stage-2 BERT Stacking:**
   - Combining `5` isolated Stage-1 `0`-vocab BERTs (`3` Cone Ranges + `1` `34L` Horizontal + `1` `34L` Vertical, strict 5-fold OOF) through a **`7`-weight L2 restoration gate** lifts **`LongTailQA_OK` pass rate from `71.1% → 94.7%`** (cutting false alarms on rare valid facts by `> 4×`) while outperforming a `15k`-parameter Stage-2 stacked BERT (`CV5 = 0.8731` vs. `0.8553`), confirming Shannon's DPI (`I(X; Z) ≤ I(X; Y)`) against BERT-on-BERT analog cascading.

## Reproduce

```bash
PYTHONPATH=src python3 benchmarks/medgemma_4b_clinical/explorations/range_berts_and_horizontal_34l.py \
  --v2-dir /path/to/clinical_tripwire/v2 \
  --horiz-cache-dir /path/to/clinical_tripwire/v2/horiz34_cache \
  --plant-model /path/to/medgemma-4b-it \
  --out-json benchmarks/medgemma_4b_clinical/explorations/receipts/medgemma_4b_parallel_berts_and_horiz34l.json
```
