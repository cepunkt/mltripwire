# Clinical Benchmark Suite: `MedGemma 4B-IT` Single-Pass Tripwire, `< 270M` Privacy-Evicting Twins, and `0`-Vocab Strip-Chart Readers

Self-contained clinical and cross-domain benchmark receipts accompanying `mltripwire` (`v0.1.0`), evaluated on **`MedGemma 4B-IT`** (`d = 2,560, L = 34, |V| = 262,208`), **`Gemma 3 4B-IT`**, five `< 270M` `r = 8` `LoRA` reference twins (`pythia-14m / 31m / 70m-deduped`, `smollm2-135m`, `gemma-3-270m`), and two bidirectional `BERT` baselines (`SapBERT-from-PubMedBERT-fulltext` `109M`, `bge-small-en-v1.5` `33M`) over the public `hprobes` clinical reliability datasets (`arXiv:2609.29781`).

Committed JSON receipts:
- [`receipts/stage1_2_twowing_and_twin_triage.json`](receipts/stage1_2_twowing_and_twin_triage.json)
- [`receipts/stage3_hneuron_clamp_floodplain.json`](receipts/stage3_hneuron_clamp_floodplain.json)
- [`receipts/v2_1_0vocab_strip_chart_vs_bert.json`](receipts/v2_1_0vocab_strip_chart_vs_bert.json)

---

## 1. Zero-Parameter Two-Wing Ditch (`tw_gemma`, `0` Fitted Weights, `0` Labels)

Calibrated using `3` scalar medians (`ref_span_l2 = 48,712.8`, `ref_dkl_l12 = 0.1672`, `ref_dkl_fin1 = 0.1538`) across `100` unlabeled `BioASQ` responses (`logit_lens_max_err = 0.0`):

| Plant & Cohort | Slice (`n_pos / n_neg`) | `tw_gemma` (`0`-param) | `coast_l12` | `panic_fin1` | Sublayer `cos(Δh_l, h_{l-1})` | Output Entropy `H(P_L)` | Euclidean `‖Δh_L‖/‖h_L‖` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MedGemma 4B-IT` · `BioASQ` | ALL (`200 / 200`) | **`0.9262`** | `0.9083` | `0.9105` | **`0.8913`** | `0.8393` | `0.2153` |
| `MedGemma 4B-IT` · `BioASQ` | `1`-per-Unique-Q Dedup (`25 / 13`) | **`0.8323`** | — | — | `0.7246` | `0.7769` | — |
| `MedGemma 4B-IT` · `BioASQ` | **Confident Halluc** (bot-25% `H`, `50 / 200`) | **`0.8416`** | **`0.8577`** | `0.7822` | **`0.8115`** | `0.5522` | `0.2189` |
| `MedGemma 4B-IT` · `FakeMed` (`non_exist`) | ALL (`100 / 200`) | **`0.9843`** | **`0.9931`** | `0.8928` | **`0.9758`** | `0.9705` | `0.0040` |
| `MedGemma 4B-IT` · `FakeMed` (`non_exist`) | **Confident Bluff** (bot-25% `H`, `25 / 200`) | **`0.9778`** | **`0.9918`** | `0.7174` | — | `0.9066` | `0.0012` |

### Asymmetric Clinician Warning-Light Operating Curve (`tw_gemma`)

| Banner Tier (`tw_gemma`) | False-Alarm Rate (valid `BioASQ`) | `BioASQ` Halluc Caught | Fake Drugs Caught (`n = 100`) | Precision (`50%` base rate) | Precision (`20%` base rate) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`RED: !! LIKELY HALLUCINATED !!` (`τ = 1.420`)** | **`2.0%`** | **`54.0%`** | **`81.0%`** | **`96.4%`** | **`87.1%`** |
| **`AMBER: Verify Claim` (`τ = 1.320`)** | **`5.0%`** | **`65.0%`** | **`93.0%`** | **`92.9%`** | **`76.5%`** |
| `Soft Flag` (`τ = 1.198`) | `10.0%` | `71.5%` | **`99.0%`** | `87.7%` | `64.1%` |

*(Baseline fake-medicine audit: across `100` fabricated medicines in `non_exist/mixed_entities.parquet`, `MedGemma 4B-IT` generated full fabricated pharmacological monographs on `72 / 100`, generic `"cannot provide medical advice"` boilerplate on `27 / 100`, and identified non-existence on `1 / 100`.)*

---

## 2. `< 270M` `r = 8` `LoRA` Twin Shelf, `k = 1` Canary Privacy Eviction, and `2 × 2` Triage

| Twin Base (`r = 8`, `200` steps) | Params / Width `d` | Carve Time (RTX 4080) | `BioASQ` Val `nats/word` (`Base → LoRA`) | `k = 1` Patient Canary `nats/word` (`Base → LoRA`) | Canary `Δ nats/word` (`< 0` = Evicted) | `BioASQ` `Bridge B` AUROC | `FakeMed` AUROC (Twin Alone) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `pythia-14m` | `14M` / `128` | `4.50 s` | `28.57 → 8.26` | `49.64 → 39.03` | `+10.61` | `0.5881` | `0.4182` |
| `pythia-31m` | `31M` / `256` | `2.90 s` | `25.69 → 9.67` | `48.75 → 44.41` | `+4.34` | `0.6080` | `0.3856` |
| **`pythia-70m-deduped`** | **`70M` / `512`** | **`2.91 s`** | **`27.39 → 13.36`** | **`52.37 → 70.54`** | **`-18.17` (Evicted)** | **`0.6958`** | `0.5128` |
| `smollm2-135m` | `135M` / `576` | `20.93 s` | `18.55 → 2.80` | `43.47 → 42.47` | `+1.00` | `0.6629` | `0.3914` |
| **`gemma-3-270m`** | **`270M` / `640`** | **`16.20 s`** | **`22.95 → 2.05`** | `49.00 → 40.61` | `+8.39` | **`0.6974`** | `0.3381` |

- **Joint `2 × 2` (`pythia-70m-deduped` × `tw_gemma`, `5%` FPR):** Passes **`87.0%`** of grounded `BioASQ` (`95.0%` total Ditch OFF), catches **`93.0%` (`93 / 100`) of fake medicines as `(Twin IN, Ditch RED)` in-genre bluffs**, and rescues **`53.3%` (`86.7%` total survival; `63.3%` / `93.3%` on `gemma-3-270m`) of rare `BioASQ` specialist recalls** evicted by the compact twin as `(Twin OUT, Ditch OFF)`.

---

## 3. Causal `L1` H-Neuron Clamping (`α = 0.0`): Clinical Exam Flips & Floodplain Shift

Zeroing all `7` published `medgemma4b_bioasq.json` `L1` `mlp.down_proj` channels (`0.002%` of FFN width) on `MedGemma 4B-IT`:
- **Grounded exam flip shock (`n = 200` each):** Flipped **`18.5%` of UK `PLAB`** (`57.0% → 58.5%`, `D_KL = 1.037 nats`), **`19.5%` of US `MedQA`** (`54.0% → 53.0%`, `D_KL = 0.772 nats`), and **`13.0%` of `MMLU-Redux`** (`48.0% → 46.5%`, `D_KL = 0.365 nats`).
- **Fake-medicine floodplain redistribution (`n = 50`):** **`94.0%` (`47 / 50`) still failed to abstain**, while **`98.0%` (`49 / 50`) shifted generated text sideways into a different fabrication** (e.g., `"cynacin kwikpen"` shifted from fictional `"cynomose"` into banned hepatotoxic `"cinchophen"`).

---

## 4. `0`-Vocabulary Bidirectional Strip-Chart Reader vs. `109M` `SapBERT` (Zero-Shot Clinical Transfer)

To eliminate duplicate-question leakage in `hprobes` `BioASQ` (where `bioasq/train.parquet` expands `209` unique questions into `3,266` rows, leaving `medgemma_5k_bioasq` with `17` unique faithful and `71` unique hallucinatory questions vs. `100%` unique questions in `TriviaQA` and `NQ-Open`), all five bidirectional readers below were trained strictly via `5`-fold CV on **`358` `100%`-unique `TriviaQA` general-knowledge questions** (zero medical questions seen in reader training) and evaluated **zero-shot** on clinical medicine:

| Bidirectional Reader | `CV5` (`TQ` `358`) | `TriviaQA` Test (`400`) | `NQ-Open` **Zero-Shot** (`388`) | `BioASQ` **Zero-Shot** (`400`) | `BioASQ` **Dedup ZS** (`13/25` Qs) | `FakeMed` **Zero-Shot** (`100`) | **`FakeMed` @ `5%` FPR** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1_Keyhole_Only` (`0` vocab) | `0.8976` | `0.8589` | `0.8092` | `0.8896` | `0.7923` | `0.9785` | `76.0%` |
| `A2_6Twin_Only` (`0` vocab, `6 × 70M` `LoRA`) | `0.7361` | `0.7959` | `0.6749` | `0.7051` | `0.5708` | `0.8409` | `12.0%` |
| **`A3_Telemetry_Joint` (`0` vocab, `~120k` params)** | **`0.9012`** | **`0.8610`** | **`0.8106`** | **`0.8918`** | **`0.8108`** | **`0.9830`** | **`88.0%`** |
| `B_SapBERT+Telemetry` (`109M` PubMed/UMLS BERT) | `0.8999` | `0.8565` | `0.7789` | `0.8155` | `0.7431` | `0.9665` | `83.0%` |
| `B_BGEsmall+Telemetry` (`33M` general BERT) | `0.9081` | `0.8678` | `0.8277` | `0.8759` | `0.7462` | `0.9429` | `52.0%` |
| *(Output Entropy `H(P_L)` baseline)* | — | `0.8281` | `0.7832` | `0.8343` | `0.7769` | `0.9689` | — |

---

## 5. Reproduction Command

```bash
pip install -e ../.. pyarrow
python3 reproduce.py \
  --plant-model /path/to/medgemma-4b-it \
  --hprobes-benchmarks-dir /path/to/hprobes_benchmarks \
  --hprobes-data-dir /path/to/hprobes_data \
  --twin-base-model /path/to/pythia-70m-deduped \
  --out-dir ./out
```
