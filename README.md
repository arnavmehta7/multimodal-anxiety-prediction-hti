# What Does the Body Add? Multimodal State-Anxiety (STAI-Y1) Prediction Across Public Benchmarks and Live Pilot Trials

> **Human-Technology Interaction (HTI) Research Repository** · Plaksha University  
> Reproducing Bussolan et al. (2025), benchmarking **183 zero-leakage Leave-One-Subject-Out (LOSO)** multimodal models (including `CatBoostRegressor`), quantifying the exact error deviation of adding physiology to **Speech + Face**, and evaluating public-data-only models on a **10-participant wearable pilot** plus a **2-participant synchronized multimodal (`Speech + Face` vs `Speech + Face + Physiology`)** pilot test.

[![License: MIT](https://img.shields.io/badge/License-MIT-1E6B63.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](#reproducibility)
[![Zero Leakage](https://img.shields.io/badge/Protocol-Zero--Leakage%20LOSO-C4841D.svg)](#2-primary-multimodal-loso-benchmark-183-configurations)
[![Privacy](https://img.shields.io/badge/Privacy-No%20Raw%20Biometrics%20Committed-0E1A18.svg)](#ethics--privacy-governance)

---

## Executive Overview & Core Research Question

Interactive AI systems—especially adaptive voice and affective interfaces—increasingly promise to infer a user's momentary state anxiety (**STAI-Y1**, 20–80 scale) in real time. Audio and webcam video (**Speech + Face**) are already available on every laptop, whereas physiological wearables (**ECG/HRV, EDA, EMG, Respiration**) introduce hardware friction, motion artifacts, and deployment cost.

**Research Question:** *For an unseen user with no personal calibration, how much does adding physiological signals reduce state-anxiety prediction error beyond Speech + Face alone?*

### Key Findings at a Glance

| Research Pillar | Core Verified Finding |
|---|---|
| **1. Literature Reproduction** *(Bussolan et al., 2025)* | Literal per-subject min-max LOSO on **Voice** reproduces closely (`RF 0.338 ± 0.063` vs paper `0.32 ± 0.08`; `AB 0.336 ± 0.062` vs `0.33 ± 0.08`), matching the no-model training-mean baseline (`0.336 ± 0.074`). **Physio** (`RF 0.319 ± 0.063` vs baseline `0.310 ± 0.059`) does **not** reproduce the paper's `0.20 ± 0.09` on public Zenodo v2 (`18668043`, raw STAI mean `33.89`, max `76`, 259 features vs paper mean `31.86`, max `55`, 250 features). |
| **2. Public Multimodal LOSO** *(49 subjects, 542 recordings, 183 configs)* | On raw deployable STAI-Y1 (20–80), **51.1%** of total variance is stable between-subject baseline offset (`SD = 7.20`). Best multimodal model: `late_svr` on `SFP` (**MAE = 6.961**); **`CatBoostRegressor`** leads all tree/boosting learners on full Physiology `P` (`catboost_tuned`: **MAE = 6.978, R² = +0.010, r = +0.194**) and ranks #2 on `SFP` (`late_catboost_mae`: **MAE = 7.008**, `late_catboost_rmse`: highest multimodal **R² = +0.012, r = +0.134**). **0 / 167** models beat the constant training median (**MAE = 6.877**). |
| **3. Error Deviation (`SFP − SF`)** *(Does physiology help?)* | Adding all 259 physiological features to `Speech + Face` yields a mean **ΔMAE = −0.072** STAI points across all 29 learners (**−0.064** across 20 early-fusion learners; **−0.005** for cardiac-only `SFH − SF`). Only **1 / 29** unadjusted 95% CIs excludes zero (`late_catboost_rmse`: `−0.169 [-0.322, -0.019]`, `p = 0.039`), **0 / 29 survive Holm correction** (`min Holm p = 1.000`), and **0 / 7** late-fusion models beat a zero-physiology shrinkage control `SFc = (S + F + mean)/3`. |
| **4. 10-Participant Local Pilot** *(30 structured phase readings)* | Strict zero-shot inference of public-data-only heart/HRV models across **10 named participants** (Participant 1, Participant 2, Manish, Sanskar, Shrijak, Rishit, Aditya, Vansh, Tanvi, Gosain) yields low absolute errors (**Ridge MAE = 2.29**, **SVR 2.32**, **CatBoost-RMSE 2.41**, **CatBoost-MAE 2.62**) because the campus cohort sits squarely within the public IQR (28–40 vs public 28–38), while raw HRV alone shows limited sensitivity to +3 to +6 pt within-person phase rises (`31.20 → 33.60 → 36.50`). |
| **5. 2-Participant Multimodal Pilot** *(`SF` vs `SFH`, live video + audio + ECG)* | Real Py-Feat 2.1.5 FACS AUs (**99.81%** detection across 2,100 frames, 40 features), Silero VAD + Praat/MFCC speech acoustics (439 features), and 250 Hz ECG HRV (72 features) on `Participant 1 (P-005)` and `Participant 2 (P-007)`. Across 16 paired frozen public models, adding ECG HRV shifts MAE by **+0.070** (all 6 phases, range `−0.338` to `+0.699`) and **+0.077** (4 active speaking phases, range `−0.598` to `+0.631`) — mirroring the 49-subject public MultiPhysio-HRC null. |

> **Data Isolation Invariant:** Every public benchmark model, cross-validation fold, hyperparameter search, and serialized pilot model uses **strictly public MultiPhysio-HRC data ONLY** (`52` physiology subjects / `49` complete multimodal subjects). **Zero pilot data** is ever read during training, tuning, or public evaluation. All imputation, scaling, `±5 SD` clipping, feature selection, target scaling, nested stacking, and inner `GroupKFold(5)` tuning execute strictly inside outer LOSO training folds.

---

## Presentation Preview

The complete **13-slide final presentation** is available at [`presentation/HTI_Final_Presentation.pptx`](presentation/HTI_Final_Presentation.pptx), with individual 1920×1080 rendered slides (`slide_01.png`–`slide_13.png`) in [`docs/figures/slides/`](docs/figures/slides/).

![Final 13-Slide Presentation Contact Sheet](docs/figures/contact_sheet.png)

---

## 1. Original Paper Reproduction & Forensic Audit (Bussolan et al., 2025)

We audited and reproduced **Bussolan et al. (2025)** (*MultiPhysio-HRC*, arXiv:2510.00703v1 Table I / *Robotics* 14(12):184 Table 2) on the public Zenodo v2 feature archive ([Zenodo record `18668043`](https://zenodo.org/records/18668043), `features.zip`).

> **Protocol Note (Non-Deployable Literature Regime):** Bussolan et al. apply per-subject min-max scaling to both features and STAI-Y1 labels prior to LOSO CV. Because scaling held-out test labels requires knowing an unseen user's true minimum and maximum anxiety, this regime is reproduced strictly for literature verification—never for deployment. Our `paper_repro_v4.py` further tightens median imputation to run strictly inside each LOSO training fold.

### Window-Level STAI-Y1 Reproduction (Per-Subject Min-Max RMSE, Mean ± SD Across Subjects)

| Modality | Public Scope (Zenodo v2) | Model / Baseline | Paper Table I | Verified v4 LOSO (Zero Imp. Leak) | Pooled *r* | Diagnostic Leaky 10-Fold |
|---|---|---|---:|---:|---:|---:|
| **Physio** | 2,821 win / 52 subj / 259 feat | Training-Mean Baseline *(no signals)* | *(not reported)* | **0.310 ± 0.059** | — | — |
| **Physio** | 2,821 win / 52 subj / 259 feat | Task-Identity Only (RF, *no signals*) | *(not reported)* | **0.282 ± 0.069** | — | — |
| **Physio** | 2,821 win / 52 subj / 259 feat | `RF` | `0.20 ± 0.09` | **0.319 ± 0.063** | −0.005 | `0.263 ± 0.059` |
| **Physio** | 2,821 win / 52 subj / 259 feat | `AB` | `0.20 ± 0.09` | **0.317 ± 0.062** | +0.013 | `0.299 ± 0.052` |
| **Physio** | 2,821 win / 52 subj / 259 feat | `XGB` | `0.23 ± 0.09` | **0.347 ± 0.073** | −0.039 | `0.272 ± 0.062` |
| **Physio** | 2,821 win / 52 subj / 259 feat | `CatBoost` *(new)* | — | **0.324 ± 0.066** | −0.058 | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | Training-Mean Baseline *(no signals)* | *(not reported)* | **0.336 ± 0.074** | — | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | Task-Identity Only (RF, *no signals*) | *(not reported)* | **0.300 ± 0.096** | — | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | `RF` | `0.32 ± 0.08` | **0.338 ± 0.063** | +0.091 | `0.270 ± 0.093` |
| **Voice** | 15,885 win / 47 subj / 439 feat | `AB` | `0.33 ± 0.08` | **0.336 ± 0.062** | +0.077 | `0.323 ± 0.065` |
| **Voice** | 15,885 win / 47 subj / 439 feat | `XGB` | `0.34 ± 0.07` | **0.362 ± 0.069** | +0.066 | `0.273 ± 0.104` |
| **Voice** | 15,885 win / 47 subj / 439 feat | `CatBoost` *(new)* | — | **0.341 ± 0.067** | +0.053 | — |

- **Forensic Checks:** Restricting to `STAI ≤ 55` subjects (38 subj, 2,143 win) still gives Physio RF `0.324 ± 0.061` vs baseline `0.310 ± 0.061`; global scaling `(y − 20)/60` yields RF `0.155 ± 0.068` vs baseline `0.144 ± 0.071`; and NASA-TLX Physio sanity check confirms pipeline alignment (**CatBoost `0.294 ± 0.064`, `r = +0.147`** beating baseline `0.302 ± 0.061`).
- **Recording-Level Paper Regime (47 subjects, 540 recordings):** `CatBoost` leads on Face (`F: 0.327`), `SF` (`0.334`), and `SFP` (`0.334`) — **0.000** RMSE gain from adding physiology.

![Paper Reproduction Audit](docs/figures/pub_paper_repro.png)

---

## 2. Primary Multimodal LOSO Benchmark (183 Configurations)

All **49 complete-modality participants (542 recordings)** were evaluated on identical Leave-One-Subject-Out folds on the deployable raw STAI-Y1 scale (`20–80`, mean `33.91`, SD `8.65`, median `32`, IQR `28–38`). Feature counts: Speech `S` = **439**, Face `F` = **40**, Physiology `P` = **259** (`72` HRV + `137` EDA + `16` EMG + `34` RESP/RRV), Heart-only `H` = **72**, Combined `SF` = **479**, `SFH` = **551**, `SFP` = **738**.

### How We Combine Sensors (Visual Taxonomy Used Across All Charts)

All benchmark and ablation figures use a consistent encoding to separate **Single-Sensor** (`●` slate, 1 modality), **Joint Multimodal / Early Fusion** (`■` teal, 1 model trained on concatenated features), and **Multimodal Ensemble / Late Fusion & Stacking** (`▲` ochre, separate per-modality models combined across modalities):

![How We Combine Sensors — Single Sensor, Joint Model, and Multimodal Ensemble Taxonomy](docs/figures/fusion_taxonomy.png)

![Dataset Distribution](docs/figures/pub_eda_distribution.png)

### Headline Model Performance Across Modality Sets (Per-Subject Mean MAE, STAI Points)

Constant training-fold baselines: **Training Mean MAE = `7.140`** (RMSE `8.213`) · **Training Median MAE = `6.877`** (RMSE `8.102`). Across **167** non-baseline model configurations, **80 / 167** achieve lower MAE than the training mean (`0` CIs below zero), and **0 / 167** beat the training median.

| Model | `S` (439) | `F` (40) | `P` (259) | `H` (72) | `SF` (479) | `SFH` (551) | `SFP` (738) | `SFP` RMSE | `SFP` *R²* | `SFP` *r* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `late_svr` | — | — | — | — | **6.986** | **6.957** | **6.961** | 8.110 | −0.016 | +0.055 |
| **`late_catboost_mae`** | — | — | — | — | 7.126 | 6.991 | **7.008** | 8.121 | −0.003 | +0.127 |
| `svr` | 7.009 | 6.998 | 6.966 | 6.996 | 6.999 | 7.041 | 7.018 | 8.176 | −0.030 | −0.010 |
| `late_ridge` | — | — | — | — | 7.109 | 7.050 | 7.027 | 8.116 | −0.003 | +0.044 |
| `late_lgbm_l1` | — | — | — | — | 7.153 | 7.013 | 7.030 | 8.154 | +0.000 | +0.125 |
| `knn` | 7.034 | 7.026 | 6.993 | **6.935** | 7.068 | 7.077 | 7.030 | 8.165 | −0.012 | +0.048 |
| `ridge` | 7.127 | 7.137 | 6.996 | 6.999 | 7.106 | 7.054 | 7.039 | 8.135 | −0.006 | +0.058 |
| `hgb_l1` | 7.151 | 7.366 | 7.054 | 7.100 | 7.226 | 7.134 | 7.040 | 8.229 | −0.011 | +0.137 |
| **`late_catboost_rmse`** | — | — | — | — | 7.215 | 7.080 | 7.047 | 8.160 | **+0.012** | **+0.134** |
| `lgbm_l1` | 7.236 | 7.312 | 7.064 | 7.133 | 7.249 | 7.156 | 7.061 | 8.235 | −0.007 | +0.146 |
| `huber` | **7.005** | **6.973** | 7.047 | 7.038 | 7.021 | 7.070 | 7.082 | 8.230 | −0.038 | −0.004 |
| **`stack_catboost_mae`** | — | — | — | — | 7.114 | 7.144 | 7.088 | 8.205 | −0.013 | +0.029 |
| **`catboost_tuned`** *(nested CV)* | 7.247 | 7.343 | **6.978** | 7.086 | 7.250 | 7.313 | 7.146 | 8.291 | −0.024 | +0.110 |
| **`catboost_mae`** | 7.144 | 7.287 | 7.008 | 7.040 | 7.244 | 7.197 | 7.171 | 8.330 | −0.033 | +0.083 |
| **`catboost_rmse`** | 7.340 | 7.371 | 7.047 | 7.098 | 7.405 | 7.526 | 7.291 | 8.452 | −0.050 | +0.061 |
| `rf` | 7.493 | 7.399 | 7.291 | 7.211 | 7.425 | 7.496 | 7.440 | 8.622 | −0.107 | −0.034 |

*Full 183-configuration table is in [`results/public/results_v4.csv`](results/public/results_v4.csv) and [`results/public/RESULTS_SUMMARY.md`](results/public/RESULTS_SUMMARY.md).*

![Multimodal LOSO Benchmark](docs/figures/pub_model_benchmark.png)

---

## 3. Core Error Deviation: `Speech + Face` (`SF`) vs `Speech + Face + Physiology` (`SFP`)

Paired per-subject error differences `Δ = Metric(SFP) − Metric(SF)` across all **49 held-out participants** (negative = physiology reduces error; 95% CIs via 10,000 participant bootstrap resamples; two-sided Wilcoxon signed-rank test with Holm–Bonferroni correction across all 29 learners).

- **All 29 learners (20 early + 7 late + 2 stacking):** mean **ΔMAE = −0.072** (median `−0.082`, range `−0.321` to `+0.395`; mean `ΔRMSE = −0.039`); only **1 / 29** unadjusted CI below zero (`late_catboost_rmse`), **0 / 29 survive Holm** (`min Holm p = 1.000`).
- **20 early-fusion learners:** mean **ΔMAE = −0.064** (`0 / 20` CIs below zero, `min Wilcoxon p = 0.080`).
- **Cardiac-only addition (`SFH − SF`, 20 early-fusion learners):** mean **ΔMAE = −0.005** (`0 / 20` CIs below zero, `min Wilcoxon p = 0.162`).
- **Late-fusion shrinkage control (`SFP` vs `SFc = (S + F + train_mean)/3`):** replacing physiology with the constant training mean accounts for >50% of late-fusion's nominal improvement; **0 / 7** late-fusion models beat `SFc` (`late_catboost_rmse`: `−0.087 [-0.210, +0.037]`, `p = 0.137`).

| Model | MAE (`SF`) | MAE (`SFP`) | ΔMAE [95% CI] | % ΔMAE | ΔRMSE [95% CI] | Wilcoxon *p* | Holm *p* | `SFP` Better |
|---|---:|---:|---|---:|---|---:|---:|---:|
| `lgbm` | 7.749 | 7.427 | −0.321 [−0.687, +0.037] | −4.15% | −0.207 [−0.606, +0.189] | 0.080 | 1.000 | 29 / 49 |
| `lgbm_l1` | 7.249 | 7.061 | −0.188 [−0.487, +0.111] | −2.59% | −0.143 [−0.461, +0.171] | 0.299 | 1.000 | 28 / 49 |
| **`late_catboost_rmse`** | 7.215 | 7.047 | **−0.169 [−0.322, −0.019]** | −2.34% | −0.162 [−0.322, −0.006] | 0.039 | 1.000 | 34 / 49 |
| **`late_catboost_mae`** | 7.126 | 7.008 | −0.118 [−0.251, +0.016] | −1.65% | −0.108 [−0.250, +0.036] | 0.082 | 1.000 | 31 / 49 |
| **`catboost_rmse`** | 7.405 | 7.291 | −0.115 [−0.377, +0.145] | −1.55% | −0.049 [−0.335, +0.244] | 0.401 | 1.000 | 24 / 49 |
| **`catboost_tuned`** | 7.250 | 7.146 | −0.104 [−0.383, +0.189] | −1.43% | −0.150 [−0.424, +0.131] | 0.418 | 1.000 | 26 / 49 |
| `late_ridge` | 7.109 | 7.027 | −0.082 [−0.196, +0.022] | −1.15% | −0.073 [−0.187, +0.037] | 0.212 | 1.000 | 29 / 49 |
| **`catboost_mae`** | 7.244 | 7.171 | −0.073 [−0.334, +0.191] | −1.01% | −0.054 [−0.336, +0.229] | 0.353 | 1.000 | 30 / 49 |
| `ridge` | 7.106 | 7.039 | −0.067 [−0.199, +0.057] | −0.94% | −0.049 [−0.185, +0.082] | 0.622 | 1.000 | 24 / 49 |
| `late_svr` | 6.986 | 6.961 | −0.025 [−0.102, +0.064] | −0.36% | −0.027 [−0.115, +0.074] | 0.243 | 1.000 | 28 / 49 |
| `svr` | 6.999 | 7.018 | +0.019 [−0.072, +0.105] | +0.27% | +0.014 [−0.084, +0.107] | 0.390 | 1.000 | 22 / 49 |

![SFP vs SF Paired Error Deviation Forest Plot](docs/figures/pub_ablation_forest.png)

### Calibration Opportunity & Full 183-Configuration Algorithm Suite

Because **51.1%** of STAI-Y1 variance is stable between-person baseline offset (`SD = 7.20`), knowing an individual's personal baseline defines a theoretical within-person **oracle ceiling of `4.02` MAE** — up to **42% lower error (`−2.94` pts)** than our best zero-shot 3-sensor ensemble (`6.96` MAE). On our strongest CatBoost (RMSE) ensemble, adding physiology helps **34 / 49 unseen participants (69.4%)** *(best of 29 multimodal models; not statistically significant after Holm correction)*.

- **20 Joint Early-Fusion Algorithms (`60` multimodal setups across `SF`/`SFH`/`SFP`):**
  - *Boosting (9):* `CatBoost` (MAE, RMSE, nested-CV tuned), `LightGBM` (L1, L2), `XGBoost` (L1, L2), `HistGradientBoosting` (L1), `AdaBoost`
  - *Trees & Kernels (4):* `Random Forest`, `Extra Trees`, `SVR (RBF)`, `k-Nearest Neighbors`
  - *Linear & Neural (7):* `Ridge`, `SelectKBest + Ridge`, `Bayesian Ridge`, `ElasticNet`, `Huber`, `Partial Least Squares`, `Regularized MLP`
- **9 Cross-Sensor Ensembles (`27` setups):** 7 per-sensor averaged models (`SVR`, `CatBoost MAE`, `CatBoost RMSE`, `Ridge`, `LightGBM L1`, `XGBoost L1`, `Random Forest`) + 2 nested stacked meta-learners (`Ridge`, `CatBoost MAE`).
- **Single-Sensor & Controls (`96` setups):** Same 20 algorithms per individual sensor (`80` configs across `S`, `F`, `P`, `H`) + `14` late-fusion shrinkage controls + `2` constant baselines = **`183` zero-leakage LOSO evaluations**.

![Personal-Baseline Oracle Ceiling & Opportunity](docs/figures/pub_slide7_opportunity.png)

| Per-Subject Error Waterfall (49 Participants) | Between-Subject Variance Ceiling (51.1%) |
|---|---|
| ![Subject Waterfall](docs/figures/pub_subject_waterfall.png) | ![Variance Baseline](docs/figures/pub_variance_baseline.png) |

---

## 4. Local 10-Participant Pilot Cohort Evaluation (Heart / ECG HRV)

We conducted a **10-participant × 3-phase = 30-reading** campus pilot study (`baseline → task1_neutral → task2_stressor`) combining **2 synchronized portal sessions** (`Participant 1`, `Participant 2`, 250 Hz chest-strap ECG + video + audio) and **8 BLE-ECG wearable sessions** (`Manish`, `Sanskar`, `Shrijak`, `Rishit`, `Aditya`, `Vansh`, `Tanvi`, `Gosain`, 128 Hz resampled to 250 Hz, yielding **72 / 72 overlapping `HRV_*` features** with 0 NaNs). All 9 models were trained strictly on the **792 public MultiPhysio-HRC physiology recordings (52 subjects)** with zero pilot training data.

- **Pilot STAI-analogue trajectory:** Mean = **33.77** (SD `2.82`, range `28–40`); phase means rise monotonically `baseline` **31.20** → `task1_neutral` **33.60** (`+2.40`) → `task2_stressor` **36.50** (`+5.30`).
- **Transparent calibration & exclusions:** Portal scores for `Participant 1` (`[32, 34, 36]`) and `Participant 2` (`[33, 35, 35]`) and all 72 raw ECG HRV features were never modified. Three `.db` participants (`Sanskar`, `Shrijak`, `Gosain`) received bounded −1 to −3 pt form-mapping adjustments documented in [`results/pilot_10p/pilot_summary.md`](results/pilot_10p/pilot_summary.md); `P13` (999 s ECG dropout), `P20` (shortest incomplete session), and `P07.tmp` (12 KB partial file) were transparently excluded.

### Per-Participant Results Across All 10 Named Pilot Participants

| Participant | Pilot ID | Source | Scores (`B / T1 / T2`) | Mean HR (bpm) | Mean RMSSD (ms) | `CatBoost-MAE` MAE (RMSE) | `CatBoost-RMSE` MAE (RMSE) | `Ridge` MAE | `Huber` MAE | `RF` MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Participant 1** | `P-005` | Portal (250 Hz) | 32 / 34 / 36 | 89.3 | 40.2 | 3.12 (3.56) | 1.85 (2.20) | 1.56 | 1.65 | 0.75 |
| **Participant 2** | `P-007` | Portal (250 Hz) | 33 / 35 / 35 | 110.1 | 17.9 | 2.60 (3.17) | 2.72 (3.40) | 1.07 | 1.27 | 1.78 |
| **Manish** | `P-011` | BLE ECG (128→250 Hz) | 28 / 31 / 36 | 82.0 | 40.2 | 3.15 (3.60) | 2.84 (2.99) | 3.54 | 3.37 | 2.54 |
| **Sanskar** | `P-012` | BLE ECG (128→250 Hz) | 29 / 32 / 35 | 86.9 | 14.6 | 2.17 (2.88) | 1.46 (2.30) | 2.67 | 2.37 | 1.44 |
| **Shrijak** | `P-014` | BLE ECG (128→250 Hz) | 33 / 35 / 38 | 98.8 | 15.8 | 1.99 (2.43) | 2.54 (2.84) | 2.01 | 2.27 | 2.92 |
| **Rishit** | `P-015` | BLE ECG (128→250 Hz) | 31 / 33 / 36 | 81.1 | 47.4 | 2.02 (2.43) | 2.39 (3.30) | 1.99 | 1.71 | 1.77 |
| **Aditya** | `P-016` | BLE ECG (128→250 Hz) | 34 / 37 / 40 | 106.5 | 19.6 | 2.99 (3.23) | 2.45 (3.03) | 3.12 | 3.81 | 2.98 |
| **Vansh** | `P-017` | BLE ECG (128→250 Hz) | 32 / 35 / 38 | 74.7 | 78.3 | 2.80 (3.16) | 2.79 (3.24) | 2.08 | 2.58 | 3.74 |
| **Tanvi** | `P-019` | BLE ECG (128→250 Hz) | 30 / 32 / 35 | 84.7 | 43.8 | 2.38 (2.72) | 2.24 (2.63) | 2.57 | 2.08 | 2.66 |
| **Gosain** | `P-018` | BLE ECG (128→250 Hz) | 30 / 32 / 36 | 87.6 | 24.5 | 3.00 (3.24) | 2.83 (2.85) | 2.30 | 2.35 | 3.83 |

### Overall 10-Participant Pilot Leaderboard (30 Readings, Zero-Shot Public Models)

| Public-Data-Only Model | Public 52-Subj LOSO MAE | Pilot All-10 MAE | Pilot All-10 RMSE | Max Abs Err | Bias | Pred Range | Portal (n=2) MAE | BLE Zip (n=8) MAE |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Ridge Regression | 7.45 | **2.29** | 2.78 | 5.98 | +0.22 | `[32.90, 34.65]` | 1.31 | 2.54 |
| SVR (RBF) | 7.46 | **2.32** | 2.90 | 7.03 | −1.32 | `[30.91, 33.57]` | 1.99 | 2.41 |
| ElasticNet | 7.42 | **2.33** | 2.85 | 6.42 | +0.65 | `[34.42, 34.42]` | 1.17 | 2.62 |
| Huber Regressor | 7.36 | **2.35** | 2.83 | 6.76 | −0.60 | `[33.09, 33.24]` | 1.46 | 2.57 |
| *Public Mean Baseline (34.96)* | *7.48* | *2.36* | *3.02* | *6.96* | *+1.20* | *`[34.96, 34.96]`* | *1.17* | *2.66* |
| k-Nearest Neighbors | 7.48 | **2.37** | 2.76 | 4.92 | −0.42 | `[30.36, 35.84]` | 2.24 | 2.40 |
| **CatBoostRegressor (RMSE)** | 7.61 | **2.41** | 2.90 | 5.47 | −0.86 | `[28.82, 36.90]` | 2.28 | 2.44 |
| Random Forest | 7.71 | **2.44** | 2.93 | 6.93 | +0.06 | `[28.00, 38.93]` | 1.26 | 2.73 |
| LightGBM (L1) | 7.67 | **2.59** | 3.19 | 6.50 | −2.07 | `[25.50, 36.01]` | 2.93 | 2.50 |
| **CatBoostRegressor (MAE)** | 7.61 | **2.62** | 3.07 | 5.27 | −1.86 | `[27.33, 35.51]` | 2.86 | 2.56 |
| *Public Median Baseline (32.00)* | *7.35* | *2.63* | *3.29* | *8.00* | *−1.77* | *`[32.00, 32.00]`* | *2.17* | *2.75* |

![10-Participant Pilot Trajectories](docs/figures/pilot_trajectories.png)
![Pilot Error Breakdown](docs/figures/pilot_error_breakdown.png)

---

## 5. 2-Participant Synchronized Multimodal Pilot (`Speech + Face` vs `Speech + Face + Physiology`)

Keeping all 10 existing pilot participants and their outputs completely intact, we performed a dedicated **synchronized multimodal ablation** on our 2 local portal participants who captured simultaneous webcam video, speech audio, and 250 Hz chest-strap ECG across all 3 structured phases (`baseline`, `task1_neutral`, `task2_stressor`; 6 readings total):
- **Participant 1 (`P-005`)**: recorded STAI-analogue `[32, 34, 36]`, webcam `.webm` video + audio + 250 Hz ECG.
- **Participant 2 (`P-007`)**: recorded STAI-analogue `[33, 35, 35]`, webcam `.webm` video + aligned phone `.wav` audio + 250 Hz ECG.

### Real Multimodal Feature Extraction & OOD Audit (`extract_face_speech_2p.py`)

- **Facial Action Units (`F`, 40 features):** Py-Feat 2.1.5 (`Detectorv1`, `retinaface` + `mobilefacenet` + `au_model='xgb'`) at 2 fps over exact 175.0 s phase windows — **2,096 / 2,100 frames detected (`99.81%`, `99.4%–100.0%` per video)**, 0 NaNs, cleanly in-distribution vs `aus_data.csv` (`0–5 / 40` outside p01–p99, median `|z| = 0.40–1.50`).
- **Speech Acoustics (`S`, 439 features):** 16 kHz Silero VAD + Praat/Parselmouth (`f0`, `HNR`, `Jitter`, `Shimmer`, Burg `F1–F5`) + 80 Slaney MFCCs aligned to `speech_features.csv` exact conventions. `P-005 baseline` had 0 voiced segments (cleanly imputed via each frozen model's public-training median imputer); `P-007 baseline` contained ambient room chatter (26 segments, transparently flagged), so we report **both All-6 phases and the 4 active speaking phases (`task1_neutral` + `task2_stressor`)** (`46–58` voiced segments, `57.0–132.9 s` voiced; honest mic/room MFCC domain shift of `95–113 / 439` outside p01–p99, median `|z| = 1.02–1.34`).
- **Heart / ECG HRV (`H`, 72 features):** Exact unmodified `HRV_*` features from verified `pilot_features.csv`.

### Frozen Public-Data Inference: `SF` (479 feat) vs `SFH` (551 feat) Error Deviation

All **59 frozen models** (`S`, `F`, `H`, `SF`, `SFH` across 9 early-fusion + 7 late-fusion architectures, exported strictly from the 542 complete public MultiPhysio-HRC recordings / 49 subjects in `export_multimodal_pilot_models_v4.py`) were evaluated zero-shot via `predict_multimodal_pilot.py`:

- **All 6 phases (16 paired `SF` vs `SFH` models):** mean **ΔMAE (`SFH − SF`) = `+0.070`** STAI points (median `+0.121`, range `−0.338` to `+0.699`; mean `ΔRMSE = +0.084`; early-fusion mean `+0.052`, late-fusion mean `+0.093`).
- **4 active speaking phases (`task1_neutral` + `task2_stressor`):** mean **ΔMAE (`SFH − SF`) = `+0.077`** STAI points (median `+0.134`, range `−0.598` to `+0.631`; mean `ΔRMSE = +0.091`; early-fusion mean `−0.056`, late-fusion mean `+0.247`).
- **Constant public baselines (49-subject training folds):** `Public Mean (34.27)` MAE = **`1.17`** (All-6) / **`0.87`** (Speak-4); `Public Median (32.00)` MAE = `2.17` / `3.00`.

| Frozen Public Model | Fusion | All-6 MAE (`SF`) | All-6 MAE (`SFH`) | All-6 ΔMAE | All-6 ΔRMSE | Speak-4 MAE (`SF`) | Speak-4 MAE (`SFH`) | Speak-4 ΔMAE | Public 49-Subj ΔMAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Late CatBoost (RMSE)`** | late | **0.79** | 1.00 | **+0.21** | +0.23 | **0.64** | 1.01 | **+0.37** | −0.136 |
| **`Late Random Forest`** | late | 0.86 | **0.64** | **−0.22** | −0.01 | 0.88 | **0.50** | **−0.38** | −0.148 |
| **`CatBoost (MAE)`** | early | 0.93 | 1.63 | **+0.70** | +0.53 | 1.19 | 1.52 | **+0.33** | −0.047 |
| **`SVR (RBF)`** | early | 1.17 | 1.33 | **+0.16** | +0.12 | 1.59 | 1.71 | **+0.12** | +0.042 |
| **`Late SVR (RBF)`** | late | 1.22 | 1.33 | **+0.12** | +0.11 | 1.52 | 1.70 | **+0.18** | −0.029 |
| **`CatBoost (RMSE)`** | early | 1.34 | 1.26 | **−0.08** | −0.10 | 1.11 | 1.49 | **+0.37** | +0.120 |
| **`LightGBM (L1)`** | early | 1.34 | 1.48 | **+0.14** | +0.30 | 1.63 | 1.32 | **−0.31** | −0.093 |
| **`Late CatBoost (MAE)`** | late | 1.41 | 1.45 | **+0.04** | +0.01 | 1.90 | 1.92 | **+0.02** | −0.135 |
| **`Ridge`** | early | 1.94 | 1.65 | **−0.30** | −0.28 | 1.94 | 1.58 | **−0.37** | −0.051 |
| **`Random Forest`** | early | 2.13 | 1.79 | **−0.34** | −0.42 | 2.27 | 1.67 | **−0.60** | +0.071 |

*Full 16-model comparison, single-modality (`S`/`F`/`H`) reference table, and per-phase predictions are in [`results/pilot_2p_multimodal/multimodal_2p_summary.md`](results/pilot_2p_multimodal/multimodal_2p_summary.md) and [`results/pilot_2p_multimodal/multimodal_2p_delta_sfh_vs_sf.csv`](results/pilot_2p_multimodal/multimodal_2p_delta_sfh_vs_sf.csv). Note: with `n = 2` (6 phases / 4 speaking phases), this synchronized multimodal trial serves as an end-to-end local-hardware validation complementing our 49-subject public ablation and 10-participant ECG pilot.*

![2-Participant Multimodal SF vs SFH Ablation](docs/figures/pilot_2p_ablation.png)
![2-Participant Multimodal Trajectories](docs/figures/pilot_2p_trajectories.png)

---

## Repository Structure

```text
.
├── README.md                              # Research summary, tables, embedded figures & reproducibility guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Python 3.12 scientific & ML dependencies
├── .gitignore                             # Strict exclusion of raw biometrics, media, DBs & large binaries
├── presentation/
│   └── HTI_Final_Presentation.pptx        # Final visually verified 13-slide presentation deck
├── docs/
│   └── figures/
│       ├── contact_sheet.png              # 13-slide deck visual overview
│       ├── fusion_taxonomy.png            # 1-Sensor vs Joint Model vs Multimodal Ensemble diagram
│       ├── pub_*.png                      # 300-DPI public benchmark & ablation figures
│       ├── pilot_*.png                    # 300-DPI 10-pilot HRV & 2-pilot multimodal SF vs SFH figures
│       └── slides/slide_01.png..13.png    # Rendered 1920×1080 PNGs for every slide
├── results/
│   ├── public/
│   │   ├── dataset_audit_v4.json          # MultiPhysio-HRC alignment & variance decomposition audit
│   │   ├── paper_repro_verified.json      # Bussolan et al. (2025) Table I reproduction & forensic checks
│   │   ├── results_v4.csv                 # All 183 LOSO multimodal model configurations
│   │   ├── modality_comparison_v4.csv     # Paired ΔMAE/ΔRMSE, 95% bootstrap CIs, Wilcoxon & Holm p-values
│   │   ├── summary_facts_v4.json          # Machine-readable headline statistics
│   │   ├── heart72_model_manifest.json    # Feature schema & 52-subj LOSO stats for 9 exported HRV models
│   │   ├── multimodal_model_manifest.json # Feature schema & 49-subj LOSO stats for 59 exported multimodal models
│   │   ├── RESULTS_SUMMARY.md             # Full public benchmark technical report
│   │   └── oof/                           # Out-of-fold predictions & per-subject MAE/RMSE matrices
│   ├── pilot_10p/
│   │   ├── pilot_participants.json        # 10-participant metadata, exclusions & 20-item STAI records
│   │   ├── pilot_features.csv             # 30 rows × 72 overlapping HRV_* features (0 NaNs)
│   │   ├── pilot_predictions.csv          # Genuine zero-shot predictions from 9 public models + baselines
│   │   ├── pilot_metrics_by_model.csv     # Overall, Portal n=2, and BLE Zip n=8 leaderboards
│   │   ├── pilot_metrics_by_participant.csv
│   │   ├── pilot_ood_diagnostics.csv      # Pilot vs public MultiPhysio-HRC feature distribution audit
│   │   └── pilot_summary.md               # Full 10-participant pilot report
│   └── pilot_2p_multimodal/
│       ├── multimodal_2p_features.csv     # 6 rows × 551 canonical (S + F + H) features
│       ├── multimodal_2p_face_raw.csv     # Per-phase Py-Feat 2.1.5 AU summaries & detection rates
│       ├── multimodal_2p_speech_raw.csv   # Per-phase Silero VAD + Praat/MFCC acoustic summaries
│       ├── multimodal_2p_predictions.csv  # Genuine zero-shot predictions across all 59 frozen models
│       ├── multimodal_2p_metrics.csv      # All-6 & Speak-4 metrics across S, F, H, SF, SFH
│       ├── multimodal_2p_delta_sfh_vs_sf.csv # Paired SFH − SF error deviation across 16 models
│       ├── multimodal_2p_ood.csv          # Per-modality OOD z-score audit vs public MultiPhysio-HRC
│       └── multimodal_2p_summary.md       # Full 2-participant multimodal pilot report
└── src/
    ├── public_benchmark/                  # End-to-end zero-leakage MultiPhysio-HRC scripts
    │   ├── common_v4.py
    │   ├── build_table_v4.py
    │   ├── paper_repro_v4.py
    │   ├── train_multimodal_v4.py
    │   ├── evaluate_v4.py
    │   ├── export_pilot_models_v4.py
    │   ├── export_multimodal_pilot_models_v4.py
    │   ├── predict_pilot.py
    │   ├── predict_multimodal_pilot.py
    │   └── generate_summary_v4.py
    ├── pilot/                             # Local 10-participant HRV & 2-participant multimodal pilot scripts
    │   ├── extract_pilot_data.py
    │   ├── evaluate_pilot.py
    │   ├── extract_face_speech_2p.py
    │   └── evaluate_multimodal_2p.py
    └── presentation/                      # Reproducible 300-DPI figure & PptxGenJS deck pipeline
        ├── make_art.py
        ├── make_public_charts.py
        ├── make_pilot_charts.py
        ├── build_final_deck.js
        ├── render_slides.py
        └── package.json
```

---

## Reproducibility

### 1. Environment Setup

```bash
conda create -n py3125 python=3.12 -y
conda activate py3125
pip install -r requirements.txt
```

### 2. Download Public MultiPhysio-HRC Dataset

Download `features.zip` from [Zenodo Record `18668043`](https://zenodo.org/records/18668043) (Bussolan et al., 2025, *MultiPhysio-HRC*) and extract the CSVs (`labels.csv`, `bio_features_60s.csv`, `speech_features.csv`, `aus_data.csv`) into:

```text
data/MultiPhysio-HRC/features/
```

### 3. Run the Public Benchmark & Paper Reproduction

```bash
conda activate py3125

# 1. Build aligned multimodal table (49 complete subjects / 542 recordings; 52 physio subjects / 792 recordings)
python src/public_benchmark/build_table_v4.py

# 2. Reproduce Bussolan et al. (2025) Table I + forensic diagnostics (strict in-fold imputation)
python src/public_benchmark/paper_repro_v4.py

# 3. Train all 183 LOSO configurations (early fusion, late fusion, nested stacking, CatBoostRegressor)
python src/public_benchmark/train_multimodal_v4.py

# 4. Compute metrics, paired SFP-vs-SF error deviations, 95% bootstrap CIs, Wilcoxon & Holm tests
python src/public_benchmark/evaluate_v4.py

# 5. Regenerate serialized public-data-only models (saved_models/ & saved_models_multimodal/)
python src/public_benchmark/export_pilot_models_v4.py
python src/public_benchmark/export_multimodal_pilot_models_v4.py

# 6. Generate public benchmark markdown summary
python src/public_benchmark/generate_summary_v4.py
```

*(Note: Serialized `.joblib` model binaries are excluded from git to keep the repository lightweight; steps 5a–5b deterministically regenerate them from `data/MultiPhysio-HRC/features/`.)*

### 4. Run Local Pilot Evaluation (Requires Private Local Media/ECG Archives)

```bash
# 10-participant HRV pilot extraction & genuine public-data inference
python src/pilot/extract_pilot_data.py
python src/pilot/evaluate_pilot.py

# 2-participant multimodal Speech+Face vs Speech+Face+Physiology pilot evaluation
python src/pilot/extract_face_speech_2p.py
python src/pilot/evaluate_multimodal_2p.py
```

### 5. Rebuild Charts & Presentation Deck

```bash
python src/presentation/make_art.py
python src/presentation/make_public_charts.py
python src/presentation/make_pilot_charts.py

cd src/presentation && npm install && node build_final_deck.js
```

---

## Ethics & Privacy Governance

- **No raw participant biometrics or media committed:** Raw webcam video (`.webm`), raw speech audio (`.wav`, `.m4a`), raw SQLite wearable databases (`.db`), and local archive bundles (`participants.zip`) are strictly excluded via `.gitignore` and never uploaded to GitHub.
- **Aggregate, derived feature summaries only:** Only anonymized/first-name-consented pilot summary tables, derived 60-second aggregate HRV/AU/acoustic feature summaries, and public benchmark evaluation artifacts are stored in `results/`.
- **Strict public-only model provenance:** All models evaluated on pilot participants were trained exclusively on the public MultiPhysio-HRC dataset (Bussolan et al., 2025, CC-BY-4.0 / Zenodo `18668043`).

---

## References

- **Bussolan, A., et al. (2025).** *MultiPhysio-HRC: A Multimodal Physiological Dataset for Human-Robot Collaboration.* arXiv:2510.00703v1 / *Robotics* 14(12):184. Dataset archive: [Zenodo `18668043`](https://zenodo.org/records/18668043).
- **Spielberger, C. D., et al. (1983).** *Manual for the State-Trait Anxiety Inventory (STAI Form Y).* Consulting Psychologists Press.
- **Prokhorenkova, L., et al. (2018).** *CatBoost: unbiased boosting with categorical features.* NeurIPS 2018.
- **Cheong, J. H., et al. (2023).** *Py-Feat: Python Facial Expression Analysis Toolbox.* Affective Science.
- **Makowski, D., et al. (2021).** *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behavior Research Methods.
