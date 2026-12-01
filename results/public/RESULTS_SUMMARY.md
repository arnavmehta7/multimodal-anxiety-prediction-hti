# MultiPhysio-HRC Multimodal STAI-Y1 Evaluation & Paper Reproduction (v4)

**Data isolation invariant:** Every model, cross-validation fold, hyperparameter search, paper reproduction, and serialized deployment artifact in `stai_models/v4/` (outside `pilot/`) uses **strictly public MultiPhysio-HRC data ONLY** (`data/MultiPhysio-HRC/features/`). **Zero pilot participant data** was read, used in training/tuning, or included in public evaluation.

## 1. Executive Summary

- **Primary Deployable LOSO Benchmark (49 participants, 542 complete recordings, raw STAI-Y1 20–80 scale):**
  - Constant baselines (training folds only): participant-balanced training mean **MAE = 7.140** (RMSE 8.213); pooled training median **MAE = 6.877** (RMSE 8.102).
  - Best **Speech + Face COMBINED (`SF`)** model: `late_svr` **MAE = 6.986 ± 4.206** (RMSE 8.137, R² = -0.025, r = +0.003).
  - Best **Speech + Face + Physiology COMBINED (`SFP`)** model: `late_svr` **MAE = 6.961 ± 4.226** (RMSE 8.110, R² = -0.016, r = +0.055).
  - **`CatBoostRegressor` highlights:** On full Physiology (`P`), nested-CV `catboost_tuned` is the strongest tree/boosting learner (**MAE = 6.978**, RMSE 8.199, **R² = +0.010**, **Pearson r = +0.194**, Spearman r = +0.171), beating XGBoost, LightGBM, RF, and AdaBoost. On `SFP`, `late_catboost_mae` ranks #2 overall (**MAE = 7.008** vs SF 7.126, r = +0.127), while early-fusion `catboost_mae` shifts from SF 7.244 to SFP 7.171.
- **Error Deviation (`SFP` minus `SF`, negative = physiology lowers error):**
  - Across all **29 learners** (20 early-fusion + 7 late-fusion + 2 nested stacking): mean **ΔMAE = -0.072** STAI points (median -0.082, range -0.322 to +0.395; mean ΔRMSE = -0.039). Only **1 of 29** unadjusted 95% CIs exclude zero (min Wilcoxon p = 0.039), and **0 of 29 survive Holm correction** (min Holm p = 1.000).
  - Across **20 same-learner early-fusion models**: mean **ΔMAE = -0.064** (range -0.322 to +0.395), **0 of 20** 95% CIs exclude zero (min Wilcoxon p = 0.080).
  - **Late-fusion shrinkage control audit:** Replacing the physiology model with the constant training mean (`SFc = (S + F + train_mean)/3`) accounts for more than half of late-fusion's nominal reduction; **0 of 7** late-fusion models beat `SFc` with a 95% CI excluding zero.
  - **Cardiac-only (`SFH`) vs `SF`** (20 early-fusion models): mean **ΔMAE = -0.005** (range -0.121 to +0.120, 0 CIs below zero, min Wilcoxon p = 0.162).
  - **Constant-baseline benchmark:** **80 of 167** configurations have lower MAE than the training mean (0 CIs below zero), and **0 of 167** beat the MAE-optimal training median (6.877).
- **Original Paper Reproduction (Bussolan et al., 2025, Table I):**
  - **Voice** reproduces closely under literal per-subject min-max LOSO: RF **0.338 +/- 0.063** (paper: `0.32 ± 0.08`), AB **0.336 +/- 0.062** (paper: `0.33 ± 0.08`), XGB **0.362 +/- 0.069** (paper: `0.34 ± 0.07`), CatBoost **0.341 +/- 0.067** — all indistinguishable from the no-model training-mean baseline (**0.336 +/- 0.074**).
  - **Physio** does **not** reproduce the paper's `0.20 ± 0.09`: on the public Zenodo v2 release (`18668043`, 2,821 windows, 52 subjects, 259 features, raw STAI mean 33.89 / max 76 vs paper's reported mean 31.86 / max 55.00 / 250 features), literal LOSO gives RF **0.319 +/- 0.063**, AB **0.317 +/- 0.062**, XGB **0.347 +/- 0.073**, CatBoost **0.324 +/- 0.066** against the training-mean baseline **0.310 +/- 0.059**.
- **Pilot-Compatible Public-Data Models (`saved_models/`):** 9 heart-only models (including `catboost_mae` and `catboost_rmse`) trained strictly on all **792 public physiology recordings (52 subjects)** using the exact **72 overlapping `HRV_*` features**, exported with `predict_pilot.py` and verified by `@verifier`.

## 2. Dataset Audit & STAI-Y1 Variance Structure

- **Source:** Public MultiPhysio-HRC Zenodo release (`features.zip`, Zenodo record 18668043). Rebuilt independently in `build_table_v4.py` and verified against `v3/table_v3.pkl` (**399,996 feature cells compared, 0 differing; identical index and STAI labels**).
- **Sample sizes:** 809 deduplicated label rows (30 ambiguous duplicate-key rows dropped); **792 recordings from 52 participants** have valid physiology; **542 recordings from 49 participants** have complete Speech + Face + Physiology (1–17 recordings/subject, median 11; 47 subjects with ≥3 recordings).
- **Modalities & feature counts:** Speech `S` = **439** acoustic features (400 MFCC summaries + 25 formant + 14 pitch/voice-quality); Face `F` = **40** AU mean/SD features (20 AUs); Physiology `P` = **259** non-empty features (**72 HRV**, 137 EDA, 16 EMG, 34 RESP/RRV; 5 all-missing columns dropped); Heart-only `H` = **72** `HRV_*` features. Combined sets: `SF` = **479**, `SFH` = **551**, `SFP` = **738**.
- **STAI-Y1 distribution (complete cohort):** Mean **33.91**, SD **8.65**, Median **32**, IQR **28–38**, Range **20–76** (right-skewed).
- **Variance decomposition:** Between-subject SD of participant means = **7.20** (**51.1%** of total STAI variance), mean within-subject SD = **5.29** (**48.9%**). Because more than half of STAI variance is stable between-person baseline offset, unseen-subject regression faces a strict floor without per-user calibration.

### Task-Level STAI-Y1 Summary (Complete Multimodal Cohort, n = 542)

| Task | Recordings | Subjects | Mean STAI | SD | Median | IQR |
|---|---:|---:|---:|---:|---:|---|
| `n-back` | 38 | 38 | 41.58 | 11.57 | 39.0 | 33.8–47.8 |
| `mat` | 32 | 32 | 40.09 | 10.82 | 38.5 | 33.0–44.0 |
| `stroophard` | 39 | 39 | 38.82 | 10.63 | 37.0 | 31.0–45.5 |
| `stroopeasy` | 36 | 36 | 35.97 | 8.49 | 35.0 | 29.0–41.2 |
| `cobot-task` | 130 | 30 | 33.95 | 7.31 | 32.0 | 29.0–39.0 |
| `hanoi` | 34 | 34 | 33.68 | 8.19 | 34.0 | 29.2–36.8 |
| `rest` | 65 | 44 | 30.75 | 5.09 | 31.0 | 27.0–34.0 |
| `manual-task` | 143 | 33 | 30.66 | 6.36 | 30.0 | 26.0–34.5 |
| `meditation` | 25 | 25 | 30.60 | 8.10 | 29.0 | 25.0–36.0 |

## 3. Original Paper Reproduction Audit (Bussolan et al., 2025)

> **Protocol note:** Bussolan et al. (2025, arXiv:2510.00703v1 Table I / *Robotics* 14(12):184 Table 2) apply **per-subject min-max normalization to both features and STAI labels** before Leave-One-Subject-Out (LOSO) CV. Because normalizing held-out test labels requires knowing the unseen participant's minimum and maximum STAI score, this protocol is **non-deployable** and is reproduced strictly for literature verification. In v4 (`paper_repro_v4.py`), missing-value median imputation was tightened to run strictly inside each LOSO training fold (zero imputation leakage).

### Window-Level STAI-Y1 Reproduction (Per-Subject Min-Max RMSE, Mean ± SD Across Subjects)

| Modality | Dataset Scope | Metric / Model | Paper Table I | v4 Verified LOSO (Zero Imp. Leak) | Pooled r | Diagnostic Leaky 10-Fold |
|---|---|---|---|---|---:|---|
| **Physio** | 2,821 win / 52 subj / 259 feat | Training-Mean Baseline (no signals) | *(not reported)* | **0.310 +/- 0.059** | — | — |
| **Physio** | 2,821 win / 52 subj / 259 feat | Task-Identity Only (RF, no signals) | *(not reported)* | **0.282 +/- 0.069** | — | — |
| **Physio** | 2,821 win / 52 subj / 259 feat | `RF` | `0.20 +/- 0.09` | **0.319 +/- 0.063** | -0.005 | 0.263 +/- 0.059 |
| **Physio** | 2,821 win / 52 subj / 259 feat | `AB` | `0.20 +/- 0.09` | **0.317 +/- 0.062** | +0.013 | 0.299 +/- 0.052 |
| **Physio** | 2,821 win / 52 subj / 259 feat | `XGB` | `0.23 +/- 0.09` | **0.347 +/- 0.073** | -0.039 | 0.272 +/- 0.062 |
| **Physio** | 2,821 win / 52 subj / 259 feat | `CatBoost` | *(new in v4)* | **0.324 +/- 0.066** | -0.058 | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | Training-Mean Baseline (no signals) | *(not reported)* | **0.336 +/- 0.074** | — | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | Task-Identity Only (RF, no signals) | *(not reported)* | **0.300 +/- 0.096** | — | — |
| **Voice** | 15,885 win / 47 subj / 439 feat | `RF` | `0.32 +/- 0.08` | **0.338 +/- 0.063** | +0.091 | 0.270 +/- 0.093 |
| **Voice** | 15,885 win / 47 subj / 439 feat | `AB` | `0.33 +/- 0.08` | **0.336 +/- 0.062** | +0.077 | 0.323 +/- 0.065 |
| **Voice** | 15,885 win / 47 subj / 439 feat | `XGB` | `0.34 +/- 0.07` | **0.362 +/- 0.069** | +0.066 | 0.273 +/- 0.104 |
| **Voice** | 15,885 win / 47 subj / 439 feat | `CatBoost` | *(new in v4)* | **0.341 +/- 0.067** | +0.053 | — |
| **EEG** | *(not in public `features.zip`)* | `RF / AB / XGB` | `0.32 / 0.30 / 0.32` | *(unavailable publicly)* | — | — |

### Forensic Diagnostics on the Physio Discrepancy (`0.20 ± 0.09` vs `0.319 ± 0.063`)

1. **Dataset release difference:** The paper reports STAI mean `31.86`, max `55.00`, 55 Day-1 subjects, and `n = 250` Physio features, whereas the released Zenodo v2 archive (`18668043`, published after v1 `17225571` was retracted) contains 52 labelled subjects, STAI window mean `33.89`, max `76`, and `259` non-empty Physio features.
2. **STAI ≤ 55 participant subset check (38 subjects, 2143 windows, raw mean 32.26, max 55):** Restricting to participants with max STAI ≤ 55 still yields RF LOSO **0.324 +/- 0.061** vs baseline **0.310 +/- 0.061** — ruling out high-STAI outliers as the cause.
3. **Alternative target-scaling diagnostics (Physio LOSO RF vs training-mean baseline):**
   - Global min-max `(y - 20) / (76 - 20)`: baseline **0.154 +/- 0.076**, RF **0.166 +/- 0.072**
   - Theoretical STAI range `(y - 20) / 60`: baseline **0.144 +/- 0.071**, RF **0.155 +/- 0.068**
   - Divide by max `y / 76`: baseline **0.114 +/- 0.056**, RF **0.122 +/- 0.054**
   Notice that global scaling naturally produces RMSE ≈ `0.14–0.16`, whereas per-subject min-max scaling produces a no-model baseline RMSE of `0.310` — and random 10-fold CV across windows (non-subject-grouped) drops RF RMSE from `0.319` to `0.263`.
4. **NASA-TLX Physio sanity check (2,821 windows, 52 subjects):** Training-mean baseline **0.302 +/- 0.061**, Task-ID RF **0.219 +/- 0.083**, RF **0.298 +/- 0.064** (r = +0.091), AB **0.295 +/- 0.062** (r = +0.117), XGB **0.313 +/- 0.070** (r = +0.115), CatBoost **0.294 +/- 0.064** (r = +0.147) vs paper's `0.19 ± 0.08`. Unlike STAI (r ≈ 0), NASA-TLX shows positive within-subject physiological correlation (up to r = +0.147 with CatBoost, beating the 0.302 baseline), confirming feature alignment and pipeline integrity.

### Recording-Level Paper Regime Across All 7 Modalities (47 Subjects, 540 Recordings, Non-Deployable)

Training-mean baseline RMSE: **0.343 +/- 0.055** (0–1 per-subject min-max units).

| Modality | Features | RF RMSE (r) | AB RMSE (r) | XGB RMSE (r) | CatBoost RMSE (r) |
|---|---:|---|---|---|---|
| `S` | 439 | 0.343 +/- 0.062 (+0.11) | 0.351 +/- 0.067 (+0.11) | 0.341 +/- 0.058 (+0.19) | 0.342 +/- 0.062 (+0.15) |
| `F` | 40 | 0.330 +/- 0.068 (+0.25) | 0.339 +/- 0.068 (+0.17) | 0.350 +/- 0.082 (+0.20) | 0.327 +/- 0.073 (+0.27) |
| `P` | 259 | 0.348 +/- 0.058 (+0.01) | 0.350 +/- 0.067 (+0.04) | 0.383 +/- 0.077 (-0.07) | 0.350 +/- 0.064 (+0.04) |
| `H` | 72 | 0.344 +/- 0.061 (+0.07) | 0.347 +/- 0.054 (+0.02) | 0.371 +/- 0.070 (-0.01) | 0.346 +/- 0.057 (+0.07) |
| `SF` | 479 | 0.336 +/- 0.066 (+0.19) | 0.342 +/- 0.071 (+0.18) | 0.352 +/- 0.069 (+0.17) | 0.334 +/- 0.068 (+0.21) |
| `SFH` | 551 | 0.340 +/- 0.066 (+0.15) | 0.342 +/- 0.066 (+0.17) | 0.359 +/- 0.075 (+0.09) | 0.336 +/- 0.068 (+0.21) |
| `SFP` | 738 | 0.337 +/- 0.065 (+0.16) | 0.346 +/- 0.075 (+0.15) | 0.362 +/- 0.070 (+0.07) | 0.334 +/- 0.064 (+0.20) |

## 4. Primary Deployable Multimodal LOSO Benchmark (Raw STAI 20–80 Scale)

All **49 complete-modality participants (542 recordings)** evaluated on identical Leave-One-Subject-Out folds. Imputation, scaling, +/-5 SD clipping, feature selection, target scaling (MLP), stacking meta-learners, and inner 5-fold `GroupKFold` hyperparameter tuning run **strictly inside each outer training fold**.

- **Training-mean baseline (participant-balanced):** MAE = **7.140**, RMSE = **8.213**
- **Training-median baseline (MAE-optimal constant):** MAE = **6.877**, RMSE = **8.102**

### Per-Subject Mean MAE Across All 7 Modality Sets (STAI Points, Lower is Better)

| Model | S (439) | F (40) | P (259) | H (72) | SF (479) | SFH (551) | SFP (738) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `late_svr` | — | — | — | — | 6.986 | 6.957 | 6.961 |
| **`late_catboost_mae`** | — | — | — | — | 7.126 | 6.991 | 7.008 |
| `svr` | 7.009 | 6.998 | 6.966 | 6.996 | 6.999 | 7.041 | 7.018 |
| `late_ridge` | — | — | — | — | 7.109 | 7.050 | 7.027 |
| `late_lgbm_l1` | — | — | — | — | 7.153 | 7.013 | 7.030 |
| `knn` | 7.034 | 7.026 | 6.993 | 6.935 | 7.068 | 7.077 | 7.030 |
| `ridge` | 7.127 | 7.137 | 6.996 | 6.999 | 7.106 | 7.054 | 7.039 |
| `hgb_l1` | 7.151 | 7.366 | 7.054 | 7.100 | 7.226 | 7.134 | 7.040 |
| **`late_catboost_rmse`** | — | — | — | — | 7.215 | 7.080 | 7.047 |
| `stack_ridge` | — | — | — | — | 7.088 | 7.127 | 7.047 |
| `lgbm_l1` | 7.236 | 7.312 | 7.064 | 7.133 | 7.249 | 7.156 | 7.061 |
| `late_xgb_l1` | — | — | — | — | 7.164 | 7.012 | 7.062 |
| `ada` | 7.207 | 7.409 | 7.101 | 7.126 | 7.272 | 7.181 | 7.079 |
| `huber` | 7.005 | 6.973 | 7.047 | 7.038 | 7.021 | 7.070 | 7.082 |
| **`stack_catboost_mae`** | — | — | — | — | 7.114 | 7.144 | 7.088 |
| `enet` | 7.095 | 7.055 | 7.026 | 7.003 | 7.162 | 7.131 | 7.119 |
| `kbest_ridge` | 7.333 | 7.123 | 7.314 | 7.000 | 7.215 | 7.094 | 7.140 |
| **`catboost_tuned`** | 7.247 | 7.343 | 6.978 | 7.086 | 7.250 | 7.313 | 7.146 |
| **`catboost_mae`** | 7.144 | 7.287 | 7.008 | 7.040 | 7.244 | 7.197 | 7.171 |
| `xgb_l1` | 7.215 | 7.372 | 7.159 | 7.117 | 7.237 | 7.295 | 7.190 |
| `late_rf` | — | — | — | — | 7.298 | 7.150 | 7.191 |
| `extratrees` | 7.413 | 7.269 | 7.141 | 7.171 | 7.376 | 7.339 | 7.288 |
| **`catboost_rmse`** | 7.340 | 7.371 | 7.047 | 7.098 | 7.405 | 7.526 | 7.291 |
| `bayesridge` | 7.366 | 7.470 | 7.177 | 7.019 | 7.443 | 7.359 | 7.307 |
| `mlp_reg` | 7.360 | 7.084 | 6.991 | 6.988 | 7.350 | 7.329 | 7.415 |
| `lgbm` | 7.584 | 7.824 | 7.408 | 7.279 | 7.749 | 7.782 | 7.427 |
| `rf` | 7.493 | 7.399 | 7.291 | 7.211 | 7.425 | 7.496 | 7.440 |
| `xgb` | 7.649 | 7.718 | 7.427 | 7.233 | 7.688 | 7.723 | 7.523 |
| `pls` | 7.537 | 7.056 | 7.181 | 6.997 | 7.472 | 7.565 | 7.867 |

### Full Metrics for `SF` (Speech+Face) and `SFP` (Speech+Face+Physiology) — Top & CatBoost Models

| Modality | Model | MAE ± SD | RMSE ± SD | Pooled R² | Pearson r (95% CI) | Spearman r | Within-Subj r |
|---|---|---:|---:|---:|---|---:|---:|
| `SF` | `late_svr` | 6.986 ± 4.21 | 8.137 ± 4.72 | -0.025 | +0.003 [-0.11, +0.12] | -0.029 | +0.219 |
| `SF` | `svr` | 6.999 ± 4.13 | 8.162 ± 4.66 | -0.036 | -0.059 [-0.18, +0.09] | -0.074 | +0.173 |
| `SF` | `huber` | 7.021 ± 4.16 | 8.174 ± 4.72 | -0.046 | -0.273 [-0.45, -0.16] | -0.470 | +0.202 |
| `SF` | `knn` | 7.068 ± 3.87 | 8.200 ± 4.36 | -0.027 | -0.014 [-0.12, +0.09] | -0.012 | +0.099 |
| `SF` | `stack_ridge` | 7.088 ± 4.01 | 8.181 ± 4.52 | -0.031 | -0.418 [-0.55, -0.30] | -0.594 | n/a |
| `SF` | `ridge` | 7.106 ± 3.98 | 8.184 ± 4.46 | -0.027 | -0.048 [-0.15, +0.08] | -0.059 | +0.223 |
| `SF` | `late_ridge` | 7.109 ± 4.05 | 8.189 ± 4.52 | -0.030 | -0.113 [-0.23, +0.02] | -0.141 | +0.233 |
| `SF` | **`stack_catboost_mae`** | 7.114 ± 4.07 | 8.205 ± 4.55 | -0.030 | -0.130 [-0.26, -0.01] | -0.189 | +0.143 |
| `SF` | **`late_catboost_mae`** | 7.126 ± 4.26 | 8.229 ± 4.72 | -0.037 | +0.044 [-0.08, +0.16] | +0.021 | +0.208 |
| `SF` | `late_lgbm_l1` | 7.153 ± 4.31 | 8.281 ± 4.79 | -0.042 | +0.034 [-0.08, +0.14] | +0.021 | +0.189 |
| `SF` | **`late_catboost_rmse`** | 7.215 ± 4.15 | 8.322 ± 4.55 | -0.037 | +0.040 [-0.06, +0.14] | +0.018 | +0.184 |
| `SF` | `hgb_l1` | 7.226 ± 4.11 | 8.426 ± 4.57 | -0.064 | +0.008 [-0.10, +0.12] | -0.010 | +0.116 |
| `SF` | `xgb_l1` | 7.237 ± 4.02 | 8.392 ± 4.48 | -0.068 | -0.007 [-0.12, +0.11] | -0.031 | +0.136 |
| `SF` | **`catboost_mae`** | 7.244 ± 4.24 | 8.384 ± 4.73 | -0.066 | -0.027 [-0.14, +0.09] | -0.052 | +0.171 |
| `SF` | `lgbm_l1` | 7.249 ± 4.24 | 8.377 ± 4.69 | -0.062 | +0.003 [-0.10, +0.11] | -0.018 | +0.184 |
| `SF` | **`catboost_tuned`** | 7.250 ± 4.16 | 8.441 ± 4.65 | -0.079 | -0.049 [-0.15, +0.06] | -0.066 | +0.098 |
| `SF` | `ada` | 7.272 ± 4.27 | 8.400 ± 4.55 | -0.040 | +0.075 [-0.01, +0.18] | +0.068 | +0.150 |
| `SF` | `mlp_reg` | 7.350 ± 3.65 | 8.476 ± 4.02 | -0.076 | +0.061 [-0.05, +0.17] | +0.054 | +0.183 |
| `SF` | `extratrees` | 7.376 ± 4.11 | 8.473 ± 4.43 | -0.059 | +0.037 [-0.08, +0.16] | +0.032 | +0.148 |
| `SF` | **`catboost_rmse`** | 7.405 ± 4.20 | 8.502 ± 4.56 | -0.075 | +0.003 [-0.10, +0.12] | -0.024 | +0.186 |
| `SF` | `rf` | 7.425 ± 3.97 | 8.558 ± 4.26 | -0.073 | +0.021 [-0.08, +0.14] | +0.005 | +0.133 |
| `SFP` | `late_svr` | 6.961 ± 4.23 | 8.110 ± 4.73 | -0.016 | +0.055 [-0.07, +0.17] | +0.026 | +0.125 |
| `SFP` | **`late_catboost_mae`** | 7.008 ± 4.33 | 8.121 ± 4.78 | -0.003 | +0.127 [-0.02, +0.26] | +0.098 | +0.191 |
| `SFP` | `svr` | 7.018 ± 4.12 | 8.176 ± 4.63 | -0.030 | -0.010 [-0.12, +0.10] | -0.035 | +0.094 |
| `SFP` | `late_ridge` | 7.027 ± 4.06 | 8.116 ± 4.51 | -0.003 | +0.044 [-0.07, +0.15] | +0.006 | +0.133 |
| `SFP` | `late_lgbm_l1` | 7.030 ± 4.32 | 8.154 ± 4.78 | +0.000 | +0.125 [-0.01, +0.25] | +0.106 | +0.159 |
| `SFP` | `knn` | 7.030 ± 3.96 | 8.165 ± 4.41 | -0.012 | +0.048 [-0.07, +0.16] | +0.039 | +0.055 |
| `SFP` | `ridge` | 7.039 ± 4.01 | 8.135 ± 4.45 | -0.006 | +0.058 [-0.04, +0.16] | +0.028 | +0.182 |
| `SFP` | `hgb_l1` | 7.040 ± 4.45 | 8.229 ± 4.88 | -0.011 | +0.137 [-0.05, +0.30] | +0.119 | +0.100 |
| `SFP` | **`late_catboost_rmse`** | 7.047 ± 4.19 | 8.160 ± 4.58 | +0.012 | +0.134 [+0.02, +0.24] | +0.096 | +0.126 |
| `SFP` | `stack_ridge` | 7.047 ± 4.05 | 8.142 ± 4.50 | -0.008 | +0.019 [-0.12, +0.16] | +0.005 | n/a |
| `SFP` | `lgbm_l1` | 7.061 ± 4.36 | 8.235 ± 4.80 | -0.007 | +0.146 [-0.03, +0.30] | +0.131 | +0.106 |
| `SFP` | `ada` | 7.079 ± 4.04 | 8.289 ± 4.42 | -0.024 | +0.097 [-0.02, +0.22] | +0.073 | +0.118 |
| `SFP` | `huber` | 7.082 ± 4.14 | 8.230 ± 4.63 | -0.038 | -0.004 [-0.15, +0.12] | -0.114 | +0.175 |
| `SFP` | **`stack_catboost_mae`** | 7.088 ± 4.14 | 8.205 ± 4.55 | -0.013 | +0.029 [-0.13, +0.17] | +0.023 | +0.032 |
| `SFP` | **`catboost_tuned`** | 7.146 ± 4.30 | 8.291 ± 4.76 | -0.024 | +0.110 [-0.05, +0.25] | +0.093 | +0.114 |
| `SFP` | **`catboost_mae`** | 7.171 ± 4.31 | 8.330 ± 4.76 | -0.033 | +0.083 [-0.08, +0.22] | +0.073 | +0.096 |
| `SFP` | `xgb_l1` | 7.190 ± 4.36 | 8.351 ± 4.81 | -0.038 | +0.063 [-0.09, +0.20] | +0.054 | +0.097 |
| `SFP` | `extratrees` | 7.288 ± 4.10 | 8.446 ± 4.48 | -0.051 | +0.051 [-0.08, +0.16] | +0.020 | +0.041 |
| `SFP` | **`catboost_rmse`** | 7.291 ± 4.21 | 8.452 ± 4.61 | -0.050 | +0.061 [-0.07, +0.19] | +0.031 | +0.109 |
| `SFP` | `mlp_reg` | 7.415 ± 3.70 | 8.637 ± 4.07 | -0.105 | +0.078 [-0.03, +0.17] | +0.061 | +0.134 |
| `SFP` | `rf` | 7.440 ± 4.14 | 8.622 ± 4.53 | -0.107 | -0.034 [-0.19, +0.11] | -0.050 | +0.065 |

## 5. Error Deviation: Speech + Face COMBINED vs Speech + Face + Physiology COMBINED

Paired per-participant error difference `Δ = Metric(SFP) - Metric(SF)` across all 49 held-out participants (negative ΔMAE / ΔRMSE indicates physiology lowers error; 95% CIs from 10,000 participant bootstrap resamples; two-sided Wilcoxon signed-rank test with Holm-Bonferroni correction across the 29 models).

| Model | MAE (SF) | MAE (SFP) | ΔMAE [95% CI] | % ΔMAE | ΔRMSE [95% CI] | ΔR² | Δr | Wilcoxon p | Holm p | SFP Better (/49) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| `lgbm` | 7.749 | 7.427 | -0.321 [-0.687, +0.037] | -4.15% | -0.207 [-0.606, +0.189] | +0.066 | +0.079 | 0.080 | 1.000 | 29/49 |
| `ada` | 7.272 | 7.079 | -0.193 [-0.456, +0.057] | -2.65% | -0.112 [-0.397, +0.154] | +0.015 | +0.022 | 0.159 | 1.000 | 27/49 |
| `lgbm_l1` | 7.249 | 7.061 | -0.188 [-0.487, +0.111] | -2.59% | -0.143 [-0.461, +0.171] | +0.055 | +0.143 | 0.299 | 1.000 | 28/49 |
| `hgb_l1` | 7.226 | 7.040 | -0.187 [-0.499, +0.134] | -2.58% | -0.197 [-0.527, +0.134] | +0.053 | +0.128 | 0.239 | 1.000 | 31/49 |
| **`late_catboost_rmse`** | 7.215 | 7.047 | -0.169 [-0.322, -0.019] | -2.34% | -0.162 [-0.322, -0.006] | +0.049 | +0.094 | 0.039 | 1.000 | 34/49 |
| `xgb` | 7.688 | 7.523 | -0.164 [-0.483, +0.165] | -2.14% | -0.056 [-0.401, +0.306] | +0.027 | +0.020 | 0.235 | 1.000 | 27/49 |
| `bayesridge` | 7.443 | 7.307 | -0.136 [-0.483, +0.192] | -1.82% | +0.002 [-0.355, +0.350] | +0.005 | +0.076 | 0.650 | 1.000 | 26/49 |
| `late_lgbm_l1` | 7.153 | 7.030 | -0.123 [-0.258, +0.010] | -1.72% | -0.127 [-0.270, +0.017] | +0.042 | +0.091 | 0.108 | 1.000 | 27/49 |
| **`late_catboost_mae`** | 7.126 | 7.008 | -0.118 [-0.251, +0.016] | -1.65% | -0.108 [-0.250, +0.036] | +0.034 | +0.082 | 0.082 | 1.000 | 31/49 |
| **`catboost_rmse`** | 7.405 | 7.291 | -0.115 [-0.377, +0.145] | -1.55% | -0.049 [-0.335, +0.244] | +0.025 | +0.058 | 0.401 | 1.000 | 24/49 |
| `late_rf` | 7.298 | 7.191 | -0.107 [-0.290, +0.073] | -1.47% | -0.098 [-0.279, +0.087] | +0.022 | +0.022 | 0.308 | 1.000 | 25/49 |
| **`catboost_tuned`** | 7.250 | 7.146 | -0.104 [-0.383, +0.189] | -1.43% | -0.150 [-0.424, +0.131] | +0.054 | +0.159 | 0.418 | 1.000 | 26/49 |
| `late_xgb_l1` | 7.164 | 7.062 | -0.101 [-0.246, +0.044] | -1.42% | -0.107 [-0.255, +0.045] | +0.034 | +0.064 | 0.145 | 1.000 | 30/49 |
| `extratrees` | 7.376 | 7.288 | -0.088 [-0.336, +0.165] | -1.19% | -0.028 [-0.285, +0.256] | +0.008 | +0.015 | 0.547 | 1.000 | 26/49 |
| `late_ridge` | 7.109 | 7.027 | -0.082 [-0.196, +0.022] | -1.15% | -0.073 [-0.187, +0.037] | +0.027 | +0.157 | 0.212 | 1.000 | 29/49 |
| `kbest_ridge` | 7.215 | 7.140 | -0.075 [-0.324, +0.181] | -1.03% | -0.032 [-0.293, +0.237] | +0.023 | +0.109 | 0.333 | 1.000 | 30/49 |
| **`catboost_mae`** | 7.244 | 7.171 | -0.073 [-0.334, +0.191] | -1.01% | -0.054 [-0.336, +0.229] | +0.033 | +0.110 | 0.353 | 1.000 | 30/49 |
| `ridge` | 7.106 | 7.039 | -0.067 [-0.199, +0.057] | -0.94% | -0.049 [-0.185, +0.082] | +0.021 | +0.106 | 0.622 | 1.000 | 24/49 |
| `xgb_l1` | 7.237 | 7.190 | -0.047 [-0.321, +0.256] | -0.65% | -0.040 [-0.337, +0.275] | +0.030 | +0.071 | 0.496 | 1.000 | 30/49 |
| `enet` | 7.162 | 7.119 | -0.043 [-0.239, +0.150] | -0.61% | -0.029 [-0.225, +0.168] | +0.030 | +0.338 | 0.642 | 1.000 | 25/49 |
| `stack_ridge` | 7.088 | 7.047 | -0.041 [-0.172, +0.096] | -0.57% | -0.039 [-0.177, +0.103] | +0.023 | +0.437 | 0.341 | 1.000 | 27/49 |
| `knn` | 7.068 | 7.030 | -0.038 [-0.190, +0.120] | -0.54% | -0.034 [-0.184, +0.122] | +0.015 | +0.062 | 0.672 | 1.000 | 26/49 |
| **`stack_catboost_mae`** | 7.114 | 7.088 | -0.027 [-0.145, +0.108] | -0.37% | +0.000 [-0.125, +0.144] | +0.017 | +0.159 | 0.172 | 1.000 | 29/49 |
| `late_svr` | 6.986 | 6.961 | -0.025 [-0.102, +0.064] | -0.36% | -0.027 [-0.115, +0.074] | +0.009 | +0.052 | 0.243 | 1.000 | 28/49 |
| `rf` | 7.425 | 7.440 | +0.015 [-0.285, +0.341] | +0.20% | +0.064 [-0.255, +0.435] | -0.034 | -0.054 | 0.867 | 1.000 | 24/49 |
| `svr` | 6.999 | 7.018 | +0.019 [-0.072, +0.105] | +0.27% | +0.014 [-0.084, +0.107] | +0.006 | +0.049 | 0.390 | 1.000 | 22/49 |
| `huber` | 7.021 | 7.082 | +0.061 [-0.096, +0.222] | +0.87% | +0.056 [-0.114, +0.232] | +0.009 | +0.270 | 0.752 | 1.000 | 25/49 |
| `mlp_reg` | 7.350 | 7.415 | +0.064 [-0.232, +0.362] | +0.88% | +0.161 [-0.168, +0.492] | -0.029 | +0.017 | 0.643 | 1.000 | 23/49 |
| `pls` | 7.472 | 7.867 | +0.395 [-0.148, +0.947] | +5.29% | +0.498 [-0.082, +1.094] | -0.083 | +0.001 | 0.281 | 1.000 | 22/49 |

### Late-Fusion Shrinkage Control Audit (`SFP` vs `SFc = (S + F + train_mean)/3`)

Because 3-way late fusion averages three models (`S, F, P`) whereas `SF` averages two (`S, F`), averaging with any low-variance estimator shrinks variance toward the mean. Replacing `P` with the zero-physiology constant training mean (`SFc`) isolates genuine physiological gain:

| Late-Fusion Model | MAE (SF) | MAE (SFc, no physio) | MAE (SFP) | SFP − SFc [95% CI] | Wilcoxon p | Holm p |
|---|---:|---:|---:|---|---:|---:|
| **`late_catboost_rmse`** | 7.215 | 7.134 | 7.047 | -0.087 [-0.210, +0.037] | 0.137 | 0.884 |
| `late_ridge` | 7.109 | 7.111 | 7.027 | -0.084 [-0.185, +0.012] | 0.126 | 0.884 |
| `late_svr` | 6.986 | 7.008 | 6.961 | -0.047 [-0.168, +0.079] | 0.343 | 1.000 |
| **`late_catboost_mae`** | 7.126 | 7.051 | 7.008 | -0.043 [-0.174, +0.093] | 0.459 | 1.000 |
| `late_lgbm_l1` | 7.153 | 7.071 | 7.030 | -0.041 [-0.168, +0.088] | 0.560 | 1.000 |
| `late_xgb_l1` | 7.164 | 7.079 | 7.062 | -0.016 [-0.144, +0.120] | 0.521 | 1.000 |
| `late_rf` | 7.298 | 7.186 | 7.191 | +0.005 [-0.138, +0.155] | 0.790 | 1.000 |

## 6. Serialized Public-Data-Only Heart/HRV Models for Pilot Inference (`saved_models/`)

Coordinated with `@pilot-data` (#6, #8): all 10 pilot participants share the exact **72 non-empty `HRV_*` features** (`HRV_MeanNN`..`HRV_LZC`, 100% overlap, 0 missing). Nine models were LOSO-validated and fit strictly on all **792 public MultiPhysio-HRC recordings (52 subjects)** with zero pilot data.

- Public baselines (52-subject LOSO): `public_mean` (34.96) MAE = **7.480**; `public_median` (32.0) MAE = **7.352**.

| Saved Model | Artifact | 52-Subj Public LOSO MAE ± SD | LOSO RMSE | Pooled R² | Pred Range |
|---|---|---:|---:|---:|---|
| **`catboost_mae`** | `catboost_mae.joblib` | 7.615 ± 3.40 | 9.307 | -0.120 | [23.8, 41.3] |
| **`catboost_rmse`** | `catboost_rmse.joblib` | 7.609 ± 3.13 | 9.273 | -0.092 | [26.3, 47.9] |
| `svr` | `svr.joblib` | 7.456 ± 3.61 | 9.096 | -0.091 | [28.5, 36.0] |
| `ridge` | `ridge.joblib` | 7.454 ± 3.29 | 8.927 | -0.033 | [33.2, 36.2] |
| `enet` | `enet.joblib` | 7.423 ± 3.27 | 8.879 | -0.022 | [34.0, 36.0] |
| `huber` | `huber.joblib` | 7.359 ± 3.47 | 8.940 | -0.045 | [32.5, 36.0] |
| `lgbm_l1` | `lgbm_l1.joblib` | 7.672 ± 3.33 | 9.364 | -0.125 | [24.3, 42.9] |
| `rf` | `rf.joblib` | 7.710 ± 3.03 | 9.382 | -0.106 | [24.7, 51.1] |
| `knn` | `knn.joblib` | 7.479 ± 3.30 | 9.077 | -0.060 | [29.2, 39.1] |

## 7. Deliverables & Reproducibility Manifest (`stai_models/v4/`)

- `common_v4.py` & `build_table_v4.py` → `table_v4.pkl`, `dataset_audit_v4.json`
- `paper_repro_v4.py` → `paper_repro_verified.json`, `paper_repro_v4.log`
- `train_multimodal_v4.py` → `preds/*.npy` (183 prediction vectors), `preds/rows.csv`, `train_multimodal_v4.log`
- `evaluate_v4.py` → `results_v4.csv`, `modality_comparison_v4.csv`, `summary_facts_v4.json`, `oof/oof_predictions_v4.csv`, `oof/per_subject_mae_v4.csv`, `oof/per_subject_rmse_v4.csv`
- `export_pilot_models_v4.py` → `saved_models/*.joblib` (9 public-data models), `saved_models/model_manifest.json`, `saved_models/heart72_loso_oof.csv`, `saved_models/predict_pilot.py`
- `generate_summary_v4.py` → `RESULTS_SUMMARY.md` (this report)
