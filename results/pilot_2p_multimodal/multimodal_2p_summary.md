# 2-Participant Synchronized Multimodal Pilot Evaluation: Speech+Face (SF) vs Speech+Face+Physiology (SFH)

## 1. Study Context & Extraction Quality

- **Scope**: Dedicated multimodal ablation on the **2 synchronized portal participants** (`P-005` = Participant 1, recorded STAI-analogue `[32, 34, 36]`; `P-007` = Participant 2, recorded STAI-analogue `[33, 35, 35]`) who have simultaneous webcam video, audio, and 250 Hz chest-strap ECG across all 3 structured phases (`baseline`, `task1_neutral`, `task2_stressor`; 6 phase readings total). The broader 10-participant Heart/HRV pilot cohort (`stai_models/v4/pilot/pilot_summary.md`) remains completely untouched.
- **Zero-Leakage Frozen Models**: All 59 models (`S`, `F`, `H`, `SF`, `SFH` — 9 early-fusion + 7 late-fusion architectures including `CatBoostRegressor` MAE & RMSE, `SVR`, `Ridge`, `ElasticNet`, `Huber`, `LightGBM-L1`, `Random Forest`, `kNN`) were frozen in `stai_models/v4/saved_models_multimodal/` trained **strictly on the 542 complete-modality public MultiPhysio-HRC recordings / 49 subjects** (ZERO pilot data used in training, imputation, scaling, or tuning).
- **Synchronized Feature Extraction (`extract_face_speech_2p.py`)**:
  - **Face (`F`, 40 features)**: Py-Feat 2.1.5 `Detectorv1(face_model='retinaface', landmark_model='mobilefacenet', au_model='xgb')` at 2 fps over the exact 175.0 s `[analysis_start, recording_stop]` window (`350` frames/video, `2,100` frames total), matching MultiPhysio-HRC `aus_data.csv` (mean + SD of the exact 20 FACS Action Units `AU01..AU43`).
  - **Speech (`S`, 439 features)**: 16 kHz mono audio (`P-005` portal `.webm`; `P-007` aligned `phone_audio/*.wav`) trimmed to `[analysis_start, recording_stop]` -> Silero VAD (`threshold=0.5, min_speech=100ms, min_silence=400ms`) -> Praat/Parselmouth (`f0`, `HNR`, `Jitter`, `Shimmer`, Burg `F1..F5`) + exact 80-coefficient Slaney MFCC (`sr=16000, n_fft=2048, hop=512, n_mels=128`), aligned to MultiPhysio-HRC `speech_features.csv` exact column conventions (including its verified `Jitter_local`/`Jitter_local_absolute`, `Shimmer_local`/`Shimmer_localdb`, and `*_median`/`*_std` column mappings).
  - **Heart (`H`, 72 features)**: Unmodified 72 `P__HRV_*` features from verified `stai_models/v4/pilot/pilot_features.csv`.

### Per-Phase Multimodal Capture & OOD Audit

| Participant | Phase | Score | Face Det. | Speech Segs (Voiced s) | Mean HR | Face OOD (/40, med \|z\|) | Speech OOD (/439, med \|z\|) | Heart OOD (/72, med \|z\|) |
|---|---|---:|---:|---|---:|---|---|---|
| **Participant 1** (`P-005`) | `baseline` | 32 | 350/350 (100.0%) | 0 (silent -> imputed) | 86.2 | 5/40 (1.50) | SILENT (imputed) | 1/72 (0.81) |
| **Participant 1** (`P-005`) | `task1_neutral` | 34 | 350/350 (100.0%) | 46 (132.9s) | 92.6 | 1/40 (0.52) | 113/439 (1.06) | 1/72 (0.89) |
| **Participant 1** (`P-005`) | `task2_stressor` | 36 | 349/350 (99.7%) | 55 (57.0s) | 89.0 | 1/40 (0.69) | 100/439 (1.34) | 4/72 (0.85) |
| **Participant 2** (`P-007`) | `baseline` | 33 | 349/350 (99.7%) | 26 (92.3s)* | 109.6 | 0/40 (0.40) | 72/439 (1.04) | 15/72 (1.26) |
| **Participant 2** (`P-007`) | `task1_neutral` | 35 | 348/350 (99.4%) | 54 (100.5s) | 109.3 | 1/40 (0.79) | 95/439 (1.02) | 5/72 (1.25) |
| **Participant 2** (`P-007`) | `task2_stressor` | 35 | 350/350 (100.0%) | 58 (80.1s) | 111.4 | 1/40 (0.71) | 112/439 (1.24) | 23/72 (1.32) |

> *Audio protocol transparency*: `P-005 baseline` (quiet sitting) had 0 Silero VAD speech segments; its 439 `S__*` values are `NaN` and imputed by each frozen model's public-training median imputer (zero leakage). Per `P-007/phone_audio/alignment.json`, `P-007` audio was recorded on a backup phone mic (missing first 58 s of baseline) with ambient room conversation audible during `baseline` (marked `*`). We therefore report **both all 6 phases AND the 4 active speaking phases (`task1_neutral` + `task2_stressor`)** throughout.

## 2. Core Comparison: Speech+Face (`SF`) vs Speech+Face+Physiology (`SFH`)

- **All 6 phases (16 paired SF vs SFH models)**:
  - All 16 models: mean **ΔMAE (`SFH − SF`) = `+0.070`** STAI pts (median `+0.121`, range `[-0.338, +0.699]`); mean **ΔRMSE = `+0.084`**.
  - Early fusion (9 models): mean **ΔMAE = `+0.052`** (range `[-0.338, +0.699]`).
  - Late fusion (7 models): mean **ΔMAE = `+0.093`** (range `[-0.225, +0.246]`).
- **4 active speaking phases (`task1_neutral` + `task2_stressor`)**:
  - All 16 models: mean **ΔMAE (`SFH − SF`) = `+0.077`** STAI pts (median `+0.134`, range `[-0.598, +0.631]`); mean **ΔRMSE = `+0.091`**.
  - Early fusion (9 models): mean **ΔMAE = `-0.056`** | Late fusion (7 models): mean **ΔMAE = `+0.247`**.

### Full Paired Error Deviation Table (`SFH − SF`, Negative = Adding Heart Physiology Lowers Error)

| Model | Fusion | All-6 MAE (SF) | All-6 MAE (SFH) | All-6 ΔMAE | All-6 ΔRMSE | Speak-4 MAE (SF) | Speak-4 MAE (SFH) | Speak-4 ΔMAE | Public 49-Subj ΔMAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost (MAE)** | early | 0.93 | 1.63 | **+0.70** | +0.53 | 1.19 | 1.52 | **+0.33** | -0.047 |
| **CatBoost (RMSE)** | early | 1.34 | 1.26 | **-0.08** | -0.10 | 1.11 | 1.49 | **+0.37** | +0.120 |
| **SVR (RBF)** | early | 1.17 | 1.33 | **+0.16** | +0.12 | 1.59 | 1.71 | **+0.12** | +0.042 |
| **Ridge** | early | 1.94 | 1.65 | **-0.30** | -0.28 | 1.94 | 1.58 | **-0.37** | -0.051 |
| **ElasticNet** | early | 1.20 | 1.20 | **+0.00** | +0.00 | 1.09 | 1.09 | **+0.00** | -0.031 |
| **Huber** | early | 1.75 | 1.66 | **-0.09** | -0.14 | 2.40 | 2.19 | **-0.21** | +0.049 |
| **LightGBM (L1)** | early | 1.34 | 1.48 | **+0.14** | +0.30 | 1.63 | 1.32 | **-0.31** | -0.093 |
| **Random Forest** | early | 2.13 | 1.79 | **-0.34** | -0.42 | 2.27 | 1.67 | **-0.60** | +0.071 |
| **kNN** | early | 1.79 | 2.07 | **+0.27** | +0.26 | 1.62 | 1.76 | **+0.14** | +0.008 |
| **Late CatBoost (MAE)** | late | 1.41 | 1.45 | **+0.04** | +0.01 | 1.90 | 1.92 | **+0.02** | -0.135 |
| **Late CatBoost (RMSE)** | late | 0.79 | 1.00 | **+0.21** | +0.23 | 0.64 | 1.01 | **+0.37** | -0.136 |
| **Late SVR (RBF)** | late | 1.22 | 1.33 | **+0.12** | +0.11 | 1.52 | 1.70 | **+0.18** | -0.029 |
| **Late Ridge** | late | 1.61 | 1.74 | **+0.13** | +0.23 | 1.58 | 2.14 | **+0.56** | -0.059 |
| **Late ElasticNet** | late | 1.20 | 1.34 | **+0.14** | +0.15 | 1.09 | 1.44 | **+0.35** | -0.032 |
| **Late LightGBM (L1)** | late | 1.26 | 1.51 | **+0.25** | +0.35 | 1.42 | 2.06 | **+0.63** | -0.140 |
| **Late Random Forest** | late | 0.86 | 0.64 | **-0.22** | -0.01 | 0.88 | 0.50 | **-0.38** | -0.148 |

## 3. Modality Reference Summary (Single Modalities `S`/`F`/`H` vs `SF` vs `SFH`)

| Learner | `S` (Speech) All-6 / Spk-4 | `F` (Face) All-6 / Spk-4 | `H` (Heart) All-6 / Spk-4 | `SF` Early All-6 / Spk-4 | `SFH` Early All-6 / Spk-4 | `SF` Late All-6 / Spk-4 | `SFH` Late All-6 / Spk-4 |
|---|---|---|---|---|---|---|---|
| **CatBoost (MAE)** | 1.68 / 1.88 | 2.00 / 1.92 | 1.76 / 1.96 | 0.93 / 1.19 | 1.63 / 1.52 | 1.41 / 1.90 | 1.45 / 1.92 |
| **CatBoost (RMSE)** | 1.74 / 1.30 | 1.33 / 1.40 | 1.94 / 2.50 | 1.34 / 1.11 | 1.26 / 1.49 | 0.79 / 0.64 | 1.00 / 1.01 |
| **SVR (RBF)** | 1.08 / 1.39 | 1.67 / 1.65 | 1.59 / 2.06 | 1.17 / 1.59 | 1.33 / 1.71 | 1.22 / 1.52 | 1.33 / 1.70 |
| **Ridge** | 2.17 / 2.23 | 1.17 / 1.11 | 3.08 / 3.26 | 1.94 / 1.94 | 1.65 / 1.58 | 1.61 / 1.58 | 1.74 / 2.14 |
| **ElasticNet** | 1.20 / 1.09 | 1.20 / 1.09 | 1.78 / 2.15 | 1.20 / 1.09 | 1.20 / 1.09 | 1.20 / 1.09 | 1.34 / 1.44 |
| **Huber** | 2.58 / 3.26 | 1.57 / 2.12 | 1.44 / 1.72 | 1.75 / 2.40 | 1.66 / 2.19 | — | — |
| **LightGBM (L1)** | 1.81 / 1.71 | 1.62 / 1.21 | 2.44 / 3.32 | 1.34 / 1.63 | 1.48 / 1.32 | 1.26 / 1.42 | 1.51 / 2.06 |
| **Random Forest** | 2.39 / 2.27 | 2.12 / 1.80 | 2.13 / 1.91 | 2.13 / 2.27 | 1.79 / 1.67 | 0.86 / 0.88 | 0.64 / 0.50 |
| **kNN** | 2.15 / 1.74 | 1.30 / 1.64 | 1.94 / 2.56 | 1.79 / 1.62 | 2.07 / 1.76 | — | — |

- *Constant baselines (49-subject public MultiPhysio-HRC)*: **Public Mean (34.27)** MAE = `1.17` (All-6) / `0.87` (Speak-4); **Public Median (32.00)** MAE = `2.17` (All-6) / `3.00` (Speak-4).

## 4. Per-Phase Predictions (Key Models: CatBoost Early/Late, SVR, Ridge)

| Participant | Phase | True | CB-MAE `SF` / `SFH` | Late CB-MAE `SF` / `SFH` | CB-RMSE `SF` / `SFH` | Late CB-RMSE `SF` / `SFH` | SVR `SF` / `SFH` | Ridge `SF` / `SFH` |
|---|---|---:|---|---|---|---|---|---|
| **Participant 1** (`P-005`) | `baseline` | 32 | 32.23 / 33.22 | 31.36 / 31.65 | 33.95 / 32.83 | 33.35 / 32.88 | 31.82 / 32.77 | 33.62 / 33.91 |
| **Participant 1** (`P-005`) | `task1_neutral` | 34 | 33.13 / 32.42 | 32.91 / 32.91 | 33.94 / 33.05 | 34.75 / 33.85 | 33.40 / 33.26 | 33.62 / 34.03 |
| **Participant 1** (`P-005`) | `task2_stressor` | 36 | 32.99 / 32.88 | 32.90 / 32.85 | 33.95 / 33.45 | 34.67 / 34.05 | 33.41 / 33.28 | 33.61 / 33.91 |
| **Participant 2** (`P-007`) | `baseline` | 33 | 33.58 / 35.44 | 32.76 / 33.68 | 34.65 / 33.81 | 33.80 / 34.07 | 33.46 / 33.36 | 35.28 / 34.68 |
| **Participant 2** (`P-007`) | `task1_neutral` | 35 | 35.38 / 34.42 | 32.95 / 33.37 | 36.09 / 33.98 | 34.67 / 34.19 | 33.41 / 33.31 | 32.93 / 33.33 |
| **Participant 2** (`P-007`) | `task2_stressor` | 35 | 34.50 / 34.20 | 33.65 / 33.21 | 36.24 / 33.58 | 34.84 / 33.87 | 33.42 / 33.30 | 32.07 / 32.48 |

## 5. Honest Scientific Takeaway

1. **Consistent with the 49-subject public MultiPhysio-HRC benchmark**: Adding real wearable ECG HRV (`H`, 72 features) on top of real webcam Py-Feat facial AUs (`F`, 40 features) and Praat/MFCC speech acoustics (`S`, 439 features) produces only minor error shifts across the 16 paired models, with no systematic large drop in MAE or RMSE and no reliable advantage over simple constant baselines (`Public Mean = 34.27`) on unseen local recordings.
2. **OOD domain shift is greatest in speech acoustics**: While facial Action Units (`F`) sit cleanly inside the MultiPhysio-HRC distribution (high detection rate, low median `|z|`), microphone/codec/room-acoustics differences (laptop Chrome WebM/Opus on `P-005`, phone WAV with room reverberation on `P-007`) shift high-order MFCC statistics noticeably relative to the lab headset audio in MultiPhysio-HRC. Late fusion and regularized models (`SVR`, `Ridge`, `ElasticNet`, `CatBoostRegressor`) absorb this shift cleanly without exploding predictions.
3. **Sample size caveat (`n = 2`, 6 phases / 4 speaking phases)**: This synchronized multimodal test is an end-to-end hardware + feature-pipeline validation rather than a statistically powered hypothesis test; it complements both the 49-subject public multimodal benchmark (`stai_models/v4/RESULTS_SUMMARY.md`) and the 10-participant Heart/HRV pilot evaluation (`stai_models/v4/pilot/pilot_summary.md`).
