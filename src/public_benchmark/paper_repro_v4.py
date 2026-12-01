"""Verified reproduction of Bussolan et al. (2025) MultiPhysio-HRC Table I baseline regression results
(arXiv:2510.00703v1 / MDPI Robotics 14(12):184), strictly on public MultiPhysio-HRC data (NO pilot data).

Improvements over v3/paper_repro.py:
  1. Median imputation is performed STRICTLY inside each LOSO training fold (zero imputation leakage).
  2. Reproduces STAI-Y1 (Physio & Voice, window-level) and NASA-TLX (Physio, window-level sanity check).
  3. Includes CatBoostRegressor alongside the paper's RF, AdaBoost (AB), and XGBoost (XGB).
  4. Adds Face AUs and Multimodal (SF, SFH, SFP) under the paper's per-subject min-max protocol (recording-level).
  5. Includes forensic diagnostics: dataset release diff (paper mu=31.86/max=55/n=250 vs Zenodo v2),
     alternative normalizations, non-subject-grouped window KFold leakage check, and STAI<=55 subset check.

Output:
  - paper_repro_verified.json
  - paper_repro_v4.log (stdout)
"""
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from common_v4 import HERE, KEY, get_modality_columns, load_labels, load_windows

warnings.filterwarnings("ignore")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
TOTAL_CPUS = os.cpu_count() or 10
N_JOBS = int(os.environ.get("N_JOBS", min(52, TOTAL_CPUS)))

PAPER_PUBLISHED_TABLE_I = {
    "citation": "Bussolan et al. (2025), MultiPhysio-HRC, arXiv:2510.00703v1 Table I / Robotics 14(12):184 Table 2",
    "protocol": "Leave-One-Subject-Out (LOSO) CV; per-subject min-max normalization on both features and labels; per-subject RMSE (mean +/- SD)",
    "STAI-Y1": {
        "reported_stats": {"mean": 31.86, "max": 55.00, "n_subjects_day1": 55, "n_subjects_day2": 42},
        "Physio": {"n_features": 250, "RF": "0.20 +/- 0.09", "AB": "0.20 +/- 0.09", "XGB": "0.23 +/- 0.09"},
        "EEG": {"n_features": 88, "RF": "0.32 +/- 0.08", "AB": "0.30 +/- 0.08", "XGB": "0.32 +/- 0.08", "note": "Not included in public features.zip"},
        "Voice": {"n_features": 439, "RF": "0.32 +/- 0.08", "AB": "0.33 +/- 0.08", "XGB": "0.34 +/- 0.07"},
    },
    "NASA-TLX": {
        "reported_stats": {"mean": 39.56, "max": 91.11},
        "Physio": {"n_features": 250, "RF": "0.19 +/- 0.08", "AB": "0.19 +/- 0.09", "XGB": "0.20 +/- 0.09"},
        "EEG": {"n_features": 88, "RF": "0.31 +/- 0.08", "AB": "0.29 +/- 0.08", "XGB": "0.32 +/- 0.08"},
        "Voice": {"n_features": 439, "RF": "0.32 +/- 0.08", "AB": "0.32 +/- 0.08", "XGB": "0.33 +/- 0.08"},
    },
}


def nan_minmax(a: np.ndarray) -> np.ndarray:
    """Column-wise NaN-aware min-max scaling to [0, 1]; constant columns map to 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo = np.nanmin(a, axis=0)
        hi = np.nanmax(a, axis=0)
    rng = hi - lo
    rng[~(rng > 0)] = 1.0
    return (a - lo) / rng


def prep_window_data(name: str, drop: tuple, target: str):
    """Load window-level features and apply paper's per-subject min-max scaling (NO global imputation!)."""
    lab, _ = load_labels()
    w, feats = load_windows(name, drop)
    d = w.merge(lab[KEY + ["STAI", "NASA"]], on=KEY, how="inner").dropna(subset=[target]).reset_index(drop=True)
    X_raw = d[feats].values.astype(float)
    y_raw = d[target].values.astype(float)
    g = d.ID.values

    raw_stats = {
        "n_windows_before_const_filter": int(len(d)),
        "n_recordings_before_const_filter": int(d.groupby(KEY).ngroups),
        "n_subjects_before_const_filter": int(len(np.unique(g))),
        "window_mean": float(y_raw.mean()),
        "window_sd": float(y_raw.std(ddof=1)),
        "recording_mean": float(d.groupby(KEY)[target].first().mean()),
        "min": float(y_raw.min()),
        "max": float(y_raw.max()),
    }

    keep = np.ones(len(d), dtype=bool)
    X_mm = X_raw.copy()
    y_mm = y_raw.copy()
    for s in np.unique(g):
        m = g == s
        if y_raw[m].max() == y_raw[m].min():
            keep[m] = False
            continue
        X_mm[m] = nan_minmax(X_raw[m])
        y_mm[m] = (y_raw[m] - y_raw[m].min()) / (y_raw[m].max() - y_raw[m].min())

    d = d[keep].reset_index(drop=True)
    return d, X_mm[keep], y_mm[keep], y_raw[keep], g[keep], feats, raw_stats


def make_model(mk: str, inner_threads: int = 1):
    """Return out-of-the-box paper baseline or CatBoostRegressor with strict in-fold median imputation."""
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    if mk == "RF":
        return make_pipeline(imp, RandomForestRegressor(random_state=0, n_jobs=inner_threads))
    if mk == "AB":
        return make_pipeline(imp, AdaBoostRegressor(random_state=0))
    if mk == "XGB":
        return make_pipeline(imp, XGBRegressor(random_state=0, n_jobs=inner_threads, verbosity=0))
    if mk == "CatBoost":
        return make_pipeline(
            imp,
            CatBoostRegressor(
                iterations=300,
                depth=4,
                learning_rate=0.05,
                l2_leaf_reg=10.0,
                rsm=0.4,
                border_count=64,
                random_seed=0,
                thread_count=inner_threads,
                verbose=0,
            ),
        )
    raise ValueError(mk)


def per_subject_rmse(y, p, g):
    return np.array([np.sqrt(np.mean((y[g == s] - p[g == s]) ** 2)) for s in np.unique(g)])


def per_subject_mae(y, p, g):
    return np.array([np.mean(np.abs(y[g == s] - p[g == s])) for s in np.unique(g)])


def fmt_stats(arr):
    return {
        "mean": round(float(arr.mean()), 4),
        "sd_pop": round(float(arr.std(ddof=0)), 4),
        "sd_sample": round(float(arr.std(ddof=1)), 4),
        "str": f"{arr.mean():.3f} +/- {arr.std(ddof=0):.3f}",
    }


def _fit_pred(mk, inner_threads, X, y, tr, te):
    est = make_model(mk, inner_threads=inner_threads).fit(X[tr], y[tr])
    return te, np.asarray(est.predict(X[te])).ravel()


def run_loso(mk, X, y, g):
    p = np.empty(len(y), dtype=float)
    subjects = np.unique(g)
    if mk == "XGB":
        # Avoid libgomp+loky fork lockup; XGBoost C++ releases GIL cleanly under threads
        outer = min(16, N_JOBS)
        inner = max(1, min(4, TOTAL_CPUS // outer))
        results = Parallel(n_jobs=outer, prefer="threads")(
            delayed(_fit_pred)(mk, inner, X, y, np.where(g != s)[0], np.where(g == s)[0])
            for s in subjects
        )
    elif mk in ("RF", "CatBoost"):
        outer = min(len(subjects), N_JOBS)
        inner = max(1, min(2, TOTAL_CPUS // outer))
        results = Parallel(n_jobs=outer)(
            delayed(_fit_pred)(mk, inner, X, y, np.where(g != s)[0], np.where(g == s)[0])
            for s in subjects
        )
    else:
        results = Parallel(n_jobs=min(len(subjects), N_JOBS))(
            delayed(_fit_pred)(mk, 1, X, y, np.where(g != s)[0], np.where(g == s)[0])
            for s in subjects
        )
    for te, pr in results:
        p[te] = pr
    return p


def run_leaky_kfold(mk, X, y, k=10):
    """Diagnostic ONLY: random 10-fold over windows (leaks same recording/subject across folds)."""
    p = np.empty(len(y), dtype=float)
    splits = list(KFold(k, shuffle=True, random_state=0).split(X))
    if mk == "XGB":
        inner = max(1, min(8, TOTAL_CPUS // k))
        results = Parallel(n_jobs=k, prefer="threads")(
            delayed(_fit_pred)(mk, inner, X, y, tr, te) for tr, te in splits
        )
    elif mk in ("RF", "CatBoost"):
        inner = max(1, min(12, TOTAL_CPUS // k))
        results = Parallel(n_jobs=k)(
            delayed(_fit_pred)(mk, inner, X, y, tr, te) for tr, te in splits
        )
    else:
        results = Parallel(n_jobs=k)(
            delayed(_fit_pred)(mk, 1, X, y, tr, te) for tr, te in splits
        )
    for te, pr in results:
        p[te] = pr
    return p


def run_alt_normalizations(X_mm, y_raw, g):
    """Evaluate RF and mean baseline under alternative readings of 'normalized STAI'."""
    out = {}
    schemes = {
        "global_minmax_20_76": (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min()),
        "theoretical_scale_20_80": (y_raw - 20.0) / 60.0,
        "divide_by_max_76": y_raw / y_raw.max(),
    }
    for name, y_alt in schemes.items():
        base = np.empty(len(y_alt))
        for s in np.unique(g):
            base[g == s] = y_alt[g != s].mean()
        rf_p = run_loso("RF", X_mm, y_alt, g)
        out[name] = {
            "mean_baseline_rmse": fmt_stats(per_subject_rmse(y_alt, base, g)),
            "RF_loso_rmse": fmt_stats(per_subject_rmse(y_alt, rf_p, g)),
        }
    return out


def run_recording_level_paper_regime():
    """Evaluate Face-only, SF, SFH, SFP under paper's per-subject min-max protocol on recording-level table_v4."""
    T = pd.read_pickle(os.path.join(HERE, "table_v4.pkl"))
    C = T[T.complete].sort_values(KEY).reset_index(drop=True)
    mods = get_modality_columns(C)
    y_raw = C.STAI.values.astype(float)
    g = C.ID.values

    # Keep subjects with >= 3 recordings and non-constant STAI
    keep = np.ones(len(C), dtype=bool)
    y_mm = np.empty(len(C))
    for s in np.unique(g):
        m = g == s
        if m.sum() < 3 or y_raw[m].max() == y_raw[m].min():
            keep[m] = False
            continue
        y_mm[m] = (y_raw[m] - y_raw[m].min()) / (y_raw[m].max() - y_raw[m].min())

    C_k = C[keep].reset_index(drop=True)
    y_k = y_mm[keep]
    g_k = g[keep]

    base = np.empty(len(y_k))
    for s in np.unique(g_k):
        base[g_k == s] = y_k[g_k != s].mean()

    res = {
        "n_recordings": int(len(C_k)),
        "n_subjects": int(len(np.unique(g_k))),
        "note": "Recording-level complete-modality subset (subjects with >=3 recordings & non-constant STAI), per-subject min-max X and y (non-deployable).",
        "mean_baseline_rmse": fmt_stats(per_subject_rmse(y_k, base, g_k)),
        "modalities": {},
    }
    for fs in ("S", "F", "P", "H", "SF", "SFH", "SFP"):
        X_raw = C_k[mods[fs]].values.astype(float)
        X_mm = X_raw.copy()
        for s in np.unique(g_k):
            m = g_k == s
            X_mm[m] = nan_minmax(X_raw[m])
        res["modalities"][fs] = {"n_features": len(mods[fs])}
        for mk in ("RF", "AB", "XGB", "CatBoost"):
            p = run_loso(mk, X_mm, y_k, g_k)
            res["modalities"][fs][mk] = {
                "rmse": fmt_stats(per_subject_rmse(y_k, p, g_k)),
                "mae": fmt_stats(per_subject_mae(y_k, p, g_k)),
                "pooled_r": round(float(np.corrcoef(y_k, p)[0, 1]), 4),
            }
        print(
            f"  [rec-paper] {fs:4s} RF={res['modalities'][fs]['RF']['rmse']['str']} "
            f"AB={res['modalities'][fs]['AB']['rmse']['str']} "
            f"XGB={res['modalities'][fs]['XGB']['rmse']['str']} "
            f"CatBoost={res['modalities'][fs]['CatBoost']['rmse']['str']}",
            flush=True,
        )
    return res


def main():
    t0 = time.time()
    output = {
        "metadata": {
            "script": "stai_models/v4/paper_repro_v4.py",
            "pilot_data_used": False,
            "imputation_protocol": "Strict in-fold SimpleImputer(strategy='median') fit on training subjects ONLY",
            "warning_non_deployable": (
                "Per-subject min-max scaling on y uses the held-out subject's own min and max STAI score; "
                "this reproduces Bussolan et al. (2025) Table I protocol only and is NOT deployable for unseen users."
            ),
        },
        "paper_published": PAPER_PUBLISHED_TABLE_I,
        "window_level_reproduction": {},
    }

    # Reproduce STAI-Y1 (Physio + Voice) and NASA-TLX (Physio sanity check)
    runs = [
        ("STAI", "Physio", "bio_features_60s.csv", ("Window",)),
        ("STAI", "Voice", "speech_features.csv", ("SpokenSegment#", "Start_Timestamp", "End_Timestamp")),
        ("NASA", "Physio", "bio_features_60s.csv", ("Window",)),
    ]

    for target, mod, fname, drop in runs:
        output["window_level_reproduction"].setdefault(target, {})
        d, X_mm, y_mm, y_raw, g, feats, raw_stats = prep_window_data(fname, drop, target)
        print(
            f"\n== {target} | {mod}: {len(d)} windows, {d.groupby(KEY).ngroups} recordings, "
            f"{len(np.unique(g))} subjects, {len(feats)} features | "
            f"raw mean={raw_stats['window_mean']:.2f}, max={raw_stats['max']:.0f}",
            flush=True,
        )
        base = np.empty(len(y_mm))
        for s in np.unique(g):
            base[g == s] = y_mm[g != s].mean()

        T_onehot = pd.get_dummies(d.task).values.astype(float)
        task_p = run_loso("RF", T_onehot, y_mm, g)

        entry = {
            "n_windows": int(len(d)),
            "n_recordings": int(d.groupby(KEY).ngroups),
            "n_subjects": int(len(np.unique(g))),
            "n_features": int(len(feats)),
            "raw_target_stats": raw_stats,
            "mean_baseline_loso_rmse": fmt_stats(per_subject_rmse(y_mm, base, g)),
            "task_identity_only_RF_loso_rmse": fmt_stats(per_subject_rmse(y_mm, task_p, g)),
            "models": {},
        }
        print(f"   mean_baseline (LOSO):    {entry['mean_baseline_loso_rmse']['str']}", flush=True)
        print(f"   task_identity_only (RF): {entry['task_identity_only_RF_loso_rmse']['str']}", flush=True)

        for mk in ("RF", "AB", "XGB", "CatBoost"):
            tm = time.time()
            p_loso = run_loso(mk, X_mm, y_mm, g)
            loso_rmse = fmt_stats(per_subject_rmse(y_mm, p_loso, g))
            loso_mae = fmt_stats(per_subject_mae(y_mm, p_loso, g))
            m_res = {
                "LOSO_rmse": loso_rmse,
                "LOSO_mae": loso_mae,
                "LOSO_pooled_r": round(float(np.corrcoef(y_mm, p_loso)[0, 1]), 4),
            }
            if target == "STAI" and mk in ("RF", "AB", "XGB"):
                p_kf = run_leaky_kfold(mk, X_mm, y_mm, k=10)
                m_res["diagnostic_leaky_random_10fold_windows_rmse"] = fmt_stats(per_subject_rmse(y_mm, p_kf, g))
                print(
                    f"   {mk:8s} LOSO={loso_rmse['str']} (r={m_res['LOSO_pooled_r']:+.3f}) | "
                    f"leaky 10-fold={m_res['diagnostic_leaky_random_10fold_windows_rmse']['str']} ({time.time()-tm:.1f}s)",
                    flush=True,
                )
            else:
                print(
                    f"   {mk:8s} LOSO={loso_rmse['str']} (r={m_res['LOSO_pooled_r']:+.3f}) ({time.time()-tm:.1f}s)",
                    flush=True,
                )
            entry["models"][mk] = m_res

        if target == "STAI" and mod == "Physio":
            entry["diagnostic_alternative_normalizations"] = run_alt_normalizations(X_mm, y_raw, g)
            sub_ok = d.groupby("ID")["STAI"].max()
            ok_ids = set(sub_ok[sub_ok <= 55].index)
            m_sub = d["ID"].isin(ok_ids).values
            p_sub = run_loso("RF", X_mm[m_sub], y_mm[m_sub], g[m_sub])
            b_sub = np.empty(m_sub.sum())
            g_sub = g[m_sub]
            y_sub = y_mm[m_sub]
            for s in np.unique(g_sub):
                b_sub[g_sub == s] = y_sub[g_sub != s].mean()
            entry["diagnostic_stai_le_55_subset"] = {
                "n_subjects": int(len(ok_ids)),
                "n_windows": int(m_sub.sum()),
                "raw_mean": round(float(y_raw[m_sub].mean()), 2),
                "raw_max": float(y_raw[m_sub].max()),
                "mean_baseline_rmse": fmt_stats(per_subject_rmse(y_sub, b_sub, g_sub)),
                "RF_loso_rmse": fmt_stats(per_subject_rmse(y_sub, p_sub, g_sub)),
            }
            print(
                f"   [STAI<=55 subset: {len(ok_ids)} subj, mean={y_raw[m_sub].mean():.2f}] "
                f"base={entry['diagnostic_stai_le_55_subset']['mean_baseline_rmse']['str']} "
                f"RF={entry['diagnostic_stai_le_55_subset']['RF_loso_rmse']['str']}",
                flush=True,
            )

        output["window_level_reproduction"][target][mod] = entry

    print("\n== Recording-level Paper Regime (per-subject min-max, 47 subjects, all modalities) ==", flush=True)
    output["recording_level_paper_regime_STAI"] = run_recording_level_paper_regime()
    output["metadata"]["runtime_seconds"] = round(time.time() - t0, 1)

    out_path = os.path.join(HERE, "paper_repro_verified.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved {out_path} in {output['metadata']['runtime_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
