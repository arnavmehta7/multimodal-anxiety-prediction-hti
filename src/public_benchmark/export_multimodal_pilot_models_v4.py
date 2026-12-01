"""Fit and serialize frozen public-data-only multimodal STAI-Y1 models for the 2-participant
portal multimodal pilot test (P-005 & P-007: synchronized Speech + Face + ECG HRV).

STRICT DATA ISOLATION:
  - Uses ONLY public MultiPhysio-HRC data from table_v4.pkl (542 complete-modality recordings,
    49 subjects; ZERO pilot data read, used, or touched anywhere).
  - Hyperparameter tuning uses inner GroupKFold(5) grouped strictly by public participant ID.
  - Every exported pipeline begins with SimpleImputer(strategy='median', keep_empty_features=True)
    fit strictly on the 542 public training recordings so silent baseline phases (NaN speech)
    are handled cleanly via public training-median imputation with zero leakage.

Exports to stai_models/v4/saved_models_multimodal/:
  - <fs>__<model>.joblib for fs in {S, F, H, SF, SFH} and model in
      {catboost_mae, catboost_rmse, svr, ridge, enet, huber, lgbm_l1, rf, knn}
  - multimodal_manifest.json (exact ordered S/F/H feature lists, late-fusion definitions for
      late_catboost_mae, late_catboost_rmse, late_svr, late_ridge, late_enet, late_lgbm_l1, late_rf,
      public constants, per-feature public distributions for OOD audits, and verified 49-subject
      public LOSO metrics computed directly from preds/*.npy)
"""
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from common_v4 import HERE, KEY, get_modality_columns

warnings.filterwarnings("ignore")

SAVE_DIR = os.path.join(HERE, "saved_models_multimodal")
PRED_DIR = os.path.join(HERE, "preds")
os.makedirs(SAVE_DIR, exist_ok=True)

SEEDS = (0, 1, 2)
EXPORT_FEATURE_SETS = ("S", "F", "H", "SF", "SFH")
LATE_FUSION_BASES = (
    "catboost_mae",
    "catboost_rmse",
    "svr",
    "ridge",
    "enet",
    "lgbm_l1",
    "rf",
)


def _imp():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _clip():
    """Pickle-safe feature clipper using built-in np.clip (zero lambdas)."""
    return FunctionTransformer(np.clip, kw_args={"a_min": -5.0, "a_max": 5.0})


def _lin(name, est):
    return Pipeline([
        ("imp", _imp()),
        ("scaler", StandardScaler()),
        ("clip", _clip()),
        (name, est),
    ])


def _ens(builder, seeds=SEEDS):
    return VotingRegressor([(f"s{s}", builder(s)) for s in seeds], n_jobs=1)


def build_model_specs():
    """Exact model architectures matching train_multimodal_v4.py (plus in-pipeline median imputer on lgbm_l1
    so all-NaN silent-phase speech vectors impute cleanly to public training medians)."""
    return {
        "catboost_mae": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: CatBoostRegressor(
                        loss_function="MAE",
                        iterations=350,
                        depth=4,
                        learning_rate=0.03,
                        l2_leaf_reg=10.0,
                        rsm=0.35,
                        border_count=64,
                        random_seed=s,
                        thread_count=4,
                        verbose=0,
                    )
                ),
            ),
        ]),
        "catboost_rmse": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: CatBoostRegressor(
                        loss_function="RMSE",
                        iterations=350,
                        depth=4,
                        learning_rate=0.03,
                        l2_leaf_reg=10.0,
                        rsm=0.35,
                        border_count=64,
                        random_seed=s,
                        thread_count=4,
                        verbose=0,
                    )
                ),
            ),
        ]),
        "svr": (
            "tuned",
            _lin("svr", SVR()),
            {"svr__C": [0.5, 1.0, 5.0, 10.0], "svr__epsilon": [0.5, 1.0, 2.0]},
        ),
        "ridge": (
            "tuned",
            _lin("ridge", Ridge()),
            {"ridge__alpha": [10.0, 100.0, 1000.0, 10000.0]},
        ),
        "enet": (
            "tuned",
            _lin("enet", ElasticNet(max_iter=5000)),
            {"enet__alpha": [0.3, 1.0, 3.0], "enet__l1_ratio": [0.2, 0.7]},
        ),
        "huber": (
            "tuned",
            _lin("huber", HuberRegressor(max_iter=500)),
            {"huber__alpha": [100.0, 1000.0, 10000.0]},
        ),
        "lgbm_l1": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: LGBMRegressor(
                        objective="l1",
                        n_estimators=300,
                        num_leaves=8,
                        learning_rate=0.03,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.5,
                        min_child_samples=15,
                        n_jobs=4,
                        random_state=s,
                        verbose=-1,
                    )
                ),
            ),
        ]),
        "rf": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: RandomForestRegressor(
                        n_estimators=300,
                        max_features=0.33,
                        min_samples_leaf=2,
                        n_jobs=4,
                        random_state=s,
                    )
                ),
            ),
        ]),
        "knn": (
            "tuned",
            _lin("knn", KNeighborsRegressor()),
            {"knn__n_neighbors": [10, 25, 50]},
        ),
    }


def _fit_spec(spec, X_tr, y_tr, g_tr):
    if isinstance(spec, tuple):
        _, pipe, grid = spec
        est = GridSearchCV(
            clone(pipe),
            grid,
            cv=GroupKFold(5),
            scoring="neg_mean_absolute_error",
            n_jobs=4,
            refit=True,
        )
        est.fit(X_tr, y_tr, groups=g_tr)
        return est.best_estimator_, est.best_params_
    est = clone(spec).fit(X_tr, y_tr)
    return est, None


def _score_oof(y, p, g):
    ids = np.unique(g)
    sub_mae = np.array([np.mean(np.abs(p[g == s] - y[g == s])) for s in ids])
    sub_rmse = np.array([np.sqrt(np.mean((p[g == s] - y[g == s]) ** 2)) for s in ids])
    pooled_r2 = float(1.0 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
    pr = float(pearsonr(p, y)[0]) if np.std(p) > 0 else None
    sr = float(spearmanr(p, y)[0]) if np.std(p) > 0 else None
    return {
        "per_subject_MAE": round(float(sub_mae.mean()), 4),
        "per_subject_MAE_sd": round(float(sub_mae.std(ddof=1)), 4),
        "per_subject_RMSE": round(float(sub_rmse.mean()), 4),
        "per_subject_RMSE_sd": round(float(sub_rmse.std(ddof=1)), 4),
        "pooled_R2": round(pooled_r2, 4),
        "pooled_pearson_r": round(pr, 4) if pr is not None else None,
        "pooled_spearman_r": round(sr, 4) if sr is not None else None,
    }


def _load_public_loso_metrics(fs: str, model: str, y: np.ndarray, g: np.ndarray):
    """Compute exact 49-subject public LOSO metrics directly from verified preds/*.npy."""
    p_path = os.path.join(PRED_DIR, f"{fs}__{model}.npy")
    if os.path.exists(p_path):
        return _score_oof(y, np.load(p_path), g)
    if model.startswith("late_"):
        base = model[len("late_"):]
        if fs == "SF":
            ps = np.load(os.path.join(PRED_DIR, f"S__{base}.npy"))
            pf = np.load(os.path.join(PRED_DIR, f"F__{base}.npy"))
            return _score_oof(y, (ps + pf) / 2.0, g)
        if fs == "SFH":
            ps = np.load(os.path.join(PRED_DIR, f"S__{base}.npy"))
            pf = np.load(os.path.join(PRED_DIR, f"F__{base}.npy"))
            ph = np.load(os.path.join(PRED_DIR, f"H__{base}.npy"))
            return _score_oof(y, (ps + pf + ph) / 3.0, g)
    return None


def main():
    t0 = time.time()
    T = pd.read_pickle(os.path.join(HERE, "table_v4.pkl"))
    C = T[T.complete].sort_values(KEY).reset_index(drop=True)
    y = C.STAI.values.astype(float)
    g = C.ID.values
    mods = get_modality_columns(C)

    assert len(C) == 542 and C.ID.nunique() == 49
    assert len(mods["S"]) == 439 and len(mods["F"]) == 40 and len(mods["H"]) == 72
    assert len(mods["SF"]) == 479 and len(mods["SFH"]) == 551

    # Verify rows.csv alignment with C before reading preds/*.npy
    rows_oof = pd.read_csv(os.path.join(PRED_DIR, "rows.csv"))
    assert (rows_oof["ID"].values == g).all() and (rows_oof["STAI"].values == y).all()

    print(
        f"Exporting frozen public-data multimodal models on {len(C)} recordings / {C.ID.nunique()} subjects "
        f"(S=439, F=40, H=72, SF=479, SFH=551)...",
        flush=True,
    )

    specs = build_model_specs()
    early_models_manifest = {}

    for fs in EXPORT_FEATURE_SETS:
        X = C[mods[fs]].values.astype(float)
        early_models_manifest[fs] = {}
        for mname, spec in specs.items():
            tm = time.time()
            est, best_params = _fit_spec(spec, X, y, g)
            art = f"{fs}__{mname}.joblib"
            out_path = os.path.join(SAVE_DIR, art)
            joblib.dump(est, out_path, compress=3)
            loso_m = _load_public_loso_metrics(fs, mname, y, g)
            early_models_manifest[fs][mname] = {
                "artifact_file": art,
                "size_kb": round(os.path.getsize(out_path) / 1024.0, 1),
                "n_features": int(X.shape[1]),
                "best_params_full_public_cv": best_params,
                "loso_49subj_public_metrics": loso_m,
            }
            print(
                f"  {fs:3s} {mname:14s} -> {art:26s} ({early_models_manifest[fs][mname]['size_kb']:6.1f} KB) | "
                f"49-subj LOSO MAE={loso_m['per_subject_MAE']:.3f} ({time.time()-tm:.1f}s)",
                flush=True,
            )

    # Register late-fusion models (exact arithmetic mean of standalone S, F [and H] models)
    late_models_manifest = {"SF": {}, "SFH": {}}
    for bm in LATE_FUSION_BASES:
        m_late = f"late_{bm}"
        late_models_manifest["SF"][m_late] = {
            "fusion_type": "late_equal_average",
            "components": [f"S__{bm}", f"F__{bm}"],
            "loso_49subj_public_metrics": _load_public_loso_metrics("SF", m_late, y, g),
        }
        late_models_manifest["SFH"][m_late] = {
            "fusion_type": "late_equal_average",
            "components": [f"S__{bm}", f"F__{bm}", f"H__{bm}"],
            "loso_49subj_public_metrics": _load_public_loso_metrics("SFH", m_late, y, g),
        }

    # Public per-feature distributions for S, F, H (used for OOD diagnostics & silent-phase reference)
    dist_by_mod = {}
    for mk in ("S", "F", "H"):
        cols = mods[mk]
        dist_by_mod[mk] = {}
        for c in cols:
            v = C[c].values.astype(float)
            dist_by_mod[mk][c] = {
                "mean": float(np.nanmean(v)),
                "sd": float(np.nanstd(v)),
                "median": float(np.nanmedian(v)),
                "p01": float(np.nanpercentile(v, 1)),
                "p99": float(np.nanpercentile(v, 99)),
            }

    public_mean_49 = float(pd.Series(y).groupby(g).mean().mean())
    public_median_49 = float(np.median(y))
    mean_loso = _score_oof(y, np.load(os.path.join(PRED_DIR, "none__mean.npy")), g)
    med_loso = _score_oof(y, np.load(os.path.join(PRED_DIR, "none__median.npy")), g)

    manifest = {
        "schema_version": "v4.1-multimodal",
        "training_data": "MultiPhysio-HRC public dataset ONLY (table_v4.pkl, complete==True)",
        "pilot_data_used": False,
        "n_training_recordings": int(len(C)),
        "n_training_participants": int(C.ID.nunique()),
        "target": "STAI-Y1 (raw 20-80 scale)",
        "silent_phase_policy": (
            "All exported pipelines begin with SimpleImputer(strategy='median', keep_empty_features=True) "
            "fit strictly on the 542 public training recordings. Any silent phase with all-NaN S__* features "
            "is imputed to public training medians with zero test-data leakage."
        ),
        "feature_counts": {k: len(mods[k]) for k in EXPORT_FEATURE_SETS},
        "feature_names_ordered": {
            "S": mods["S"],
            "F": mods["F"],
            "H": mods["H"],
            "H_unprefixed": [c[3:] for c in mods["H"]],
            "SF": mods["SF"],
            "SFH": mods["SFH"],
        },
        "public_constants": {
            "public_mean_subject_balanced_49subj": round(public_mean_49, 4),
            "public_median_pooled_542rec": round(public_median_49, 4),
            "loso_49subj_public_mean_metrics": mean_loso,
            "loso_49subj_public_median_metrics": med_loso,
        },
        "early_models": early_models_manifest,
        "late_models": late_models_manifest,
        "public_feature_distribution": dist_by_mod,
        "runtime_seconds": round(time.time() - t0, 1),
    }

    manifest_path = os.path.join(SAVE_DIR, "multimodal_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nExported {sum(len(v) for v in early_models_manifest.values())} frozen .joblib models + "
        f"{sum(len(v) for v in late_models_manifest.values())} late-fusion specs + multimodal_manifest.json "
        f"in {manifest['runtime_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
