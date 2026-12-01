"""Train, LOSO-validate, and serialize public-data-only Heart/HRV STAI-Y1 regression models
matching the exact 72 non-empty HRV_* features shared with the 10-participant pilot protocol.

STRICT DATA ISOLATION:
  - Uses ONLY public MultiPhysio-HRC data from table_v4.pkl (792 recordings, 52 subjects with valid physiology).
  - NEVER reads, imports, or touches any pilot session data.
  - All imputation, scaling, clipping, and hyperparameter tuning occur strictly inside training folds.

Outputs in stai_models/v4/saved_models/:
  - <model>.joblib for each model (including catboost_mae, catboost_rmse, svr, ridge, enet, huber, lgbm_l1, rf, knn)
  - model_manifest.json (exact ordered 72 HRV feature list, public baselines, 52-subject LOSO CV metrics, public feature distribution)
  - heart72_loso_oof.csv (52-subject LOSO out-of-fold predictions on the 792 public recordings)
"""
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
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
from common_v4 import HERE, KEY

warnings.filterwarnings("ignore")

SAVE_DIR = os.path.join(HERE, "saved_models")
os.makedirs(SAVE_DIR, exist_ok=True)
N_JOBS = 10


def _make_clip():
    """Pickle-safe feature clipper using built-in np.clip (no lambdas)."""
    return FunctionTransformer(np.clip, kw_args={"a_min": -5.0, "a_max": 5.0})


def _make_imp():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _linear_pipe(name, est):
    return Pipeline([
        ("imputer", _make_imp()),
        ("scaler", StandardScaler()),
        ("clip", _make_clip()),
        (name, est),
    ])


def _seed_ensemble(builder, seeds=(0, 1, 2)):
    return VotingRegressor([(f"s{s}", builder(s)) for s in seeds], n_jobs=1)


def build_model_specs():
    """Return dict of model specifications: either a Pipeline or ('tuned', Pipeline, param_grid)."""
    return {
        "catboost_mae": Pipeline([
            ("imputer", _make_imp()),
            (
                "model",
                _seed_ensemble(
                    lambda s: CatBoostRegressor(
                        loss_function="MAE",
                        iterations=400,
                        depth=4,
                        learning_rate=0.03,
                        l2_leaf_reg=10.0,
                        rsm=0.6,
                        border_count=64,
                        random_seed=s,
                        thread_count=1,
                        verbose=0,
                    )
                ),
            ),
        ]),
        "catboost_rmse": Pipeline([
            ("imputer", _make_imp()),
            (
                "model",
                _seed_ensemble(
                    lambda s: CatBoostRegressor(
                        loss_function="RMSE",
                        iterations=400,
                        depth=4,
                        learning_rate=0.03,
                        l2_leaf_reg=10.0,
                        rsm=0.6,
                        border_count=64,
                        random_seed=s,
                        thread_count=1,
                        verbose=0,
                    )
                ),
            ),
        ]),
        "svr": (
            "tuned",
            _linear_pipe("svr", SVR()),
            {"svr__C": [0.5, 1.0, 5.0, 10.0], "svr__epsilon": [0.5, 1.0, 2.0]},
        ),
        "ridge": (
            "tuned",
            _linear_pipe("ridge", Ridge()),
            {"ridge__alpha": [10.0, 100.0, 1000.0, 10000.0]},
        ),
        "enet": (
            "tuned",
            _linear_pipe("enet", ElasticNet(max_iter=5000)),
            {"enet__alpha": [0.3, 1.0, 3.0], "enet__l1_ratio": [0.2, 0.7]},
        ),
        "huber": (
            "tuned",
            _linear_pipe("huber", HuberRegressor(max_iter=500)),
            {"huber__alpha": [100.0, 1000.0, 10000.0]},
        ),
        "lgbm_l1": Pipeline([
            ("imputer", _make_imp()),
            (
                "model",
                _seed_ensemble(
                    lambda s: LGBMRegressor(
                        objective="l1",
                        n_estimators=300,
                        num_leaves=8,
                        learning_rate=0.03,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.5,
                        min_child_samples=15,
                        random_state=s,
                        n_jobs=1,
                        verbose=-1,
                    )
                ),
            ),
        ]),
        "rf": Pipeline([
            ("imputer", _make_imp()),
            (
                "model",
                _seed_ensemble(
                    lambda s: RandomForestRegressor(
                        n_estimators=300,
                        max_features=0.33,
                        min_samples_leaf=2,
                        random_state=s,
                        n_jobs=1,
                    )
                ),
            ),
        ]),
        "knn": (
            "tuned",
            _linear_pipe("knn", KNeighborsRegressor()),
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
            n_jobs=1,
            refit=True,
        )
        est.fit(X_tr, y_tr, groups=g_tr)
        return est.best_estimator_, est.best_params_
    est = clone(spec).fit(X_tr, y_tr)
    return est, None


def _loso_fold(spec, X, y, g, s):
    tr = np.where(g != s)[0]
    te = np.where(g == s)[0]
    est, _ = _fit_spec(spec, X[tr], y[tr], g[tr])
    return te, np.asarray(est.predict(X[te])).ravel()


def eval_predictions(y, p, g):
    ids = np.unique(g)
    sub_mae = np.array([np.mean(np.abs(p[g == s] - y[g == s])) for s in ids])
    sub_rmse = np.array([np.sqrt(np.mean((p[g == s] - y[g == s]) ** 2)) for s in ids])
    pooled_r = float(pearsonr(p, y)[0]) if np.std(p) > 0 else float("nan")
    pooled_rho = float(spearmanr(p, y)[0]) if np.std(p) > 0 else float("nan")
    pooled_r2 = float(1.0 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
    return {
        "per_subject_MAE": round(float(sub_mae.mean()), 4),
        "per_subject_MAE_sd": round(float(sub_mae.std(ddof=1)), 4),
        "per_subject_RMSE": round(float(sub_rmse.mean()), 4),
        "per_subject_RMSE_sd": round(float(sub_rmse.std(ddof=1)), 4),
        "pooled_MAE": round(float(np.mean(np.abs(p - y))), 4),
        "pooled_RMSE": round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
        "pooled_R2": round(pooled_r2, 4),
        "pooled_pearson_r": round(pooled_r, 4) if not np.isnan(pooled_r) else None,
        "pooled_spearman_r": round(pooled_rho, 4) if not np.isnan(pooled_rho) else None,
        "pred_min": round(float(p.min()), 2),
        "pred_max": round(float(p.max()), 2),
        "pred_sd": round(float(p.std()), 4),
    }


def main():
    t0 = time.time()
    T = pd.read_pickle(os.path.join(HERE, "table_v4.pkl"))
    T = T[T.n_windows.notna()].sort_values(KEY).reset_index(drop=True)

    pub_cols = [c for c in T.columns if c.startswith("P__HRV_") and T[c].notna().any()]
    feat_names = [c[3:] for c in pub_cols]  # strip P__ to match HRV_* in pilot CSVs
    assert len(feat_names) == 72, f"Expected 72 HRV features, found {len(feat_names)}"

    X = T[pub_cols].values.astype(float)
    y = T.STAI.values.astype(float)
    g = T.ID.values
    subjects = np.unique(g)

    print(
        f"Training public-data-only Heart/HRV models on {len(T)} recordings / {len(subjects)} subjects / {len(feat_names)} HRV features",
        flush=True,
    )

    # Constant baselines (52-subject LOSO + full public constants)
    oof_df = T[["ID", "task", "rep", "STAI"]].copy()
    p_mean = np.empty(len(y))
    p_med = np.empty(len(y))
    for s in subjects:
        tr = g != s
        p_mean[g == s] = pd.Series(y[tr]).groupby(g[tr]).mean().mean()
        p_med[g == s] = np.median(y[tr])
    oof_df["public_mean"] = p_mean
    oof_df["public_median"] = p_med

    public_mean_full = float(pd.Series(y).groupby(g).mean().mean())
    public_median_full = float(np.median(y))

    specs = build_model_specs()
    model_records = {}

    for name, spec in specs.items():
        tm = time.time()
        # 1. Strict 52-subject LOSO validation
        p_oof = np.empty(len(y))
        folds = Parallel(n_jobs=N_JOBS)(
            delayed(_loso_fold)(spec, X, y, g, s) for s in subjects
        )
        for te, pr in folds:
            p_oof[te] = pr
        oof_df[name] = p_oof
        loso_metrics = eval_predictions(y, p_oof, g)

        # 2. Fit final deployment model on ALL 792 public recordings (52 subjects, ZERO pilot data)
        final_est, best_params = _fit_spec(spec, X, y, g)
        artifact_file = f"{name}.joblib"
        joblib.dump(final_est, os.path.join(SAVE_DIR, artifact_file), compress=3)

        model_records[name] = {
            "artifact_file": artifact_file,
            "best_params_full_public_cv": best_params,
            "loso_52subj_public_metrics": loso_metrics,
        }
        print(
            f"  {name:15s} | 52-subj LOSO MAE={loso_metrics['per_subject_MAE']:.2f} "
            f"RMSE={loso_metrics['per_subject_RMSE']:.2f} r={str(loso_metrics['pooled_pearson_r']):>7s} "
            f"pred_range=[{loso_metrics['pred_min']:.1f}, {loso_metrics['pred_max']:.1f}] "
            f"({time.time()-tm:.1f}s)",
            flush=True,
        )

    oof_df.to_csv(os.path.join(SAVE_DIR, "heart72_loso_oof.csv"), index=False)

    # Public feature distribution statistics (for pilot OOD diagnostics)
    feat_stats = {}
    for j, fn in enumerate(feat_names):
        col = X[:, j]
        feat_stats[fn] = {
            "mean": float(np.nanmean(col)),
            "sd": float(np.nanstd(col)),
            "median": float(np.nanmedian(col)),
            "p01": float(np.nanpercentile(col, 1)),
            "p99": float(np.nanpercentile(col, 99)),
        }

    manifest = {
        "schema_version": "v4.0",
        "training_data": "MultiPhysio-HRC public dataset ONLY (table_v4.pkl, n_windows.notna())",
        "pilot_data_used": False,
        "n_training_recordings": int(len(T)),
        "n_training_participants": int(len(subjects)),
        "target": "STAI-Y1 (raw 20-80 scale)",
        "feature_count": len(feat_names),
        "feature_names_ordered": feat_names,
        "public_constants": {
            "public_mean_subject_balanced": round(public_mean_full, 4),
            "public_median_pooled": round(public_median_full, 4),
            "loso_52subj_public_mean_metrics": eval_predictions(y, p_mean, g),
            "loso_52subj_public_median_metrics": eval_predictions(y, p_med, g),
        },
        "models": model_records,
        "public_feature_distribution": feat_stats,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(SAVE_DIR, "model_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nExported {len(model_records)} public-data models + model_manifest.json in {manifest['runtime_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
