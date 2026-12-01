"""Multimodal STAI-Y1 regression benchmark (v4) on public MultiPhysio-HRC data ONLY.

Protocol:
  - Strict Leave-One-Subject-Out (LOSO) CV across all 49 complete-modality participants (542 recordings).
  - Identical participant folds across ALL 7 modality sets: S, F, P, H, SF, SFH, SFP.
  - ZERO DATA LEAKAGE: Median imputation, StandardScaler, +/-5 SD clipping, PCA/SelectKBest,
    target scaling (for MLP), stacking meta-learner, and inner GroupKFold(5) GridSearchCV
    all run STRICTLY inside each outer LOSO training fold.
  - STRICT ISOLATION: Pilot data is NEVER read, imported, or used anywhere.

Includes mandatory CatBoostRegressor (catboost_mae, catboost_rmse, catboost_tuned) plus
modern and classical tabular models (LightGBM, XGBoost, HistGB, RF, ExtraTrees, AdaBoost,
Ridge, ElasticNet, Huber, BayesianRidge, PLS, SelectKBest+Ridge, SVR-RBF, KNN, regularized MLP),
plus nested multimodal stacking (stack_catboost, stack_ridge) and late-fusion + shrinkage controls.

Resumable: completed (feature_set, model) pairs are cached in preds/<fs>__<model>.npy.
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from common_v4 import HERE, KEY, get_modality_columns

warnings.filterwarnings("ignore")

PRED_DIR = os.path.join(HERE, "preds")
OOF_DIR = os.path.join(HERE, "oof")
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(OOF_DIR, exist_ok=True)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
N_JOBS = int(os.environ.get("N_JOBS", min(52, os.cpu_count() or 10)))
SEEDS = (0, 1, 2)


def _imp():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def _clip():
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


def _tuned(pipe, grid):
    return ("tuned", pipe, grid)


def build_models():
    """Return ordered dictionary of all v4 regressors."""
    return {
        # --- CatBoost family (mandatory!) ---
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
                        thread_count=1,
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
                        thread_count=1,
                        verbose=0,
                    )
                ),
            ),
        ]),
        "catboost_tuned": _tuned(
            Pipeline([
                ("imp", _imp()),
                (
                    "cb",
                    CatBoostRegressor(
                        loss_function="MAE",
                        iterations=250,
                        learning_rate=0.04,
                        rsm=0.3,
                        border_count=64,
                        random_seed=0,
                        thread_count=1,
                        verbose=0,
                    ),
                ),
            ]),
            {"cb__depth": [3, 5], "cb__l2_leaf_reg": [5.0, 25.0]},
        ),
        # --- Modern GBDTs ---
        "lgbm": _ens(
            lambda s: LGBMRegressor(
                n_estimators=300,
                num_leaves=8,
                learning_rate=0.03,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                min_child_samples=15,
                n_jobs=1,
                random_state=s,
                verbose=-1,
            )
        ),
        "lgbm_l1": _ens(
            lambda s: LGBMRegressor(
                objective="l1",
                n_estimators=300,
                num_leaves=8,
                learning_rate=0.03,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                min_child_samples=15,
                n_jobs=1,
                random_state=s,
                verbose=-1,
            )
        ),
        "xgb": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: XGBRegressor(
                        n_estimators=300,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.5,
                        reg_lambda=5.0,
                        n_jobs=1,
                        random_state=s,
                        verbosity=0,
                    )
                ),
            ),
        ]),
        "xgb_l1": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: XGBRegressor(
                        objective="reg:absoluteerror",
                        n_estimators=300,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.5,
                        reg_lambda=5.0,
                        n_jobs=1,
                        random_state=s,
                        verbosity=0,
                    )
                ),
            ),
        ]),
        "hgb_l1": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            l2_regularization=5.0,
            random_state=0,
        ),
        # --- Bagging / Paper Tree Baselines ---
        "rf": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: RandomForestRegressor(
                        n_estimators=300,
                        max_features=0.33,
                        min_samples_leaf=2,
                        n_jobs=1,
                        random_state=s,
                    )
                ),
            ),
        ]),
        "extratrees": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: ExtraTreesRegressor(
                        n_estimators=300,
                        max_features=0.33,
                        min_samples_leaf=3,
                        n_jobs=1,
                        random_state=s,
                    )
                ),
            ),
        ]),
        "ada": Pipeline([
            ("imp", _imp()),
            (
                "model",
                _ens(
                    lambda s: AdaBoostRegressor(
                        n_estimators=100,
                        learning_rate=0.5,
                        random_state=s,
                    )
                ),
            ),
        ]),
        # --- Regularized Linear / Robust / Latent Projection ---
        "ridge": _tuned(_lin("ridge", Ridge()), {"ridge__alpha": [10.0, 100.0, 1000.0, 10000.0]}),
        "enet": _tuned(
            _lin("enet", ElasticNet(max_iter=5000)),
            {"enet__alpha": [0.3, 1.0, 3.0], "enet__l1_ratio": [0.2, 0.7]},
        ),
        "huber": _tuned(
            _lin("huber", HuberRegressor(max_iter=500)),
            {"huber__alpha": [100.0, 1000.0, 10000.0]},
        ),
        "bayesridge": _lin("br", BayesianRidge()),
        "pls": _tuned(_lin("pls", PLSRegression(scale=False)), {"pls__n_components": [1, 2, 4]}),
        "kbest_ridge": _tuned(
            Pipeline([
                ("imp", _imp()),
                ("scaler", StandardScaler()),
                ("clip", _clip()),
                ("sel", SelectKBest(f_regression)),
                ("ridge", Ridge()),
            ]),
            {"sel__k": [10, 30], "ridge__alpha": [10.0, 1000.0]},
        ),
        # --- Kernel / Distance / Regularized Neural ---
        "svr": _tuned(
            _lin("svr", SVR()),
            {"svr__C": [0.5, 1.0, 5.0, 10.0], "svr__epsilon": [0.5, 1.0, 2.0]},
        ),
        "knn": _tuned(_lin("knn", KNeighborsRegressor()), {"knn__n_neighbors": [10, 25, 50]}),
        "mlp_reg": TransformedTargetRegressor(
            regressor=_lin(
                "mlp",
                _ens(
                    lambda s: MLPRegressor(
                        hidden_layer_sizes=(32,),
                        alpha=50.0,
                        learning_rate_init=1e-3,
                        max_iter=500,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=s,
                    )
                ),
            ),
            transformer=StandardScaler(),
        ),
    }


def _fold_eval(spec, Xa, y, g, tr, te):
    if isinstance(spec, tuple):
        _, pipe, grid = spec
        est = GridSearchCV(
            clone(pipe),
            grid,
            cv=GroupKFold(5),
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            refit=True,
        ).fit(Xa[tr], y[tr], groups=g[tr])
    else:
        est = clone(spec).fit(Xa[tr], y[tr])
    return te, np.asarray(est.predict(Xa[te])).ravel()


def run_loso(spec, Xa, y, g, prefer=None):
    p = np.empty(len(y), dtype=float)
    subjects = np.unique(g)
    n_jobs = min(16, N_JOBS) if prefer == "threads" else N_JOBS
    results = Parallel(n_jobs=n_jobs, prefer=prefer)(
        delayed(_fold_eval)(spec, Xa, y, g, np.where(g != s)[0], np.where(g == s)[0])
        for s in subjects
    )
    for te, pr in results:
        p[te] = pr
    return p


def _stack_fold(base_spec, X_mods, y, g, tr, te):
    """Strictly nested modality stacking inside a single outer LOSO training fold."""
    M = len(X_mods)
    Z_tr = np.empty((len(tr), M), dtype=float)
    Z_te = np.empty((len(te), M), dtype=float)
    gkf = GroupKFold(5)
    for j, Xm in enumerate(X_mods):
        # Inner OOF predictions for meta-learner training
        for itr, iva in gkf.split(Xm[tr], y[tr], groups=g[tr]):
            if isinstance(base_spec, tuple):
                _, pipe, grid = base_spec
                est_in = GridSearchCV(
                    clone(pipe), grid, cv=GroupKFold(4), scoring="neg_mean_absolute_error", n_jobs=1
                ).fit(Xm[tr[itr]], y[tr[itr]], groups=g[tr[itr]])
            else:
                est_in = clone(base_spec).fit(Xm[tr[itr]], y[tr[itr]])
            Z_tr[iva, j] = np.asarray(est_in.predict(Xm[tr[iva]])).ravel()
        # Full training fold model for outer test predictions
        if isinstance(base_spec, tuple):
            _, pipe, grid = base_spec
            est_full = GridSearchCV(
                clone(pipe), grid, cv=GroupKFold(5), scoring="neg_mean_absolute_error", n_jobs=1
            ).fit(Xm[tr], y[tr], groups=g[tr])
        else:
            est_full = clone(base_spec).fit(Xm[tr], y[tr])
        Z_te[:, j] = np.asarray(est_full.predict(Xm[te])).ravel()

    meta = Ridge(alpha=100.0, positive=True).fit(Z_tr, y[tr])
    return te, np.asarray(meta.predict(Z_te)).ravel()


def run_stacking_loso(base_spec, X_mods, y, g):
    p = np.empty(len(y), dtype=float)
    subjects = np.unique(g)
    results = Parallel(n_jobs=N_JOBS)(
        delayed(_stack_fold)(base_spec, X_mods, y, g, np.where(g != s)[0], np.where(g == s)[0])
        for s in subjects
    )
    for te, pr in results:
        p[te] = pr
    return p


def main():
    t_start = time.time()
    T = pd.read_pickle(os.path.join(HERE, "table_v4.pkl"))
    C = T[T.complete].sort_values(KEY).reset_index(drop=True)
    y = C.STAI.values.astype(float)
    g = C.ID.values
    subjects = np.unique(g)
    mods = get_modality_columns(C)

    C[["ID", "task", "rep", "STAI"]].to_csv(os.path.join(PRED_DIR, "rows.csv"), index=False)
    X_sets = {k: C[cols].values.astype(float) for k, cols in mods.items()}
    print(
        f"v4 LOSO Multimodal Benchmark | {len(C)} recordings, {len(subjects)} subjects | "
        + ", ".join(f"{k}={len(v)}" for k, v in mods.items()),
        flush=True,
    )

    # 1. Constant baselines (strictly fit on training subjects)
    for cname, fn in (
        ("mean", lambda tr: pd.Series(y[tr]).groupby(g[tr]).mean().mean()),
        ("median", lambda tr: np.median(y[tr])),
    ):
        p = np.empty(len(y), dtype=float)
        for s in subjects:
            p[g == s] = fn(np.where(g != s)[0])
        np.save(os.path.join(PRED_DIR, f"none__{cname}.npy"), p)

    # 2. Early-fusion & single-modality models across all 7 modality sets
    models = build_models()
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(models.keys())

    for m in only:
        if m not in models:
            raise ValueError(f"Unknown model {m}")
        for fs in ("S", "F", "P", "H", "SF", "SFH", "SFP"):
            out_f = os.path.join(PRED_DIR, f"{fs}__{m}.npy")
            if os.path.exists(out_f):
                continue
            tm = time.time()
            pref = "threads" if m.startswith("xgb") else None
            p = run_loso(models[m], X_sets[fs], y, g, prefer=pref)
            np.save(out_f, p)
            sub_mae = np.mean([np.mean(np.abs(p[g == s] - y[g == s])) for s in subjects])
            print(f"  {fs:4s} {m:15s} MAE={sub_mae:5.2f} ({time.time()-tm:5.1f}s)", flush=True)

    # 3. Late-fusion ensembles & shrinkage controls (directly from single-modality OOF predictions)
    if len(sys.argv) <= 1:
        p_mean = np.load(os.path.join(PRED_DIR, "none__mean.npy"))
        p_med = np.load(os.path.join(PRED_DIR, "none__median.npy"))
        late_bases = ["catboost_mae", "catboost_rmse", "ridge", "svr", "lgbm_l1", "rf", "xgb_l1"]
        for bm in late_bases:
            ps = np.load(os.path.join(PRED_DIR, f"S__{bm}.npy"))
            pf = np.load(os.path.join(PRED_DIR, f"F__{bm}.npy"))
            pp = np.load(os.path.join(PRED_DIR, f"P__{bm}.npy"))
            ph = np.load(os.path.join(PRED_DIR, f"H__{bm}.npy"))
            np.save(os.path.join(PRED_DIR, f"SF__late_{bm}.npy"), (ps + pf) / 2.0)
            np.save(os.path.join(PRED_DIR, f"SFP__late_{bm}.npy"), (ps + pf + pp) / 3.0)
            np.save(os.path.join(PRED_DIR, f"SFH__late_{bm}.npy"), (ps + pf + ph) / 3.0)
            np.save(os.path.join(PRED_DIR, f"SFc__late_{bm}.npy"), (ps + pf + p_mean) / 3.0)
            np.save(os.path.join(PRED_DIR, f"SFc_med__late_{bm}.npy"), (ps + pf + p_med) / 3.0)
        print("  Computed late-fusion & shrinkage controls for", len(late_bases), "base learners.", flush=True)

        # 4. Nested multimodal stacking (CatBoost-MAE and Ridge)
        stack_specs = {
            "stack_catboost_mae": Pipeline([
                ("imp", _imp()),
                (
                    "cb",
                    CatBoostRegressor(
                        loss_function="MAE",
                        iterations=250,
                        depth=4,
                        learning_rate=0.04,
                        l2_leaf_reg=10.0,
                        rsm=0.35,
                        border_count=64,
                        random_seed=0,
                        thread_count=1,
                        verbose=0,
                    ),
                ),
            ]),
            "stack_ridge": models["ridge"],
        }
        for sname, bspec in stack_specs.items():
            for fs, mlist in (("SF", ["S", "F"]), ("SFH", ["S", "F", "H"]), ("SFP", ["S", "F", "P"])):
                out_f = os.path.join(PRED_DIR, f"{fs}__{sname}.npy")
                if os.path.exists(out_f):
                    continue
                tm = time.time()
                p = run_stacking_loso(bspec, [X_sets[m] for m in mlist], y, g)
                np.save(out_f, p)
                sub_mae = np.mean([np.mean(np.abs(p[g == s] - y[g == s])) for s in subjects])
                print(f"  {fs:4s} {sname:18s} MAE={sub_mae:5.2f} ({time.time()-tm:5.1f}s)", flush=True)

    print(f"ALL DONE in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
