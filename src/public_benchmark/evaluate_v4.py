"""Evaluate all cached v4 LOSO OOF predictions and quantify exact modality error deviations
(especially Speech+Face COMBINED vs Speech+Face+Physiology COMBINED, plus SFH vs SF).

Outputs in stai_models/v4/:
  - results_v4.csv                  (every (feature_set, model): per-subject MAE/RMSE + SD, pooled MAE/RMSE, R², Pearson r + CI, Spearman r, within-subject r)
  - modality_comparison_v4.csv      (paired per-subject ΔMAE, ΔRMSE, 95% bootstrap CIs, Wilcoxon p, Holm p, sign-test p, n_better, ΔR², Δr, Δrho for SFP vs SF, SFH vs SF, SFP vs SFc, vs baselines)
  - oof/oof_predictions_v4.csv      (full 542-row OOF prediction table across all models & modality sets)
  - oof/per_subject_mae_v4.csv      (49-subject per-participant MAE table)
  - oof/per_subject_rmse_v4.csv     (49-subject per-participant RMSE table)
  - summary_facts_v4.json           (machine-readable headline metrics for downstream decks & verification)
"""
import glob
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from common_v4 import HERE

PRED_DIR = os.path.join(HERE, "preds")
OOF_DIR = os.path.join(HERE, "oof")
os.makedirs(OOF_DIR, exist_ok=True)


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals), dtype=float)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def within_subject_corrs(y, p, g, ids):
    pr_list, sr_list = [], []
    for s in ids:
        m = g == s
        if m.sum() >= 3 and np.std(y[m]) > 0 and np.std(p[m]) > 0:
            pr_list.append(pearsonr(p[m], y[m])[0])
            sr_list.append(spearmanr(p[m], y[m])[0])
    return (
        float(np.mean(pr_list)) if pr_list else np.nan,
        float(np.mean(sr_list)) if sr_list else np.nan,
    )


def main():
    rows = pd.read_csv(os.path.join(PRED_DIR, "rows.csv"))
    y = rows.STAI.values.astype(float)
    g = rows.ID.values
    ids = np.unique(g)
    n_subj = len(ids)
    subj_idx = [np.where(g == s)[0] for s in ids]

    # Fixed-seed 10,000-resample participant bootstrap
    rng = np.random.default_rng(42)
    B = rng.integers(0, n_subj, size=(10000, n_subj))
    B_corr = B[:2000]  # 2,000 participant resamples for correlation CIs

    npy_files = sorted(glob.glob(os.path.join(PRED_DIR, "*.npy")))
    preds = {os.path.basename(f)[:-4]: np.load(f) for f in npy_files}

    # Build OOF and per-subject MAE/RMSE matrices cleanly (zero DataFrame fragmentation)
    oof_cols = {}
    sub_mae_cols = {}
    sub_rmse_cols = {}

    E_mae = {}
    E_rmse = {}
    metrics_map = {}
    res_rows = []

    for key, p in preds.items():
        fs, model = key.split("__", 1)
        oof_cols[key] = p
        s_mae = np.array([np.mean(np.abs(p[ix] - y[ix])) for ix in subj_idx])
        s_rmse = np.array([np.sqrt(np.mean((p[ix] - y[ix]) ** 2)) for ix in subj_idx])
        E_mae[key] = s_mae
        E_rmse[key] = s_rmse
        sub_mae_cols[key] = s_mae
        sub_rmse_cols[key] = s_rmse

        pooled_mae = float(np.mean(np.abs(p - y)))
        pooled_rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        pooled_r2 = float(1.0 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))

        if np.std(p) > 0:
            pr, pr_p = pearsonr(p, y)
            sr, sr_p = spearmanr(p, y)
            # Participant-cluster bootstrap for Pearson r
            rb = []
            for b in B_corr:
                k_ix = np.concatenate([subj_idx[j] for j in b])
                if np.std(p[k_ix]) > 0 and np.std(y[k_ix]) > 0:
                    rb.append(np.corrcoef(p[k_ix], y[k_ix])[0, 1])
            pr_ci_lo, pr_ci_hi = (float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))) if rb else (np.nan, np.nan)
        else:
            pr = pr_p = sr = sr_p = pr_ci_lo = pr_ci_hi = np.nan

        wr, ws = within_subject_corrs(y, p, g, ids)

        rec = dict(
            feature_set=fs,
            model=model,
            MAE=float(s_mae.mean()),
            MAE_sd=float(s_mae.std(ddof=1)),
            RMSE=float(s_rmse.mean()),
            RMSE_sd=float(s_rmse.std(ddof=1)),
            pooled_MAE=pooled_mae,
            pooled_RMSE=pooled_rmse,
            pooled_R2=pooled_r2,
            pearson_r=float(pr) if np.isfinite(pr) else np.nan,
            pearson_p=float(pr_p) if np.isfinite(pr_p) else np.nan,
            pearson_ci_lo=pr_ci_lo,
            pearson_ci_hi=pr_ci_hi,
            spearman_r=float(sr) if np.isfinite(sr) else np.nan,
            spearman_p=float(sr_p) if np.isfinite(sr_p) else np.nan,
            within_subj_pearson_r=wr,
            within_subj_spearman_r=ws,
            pred_mean=float(p.mean()),
            pred_sd=float(p.std()),
            pred_min=float(p.min()),
            pred_max=float(p.max()),
        )
        metrics_map[key] = rec
        res_rows.append(rec)

    meta_subj = pd.DataFrame({"ID": ids, "n_recordings": [len(ix) for ix in subj_idx], "mean_STAI": [y[ix].mean() for ix in subj_idx]})
    oof_df = pd.concat([rows, pd.DataFrame(oof_cols)], axis=1)
    sub_mae_df = pd.concat([meta_subj, pd.DataFrame(sub_mae_cols)], axis=1)
    sub_rmse_df = pd.concat([meta_subj, pd.DataFrame(sub_rmse_cols)], axis=1)

    res_df = pd.DataFrame(res_rows).sort_values(["feature_set", "MAE"]).reset_index(drop=True)
    res_df.to_csv(os.path.join(HERE, "results_v4.csv"), index=False)
    oof_df.to_csv(os.path.join(OOF_DIR, "oof_predictions_v4.csv"), index=False)
    sub_mae_df.to_csv(os.path.join(OOF_DIR, "per_subject_mae_v4.csv"), index=False)
    sub_rmse_df.to_csv(os.path.join(OOF_DIR, "per_subject_rmse_v4.csv"), index=False)

    # Paired comparisons
    def compare_pair(family: str, model_label: str, key_a: str, key_b: str) -> dict:
        d_mae = E_mae[key_a] - E_mae[key_b]
        d_rmse = E_rmse[key_a] - E_rmse[key_b]
        bs_mae = d_mae[B].mean(axis=1)
        bs_rmse = d_rmse[B].mean(axis=1)
        try:
            w_mae_p = float(wilcoxon(d_mae).pvalue)
        except ValueError:
            w_mae_p = 1.0
        try:
            w_rmse_p = float(wilcoxon(d_rmse).pvalue)
        except ValueError:
            w_rmse_p = 1.0

        n_a_better = int((d_mae < 0).sum())
        n_b_better = int((d_mae > 0).sum())
        n_ties = int((d_mae == 0).sum())
        n_nonzero = n_a_better + n_b_better
        sign_p = float(binomtest(n_a_better, n_nonzero, 0.5).pvalue) if n_nonzero > 0 else 1.0

        ma, mb = metrics_map[key_a], metrics_map[key_b]
        return dict(
            family=family,
            model=model_label,
            A=key_a,
            B=key_b,
            MAE_A=ma["MAE"],
            MAE_B=mb["MAE"],
            delta_MAE=float(d_mae.mean()),
            delta_MAE_ci_lo=float(np.percentile(bs_mae, 2.5)),
            delta_MAE_ci_hi=float(np.percentile(bs_mae, 97.5)),
            pct_change_MAE=float(100.0 * d_mae.mean() / mb["MAE"]),
            wilcoxon_p_MAE=w_mae_p,
            RMSE_A=ma["RMSE"],
            RMSE_B=mb["RMSE"],
            delta_RMSE=float(d_rmse.mean()),
            delta_RMSE_ci_lo=float(np.percentile(bs_rmse, 2.5)),
            delta_RMSE_ci_hi=float(np.percentile(bs_rmse, 97.5)),
            wilcoxon_p_RMSE=w_rmse_p,
            R2_A=ma["pooled_R2"],
            R2_B=mb["pooled_R2"],
            delta_R2=float(ma["pooled_R2"] - mb["pooled_R2"]),
            pearson_r_A=ma["pearson_r"],
            pearson_r_B=mb["pearson_r"],
            delta_pearson_r=(
                float(ma["pearson_r"] - mb["pearson_r"])
                if (np.isfinite(ma["pearson_r"]) and np.isfinite(mb["pearson_r"]))
                else np.nan
            ),
            spearman_r_A=ma["spearman_r"],
            spearman_r_B=mb["spearman_r"],
            delta_spearman_r=(
                float(ma["spearman_r"] - mb["spearman_r"])
                if (np.isfinite(ma["spearman_r"]) and np.isfinite(mb["spearman_r"]))
                else np.nan
            ),
            n_A_better=n_a_better,
            n_B_better=n_b_better,
            n_ties=n_ties,
            n_subjects=n_subj,
            sign_test_p=sign_p,
        )

    all_models = sorted({k.split("__", 1)[1] for k in preds if not k.startswith("none__")})
    comp_rows = []

    # Primary & secondary modality-ablation families
    for fam, a_fs, b_fs in (
        ("SFP_vs_SF", "SFP", "SF"),
        ("SFH_vs_SF", "SFH", "SF"),
        ("SFP_vs_SFH", "SFP", "SFH"),
        ("SFP_vs_SFc_shrinkage", "SFP", "SFc"),
        ("SFc_shrinkage_vs_SF", "SFc", "SF"),
        ("SFP_vs_SFc_med_shrinkage", "SFP", "SFc_med"),
    ):
        for m in all_models:
            ka, kb = f"{a_fs}__{m}", f"{b_fs}__{m}"
            if ka in preds and kb in preds:
                comp_rows.append(compare_pair(fam, m, ka, kb))

    # Every model vs constant baselines (mean & median)
    for base in ("mean", "median"):
        for k in sorted(preds):
            if not k.startswith(("none__", "SFc__", "SFc_med__")):
                comp_rows.append(compare_pair(f"vs_{base}", k.split("__", 1)[1], k, f"none__{base}"))

    # Median vs mean baseline
    comp_rows.append(compare_pair("baseline_compare", "median_vs_mean", "none__median", "none__mean"))

    comp_df = pd.DataFrame(comp_rows)
    comp_df["holm_p_MAE"] = comp_df.groupby("family")["wilcoxon_p_MAE"].transform(lambda s: holm_adjust(s.values))
    comp_df["holm_p_RMSE"] = comp_df.groupby("family")["wilcoxon_p_RMSE"].transform(lambda s: holm_adjust(s.values))
    comp_df.to_csv(os.path.join(HERE, "modality_comparison_v4.csv"), index=False)

    # Headline summary facts JSON
    sfp_vs_sf = comp_df[comp_df.family == "SFP_vs_SF"].copy()
    sfp_vs_sf_early = sfp_vs_sf[~sfp_vs_sf.model.str.startswith(("late_", "stack_"))]
    sfh_vs_sf = comp_df[comp_df.family == "SFH_vs_SF"].copy()
    sfh_vs_sf_early = sfh_vs_sf[~sfh_vs_sf.model.str.startswith(("late_", "stack_"))]

    best_by_mod = {}
    for fs in ("S", "F", "P", "H", "SF", "SFH", "SFP"):
        sub = res_df[res_df.feature_set == fs].sort_values("MAE")
        b = sub.iloc[0]
        best_by_mod[fs] = {
            "best_model": b["model"],
            "MAE": round(float(b["MAE"]), 4),
            "MAE_sd": round(float(b["MAE_sd"]), 4),
            "RMSE": round(float(b["RMSE"]), 4),
            "RMSE_sd": round(float(b["RMSE_sd"]), 4),
            "pooled_R2": round(float(b["pooled_R2"]), 4),
            "pearson_r": round(float(b["pearson_r"]), 4) if np.isfinite(b["pearson_r"]) else None,
            "spearman_r": round(float(b["spearman_r"]), 4) if np.isfinite(b["spearman_r"]) else None,
        }

    catboost_summary = {}
    for cb_m in ("catboost_mae", "catboost_rmse", "catboost_tuned", "late_catboost_mae", "stack_catboost_mae"):
        sub = res_df[res_df.model == cb_m].set_index("feature_set")
        if len(sub) == 0:
            continue
        catboost_summary[cb_m] = {
            fs: {
                "MAE": round(float(sub.loc[fs, "MAE"]), 4),
                "RMSE": round(float(sub.loc[fs, "RMSE"]), 4),
                "pooled_R2": round(float(sub.loc[fs, "pooled_R2"]), 4),
                "pearson_r": round(float(sub.loc[fs, "pearson_r"]), 4),
                "spearman_r": round(float(sub.loc[fs, "spearman_r"]), 4),
            }
            for fs in sub.index
            if fs in ("S", "F", "P", "H", "SF", "SFH", "SFP")
        }

    facts = {
        "n_participants": int(n_subj),
        "n_recordings": int(len(y)),
        "baselines": {
            "training_mean": {
                "MAE": round(metrics_map["none__mean"]["MAE"], 4),
                "RMSE": round(metrics_map["none__mean"]["RMSE"], 4),
            },
            "training_median": {
                "MAE": round(metrics_map["none__median"]["MAE"], 4),
                "RMSE": round(metrics_map["none__median"]["RMSE"], 4),
            },
        },
        "best_model_per_modality": best_by_mod,
        "catboost_summary": catboost_summary,
        "SFP_vs_SF_all_models": {
            "n_models": int(len(sfp_vs_sf)),
            "delta_MAE_mean": round(float(sfp_vs_sf.delta_MAE.mean()), 4),
            "delta_MAE_median": round(float(sfp_vs_sf.delta_MAE.median()), 4),
            "delta_MAE_min": round(float(sfp_vs_sf.delta_MAE.min()), 4),
            "delta_MAE_max": round(float(sfp_vs_sf.delta_MAE.max()), 4),
            "delta_RMSE_mean": round(float(sfp_vs_sf.delta_RMSE.mean()), 4),
            "n_CI_below_zero": int((sfp_vs_sf.delta_MAE_ci_hi < 0).sum()),
            "n_CI_above_zero": int((sfp_vs_sf.delta_MAE_ci_lo > 0).sum()),
            "min_wilcoxon_p": round(float(sfp_vs_sf.wilcoxon_p_MAE.min()), 4),
            "min_holm_p": round(float(sfp_vs_sf.holm_p_MAE.min()), 4),
        },
        "SFP_vs_SF_early_fusion_only": {
            "n_models": int(len(sfp_vs_sf_early)),
            "delta_MAE_mean": round(float(sfp_vs_sf_early.delta_MAE.mean()), 4),
            "delta_MAE_min": round(float(sfp_vs_sf_early.delta_MAE.min()), 4),
            "delta_MAE_max": round(float(sfp_vs_sf_early.delta_MAE.max()), 4),
            "n_CI_below_zero": int((sfp_vs_sf_early.delta_MAE_ci_hi < 0).sum()),
            "min_wilcoxon_p": round(float(sfp_vs_sf_early.wilcoxon_p_MAE.min()), 4),
            "min_holm_p": round(float(sfp_vs_sf_early.holm_p_MAE.min()), 4),
        },
        "SFH_vs_SF_early_fusion_only": {
            "n_models": int(len(sfh_vs_sf_early)),
            "delta_MAE_mean": round(float(sfh_vs_sf_early.delta_MAE.mean()), 4),
            "delta_MAE_min": round(float(sfh_vs_sf_early.delta_MAE.min()), 4),
            "delta_MAE_max": round(float(sfh_vs_sf_early.delta_MAE.max()), 4),
            "n_CI_below_zero": int((sfh_vs_sf_early.delta_MAE_ci_hi < 0).sum()),
            "min_wilcoxon_p": round(float(sfh_vs_sf_early.wilcoxon_p_MAE.min()), 4),
            "min_holm_p": round(float(sfh_vs_sf_early.holm_p_MAE.min()), 4),
        },
        "vs_median_baseline": {
            "n_configs": int(len(comp_df[comp_df.family == "vs_median"])),
            "n_lower_MAE_than_median": int((comp_df[comp_df.family == "vs_median"].delta_MAE < 0).sum()),
            "n_CI_below_zero": int((comp_df[comp_df.family == "vs_median"].delta_MAE_ci_hi < 0).sum()),
            "min_holm_p": round(float(comp_df[comp_df.family == "vs_median"].holm_p_MAE.min()), 4),
        },
        "vs_mean_baseline": {
            "n_configs": int(len(comp_df[comp_df.family == "vs_mean"])),
            "n_lower_MAE_than_mean": int((comp_df[comp_df.family == "vs_mean"].delta_MAE < 0).sum()),
            "n_CI_below_zero": int((comp_df[comp_df.family == "vs_mean"].delta_MAE_ci_hi < 0).sum()),
            "min_holm_p": round(float(comp_df[comp_df.family == "vs_mean"].holm_p_MAE.min()), 4),
        },
    }
    with open(os.path.join(HERE, "summary_facts_v4.json"), "w") as f:
        json.dump(facts, f, indent=2)

    # Console report
    print(f"\n=== v4 EVALUATION SUMMARY ({n_subj} subjects, {len(y)} recordings) ===")
    print(f"Constant baselines: mean MAE={metrics_map['none__mean']['MAE']:.3f} (RMSE={metrics_map['none__mean']['RMSE']:.3f}) | "
          f"median MAE={metrics_map['none__median']['MAE']:.3f} (RMSE={metrics_map['none__median']['RMSE']:.3f})\n")

    piv = res_df[res_df.feature_set.isin(["S", "F", "P", "H", "SF", "SFH", "SFP"])].pivot(
        index="model", columns="feature_set", values="MAE"
    )[["S", "F", "P", "H", "SF", "SFH", "SFP"]]
    print("Per-subject MAE across modalities (STAI points, lower is better):")
    print(piv.round(3).to_string())

    print("\n=== PRIMARY COMPARISON: SFP (Speech+Face+Physio) minus SF (Speech+Face) ===")
    cols_show = ["model", "MAE_A", "MAE_B", "delta_MAE", "delta_MAE_ci_lo", "delta_MAE_ci_hi", "delta_RMSE", "wilcoxon_p_MAE", "holm_p_MAE", "n_A_better"]
    print(sfp_vs_sf[cols_show].sort_values("delta_MAE").round(3).to_string(index=False))

    print("\n=== LATE-FUSION SHRINKAGE CONTROL: SFP minus SFc=(S+F+train_mean)/3 ===")
    sfc = comp_df[comp_df.family == "SFP_vs_SFc_shrinkage"]
    print(sfc[cols_show].sort_values("delta_MAE").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
