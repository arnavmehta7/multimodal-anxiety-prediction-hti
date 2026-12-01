#!/usr/bin/env python3
"""Generate publication-grade 300-DPI charts directly from verified files in stai_models/v4/."""

import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V4 = os.path.join(ROOT, "stai_models", "v4")
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

# Nocturnal Telemetry x Editorial Science palette
WHITE = "#FFFFFF"
INK = "#111E1C"
MUTED = "#4E625D"
RULE = "#D5DFDB"
GRID = "#E7EEEC"
TEAL = "#1E6B63"
TEAL_MID = "#4E958C"
TEAL_LIGHT = "#CFE3DF"
CRIMSON = "#C94038"
OCHRE = "#C4841D"
OCHRE_DARK = "#8F5D0A"
SLATE = "#7A8C87"

plt.rcParams.update({
    "font.family": "Avenir Next",
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
})

DISPLAY_NAMES = {
    "late_svr": "Late Fusion: SVR",
    "late_catboost_mae": "Late Fusion: CatBoost (MAE)",
    "svr": "SVR (RBF)",
    "late_ridge": "Late Fusion: Ridge",
    "late_lgbm_l1": "Late Fusion: LightGBM (L1)",
    "knn": "k-Nearest Neighbors",
    "ridge": "Ridge Regression",
    "hgb_l1": "HistGB (L1)",
    "late_catboost_rmse": "Late Fusion: CatBoost (RMSE)",
    "stack_ridge": "Stacked Ridge",
    "lgbm_l1": "LightGBM (L1)",
    "late_xgb_l1": "Late Fusion: XGBoost (L1)",
    "ada": "AdaBoost",
    "huber": "Huber Regressor",
    "stack_catboost_mae": "Stacked CatBoost (MAE)",
    "enet": "ElasticNet",
    "kbest_ridge": "SelectKBest + Ridge",
    "catboost_tuned": "CatBoost (Nested-CV Tuned)",
    "catboost_mae": "CatBoostRegressor (MAE)",
    "xgb_l1": "XGBoost (L1)",
    "late_rf": "Late Fusion: Random Forest",
    "extratrees": "Extra Trees",
    "catboost_rmse": "CatBoostRegressor (RMSE)",
    "bayesridge": "Bayesian Ridge",
    "mlp_reg": "Regularized MLP",
    "lgbm": "LightGBM (L2)",
    "rf": "Random Forest",
    "xgb": "XGBoost (L2)",
    "pls": "Partial Least Squares",
}


def clean_ax(ax, keep=("bottom", "left")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        if s in keep:
            ax.spines[s].set_color("#B8C5C0")
            ax.spines[s].set_linewidth(0.85)
    ax.tick_params(length=3, color="#B8C5C0")


def make_eda_distribution():
    """Slide 3: Dual-panel STAI-Y1 histogram + mean STAI by task (from table_v4.pkl & dataset_audit_v4.json)."""
    with open(os.path.join(V4, "table_v4.pkl"), "rb") as f:
        df = pickle.load(f)
    with open(os.path.join(V4, "dataset_audit_v4.json")) as f:
        audit = json.load(f)

    sub = df[df["complete"]].copy()
    stai = sub["STAI"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.1, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.02, 1.12]})
    fig.patch.set_facecolor(WHITE)

    bins = np.arange(20, 80, 4)
    med = float(audit["stai_complete"]["median"])
    mean = float(audit["stai_complete"]["mean"])
    q25 = float(audit["stai_complete"]["q25"])
    q75 = float(audit["stai_complete"]["q75"])
    tail_pct = float((stai >= 52).mean() * 100.0)

    ax1.axvspan(q25, q75, color=TEAL_LIGHT, alpha=0.45, zorder=0, label=f"IQR ({int(q25)}–{int(q75)})")
    for gy in (25, 50, 75, 100, 125):
        ax1.axhline(gy, color=GRID, lw=0.8, zorder=0)
    ax1.hist(stai, bins=bins, color=TEAL, edgecolor=WHITE, linewidth=0.9, alpha=0.92, zorder=2)
    ax1.axvline(med, color=CRIMSON, lw=1.8, ls="-", zorder=3)
    ax1.axvline(mean, color=OCHRE, lw=1.6, ls="--", zorder=3)

    ax1.text(med - 0.9, 139, f"Median {med:.0f}", ha="right", va="top", fontsize=9.2, fontweight="bold", color=CRIMSON)
    ax1.text(mean + 1.1, 139, f"Mean {mean:.1f}\n(SD {audit['stai_complete']['sd']:.1f})", ha="left", va="top", fontsize=9.0, fontweight="bold", color=OCHRE_DARK)
    ax1.text(60, 44, f"Sparse high-anxiety tail\n(only {tail_pct:.1f}% >= 52)", ha="center", va="center", fontsize=8.8, color=MUTED)

    ax1.set_xlim(19, 78)
    ax1.set_ylim(0, 146)
    ax1.set_yticks([0, 25, 50, 75, 100, 125])
    ax1.set_xticks([20, 30, 40, 50, 60, 70, 76])
    ax1.set_xlabel("Self-reported STAI-Y1 score (20–80 scale)", fontsize=9.8, color=MUTED)
    ax1.set_ylabel("Number of recordings (n = 542)", fontsize=9.8, color=MUTED)
    ax1.set_title("A. Reported anxiety clusters low and right-skewed", fontsize=11.0, fontweight="bold", loc="left", color=INK, pad=10)
    clean_ax(ax1, keep=("bottom", "left"))
    ax1.legend(loc="upper right", frameon=False, fontsize=9.0)

    tasks = pd.DataFrame(audit["task_stai_summary_complete"])
    nice_task = {
        "n-back": "N-back memory",
        "mat": "Mental arithmetic",
        "stroophard": "Stroop (hard)",
        "stroopeasy": "Stroop (easy)",
        "cobot-task": "Cobot collaboration",
        "hanoi": "Tower of Hanoi",
        "rest": "Quiet rest",
        "manual-task": "Manual assembly",
        "meditation": "Guided meditation",
    }
    tasks["label"] = tasks["task"].map(nice_task)
    y = np.arange(len(tasks))

    for gx in (25, 30, 35, 40, 45, 50):
        ax2.axvline(gx, color=GRID, lw=0.8, zorder=0)
    ax2.axvline(mean, color=SLATE, lw=1.0, ls=":", zorder=1)

    for i, row in tasks.iterrows():
        is_top = i < 3
        col = CRIMSON if is_top else (OCHRE if i < 6 else TEAL)
        ax2.plot([row["iqr_low"], row["iqr_high"]], [i, i], color=col, lw=4.0, alpha=0.28, solid_capstyle="round", zorder=2)
        ax2.scatter(row["mean_STAI"], i, color=col, s=64, edgecolors=WHITE, linewidths=1.0, zorder=4)
        ax2.text(row["iqr_high"] + 0.75, i, f"{row['mean_STAI']:.1f}  (n={int(row['n_recordings'])})",
                 va="center", ha="left", fontsize=8.6, color=INK if is_top else MUTED, fontweight="bold" if is_top else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(tasks["label"], fontsize=9.6, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(22, 56.5)
    ax2.set_xticks([25, 30, 35, 40, 45, 50])
    ax2.set_xlabel("Mean STAI-Y1 score (shaded bar = IQR)", fontsize=9.8, color=MUTED)
    ax2.set_title("B. Timed cognitive stressors lift anxiety by +11 points", fontsize=11.0, fontweight="bold", loc="left", color=INK, pad=10)
    clean_ax(ax2, keep=("bottom", "left"))

    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.14, wspace=0.33)
    out = os.path.join(CHARTS, "pub_eda_distribution.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_paper_repro_chart():
    """Slide 4: Published Paper Table I vs Verified v4 LOSO vs Mean Baseline & Leaky 10-Fold."""
    with open(os.path.join(V4, "paper_repro_verified.json")) as f:
        pr = json.load(f)

    pub_stai = pr["paper_published"]["STAI-Y1"]
    win = pr["window_level_reproduction"]["STAI"]

    def parse_pub(s):
        parts = s.split("+/-")
        return float(parts[0].strip()), float(parts[1].strip())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 4.55), dpi=300, sharey=True)
    fig.patch.set_facecolor(WHITE)

    models = ["RF", "AB", "XGB", "CatBoost"]
    x = np.arange(len(models))
    w = 0.35

    for ax, mod_key, title in [
        (ax1, "Voice", "Voice (15,885 win · 47 subj)"),
        (ax2, "Physio", "Physiology (2,821 win · 52 subj)"),
    ]:
        for gy in (0.1, 0.2, 0.3, 0.4):
            ax.axhline(gy, color=GRID, lw=0.85, zorder=0)

        base_m = win[mod_key]["mean_baseline_loso_rmse"]["mean"]
        ax.axhline(base_m, color=SLATE, lw=1.45, ls="--", zorder=2,
                   label="No-model mean baseline" if ax is ax1 else None)
        # Put crisp baseline annotation cleanly at top-right ABOVE all bars
        ax.text(3.45, 0.415, f"Baseline: {base_m:.3f}", ha="right", va="center",
                fontsize=8.3, fontweight="bold", color=MUTED,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F2F5F4", ec=RULE, lw=0.7))

        for i, m in enumerate(models):
            v4_m = win[mod_key]["models"][m]["LOSO_rmse"]["mean"]
            if m in pub_stai[mod_key]:
                pm, _ = parse_pub(pub_stai[mod_key][m])
                ax.bar(x[i] - w / 2, pm, width=w, color=TEAL_LIGHT, edgecolor=TEAL, linewidth=1.1, zorder=3,
                       label="Paper Table I (2025)" if (ax is ax1 and i == 0) else None)
                # Place label cleanly inside or above bar without touching sibling label
                if abs(pm - v4_m) < 0.03:
                    ax.text(x[i] - w / 2, pm - 0.025, f"{pm:.2f}", ha="center", va="top",
                            fontsize=8.0, fontweight="bold", color=TEAL, zorder=5)
                else:
                    ax.text(x[i] - w / 2, pm + 0.008, f"{pm:.2f}", ha="center", va="bottom",
                            fontsize=8.2, fontweight="bold", color=TEAL, zorder=5)

            cx = x[i] + w / 2 if i < 3 else x[i]
            col = OCHRE if m == "CatBoost" else CRIMSON
            lbl = None
            if ax is ax1 and i == 0:
                lbl = "v4 Verified LOSO"
            elif ax is ax1 and i == 3:
                lbl = "v4 CatBoost (new)"
            ax.bar(cx, v4_m, width=w, color=col, alpha=0.92, zorder=3, label=lbl)
            ax.text(cx, v4_m + 0.008, f"{v4_m:.3f}", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color=OCHRE_DARK if m == "CatBoost" else CRIMSON, zorder=5)

            if "diagnostic_leaky_random_10fold_windows_rmse" in win[mod_key]["models"][m]:
                lk = win[mod_key]["models"][m]["diagnostic_leaky_random_10fold_windows_rmse"]["mean"]
                ax.scatter(cx, lk, marker="D", s=34, color=INK, edgecolors=WHITE, linewidths=0.8, zorder=6,
                           label="Leaky 10-fold (diag.)" if (ax is ax1 and i == 0) else None)

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9.6, fontweight="medium")
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(0.0, 0.455)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_title(title, fontsize=10.3, fontweight="bold", loc="left", color=INK, pad=10)
        clean_ax(ax, keep=("bottom", "left") if ax is ax1 else ("bottom",))
        if ax is ax2:
            ax.tick_params(axis="y", length=0)

    ax1.set_ylabel("Per-subject min–max RMSE (0–1, lower is better)", fontsize=9.4, color=MUTED)
    handles, labels = ax1.get_legend_handles_labels()
    # Order legend nicely
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=3, frameon=False, fontsize=8.3, handletextpad=0.4, columnspacing=1.1)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.80, bottom=0.10, wspace=0.10)
    out = os.path.join(CHARTS, "pub_paper_repro.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_model_benchmark():
    """Slide 5: Wide horizontal dot/dumbbell leaderboard of SF vs SFP across 20 key models (highlighting CatBoost)."""
    res = pd.read_csv(os.path.join(V4, "results_v4.csv"))
    sf = res[res["feature_set"] == "SF"].set_index("model")
    sfp = res[res["feature_set"] == "SFP"].set_index("model")
    base = res[res["feature_set"] == "none"].set_index("model")
    mean_mae = float(base.loc["mean", "MAE"])
    med_mae = float(base.loc["median", "MAE"])

    selected = [
        "late_svr", "late_catboost_mae", "svr", "late_ridge", "late_lgbm_l1",
        "knn", "ridge", "hgb_l1", "late_catboost_rmse", "lgbm_l1",
        "ada", "huber", "stack_catboost_mae", "enet", "catboost_tuned",
        "catboost_mae", "xgb_l1", "catboost_rmse", "rf", "xgb"
    ]
    order = sorted(selected, key=lambda m: float(sfp.loc[m, "MAE"]))
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(8.45, 5.15), dpi=300)
    fig.patch.set_facecolor(WHITE)

    for gx in (6.9, 7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7):
        ax.axvline(gx, color=GRID, lw=0.75, zorder=0)

    ax.axvline(med_mae, color=CRIMSON, lw=1.35, ls="--", zorder=2)
    ax.axvline(mean_mae, color=SLATE, lw=1.25, ls=":", zorder=2)
    ax.text(med_mae + 0.012, -0.85, f"Median ({med_mae:.2f})", ha="left", va="bottom",
            fontsize=8.4, fontweight="bold", color=CRIMSON)
    ax.text(mean_mae + 0.012, -0.85, f"Mean ({mean_mae:.2f})", ha="left", va="bottom",
            fontsize=8.4, fontweight="bold", color=MUTED)

    for i, m in enumerate(order):
        is_cb = "catboost" in m
        if is_cb:
            ax.axhspan(i - 0.44, i + 0.44, color="#FDF6EA", zorder=0)
        elif i % 2 == 1:
            ax.axhspan(i - 0.44, i + 0.44, color="#F7FAF9", zorder=0)

        a = float(sf.loc[m, "MAE"])
        b = float(sfp.loc[m, "MAE"])
        r_sfp = float(sfp.loc[m, "pearson_r"])

        line_col = OCHRE if is_cb else "#B8C7C2"
        ax.plot([a, b], [i, i], color=line_col, lw=2.3, zorder=2)
        ax.scatter(a, i, marker="o", s=46, color=TEAL_LIGHT, edgecolors=TEAL, linewidths=1.1, zorder=3)
        ax.scatter(b, i, marker="D", s=50 if is_cb else 44,
                   color=OCHRE if is_cb else TEAL, edgecolors=WHITE, linewidths=0.75, zorder=4)

        ax.text(7.92, i, f"{a:.2f}", ha="center", va="center", fontsize=8.3, color=MUTED)
        ax.text(8.08, i, f"{b:.2f}", ha="center", va="center", fontsize=8.4,
                fontweight="bold" if is_cb else "medium", color=OCHRE_DARK if is_cb else INK)
        ax.text(8.25, i, f"{r_sfp:+.2f}", ha="center", va="center", fontsize=8.2,
                color=TEAL if r_sfp >= 0.10 else MUTED, fontweight="bold" if r_sfp >= 0.12 else "normal")

    ax.axvline(7.82, color=RULE, lw=0.9, zorder=1)
    ax.text(7.92, -0.85, "SF", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL)
    ax.text(8.08, -0.85, "SFP", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(8.25, -0.85, "r(SFP)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES[m] for m in order], fontsize=9.1)
    for tick, m in zip(ax.get_yticklabels(), order):
        if "catboost" in m:
            tick.set_fontweight("bold")
            tick.set_color(OCHRE_DARK)
        else:
            tick.set_color(INK)

    ax.set_ylim(len(order) - 0.3, -1.45)
    ax.set_xlim(6.77, 8.36)
    ax.set_xticks([6.9, 7.1, 7.3, 7.5, 7.7])
    ax.set_xlabel("Per-subject LOSO MAE in STAI points (49 unseen subjects, lower is better)", fontsize=9.5, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(6.77, 7.78)

    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=7, mfc=TEAL_LIGHT, mec=TEAL, mew=1.2, label="Speech + Face (SF)"),
        plt.Line2D([], [], ls="", marker="D", ms=6.8, mfc=TEAL, mec=WHITE, label="Speech + Face + Physio (SFP)"),
        plt.Line2D([], [], ls="", marker="D", ms=7.2, mfc=OCHRE, mec=WHITE, label="CatBoostRegressor variants"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.99), ncol=3, frameon=False,
               fontsize=8.6, handletextpad=0.35, columnspacing=1.1)
    fig.subplots_adjust(left=0.30, right=0.985, top=0.90, bottom=0.11)
    out = os.path.join(CHARTS, "pub_model_benchmark.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_ablation_forest():
    """Slide 6 HERO: Paired error-deviation forest plot (SFP minus SF) with 95% bootstrap CIs and stats columns."""
    comp = pd.read_csv(os.path.join(V4, "modality_comparison_v4.csv"))
    c = comp[comp["family"] == "SFP_vs_SF"].copy()

    keep = [
        "lgbm", "ada", "lgbm_l1", "hgb_l1", "late_catboost_rmse", "xgb",
        "late_lgbm_l1", "late_catboost_mae", "catboost_rmse", "catboost_tuned",
        "late_xgb_l1", "extratrees", "late_ridge", "catboost_mae", "ridge",
        "xgb_l1", "enet", "knn", "stack_catboost_mae", "late_svr",
        "rf", "svr", "huber", "mlp_reg", "pls"
    ]
    c = c[c["model"].isin(keep)].sort_values("delta_MAE", ascending=True).reset_index(drop=True)
    y = np.arange(len(c))

    fig, ax = plt.subplots(figsize=(8.65, 5.15), dpi=300)
    fig.patch.set_facecolor(WHITE)

    for gx in (-0.5, -0.25, 0.25, 0.5, 0.75):
        ax.axvline(gx, color=GRID, lw=0.75, zorder=0)
    ax.axvline(0.0, color=INK, lw=1.25, zorder=1)
    ax.axvspan(-0.78, 0.0, color="#F3F9F7", alpha=0.65, zorder=0)

    for i, row in c.iterrows():
        m = row["model"]
        is_cb = "catboost" in m
        if is_cb:
            ax.axhspan(i - 0.44, i + 0.44, color="#FDF6EA", zorder=0)

        d = float(row["delta_MAE"])
        lo = float(row["delta_MAE_ci_lo"])
        hi = float(row["delta_MAE_ci_hi"])
        dr = float(row["delta_RMSE"])
        dp = float(row["wilcoxon_p_MAE"])
        nb = int(row["n_A_better"])

        if hi < 0:
            col = OCHRE if is_cb else TEAL
        elif is_cb:
            col = OCHRE
        elif d < 0:
            col = TEAL_MID
        else:
            col = CRIMSON

        ax.plot([lo, hi], [i, i], color=col, lw=2.0 if is_cb else 1.65, solid_capstyle="round", zorder=3)
        ax.scatter(d, i, marker="D" if is_cb else "o", s=46 if is_cb else 36,
                   color=col, edgecolors=WHITE, linewidths=0.75, zorder=4)

        ax.text(1.16, i, f"{d:+.3f}", ha="center", va="center", fontsize=8.0,
                fontweight="bold" if (is_cb or hi < 0) else "normal",
                color=OCHRE_DARK if is_cb else (CRIMSON if d > 0 else INK))
        ax.text(1.42, i, f"{dr:+.3f}", ha="center", va="center", fontsize=7.9, color=MUTED)
        ax.text(1.66, i, f"{dp:.3f}", ha="center", va="center", fontsize=7.9,
                fontweight="bold" if dp < 0.05 else "normal",
                color=OCHRE_DARK if dp < 0.05 else MUTED)
        ax.text(1.88, i, f"{nb}/49", ha="center", va="center", fontsize=7.9, color=MUTED)

    ax.axvline(1.01, color=RULE, lw=0.9, zorder=1)
    # Clean directional headers with no missing glyphs
    ax.text(-0.04, -1.05, "Physiology lowers error (Δ < 0)", ha="right", va="bottom", fontsize=8.3, fontweight="bold", color=TEAL)
    ax.text(0.04, -1.05, "Higher error (Δ > 0)", ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=CRIMSON)

    ax.text(1.16, -1.05, "ΔMAE", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    ax.text(1.42, -1.05, "ΔRMSE", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=MUTED)
    ax.text(1.66, -1.05, "Wilc. p", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=MUTED)
    ax.text(1.88, -1.05, "Better", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES[m] for m in c["model"]], fontsize=8.6)
    for tick, m in zip(ax.get_yticklabels(), c["model"]):
        if "catboost" in m:
            tick.set_fontweight("bold")
            tick.set_color(OCHRE_DARK)

    ax.set_ylim(len(c) - 0.3, -1.75)
    ax.set_xlim(-0.78, 2.02)
    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_xticklabels(["−0.5", "0.0", "+0.5"], fontsize=9.5)
    ax.set_xlabel("Paired ΔMAE = MAE(SFP) − MAE(SF) in STAI points with 95% participant bootstrap CI", fontsize=9.3, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(-0.78, 0.99)

    fig.subplots_adjust(left=0.29, right=0.985, top=0.94, bottom=0.11)
    out = os.path.join(CHARTS, "pub_ablation_forest.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_subject_waterfall_and_variance():
    """Slide 7: Left = Per-subject ΔMAE across all 49 subjects (late_catboost_mae); Right = Personal baseline ceiling."""
    ps = pd.read_csv(os.path.join(V4, "oof", "per_subject_mae_v4.csv"))
    res = pd.read_csv(os.path.join(V4, "results_v4.csv"))
    with open(os.path.join(V4, "table_v4.pkl"), "rb") as f:
        df = pickle.load(f)
    with open(os.path.join(V4, "dataset_audit_v4.json")) as f:
        audit = json.load(f)

    delta = (ps["SFP__late_catboost_mae"] - ps["SF__late_catboost_mae"]).to_numpy(dtype=float)
    d_sorted = np.sort(delta)
    n_imp = int((d_sorted < 0).sum())
    n_deg = int((d_sorted > 0).sum())
    mean_d = float(np.mean(d_sorted))

    fig, ax = plt.subplots(figsize=(6.5, 4.35), dpi=300)
    fig.patch.set_facecolor(WHITE)
    for gy in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        ax.axhline(gy, color=GRID, lw=0.8, zorder=0)
    ax.axhline(0.0, color=INK, lw=1.1, zorder=2)

    cols = [TEAL if v < 0 else CRIMSON for v in d_sorted]
    ax.bar(np.arange(len(d_sorted)), d_sorted, width=0.78, color=cols, alpha=0.9, zorder=3)
    ax.axhline(mean_d, color=OCHRE, lw=1.6, ls="--", zorder=4)

    ax.text(4.8, -1.32, f"{n_imp} of 49 participants\nimprove with physiology", ha="left", va="bottom",
            fontsize=9.3, fontweight="bold", color=TEAL)
    ax.text(44.2, 1.24, f"{n_deg} of 49 worsen\n(near-symmetric spread)", ha="right", va="top",
            fontsize=9.3, fontweight="bold", color=CRIMSON)
    ax.text(47.8, mean_d - 0.10, f"Mean Δ = {mean_d:+.3f} pts", ha="right", va="top",
            fontsize=8.8, fontweight="bold", color=OCHRE_DARK,
            bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.88))

    ax.set_xlim(-1, 49)
    ax.set_ylim(-1.65, 1.55)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.set_xticklabels(["1", "13", "25", "37", "49"], fontsize=9.2, color=MUTED)
    ax.set_xlabel("49 held-out participants (sorted by ΔMAE)", fontsize=9.6, color=MUTED)
    ax.set_ylabel("Per-subject ΔMAE = SFP − SF (STAI pts)", fontsize=9.6, color=MUTED)
    ax.set_title("Per-subject error shifts: Late CatBoost (MAE)", fontsize=10.8, fontweight="bold", loc="left", color=INK, pad=10)
    clean_ax(ax, keep=("bottom", "left"))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.13)
    out1 = os.path.join(CHARTS, "pub_subject_waterfall.png")
    fig.savefig(out1, dpi=300)
    plt.close(fig)
    print("Wrote", out1)

    sub = df[df["complete"]]
    oracle_mae = float(sub.groupby("ID")["STAI"].apply(lambda s: np.mean(np.abs(s - s.mean()))).mean())
    base = res[res["feature_set"] == "none"].set_index("model")
    med_mae = float(base.loc["median", "MAE"])
    best_sfp = float(res[res["feature_set"] == "SFP"]["MAE"].min())
    cb_sfp = float(res[(res["feature_set"] == "SFP") & (res["model"] == "late_catboost_mae")]["MAE"].iloc[0])

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.35, 4.35), dpi=300,
                                         gridspec_kw={"height_ratios": [3.2, 1.05]})
    fig.patch.set_facecolor(WHITE)

    vals = [med_mae, best_sfp, cb_sfp, oracle_mae]
    labs = ["Constant\nMedian", "Best SFP\n(Late SVR)", "CatBoost SFP\n(Late MAE)", "Known Person\nAverage"]
    bcols = [SLATE, TEAL, OCHRE, CRIMSON]
    xs = np.arange(len(vals))
    for gy in (2, 4, 6):
        ax_top.axhline(gy, color=GRID, lw=0.8, zorder=0)
    ax_top.bar(xs, vals, width=0.56, color=bcols, alpha=0.92, zorder=3)
    for xi, v in zip(xs, vals):
        ax_top.text(xi, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)

    # Cleanly positioned above the 4.02 bar in open whitespace!
    ax_top.annotate(
        f"−{best_sfp - oracle_mae:.2f} pts\nwith baseline",
        xy=(3.0, oracle_mae + 0.92), xytext=(3.0, 6.75),
        ha="center", va="center", fontsize=8.9, fontweight="bold", color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.4),
    )
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels(labs, fontsize=9.0, color=INK)
    ax_top.set_ylim(0, 8.3)
    ax_top.set_yticks([0, 2, 4, 6, 8])
    ax_top.set_ylabel("MAE (STAI points)", fontsize=9.5, color=MUTED)
    ax_top.set_title("Unseen-person floor vs personal baseline", fontsize=10.8, fontweight="bold", loc="left", color=INK, pad=10)
    clean_ax(ax_top, keep=("bottom", "left"))

    btw = float(audit["variance_decomposition_complete"]["eta_squared_between_subject_share"]) * 100.0
    wth = float(audit["variance_decomposition_complete"]["within_subject_variance_share"]) * 100.0
    btw_sd = float(audit["variance_decomposition_complete"]["between_subject_sd_of_means"])
    wth_sd = float(audit["variance_decomposition_complete"]["mean_within_subject_sd"])

    ax_bot.barh([0], [btw], height=0.56, color=CRIMSON, alpha=0.88)
    ax_bot.barh([0], [wth], left=[btw], height=0.56, color=TEAL, alpha=0.88)
    ax_bot.text(btw / 2, 0, f"Between people: {btw:.1f}% (SD {btw_sd:.1f})",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=WHITE)
    ax_bot.text(btw + wth / 2, 0, f"Within person: {wth:.1f}% (SD {wth_sd:.1f})",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=WHITE)
    ax_bot.set_xlim(0, 100)
    ax_bot.set_ylim(-0.55, 0.55)
    ax_bot.set_title("Share of total STAI-Y1 variance (n = 542)", fontsize=9.4, fontweight="bold", loc="left", color=MUTED, pad=3)
    ax_bot.axis("off")

    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.05, hspace=0.52)
    out2 = os.path.join(CHARTS, "pub_variance_baseline.png")
    fig.savefig(out2, dpi=300)
    plt.close(fig)
    print("Wrote", out2)


if __name__ == "__main__":
    make_eda_distribution()
    make_paper_repro_chart()
    make_model_benchmark()
    make_ablation_forest()
    make_subject_waterfall_and_variance()
