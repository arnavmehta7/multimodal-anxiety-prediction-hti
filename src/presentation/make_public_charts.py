#!/usr/bin/env python3
"""Generate publication-grade 300-DPI public benchmark charts directly from verified files in stai_models/v4/.

GLOBAL VISUAL ENCODING (consistent across all slides):
  - Single sensor (1 modality): SLATE (#687A75), circle marker (o), badge '1 SENSOR'
  - Joint model (early fusion): TEAL (#1E6B63), square marker (s), badge 'JOINT'
  - Ensemble (late fusion / stacking): OCHRE (#C4841D), triangle marker (^), badge 'ENSEMBLE'
  - Sensor set encoding: hollow marker = Speech + Face; filled marker = + Physiology
  - CatBoost emphasis: BOLD row label text only (never ochre color)
  - Direction (helps / hurts): pale shaded halves + crimson text for positive deltas
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V4 = os.path.join(ROOT, "stai_models", "v4")
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

# Global design tokens
WHITE = "#FFFFFF"
PAPER = "#F8FAF9"
INK = "#111E1C"
CHARCOAL = "#273A36"
MUTED = "#4E625D"
RULE = "#D5DFDB"
GRID = "#E7EEEC"

# Global fusion encoding colors
SLATE = "#687A75"
SLATE_LIGHT = "#E6ECEA"
TEAL = "#1E6B63"
TEAL_LIGHT = "#D5E8E4"
OCHRE = "#C4841D"
OCHRE_DARK = "#8F5D0A"
OCHRE_LIGHT = "#F5E4C3"
CRIMSON = "#C94038"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10.2,
    "text.color": INK,
    "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
})

# Plain-English learner names (no "Late Fusion:" prefix — section header conveys ensemble!)
LEARNER_NAMES = {
    "svr": "SVR (RBF)",
    "knn": "k-Nearest Neighbors",
    "ridge": "Ridge",
    "hgb_l1": "HistGB (L1)",
    "lgbm_l1": "LightGBM (L1)",
    "ada": "AdaBoost",
    "huber": "Huber",
    "enet": "ElasticNet",
    "kbest_ridge": "SelectKBest + Ridge",
    "catboost_tuned": "CatBoost (nested-CV)",
    "catboost_mae": "CatBoost (MAE)",
    "catboost_rmse": "CatBoost (RMSE)",
    "xgb_l1": "XGBoost (L1)",
    "extratrees": "Extra Trees",
    "bayesridge": "Bayesian Ridge",
    "mlp_reg": "Regularized MLP",
    "lgbm": "LightGBM (L2)",
    "rf": "Random Forest",
    "xgb": "XGBoost (L2)",
    "pls": "Partial Least Squares",
    "late_svr": "SVR (RBF)",
    "late_catboost_mae": "CatBoost (MAE)",
    "late_ridge": "Ridge",
    "late_lgbm_l1": "LightGBM (L1)",
    "late_catboost_rmse": "CatBoost (RMSE)",
    "late_xgb_l1": "XGBoost (L1)",
    "late_rf": "Random Forest",
    "stack_ridge": "Ridge meta-model (stacked)",
    "stack_catboost_mae": "CatBoost meta-model (stacked)",
}


def clean_ax(ax, keep=("bottom", "left")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        if s in keep:
            ax.spines[s].set_color("#B8C5C0")
            ax.spines[s].set_linewidth(0.85)
    ax.tick_params(length=3, color="#B8C5C0")


def draw_fusion_key_bar(fig, items, extra_note=None, x_left_in=0.14):
    """Draw a crisp vector pill-badge key strip in true figure inches (zero corner distortion or overlap)."""
    fig_w, fig_h = fig.get_size_inches()
    bar_h = 0.36
    h_frac = bar_h / fig_h
    axk = fig.add_axes([0.0, 1.0 - h_frac - 0.004, 1.0, h_frac])
    axk.set_xlim(0.0, fig_w)
    axk.set_ylim(0.0, bar_h)
    axk.set_aspect("equal")
    axk.axis("off")

    cx = x_left_in
    cy = bar_h * 0.50
    ph = 0.24
    for label, color, marker in items:
        pw = 0.30 + len(label) * 0.078
        pill = FancyBboxPatch(
            (cx, cy - ph / 2), pw, ph,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=color, edgecolor="none", zorder=2
        )
        axk.add_patch(pill)
        axk.scatter([cx + 0.125], [cy], marker=marker, s=30, color=WHITE, zorder=3)
        axk.text(cx + 0.22, cy - 0.004, label, color=WHITE, fontsize=8.4, fontweight="bold",
                 va="center", ha="left", zorder=3)
        cx += pw + 0.12

    if extra_note:
        rx = fig_w - 0.14
        lbl_h, lbl_f = extra_note
        axk.text(rx, cy, lbl_f, color=INK, fontsize=8.8, fontweight="bold", va="center", ha="right")
        mx1 = rx - len(lbl_f) * 0.072 - 0.11
        axk.scatter([mx1], [cy], marker="s", s=38, color=CHARCOAL, edgecolors=CHARCOAL, lw=1.0, zorder=3)

        rx2 = mx1 - 0.22
        axk.text(rx2, cy, lbl_h, color=MUTED, fontsize=8.8, fontweight="normal", va="center", ha="right")
        mx2 = rx2 - len(lbl_h) * 0.068 - 0.11
        axk.scatter([mx2], [cy], marker="s", s=38, color=WHITE, edgecolors=CHARCOAL, lw=1.35, zorder=3)


def make_fusion_taxonomy():
    """Slide 2: Crisp 3-column 'How we combine sensors' visual flow diagram."""
    fig, ax = plt.subplots(figsize=(12.13, 2.38), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 12.13)
    ax.set_ylim(0, 2.38)
    ax.axis("off")

    cols = [
        {
            "x": 0.04, "w": 3.86, "color": SLATE, "soft": "#F3F6F5",
            "badge": "1 SENSOR", "marker": "o",
            "title": "Single sensor",
            "sub": "One sensor stream, one model",
            "caption": "20 learners × 4 sensors = 80 single-sensor setups",
            "type": "single",
        },
        {
            "x": 4.13, "w": 3.86, "color": TEAL, "soft": "#F1F7F6",
            "badge": "JOINT", "marker": "s",
            "title": "Joint model (early fusion)",
            "sub": "Combine features first, fit one shared model",
            "caption": "20 learners × 3 sensor sets = 60 joint setups",
            "type": "joint",
        },
        {
            "x": 8.22, "w": 3.86, "color": OCHRE, "soft": "#FCF7EE",
            "badge": "ENSEMBLE", "marker": "^",
            "title": "Ensemble (late fusion / stacking)",
            "sub": "Fit one model per sensor, then combine scores",
            "caption": "7 averaged + 2 stacked × 3 sensor sets = 27 ensembles",
            "type": "ensemble",
        },
    ]

    def box(x, y, w, h, text, fc, ec, tc=INK, fs=8.3, bold=False):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "medium", color=tc, zorder=4)

    def arrow(x0, y0, x1, y1, col=MUTED):
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            color=col, linewidth=1.15, zorder=2
        )
        ax.add_patch(arr)

    for c in cols:
        x0, w, col = c["x"], c["w"], c["color"]
        # Card surface + colored top accent strip
        card = FancyBboxPatch(
            (x0, 0.05), w, 2.28,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=c["soft"], edgecolor=RULE, linewidth=0.9, zorder=1
        )
        ax.add_patch(card)
        ax.plot([x0 + 0.04, x0 + w - 0.04], [2.31, 2.31], color=col, lw=4.0, solid_capstyle="butt", zorder=2)

        # Pill badge top-left
        bw = 0.25 + len(c["badge"]) * 0.088
        pill = FancyBboxPatch(
            (x0 + 0.14, 1.91), bw, 0.26,
            boxstyle="round,pad=0.015,rounding_size=0.06",
            facecolor=col, edgecolor="none", zorder=3
        )
        ax.add_patch(pill)
        ax.scatter([x0 + 0.25], [2.04], marker=c["marker"], s=28, color=WHITE, zorder=4)
        ax.text(x0 + 0.36, 2.04, c["badge"], color=WHITE, fontsize=7.8, fontweight="bold", va="center", ha="left", zorder=4)

        # Title + subtitle
        ax.text(x0 + 0.14 + bw + 0.11, 2.04, c["title"], color=INK, fontsize=10.0, fontweight="bold", va="center", ha="left", zorder=4)
        ax.text(x0 + 0.14, 1.72, c["sub"], color=MUTED, fontsize=8.4, va="center", ha="left", zorder=4)

        # Mini flow diagram (y from 0.56 to 1.50)
        if c["type"] == "single":
            box(x0 + 0.16, 0.98, 0.96, 0.40, "Speech", WHITE, col, INK, 8.6, True)
            arrow(x0 + 1.15, 1.18, x0 + 1.48, 1.18, col)
            box(x0 + 1.50, 0.98, 0.96, 0.40, "1 Model", col, col, WHITE, 8.6, True)
            arrow(x0 + 2.49, 1.18, x0 + 2.80, 1.18, col)
            box(x0 + 2.82, 0.98, 0.88, 0.40, "Anxiety\nscore", WHITE, "#B8C5C0", INK, 8.0, True)
            ax.text(x0 + 0.16, 0.66, "or Face only  ·  Physiology only  ·  Heart only",
                    color=MUTED, fontsize=8.0, style="italic", va="center", ha="left", zorder=4)

        elif c["type"] == "joint":
            for si, sname in enumerate(["Speech", "Face", "Physiology"]):
                sy = 1.24 - si * 0.33
                box(x0 + 0.14, sy, 0.88, 0.26, sname, WHITE, col, INK, 7.8, True)
                arrow(x0 + 1.04, sy + 0.13, x0 + 1.30, 1.04, col)
            box(x0 + 1.32, 0.81, 0.72, 0.46, "Merge\nfeatures", "#E2F0ED", col, TEAL, 7.6, True)
            arrow(x0 + 2.06, 1.04, x0 + 2.26, 1.04, col)
            box(x0 + 2.28, 0.81, 0.66, 0.46, "One\nModel", col, col, WHITE, 8.0, True)
            arrow(x0 + 2.96, 1.04, x0 + 3.14, 1.04, col)
            box(x0 + 3.16, 0.81, 0.56, 0.46, "Score", WHITE, "#B8C5C0", INK, 8.0, True)

        else:  # ensemble
            for si, sname in enumerate(["Speech", "Face", "Physiology"]):
                sy = 1.24 - si * 0.33
                box(x0 + 0.14, sy, 0.78, 0.26, sname, WHITE, col, INK, 7.6, True)
                arrow(x0 + 0.94, sy + 0.13, x0 + 1.12, sy + 0.13, col)
                box(x0 + 1.14, sy, 0.58, 0.26, f"Model", col, col, WHITE, 7.4, True)
                arrow(x0 + 1.74, sy + 0.13, x0 + 2.02, 1.04, col)
            box(x0 + 2.04, 0.77, 0.90, 0.54, "Average (7)\nor Meta (2)", "#FAEAD0", col, OCHRE_DARK, 7.6, True)
            arrow(x0 + 2.96, 1.04, x0 + 3.14, 1.04, col)
            box(x0 + 3.16, 0.81, 0.56, 0.46, "Score", WHITE, "#B8C5C0", INK, 8.0, True)

        # Bottom summary footer inside each column
        ax.plot([x0 + 0.14, x0 + w - 0.14], [0.40, 0.40], color=RULE, lw=0.75, zorder=2)
        ax.text(x0 + 0.14, 0.22, c["caption"], color=MUTED, fontsize=8.0, fontweight="medium", va="center", ha="left", zorder=4)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = os.path.join(CHARTS, "fusion_taxonomy.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_eda_distribution():
    """Slide 3: Dual-panel STAI-Y1 histogram + mean STAI by task."""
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

    ax1.axvspan(q25, q75, color=TEAL_LIGHT, alpha=0.45, zorder=0, label=f"Middle 50% ({int(q25)}–{int(q75)})")
    for gy in (25, 50, 75, 100, 125):
        ax1.axhline(gy, color=GRID, lw=0.8, zorder=0)
    ax1.hist(stai, bins=bins, color=TEAL, edgecolor=WHITE, linewidth=0.9, alpha=0.92, zorder=2)
    ax1.axvline(med, color=CRIMSON, lw=1.8, ls="-", zorder=3)
    ax1.axvline(mean, color=CHARCOAL, lw=1.6, ls="--", zorder=3)

    ax1.text(med - 0.9, 139, f"Median {med:.0f}", ha="right", va="top", fontsize=9.4, fontweight="bold", color=CRIMSON)
    ax1.text(mean + 1.1, 139, f"Mean {mean:.1f}\n(SD {audit['stai_complete']['sd']:.1f})", ha="left", va="top", fontsize=9.1, fontweight="bold", color=CHARCOAL)
    ax1.text(60, 44, f"Sparse high-anxiety tail\n(only {tail_pct:.1f}% ≥ 52)", ha="center", va="center", fontsize=8.9, color=MUTED)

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
        col = CRIMSON if is_top else (SLATE if i < 6 else TEAL)
        ax2.plot([row["iqr_low"], row["iqr_high"]], [i, i], color=col, lw=4.0, alpha=0.28, solid_capstyle="round", zorder=2)
        ax2.scatter(row["mean_STAI"], i, color=col, s=64, edgecolors=WHITE, linewidths=1.0, zorder=4)
        ax2.text(row["iqr_high"] + 0.75, i, f"{row['mean_STAI']:.1f}  (n={int(row['n_recordings'])})",
                 va="center", ha="left", fontsize=8.8, color=INK if is_top else MUTED, fontweight="bold" if is_top else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(tasks["label"], fontsize=9.8, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(22, 56.5)
    ax2.set_xticks([25, 30, 35, 40, 45, 50])
    ax2.set_xlabel("Mean STAI-Y1 score (shaded bar = middle 50%)", fontsize=9.8, color=MUTED)
    ax2.set_title("B. Timed cognitive stressors lift anxiety by +11 points", fontsize=11.0, fontweight="bold", loc="left", color=INK, pad=10)
    clean_ax(ax2, keep=("bottom", "left"))

    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.14, wspace=0.33)
    out = os.path.join(CHARTS, "pub_eda_distribution.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_paper_repro_chart():
    """Slide 4: Published Paper Table I vs Our Rebuild (unseen people) — 1 SENSOR badges, plain names, no ochre for CatBoost."""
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
    xlabels = ["Random\nForest", "AdaBoost", "XGBoost", "CatBoost"]
    x = np.arange(len(models))
    w = 0.35

    for ax, mod_key, title in [
        (ax1, "Voice", "Voice only (47 people)"),
        (ax2, "Physio", "Physiology only (52 people)"),
    ]:
        for gy in (0.1, 0.2, 0.3, 0.4):
            ax.axhline(gy, color=GRID, lw=0.85, zorder=0)

        base_m = win[mod_key]["mean_baseline_loso_rmse"]["mean"]
        ax.axhline(base_m, color=SLATE, lw=1.45, ls="--", zorder=2,
                   label="No-model mean baseline" if ax is ax1 else None)
        ax.text(3.45, 0.415, f"Baseline: {base_m:.3f}", ha="right", va="center",
                fontsize=8.3, fontweight="bold", color=MUTED,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F2F5F4", ec=RULE, lw=0.7))

        # Crisp 1 SENSOR badge top-left inside panel header
        badge = FancyBboxPatch(
            (-0.46, 0.402), 1.30, 0.029,
            boxstyle="round,pad=0.004,rounding_size=0.008",
            facecolor=SLATE, edgecolor="none", zorder=4
        )
        ax.add_patch(badge)
        ax.scatter([-0.31], [0.4165], marker="o", s=20, color=WHITE, zorder=5)
        ax.text(-0.18, 0.4165, "1 SENSOR", color=WHITE, fontsize=7.4, fontweight="bold", va="center", ha="left", zorder=5)

        for i, m in enumerate(models):
            v4_m = win[mod_key]["models"][m]["LOSO_rmse"]["mean"]
            if m in pub_stai[mod_key]:
                pm, _ = parse_pub(pub_stai[mod_key][m])
                ax.bar(x[i] - w / 2, pm, width=w, color=SLATE_LIGHT, edgecolor=SLATE, linewidth=1.1, zorder=3,
                       label="Paper Table I (2025)" if (ax is ax1 and i == 0) else None)
                if abs(pm - v4_m) < 0.03:
                    ax.text(x[i] - w / 2, pm - 0.025, f"{pm:.2f}", ha="center", va="top",
                            fontsize=8.1, fontweight="bold", color=CHARCOAL, zorder=5)
                else:
                    ax.text(x[i] - w / 2, pm + 0.008, f"{pm:.2f}", ha="center", va="bottom",
                            fontsize=8.3, fontweight="bold", color=CHARCOAL, zorder=5)

            cx = x[i] + w / 2 if i < 3 else x[i]
            # Never use ochre for CatBoost! Use charcoal for new CatBoost bar, crimson for v4 rebuild bars
            col = CHARCOAL if m == "CatBoost" else CRIMSON
            lbl = None
            if ax is ax1 and i == 0:
                lbl = "Our rebuild (unseen people)"
            elif ax is ax1 and i == 3:
                lbl = "CatBoost (new, 1 sensor)"
            ax.bar(cx, v4_m, width=w, color=col, alpha=0.92, zorder=3, label=lbl)
            ax.text(cx, v4_m + 0.008, f"{v4_m:.3f}", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=CHARCOAL if m == "CatBoost" else CRIMSON, zorder=5)

            if "diagnostic_leaky_random_10fold_windows_rmse" in win[mod_key]["models"][m]:
                lk = win[mod_key]["models"][m]["diagnostic_leaky_random_10fold_windows_rmse"]["mean"]
                ax.scatter(cx, lk, marker="D", s=34, color=INK, edgecolors=WHITE, linewidths=0.8, zorder=6,
                           label="Leaky random split (diag.)" if (ax is ax1 and i == 0) else None)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.0, fontweight="medium")
        for ti, tick in enumerate(ax.get_xticklabels()):
            if models[ti] == "CatBoost":
                tick.set_fontweight("bold")
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(0.0, 0.455)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_title(title, fontsize=10.4, fontweight="bold", loc="left", color=INK, pad=10)
        clean_ax(ax, keep=("bottom", "left") if ax is ax1 else ("bottom",))
        if ax is ax2:
            ax.tick_params(axis="y", length=0)

    ax1.set_ylabel("Per-person min–max RMSE (0–1, lower is better)", fontsize=9.4, color=MUTED)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=3, frameon=False, fontsize=8.3, handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.80, bottom=0.13, wspace=0.10)
    out = os.path.join(CHARTS, "pub_paper_repro.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_model_benchmark():
    """Slide 5 REDESIGN: 3 stacked labeled sections (SINGLE SENSOR, JOINT MODEL, ENSEMBLE),
    global color/shape encoding, CatBoost bold-only, plain English, >=10.5pt labels."""
    res = pd.read_csv(os.path.join(V4, "results_v4.csv"))
    sf = res[res["feature_set"] == "SF"].set_index("model")
    sfp = res[res["feature_set"] == "SFP"].set_index("model")
    base = res[res["feature_set"] == "none"].set_index("model")
    mean_mae = float(base.loc["mean", "MAE"])
    med_mae = float(base.loc["median", "MAE"])

    # Section 1: Best single sensor for each of the 4 modalities + CatBoost Physiology
    single_specs = [
        ("H", "knn", "Heart only — k-Nearest Neighbors", False),
        ("P", "svr", "Physiology only — SVR (RBF)", False),
        ("F", "huber", "Face only — Huber", False),
        ("P", "catboost_tuned", "Physiology only — CatBoost (nested-CV)", True),
        ("S", "huber", "Speech only — Huber", False),
    ]
    single_rows = []
    for fset, mod, lbl, is_cb in single_specs:
        val = float(res[(res["feature_set"] == fset) & (res["model"] == mod)]["MAE"].iloc[0])
        single_rows.append({"kind": "single", "label": lbl, "v1": val, "v2": val, "is_cb": is_cb})
    single_rows.sort(key=lambda r: r["v2"])

    # Section 2: Joint models (early fusion, 7 representative models)
    joint_keys = ["svr", "knn", "ridge", "hgb_l1", "lgbm_l1", "catboost_tuned", "catboost_mae"]
    joint_rows = []
    for m in joint_keys:
        joint_rows.append({
            "kind": "joint", "label": LEARNER_NAMES[m],
            "v1": float(sf.loc[m, "MAE"]), "v2": float(sfp.loc[m, "MAE"]),
            "is_cb": "catboost" in m
        })
    joint_rows.sort(key=lambda r: r["v2"])

    # Section 3: Ensembles (late fusion + stacking, 6 representative models)
    ens_keys = ["late_svr", "late_catboost_mae", "late_ridge", "late_lgbm_l1", "late_catboost_rmse", "stack_catboost_mae"]
    ens_rows = []
    for m in ens_keys:
        ens_rows.append({
            "kind": "ensemble", "label": LEARNER_NAMES[m],
            "v1": float(sf.loc[m, "MAE"]), "v2": float(sfp.loc[m, "MAE"]),
            "is_cb": "catboost" in m
        })
    ens_rows.sort(key=lambda r: r["v2"])

    n_shown = len(single_rows) + len(joint_rows) + len(ens_rows)
    n_total = len(res)

    # Build vertical layout with full-width header bands
    entries = (
        [{"kind": "header", "text": "SINGLE SENSOR  ·  one sensor, one model", "color": SLATE}]
        + single_rows
        + [{"kind": "header", "text": "JOINT MODEL  ·  one model on combined features", "color": TEAL}]
        + joint_rows
        + [{"kind": "header", "text": "ENSEMBLE  ·  separate per-sensor models, combined", "color": OCHRE}]
        + ens_rows
    )

    # Assign y coordinates with clean spacing
    ys = []
    cur_y = 0.0
    for e in entries:
        if e["kind"] == "header" and cur_y > 0:
            cur_y += 0.35
        ys.append(cur_y)
        cur_y += 1.0 if e["kind"] != "header" else 0.98

    fig, ax = plt.subplots(figsize=(8.65, 5.38), dpi=300)
    fig.patch.set_facecolor(WHITE)

    x_lo, x_hi = 6.82, 7.36
    x_div = 7.40
    x_c1, x_c2 = 7.52, 7.68
    x_right = 7.77

    for gx in (6.9, 7.0, 7.1, 7.2, 7.3):
        ax.axvline(gx, color=GRID, lw=0.8, zorder=0)

    # Reference lines
    ax.axvline(med_mae, color=CRIMSON, lw=1.45, ls="--", zorder=2)
    ax.axvline(mean_mae, color=SLATE, lw=1.35, ls=":", zorder=2)
    ax.text(med_mae + 0.008, -0.78, f"Median guess: {med_mae:.2f}", ha="left", va="bottom",
            fontsize=8.4, fontweight="bold", color=CRIMSON)
    ax.text(mean_mae + 0.008, -0.78, f"Mean: {mean_mae:.2f}", ha="left", va="bottom",
            fontsize=8.4, fontweight="bold", color=MUTED)

    # Right column divider and headers (only Speech + Face | + Physiology)
    ax.axvline(x_div, color=RULE, lw=0.9, zorder=1)
    ax.text(x_c1, -0.78, "Speech\n+ Face", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=MUTED)
    ax.text(x_c2, -0.78, "+ Physio\n/ 1-sensor", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)

    tick_pos = []
    tick_labs = []
    tick_bold = []

    for y, e in zip(ys, entries):
        if e["kind"] == "header":
            # Full-width colored section header band spanning plot + right columns
            ax.axhspan(y - 0.38, y + 0.38, color=e["color"], alpha=0.94, zorder=4)
            ax.text(x_lo + 0.015, y, e["text"], color=WHITE, fontsize=8.8, fontweight="bold",
                    va="center", ha="left", zorder=5)
            continue

        tick_pos.append(y)
        tick_labs.append(e["label"])
        tick_bold.append(e["is_cb"])

        # Subtle zebra stripe on even data rows (NEVER ochre tint!)
        if len(tick_pos) % 2 == 0:
            ax.axhspan(y - 0.44, y + 0.44, color="#F6F9F8", zorder=0)

        if e["kind"] == "single":
            ax.scatter(e["v2"], y, marker="o", s=58, color=SLATE, edgecolors=WHITE, linewidths=0.8, zorder=4)
            ax.text(x_c1, y, "—", ha="center", va="center", fontsize=9.2, color="#B0BCB8")
            ax.text(x_c2, y, f"{e['v2']:.2f}", ha="center", va="center", fontsize=9.4,
                    fontweight="bold" if e["is_cb"] else "medium", color=INK)
        elif e["kind"] == "joint":
            ax.plot([e["v1"], e["v2"]], [y, y], color="#8FBAB4", lw=2.3, zorder=2)
            ax.scatter(e["v1"], y, marker="s", s=52, color=WHITE, edgecolors=TEAL, linewidths=1.4, zorder=3)
            ax.scatter(e["v2"], y, marker="s", s=54, color=TEAL, edgecolors=WHITE, linewidths=0.75, zorder=4)
            ax.text(x_c1, y, f"{e['v1']:.2f}", ha="center", va="center", fontsize=9.2, color=MUTED)
            ax.text(x_c2, y, f"{e['v2']:.2f}", ha="center", va="center", fontsize=9.4,
                    fontweight="bold" if e["is_cb"] else "medium", color=INK)
        else:  # ensemble
            ax.plot([e["v1"], e["v2"]], [y, y], color="#E4BC7A", lw=2.3, zorder=2)
            ax.scatter(e["v1"], y, marker="^", s=60, color=WHITE, edgecolors=OCHRE, linewidths=1.4, zorder=3)
            ax.scatter(e["v2"], y, marker="^", s=64, color=OCHRE, edgecolors=WHITE, linewidths=0.75, zorder=4)
            ax.text(x_c1, y, f"{e['v1']:.2f}", ha="center", va="center", fontsize=9.2, color=MUTED)
            ax.text(x_c2, y, f"{e['v2']:.2f}", ha="center", va="center", fontsize=9.4,
                    fontweight="bold" if e["is_cb"] else "medium", color=INK)

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labs, fontsize=9.8)
    for tick, is_b in zip(ax.get_yticklabels(), tick_bold):
        tick.set_color(INK if is_b else CHARCOAL)
        tick.set_fontweight("bold" if is_b else "normal")

    ax.set_ylim(cur_y - 0.15, -1.65)
    ax.set_xlim(x_lo, x_right)
    ax.set_xticks([6.9, 7.0, 7.1, 7.2, 7.3])
    ax.set_xlabel("Average error per unseen person in STAI points (49 people, lower is better)", fontsize=9.6, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(x_lo, x_hi)

    # Top fusion key strip + hollow/filled fill legend
    draw_fusion_key_bar(
        fig,
        [("1 SENSOR", SLATE, "o"), ("JOINT MODEL", TEAL, "s"), ("ENSEMBLE", OCHRE, "^")],
        extra_note=("Speech + Face", "+ Physiology"),
        x_left_in=0.14
    )

    # Clean footer explaining scope of all 183 configurations
    fig.text(
        0.015, 0.014,
        f"Showing {n_shown} representative of {n_total} configurations (80 single-sensor, 87 multimodal, 14 controls, 2 constant baselines). Bold = CatBoost.",
        fontsize=8.2, color=MUTED, ha="left", va="bottom"
    )

    fig.subplots_adjust(left=0.39, right=0.985, top=0.895, bottom=0.13)
    out = os.path.join(CHARTS, "pub_model_benchmark.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_ablation_forest():
    """Slide 6 REDESIGN: 2 stacked sections (ENSEMBLE 9 + group mean, JOINT MODEL 12 of 20 + group mean),
    shaded help/hurt halves, 2 clean columns (Change (pts) | People helped), global encoding."""
    comp = pd.read_csv(os.path.join(V4, "modality_comparison_v4.csv"))
    sfp = comp[comp["family"] == "SFP_vs_SF"].copy()

    ens_all = sfp[sfp["model"].str.startswith(("late_", "stack_"))].sort_values("delta_MAE", ascending=True)
    late_only = sfp[sfp["model"].str.startswith("late_")]
    joint_all = sfp[~sfp["model"].str.startswith(("late_", "stack_"))]

    joint_keep = [
        "lgbm", "ada", "lgbm_l1", "hgb_l1", "xgb",
        "catboost_rmse", "catboost_tuned", "catboost_mae",
        "ridge", "svr", "rf", "pls"
    ]
    joint_shown = joint_all[joint_all["model"].isin(joint_keep)].sort_values("delta_MAE", ascending=True)

    ens_mean = float(ens_all["delta_MAE"].mean())
    late_mean = float(late_only["delta_MAE"].mean())
    ens_ci_cnt = int((ens_all["delta_MAE_ci_hi"] < 0).sum())
    joint_mean = float(joint_all["delta_MAE"].mean())
    joint_ci_cnt = int((joint_all["delta_MAE_ci_hi"] < 0).sum())
    n_omitted = len(joint_all) - len(joint_shown)

    entries = (
        [{"kind": "header", "text": "ENSEMBLE  ·  separate per-sensor models (9)",
          "right": f"avg {ens_mean:+.3f} (7 averaged: {late_mean:+.3f})  ·  {ens_ci_cnt} of 9 CIs < 0", "color": OCHRE}]
        + [{"kind": "ens", "row": r} for _, r in ens_all.iterrows()]
        + [{"kind": "summary", "group": "ens", "label": "Average of all 9 ensembles", "val": ens_mean}]
        + [{"kind": "header", "text": f"JOINT MODEL  ·  one model, combined features ({len(joint_shown)} of {len(joint_all)})",
          "right": f"avg {joint_mean:+.3f} (all {len(joint_all)})  ·  {joint_ci_cnt} of {len(joint_all)} CIs < 0", "color": TEAL}]
        + [{"kind": "joint", "row": r} for _, r in joint_shown.iterrows()]
        + [{"kind": "summary", "group": "joint", "label": f"Average of all {len(joint_all)} joint models", "val": joint_mean}]
    )

    ys = []
    cur_y = 0.0
    for e in entries:
        if e["kind"] == "header" and cur_y > 0:
            cur_y += 0.45
        elif e["kind"] == "summary":
            cur_y += 0.15
        ys.append(cur_y)
        cur_y += 1.02 if e["kind"] == "header" else 0.96

    fig, ax = plt.subplots(figsize=(8.75, 5.38), dpi=300)
    fig.patch.set_facecolor(WHITE)

    x_lo, x_hi = -0.78, 1.00
    x_div = 1.05
    x_c1, x_c2 = 1.24, 1.54
    x_right = 1.72

    # Shaded plot halves for immediate direction comprehension
    ax.axvspan(x_lo, 0.0, color="#EEF7F4", alpha=0.82, zorder=0)
    ax.axvspan(0.0, x_hi, color="#FDF2F1", alpha=0.72, zorder=0)

    for gx in (-0.5, 0.5):
        ax.axvline(gx, color="#D8E2DF", lw=0.8, zorder=1)
    ax.axvline(0.0, color=INK, lw=1.3, zorder=2)

    # Vector directional labels above zero line (clean separation from arrows!)
    ax.text(-0.04, -0.92, "Physiology helps", ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.annotate("", xy=(-0.74, -1.07), xytext=(-0.56, -1.07),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.35))
    ax.text(0.04, -0.92, "Physiology hurts", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax.annotate("", xy=(0.74, -1.07), xytext=(0.56, -1.07),
                arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.35))

    # Right columns (ONLY Change (pts) and People helped)
    ax.axvline(x_div, color=RULE, lw=0.9, zorder=1)
    ax.text(x_c1, -0.92, "Change\n(pts)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax.text(x_c2, -0.92, "People helped\n(of 49)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=MUTED)

    tick_pos = []
    tick_labs = []
    tick_bold = []

    for y, e in zip(ys, entries):
        if e["kind"] == "header":
            ax.axhspan(y - 0.40, y + 0.40, color=e["color"], alpha=0.94, zorder=5)
            ax.text(x_lo + 0.03, y, e["text"], color=WHITE, fontsize=8.6, fontweight="bold",
                    va="center", ha="left", zorder=6)
            ax.text(x_right - 0.03, y, e["right"], color=WHITE, fontsize=8.0,
                    va="center", ha="right", zorder=6)
            continue

        if e["kind"] == "summary":
            col = OCHRE if e["group"] == "ens" else TEAL
            mk = "^" if e["group"] == "ens" else "s"
            ax.axhline(y - 0.50, color=RULE, lw=0.75, ls="--", zorder=2)
            ax.scatter(e["val"], y, marker=mk, s=74, color=WHITE, edgecolors=col, linewidths=1.8, zorder=5)
            ax.text(x_c1, y, f"{e['val']:+.3f}", ha="center", va="center", fontsize=9.3, fontweight="bold", color=col)
            ax.text(x_c2, y, "mean", ha="center", va="center", fontsize=8.5, style="italic", color=MUTED)
            tick_pos.append(y)
            tick_labs.append(e["label"])
            tick_bold.append(True)
            continue

        r = e["row"]
        m = r["model"]
        is_cb = "catboost" in m
        is_ens = e["kind"] == "ens"
        col = OCHRE if is_ens else TEAL
        mk = "^" if is_ens else "s"

        d = float(r["delta_MAE"])
        lo = float(r["delta_MAE_ci_lo"])
        hi = float(r["delta_MAE_ci_hi"])
        nb = int(r["n_A_better"])

        ax.plot([lo, hi], [y, y], color=col, lw=1.8, solid_capstyle="round", zorder=3)
        ax.scatter(d, y, marker=mk, s=50 if is_ens else 44, color=col, edgecolors=WHITE, linewidths=0.75, zorder=4)

        val_col = CRIMSON if d > 0 else INK
        ax.text(x_c1, y, f"{d:+.3f}", ha="center", va="center", fontsize=9.2,
                fontweight="bold" if (hi < 0 or d > 0 or is_cb) else "normal", color=val_col)
        ax.text(x_c2, y, f"{nb} / 49", ha="center", va="center", fontsize=9.0, color=MUTED)

        tick_pos.append(y)
        tick_labs.append(LEARNER_NAMES[m])
        tick_bold.append(is_cb)

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labs, fontsize=9.5)
    for tick, is_b, lab in zip(ax.get_yticklabels(), tick_bold, tick_labs):
        if lab.startswith("Average of all 9"):
            tick.set_color(OCHRE_DARK)
            tick.set_fontweight("bold")
            tick.set_fontstyle("italic")
        elif lab.startswith("Average of all"):
            tick.set_color(TEAL)
            tick.set_fontweight("bold")
            tick.set_fontstyle("italic")
        else:
            tick.set_color(INK if is_b else CHARCOAL)
            tick.set_fontweight("bold" if is_b else "normal")

    ax.set_ylim(cur_y - 0.15, -1.85)
    ax.set_xlim(x_lo, x_right)
    ax.set_xticks([-0.5, 0.0, 0.5])
    ax.set_xticklabels(["−0.5", "0.0", "+0.5"], fontsize=9.6)
    ax.set_xlabel("Change in error (STAI points) when adding Physiology to Speech + Face (95% CI)", fontsize=9.4, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(x_lo, x_hi)

    draw_fusion_key_bar(
        fig,
        [("JOINT MODEL", TEAL, "s"), ("ENSEMBLE", OCHRE, "^")],
        x_left_in=0.14
    )

    fig.text(
        0.015, 0.014,
        f"{n_omitted} further joint models omitted for legibility; all 95% CIs cross 0 (stai_models/v4/modality_comparison_v4.csv). Bold = CatBoost.",
        fontsize=8.2, color=MUTED, ha="left", va="bottom"
    )

    fig.subplots_adjust(left=0.31, right=0.985, top=0.895, bottom=0.13)
    out = os.path.join(CHARTS, "pub_ablation_forest.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_subject_waterfall_and_variance():
    """Slide 7: Plain-English labels + consistent global encoding (Ensembles = Ochre, Constant = Slate)."""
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

    fig, ax = plt.subplots(figsize=(6.55, 4.38), dpi=300)
    fig.patch.set_facecolor(WHITE)
    for gy in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        ax.axhline(gy, color=GRID, lw=0.8, zorder=0)
    ax.axhline(0.0, color=INK, lw=1.1, zorder=2)

    cols = [TEAL if v < 0 else CRIMSON for v in d_sorted]
    ax.bar(np.arange(len(d_sorted)), d_sorted, width=0.78, color=cols, alpha=0.9, zorder=3)
    ax.axhline(mean_d, color=OCHRE, lw=1.6, ls="--", zorder=4)

    ax.text(4.8, -1.32, f"{n_imp} of 49 people\nimprove with Physiology", ha="left", va="bottom",
            fontsize=9.4, fontweight="bold", color=TEAL)
    ax.text(44.2, 1.24, f"{n_deg} of 49 worsen\n(near-symmetric spread)", ha="right", va="top",
            fontsize=9.4, fontweight="bold", color=CRIMSON)
    ax.text(47.8, mean_d - 0.10, f"Average change = −{abs(mean_d):.3f} pts", ha="right", va="top",
            fontsize=8.9, fontweight="bold", color=OCHRE_DARK,
            bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.88))

    ax.set_xlim(-1, 49)
    ax.set_ylim(-1.65, 1.55)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.set_xticklabels(["1", "13", "25", "37", "49"], fontsize=9.3, color=MUTED)
    ax.set_xlabel("49 unseen people (sorted by change in error)", fontsize=9.6, color=MUTED)
    ax.set_ylabel("Change in error (pts); below 0 = Physiology helped", fontsize=9.4, color=MUTED)
    ax.set_title("Per-person change adding Physiology: CatBoost (MAE)", fontsize=10.0, fontweight="bold", loc="left", color=INK, pad=12)
    clean_ax(ax, keep=("bottom", "left"))
    fig.subplots_adjust(left=0.135, right=0.98, top=0.88, bottom=0.13)

    # Crisp undistorted ENSEMBLE pill badge top-right in true figure inches
    axb = fig.add_axes([0.785, 0.898, 0.195, 0.068])
    axb.set_xlim(0.0, 1.28)
    axb.set_ylim(0.0, 0.30)
    axb.set_aspect("equal")
    axb.axis("off")
    badge = FancyBboxPatch((0.06, 0.03), 1.14, 0.24, boxstyle="round,pad=0.0,rounding_size=0.05",
                           facecolor=OCHRE, edgecolor="none", zorder=5)
    axb.add_patch(badge)
    axb.scatter([0.20], [0.15], marker="^", s=26, color=WHITE, zorder=6)
    axb.text(0.32, 0.146, "ENSEMBLE", color=WHITE, fontsize=8.0, fontweight="bold", va="center", ha="left", zorder=6)

    out1 = os.path.join(CHARTS, "pub_subject_waterfall.png")
    fig.savefig(out1, dpi=300)
    plt.close(fig)
    print("Wrote", out1)

    # Right chart: Both ensemble bars Ochre (best solid, CatBoost lighter/hatched), constant Slate, personal baseline Crimson
    sub = df[df["complete"]]
    oracle_mae = float(sub.groupby("ID")["STAI"].apply(lambda s: np.mean(np.abs(s - s.mean()))).mean())
    base = res[res["feature_set"] == "none"].set_index("model")
    med_mae = float(base.loc["median", "MAE"])
    best_sfp = float(res[res["feature_set"] == "SFP"]["MAE"].min())
    cb_sfp = float(res[(res["feature_set"] == "SFP") & (res["model"] == "late_catboost_mae")]["MAE"].iloc[0])

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.35, 4.38), dpi=300,
                                         gridspec_kw={"height_ratios": [3.2, 1.05]})
    fig.patch.set_facecolor(WHITE)

    vals = [med_mae, best_sfp, cb_sfp, oracle_mae]
    labs = ["Constant guess\n(median)", "Best ensemble\n(SVR, 3 sensors)", "CatBoost ensemble\n(3 sensors)", "Knowing person's\nown average"]
    xs = np.arange(len(vals))
    for gy in (2, 4, 6):
        ax_top.axhline(gy, color=GRID, lw=0.8, zorder=0)

    ax_top.bar(xs[0], vals[0], width=0.56, color=SLATE, alpha=0.90, zorder=3)
    ax_top.bar(xs[1], vals[1], width=0.56, color=OCHRE, alpha=0.94, zorder=3)
    ax_top.bar(xs[2], vals[2], width=0.56, color=OCHRE_LIGHT, edgecolor=OCHRE, linewidth=1.5, hatch="///", zorder=3)
    ax_top.bar(xs[3], vals[3], width=0.56, color=CRIMSON, alpha=0.92, zorder=3)

    for xi, v in zip(xs, vals):
        ax_top.text(xi, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)

    ax_top.annotate(
        f"−{best_sfp - oracle_mae:.2f} pts\nwith baseline",
        xy=(3.0, oracle_mae + 0.92), xytext=(3.0, 6.75),
        ha="center", va="center", fontsize=8.9, fontweight="bold", color=CRIMSON,
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.4),
    )
    ax_top.set_xticks(xs)
    ax_top.set_xticklabels(labs, fontsize=8.6, color=INK)
    ax_top.set_ylim(0, 8.3)
    ax_top.set_yticks([0, 2, 4, 6, 8])
    ax_top.set_ylabel("Error (STAI points)", fontsize=9.5, color=MUTED)
    ax_top.set_title("Unseen-person floor vs personal baseline", fontsize=10.6, fontweight="bold", loc="left", color=INK, pad=10)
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

    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.05, hspace=0.54)
    out2 = os.path.join(CHARTS, "pub_variance_baseline.png")
    fig.savefig(out2, dpi=300)
    plt.close(fig)
    print("Wrote", out2)


def make_slide7_opportunity():
    """Slide 7 REDESIGN: Ultra-simple, honest 2-bar visual showing up to 42% oracle ceiling
    (6.96 -> 4.02 pts with dashed/hatched oracle bar), 51.1%/48.9% variance strip, and
    34/49 (69%) CatBoost Physiology win rate with honest multiple-testing qualifier."""
    res = pd.read_csv(os.path.join(V4, "results_v4.csv"))
    comp = pd.read_csv(os.path.join(V4, "modality_comparison_v4.csv"))
    with open(os.path.join(V4, "table_v4.pkl"), "rb") as f:
        df = pickle.load(f)
    with open(os.path.join(V4, "dataset_audit_v4.json")) as f:
        audit = json.load(f)

    sub = df[df["complete"]]
    oracle_mae = float(sub.groupby("ID")["STAI"].apply(lambda s: np.mean(np.abs(s - s.mean()))).mean())
    best_sfp = float(res[res["feature_set"] == "SFP"]["MAE"].min())
    drop_pts = best_sfp - oracle_mae
    drop_pct = (drop_pts / best_sfp) * 100.0

    cb_rmse_row = comp[(comp["family"] == "SFP_vs_SF") & (comp["model"] == "late_catboost_rmse")].iloc[0]
    n_cb_better = int(cb_rmse_row["n_A_better"])
    n_subj = int(audit["complete_multimodal_participants"])
    cb_pct = round(100.0 * n_cb_better / n_subj)

    btw = float(audit["variance_decomposition_complete"]["eta_squared_between_subject_share"]) * 100.0
    wth = float(audit["variance_decomposition_complete"]["within_subject_variance_share"]) * 100.0
    btw_sd = float(audit["variance_decomposition_complete"]["between_subject_sd_of_means"])
    wth_sd = float(audit["variance_decomposition_complete"]["mean_within_subject_sd"])

    fig = plt.figure(figsize=(5.88, 4.66), dpi=300)
    fig.patch.set_facecolor(WHITE)

    # Top panel: Clean 2-bar opportunity comparison with generous clearance below x-labels
    ax = fig.add_axes([0.125, 0.445, 0.835, 0.43])
    ax.set_facecolor(WHITE)

    for gy in (2, 4, 6):
        ax.axhline(gy, color=GRID, lw=0.85, zorder=0)

    x0, x1 = 0.0, 1.32
    bw = 0.56
    # Bar 1: Solid Ochre (deployed best 3-sensor ensemble)
    ax.bar(x0, best_sfp, width=bw, color=OCHRE, alpha=0.95, zorder=3)
    # Bar 2: Hatched + dashed Teal outline (theoretical oracle ceiling, NOT a deployed model)
    ax.bar(x1, oracle_mae, width=bw, color="#E3F2EE", edgecolor=TEAL, linewidth=1.9,
           linestyle="--", hatch="///", zorder=3)

    # Horizontal dashed guide from Bar 1 top across to Bar 2
    ax.plot([x0 + bw / 2 + 0.04, x1 + bw / 2 + 0.02], [best_sfp, best_sfp],
            color="#B8C5C0", lw=1.1, ls="--", zorder=2)

    # Big crisp numerals above bars
    ax.text(x0, best_sfp + 0.22, f"{best_sfp:.2f} pts", ha="center", va="bottom",
            fontsize=14.2, fontweight="bold", color=OCHRE_DARK, zorder=5)
    ax.text(x1, oracle_mae + 0.22, f"{oracle_mae:.2f} pts", ha="center", va="bottom",
            fontsize=14.2, fontweight="bold", color=TEAL, zorder=5)

    # Downward arrow + bold "up to −42% (−2.94 pts)" callout pill cleanly positioned above Bar 2
    ax.annotate(
        "",
        xy=(x1, oracle_mae + 1.05),
        xytext=(x1, best_sfp - 0.06),
        arrowprops=dict(arrowstyle="-|>,head_length=0.52,head_width=0.34", color=TEAL, lw=2.2),
        zorder=4,
    )
    ax.text(
        x1, best_sfp + 0.30,
        f"up to −{drop_pct:.0f}% (−{drop_pts:.2f} pts)",
        ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=WHITE, zorder=6,
        bbox=dict(boxstyle="round,pad=0.32", fc=TEAL, ec="none")
    )

    ax.set_xticks([x0, x1])
    ax.set_xticklabels(
        ["Zero-shot 3-sensor\nensemble (best)", "Personal-baseline\nceiling (oracle)"],
        fontsize=10.2, fontweight="bold", color=INK
    )
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlim(-0.56, 1.94)
    ax.set_ylim(0, 8.85)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_yticklabels(["0", "2", "4", "6", "8"], fontsize=9.8, color=MUTED)
    ax.set_ylabel("Error (STAI points)", fontsize=10.0, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))

    # Crisp title + ENSEMBLE pill badge across top in true figure inches
    fig.text(0.04, 0.942, "Unseen-person error vs personal-baseline oracle", fontsize=11.0, fontweight="bold",
             color=INK, ha="left", va="center")
    axp = fig.add_axes([0.755, 0.910, 0.22, 0.064])
    axp.set_xlim(0.0, 1.30)
    axp.set_ylim(0.0, 0.30)
    axp.set_aspect("equal")
    axp.axis("off")
    badge = FancyBboxPatch((0.08, 0.03), 1.18, 0.24, boxstyle="round,pad=0.0,rounding_size=0.05",
                           facecolor=OCHRE, edgecolor="none", zorder=5)
    axp.add_patch(badge)
    axp.scatter([0.22], [0.15], marker="^", s=26, color=WHITE, zorder=6)
    axp.text(0.34, 0.146, "ENSEMBLE", color=WHITE, fontsize=8.0, fontweight="bold", va="center", ha="left", zorder=6)

    # Middle strip: Clean 2-segment variance split bar (generous gap below x-tick labels!)
    axv = fig.add_axes([0.04, 0.185, 0.92, 0.092])
    axv.set_facecolor(WHITE)
    axv.barh([0], [btw], height=0.66, color=SLATE, alpha=0.92)
    axv.barh([0], [wth], left=[btw], height=0.66, color=TEAL, alpha=0.90)
    axv.text(btw / 2, 0, f"Between people: {btw:.1f}% (SD {btw_sd:.1f})",
             ha="center", va="center", fontsize=8.9, fontweight="bold", color=WHITE)
    axv.text(btw + wth / 2, 0, f"Within person: {wth:.1f}% (SD {wth_sd:.1f})",
             ha="center", va="center", fontsize=8.9, fontweight="bold", color=WHITE)
    axv.set_xlim(0, 100)
    axv.set_ylim(-0.52, 0.52)
    axv.set_title("Why calibration helps: share of STAI-Y1 variance (n = 542)",
                  fontsize=9.2, fontweight="bold", loc="left", color=MUTED, pad=4)
    axv.axis("off")

    # Bottom clean 2-line Physiology win-rate callout banner with honest Holm qualifier
    axc = fig.add_axes([0.04, 0.024, 0.92, 0.128])
    axc.set_xlim(0.0, 5.41)
    axc.set_ylim(0.0, 0.60)
    axc.set_aspect("equal")
    axc.axis("off")
    card = FancyBboxPatch((0.02, 0.03), 5.37, 0.54, boxstyle="round,pad=0.0,rounding_size=0.06",
                          facecolor="#FBF4E6", edgecolor="#E6CEA0", linewidth=0.9, zorder=1)
    axc.add_patch(card)
    axc.scatter([0.22], [0.39], marker="^", s=38, color=OCHRE, zorder=3)
    axc.text(
        0.37, 0.39,
        f"Physiology helps {n_cb_better} of {n_subj} unseen people ({cb_pct}%) on CatBoost (RMSE)",
        fontsize=8.6, fontweight="bold", color=INK, va="center", ha="left", zorder=3
    )
    axc.text(
        0.37, 0.17,
        "Best of 29 multimodal models; not statistically significant after Holm correction",
        fontsize=7.9, style="italic", color=MUTED, va="center", ha="left", zorder=3
    )

    out3 = os.path.join(CHARTS, "pub_slide7_opportunity.png")
    fig.savefig(out3, dpi=300)
    plt.close(fig)
    print("Wrote", out3)


if __name__ == "__main__":
    make_fusion_taxonomy()
    make_eda_distribution()
    make_paper_repro_chart()
    make_model_benchmark()
    make_ablation_forest()
    make_subject_waterfall_and_variance()
    make_slide7_opportunity()
