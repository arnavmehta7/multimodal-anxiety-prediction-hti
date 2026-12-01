#!/usr/bin/env python3
"""Generate publication-grade 300-DPI pilot charts directly from verified files in stai_models/v4/pilot/."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PILOT_DIR = os.path.join(ROOT, "stai_models", "v4", "pilot")
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

# Deck visual tokens — Nocturnal Telemetry x Editorial Science
PAPER = "#F8FAF9"
WHITE = "#FFFFFF"
INK = "#111E1C"
MUTED = "#4E625D"
RULE = "#D5DFDB"
GRID = "#E7EEEC"
TEAL = "#1E6B63"
TEAL_SOFT = "#CFE3DF"
CRIMSON = "#C94038"
OCHRE = "#C4841D"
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

MODEL_COLS = [
    "pred_catboost_mae", "pred_catboost_rmse", "pred_svr", "pred_ridge",
    "pred_enet", "pred_huber", "pred_lgbm_l1", "pred_rf", "pred_knn"
]

COHORT_ORDER = [
    "Participant 1", "Participant 2", "Manish", "Sanskar", "Shrijak",
    "Rishit", "Aditya", "Vansh", "Tanvi", "Gosain"
]


def clean_ax(ax, keep=("bottom", "left")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        if s in keep:
            ax.spines[s].set_color("#B8C5C0")
            ax.spines[s].set_linewidth(0.85)
    ax.tick_params(length=3, color="#B8C5C0")


def make_pilot_ecg_sample():
    ecg_path = os.path.join(ROOT, "portal", "data", "sessions", "P-005_20261126T131116Z", "ecg.csv")
    df = pd.read_csv(ecg_path, nrows=12000)
    fs = 250.0
    i0, i1 = int(15 * fs), int(23 * fs)
    sig = df["adc"].to_numpy(dtype=float)[i0:i1]
    t = np.arange(len(sig)) / fs
    b, a = butter(3, [0.5 / (fs / 2), 40.0 / (fs / 2)], btype="band")
    sig_f = filtfilt(b, a, sig)
    if abs(np.min(sig_f)) > abs(np.max(sig_f)):
        sig_f = -sig_f
    sig_n = sig_f / (np.max(np.abs(sig_f)) + 1e-9)
    peaks, _ = find_peaks(sig_n, distance=int(0.45 * fs), height=0.45)

    ymin = float(np.min(sig_n))
    ymax = float(np.max(sig_n))

    fig, ax = plt.subplots(figsize=(4.4, 1.85), dpi=300)
    for gx in range(0, 9):
        ax.axvline(gx, color=GRID, lw=0.7, zorder=0)
    ax.axhline(0, color=GRID, lw=0.7, zorder=0)
    ax.plot(t, sig_n, color=INK, lw=1.05, zorder=2)
    ax.scatter(t[peaks], sig_n[peaks] + 0.14, marker="v", s=24, color=CRIMSON, zorder=3)
    ax.set_xlim(0, 8)
    ax.set_ylim(ymin - 0.18, ymax + 0.34)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["0s", "2s", "4s", "6s", "8s"], fontsize=9, color=MUTED)
    ax.set_yticks([])
    ax.set_title("Raw 250 Hz Movesense ECG excerpt (Participant 1)", fontsize=9.6, fontweight="bold", loc="left", color=INK, pad=6)
    clean_ax(ax, keep=("bottom",))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.18)
    out = os.path.join(CHARTS, "pilot_ecg_sample.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_trajectories():
    preds = pd.read_csv(os.path.join(PILOT_DIR, "pilot_predictions.csv"))
    by_p = pd.read_csv(os.path.join(PILOT_DIR, "pilot_metrics_by_participant.csv")).set_index("participant_name")
    phase_order = ["baseline", "task1_neutral", "task2_stressor"]
    phase_labels = ["Base", "Neutral", "Stress"]
    x = np.array([0, 1, 2])

    fig, axes = plt.subplots(2, 5, figsize=(12.2, 4.95), dpi=300, sharey=True)
    fig.patch.set_facecolor(WHITE)

    pub_mean = float(preds["public_mean"].iloc[0])

    for idx, name in enumerate(COHORT_ORDER):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        sub = preds[preds["participant_name"] == name].set_index("phase").loc[phase_order]
        y_true = sub["score"].to_numpy(dtype=float)
        y_cb = sub["pred_catboost_rmse"].to_numpy(dtype=float)
        y_ridge = sub["pred_ridge"].to_numpy(dtype=float)
        y_min = sub[MODEL_COLS].min(axis=1).to_numpy(dtype=float)
        y_max = sub[MODEL_COLS].max(axis=1).to_numpy(dtype=float)

        for gy in (28, 32, 36, 40):
            ax.axhline(gy, color=GRID, lw=0.75, zorder=0)
        ax.axhline(pub_mean, color=SLATE, lw=0.9, ls=":", alpha=0.85, zorder=1)

        ax.fill_between(x, y_min, y_max, color=TEAL_SOFT, alpha=0.52, zorder=2)
        ax.plot(x, y_ridge, color=TEAL, lw=1.55, ls="--", marker="s", ms=4.2, mec=WHITE, mew=0.6, zorder=3)
        ax.plot(x, y_cb, color=OCHRE, lw=2.0, marker="D", ms=4.9, mec=WHITE, mew=0.7, zorder=4)
        ax.plot(x, y_true, color=CRIMSON, lw=2.3, marker="o", ms=5.7, mec=WHITE, mew=0.8, zorder=5)

        # Smart collision-free label placement: choose whichever side (above vs below) is further from Ridge & CB
        for xi, yt, ycb, yrg in zip(x, y_true, y_cb, y_ridge):
            cand_up = yt + 1.5
            cand_dn = yt - 1.75
            dist_up = min(abs(cand_up - ycb), abs(cand_up - yrg))
            dist_dn = min(abs(cand_dn - ycb), abs(cand_dn - yrg))
            # Prefer above when tied or at stressor peak, else whichever has more clearance
            if yt >= 38 or (xi == 2 and yt >= max(ycb, yrg)):
                place_up = True
            elif yt <= 30.5:
                place_up = False
            else:
                place_up = dist_up >= dist_dn - 0.15
            ypos = yt + 1.15 if place_up else yt - 1.35
            va = "bottom" if place_up else "top"
            ax.text(
                xi, ypos, f"{int(round(yt))}", ha="center", va=va,
                fontsize=8.3, fontweight="bold", color=CRIMSON, zorder=7,
                bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none", alpha=0.82),
            )

        prow = by_p.loc[name]
        src_tag = "Portal" if prow["source_type"] == "portal_recorded" else prow["source_id"]
        ax.set_title(name, fontsize=10.8, fontweight="bold", loc="left", color=INK, pad=14)
        ax.text(0.0, 1.03, f"{src_tag}  ·  CB MAE {prow['mae_catboost_rmse']:.2f}",
                transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom", ha="left")

        ax.set_xlim(-0.38, 2.38)
        ax.set_ylim(24.0, 43.6)
        ax.set_xticks(x)
        ax.set_xticklabels(phase_labels, fontsize=8.8, color=MUTED)
        ax.set_yticks([28, 32, 36, 40])
        if c == 0:
            ax.set_ylabel("STAI-analogue (20–80)", fontsize=9.5, color=MUTED)
        clean_ax(ax, keep=("bottom", "left") if c == 0 else ("bottom",))
        if c > 0:
            ax.tick_params(axis="y", length=0)

    handles = [
        plt.Line2D([], [], color=CRIMSON, lw=2.3, marker="o", ms=6, mec=WHITE, label="Reported / target score"),
        plt.Line2D([], [], color=OCHRE, lw=2.0, marker="D", ms=5.5, mec=WHITE, label="CatBoostRegressor (RMSE)"),
        plt.Line2D([], [], color=TEAL, lw=1.6, ls="--", marker="s", ms=4.8, mec=WHITE, label="Ridge Regression (best MAE)"),
        plt.Rectangle((0, 0), 1, 1, fc=TEAL_SOFT, alpha=0.65, ec="none", label="Min–max range across all 9 v4 models"),
        plt.Line2D([], [], color=SLATE, lw=1.0, ls=":", label=f"Public mean ({pub_mean:.1f})"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=5, frameon=False, fontsize=9.0, handletextpad=0.5, columnspacing=1.3)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.08, wspace=0.14, hspace=0.44)
    out = os.path.join(CHARTS, "pilot_trajectories.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_error_breakdown():
    by_p = pd.read_csv(os.path.join(PILOT_DIR, "pilot_metrics_by_participant.csv"))
    by_m = pd.read_csv(os.path.join(PILOT_DIR, "pilot_metrics_by_model.csv")).set_index("model_col")

    df = by_p.sort_values("mae_catboost_rmse", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(6.35, 4.75), dpi=300)
    fig.patch.set_facecolor(WHITE)

    # Vertical grid up to 4.15 (leaving clean right-hand numeric readout column!)
    for gx in (0.0, 1.0, 2.0, 3.0, 4.0):
        ax.axvline(gx, color=GRID, lw=0.85, zorder=0)

    cb_overall = float(by_m.loc["pred_catboost_rmse", "pilot_all10_mae"])
    ridge_overall = float(by_m.loc["pred_ridge", "pilot_all10_mae"])
    mean_overall = float(by_m.loc["public_mean", "pilot_all10_mae"])

    ax.axvline(cb_overall, color=OCHRE, lw=1.2, ls="--", alpha=0.75, zorder=1)
    ax.axvline(ridge_overall, color=TEAL, lw=1.1, ls=":", alpha=0.8, zorder=1)

    # Subtle row guide tracks & alternating shading
    for i in range(len(df)):
        if i % 2 == 1:
            ax.axhspan(i - 0.44, i + 0.44, color="#F6F9F8", zorder=0)
        lo = min(df.loc[i, "mae_catboost_rmse"], df.loc[i, "mae_ridge"], df.loc[i, "mae_public_mean"])
        hi = max(df.loc[i, "mae_catboost_rmse"], df.loc[i, "mae_ridge"], df.loc[i, "mae_public_mean"])
        ax.plot([lo, hi], [i, i], color="#BFCBC6", lw=2.2, zorder=2)

    # Crisp non-overlapping Cleveland markers
    ax.scatter(df["mae_public_mean"], y, color=CRIMSON, marker="o", s=54, zorder=3,
               edgecolors=WHITE, linewidths=0.9, label=f"Public Mean ({mean_overall:.2f})")
    ax.scatter(df["mae_ridge"], y, color=TEAL, marker="s", s=54, zorder=4,
               edgecolors=WHITE, linewidths=0.9, label=f"Ridge ({ridge_overall:.2f})")
    ax.scatter(df["mae_catboost_rmse"], y, color=OCHRE, marker="D", s=62, zorder=5,
               edgecolors=WHITE, linewidths=0.9, label=f"CatBoost RMSE ({cb_overall:.2f})")

    # Clean right-hand aligned numeric columns (zero overlap guaranteed!)
    ax.axvline(4.28, color=RULE, lw=0.9, zorder=1)
    ax.text(4.62, -0.78, "CB", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#9A640D")
    ax.text(5.16, -0.78, "Ridge", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    for i, row in df.iterrows():
        ax.text(4.62, i, f"{row['mae_catboost_rmse']:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
        ax.text(5.16, i, f"{row['mae_ridge']:.2f}", ha="center", va="center", fontsize=8.8, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(df["participant_name"], fontsize=10.2, fontweight="medium", color=INK)
    ax.set_ylim(len(df) - 0.35, -1.15)
    ax.set_xlim(0, 5.52)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Mean Absolute Error in STAI points (3 phases per participant)", fontsize=9.6, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(0, 4.15)

    ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.11), ncol=3, frameon=False,
              fontsize=8.6, handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.88, bottom=0.12)
    out = os.path.join(CHARTS, "pilot_error_breakdown.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_2p_ablation():
    """Slide 12 (Left): Paired SF vs SFH MAE comparison across all 16 models on 2 synchronized portal participants."""
    mm_dir = os.path.join(PILOT_DIR, "multimodal_2p")
    delta_df = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_delta_sfh_vs_sf.csv"))
    metrics_df = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_metrics.csv"))

    all6 = delta_df[delta_df["subset"] == "all_6_phases"].copy().set_index("model")
    spk4 = delta_df[delta_df["subset"] == "speaking_4_phases"].copy().set_index("model")
    pub_mean_mae = float(
        metrics_df[(metrics_df["subset"] == "all_6_phases") & (metrics_df["model"] == "public_mean")]["pilot_mae"].iloc[0]
    )

    # Sort by All-6 SFH MAE ascending (best combined multimodal accuracy at top)
    order = all6.sort_values("mae_SFH", ascending=True).index.tolist()
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(7.75, 4.92), dpi=300)
    fig.patch.set_facecolor(WHITE)

    for gx in (0.5, 1.0, 1.5, 2.0):
        ax.axvline(gx, color=GRID, lw=0.8, zorder=0)
    ax.axvline(pub_mean_mae, color=SLATE, lw=1.25, ls="--", zorder=1)
    ax.text(pub_mean_mae + 0.03, -0.82, f"Public mean ({pub_mean_mae:.2f})", ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color=MUTED)

    for i, m in enumerate(order):
        r6 = all6.loc[m]
        r4 = spk4.loc[m]
        is_cb = "catboost" in m
        if is_cb:
            ax.axhspan(i - 0.44, i + 0.44, color="#FDF6EA", zorder=0)
        elif i % 2 == 1:
            ax.axhspan(i - 0.44, i + 0.44, color="#F7FAF9", zorder=0)

        a = float(r6["mae_SF"])
        b = float(r6["mae_SFH"])
        d6 = float(r6["delta_MAE_SFH_minus_SF"])
        d4 = float(r4["delta_MAE_SFH_minus_SF"])

        seg_col = OCHRE if is_cb else (SLATE if abs(d6) < 1e-6 else (TEAL if d6 < 0 else "#C89590"))
        ax.plot([a, b], [i, i], color=seg_col, lw=2.3, zorder=2)
        ax.scatter(a, i, marker="o", s=48, color=TEAL_SOFT, edgecolors=TEAL, linewidths=1.15, zorder=3)
        ax.scatter(b, i, marker="D", s=52 if is_cb else 44,
                   color=OCHRE if is_cb else (SLATE if abs(d6) < 1e-6 else (TEAL if d6 < 0 else CRIMSON)),
                   edgecolors=WHITE, linewidths=0.75, zorder=4)

        # Clean right-hand aligned columns (past divider at x=2.30)
        ax.text(2.47, i, f"{a:.2f}", ha="center", va="center", fontsize=8.3, color=MUTED)
        ax.text(2.74, i, f"{b:.2f}", ha="center", va="center", fontsize=8.3,
                fontweight="bold" if is_cb else "medium", color="#8F5D0A" if is_cb else INK)
        ax.text(3.06, i, f"{d6:+.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold",
                color=TEAL if d6 < -0.005 else (CRIMSON if d6 > 0.005 else MUTED))
        ax.text(3.41, i, f"{d4:+.2f}", ha="center", va="center", fontsize=8.3,
                color=TEAL if d4 < -0.005 else (CRIMSON if d4 > 0.005 else MUTED))

    ax.axvline(2.30, color=RULE, lw=0.9, zorder=1)
    ax.text(2.47, -0.82, "SF", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEAL)
    ax.text(2.74, -0.82, "SFH", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax.text(3.06, -0.82, "Δ All-6", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=INK)
    ax.text(3.41, -0.82, "Δ Spk-4", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels([all6.loc[m, "model_label"] for m in order], fontsize=9.1)
    for tick, m in zip(ax.get_yticklabels(), order):
        if "catboost" in m:
            tick.set_fontweight("bold")
            tick.set_color("#8F5D0A")
        else:
            tick.set_color(INK)

    ax.set_ylim(len(order) - 0.3, -1.45)
    ax.set_xlim(0.35, 3.62)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("All-6 phase MAE in STAI points (n = 2 portal subjects, 6 readings)", fontsize=9.3, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(0.35, 2.24)

    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=7, mfc=TEAL_SOFT, mec=TEAL, mew=1.2, label="Speech + Face (SF)"),
        plt.Line2D([], [], ls="", marker="D", ms=6.8, mfc=TEAL, mec=WHITE, label="SFH (lower err)"),
        plt.Line2D([], [], ls="", marker="D", ms=6.8, mfc=CRIMSON, mec=WHITE, label="SFH (higher err)"),
        plt.Line2D([], [], ls="", marker="D", ms=7.2, mfc=OCHRE, mec=WHITE, label="CatBoost (SFH)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.99), ncol=4, frameon=False,
               fontsize=8.3, handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(left=0.29, right=0.985, top=0.89, bottom=0.11)
    out = os.path.join(CHARTS, "pilot_2p_ablation.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_2p_trajectories():
    """Slide 12 (Top-Right): Compact 2-panel trajectory comparing Reported vs Late CatBoost RMSE SF & SFH."""
    mm_dir = os.path.join(PILOT_DIR, "multimodal_2p")
    preds = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_predictions.csv"))
    phase_order = ["baseline", "task1_neutral", "task2_stressor"]
    phase_labels = ["Base", "Neutral", "Stress"]
    x = np.array([0, 1, 2])

    fig, axes = plt.subplots(1, 2, figsize=(4.26, 2.15), dpi=300, sharey=True)
    fig.patch.set_facecolor(WHITE)

    for idx, pname in enumerate(["Participant 1", "Participant 2"]):
        ax = axes[idx]
        sub = preds[preds["participant_name"] == pname].set_index("phase").loc[phase_order]
        yt = sub["score"].to_numpy(dtype=float)
        ysf = sub["pred_SF__late_catboost_rmse"].to_numpy(dtype=float)
        ysfh = sub["pred_SFH__late_catboost_rmse"].to_numpy(dtype=float)

        for gy in (31, 33, 35, 37):
            ax.axhline(gy, color=GRID, lw=0.75, zorder=0)

        ax.plot(x, ysf, color=TEAL, lw=1.7, ls="--", marker="o", ms=4.5, mfc=TEAL_SOFT, mec=TEAL, mew=1.0, zorder=3)
        ax.plot(x, ysfh, color=OCHRE, lw=1.9, marker="D", ms=4.8, mec=WHITE, mew=0.6, zorder=4)
        ax.plot(x, yt, color=CRIMSON, lw=2.1, marker="o", ms=5.3, mec=WHITE, mew=0.7, zorder=5)

        for xi, v, v1, v2 in zip(x, yt, ysf, ysfh):
            up = v >= max(v1, v2) - 0.15
            ax.text(xi, v + (0.65 if up else -0.75), f"{int(round(v))}", ha="center",
                    va="bottom" if up else "top", fontsize=8.0, fontweight="bold", color=CRIMSON,
                    bbox=dict(boxstyle="round,pad=0.08", fc=WHITE, ec="none", alpha=0.8))

        pid = "P-005" if idx == 0 else "P-007"
        ax.set_title(f"{pname} ({pid})", fontsize=9.4, fontweight="bold", loc="left", color=INK, pad=6)
        ax.set_xlim(-0.32, 2.32)
        ax.set_ylim(29.8, 38.2)
        ax.set_xticks(x)
        ax.set_xticklabels(phase_labels, fontsize=8.3, color=MUTED)
        ax.set_yticks([31, 33, 35, 37])
        clean_ax(ax, keep=("bottom", "left") if idx == 0 else ("bottom",))
        if idx == 1:
            ax.tick_params(axis="y", length=0)

    axes[0].set_ylabel("STAI score", fontsize=8.6, color=MUTED)
    handles = [
        plt.Line2D([], [], color=CRIMSON, lw=2.0, marker="o", ms=5, mec=WHITE, label="Reported"),
        plt.Line2D([], [], color=TEAL, lw=1.6, ls="--", marker="o", ms=4.5, mfc=TEAL_SOFT, mec=TEAL, label="Late CB SF"),
        plt.Line2D([], [], color=OCHRE, lw=1.8, marker="D", ms=4.8, mec=WHITE, label="Late CB SFH"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=3, frameon=False,
               fontsize=7.8, handletextpad=0.35, columnspacing=0.85)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.14, wspace=0.12)
    out = os.path.join(CHARTS, "pilot_2p_trajectories.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_pilot_ecg_sample()
    make_pilot_trajectories()
    make_pilot_error_breakdown()
    make_pilot_2p_ablation()
    make_pilot_2p_trajectories()
