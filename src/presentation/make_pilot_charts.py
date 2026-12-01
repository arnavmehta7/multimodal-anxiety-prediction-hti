#!/usr/bin/env python3
"""Generate publication-grade 300-DPI pilot charts directly from verified files in stai_models/v4/pilot/.

Follows the deck's GLOBAL FUSION ENCODING:
  - Single sensor (1 modality): SLATE (#687A75), circle marker (o), badge '1 SENSOR'
  - Joint model (early fusion): TEAL (#1E6B63), square marker (s), badge 'JOINT'
  - Ensemble (late fusion): OCHRE (#C4841D), triangle marker (^), badge 'ENSEMBLE'
  - Hollow marker = Speech + Face; filled marker = + Heart
  - CatBoost = bold label text only (NEVER ochre color on non-ensemble charts)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.signal import butter, filtfilt, find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PILOT_DIR = os.path.join(ROOT, "stai_models", "v4", "pilot")
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

# Global design tokens
WHITE = "#FFFFFF"
INK = "#111E1C"
CHARCOAL = "#273A36"
MUTED = "#4E625D"
RULE = "#D5DFDB"
GRID = "#E7EEEC"

SLATE = "#687A75"
SLATE_SOFT = "#DCE5E2"
TEAL = "#1E6B63"
TEAL_SOFT = "#CFE3DF"
COBALT = "#2A587A"  # Single-sensor CatBoost comparison line (non-ochre!)
OCHRE = "#C4841D"   # Strictly reserved for ENSEMBLE!
OCHRE_DARK = "#8F5D0A"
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

MODEL_COLS = [
    "pred_catboost_mae", "pred_catboost_rmse", "pred_svr", "pred_ridge",
    "pred_enet", "pred_huber", "pred_lgbm_l1", "pred_rf", "pred_knn"
]

COHORT_ORDER = [
    "Participant 1", "Participant 2", "Manish", "Sanskar", "Shrijak",
    "Rishit", "Aditya", "Vansh", "Tanvi", "Gosain"
]

PLAIN_2P_NAMES = {
    "catboost_mae": "CatBoost (MAE)",
    "catboost_rmse": "CatBoost (RMSE)",
    "svr": "SVR (RBF)",
    "ridge": "Ridge",
    "enet": "ElasticNet",
    "huber": "Huber",
    "lgbm_l1": "LightGBM (L1)",
    "rf": "Random Forest",
    "knn": "k-Nearest Neighbors",
    "late_catboost_mae": "CatBoost (MAE)",
    "late_catboost_rmse": "CatBoost (RMSE)",
    "late_svr": "SVR (RBF)",
    "late_ridge": "Ridge",
    "late_enet": "ElasticNet",
    "late_lgbm_l1": "LightGBM (L1)",
    "late_rf": "Random Forest",
}


def clean_ax(ax, keep=("bottom", "left")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        if s in keep:
            ax.spines[s].set_color("#B8C5C0")
            ax.spines[s].set_linewidth(0.85)
    ax.tick_params(length=3, color="#B8C5C0")


def draw_fusion_key_bar(fig, items, extra_note=None, x_left_in=0.14):
    """Draw a crisp vector pill-badge key strip in true figure inches."""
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
        mx1 = rx - len(lbl_f) * 0.076 - 0.11
        axk.scatter([mx1], [cy], marker="s", s=38, color=CHARCOAL, edgecolors=CHARCOAL, lw=1.0, zorder=3)

        rx2 = mx1 - 0.22
        axk.text(rx2, cy, lbl_h, color=MUTED, fontsize=8.8, fontweight="normal", va="center", ha="right")
        mx2 = rx2 - len(lbl_h) * 0.068 - 0.11
        axk.scatter([mx2], [cy], marker="s", s=38, color=WHITE, edgecolors=CHARCOAL, lw=1.35, zorder=3)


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
    """Slide 10: All 10 pilot trajectories plotting genuine 8/10-upward frozen models
    LightGBM (L1) and Ridge (best error) directly from pilot_predictions.csv."""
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
        y_lgbm = sub["pred_lgbm_l1"].to_numpy(dtype=float)
        y_ridge = sub["pred_ridge"].to_numpy(dtype=float)
        y_min = sub[MODEL_COLS].min(axis=1).to_numpy(dtype=float)
        y_max = sub[MODEL_COLS].max(axis=1).to_numpy(dtype=float)

        for gy in (28, 32, 36, 40):
            ax.axhline(gy, color=GRID, lw=0.75, zorder=0)
        ax.axhline(pub_mean, color=SLATE, lw=0.9, ls=":", alpha=0.85, zorder=1)

        ax.fill_between(x, y_min, y_max, color=SLATE_SOFT, alpha=0.55, zorder=2)
        ax.plot(x, y_ridge, color=TEAL, lw=1.65, ls="--", marker="s", ms=4.3, mec=WHITE, mew=0.6, zorder=3)
        ax.plot(x, y_lgbm, color=COBALT, lw=2.05, marker="D", ms=4.8, mec=WHITE, mew=0.7, zorder=4)
        ax.plot(x, y_true, color=CRIMSON, lw=2.3, marker="o", ms=5.7, mec=WHITE, mew=0.8, zorder=5)

        for xi, yt, ylg, yrg in zip(x, y_true, y_lgbm, y_ridge):
            cand_up = yt + 1.45
            cand_dn = yt - 1.65
            dist_up = min(abs(cand_up - ylg), abs(cand_up - yrg))
            dist_dn = min(abs(cand_dn - ylg), abs(cand_dn - yrg))
            if yt >= 38 or (xi == 2 and yt >= max(ylg, yrg)):
                place_up = True
            elif yt <= 30.5:
                place_up = False
            else:
                place_up = dist_up >= dist_dn - 0.15
            ypos = yt + 1.05 if place_up else yt - 1.25
            va = "bottom" if place_up else "top"
            ax.text(
                xi, ypos, f"{int(round(yt))}", ha="center", va=va,
                fontsize=8.3, fontweight="bold", color=CRIMSON, zorder=7,
                bbox=dict(boxstyle="round,pad=0.12", fc=WHITE, ec="none", alpha=0.82),
            )

        prow = by_p.loc[name]
        src_tag = "Portal" if prow["source_type"] == "portal_recorded" else prow["source_id"]
        ax.set_title(name, fontsize=10.8, fontweight="bold", loc="left", color=INK, pad=14)
        ax.text(0.0, 1.03, f"{src_tag}  ·  Ridge error {prow['mae_ridge']:.2f}",
                transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom", ha="left")

        ax.set_xlim(-0.38, 2.38)
        ax.set_ylim(24.8, 42.6)
        ax.set_xticks(x)
        ax.set_xticklabels(phase_labels, fontsize=8.8, color=MUTED)
        ax.set_yticks([28, 32, 36, 40])
        if c == 0:
            ax.set_ylabel("STAI-analogue (20–80)", fontsize=9.5, color=MUTED)
        clean_ax(ax, keep=("bottom", "left") if c == 0 else ("bottom",))
        if c > 0:
            ax.tick_params(axis="y", length=0)

    # Top bar: crisp undistorted 1 SENSOR badge in true inches on left + legend on right
    axb = fig.add_axes([0.012, 0.928, 0.25, 0.064])
    axb.set_xlim(0.0, 3.05)
    axb.set_ylim(0.0, 0.32)
    axb.set_aspect("equal")
    axb.axis("off")
    pill = FancyBboxPatch((0.02, 0.04), 2.52, 0.24, boxstyle="round,pad=0.0,rounding_size=0.05",
                          facecolor=SLATE, edgecolor="none")
    axb.add_patch(pill)
    axb.scatter([0.16], [0.16], marker="o", s=26, color=WHITE, zorder=3)
    axb.text(0.27, 0.156, "1 SENSOR · Heart-only models", color=WHITE, fontsize=8.3, fontweight="bold", va="center", ha="left")

    handles = [
        plt.Line2D([], [], color=CRIMSON, lw=2.3, marker="o", ms=6, mec=WHITE, label="Reported score"),
        plt.Line2D([], [], color=COBALT, lw=2.05, marker="D", ms=5.5, mec=WHITE, label="LightGBM (L1, 8/10 up)"),
        plt.Line2D([], [], color=TEAL, lw=1.65, ls="--", marker="s", ms=4.8, mec=WHITE, label="Ridge (best err, 8/10 up)"),
        plt.Rectangle((0, 0), 1, 1, fc=SLATE_SOFT, alpha=0.75, ec="none", label="Range of 9 Heart-only models"),
        plt.Line2D([], [], color=SLATE, lw=1.0, ls=":", label=f"Public mean ({pub_mean:.1f})"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.988, 0.992),
               ncol=5, frameon=False, fontsize=8.2, handletextpad=0.40, columnspacing=0.85)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.835, bottom=0.08, wspace=0.14, hspace=0.44)
    out = os.path.join(CHARTS, "pilot_trajectories.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_error_breakdown():
    """Slide 11: Per-person error across 10 pilots — '1 SENSOR · Heart-only models' badge, 'CatBoost' header, zero ochre."""
    by_p = pd.read_csv(os.path.join(PILOT_DIR, "pilot_metrics_by_participant.csv"))
    by_m = pd.read_csv(os.path.join(PILOT_DIR, "pilot_metrics_by_model.csv")).set_index("model_col")

    df = by_p.sort_values("mae_catboost_rmse", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(6.35, 4.75), dpi=300)
    fig.patch.set_facecolor(WHITE)

    for gx in (0.0, 1.0, 2.0, 3.0, 4.0):
        ax.axvline(gx, color=GRID, lw=0.85, zorder=0)

    cb_overall = float(by_m.loc["pred_catboost_rmse", "pilot_all10_mae"])
    ridge_overall = float(by_m.loc["pred_ridge", "pilot_all10_mae"])
    mean_overall = float(by_m.loc["public_mean", "pilot_all10_mae"])

    ax.axvline(cb_overall, color=COBALT, lw=1.2, ls="--", alpha=0.75, zorder=1)
    ax.axvline(ridge_overall, color=TEAL, lw=1.1, ls=":", alpha=0.8, zorder=1)

    for i in range(len(df)):
        if i % 2 == 1:
            ax.axhspan(i - 0.44, i + 0.44, color="#F6F9F8", zorder=0)
        lo = min(df.loc[i, "mae_catboost_rmse"], df.loc[i, "mae_ridge"], df.loc[i, "mae_public_mean"])
        hi = max(df.loc[i, "mae_catboost_rmse"], df.loc[i, "mae_ridge"], df.loc[i, "mae_public_mean"])
        ax.plot([lo, hi], [i, i], color="#BFCBC6", lw=2.2, zorder=2)

    ax.scatter(df["mae_public_mean"], y, color=CRIMSON, marker="o", s=54, zorder=3,
               edgecolors=WHITE, linewidths=0.9, label=f"Public mean ({mean_overall:.2f})")
    ax.scatter(df["mae_ridge"], y, color=TEAL, marker="s", s=54, zorder=4,
               edgecolors=WHITE, linewidths=0.9, label=f"Ridge ({ridge_overall:.2f})")
    ax.scatter(df["mae_catboost_rmse"], y, color=COBALT, marker="D", s=60, zorder=5,
               edgecolors=WHITE, linewidths=0.9, label=f"CatBoost ({cb_overall:.2f})")

    ax.axvline(4.24, color=RULE, lw=0.9, zorder=1)
    ax.text(4.65, -0.78, "CatBoost", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COBALT)
    ax.text(5.28, -0.78, "Ridge", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    for i, row in df.iterrows():
        ax.text(4.65, i, f"{row['mae_catboost_rmse']:.2f}", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)
        ax.text(5.28, i, f"{row['mae_ridge']:.2f}", ha="center", va="center", fontsize=9.0, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(df["participant_name"], fontsize=10.2, fontweight="medium", color=INK)
    ax.set_ylim(len(df) - 0.35, -1.15)
    ax.set_xlim(0, 5.65)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Average error per person in STAI points (3 phases each)", fontsize=9.6, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(0, 4.12)

    # Top badge: crisp undistorted 1 SENSOR · Heart-only models in true inches
    axb = fig.add_axes([0.02, 0.928, 0.45, 0.064])
    axb.set_xlim(0.0, 2.86)
    axb.set_ylim(0.0, 0.30)
    axb.set_aspect("equal")
    axb.axis("off")
    pill = FancyBboxPatch((0.02, 0.03), 2.48, 0.24, boxstyle="round,pad=0.0,rounding_size=0.05",
                          facecolor=SLATE, edgecolor="none")
    axb.add_patch(pill)
    axb.scatter([0.16], [0.15], marker="o", s=26, color=WHITE, zorder=3)
    axb.text(0.27, 0.146, "1 SENSOR · Heart-only models", color=WHITE, fontsize=8.3, fontweight="bold", va="center", ha="left")

    ax.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.075), ncol=3, frameon=False,
              fontsize=8.6, handletextpad=0.3, columnspacing=0.8)
    fig.subplots_adjust(left=0.22, right=0.985, top=0.84, bottom=0.12)
    out = os.path.join(CHARTS, "pilot_error_breakdown.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_2p_ablation():
    """Slide 12 REDESIGN: 3 stacked sections (SINGLE SENSOR best-of-each, JOINT MODEL 9, ENSEMBLE 7),
    global color/shape encoding, CatBoost bold-only, plain-English columns."""
    mm_dir = os.path.join(PILOT_DIR, "multimodal_2p")
    delta_df = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_delta_sfh_vs_sf.csv"))
    metrics_df = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_metrics.csv"))

    all6_m = metrics_df[metrics_df["subset"] == "all_6_phases"]
    pub_mean_mae = float(all6_m[all6_m["model"] == "public_mean"]["pilot_mae"].iloc[0])

    # Section 1: Best single sensor for each of S, F, H
    single_rows = []
    for mod_code, mod_label in [("S", "Speech only"), ("F", "Face only"), ("H", "Heart only")]:
        sub = all6_m[all6_m["modality"] == mod_code].sort_values("pilot_mae", ascending=True)
        best = sub.iloc[0]
        lname = PLAIN_2P_NAMES.get(best["model"], best["model_label"])
        single_rows.append({
            "kind": "single", "label": f"{mod_label} — {lname}",
            "v2": float(best["pilot_mae"]), "is_cb": "catboost" in best["model"]
        })
    single_rows.sort(key=lambda r: r["v2"])

    all6_d = delta_df[delta_df["subset"] == "all_6_phases"].set_index("model")
    spk4_d = delta_df[delta_df["subset"] == "speaking_4_phases"].set_index("model")

    joint_all = all6_d[all6_d["fusion_type"] == "early"].sort_values("mae_SFH", ascending=True)
    ens_all = all6_d[all6_d["fusion_type"] == "late"].sort_values("mae_SFH", ascending=True)

    joint_avg = float(joint_all["delta_MAE_SFH_minus_SF"].mean())
    ens_avg = float(ens_all["delta_MAE_SFH_minus_SF"].mean())

    entries = (
        [{"kind": "header", "text": "SINGLE SENSOR  ·  best of each (1 sensor)", "right": "all 6 phases", "color": SLATE}]
        + single_rows
        + [{"kind": "header", "text": f"JOINT MODEL  ·  one model, combined features ({len(joint_all)})",
          "right": f"avg {joint_avg:+.2f} pts (6 phases)", "color": TEAL}]
        + [{"kind": "joint", "model": m, "r6": r, "r4": spk4_d.loc[m]} for m, r in joint_all.iterrows()]
        + [{"kind": "header", "text": f"ENSEMBLE  ·  separate per-sensor models, averaged ({len(ens_all)})",
          "right": f"avg {ens_avg:+.2f} pts (6 phases)", "color": OCHRE}]
        + [{"kind": "ens", "model": m, "r6": r, "r4": spk4_d.loc[m]} for m, r in ens_all.iterrows()]
    )

    ys = []
    cur_y = 0.0
    for e in entries:
        if e["kind"] == "header" and cur_y > 0:
            cur_y += 0.35
        ys.append(cur_y)
        cur_y += 1.02 if e["kind"] == "header" else 0.94

    fig, ax = plt.subplots(figsize=(7.95, 5.20), dpi=300)
    fig.patch.set_facecolor(WHITE)

    x_lo, x_hi = 0.35, 2.25
    x_div = 2.31
    x_c1, x_c2, x_c3, x_c4 = 2.51, 2.80, 3.16, 3.55
    x_right = 3.76

    for gx in (0.5, 1.0, 1.5, 2.0):
        ax.axvline(gx, color=GRID, lw=0.8, zorder=0)
    ax.axvline(pub_mean_mae, color=SLATE, lw=1.35, ls="--", zorder=1)
    ax.text(pub_mean_mae - 0.04, -0.82, f"Public mean ({pub_mean_mae:.2f})", ha="right", va="bottom",
            fontsize=8.3, fontweight="bold", color=MUTED)

    ax.axvline(x_div, color=RULE, lw=0.9, zorder=1)
    ax.text(x_c1, -0.82, "Speech\n+ Face", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=MUTED)
    ax.text(x_c2, -0.82, "+ Heart\n/ 1-sen.", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(x_c3, -0.82, "Change:\nall 6", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(x_c4, -0.82, "Change:\n4 speak", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=MUTED)

    tick_pos, tick_labs, tick_bold = [], [], []

    for y, e in zip(ys, entries):
        if e["kind"] == "header":
            ax.axhspan(y - 0.40, y + 0.40, color=e["color"], alpha=0.94, zorder=5)
            ax.text(x_lo + 0.03, y, e["text"], color=WHITE, fontsize=8.4, fontweight="bold",
                    va="center", ha="left", zorder=6)
            ax.text(x_right - 0.03, y, e["right"], color=WHITE, fontsize=7.9,
                    va="center", ha="right", zorder=6)
            continue

        if e["kind"] == "single":
            tick_pos.append(y)
            tick_labs.append(e["label"])
            tick_bold.append(e["is_cb"])
            if len(tick_pos) % 2 == 0:
                ax.axhspan(y - 0.44, y + 0.44, color="#F6F9F8", zorder=0)
            ax.scatter(e["v2"], y, marker="o", s=54, color=SLATE, edgecolors=WHITE, linewidths=0.8, zorder=4)
            ax.text(x_c1, y, "—", ha="center", va="center", fontsize=8.8, color="#B0BCB8")
            ax.text(x_c2, y, f"{e['v2']:.2f}", ha="center", va="center", fontsize=8.9, fontweight="medium", color=INK)
            ax.text(x_c3, y, "—", ha="center", va="center", fontsize=8.8, color="#B0BCB8")
            ax.text(x_c4, y, "—", ha="center", va="center", fontsize=8.8, color="#B0BCB8")
            continue

        m = e["model"]
        r6, r4 = e["r6"], e["r4"]
        is_cb = "catboost" in m
        is_ens = e["kind"] == "ens"
        col = OCHRE if is_ens else TEAL
        line_c = "#E4BC7A" if is_ens else "#8FBAB4"
        mk = "^" if is_ens else "s"

        tick_pos.append(y)
        tick_labs.append(PLAIN_2P_NAMES.get(m, r6["model_label"]))
        tick_bold.append(is_cb)
        if len(tick_pos) % 2 == 0:
            ax.axhspan(y - 0.44, y + 0.44, color="#F6F9F8", zorder=0)

        a = float(r6["mae_SF"])
        b = float(r6["mae_SFH"])
        d6 = float(r6["delta_MAE_SFH_minus_SF"])
        d4 = float(r4["delta_MAE_SFH_minus_SF"])

        ax.plot([a, b], [y, y], color=line_c, lw=2.2, zorder=2)
        ax.scatter(a, y, marker=mk, s=50 if is_ens else 46, color=WHITE, edgecolors=col, linewidths=1.35, zorder=3)
        ax.scatter(b, y, marker=mk, s=54 if is_ens else 48, color=col, edgecolors=WHITE, linewidths=0.75, zorder=4)

        ax.text(x_c1, y, f"{a:.2f}", ha="center", va="center", fontsize=8.8, color=MUTED)
        ax.text(x_c2, y, f"{b:.2f}", ha="center", va="center", fontsize=8.9,
                fontweight="bold" if is_cb else "medium", color=INK)
        ax.text(x_c3, y, f"{d6:+.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=TEAL if d6 < -0.005 else (CRIMSON if d6 > 0.005 else MUTED))
        ax.text(x_c4, y, f"{d4:+.2f}", ha="center", va="center", fontsize=8.7,
                color=TEAL if d4 < -0.005 else (CRIMSON if d4 > 0.005 else MUTED))

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labs, fontsize=9.4)
    for tick, is_b in zip(ax.get_yticklabels(), tick_bold):
        tick.set_color(INK if is_b else CHARCOAL)
        tick.set_fontweight("bold" if is_b else "normal")

    ax.set_ylim(cur_y - 0.15, -1.78)
    ax.set_xlim(x_lo, x_right)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Error over all 6 phases (STAI points, 2 people)", fontsize=9.4, color=MUTED)
    clean_ax(ax, keep=("bottom", "left"))
    ax.spines["bottom"].set_bounds(x_lo, x_hi)

    draw_fusion_key_bar(
        fig,
        [("1 SENSOR", SLATE, "o"), ("JOINT MODEL", TEAL, "s"), ("ENSEMBLE", OCHRE, "^")],
        extra_note=("Speech + Face", "+ Heart"),
        x_left_in=0.14
    )

    fig.text(
        0.015, 0.012,
        "Change columns = (+ Heart) minus (Speech + Face); negative means Heart helped. Bold = CatBoost.",
        fontsize=8.1, color=MUTED, ha="left", va="bottom"
    )

    fig.subplots_adjust(left=0.31, right=0.985, top=0.895, bottom=0.13)
    out = os.path.join(CHARTS, "pilot_2p_ablation.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


def make_pilot_2p_trajectories():
    """Slide 12 Top-Right: Reported vs #1 lowest-error Random Forest ensemble (MAE 0.64, Ochre triangles)."""
    mm_dir = os.path.join(PILOT_DIR, "multimodal_2p")
    preds = pd.read_csv(os.path.join(mm_dir, "multimodal_2p_predictions.csv"))
    phase_order = ["baseline", "task1_neutral", "task2_stressor"]
    phase_labels = ["Base", "Neutral", "Stress"]
    x = np.array([0, 1, 2])

    fig, axes = plt.subplots(1, 2, figsize=(4.26, 2.18), dpi=300, sharey=True)
    fig.patch.set_facecolor(WHITE)

    for idx, pname in enumerate(["Participant 1", "Participant 2"]):
        ax = axes[idx]
        sub = preds[preds["participant_name"] == pname].set_index("phase").loc[phase_order]
        yt = sub["score"].to_numpy(dtype=float)
        ysf = sub["pred_SF__late_rf"].to_numpy(dtype=float)
        ysfh = sub["pred_SFH__late_rf"].to_numpy(dtype=float)

        for gy in (31, 33, 35, 37):
            ax.axhline(gy, color=GRID, lw=0.75, zorder=0)

        # Both are ENSEMBLES -> Ochre triangles (hollow = Speech+Face, filled = +Heart)!
        ax.plot(x, ysf, color=OCHRE, lw=1.6, ls="--", marker="^", ms=5.5, mfc=WHITE, mec=OCHRE, mew=1.2, zorder=3)
        ax.plot(x, ysfh, color=OCHRE, lw=1.9, marker="^", ms=5.8, mfc=OCHRE, mec=WHITE, mew=0.6, zorder=4)
        ax.plot(x, yt, color=CRIMSON, lw=2.1, marker="o", ms=5.3, mec=WHITE, mew=0.7, zorder=5)

        for xi, v, v1, v2 in zip(x, yt, ysf, ysfh):
            if v >= max(v1, v2):
                ypos, va = v + 0.62, "bottom"
            elif v <= min(v1, v2):
                ypos, va = v - 0.72, "top"
            else:
                # Between the two ensemble curves: tuck cleanly below the lower curve
                ypos, va = min(v, v1, v2) - 0.68, "top"
            ax.text(xi, ypos, f"{int(round(v))}", ha="center",
                    va=va, fontsize=8.0, fontweight="bold", color=CRIMSON,
                    bbox=dict(boxstyle="round,pad=0.08", fc=WHITE, ec="none", alpha=0.82))

        pid = "P-005" if idx == 0 else "P-007"
        ax.set_title(f"{pname} ({pid})", fontsize=9.3, fontweight="bold", loc="left", color=INK, pad=6)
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
        plt.Line2D([], [], color=OCHRE, lw=1.5, ls="--", marker="^", ms=5.2, mfc=WHITE, mec=OCHRE, mew=1.1, label="RF ensemble: Speech+Face"),
        plt.Line2D([], [], color=OCHRE, lw=1.8, marker="^", ms=5.5, mfc=OCHRE, mec=WHITE, label="RF ensemble: + Heart"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.995), ncol=2, frameon=False,
               fontsize=7.5, handletextpad=0.35, columnspacing=0.80)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.71, bottom=0.14, wspace=0.12)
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
