#!/usr/bin/env python3
"""Generate bespoke editorial biosignal artwork for the dark hero and transition slides.
Purely illustrative waveforms matching the deck's exact Nocturnal Telemetry palette."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(HERE, "charts")
os.makedirs(CHARTS, exist_ok=True)

BG_DARK = "#0E1A18"
GRID_DARK = "#1A2E2A"
TEXT_MUTED = "#8FA6A0"
TEXT_LIGHT = "#E8F0ED"
OCHRE = "#E3A432"
TEAL = "#3BB3A0"
CRIMSON = "#E4574F"

plt.rcParams.update({
    "font.family": "Avenir Next",
    "savefig.facecolor": BG_DARK,
    "figure.facecolor": BG_DARK,
    "axes.facecolor": BG_DARK,
})


def synth_ecg(t, hr_bpm=72.0):
    """Realistic synthetic PQRST waveform for clean editorial cover art."""
    period = 60.0 / hr_bpm
    # slight natural HRV modulation
    phase = (t + 0.04 * np.sin(2 * np.pi * 0.22 * t)) % period
    u = phase / period
    y = np.zeros_like(u)
    # P wave
    y += 0.14 * np.exp(-0.5 * ((u - 0.16) / 0.028) ** 2)
    # Q dip
    y -= 0.18 * np.exp(-0.5 * ((u - 0.265) / 0.008) ** 2)
    # R spike
    y += 1.25 * np.exp(-0.5 * ((u - 0.285) / 0.009) ** 2)
    # S dip
    y -= 0.34 * np.exp(-0.5 * ((u - 0.308) / 0.011) ** 2)
    # T wave
    y += 0.30 * np.exp(-0.5 * ((u - 0.50) / 0.048) ** 2)
    # gentle baseline wander
    y += 0.025 * np.sin(2 * np.pi * 0.35 * t)
    return y


def make_hero_signals():
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(12.2, 2.75), dpi=300)
    ax.set_facecolor(BG_DARK)

    # Subtle architectural grid
    for gx in np.linspace(0, 10, 21):
        ax.axvline(gx, color=GRID_DARK, lw=0.6, alpha=0.6, zorder=0)
    for gy in [0.0, 1.35, 2.7]:
        ax.axhline(gy, color=GRID_DARK, lw=0.8, alpha=0.85, zorder=0)

    x = np.linspace(0.0, 10.0, 2200)

    # Track 1 (top, y=2.7): Speech acoustic envelope
    env = (
        0.55 * np.exp(-0.5 * ((x - 1.35) / 0.55) ** 2)
        + 0.32 * np.exp(-0.5 * ((x - 2.45) / 0.32) ** 2)
        + 0.72 * np.exp(-0.5 * ((x - 4.4) / 0.78) ** 2)
        + 0.45 * np.exp(-0.5 * ((x - 6.3) / 0.42) ** 2)
        + 0.65 * np.exp(-0.5 * ((x - 8.1) / 0.70) ** 2)
        + 0.05
    )
    carrier = np.sin(2 * np.pi * 17.5 * x) * 0.65 + np.sin(2 * np.pi * 31.0 * x + 0.7) * 0.35
    speech = 2.7 + 0.42 * env * carrier
    ax.fill_between(x, 2.7 - 0.38 * env, 2.7 + 0.38 * env, color=OCHRE, alpha=0.14, zorder=1)
    ax.plot(x, speech, color=OCHRE, lw=1.05, alpha=0.92, zorder=2)

    # Track 2 (mid, y=1.35): Facial Action Unit trajectories (3 smooth harmonic curves)
    au1 = 1.35 + 0.24 * np.sin(0.95 * x + 0.3) + 0.11 * np.cos(2.3 * x)
    au2 = 1.35 + 0.19 * np.sin(0.62 * x + 1.8) - 0.10 * np.sin(1.9 * x)
    au3 = 1.35 + 0.14 * np.cos(1.25 * x + 0.9) + 0.08 * np.sin(0.45 * x)
    ax.plot(x, au1, color=TEAL, lw=1.8, alpha=0.95, zorder=2)
    ax.plot(x, au2, color=TEAL, lw=1.15, alpha=0.55, zorder=2)
    ax.plot(x, au3, color="#7BD8C9", lw=0.95, alpha=0.38, zorder=2)
    ax.fill_between(x, np.minimum(au1, au2), np.maximum(au1, au2), color=TEAL, alpha=0.09, zorder=1)

    # Track 3 (bottom, y=0.0): Cardiac ECG trace (Crimson heartbeat)
    ecg = 0.0 + 0.42 * synth_ecg(x, hr_bpm=76.0)
    # Soft glow behind ECG
    ax.plot(x, ecg, color=CRIMSON, lw=4.5, alpha=0.14, zorder=1)
    ax.plot(x, ecg, color=CRIMSON, lw=1.55, alpha=0.96, zorder=3)

    # Right-side clean channel labels (no pill badges, plain typographic hierarchy)
    labels = [
        (2.7, "Speech", "Acoustic features", OCHRE),
        (1.35, "Face", "Facial action units", TEAL),
        (0.0, "Physiology", "ECG, HRV, EDA, RSP, EMG", CRIMSON),
    ]
    for y0, title, sub, col in labels:
        ax.plot([10.22, 10.22], [y0 - 0.22, y0 + 0.22], color=col, lw=2.5, solid_capstyle="round")
        ax.text(10.38, y0 + 0.08, title, color=TEXT_LIGHT, fontsize=11.5, fontweight="bold", va="center", ha="left")
        ax.text(10.38, y0 - 0.17, sub, color=TEXT_MUTED, fontsize=9.2, va="center", ha="left")

    ax.set_xlim(-0.05, 12.65)
    ax.set_ylim(-0.68, 3.35)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = os.path.join(CHARTS, "hero_signals.png")
    fig.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Wrote", out)


def make_divider_ecg():
    fig, ax = plt.subplots(figsize=(12.2, 1.35), dpi=300)
    ax.set_facecolor(BG_DARK)
    x = np.linspace(0.0, 12.0, 2800)
    ecg = synth_ecg(x, hr_bpm=78.0)
    for gx in np.linspace(0, 12, 25):
        ax.axvline(gx, color=GRID_DARK, lw=0.6, alpha=0.6)
    ax.axhline(0, color=GRID_DARK, lw=0.8, alpha=0.9)
    # Fade edges cleanly
    alpha_mask = np.clip(np.minimum(x / 1.0, (12.0 - x) / 1.0), 0.0, 1.0)
    # Draw segments with subtle glow
    ax.plot(x, ecg, color=CRIMSON, lw=5.0, alpha=0.14, zorder=1)
    ax.plot(x, ecg, color=CRIMSON, lw=1.6, alpha=0.95, zorder=2)
    # Mark R-peaks subtly
    peaks = np.where((ecg > 1.0) & (ecg >= np.roll(ecg, 1)) & (ecg >= np.roll(ecg, -1)))[0]
    ax.scatter(x[peaks], ecg[peaks] + 0.14, marker="v", s=26, color=OCHRE, zorder=3)
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 1.55)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = os.path.join(CHARTS, "divider_ecg.png")
    fig.savefig(out, dpi=300, facecolor=BG_DARK)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_hero_signals()
    make_divider_ecg()
