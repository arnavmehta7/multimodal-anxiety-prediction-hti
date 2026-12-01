"""Reproducible Multimodal Feature Extraction for the 2 Synchronized Portal Pilot Participants (P-005 & P-007).

Extracts exact MultiPhysio-HRC-aligned features across the 3 structured phases
(`baseline`, `task1_neutral`, `task2_stressor`; 2 participants x 3 phases = 6 rows):

  1. Speech (439 `S__*` features, matching `MultiPhysio-HRC/src/features_computation_voice.py` & `speech_features.csv`):
     - 16 kHz mono audio extracted from `P-005` `.webm` and `P-007` aligned `phone_audio/*.wav`,
       trimmed strictly to the `events.jsonl` `[analysis_start, recording_stop]` window (175.0 s).
     - Voiced segments via Silero VAD (`threshold=0.5, min_speech_duration_ms=100, min_silence_duration_ms=400`).
     - Per-segment Praat/Parselmouth (`f0`, `HNR`, `Jitter_*`, `Shimmer_*`, Burg `F1..F5`) + exact
       80-coefficient Slaney MFCC (`sr=16000, n_fft=2048, hop_length=512, n_mels=128, power_to_db, ortho DCT-II`).
     - Exact MultiPhysio-HRC Zenodo v2 column mapping (preserving empirically verified dataset column-name
       conventions: `Jitter_local` <-> `Jitter_local_absolute`, `Shimmer_local` <-> `Shimmer_localdb`,
       `f*_median` <-> `f*_std`, and `median_MFCCs_*` <-> `std_MFCCs_*`).
     - Averaged across voiced segments per phase. Silent phases with 0 detected speech segments store `NaN`
       so frozen public-data pipelines apply training-median imputation with zero leakage.

  2. Face (40 `F__*` features: mean and SD of the exact 20 Py-Feat FACS Action Units in `aus_data.csv`):
     - 2 fps frame sampling (matching MultiPhysio-HRC `aus_data.csv`: "AUs at 2 fps") over the exact
       175.0 s `[analysis_start, recording_stop]` window (`350` frames per phase video, 2,100 frames total).
     - Py-Feat `Detector(au_model="xgb")` outputs the exact 20 FACS AUs (AU01..AU43) matching `aus_data.csv`.
     - Computes `F__mean_<AU>` and `F__std_<AU>` across all frames with a detected face.

  3. Heart / Physiology (72 `P__HRV_*` features):
     - Merged unmodified from verified `stai_models/v4/pilot/pilot_features.csv` (0.00e+00 diff vs v3).

Usage:
  - Speech only (in `py3125`):
      python extract_face_speech_2p.py --speech-only
  - Face only (in `py-feat` environment, e.g. `/tmp/pyfeat310/bin/python`):
      python extract_face_speech_2p.py --face-only --frames-dir /tmp/hti_frames_2fps
  - Merge Speech + Face + Heart into `multimodal_2p_features.csv`:
      python extract_face_speech_2p.py --merge-only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import tempfile
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.environ.get("HTI_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
PORTAL_DIR = os.path.join(ROOT, "portal", "data", "sessions")
PILOT_HRV_CSV = os.path.join(ROOT, "stai_models", "v4", "pilot", "pilot_features.csv")
MM_MANIFEST_PATH = os.path.join(
    ROOT, "stai_models", "v4", "saved_models_multimodal", "multimodal_manifest.json"
)
OUT_DIR = os.path.join(ROOT, "stai_models", "v4", "pilot", "multimodal_2p")

SESSIONS = [
    {
        "participant_id": "P-005",
        "participant_name": "Participant 1",
        "session_dir": "P-005_20261126T131116Z",
        "audio_mode": "portal_webm",
        "phases": {
            "baseline": ("03_baseline_a1.webm", "media/03_baseline_a1.webm"),
            "task1_neutral": ("05_task1_neutral_a1.webm", "media/05_task1_neutral_a1.webm"),
            "task2_stressor": ("07_task2_stressor_a1.webm", "media/07_task2_stressor_a1.webm"),
        },
    },
    {
        "participant_id": "P-007",
        "participant_name": "Participant 2",
        "session_dir": "P-007_20261126T134038Z",
        "audio_mode": "phone_audio_wav",
        "phases": {
            "baseline": ("03_baseline_a1.webm", "phone_audio/03_baseline_a1.wav"),
            "task1_neutral": ("05_task1_neutral_a1.webm", "phone_audio/05_task1_neutral_a1.wav"),
            "task2_stressor": ("07_task2_stressor_a1.webm", "phone_audio/07_task2_stressor_a1.wav"),
        },
    },
]

PHASES = ["baseline", "task1_neutral", "task2_stressor"]

# Exact 20 Py-Feat AU code -> MultiPhysio-HRC `aus_data.csv` / `table_v4.pkl` name mapping
PYFEAT_AU_TO_MULTIPHYSIO = [
    ("AU01", "Inner_Brow_Raiser"),
    ("AU02", "Outer_Brow_Raiser"),
    ("AU04", "Brow_Lowerer"),
    ("AU05", "Upper_Lid_Raiser"),
    ("AU06", "Cheek_Raiser"),
    ("AU07", "Lid_Tightener"),
    ("AU09", "Nose_Wrinkler"),
    ("AU10", "Upper_Lip_Raiser"),
    ("AU11", "Nasolabial_Deepener"),
    ("AU12", "Lip_Corner_Puller"),
    ("AU14", "Dimpler"),
    ("AU15", "Lip_Corner_Depressor"),
    ("AU17", "Chin_Raiser"),
    ("AU20", "Lip_Stretcher"),
    ("AU23", "Lip_Tightener"),
    ("AU24", "Lip_Pressor"),
    ("AU25", "Lip_Part"),
    ("AU26", "Jaw_Drop"),
    ("AU28", "Lip_Suck"),
    ("AU43", "Eyes_Closed"),
]


def get_phase_window_seconds(session_dir: str, phase: str) -> tuple[float, float]:
    """Read exact [analysis_start - recording_start, recording_stop - recording_start] from events.jsonl."""
    ev_path = os.path.join(PORTAL_DIR, session_dir, "events.jsonl")
    times: Dict[str, float] = {}
    with open(ev_path, "r") as f:
        for line in f:
            x = json.loads(line)
            if x.get("state") == phase and x["type"] in (
                "recording_start",
                "analysis_start",
                "recording_stop",
            ):
                times[x["type"]] = float(x["t_ms"])
    t0 = (times["analysis_start"] - times["recording_start"]) / 1000.0
    dur = (times["recording_stop"] - times["analysis_start"]) / 1000.0
    return t0, dur


def extract_speech_all() -> pd.DataFrame:
    """Extract all 439 MultiPhysio-HRC speech features for P-005 and P-007 (6 phases)."""
    import parselmouth
    from parselmouth.praat import call
    import scipy.stats as stats
    from scipy.fft import dct
    import soundfile as sf
    import torch
    import torchaudio

    manifest = json.load(open(MM_MANIFEST_PATH))
    s_cols = manifest["feature_names_ordered"]["S"]

    vad_model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=2048,
        win_length=2048,
        hop_length=512,
        f_min=0.0,
        f_max=8000.0,
        n_mels=128,
        power=2.0,
        center=True,
        pad_mode="constant",
        norm="slaney",
        mel_scale="slaney",
    )

    def compute_mfcc80(seg: np.ndarray) -> np.ndarray:
        y_t = torch.from_numpy(np.asarray(seg, dtype=np.float32))
        S = mel_tf(y_t).numpy()
        log_S = 10.0 * np.log10(np.maximum(1e-10, S))
        log_S = np.maximum(log_S, log_S.max() - 80.0)
        return dct(log_S, axis=0, type=2, norm="ortho")[:80]

    def extract_segment(seg: np.ndarray, sr: int = 16000) -> Dict[str, float]:
        snd = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=sr)
        pitch = call(snd, "To Pitch", 0.0, 75.0, 500.0)
        f0_mean = call(pitch, "Get mean", 0, 0, "Hertz")
        f0_std = call(pitch, "Get standard deviation", 0, 0, "Hertz")
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr = call(harm, "Get mean", 0, 0)
        pp = call(snd, "To PointProcess (periodic, cc)", 75.0, 500.0)

        jit_loc = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        jit_abs = call(pp, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
        jit_rap = call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        jit_ppq5 = call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
        jit_ddp = call(pp, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)

        shim_loc = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shim_db = call([snd, pp], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shim_apq3 = call([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shim_apq5 = call([snd, pp], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shim_apq11 = call([snd, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shim_dda = call([snd, pp], "Get shimmer (dda)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

        # Match MultiPhysio-HRC Zenodo v2 speech_features.csv exact column conventions:
        # Jitter_local <-> Jitter_local_absolute and Shimmer_local <-> Shimmer_localdb are swapped in source CSV.
        out: Dict[str, float] = {
            "S__f0_mean": f0_mean,
            "S__f0_std": f0_std,
            "S__HNR": hnr,
            "S__Jitter_local": jit_abs,
            "S__Jitter_local_absolute": jit_loc,
            "S__Jitter_rap": jit_rap,
            "S__Jitter_ppq5": jit_ppq5,
            "S__Jitter_ddp": jit_ddp,
            "S__Shimmer_local": shim_db,
            "S__Shimmer_localdb": shim_loc,
            "S__Shimmer_apq3": shim_apq3,
            "S__Shimmer_apq5": shim_apq5,
            "S__Shimmer_apq11": shim_apq11,
            "S__Shimmer_dda": shim_dda,
        }

        formant = call(snd, "To Formant (burg)", 0.0, 5, 5500.0, 0.025, 50.0)
        n_fr = call(formant, "Get number of frames")
        for fi in range(1, 6):
            vals = []
            for k in range(1, n_fr + 1):
                t_k = call(formant, "Get time from frame number", k)
                v_k = call(formant, "Get value at time", fi, t_k, "Hertz", "Linear")
                if np.isfinite(v_k):
                    vals.append(v_k)
            arr = np.asarray(vals, dtype=float)
            if len(arr) >= 4:
                # Match MultiPhysio-HRC speech_features.csv exact convention (*_median=std, *_std=median)
                out[f"S__f{fi}_mean"] = float(np.mean(arr))
                out[f"S__f{fi}_median"] = float(np.std(arr))
                out[f"S__f{fi}_std"] = float(np.median(arr))
                out[f"S__f{fi}_kurt"] = float(stats.kurtosis(arr, fisher=True))
                out[f"S__f{fi}_skew"] = float(stats.skew(arr))
            else:
                for st in ("mean", "median", "std", "kurt", "skew"):
                    out[f"S__f{fi}_{st}"] = np.nan

        mfccs = compute_mfcc80(seg)
        for k in range(80):
            arr = mfccs[k]
            out[f"S__mean_MFCCs_{k+1}"] = float(np.mean(arr))
            out[f"S__median_MFCCs_{k+1}"] = float(np.std(arr))
            out[f"S__std_MFCCs_{k+1}"] = float(np.median(arr))
            out[f"S__kurt_MFCCs_{k+1}"] = float(stats.kurtosis(arr, fisher=True))
            out[f"S__skew_MFCCs_{k+1}"] = float(stats.skew(arr))
        return out

    rows: List[dict] = []
    for scfg in SESSIONS:
        pid = scfg["participant_id"]
        sdir = scfg["session_dir"]
        for ph in PHASES:
            _, audio_rel = scfg["phases"][ph]
            audio_path = os.path.join(PORTAL_DIR, sdir, audio_rel)
            t0, dur = get_phase_window_seconds(sdir, ph)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                wav_p = tf.name
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", wav_p],
                check=True,
            )
            y, sr = sf.read(wav_p)
            os.remove(wav_p)

            i0 = int(round(t0 * sr))
            i1 = int(round(min((t0 + dur) * sr, len(y))))
            y_win = y[i0:i1].astype(np.float32)

            ts = get_speech_timestamps(
                torch.from_numpy(y_win),
                vad_model,
                sampling_rate=sr,
                threshold=0.5,
                min_speech_duration_ms=100,
                min_silence_duration_ms=400,
            )
            seg_rows = []
            voiced_sec = 0.0
            for seg_ts in ts:
                s0, s1 = int(seg_ts["start"]), int(seg_ts["end"])
                if (s1 - s0) >= int(0.1 * sr):
                    voiced_sec += (s1 - s0) / float(sr)
                    seg_rows.append(extract_segment(y_win[s0:s1], sr=sr))

            rec = {
                "participant_id": pid,
                "participant_name": scfg["participant_name"],
                "session": sdir,
                "phase": ph,
                "audio_source": audio_rel,
                "audio_window_s": round(len(y_win) / float(sr), 2),
                "speech_n_segments": len(seg_rows),
                "speech_voiced_s": round(voiced_sec, 2),
                "speech_voiced_pct": round(100.0 * voiced_sec / max(1e-6, len(y_win) / float(sr)), 2),
                "speech_is_silent": len(seg_rows) == 0,
            }
            if seg_rows:
                df_seg = pd.DataFrame(seg_rows).replace([np.inf, -np.inf], np.nan)
                agg = df_seg.mean()
                for c in s_cols:
                    rec[c] = float(agg[c]) if pd.notna(agg[c]) else np.nan
            else:
                for c in s_cols:
                    rec[c] = np.nan

            rows.append(rec)
            print(
                f"[Speech] {pid} {ph:15s} | segs={len(seg_rows):2d} | voiced={voiced_sec:5.1f}s ({rec['speech_voiced_pct']:4.1f}%) | "
                f"f0={rec['S__f0_mean'] if pd.notna(rec['S__f0_mean']) else np.nan:5.1f} Hz | "
                f"HNR={rec['S__HNR'] if pd.notna(rec['S__HNR']) else np.nan:4.2f} dB"
            )

    df_out = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "multimodal_2p_speech_raw.csv")
    df_out.to_csv(out_p, index=False)
    print(f"Saved speech features -> {out_p} ({len(df_out)} rows, {len(df_out.columns)} cols)")
    return df_out


def extract_face_all(frames_dir: str, batch_size: int = 32, device: str = "auto") -> pd.DataFrame:
    """Extract all 40 MultiPhysio-HRC Py-Feat Facial AU features (mean + SD of 20 AUs) at 2 fps."""
    import sys
    import types

    # Stub unused torchcodec.decoders if system ffmpeg version differs (we pass JPEG frames directly)
    if "torchcodec" not in sys.modules:
        try:
            import torchcodec  # noqa: F401
        except Exception:
            m_tc = types.ModuleType("torchcodec")
            m_dec = types.ModuleType("torchcodec.decoders")
            m_dec.VideoDecoder = object
            m_tc.decoders = m_dec
            sys.modules["torchcodec"] = m_tc
            sys.modules["torchcodec.decoders"] = m_dec

    # Import feat BEFORE torch so Py-Feat's macOS OpenMP / xgboost guard runs first
    import feat
    DetectorCls = getattr(feat, "Detectorv1", None) or getattr(feat, "Detector")
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = device

    def _build_detector(d: str):
        # Skip emotion/identity/gaze heads when supported (we only need retinaface + mobilefacenet + xgb AUs)
        try:
            return DetectorCls(
                face_model="retinaface",
                landmark_model="mobilefacenet",
                au_model="xgb",
                emotion_model=None,
                identity_model=None,
                gaze_model=None,
                device=d,
            )
        except TypeError:
            return DetectorCls(
                face_model="retinaface",
                landmark_model="mobilefacenet",
                au_model="xgb",
                device=d,
            )

    print(f"[Face] Initializing Py-Feat {feat.__version__} ({DetectorCls.__name__}, au_model='xgb', device='{dev}')...")
    try:
        detector = _build_detector(dev)
    except Exception as e:
        print(f"[Face] Falling back to cpu due to: {e}")
        dev = "cpu"
        detector = _build_detector("cpu")

    detect_fn = detector.detect if hasattr(detector, "detect") else detector.detect_image

    rows: List[dict] = []
    for scfg in SESSIONS:
        pid = scfg["participant_id"]
        sdir = scfg["session_dir"]
        for ph in PHASES:
            video_name, _ = scfg["phases"][ph]
            key = f"{pid}__{ph}"
            fdir = os.path.join(frames_dir, key)
            frame_paths = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
            if not frame_paths:
                # Extract frames on-the-fly if not already cached in frames_dir
                os.makedirs(fdir, exist_ok=True)
                vpath = os.path.join(PORTAL_DIR, sdir, "media", video_name)
                t0, dur = get_phase_window_seconds(sdir, ph)
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}",
                        "-i", vpath, "-vf", "fps=2,scale=640:-1", "-q:v", "3",
                        os.path.join(fdir, "frame_%04d.jpg"),
                    ],
                    check=True,
                )
                frame_paths = sorted(glob.glob(os.path.join(fdir, "*.jpg")))

            def _run_detect(fn, paths):
                if fn.__name__ == "detect":
                    return fn(paths, data_type="image", batch_size=batch_size, num_workers=0, progress_bar=False)
                return fn(paths, batch_size=batch_size, num_workers=0)

            try:
                fex = _run_detect(detect_fn, frame_paths)
            except Exception as e:
                if dev != "cpu":
                    print(f"[Face] Device {dev} failed ({e}); retrying on cpu...")
                    dev = "cpu"
                    detector = _build_detector("cpu")
                    detect_fn = detector.detect if hasattr(detector, "detect") else detector.detect_image
                    fex = _run_detect(detect_fn, frame_paths)
                else:
                    raise

            # Keep primary (highest FaceScore) face per frame if multiple faces detected, and require FaceScore >= 0.5
            df_fex = pd.DataFrame(fex)
            if "input" in df_fex.columns and "FaceScore" in df_fex.columns:
                df_valid = df_fex[df_fex["FaceScore"].notna() & (df_fex["FaceScore"] >= 0.5)].copy()
                df_valid = (
                    df_valid.sort_values("FaceScore", ascending=False)
                    .drop_duplicates(subset=["input"], keep="first")
                )
            else:
                df_valid = df_fex.dropna(subset=["AU01"]).copy()

            n_tot = len(frame_paths)
            n_det = len(df_valid)
            det_rate = 100.0 * n_det / max(1, n_tot)
            rec = {
                "participant_id": pid,
                "participant_name": scfg["participant_name"],
                "session": sdir,
                "phase": ph,
                "video_source": f"media/{video_name}",
                "face_fps": 2.0,
                "face_frames_total": n_tot,
                "face_frames_detected": n_det,
                "face_detection_pct": round(det_rate, 2),
                "face_mean_score": round(float(df_valid["FaceScore"].mean()), 4) if n_det > 0 else np.nan,
            }
            for au_code, mp_name in PYFEAT_AU_TO_MULTIPHYSIO:
                vals = pd.to_numeric(df_valid[au_code], errors="coerce").dropna().values.astype(float)
                rec[f"F__mean_{mp_name}"] = float(np.mean(vals)) if len(vals) > 0 else np.nan
                rec[f"F__std_{mp_name}"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan

            rows.append(rec)
            print(
                f"[Face  ] {pid} {ph:15s} | detected={n_det:3d}/{n_tot} ({det_rate:5.1f}%) | "
                f"AU01={rec['F__mean_Inner_Brow_Raiser']:.3f} | AU04={rec['F__mean_Brow_Lowerer']:.3f} | "
                f"AU12={rec['F__mean_Lip_Corner_Puller']:.3f} | AU43={rec['F__mean_Eyes_Closed']:.3f}"
            )

    df_out = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_p = os.path.join(OUT_DIR, "multimodal_2p_face_raw.csv")
    df_out.to_csv(out_p, index=False)
    print(f"Saved face AU features -> {out_p} ({len(df_out)} rows, {len(df_out.columns)} cols)")
    return df_out


def merge_all_modalities() -> pd.DataFrame:
    """Merge Speech (439 S__*), Face (40 F__*), and existing verified Heart (72 P__HRV_*) into one table."""
    manifest = json.load(open(MM_MANIFEST_PATH))
    s_cols = manifest["feature_names_ordered"]["S"]
    f_cols = manifest["feature_names_ordered"]["F"]
    h_cols = manifest["feature_names_ordered"]["H"]

    df_s = pd.read_csv(os.path.join(OUT_DIR, "multimodal_2p_speech_raw.csv"))
    df_f = pd.read_csv(os.path.join(OUT_DIR, "multimodal_2p_face_raw.csv"))
    df_h = pd.read_csv(PILOT_HRV_CSV)
    df_h = df_h[df_h["participant_id"].isin(["P-005", "P-007"])].copy()

    # Map HRV_* -> P__HRV_*
    rename_h = {c[3:]: c for c in h_cols if c[3:] in df_h.columns}
    df_h = df_h.rename(columns=rename_h)

    key_cols = ["participant_id", "participant_name", "session", "phase"]
    merged = (
        df_h[key_cols + ["score", "tension_0_10", "seconds", "windows_60s", "beats", "mean_hr_bpm"] + h_cols]
        .merge(
            df_f[
                key_cols
                + ["video_source", "face_fps", "face_frames_total", "face_frames_detected", "face_detection_pct", "face_mean_score"]
                + f_cols
            ],
            on=key_cols,
            how="inner",
        )
        .merge(
            df_s[
                key_cols
                + ["audio_source", "audio_window_s", "speech_n_segments", "speech_voiced_s", "speech_voiced_pct", "speech_is_silent"]
                + s_cols
            ],
            on=key_cols,
            how="inner",
        )
    )
    assert len(merged) == 6, f"Expected 6 merged rows, got {len(merged)}"
    # Validate zero missing in Face (40) and Heart (72)
    assert merged[f_cols].notna().all().all(), "Missing values in Face AUs!"
    assert merged[h_cols].notna().all().all(), "Missing values in Heart HRV!"

    out_p = os.path.join(OUT_DIR, "multimodal_2p_features.csv")
    merged.to_csv(out_p, index=False)
    print(f"Merged 551 canonical multimodal features -> {out_p} ({len(merged)} rows, {len(merged.columns)} cols)")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speech-only", action="store_true")
    parser.add_argument("--face-only", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--frames-dir", default="/tmp/hti_frames_2fps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.speech_only:
        extract_speech_all()
    elif args.face_only:
        extract_face_all(args.frames_dir, batch_size=args.batch_size, device=args.device)
    elif args.merge_only:
        merge_all_modalities()
    else:
        extract_speech_all()
        extract_face_all(args.frames_dir, batch_size=args.batch_size, device=args.device)
        merge_all_modalities()


if __name__ == "__main__":
    main()
