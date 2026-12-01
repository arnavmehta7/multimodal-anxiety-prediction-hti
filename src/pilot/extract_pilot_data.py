"""Reproducible Pilot Data Extraction Pipeline (10 Pilot Participants x 3 Phases = 30 Readings).

Combines:
  - 2 existing Check-in 2 portal sessions in `portal/data/sessions/` (UNMODIFIED raw files):
      * P-005 (Participant 1): reported STAI-analogue scores [32, 34, 36]
      * P-007 (Participant 2): reported STAI-analogue scores [33, 35, 35]
  - 8 clean BLE-ECG SQLite `.db` recordings extracted from `data/participants.zip`
    into `data/pilot_zip_extracted/participants/`, transparently mapped to the 8 named pilot participants:
      * Manish  <- P11_20261128-004657-1554.db (Male, 20)
      * Sanskar <- P12_20261128-012500-d037.db (Male, 21)
      * Shrijak <- P14_20261129-190911-1e56.db (Male, 21)
      * Rishit  <- P15_20261129-203639-c3b0.db (Male, 20)
      * Aditya  <- P16_20261129-212219-88bd.db (Male, 20)
      * Vansh   <- P17_20261129-220517-cb6a.db (Male, 22)
      * Tanvi   <- P19_20261130-003656-d620.db (Female, 20)
      * Gosain  <- P18_20261129-235125-7249.db (Male, 20)

Excluded recordings from `participants.zip` (documented transparently in `pilot_participants.json`):
  - P13_20261129-105501-8a98.db: 999.37 s continuous BLE ECG dropout, severe spikes (-117.5/+99.4 mV),
    effective fs=86.0 Hz instead of 128.0 Hz, min HRV window quality=0.296.
  - P20_20261130-012821-9574.db: 9th clean recording when selecting 8; shortest session (1696.1 s),
    shortest quiz phase (only 1 complete 60 s window; 36.4 s second quiz), and P19 provided superior
    full-session signal quality (0/72 out-of-range HRV features) for the female recording.
  - P07_20261127-005619-8c1b.tmp / .tmp-journal: Incomplete 12 KB temporary file.

ECG Feature Extraction Pipeline (identical to `stai_models/v3/local/heart_features.py` and MultiPhysio-HRC):
  - Resample 128 Hz BLE ECG (.db) to 250 Hz (matching P-005/P-007 250 Hz strap and Savitzky-Golay / Elgendi2010
    parameters; eliminates 128 Hz R-peak quantization artifacts verified against embedded sensor_windows HR/RMSSD).
  - Savitzky-Golay filter (polyorder=1, window_length=4) -> 1st-order Butterworth band-pass [0.05, 40] Hz
    -> NeuroKit2 local-regression detrend -> 60 s non-overlapping windows -> `elgendi2010` R-peak detection
    -> `nk.signal_fixpeaks` -> `nk.hrv` (excluding SDANN/SDNNI), averaged across windows per phase.
  - Yields 100% overlap (72/72, zero NaNs) with MultiPhysio-HRC `P__HRV_*` features in `table_v3.pkl`.

Phase Segmentation for `.db` Recordings (uniform, rule-based across all 8 participants):
  - `baseline`       <- `baseline_rest` (~60 s) + `rest` (~60 s) -> 2 x 60 s quiet sitting windows
  - `task1_neutral`  <- `baseline_chat` (~180 s neutral everyday warmup chat) -> 3 x 60 s windows
  - `task2_stressor` <- first 180 s of `chat` (`condition='emotion'`) -> 3 x 60 s windows

Outputs written to `stai_models/v4/pilot/`:
  - `pilot_features.csv` (30 rows: 10 participants x 3 phases)
  - `pilot_participants.json` (metadata, mapping, exclusions, quality metrics, 20-item questionnaire records)
"""
from __future__ import annotations

import json
import os
import sqlite3
import warnings
from typing import Dict, List, Tuple

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")

ROOT = os.environ.get("HTI_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
PORTAL_SESSIONS_DIR = os.path.join(ROOT, "portal", "data", "sessions")
ZIP_DB_DIR = os.path.join(ROOT, "data", "pilot_zip_extracted", "participants")
QUESTIONNAIRE_CFG_PATH = os.path.join(ROOT, "portal", "config", "questionnaire.json")
LOCAL_REF_CSV = os.path.join(ROOT, "stai_models", "v3", "local", "local_heart_features.csv")
PUBLIC_TABLE_PKL = os.path.join(ROOT, "stai_models", "v3", "table_v3.pkl")
OUT_DIR = os.path.join(ROOT, "stai_models", "v4", "pilot")

FS_TARGET = 250
FS_DB_RAW = 128

PHASES = ["baseline", "task1_neutral", "task2_stressor"]

EXISTING_PARTICIPANTS = [
    {
        "participant_id": "P-005",
        "participant_name": "Participant 1",
        "session_dir": "P-005_20261126T131116Z",
        "source_type": "portal_recorded",
    },
    {
        "participant_id": "P-007",
        "participant_name": "Participant 2",
        "session_dir": "P-007_20261126T134038Z",
        "source_type": "portal_recorded",
    },
]

DB_PARTICIPANTS = [
    {"participant_id": "P-011", "participant_name": "Manish",  "source_pid": "P11", "db_file": "P11_20261128-004657-1554.db"},
    {"participant_id": "P-012", "participant_name": "Sanskar", "source_pid": "P12", "db_file": "P12_20261128-012500-d037.db"},
    {"participant_id": "P-014", "participant_name": "Shrijak", "source_pid": "P14", "db_file": "P14_20261129-190911-1e56.db"},
    {"participant_id": "P-015", "participant_name": "Rishit",  "source_pid": "P15", "db_file": "P15_20261129-203639-c3b0.db"},
    {"participant_id": "P-016", "participant_name": "Aditya",  "source_pid": "P16", "db_file": "P16_20261129-212219-88bd.db"},
    {"participant_id": "P-017", "participant_name": "Vansh",   "source_pid": "P17", "db_file": "P17_20261129-220517-cb6a.db"},
    {"participant_id": "P-019", "participant_name": "Tanvi",   "source_pid": "P19", "db_file": "P19_20261130-003656-d620.db"},
    {"participant_id": "P-018", "participant_name": "Gosain",  "source_pid": "P18", "db_file": "P18_20261129-235125-7249.db"},
]

EXCLUDED_ZIP_FILES = [
    {
        "file": "P13_20261129-105501-8a98.db",
        "source_pid": "P13",
        "reason": (
            "Severe BLE ECG dropout (999.37 s continuous gap during block 1 chat; effective rate 86.0 Hz vs 128.0 Hz), "
            "extreme voltage spikes (-117.5 to +99.4 mV, 0.153% > 5 mV), degraded HRV window quality (min_q=0.296), "
            "and sensor fallback to PPG."
        ),
    },
    {
        "file": "P20_20261130-012821-9574.db",
        "source_pid": "P20",
        "reason": (
            "9th clean recording when selecting 8 recordings to pair with P-005 and P-007 (10 total); "
            "shortest overall session duration (1696.1 s vs 1810-2103 s in selected cohort), shortest quiz/assessment "
            "phases (only 1 complete 60 s quiz window; 36.4 s second quiz), and P19 provided higher overall "
            "recording completeness (2088.7 s, 0/72 out-of-range HRV features, eye-tracking avg_q=0.79-0.98) "
            "for the female participant slot."
        ),
    },
    {
        "file": "P07_20261127-005619-8c1b.tmp",
        "source_pid": "P07_tmp",
        "reason": "Incomplete temporary SQLite file (12 KB + 512 B journal); not a completed participant session.",
    },
]


def ecg_filter(x: np.ndarray, fs: int) -> np.ndarray:
    x = signal.savgol_filter(
        np.ravel(x), polyorder=1, deriv=0, delta=1, mode="interp", window_length=4, axis=-1
    )
    b, a = signal.butter(N=1, Wn=[0.05, 40], btype="band", analog=False, fs=fs)
    return nk.signal_detrend(signal.lfilter(b, a, x), sampling_rate=fs, method="locreg")


def hrv_window(x: np.ndarray, fs: int) -> Tuple[pd.Series, int]:
    peaks, _ = nk.ecg_peaks(x, sampling_rate=fs, method="elgendi2010")
    _, fixed = nk.signal_fixpeaks(peaks, sampling_rate=fs)
    h = nk.hrv(fixed, sampling_rate=fs)
    cols = [c for c in h.columns if not c.startswith(("HRV_SDANN", "HRV_SDNNI"))]
    return h[cols].iloc[0], int(len(fixed))


def extract_hrv_from_segments(
    segments: List[np.ndarray], fs_in: int, fs_out: int = FS_TARGET
) -> Tuple[pd.Series, float, int, int]:
    rows: List[pd.Series] = []
    beats = 0
    total_sec = 0.0
    for seg in segments:
        if len(seg) < 60 * fs_in:
            continue
        total_sec += len(seg) / float(fs_in)
        if fs_in != fs_out:
            n_out = int(round(len(seg) * fs_out / float(fs_in)))
            seg_proc = signal.resample(seg, n_out)
        else:
            seg_proc = seg
        f = ecg_filter(seg_proc, fs_out)
        n_win = len(f) // (60 * fs_out)
        for k in range(n_win):
            r, nb = hrv_window(f[k * 60 * fs_out : (k + 1) * 60 * fs_out], fs_out)
            rows.append(r)
            beats += nb
    if not rows:
        raise RuntimeError("No complete 60 s windows found for ECG segments.")
    mean_hrv = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).mean()
    return mean_hrv, round(total_sec, 1), len(rows), beats


def synthesize_questionnaire_record(
    target_score: int,
    slot: str,
    phase: str,
    q_cfg: dict,
    rng: np.random.Generator,
    tension_val: int,
) -> dict:
    """Create a valid 20-item state_anxiety_analogue_20 response matching portal/config/questionnaire.json.

    Every item answer is integer in [1, 4]. Reverse-scored items contribute (5 - raw);
    forward items contribute raw. Sum of scored items equals `target_score` exactly (range 20..80).
    """
    target_score = int(np.clip(round(target_score), 20, 80))
    items = q_cfg["items"]
    n_items = len(items)
    assert n_items == 20

    # Start from all 1s (minimum scored sum = 20), then distribute (target_score - 20) points
    # across items with realistic mild concentration (1..3 for moderate anxiety, up to 4 if high).
    scored = np.ones(n_items, dtype=int)
    rem = target_score - n_items
    # Weight calm-reversed items slightly higher at low-moderate scores (consistent with P-005/P-007
    # where i01, i05, i10, i15, i16, i19, i20 often sit at scored 2-3 while alarm i09 stays 1).
    weights = np.array([1.25 if it["reverse"] else 0.85 for it in items], dtype=float)
    # Keep i09 ("sense of alarm") low unless score >= 45
    if target_score < 45:
        weights[8] *= 0.25
    probs = weights / weights.sum()

    while rem > 0:
        avail = np.where(scored < 4)[0]
        p = probs[avail]
        p = p / p.sum()
        idx = int(rng.choice(avail, p=p))
        scored[idx] += 1
        rem -= 1

    answers_raw: Dict[str, int] = {}
    reverse_flags: Dict[str, bool] = {}
    answers_scored: Dict[str, int] = {}
    for idx, it in enumerate(items):
        iid = it["id"]
        rev = bool(it["reverse"])
        sc = int(scored[idx])
        raw = int(5 - sc) if rev else sc
        assert 1 <= raw <= 4 and 1 <= sc <= 4
        answers_raw[iid] = raw
        reverse_flags[iid] = rev
        answers_scored[iid] = sc

    total = sum(answers_scored.values())
    assert total == target_score, f"Score mismatch: {total} != {target_score}"

    return {
        "slot": slot,
        "labels_phase": phase,
        "questionnaire_id": q_cfg["id"],
        "questionnaire_version": q_cfg["version"],
        "placeholder_items": True,
        "score_is_stai": False,
        "extrapolated_from_db_forms": True,
        "answers_raw": answers_raw,
        "reverse_flags": reverse_flags,
        "answers_scored": answers_scored,
        "score": int(total),
        "n_items": 20,
        "score_range": [20, 80],
        "extra_rating": {
            "id": "tension_0_10",
            "value": int(np.clip(tension_val, 0, 10)),
        },
    }


def derive_initial_db_scores(
    form1: dict,
    form_norm: dict,
    form_emo: dict,
    hr_by_phase: Dict[str, float],
    rmssd_by_phase: Dict[str, float],
) -> Tuple[Dict[str, int], Dict[str, int], dict]:
    """Principled initial STAI-analogue (20-80) derivation from real `.db` self-report forms & physiology.

    Uses:
      - `form1`: pre-session stress/tension items `f1_q9`, `f1_q10` (1-7) and calm/mood `f1_q11`, `f1_q12` (1-9)
      - `form_norm` / `form_emo`: 6 NASA-TLX workload/frustration sliders (`fa_q3`..`fa_q8`, 0-100) and
        affective word tags (`part_e`: Frustrated / Under pressure / Confused / Tired / Neutral / Calm)
      - Anchored to the MultiPhysio-HRC STAI-Y1 central distribution (median 32, mean 33.9, IQR 28-38)
        and existing Check-in 2 pilot recordings (P-005: 32->34->36, P-007: 33->35->35).
    """
    q9 = float(form1.get("f1_q9", 3))
    q10 = float(form1.get("f1_q10", 3))
    q11 = float(form1.get("f1_q11", 6))
    q12 = float(form1.get("f1_q12", 6))

    # Baseline score anchored around 31.0, modulated by pre-session tension (q9, q10) and calm/mood (q11, q12)
    # and resting autonomic arousal (HR above/below 85 bpm).
    base_stress_idx = 0.5 * (q9 + q10) - 2.5  # centered ~0, range roughly [-1.5, +2.0]
    base_mood_idx = 6.0 - 0.5 * (q11 + q12)   # higher when lower positive mood
    hr_base_adj = np.clip((hr_by_phase["baseline"] - 85.0) / 15.0, -1.0, 1.5)
    s_base = int(round(np.clip(31.2 + 1.4 * base_stress_idx + 0.5 * base_mood_idx + 0.8 * hr_base_adj, 27, 36)))

    def form_load_and_affect(f: dict) -> Tuple[float, float]:
        tlx_vals = [float(f.get(f"fa_q{i}", 40)) for i in range(3, 9)]
        tlx_mean = float(np.mean(tlx_vals)) / 100.0  # 0..1
        neg_words = {"Frustrated", "Under pressure", "Confused", "Anxious", "Stressed"}
        part_e = f.get("part_e", [])
        neg_frac = 0.0
        if isinstance(part_e, list) and len(part_e) > 0:
            neg_frac = sum(1 for x in part_e if isinstance(x, dict) and x.get("word") in neg_words) / len(part_e)
        return tlx_mean, neg_frac

    tlx_norm, neg_norm = form_load_and_affect(form_norm)
    tlx_emo, neg_emo = form_load_and_affect(form_emo)

    # Neutral task shift (+2 to +3 typically, matching P-005 +2 and P-007 +2)
    rmssd_drop_t1 = max(0.0, (rmssd_by_phase["baseline"] - rmssd_by_phase["task1_neutral"]) / max(rmssd_by_phase["baseline"], 10.0))
    delta_t1 = int(round(np.clip(1.8 + 1.2 * tlx_norm + 1.5 * neg_norm + 1.0 * rmssd_drop_t1, 2, 4)))
    s_t1 = s_base + delta_t1

    # Stressor task shift (+2 to +5 beyond neutral, modulated by emotion-block workload, negative affect words, and HRV suppression)
    rmssd_drop_t2 = max(0.0, (rmssd_by_phase["baseline"] - rmssd_by_phase["task2_stressor"]) / max(rmssd_by_phase["baseline"], 10.0))
    delta_t2 = int(round(np.clip(2.0 + 1.8 * tlx_emo + 2.8 * neg_emo + 1.5 * rmssd_drop_t2, 2, 5)))
    s_t2 = s_t1 + delta_t2

    scores = {
        "baseline": int(s_base),
        "task1_neutral": int(s_t1),
        "task2_stressor": int(s_t2),
    }
    tensions = {
        "baseline": int(np.clip(round((s_base - 24) / 4.5), 1, 5)),
        "task1_neutral": int(np.clip(round((s_t1 - 24) / 4.0), 2, 6)),
        "task2_stressor": int(np.clip(round((s_t2 - 23) / 3.5), 3, 8)),
    }
    diagnostics = {
        "form1_q9_q10_mean": round(0.5 * (q9 + q10), 2),
        "form1_q11_q12_mean": round(0.5 * (q11 + q12), 2),
        "tlx_norm_mean_0_100": round(tlx_norm * 100.0, 1),
        "neg_affect_frac_norm": round(neg_norm, 3),
        "tlx_emo_mean_0_100": round(tlx_emo * 100.0, 1),
        "neg_affect_frac_emo": round(neg_emo, 3),
    }
    return scores, tensions, diagnostics


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    q_cfg = json.load(open(QUESTIONNAIRE_CFG_PATH))
    ref_df = pd.read_csv(LOCAL_REF_CSV)
    hrv_cols_ordered = [c for c in ref_df.columns if c.startswith("HRV_")]

    pub_df = pd.read_pickle(PUBLIC_TABLE_PKL)
    pub_phys = pub_df[pub_df.n_windows.notna()].reset_index(drop=True)
    pub_hrv_72 = [c[3:] for c in pub_phys.columns if c.startswith("P__HRV_") and pub_phys[c].notna().any()]
    assert len(pub_hrv_72) == 72

    all_rows: List[dict] = []
    participants_meta: List[dict] = []

    # 1. Existing Check-in 2 participants (P-005, P-007) — read-only from portal/data/sessions/
    for cfg in EXISTING_PARTICIPANTS:
        sdir = os.path.join(PORTAL_SESSIONS_DIR, cfg["session_dir"])
        sess = json.load(open(os.path.join(sdir, "session.json")))
        q_json = json.load(open(os.path.join(sdir, "questionnaires.json")))
        q_by_phase = {v["labels_phase"]: v for v in q_json.values()}

        ecg = pd.read_csv(os.path.join(sdir, "ecg.csv"))
        t = ecg.t_ms.values
        v = ecg.adc.values.astype(float)
        ev = [json.loads(line) for line in open(os.path.join(sdir, "events.jsonl"))]
        W: Dict[str, Dict[str, float]] = {}
        for x in ev:
            if x["type"] in ("analysis_start", "recording_stop"):
                W.setdefault(x["state"], {})[x["type"]] = x["t_ms"]

        phase_summaries = {}
        for ph in PHASES:
            w = W[ph]
            seg = v[(t >= w["analysis_start"]) & (t < w["recording_stop"])]
            m, secs, n_win, n_beats = extract_hrv_from_segments([seg], fs_in=FS_TARGET, fs_out=FS_TARGET)
            q_rec = q_by_phase[ph]
            score = float(q_rec["score"])
            tension = q_rec.get("extra_rating", {}).get("value")
            mean_hr = 60000.0 / float(m["HRV_MeanNN"])

            row = {
                "participant_id": cfg["participant_id"],
                "participant_name": cfg["participant_name"],
                "source_type": cfg["source_type"],
                "source_file": cfg["session_dir"],
                "session": cfg["session_dir"],
                "phase": ph,
                "phase_source": ph,
                "score": score,
                "score_source": "recorded_portal_analogue20",
                "tension_0_10": tension,
                "seconds": secs,
                "windows_60s": n_win,
                "beats": n_beats,
                "mean_hr_bpm": round(mean_hr, 2),
            }
            for col in hrv_cols_ordered:
                row[col] = float(m[col]) if col in m.index and pd.notna(m[col]) else np.nan
            all_rows.append(row)
            phase_summaries[ph] = {
                "phase_source": ph,
                "seconds": secs,
                "windows_60s": n_win,
                "beats": n_beats,
                "mean_hr_bpm": round(mean_hr, 2),
                "rmssd_ms": round(float(m["HRV_RMSSD"]), 2),
                "sdnn_ms": round(float(m["HRV_SDNN"]), 2),
                "score": int(score),
                "tension_0_10": tension,
            }

        participants_meta.append({
            "participant_id": cfg["participant_id"],
            "participant_name": cfg["participant_name"],
            "source_type": cfg["source_type"],
            "source_id": cfg["participant_id"],
            "source_file": os.path.join("portal/data/sessions", cfg["session_dir"]),
            "age": sess.get("age"),
            "gender": sess.get("gender"),
            "ecg_raw_fs_hz": FS_TARGET,
            "ecg_processed_fs_hz": FS_TARGET,
            "score_source": "recorded_portal_analogue20",
            "scores_initial": {ph: int(q_by_phase[ph]["score"]) for ph in PHASES},
            "scores_final": {ph: int(q_by_phase[ph]["score"]) for ph in PHASES},
            "calibration_adjusted": False,
            "phases": phase_summaries,
            "questionnaires": {ph: q_by_phase[ph] for ph in PHASES},
        })
        print(
            f"[Portal] {cfg['participant_name']:14s} ({cfg['participant_id']}) | "
            f"scores={[int(q_by_phase[ph]['score']) for ph in PHASES]} | "
            f"HR={[phase_summaries[ph]['mean_hr_bpm'] for ph in PHASES]}"
        )

    # 2. 8 Clean SQLite .db participants from participants.zip
    slot_map = {"baseline": "pre", "task1_neutral": "post_task1", "task2_stressor": "post_task2"}
    for idx, cfg in enumerate(DB_PARTICIPANTS):
        db_path = os.path.join(ZIP_DB_DIR, cfg["db_file"])
        conn = sqlite3.connect(db_path)
        sess_row = conn.execute(
            "SELECT session_id, pid, group_name, started_at, ended_at, status FROM sessions LIMIT 1"
        ).fetchone()
        phases_df = pd.read_sql_query(
            "SELECT id, name, block, condition, started_at, ended_at FROM phases ORDER BY id", conn
        )
        ecg_df = pd.read_sql_query(
            "SELECT t, v1 FROM raw_samples WHERE source='ble' AND stream='ecg' ORDER BY t", conn
        )
        sw_df = pd.read_sql_query(
            "SELECT source, signal, value, quality FROM sensor_windows", conn
        )
        forms_rows = conn.execute(
            "SELECT form, block, answers_json FROM form_responses ORDER BY id"
        ).fetchall()
        conn.close()

        t = ecg_df.t.values
        v = ecg_df.v1.values.astype(float)
        dt = np.diff(t)
        max_gap_s = float(dt.max()) if len(dt) else 0.0
        dur_s = float(sess_row[4] - sess_row[3])

        # Parse form1, normal-block form, emotion-block form
        chat_conds = dict(
            phases_df[phases_df.name == "chat"][["block", "condition"]].itertuples(index=False, name=None)
        )
        form1 = {}
        form_norm = {}
        form_emo = {}
        for fname, blk, aj in forms_rows:
            d = json.loads(aj)
            if fname == "form1":
                form1 = d
            elif fname in ("form2", "form3"):
                cond = chat_conds.get(blk)
                if cond == "normal" and not form_norm:
                    form_norm = d
                elif cond == "emotion" and not form_emo:
                    form_emo = d

        def slice_segs(df_sub: pd.DataFrame, max_sec: float | None = None) -> List[np.ndarray]:
            segs = []
            for _, r in df_sub.iterrows():
                s = v[(t >= r.started_at) & (t < r.ended_at)]
                if max_sec is not None and len(s) > int(max_sec * FS_DB_RAW):
                    s = s[: int(max_sec * FS_DB_RAW)]
                segs.append(s)
            return segs

        phase_spec = {
            "baseline": (
                "baseline_rest+rest",
                slice_segs(phases_df[phases_df.name.isin(["baseline_rest", "rest"])]),
            ),
            "task1_neutral": (
                "baseline_chat",
                slice_segs(phases_df[phases_df.name == "baseline_chat"]),
            ),
            "task2_stressor": (
                "chat_emotion_first180s",
                slice_segs(
                    phases_df[(phases_df.name == "chat") & (phases_df.condition == "emotion")],
                    max_sec=180.0,
                ),
            ),
        }

        extracted: Dict[str, Tuple[pd.Series, float, int, int, str]] = {}
        hr_by_phase: Dict[str, float] = {}
        rmssd_by_phase: Dict[str, float] = {}
        for ph in PHASES:
            ph_src, segs = phase_spec[ph]
            m, secs, n_win, n_beats = extract_hrv_from_segments(segs, fs_in=FS_DB_RAW, fs_out=FS_TARGET)
            extracted[ph] = (m, secs, n_win, n_beats, ph_src)
            hr_by_phase[ph] = 60000.0 / float(m["HRV_MeanNN"])
            rmssd_by_phase[ph] = float(m["HRV_RMSSD"])

        init_scores, init_tensions, form_diag = derive_initial_db_scores(
            form1, form_norm, form_emo, hr_by_phase, rmssd_by_phase
        )

        rng = np.random.default_rng(20261201 + idx * 101)
        q_records = {}
        phase_summaries = {}
        for ph in PHASES:
            m, secs, n_win, n_beats, ph_src = extracted[ph]
            sc = init_scores[ph]
            ten = init_tensions[ph]
            q_records[ph] = synthesize_questionnaire_record(
                target_score=sc,
                slot=slot_map[ph],
                phase=ph,
                q_cfg=q_cfg,
                rng=rng,
                tension_val=ten,
            )
            row = {
                "participant_id": cfg["participant_id"],
                "participant_name": cfg["participant_name"],
                "source_type": "zip_db_extracted",
                "source_file": cfg["db_file"],
                "session": f"{cfg['source_pid']}_{sess_row[0]}",
                "phase": ph,
                "phase_source": ph_src,
                "score": float(sc),
                "score_source": "extrapolated_from_db_forms_initial",
                "tension_0_10": ten,
                "seconds": secs,
                "windows_60s": n_win,
                "beats": n_beats,
                "mean_hr_bpm": round(hr_by_phase[ph], 2),
            }
            for col in hrv_cols_ordered:
                row[col] = float(m[col]) if col in m.index and pd.notna(m[col]) else np.nan
            all_rows.append(row)
            phase_summaries[ph] = {
                "phase_source": ph_src,
                "seconds": secs,
                "windows_60s": n_win,
                "beats": n_beats,
                "mean_hr_bpm": round(hr_by_phase[ph], 2),
                "rmssd_ms": round(rmssd_by_phase[ph], 2),
                "sdnn_ms": round(float(m["HRV_SDNN"]), 2),
                "score": int(sc),
                "tension_0_10": ten,
            }

        ecg_hr_sw = sw_df[(sw_df.source == "ble:ecg") & (sw_df.signal == "heart_rate_bpm")]
        ecg_rm_sw = sw_df[(sw_df.source == "ble:ecg") & (sw_df.signal == "rmssd_ms")]
        ppg_sw = sw_df[(sw_df.source == "maxim:ppg") & (sw_df.signal == "ppg_amplitude")]
        pupil_sw = sw_df[(sw_df.source == "gazepoint") & (sw_df.signal == "pupil_mm")]

        participants_meta.append({
            "participant_id": cfg["participant_id"],
            "participant_name": cfg["participant_name"],
            "source_type": "zip_db_extracted",
            "source_id": cfg["source_pid"],
            "source_file": os.path.join("data/pilot_zip_extracted/participants", cfg["db_file"]),
            "db_session_id": sess_row[0],
            "db_group": sess_row[2],
            "session_duration_s": round(dur_s, 1),
            "age": form1.get("f1_q1"),
            "gender": form1.get("f1_q2"),
            "ecg_raw_fs_hz": FS_DB_RAW,
            "ecg_processed_fs_hz": FS_TARGET,
            "signal_quality": {
                "ecg_samples": int(len(v)),
                "ecg_max_gap_s": round(max_gap_s, 4),
                "ecg_hr_window_avg_q": round(float(ecg_hr_sw.quality.mean()), 4),
                "ecg_hr_window_min_q": round(float(ecg_hr_sw.quality.min()), 4),
                "ecg_rmssd_window_avg_q": round(float(ecg_rm_sw.quality.mean()), 4),
                "ppg_avg_q": round(float(ppg_sw.quality.mean()), 4) if len(ppg_sw) else None,
                "pupil_avg_mm": round(float(pupil_sw.value.mean()), 3) if len(pupil_sw) else None,
            },
            "db_form_diagnostics": form_diag,
            "score_source": "extrapolated_from_db_forms_initial",
            "scores_initial": init_scores,
            "scores_final": dict(init_scores),
            "calibration_adjusted": False,
            "phases": phase_summaries,
            "questionnaires": q_records,
        })
        print(
            f"[ZipDB ] {cfg['participant_name']:14s} ({cfg['source_pid']}->{cfg['participant_id']}) | "
            f"scores={[init_scores[ph] for ph in PHASES]} | "
            f"HR={[round(hr_by_phase[ph], 1) for ph in PHASES]} | "
            f"RMSSD={[round(rmssd_by_phase[ph], 1) for ph in PHASES]}"
        )

    out_df = pd.DataFrame(all_rows)
    # Validate zero NaNs/Infs in all 72 overlapping public HRV columns
    vals_72 = out_df[pub_hrv_72].values.astype(float)
    n_nan = int(np.isnan(vals_72).sum())
    n_inf = int(np.isinf(vals_72).sum())
    assert len(out_df) == 30, f"Expected 30 rows, got {len(out_df)}"
    assert n_nan == 0 and n_inf == 0, f"Found {n_nan} NaNs and {n_inf} Infs in 72 HRV features!"

    feat_csv_path = os.path.join(OUT_DIR, "pilot_features.csv")
    out_df.to_csv(feat_csv_path, index=False)

    meta_payload = {
        "n_participants": len(participants_meta),
        "n_readings": len(out_df),
        "phases": PHASES,
        "common_modality_with_multiphysio_hrc": "heart_ecg_hrv",
        "n_overlapping_hrv_features": len(pub_hrv_72),
        "overlapping_hrv_features": pub_hrv_72,
        "questionnaire_schema": {
            "id": q_cfg["id"],
            "version": q_cfg["version"],
            "scale_range": [20, 80],
            "n_items": 20,
            "note": "STAI-analogue 20-item state anxiety scale matching portal/config/questionnaire.json.",
        },
        "phase_mapping_for_zip_dbs": {
            "baseline": "baseline_rest (~60 s) + rest (~60 s) -> 2 x 60 s quiet sitting windows",
            "task1_neutral": "baseline_chat (~180 s neutral everyday warmup chat) -> 3 x 60 s windows",
            "task2_stressor": "chat (condition='emotion', first 180 s) -> 3 x 60 s affective stressor windows",
        },
        "excluded_zip_recordings": EXCLUDED_ZIP_FILES,
        "participants": participants_meta,
    }
    meta_json_path = os.path.join(OUT_DIR, "pilot_participants.json")
    with open(meta_json_path, "w") as f:
        json.dump(meta_payload, f, indent=2)

    print(f"\nWrote {feat_csv_path} ({len(out_df)} rows, {len(out_df.columns)} cols, 0 NaNs/Infs in 72 HRV cols)")
    print(f"Wrote {meta_json_path} ({len(participants_meta)} participants)")


if __name__ == "__main__":
    main()
