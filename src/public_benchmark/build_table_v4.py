"""Build recording-level multimodal table for MultiPhysio-HRC (v4) strictly from public raw CSVs,
and verify exact numerical consistency with v3/table_v3.pkl.

Output:
  - table_v4.pkl
  - dataset_audit_v4.json
"""
import json
import os
import numpy as np
import pandas as pd
from common_v4 import HERE, KEY, SRC, get_modality_columns, load_labels, load_windows


def main():
    lab, ndup = load_labels()
    bio, pf = load_windows("bio_features_60s.csv", ("Window",))
    sp, sf = load_windows("speech_features.csv", ("SpokenSegment#", "Start_Timestamp", "End_Timestamp"))

    P = bio.groupby(KEY)[pf].mean().add_prefix("P__")
    P["n_windows"] = bio.groupby(KEY).size()

    S = sp.groupby(KEY)[sf].mean().add_prefix("S__")
    S["n_segments"] = sp.groupby(KEY).size()

    # Face AUs: Class encodes repetition (e.g. cobot-task-3, rest-1); stream chunks to compute exact mean & std
    acc = {}
    for ch in pd.read_csv(os.path.join(SRC, "aus_data.csv"), chunksize=250_000):
        m = ch.Class.str.extract(r"^(cobot-task|manual-task|rest)-(\d)$")
        ch["task"] = m[0].fillna(ch.Class)
        ch["rep"] = pd.to_numeric(m[1]).fillna(0).astype(int)
        au = [c for c in ch.columns if c not in ("ID", "Class", "Repetition", "task", "rep")]
        g = ch.groupby(KEY)
        for part, name in (
            (g[au].sum(min_count=1), "s1"),
            (ch[au].pow(2).groupby([ch.ID, ch.task, ch.rep]).sum(min_count=1), "s2"),
            (g[au].count(), "n"),
        ):
            part.index.names = KEY
            acc.setdefault(name, []).append(part)

    s1, s2, n = (pd.concat(acc[k]).groupby(level=[0, 1, 2]).sum() for k in ("s1", "s2", "n"))
    mean = s1 / n
    std = np.sqrt((s2 / n - mean ** 2).clip(lower=0))
    F = pd.concat([mean.add_prefix("F__mean_"), std.add_prefix("F__std_")], axis=1)
    F.columns = [c.replace(" ", "_") for c in F.columns]
    F["n_frames"] = n.iloc[:, 0]

    T = (
        lab.set_index(KEY)[["STAI", "NASA", "Valence", "Arousal", "Age", "Gender"]]
        .join(P, how="left")
        .join(S, how="left")
        .join(F, how="left")
        .reset_index()
    )
    T["complete"] = T.n_windows.notna() & T.n_segments.notna() & T.n_frames.notna()
    out_pkl = os.path.join(HERE, "table_v4.pkl")
    T.to_pickle(out_pkl)

    C = T[T.complete].sort_values(KEY).reset_index(drop=True)
    mods = get_modality_columns(T)
    bio_all = T[T.n_windows.notna()].sort_values(KEY).reset_index(drop=True)

    # Verify exact match with v3/table_v3.pkl (read-only audit check)
    v3_path = os.path.join(HERE, "..", "v3", "table_v3.pkl")
    v3_match = {}
    if os.path.exists(v3_path):
        v3 = pd.read_pickle(v3_path)
        a = C.set_index(KEY).sort_index()
        b = v3[v3.complete].set_index(KEY).sort_index()
        same_idx = bool(a.index.equals(b.index))
        common_cols = [c for c in a.columns if c in b.columns and c[:3] in ("S__", "F__", "P__")]
        A = a[common_cols].values.astype(float)
        B = b[common_cols].values.astype(float)
        diff = ~(np.isclose(A, B, rtol=1e-9, atol=1e-12) | (np.isnan(A) & np.isnan(B)))
        v3_match = {
            "same_complete_index": same_idx,
            "same_STAI": bool((a["STAI"].values == b["STAI"].values).all()),
            "feature_cells_compared": int(A.size),
            "feature_cells_differing": int(diff.sum()),
            "shared_feature_cols": len(common_cols),
        }

    # Physiology breakdown
    P_cols = mods["P"]
    H_cols = mods["H"]
    EDA_cols = [c for c in P_cols if c.startswith("P__EDA_")]
    EMG_cols = [c for c in P_cols if c.startswith("P__EMG_")]
    RSP_cols = [c for c in P_cols if c not in H_cols + EDA_cols + EMG_cols]

    audit = {
        "source_dir": SRC,
        "pilot_data_used": False,
        "labels_kept": int(len(lab)),
        "labels_duplicate_rows_dropped": int(ndup),
        "all_physiology_recordings": int(len(bio_all)),
        "all_physiology_participants": int(bio_all.ID.nunique()),
        "complete_multimodal_recordings": int(len(C)),
        "complete_multimodal_participants": int(C.ID.nunique()),
        "complete_participants_with_ge_3_recordings": int((C.groupby("ID").size() >= 3).sum()),
        "recordings_per_participant": {
            "min": int(C.groupby("ID").size().min()),
            "median": float(C.groupby("ID").size().median()),
            "max": int(C.groupby("ID").size().max()),
        },
        "stai_complete": {
            "mean": float(C.STAI.mean()),
            "sd": float(C.STAI.std(ddof=1)),
            "median": float(C.STAI.median()),
            "q25": float(C.STAI.quantile(0.25)),
            "q75": float(C.STAI.quantile(0.75)),
            "min": float(C.STAI.min()),
            "max": float(C.STAI.max()),
        },
        "stai_all_physiology": {
            "mean": float(bio_all.STAI.mean()),
            "sd": float(bio_all.STAI.std(ddof=1)),
            "median": float(bio_all.STAI.median()),
            "min": float(bio_all.STAI.min()),
            "max": float(bio_all.STAI.max()),
        },
        "feature_counts": {k: len(v) for k, v in mods.items()},
        "physiology_subgroups": {
            "HRV": len(H_cols),
            "EDA": len(EDA_cols),
            "EMG": len(EMG_cols),
            "RSP_RRV": len(RSP_cols),
        },
        "heart_hrv_columns_72": [c[3:] for c in H_cols],
        "tasks_complete": {str(k): int(v) for k, v in C.task.value_counts().items()},
        "v3_verification": v3_match,
    }
    with open(os.path.join(HERE, "dataset_audit_v4.json"), "w") as f:
        json.dump(audit, f, indent=2)

    print(
        f"Built table_v4.pkl: {len(C)} complete rows / {C.ID.nunique()} subjects | "
        f"{len(bio_all)} physio rows / {bio_all.ID.nunique()} subjects | "
        f"features S={len(mods['S'])}, F={len(mods['F'])}, P={len(mods['P'])} (H={len(mods['H'])})"
    )
    print("v3 verification:", v3_match)


if __name__ == "__main__":
    main()
