"""Shared loader and constants for MultiPhysio-HRC v4 pipeline (STRICTLY PUBLIC DATA ONLY).

Dataset: MultiPhysio-HRC (Bussolan et al., 2025, arXiv:2510.00703v1 / Robotics 14(12):184;
Zenodo record 18668043, features.zip).

Key convention verified directly from raw CSVs:
  labels.csv   single tasks: Repetition 1      | cobot/manual-task: 1..5 | rest: 1 (day 1), 2 (day 2)
  bio/speech   single tasks: Repetition 0      | cobot/manual-task: 1..5 | rest: 0 (2 min, day 1), 1 (5 min, day 2), 2 (2 min, day 2)
  face         Class carries repetition suffix: cobot-task-1..5, manual-task-1..5, rest, rest-1, rest-2

CRITICAL INVARIANT: This module NEVER reads any pilot data (portal/data/sessions or pilot_zip_extracted).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(REPO_ROOT, "data", "MultiPhysio-HRC", "features")
KEY = ["ID", "task", "rep"]
REPEATED = {"cobot-task", "manual-task"}
TASK_NAME_MAP = {
    "n-back": "n-back",
    "mat": "mat",
    "hanoi": "hanoi",
    "vr-job simulator": "vr-job-sim",
}


def load_labels(rest2_to: int = 1):
    """Load public MultiPhysio-HRC labels, harmonizing keys and dropping ambiguous duplicate keys."""
    lab = pd.read_csv(os.path.join(SRC, "labels.csv"))
    lab["task"] = lab.Class.str.lower().replace(TASK_NAME_MAP)
    rep = lab.Repetition.copy()
    single = ~lab.task.isin(REPEATED) & (lab.task != "rest")
    rep[single] = 0
    rep[(lab.task == "rest") & (lab.Repetition == 1)] = 0
    rep[(lab.task == "rest") & (lab.Repetition == 2)] = rest2_to
    lab["rep"] = rep
    dup = lab.duplicated(KEY, keep=False)
    return lab[~dup].reset_index(drop=True), int(dup.sum())


def load_windows(name: str = "bio_features_60s.csv", drop=("Window",)):
    """Load window/segment-level public features, dropping short false-start repetitions on single tasks."""
    df = pd.read_csv(os.path.join(SRC, name)).replace([np.inf, -np.inf], np.nan)
    df["task"] = df.Class
    df["rep"] = df.Repetition
    single = ~df.task.isin(REPEATED) & (df.task != "rest")
    # For single-task recordings with two repetition codes, keep the longer repetition (other is a false start)
    cnt = df[single].groupby(["ID", "task", "rep"]).size().rename("n").reset_index()
    keep = cnt.sort_values("n").groupby(["ID", "task"]).tail(1)[["ID", "task", "rep"]].assign(_k=1)
    df = df.merge(keep, on=["ID", "task", "rep"], how="left")
    df = df[~single | (df._k == 1)].drop(columns="_k")
    df.loc[~df.task.isin(REPEATED) & (df.task != "rest"), "rep"] = 0
    meta = {"ID", "Class", "Repetition", "task", "rep", "Phrase", *drop}
    feats = [
        c for c in df.columns
        if c not in meta and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()
    ]
    return df.reset_index(drop=True), feats


def get_modality_columns(df: pd.DataFrame) -> dict:
    """Return ordered feature column lists for each modality and cardiac-only HRV subset."""
    S = [c for c in df.columns if c.startswith("S__") and c != "S__Phrase"]
    F = [c for c in df.columns if c.startswith("F__")]
    P = [c for c in df.columns if c.startswith("P__")]
    H = [c for c in P if c.startswith("P__HRV_")]
    return {
        "S": S,
        "F": F,
        "P": P,
        "H": H,
        "SF": S + F,
        "SFH": S + F + H,
        "SFP": S + F + P,
    }
