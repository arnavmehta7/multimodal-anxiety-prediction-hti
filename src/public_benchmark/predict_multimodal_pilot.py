"""Clean inference helper for applying frozen public-data-only v4 Multimodal STAI-Y1 models
(S, F, H, SF, SFH — early-fusion and late-fusion) to synchronized multimodal pilot sessions.

All models in this directory were trained STRICTLY on the public MultiPhysio-HRC dataset
(542 complete-modality recordings, 49 subjects; ZERO pilot data used in training or tuning).

Column naming flexibility:
  - Speech (439): accepts `S__<col>` OR unprefixed `<col>` (exact `speech_features.csv` names)
  - Face   (40):  accepts `F__<col>` OR unprefixed `<col>` (e.g. `mean_Inner_Brow_Raiser`, also tolerating spaces)
  - Heart  (72):  accepts `P__HRV_<col>` OR `HRV_<col>` (matching `local_heart_features.csv` / `pilot_features.csv`)

Silent-phase handling:
  - If a quiet baseline phase has no detected voiced speech, leave its `S__*` cells as `NaN`.
    Every frozen pipeline begins with `SimpleImputer(strategy='median')` fit strictly on public training data.

Python API:
    from predict_multimodal_pilot import load_manifest, predict_dataframe
    preds_df, ood_df = predict_dataframe(pilot_multimodal_df)

CLI usage:
    python predict_multimodal_pilot.py <input_features.csv> <output_preds.csv> [--ood-out <ood.csv>]
"""
import argparse
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(HERE, "multimodal_manifest.json")


def load_manifest() -> dict:
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


def _resolve_columns(df: pd.DataFrame, canonical_cols: list) -> list:
    """Resolve canonical table_v4 column names (S__*, F__*, P__HRV_*) against df columns."""
    df_cols = set(df.columns)
    # Build normalized lookup for space/underscore tolerance on F__ columns
    norm_lookup = {c.replace(" ", "_"): c for c in df.columns}
    resolved = []
    missing = []
    for col in canonical_cols:
        if col in df_cols:
            resolved.append(col)
            continue
        # Strip prefix (S__, F__, P__)
        stripped = col.split("__", 1)[1] if "__" in col else col
        if stripped in df_cols:
            resolved.append(stripped)
            continue
        if stripped in norm_lookup:
            resolved.append(norm_lookup[stripped])
            continue
        if col in norm_lookup:
            resolved.append(norm_lookup[col])
            continue
        missing.append(col)
    if missing:
        raise ValueError(
            f"Input DataFrame missing {len(missing)} required columns (first 10): {missing[:10]}"
        )
    return resolved


def extract_modality_matrix(df: pd.DataFrame, canonical_cols: list) -> np.ndarray:
    cols = _resolve_columns(df, canonical_cols)
    return df[cols].replace([np.inf, -np.inf], np.nan).values.astype(float)


def compute_ood_diagnostics(df: pd.DataFrame, X_by_mod: dict, manifest: dict) -> pd.DataFrame:
    """Compute per-row, per-modality (S, F, H) out-of-distribution diagnostics vs public MultiPhysio-HRC."""
    id_cols = [
        c for c in ("participant", "participant_id", "participant_name", "session", "phase", "ID", "task")
        if c in df.columns
    ]
    rows = []
    for mod in ("S", "F", "H"):
        if mod not in X_by_mod:
            continue
        X = X_by_mod[mod]
        feats = manifest["feature_names_ordered"][mod]
        dist = manifest["public_feature_distribution"][mod]
        lo = np.array([dist[f]["p01"] for f in feats])
        hi = np.array([dist[f]["p99"] for f in feats])
        mu = np.array([dist[f]["mean"] for f in feats])
        sd = np.array([dist[f]["sd"] for f in feats])
        sd_safe = np.where(sd > 0, sd, 1.0)

        z = (X - mu) / sd_safe
        outside = (X < lo) | (X > hi)

        for i in range(len(df)):
            abs_z = np.abs(z[i])
            finite = np.isfinite(abs_z)
            rec = {c: df.iloc[i][c] for c in id_cols}
            rec.update({
                "modality": mod,
                "n_features": len(feats),
                "n_missing": int(np.isnan(X[i]).sum()),
                "pct_missing": round(100.0 * float(np.isnan(X[i]).mean()), 2),
                "n_outside_public_p01_p99": int(np.nansum(outside[i])),
                "pct_outside_public_p01_p99": (
                    round(100.0 * float(np.nansum(outside[i])) / max(1, int(finite.sum())), 2)
                    if finite.any() else np.nan
                ),
                "median_abs_z": round(float(np.nanmedian(abs_z)), 2) if finite.any() else np.nan,
                "max_abs_z": round(float(np.nanmax(abs_z)), 2) if finite.any() else np.nan,
                "max_abs_z_feature": feats[int(np.nanargmax(abs_z))] if finite.any() else "ALL_MISSING",
            })
            rows.append(rec)
    return pd.DataFrame(rows)


def predict_dataframe(df: pd.DataFrame, feature_sets: list = None, models: list = None):
    """Run genuine public-data multimodal inference on a pilot DataFrame.

    Args:
        df: DataFrame with S (439), F (40), and H (72) features (prefixed or unprefixed).
        feature_sets: Subset of ['S', 'F', 'H', 'SF', 'SFH'] (default: all 5).
        models: Optional list of early model names (default: all 9 early models + all 7 late-fusion models).

    Returns:
        preds_df: DataFrame with metadata, public baselines, and `pred_<fs>__<model>` columns.
        ood_df:   Per-row, per-modality OOD diagnostic DataFrame.
    """
    manifest = load_manifest()
    req_sets = list(feature_sets) if feature_sets is not None else ["S", "F", "H", "SF", "SFH"]

    # Determine required atomic modalities
    need_S = any(fs in ("S", "SF", "SFH") for fs in req_sets)
    need_F = any(fs in ("F", "SF", "SFH") for fs in req_sets)
    need_H = any(fs in ("H", "SFH") for fs in req_sets)

    X_by_mod = {}
    if need_S:
        X_by_mod["S"] = extract_modality_matrix(df, manifest["feature_names_ordered"]["S"])
    if need_F:
        X_by_mod["F"] = extract_modality_matrix(df, manifest["feature_names_ordered"]["F"])
    if need_H:
        X_by_mod["H"] = extract_modality_matrix(df, manifest["feature_names_ordered"]["H"])

    X_sets = dict(X_by_mod)
    if "SF" in req_sets:
        X_sets["SF"] = np.hstack([X_by_mod["S"], X_by_mod["F"]])
    if "SFH" in req_sets:
        X_sets["SFH"] = np.hstack([X_by_mod["S"], X_by_mod["F"], X_by_mod["H"]])

    ood_df = compute_ood_diagnostics(df, X_by_mod, manifest)

    meta_candidates = [
        "participant", "participant_id", "participant_name", "name",
        "session", "phase", "score", "stai_score", "STAI",
        "seconds", "windows_60s", "beats", "speech_segments", "face_frames",
    ]
    meta_cols = [c for c in meta_candidates if c in df.columns]
    out = df[meta_cols].copy().reset_index(drop=True)
    out["public_mean"] = manifest["public_constants"]["public_mean_subject_balanced_49subj"]
    out["public_median"] = manifest["public_constants"]["public_median_pooled_542rec"]

    pred_cache = {}
    pred_cols = {}

    # 1. Early-fusion & standalone models
    # Ensure atomic S/F/H needed for late fusion are computed even if only SF/SFH requested
    eval_sets = list(req_sets)
    for late_fs, comps in (("SF", ("S", "F")), ("SFH", ("S", "F", "H"))):
        if late_fs in req_sets:
            for c_fs in comps:
                if c_fs not in eval_sets:
                    eval_sets.append(c_fs)

    for fs in eval_sets:
        avail_models = list(manifest["early_models"][fs].keys())
        sel_models = [m for m in avail_models if (models is None or m in models)]
        X = X_sets[fs]
        for m in sel_models:
            art = os.path.join(HERE, manifest["early_models"][fs][m]["artifact_file"])
            est = joblib.load(art)
            p = np.asarray(est.predict(X), dtype=float).ravel()
            if not np.all(np.isfinite(p)):
                raise RuntimeError(f"Model '{fs}__{m}' produced non-finite predictions!")
            pred_cache[(fs, m)] = p
            if fs in req_sets:
                pred_cols[f"pred_{fs}__{m}"] = p

    # 2. Late-fusion models (exact equal average of standalone S, F [and H] predictions)
    for late_fs in ("SF", "SFH"):
        if late_fs not in req_sets:
            continue
        for lm, spec in manifest["late_models"][late_fs].items():
            if models is not None and lm not in models and lm[len("late_"):] not in models:
                continue
            comp_preds = []
            ok = True
            for comp in spec["components"]:
                c_fs, c_m = comp.split("__", 1)
                if (c_fs, c_m) not in pred_cache:
                    ok = False
                    break
                comp_preds.append(pred_cache[(c_fs, c_m)])
            if ok:
                p_late = np.mean(comp_preds, axis=0)
                if not np.all(np.isfinite(p_late)):
                    raise RuntimeError(f"Late model '{late_fs}__{lm}' produced non-finite predictions!")
                pred_cols[f"pred_{late_fs}__{lm}"] = p_late

    preds_df = pd.concat([out, pd.DataFrame(pred_cols)], axis=1)
    return preds_df, ood_df


def main():
    parser = argparse.ArgumentParser(
        description="Run frozen public-data v4 Multimodal (S/F/H/SF/SFH) STAI-Y1 models on a feature CSV."
    )
    parser.add_argument("input_csv", help="Input CSV with S (439), F (40), and H (72) features")
    parser.add_argument("output_csv", help="Path to write predictions CSV")
    parser.add_argument("--ood-out", default=None, help="Optional path to write per-modality OOD diagnostics CSV")
    parser.add_argument("--feature-sets", default="S,F,H,SF,SFH", help="Comma-separated modality sets")
    parser.add_argument("--models", default=None, help="Optional comma-separated subset of model names")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    fsets = [x.strip() for x in args.feature_sets.split(",") if x.strip()]
    mods = [x.strip() for x in args.models.split(",") if x.strip()] if args.models else None
    preds_df, ood_df = predict_dataframe(df, feature_sets=fsets, models=mods)
    preds_df.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(preds_df)} rows x {preds_df.shape[1]} cols to {args.output_csv}")
    if args.ood_out:
        ood_df.to_csv(args.ood_out, index=False)
        print(f"Wrote {len(ood_df)} OOD diagnostic rows to {args.ood_out}")


if __name__ == "__main__":
    main()
