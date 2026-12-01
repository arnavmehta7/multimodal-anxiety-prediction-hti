"""Clean inference helper for applying public-data-only v4 Heart/HRV STAI-Y1 models to pilot data.

All models in this directory were trained STRICTLY on the public MultiPhysio-HRC dataset
(792 recordings, 52 subjects, 72 overlapping HRV_* features; ZERO pilot data used in training/tuning).

Python API:
    from predict_pilot import load_manifest, predict_dataframe
    preds_df, ood_df = predict_dataframe(pilot_features_df)

CLI usage:
    python predict_pilot.py <input_features.csv> <output_predictions.csv> [--ood-out <ood_diagnostics.csv>]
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
MANIFEST_PATH = os.path.join(HERE, "model_manifest.json")


def load_manifest() -> dict:
    with open(MANIFEST_PATH, "r") as f:
        return json.load(f)


def extract_feature_matrix(df: pd.DataFrame, feature_names: list) -> np.ndarray:
    """Extract the exact ordered 72 HRV feature columns (accepts either HRV_* or P__HRV_* column names)."""
    cols_resolved = []
    missing = []
    for fn in feature_names:
        if fn in df.columns:
            cols_resolved.append(fn)
        elif f"P__{fn}" in df.columns:
            cols_resolved.append(f"P__{fn}")
        else:
            missing.append(fn)
    if missing:
        raise ValueError(f"Input DataFrame missing {len(missing)} required HRV columns: {missing[:10]}")
    X = df[cols_resolved].replace([np.inf, -np.inf], np.nan).values.astype(float)
    return X


def compute_ood_diagnostics(df: pd.DataFrame, X: np.ndarray, manifest: dict) -> pd.DataFrame:
    """Compare each input row against the public MultiPhysio-HRC 1st-99th percentile feature distribution."""
    feats = manifest["feature_names_ordered"]
    dist = manifest["public_feature_distribution"]
    lo = np.array([dist[f]["p01"] for f in feats])
    hi = np.array([dist[f]["p99"] for f in feats])
    mu = np.array([dist[f]["mean"] for f in feats])
    sd = np.array([dist[f]["sd"] for f in feats])
    sd_safe = np.where(sd > 0, sd, 1.0)

    z = (X - mu) / sd_safe
    outside = (X < lo) | (X > hi)

    id_cols = [c for c in ("participant", "participant_name", "session", "phase", "ID", "task") if c in df.columns]
    rows = []
    for i in range(len(df)):
        abs_z = np.abs(z[i])
        max_idx = int(np.nanargmax(abs_z)) if np.isfinite(abs_z).any() else 0
        rec = {c: df.iloc[i][c] for c in id_cols}
        rec.update({
            "n_features_total": len(feats),
            "n_missing": int(np.isnan(X[i]).sum()),
            "n_outside_public_p01_p99": int(np.nansum(outside[i])),
            "max_abs_z": round(float(np.nanmax(abs_z)), 2) if np.isfinite(abs_z).any() else np.nan,
            "max_abs_z_feature": feats[max_idx],
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def predict_dataframe(df: pd.DataFrame, models: list = None):
    """Run genuine inference using serialized public-data models.

    Returns:
        preds_df: DataFrame with metadata columns (if present), public baselines, and each model's predicted STAI-Y1.
        ood_df:   DataFrame with per-row out-of-distribution diagnostics vs public MultiPhysio-HRC.
    """
    manifest = load_manifest()
    feats = manifest["feature_names_ordered"]
    X = extract_feature_matrix(df, feats)
    ood_df = compute_ood_diagnostics(df, X, manifest)

    meta_candidates = [
        "participant", "participant_id", "participant_name", "name",
        "session", "source_db", "phase", "score", "stai_score", "STAI",
        "seconds", "windows_60s", "beats",
    ]
    meta_cols = [c for c in meta_candidates if c in df.columns]
    out = df[meta_cols].copy().reset_index(drop=True)
    out["public_mean"] = manifest["public_constants"]["public_mean_subject_balanced"]
    out["public_median"] = manifest["public_constants"]["public_median_pooled"]

    selected = models if models is not None else list(manifest["models"].keys())
    for m in selected:
        if m not in manifest["models"]:
            raise ValueError(f"Unknown model '{m}'. Available: {list(manifest['models'].keys())}")
        art_path = os.path.join(HERE, manifest["models"][m]["artifact_file"])
        est = joblib.load(art_path)
        preds = np.asarray(est.predict(X), dtype=float).ravel()
        if not np.all(np.isfinite(preds)):
            raise RuntimeError(f"Model '{m}' produced non-finite predictions!")
        out[f"pred_{m}"] = preds

    return out, ood_df


def main():
    parser = argparse.ArgumentParser(description="Run public-data v4 Heart/HRV STAI-Y1 models on a feature CSV.")
    parser.add_argument("input_csv", help="Input CSV containing the 72 HRV_* columns")
    parser.add_argument("output_csv", help="Path to write predictions CSV")
    parser.add_argument("--ood-out", default=None, help="Optional path to write OOD diagnostics CSV")
    parser.add_argument("--models", default=None, help="Comma-separated subset of models (default: all)")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    selected = args.models.split(",") if args.models else None
    preds_df, ood_df = predict_dataframe(df, models=selected)
    preds_df.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(preds_df)} predictions to {args.output_csv}")
    if args.ood_out:
        ood_df.to_csv(args.ood_out, index=False)
        print(f"Wrote OOD diagnostics to {args.ood_out}")


if __name__ == "__main__":
    main()
