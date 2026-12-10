"""Independent verification checks for LogiLA Phase 2 acceptance gates (GATES_PHASE2.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.features import ALL_MODEL_FEATURES, TARGET_COLUMN, compute_physics_anchor


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_eda() -> None:
    summary_path = PROJECT_ROOT / "ml" / "artifacts" / "eda_summary.json"
    if not summary_path.exists():
        _fail(f"Missing EDA summary: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("rows_analyzed", 0) < 10000:
        _fail(f"EDA analyzed fewer than 10,000 rows: {summary.get('rows_analyzed')}")

    required_plots = [
        "ml/artifacts/plots/eda_duration_distribution.png",
        "ml/artifacts/plots/eda_corridor_boxplot.png",
        "ml/artifacts/plots/eda_rush_rain_heatmap.png",
        "ml/artifacts/plots/eda_correlation_matrix.png",
    ]
    for rel in required_plots:
        p = PROJECT_ROOT / rel
        if not p.exists() or p.stat().st_size < 10000:
            _fail(f"Missing or empty EDA chart: {rel}")

    print(f"eda_rows={summary['rows_analyzed']} plots={len(required_plots)}")
    print("GATE_EDA_VERIFIED")


def check_cv() -> None:
    manifest_path = PROJECT_ROOT / "ml" / "artifacts" / "split_manifest.json"
    if not manifest_path.exists():
        _fail(f"Missing split manifest: {manifest_path}")

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not m.get("destination_hub_excluded_from_features"):
        _fail("destination_hub must be excluded from model features to prevent spatial leakage")

    folds = m.get("folds", [])
    if len(folds) != 5:
        _fail(f"Expected 5 spatial folds, got {len(folds)}")

    for f in folds:
        if f.get("hub_overlap_count", 1) != 0:
            _fail(f"Spatial leakage in fold {f.get('fold')}")
        if not f.get("val_hubs"):
            _fail(f"Fold {f.get('fold')} has no validation hubs")

    if m.get("dev_rows", 0) + m.get("holdout_rows", 0) != m.get("total_rows", -1):
        _fail("dev_rows + holdout_rows does not equal total_rows")
    if len(set(m.get("holdout_trip_ids", []))) != m.get("holdout_rows", -1):
        _fail("Hold-out trip IDs are missing or duplicated")

    print(f"dev_rows={m['dev_rows']} holdout_rows={m['holdout_rows']} spatial_folds=5 hub_overlap=0")
    print("GATE_CV_VERIFIED")


def check_models() -> None:
    report_path = PROJECT_ROOT / "ml" / "artifacts" / "metrics_report.json"
    trials_path = PROJECT_ROOT / "ml" / "artifacts" / "optuna_trials.csv"
    for p in (report_path, trials_path):
        if not p.exists():
            _fail(f"Missing artifact: {p}")

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    comp = rep.get("model_comparison", {})
    required_models = [
        "Static_Rule_Baseline",
        "LinearRegression",
        "RandomForest",
        "XGBoost_Default",
        "LightGBM_Default",
        "XGBoost_Optuna",
        "LightGBM_Optuna",
    ]
    missing = [k for k in required_models if k not in comp]
    if missing:
        _fail(f"Missing evaluated models: {missing}")

    trials_df = pd.read_csv(trials_path)
    if len(trials_df) < 20:
        _fail(f"Too few Optuna trials logged: {len(trials_df)}")

    win_name = rep.get("winning_model")
    win_mae = float(rep["winning_holdout_metrics"]["mae_min"])
    if win_mae >= 10.0:
        _fail(f"Winning model {win_name} hold-out MAE {win_mae:.3f} >= 10.0 min target")
    if win_mae < 2.0:
        _fail(f"Winning model MAE {win_mae:.3f} is unrealistically low (< 2.0 min — check for data leakage)")

    print(f"winner={win_name} holdout_mae={win_mae:.3f} optuna_trials={len(trials_df)}")
    print("GATE_MODELS_VERIFIED")


def check_robustness() -> None:
    report_path = PROJECT_ROOT / "ml" / "artifacts" / "metrics_report.json"
    if not report_path.exists():
        _fail(f"Missing metrics report: {report_path}")

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    rob = rep.get("robustness", {})
    op = rob.get("operational_slices", {})
    corr = rob.get("per_corridor", {})

    for slice_key in ("normal_clear_offpeak", "rush_hour_weekday", "heavy_rain_or_storm", "extreme_rush_and_heavy_rain"):
        if slice_key not in op or op[slice_key].get("sample_size", 0) <= 0:
            _fail(f"Missing or empty robustness slice: {slice_key}")

    if len(corr) < 5:
        _fail(f"Expected 5 corridor robustness breakdowns, got {len(corr)}")

    required_plots = [
        "ml/artifacts/plots/model_comparison_mae.png",
        "ml/artifacts/plots/actual_vs_predicted.png",
        "ml/artifacts/plots/residual_distribution.png",
        "ml/artifacts/plots/feature_importance.png",
        "ml/artifacts/plots/robustness_slices.png",
    ]
    for rel in required_plots:
        p = PROJECT_ROOT / rel
        if not p.exists() or p.stat().st_size < 10000:
            _fail(f"Missing or empty evaluation chart: {rel}")

    ext_mae = op["extreme_rush_and_heavy_rain"]["mae_min"]
    ext_n = op["extreme_rush_and_heavy_rain"]["sample_size"]
    print(f"slices={len(op)} corridors={len(corr)} extreme_slice_mae={ext_mae} (n={ext_n}) plots={len(required_plots)}")
    print("GATE_ROBUSTNESS_VERIFIED")


def check_artifact() -> None:
    bundle_path = PROJECT_ROOT / "ml" / "artifacts" / "model_eta.joblib"
    schema_path = PROJECT_ROOT / "ml" / "artifacts" / "feature_schema.json"
    manifest_path = PROJECT_ROOT / "ml" / "artifacts" / "split_manifest.json"
    report_path = PROJECT_ROOT / "ml" / "artifacts" / "metrics_report.json"
    clean_csv = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"

    for p in (bundle_path, schema_path, manifest_path, report_path, clean_csv):
        if not p.exists():
            _fail(f"Missing file: {p}")

    bundle = joblib.load(bundle_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if bundle.get("feature_columns") != schema.get("all_model_features"):
        _fail("Model bundle feature_columns do not match feature_schema.json")
    if bundle.get("feature_columns") != ALL_MODEL_FEATURES:
        _fail("Model bundle feature_columns do not match ml.features.ALL_MODEL_FEATURES")

    df = pd.read_csv(clean_csv)
    holdout_ids = set(manifest["holdout_trip_ids"])
    df_test = df[df["trip_id"].isin(holdout_ids)].reset_index(drop=True)
    if len(df_test) != manifest["holdout_rows"]:
        _fail(f"Hold-out reconstruction size mismatch: {len(df_test)} vs {manifest['holdout_rows']}")

    pipe = bundle["pipeline"]
    anchor_test = compute_physics_anchor(df_test)
    pred_test = np.clip(pipe.predict(df_test[ALL_MODEL_FEATURES]) + anchor_test, 8.0, 600.0)
    recomputed_mae = float(mean_absolute_error(df_test[TARGET_COLUMN].to_numpy(dtype=float), pred_test))
    reported_mae = float(report["winning_holdout_metrics"]["mae_min"])

    if abs(recomputed_mae - reported_mae) > 0.01:
        _fail(f"Recomputed MAE ({recomputed_mae:.3f}) disagrees with metrics_report.json ({reported_mae:.3f})")
    if recomputed_mae >= 10.0:
        _fail(f"Recomputed hold-out MAE ({recomputed_mae:.3f}) >= 10.0 min target")

    print(f"bundle_model={bundle['model_name']} recomputed_mae={recomputed_mae:.3f} features={len(ALL_MODEL_FEATURES)}")
    print("GATE_ARTIFACT_VERIFIED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LogiLA Phase 2 acceptance gates.")
    parser.add_argument("--gate", required=True, choices=["eda", "cv", "models", "robustness", "artifact"])
    args = parser.parse_args()

    dispatch = {
        "eda": check_eda,
        "cv": check_cv,
        "models": check_models,
        "robustness": check_robustness,
        "artifact": check_artifact,
    }
    dispatch[args.gate]()


if __name__ == "__main__":
    main()
