"""Training, Spatial K-Fold CV, Optuna tuning, stress testing, and model export for LogiLA (WBS 1.4.2 - 1.4.7).

Key methodology safeguards:
1. Seals a 20% stratified hold-out test set BEFORE any cross-validation or hyperparameter tuning.
2. Uses 5-Fold Spatial GroupKFold (grouped by destination_hub, with destination_hub excluded from X)
   on the 80% development set so CV measures true spatial generalization to unseen destinations.
3. Applies physics-guided residual learning (predicting residual over linear distance/42 km/h + dock queue)
   so tree ensembles extrapolate gracefully across unseen distances.
4. Evaluates Static baseline, Linear Regression, Random Forest, XGBoost, LightGBM, and Optuna-tuned
   XGBoost/LightGBM, runs rush-hour/severe-weather robustness slices, generates report plots, and
   serializes the winning model bundle to ml/artifacts/model_eta.joblib.

Run:
    .venv/bin/python -m ml.train_evaluate
    .venv/bin/python -m ml.train_evaluate --trials 12   # faster quick run (~30-45s)
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from ml.features import (
    ALL_MODEL_FEATURES,
    ANCHOR_SPEED_KMH,
    TARGET_COLUMN,
    build_preprocessor,
    compute_physics_anchor,
    export_feature_schema,
)

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_eta.joblib"
SCHEMA_PATH = ARTIFACTS_DIR / "feature_schema.json"
SPLIT_MANIFEST_PATH = ARTIFACTS_DIR / "split_manifest.json"
METRICS_REPORT_PATH = ARTIFACTS_DIR / "metrics_report.json"
OPTUNA_TRIALS_CSV = ARTIFACTS_DIR / "optuna_trials.csv"

TARGET_MAE_THRESHOLD_MIN = 10.0


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    return {
        "mae_min": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse_min": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "median_ae_min": round(float(np.median(abs_err)), 3),
        "p90_ae_min": round(float(np.quantile(abs_err, 0.90)), 3),
    }


def _evaluate_spatial_cv(
    estimator_factory,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    anchor_dev: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    scale_numeric: bool = False,
) -> Dict[str, Any]:
    """Run 5-Fold Spatial GroupKFold CV predicting physics-guided residuals."""
    fold_maes: List[float] = []
    fold_rmses: List[float] = []
    y_res_dev = y_dev - anchor_dev

    for tr_idx, val_idx in folds:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale_numeric)),
                ("model", estimator_factory()),
            ]
        )
        pipe.fit(X_dev.iloc[tr_idx], y_res_dev[tr_idx])
        pred_res = pipe.predict(X_dev.iloc[val_idx])
        pred_dur = np.clip(pred_res + anchor_dev[val_idx], 8.0, 600.0)
        fold_maes.append(float(mean_absolute_error(y_dev[val_idx], pred_dur)))
        fold_rmses.append(float(root_mean_squared_error(y_dev[val_idx], pred_dur)))

    return {
        "spatial_cv_mae_mean": round(float(np.mean(fold_maes)), 3),
        "spatial_cv_mae_std": round(float(np.std(fold_maes)), 3),
        "spatial_cv_rmse_mean": round(float(np.mean(fold_rmses)), 3),
        "fold_maes": [round(m, 3) for m in fold_maes],
    }


def _fit_and_predict_holdout(
    estimator,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    anchor_dev: np.ndarray,
    X_test: pd.DataFrame,
    anchor_test: np.ndarray,
    scale_numeric: bool = False,
) -> Tuple[Pipeline, np.ndarray]:
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
    pipe.fit(X_dev, y_dev - anchor_dev)
    pred_test = np.clip(pipe.predict(X_test) + anchor_test, 8.0, 600.0)
    return pipe, pred_test


def _tune_lgbm_optuna(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    anchor_dev: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    n_trials: int,
    seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    prep = build_preprocessor(scale_numeric=False)
    X_mat = prep.fit_transform(X_dev)
    y_res = y_dev - anchor_dev

    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 96),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 70),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": -1,
        }
        maes = []
        for tr_idx, val_idx in folds:
            model = LGBMRegressor(**params)
            model.fit(X_mat[tr_idx], y_res[tr_idx])
            pred = np.clip(model.predict(X_mat[val_idx]) + anchor_dev[val_idx], 8.0, 600.0)
            maes.append(float(mean_absolute_error(y_dev[val_idx], pred)))
        score = float(np.mean(maes))
        trial_records.append(
            {
                "model_family": "LightGBM",
                "trial_number": trial.number,
                "spatial_cv_mae_min": round(score, 4),
                **{k: v for k, v in params.items() if k not in ("random_state", "n_jobs", "verbosity")},
            }
        )
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    best_params.update({"random_state": seed, "n_jobs": -1, "verbosity": -1})
    return best_params, trial_records


def _tune_xgb_optuna(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    anchor_dev: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    n_trials: int,
    seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    prep = build_preprocessor(scale_numeric=False)
    X_mat = prep.fit_transform(X_dev)
    y_res = y_dev - anchor_dev

    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 480),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.14, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 20),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": -1,
            "verbosity": 0,
        }
        maes = []
        for tr_idx, val_idx in folds:
            model = XGBRegressor(**params)
            model.fit(X_mat[tr_idx], y_res[tr_idx])
            pred = np.clip(model.predict(X_mat[val_idx]) + anchor_dev[val_idx], 8.0, 600.0)
            maes.append(float(mean_absolute_error(y_dev[val_idx], pred)))
        score = float(np.mean(maes))
        trial_records.append(
            {
                "model_family": "XGBoost",
                "trial_number": trial.number,
                "spatial_cv_mae_min": round(score, 4),
                **{k: v for k, v in params.items() if k not in ("tree_method", "random_state", "n_jobs", "verbosity")},
            }
        )
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed + 1))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    best_params.update({"tree_method": "hist", "random_state": seed, "n_jobs": -1, "verbosity": 0})
    return best_params, trial_records


def _compute_robustness_slices(
    df_test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    slices: Dict[str, pd.Series] = {
        "normal_clear_offpeak": (df_test["weather_condition"].isin(["clear", "cloudy"])) & (df_test["is_rush_hour"] == 0),
        "rush_hour_weekday": df_test["is_rush_hour"] == 1,
        "heavy_rain_or_storm": df_test["rain_mm_per_hr"] >= 15.0,
        "extreme_rush_and_heavy_rain": (df_test["is_rush_hour"] == 1) & (df_test["rain_mm_per_hr"] >= 15.0),
        "heavy_load_uphill": (df_test["load_ratio"] >= 0.85) & (df_test["elevation_grade"] >= 0.35),
    }

    condition_results: Dict[str, Any] = {}
    for name, mask in slices.items():
        idx = mask.to_numpy()
        n = int(idx.sum())
        if n > 0:
            m = _regression_metrics(y_true[idx], y_pred[idx])
            m["sample_size"] = n
            condition_results[name] = m
        else:
            condition_results[name] = {"sample_size": 0}

    corridor_results: Dict[str, Any] = {}
    for cg, grp in df_test.groupby("corridor_group"):
        idx = (df_test["corridor_group"] == cg).to_numpy()
        m = _regression_metrics(y_true[idx], y_pred[idx])
        m["sample_size"] = int(idx.sum())
        corridor_results[str(cg)] = m

    return {
        "operational_slices": condition_results,
        "per_corridor": corridor_results,
    }


def _generate_evaluation_plots(
    model_results: Dict[str, Any],
    best_model_name: str,
    best_pipeline: Pipeline,
    y_test: np.ndarray,
    y_pred_best: np.ndarray,
    robustness: Dict[str, Any],
) -> List[str]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)
    saved: List[str] = []

    # 1. Model Comparison Bar Chart (Hold-out MAE vs Target < 10 min)
    names = list(model_results.keys())
    maes = [model_results[k]["holdout"]["mae_min"] for k in names]
    colors = ["#c0392b" if m >= TARGET_MAE_THRESHOLD_MIN else "#1e8449" for m in maes]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.barh(names, maes, color=colors)
    ax.axvline(TARGET_MAE_THRESHOLD_MIN, color="#111111", linestyle="--", linewidth=1.8, label="Target MAE < 10.0 menit")
    for bar, val in zip(bars, maes):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f} min", va="center", fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Hold-out Mean Absolute Error (menit)")
    ax.set_title("Perbandingan Performa Model Prediksi ETA (Hold-out Test Set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p1 = PLOTS_DIR / "model_comparison_mae.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1.relative_to(PROJECT_ROOT)))

    # 2. Actual vs Predicted Scatter
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.scatter(y_test, y_pred_best, alpha=0.28, s=14, color="#1f4e79", edgecolors="none")
    lim_max = float(max(y_test.max(), y_pred_best.max())) + 10
    ax.plot([0, lim_max], [0, lim_max], "r--", linewidth=1.6, label="Prediksi Sempurna (y = x)")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Durasi Aktual (menit)")
    ax.set_ylabel("Durasi Prediksi Model (menit)")
    ax.set_title(f"Actual vs Predicted ETA — {best_model_name}")
    ax.legend()
    fig.tight_layout()
    p2 = PLOTS_DIR / "actual_vs_predicted.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2.relative_to(PROJECT_ROOT)))

    # 3. Residual Distribution
    residuals = y_test - y_pred_best
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.histplot(residuals, bins=50, kde=True, color="#2e86ab", ax=ax)
    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.4)
    ax.axvline(-10.0, color="#c0392b", linestyle=":", linewidth=1.4, label="Batas ±10 menit")
    ax.axvline(10.0, color="#c0392b", linestyle=":", linewidth=1.4)
    ax.set_title(f"Distribusi Residual (Actual - Predicted) — {best_model_name}")
    ax.set_xlabel("Residual (menit)")
    ax.set_ylabel("Frekuensi")
    ax.legend()
    fig.tight_layout()
    p3 = PLOTS_DIR / "residual_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3.relative_to(PROJECT_ROOT)))

    # 4. Feature Importance (Top 15)
    prep = best_pipeline.named_steps["prep"]
    model = best_pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        feat_names = list(prep.get_feature_names_out())
        importances = np.asarray(model.feature_importances_, dtype=float)
        imp_df = (
            pd.DataFrame({"feature": feat_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        fig, ax = plt.subplots(figsize=(9.5, 6.0))
        sns.barplot(data=imp_df, x="importance", y="feature", color="#2471a3", ax=ax)
        ax.set_title(f"Top 15 Feature Importance — {best_model_name}")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Fitur")
        fig.tight_layout()
        p4 = PLOTS_DIR / "feature_importance.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(str(p4.relative_to(PROJECT_ROOT)))

    # 5. Robustness Stress-Test Slices
    op_slices = robustness["operational_slices"]
    slice_labels = [f"{k} (n={v['sample_size']})" for k, v in op_slices.items() if v["sample_size"] > 0]
    slice_maes = [v["mae_min"] for v in op_slices.values() if v["sample_size"] > 0]
    slice_colors = ["#1e8449" if m < TARGET_MAE_THRESHOLD_MIN else "#d68910" for m in slice_maes]

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    bars = ax.barh(slice_labels, slice_maes, color=slice_colors)
    ax.axvline(TARGET_MAE_THRESHOLD_MIN, color="#111111", linestyle="--", label="Target Global < 10.0 menit")
    for bar, val in zip(bars, slice_maes):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f} min", va="center", fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Slice MAE (menit)")
    ax.set_title(f"Uji Robustness (Stress Test Kondisi Operasional) — {best_model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p5 = PLOTS_DIR / "robustness_slices.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5.relative_to(PROJECT_ROOT)))

    return saved


def train_and_evaluate(n_trials: int = 20, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(f"Clean dataset not found: {CLEAN_CSV}. Run etl.run_etl first.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    print(f"[1/6] Loaded clean dataset: {len(df):,} rows x {len(df.columns)} cols")

    # Sealed 80/20 stratified hold-out split BEFORE any CV or tuning
    dev_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=seed,
        stratify=df["destination_hub"],
    )
    df_dev = df.iloc[dev_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    X_dev = df_dev[ALL_MODEL_FEATURES]
    y_dev = df_dev[TARGET_COLUMN].to_numpy(dtype=float)
    anchor_dev = compute_physics_anchor(df_dev)

    X_test = df_test[ALL_MODEL_FEATURES]
    y_test = df_test[TARGET_COLUMN].to_numpy(dtype=float)
    anchor_test = compute_physics_anchor(df_test)

    # 5-Fold Spatial GroupKFold grouped by destination_hub (unseen hubs per fold)
    gkf = GroupKFold(n_splits=5)
    groups = df_dev["destination_hub"].to_numpy()
    folds = list(gkf.split(X_dev, y_dev, groups=groups))

    fold_manifest = []
    for fold_id, (tr_i, va_i) in enumerate(folds):
        tr_hubs = sorted(df_dev.iloc[tr_i]["destination_hub"].unique().tolist())
        va_hubs = sorted(df_dev.iloc[va_i]["destination_hub"].unique().tolist())
        overlap = sorted(set(tr_hubs) & set(va_hubs))
        assert len(overlap) == 0, f"Spatial leakage detected in fold {fold_id}: {overlap}"
        fold_manifest.append(
            {
                "fold": fold_id,
                "train_rows": int(len(tr_i)),
                "val_rows": int(len(va_i)),
                "val_hubs": va_hubs,
                "hub_overlap_count": 0,
            }
        )

    split_manifest = {
        "seed": seed,
        "total_rows": int(len(df)),
        "dev_rows": int(len(df_dev)),
        "holdout_rows": int(len(df_test)),
        "holdout_trip_ids": df_test["trip_id"].tolist(),
        "cv_scheme": "GroupKFold(n_splits=5, group=destination_hub)",
        "destination_hub_excluded_from_features": "destination_hub" not in ALL_MODEL_FEATURES,
        "folds": fold_manifest,
    }
    SPLIT_MANIFEST_PATH.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    print(f"[2/6] Sealed 80/20 hold-out ({len(df_dev):,} dev / {len(df_test):,} test) + 5-Fold Spatial GroupKFold verified (0 hub overlap)")

    model_results: Dict[str, Any] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}
    holdout_preds: Dict[str, np.ndarray] = {}

    # 0. Legacy Static Rule Baseline
    static_pred_test = df_test["static_eta_min"].to_numpy(dtype=float)
    model_results["Static_Rule_Baseline"] = {
        "spatial_cv": {
            "spatial_cv_mae_mean": round(float(mean_absolute_error(y_dev, df_dev["static_eta_min"])), 3),
            "spatial_cv_mae_std": 0.0,
            "spatial_cv_rmse_mean": round(float(root_mean_squared_error(y_dev, df_dev["static_eta_min"])), 3),
        },
        "holdout": _regression_metrics(y_test, static_pred_test),
    }

    # 1. Baseline: Linear Regression
    print("[3/6] Training baseline models (Linear Regression & Random Forest)...")
    lr_cv = _evaluate_spatial_cv(lambda: LinearRegression(), X_dev, y_dev, anchor_dev, folds, scale_numeric=True)
    lr_pipe, lr_pred = _fit_and_predict_holdout(LinearRegression(), X_dev, y_dev, anchor_dev, X_test, anchor_test, scale_numeric=True)
    model_results["LinearRegression"] = {"spatial_cv": lr_cv, "holdout": _regression_metrics(y_test, lr_pred)}
    fitted_pipelines["LinearRegression"] = lr_pipe
    holdout_preds["LinearRegression"] = lr_pred

    # 2. Baseline: Random Forest
    rf_factory = lambda: RandomForestRegressor(n_estimators=160, max_depth=16, min_samples_leaf=4, random_state=seed, n_jobs=-1)
    rf_cv = _evaluate_spatial_cv(rf_factory, X_dev, y_dev, anchor_dev, folds, scale_numeric=False)
    rf_pipe, rf_pred = _fit_and_predict_holdout(rf_factory(), X_dev, y_dev, anchor_dev, X_test, anchor_test, scale_numeric=False)
    model_results["RandomForest"] = {"spatial_cv": rf_cv, "holdout": _regression_metrics(y_test, rf_pred)}
    fitted_pipelines["RandomForest"] = rf_pipe
    holdout_preds["RandomForest"] = rf_pred
    print(f"      LR hold-out MAE={model_results['LinearRegression']['holdout']['mae_min']:.2f} min | RF hold-out MAE={model_results['RandomForest']['holdout']['mae_min']:.2f} min")

    # 3. Default Ensemble Candidates: XGBoost & LightGBM
    print("[4/6] Training default XGBoost & LightGBM ensembles...")
    xgb_def_factory = lambda: XGBRegressor(
        n_estimators=250, learning_rate=0.06, max_depth=6, subsample=0.85, colsample_bytree=0.85,
        tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0,
    )
    xgb_def_cv = _evaluate_spatial_cv(xgb_def_factory, X_dev, y_dev, anchor_dev, folds)
    xgb_def_pipe, xgb_def_pred = _fit_and_predict_holdout(xgb_def_factory(), X_dev, y_dev, anchor_dev, X_test, anchor_test)
    model_results["XGBoost_Default"] = {"spatial_cv": xgb_def_cv, "holdout": _regression_metrics(y_test, xgb_def_pred)}
    fitted_pipelines["XGBoost_Default"] = xgb_def_pipe
    holdout_preds["XGBoost_Default"] = xgb_def_pred

    lgb_def_factory = lambda: LGBMRegressor(
        n_estimators=250, learning_rate=0.06, num_leaves=40, subsample=0.85, colsample_bytree=0.85,
        random_state=seed, n_jobs=-1, verbosity=-1,
    )
    lgb_def_cv = _evaluate_spatial_cv(lgb_def_factory, X_dev, y_dev, anchor_dev, folds)
    lgb_def_pipe, lgb_def_pred = _fit_and_predict_holdout(lgb_def_factory(), X_dev, y_dev, anchor_dev, X_test, anchor_test)
    model_results["LightGBM_Default"] = {"spatial_cv": lgb_def_cv, "holdout": _regression_metrics(y_test, lgb_def_pred)}
    fitted_pipelines["LightGBM_Default"] = lgb_def_pipe
    holdout_preds["LightGBM_Default"] = lgb_def_pred
    print(f"      XGB default MAE={model_results['XGBoost_Default']['holdout']['mae_min']:.2f} min | LGBM default MAE={model_results['LightGBM_Default']['holdout']['mae_min']:.2f} min")

    # 4. Optuna Hyperparameter Tuning on Spatial 5-Fold CV (WBS 1.4.5)
    print(f"[5/6] Running Optuna tuning ({n_trials} trials LightGBM + {n_trials} trials XGBoost on 5-Fold Spatial CV)...")
    t_opt = time.perf_counter()
    best_lgb_params, lgb_trials = _tune_lgbm_optuna(X_dev, y_dev, anchor_dev, folds, n_trials=n_trials, seed=seed)
    best_xgb_params, xgb_trials = _tune_xgb_optuna(X_dev, y_dev, anchor_dev, folds, n_trials=n_trials, seed=seed)

    pd.DataFrame(lgb_trials + xgb_trials).to_csv(OPTUNA_TRIALS_CSV, index=False)

    lgb_opt_cv = _evaluate_spatial_cv(lambda: LGBMRegressor(**best_lgb_params), X_dev, y_dev, anchor_dev, folds)
    lgb_opt_pipe, lgb_opt_pred = _fit_and_predict_holdout(LGBMRegressor(**best_lgb_params), X_dev, y_dev, anchor_dev, X_test, anchor_test)
    model_results["LightGBM_Optuna"] = {
        "spatial_cv": lgb_opt_cv,
        "holdout": _regression_metrics(y_test, lgb_opt_pred),
        "best_params": {k: v for k, v in best_lgb_params.items() if k not in ("random_state", "n_jobs", "verbosity")},
    }
    fitted_pipelines["LightGBM_Optuna"] = lgb_opt_pipe
    holdout_preds["LightGBM_Optuna"] = lgb_opt_pred

    xgb_opt_cv = _evaluate_spatial_cv(lambda: XGBRegressor(**best_xgb_params), X_dev, y_dev, anchor_dev, folds)
    xgb_opt_pipe, xgb_opt_pred = _fit_and_predict_holdout(XGBRegressor(**best_xgb_params), X_dev, y_dev, anchor_dev, X_test, anchor_test)
    model_results["XGBoost_Optuna"] = {
        "spatial_cv": xgb_opt_cv,
        "holdout": _regression_metrics(y_test, xgb_opt_pred),
        "best_params": {k: v for k, v in best_xgb_params.items() if k not in ("tree_method", "random_state", "n_jobs", "verbosity")},
    }
    fitted_pipelines["XGBoost_Optuna"] = xgb_opt_pipe
    holdout_preds["XGBoost_Optuna"] = xgb_opt_pred
    print(f"      Optuna finished in {time.perf_counter() - t_opt:.1f}s | XGB_Optuna MAE={model_results['XGBoost_Optuna']['holdout']['mae_min']:.2f} | LGBM_Optuna MAE={model_results['LightGBM_Optuna']['holdout']['mae_min']:.2f}")

    # Select winning model strictly by lowest Spatial CV MAE (never selecting on hold-out test!)
    candidate_names = [k for k in fitted_pipelines.keys()]
    best_model_name = min(candidate_names, key=lambda k: model_results[k]["spatial_cv"]["spatial_cv_mae_mean"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_pred_test = holdout_preds[best_model_name]
    best_holdout_metrics = model_results[best_model_name]["holdout"]
    residual_std = float(np.std(y_test - best_pred_test))

    # 5. Robustness Stress Testing & Evaluation Plots (WBS 1.4.6 & 1.4.7)
    print(f"[6/6] Running robustness stress test, generating plots, and exporting {best_model_name}...")
    robustness = _compute_robustness_slices(df_test, y_test, best_pred_test)
    plot_paths = _generate_evaluation_plots(model_results, best_model_name, best_pipeline, y_test, best_pred_test, robustness)

    schema = export_feature_schema()
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    bundle = {
        "model_name": best_model_name,
        "model_version": f"{best_model_name.lower()}_v1",
        "pipeline": best_pipeline,
        "feature_columns": ALL_MODEL_FEATURES,
        "anchor_speed_kmh": ANCHOR_SPEED_KMH,
        "residual_std_min": round(residual_std, 3),
        "holdout_metrics": best_holdout_metrics,
        "spatial_cv_mae_mean": model_results[best_model_name]["spatial_cv"]["spatial_cv_mae_mean"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    report = {
        "trained_at_utc": bundle["trained_at_utc"],
        "elapsed_seconds": elapsed_sec,
        "optuna_trials_per_family": n_trials,
        "target_mae_threshold_min": TARGET_MAE_THRESHOLD_MIN,
        "selection_criterion": "lowest_spatial_cv_mae_mean_on_dev_set",
        "winning_model": best_model_name,
        "winning_model_version": bundle["model_version"],
        "winning_holdout_metrics": best_holdout_metrics,
        "winning_spatial_cv": model_results[best_model_name]["spatial_cv"],
        "target_mae_passed": bool(best_holdout_metrics["mae_min"] < TARGET_MAE_THRESHOLD_MIN),
        "mae_improvement_vs_static_pct": round(
            (1.0 - best_holdout_metrics["mae_min"] / model_results["Static_Rule_Baseline"]["holdout"]["mae_min"]) * 100.0,
            2,
        ),
        "model_comparison": model_results,
        "robustness": robustness,
        "artifacts": {
            "model_bundle": str(MODEL_BUNDLE_PATH.relative_to(PROJECT_ROOT)),
            "feature_schema": str(SCHEMA_PATH.relative_to(PROJECT_ROOT)),
            "split_manifest": str(SPLIT_MANIFEST_PATH.relative_to(PROJECT_ROOT)),
            "optuna_trials_csv": str(OPTUNA_TRIALS_CSV.relative_to(PROJECT_ROOT)),
            "plots": plot_paths,
        },
    }
    METRICS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ LOGILA ML EVALUATION SUMMARY ================")
    for name, res in model_results.items():
        marker = " <-- SELECTED" if name == best_model_name else ""
        print(
            f"  {name:<22} | Spatial CV MAE: {res['spatial_cv']['spatial_cv_mae_mean']:6.2f} min "
            f"| Hold-out MAE: {res['holdout']['mae_min']:6.2f} min | RMSE: {res['holdout']['rmse_min']:6.2f} | R2: {res['holdout']['r2']:.4f}{marker}"
        )
    print(f"--------------------------------------------------------------")
    print(
        f"  Target MAE < {TARGET_MAE_THRESHOLD_MIN} min: {'PASS' if report['target_mae_passed'] else 'FAIL'} "
        f"| Reduction vs Static Rule: {report['mae_improvement_vs_static_pct']}% | Total Time: {elapsed_sec}s"
    )
    print("==============================================================\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate LogiLA ETA regression models (WBS 1.4).")
    parser.add_argument("--trials", type=int, default=20, help="Optuna trials per ensemble family (XGBoost & LightGBM).")
    parser.add_argument("--seed", type=int, default=20261210, help="Random seed.")
    args = parser.parse_args()
    train_and_evaluate(n_trials=args.trials, seed=args.seed)


if __name__ == "__main__":
    main()
