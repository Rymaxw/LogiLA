"""Multivariate Exploratory Data Analysis (EDA) for LogiLA (WBS 1.4.1).

Generates summary statistics and report-ready diagnostic charts strictly on the
cleaned development dataset (never peeking at hold-out test labels for modeling decisions):
1. eda_duration_distribution.png — Actual ETA distribution vs static baseline error.
2. eda_corridor_boxplot.png — Duration & speed distribution across 5 spatial corridors.
3. eda_rush_rain_heatmap.png — Non-linear interaction heatmap (departure hour x weather).
4. eda_correlation_matrix.png — Multivariate correlation matrix of key numeric drivers.

Run:
    .venv/bin/python -m ml.eda
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
EDA_SUMMARY_JSON = ARTIFACTS_DIR / "eda_summary.json"

WEATHER_ORDER = ["clear", "cloudy", "light_rain", "moderate_rain", "heavy_rain", "storm"]


def run_eda(clean_path: Path = CLEAN_CSV) -> Dict[str, object]:
    if not clean_path.exists():
        raise FileNotFoundError(f"Clean dataset not found: {clean_path}. Run etl.run_etl first.")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clean_path)

    sns.set_theme(style="whitegrid", font_scale=1.0)

    # 1. Distribution of actual duration & static baseline absolute error
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["actual_duration_min"], bins=45, kde=True, color="#1f4e79", ax=axes[0])
    axes[0].axvline(df["actual_duration_min"].median(), color="#d9534f", linestyle="--", label=f"Median: {df['actual_duration_min'].median():.1f} min")
    axes[0].set_title("Distribusi Durasi Perjalanan Aktual (Clean Dataset)")
    axes[0].set_xlabel("Actual Duration (menit)")
    axes[0].set_ylabel("Jumlah Perjalanan")
    axes[0].legend()

    sns.histplot(df["static_abs_error_min"], bins=45, kde=True, color="#c0392b", ax=axes[1])
    static_mae = float(df["static_abs_error_min"].mean())
    axes[1].axvline(static_mae, color="#111111", linestyle="--", label=f"Static MAE: {static_mae:.2f} min")
    axes[1].axvline(10.0, color="#27ae60", linestyle=":", linewidth=2, label="Target ML MAE (< 10 min)")
    axes[1].set_title("Galat Absolut Metode Statis Lama (36 km/jam)")
    axes[1].set_xlabel("|Actual - Static ETA| (menit)")
    axes[1].set_ylabel("Jumlah Perjalanan")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_duration_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Duration & realized speed by spatial corridor
    df["realized_speed_kmh"] = df["distance_km"] / (df["actual_duration_min"] / 60.0)
    corridor_order = (
        df.groupby("corridor_group")["actual_duration_min"].median().sort_values().index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.boxplot(data=df, y="corridor_group", x="actual_duration_min", order=corridor_order, color="#2e86ab", ax=axes[0])
    axes[0].set_title("Durasi Aktual per Koridor Spasial")
    axes[0].set_xlabel("Actual Duration (menit)")
    axes[0].set_ylabel("Corridor Group")

    sns.boxplot(data=df, y="corridor_group", x="realized_speed_kmh", order=corridor_order, color="#f18f01", ax=axes[1])
    axes[1].set_title("Kecepatan Efektif per Koridor Spasial")
    axes[1].set_xlabel("Realized Speed (km/jam)")
    axes[1].set_ylabel("")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_corridor_boxplot.png", dpi=150)
    plt.close(fig)

    # 3. Non-linear interaction heatmap: Departure Hour x Weather -> Mean Delay over Static ETA
    df["delay_over_static_min"] = df["actual_duration_min"] - df["static_eta_min"]
    pivot = (
        df.pivot_table(
            index="weather_condition",
            columns="departure_hour",
            values="delay_over_static_min",
            aggfunc="mean",
        )
        .reindex(WEATHER_ORDER)
    )

    fig, ax = plt.subplots(figsize=(14, 5.2))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Mean Delay vs Static ETA (menit)"})
    ax.set_title("Interaksi Non-Linear Jam Keberangkatan × Cuaca terhadap Keterlambatan (Menit)")
    ax.set_xlabel("Jam Keberangkatan (WIB)")
    ax.set_ylabel("Kondisi Cuaca")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_rush_rain_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Multivariate correlation matrix
    corr_cols = [
        "actual_duration_min",
        "distance_km",
        "warehouse_queue_min",
        "rain_mm_per_hr",
        "weather_severity",
        "is_rush_hour",
        "rain_x_rush",
        "load_ratio",
        "elevation_grade",
        "load_x_grade",
        "congestion_sensitivity",
        "visibility_km",
    ]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax, annot_kws={"size": 8.5})
    ax.set_title("Matriks Korelasi Multivariat Fitur Utama vs Durasi Aktual")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_correlation_matrix.png", dpi=150)
    plt.close(fig)

    # Summary JSON for reports & gate verification
    corridor_stats = {}
    for cg, grp in df.groupby("corridor_group"):
        corridor_stats[str(cg)] = {
            "count": int(len(grp)),
            "mean_distance_km": round(float(grp["distance_km"].mean()), 2),
            "median_duration_min": round(float(grp["actual_duration_min"].median()), 2),
            "mean_duration_min": round(float(grp["actual_duration_min"].mean()), 2),
            "static_mae_min": round(float(grp["static_abs_error_min"].mean()), 2),
        }

    weather_stats = {}
    for wc in WEATHER_ORDER:
        sub = df[df["weather_condition"] == wc]
        weather_stats[wc] = {
            "count": int(len(sub)),
            "mean_duration_min": round(float(sub["actual_duration_min"].mean()), 2),
            "mean_delay_vs_static_min": round(float(sub["delay_over_static_min"].mean()), 2),
        }

    top_corr = (
        corr["actual_duration_min"]
        .drop("actual_duration_min")
        .abs()
        .sort_values(ascending=False)
    )

    summary: Dict[str, object] = {
        "rows_analyzed": int(len(df)),
        "static_baseline_mae_min": round(static_mae, 2),
        "rush_hour_mean_duration_min": round(float(df.loc[df["is_rush_hour"] == 1, "actual_duration_min"].mean()), 2),
        "off_peak_mean_duration_min": round(float(df.loc[df["is_rush_hour"] == 0, "actual_duration_min"].mean()), 2),
        "top_correlations_with_duration": {
            k: round(float(corr.loc[k, "actual_duration_min"]), 4) for k in top_corr.index
        },
        "corridor_summary": corridor_stats,
        "weather_summary": weather_stats,
        "plots_generated": [
            "ml/artifacts/plots/eda_duration_distribution.png",
            "ml/artifacts/plots/eda_corridor_boxplot.png",
            "ml/artifacts/plots/eda_rush_rain_heatmap.png",
            "ml/artifacts/plots/eda_correlation_matrix.png",
        ],
    }

    EDA_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"EDA complete on {len(df):,} rows -> saved 4 plots and {EDA_SUMMARY_JSON}")
    return summary


if __name__ == "__main__":
    run_eda()
