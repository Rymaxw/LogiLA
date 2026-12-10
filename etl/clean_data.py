"""Data cleaning and anomaly remediation module for LogiLA (WBS 1.3.2).

Handles:
1. Deterministic deduplication on trip_id.
2. GPS bounding-box filtering (Jabodetabek - West Java - Banten).
3. Removal of missing target rows and physically impossible durations/speeds.
4. Canonical string normalization for dirty weather labels.
5. Domain-grouped imputation of recoverable feature nulls with audit flags.

Can be imported by etl/run_etl.py or executed standalone via:
    .venv/bin/python -m etl.clean_data
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from etl.corridors import GPS_BOUNDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"
DEFAULT_CLEANED_ONLY_CSV = PROJECT_ROOT / "data" / "processed" / "logistics_cleaned_base.csv"

WEATHER_CANONICAL_MAP: Dict[str, str] = {
    "clear": "clear",
    "cloudy": "cloudy",
    "light_rain": "light_rain",
    "light rain": "light_rain",
    "light-rain": "light_rain",
    "moderate_rain": "moderate_rain",
    "moderate rain": "moderate_rain",
    "moderate-rain": "moderate_rain",
    "heavy_rain": "heavy_rain",
    "heavy rain": "heavy_rain",
    "heavy-rain": "heavy_rain",
    "storm": "storm",
}


def normalize_weather_labels(series: pd.Series) -> pd.Series:
    """Normalize inconsistent casing, spaces, and hyphens in weather_condition."""
    def _clean(val: object) -> object:
        if pd.isna(val):
            return np.nan
        key = str(val).strip().lower().replace("-", "_").replace(" ", "_")
        return WEATHER_CANONICAL_MAP.get(key, key)

    return series.map(_clean)


def clean_trips_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean raw trip logs and return (cleaned_df, audit_stats)."""
    raw_rows = int(len(raw_df))
    raw_missing_counts = {
        col: int(raw_df[col].isna().sum())
        for col in raw_df.columns
        if raw_df[col].isna().sum() > 0
    }
    raw_duplicate_ids = int(raw_df["trip_id"].duplicated().sum())

    df = raw_df.copy()

    # Deterministic ordering before deduplication so reruns are byte-identical
    df = df.sort_values(["trip_id", "departure_timestamp"], kind="mergesort").reset_index(drop=True)

    # 1. Deduplicate exact/retry trip_id records
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["trip_id"], keep="first").reset_index(drop=True)
    dropped_duplicates = int(before_dedup - len(df))

    # 2. Filter GPS coordinate drift outside Jabodetabek - West Java bounding box
    gps_valid = (
        df["origin_lat"].between(GPS_BOUNDS["lat_min"], GPS_BOUNDS["lat_max"])
        & df["origin_lon"].between(GPS_BOUNDS["lon_min"], GPS_BOUNDS["lon_max"])
        & df["dest_lat"].between(GPS_BOUNDS["lat_min"], GPS_BOUNDS["lat_max"])
        & df["dest_lon"].between(GPS_BOUNDS["lon_min"], GPS_BOUNDS["lon_max"])
    )
    dropped_gps_drift = int((~gps_valid).sum())
    df = df.loc[gps_valid].reset_index(drop=True)

    # 3. Drop missing target rows (never impute labels) and impossible duration/speed outliers
    target_present = df["actual_duration_min"].notna()
    dropped_missing_target = int((~target_present).sum())
    df = df.loc[target_present].reset_index(drop=True)

    implied_speed_kmh = df["distance_km"] / (df["actual_duration_min"] / 60.0)
    duration_valid = (
        df["actual_duration_min"].between(8.0, 540.0)
        & df["distance_km"].between(3.0, 220.0)
        & implied_speed_kmh.between(4.0, 110.0)
    )
    dropped_duration_anomalies = int((~duration_valid).sum())
    df = df.loc[duration_valid].reset_index(drop=True)

    # 4. Normalize dirty weather strings
    df["weather_condition"] = normalize_weather_labels(df["weather_condition"])

    # 5. Impute recoverable feature nulls with domain-grouped medians/modes + audit flags
    weather_missing_mask = df["weather_condition"].isna() | df["rain_mm_per_hr"].isna()
    imputed_weather = int(weather_missing_mask.sum())
    df["weather_was_imputed"] = weather_missing_mask.astype(int)
    df["weather_condition"] = df["weather_condition"].fillna("cloudy")
    weather_rain_medians = df.groupby("weather_condition")["rain_mm_per_hr"].transform("median")
    df["rain_mm_per_hr"] = df["rain_mm_per_hr"].fillna(weather_rain_medians).fillna(0.0).round(2)

    imputed_tonnage = int(df["cargo_tonnage"].isna().sum())
    df["tonnage_was_imputed"] = df["cargo_tonnage"].isna().astype(int)
    tonnage_medians = df.groupby("truck_type")["cargo_tonnage"].transform("median")
    df["cargo_tonnage"] = df["cargo_tonnage"].fillna(tonnage_medians).round(2)

    imputed_queue = int(df["warehouse_queue_min"].isna().sum())
    df["queue_was_imputed"] = df["warehouse_queue_min"].isna().astype(int)
    queue_medians = df.groupby("destination_hub")["warehouse_queue_min"].transform("median")
    df["warehouse_queue_min"] = df["warehouse_queue_min"].fillna(queue_medians).round(2)

    df["visibility_km"] = df["visibility_km"].fillna(df["visibility_km"].median()).round(2)
    df["temperature_c"] = df["temperature_c"].fillna(df["temperature_c"].median()).round(1)

    audit_stats: Dict[str, object] = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "raw_duplicate_trip_ids": raw_duplicate_ids,
        "raw_missing_counts": raw_missing_counts,
        "dropped_counts": {
            "duplicates": dropped_duplicates,
            "gps_drift_out_of_bounds": dropped_gps_drift,
            "missing_target_duration": dropped_missing_target,
            "impossible_duration_or_speed": dropped_duration_anomalies,
            "total_dropped": int(raw_rows - len(df)),
        },
        "imputed_counts": {
            "weather_and_rain": imputed_weather,
            "cargo_tonnage": imputed_tonnage,
            "warehouse_queue_min": imputed_queue,
        },
    }
    return df, audit_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone LogiLA data cleaning (WBS 1.3.2).")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_CSV, help="Raw CSV path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEANED_ONLY_CSV, help="Cleaned base CSV path.")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    cleaned_df, stats = clean_trips_df(raw_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(args.output, index=False)

    d = stats["dropped_counts"]
    print(
        f"Cleaning complete: {stats['raw_rows']:,} raw -> {stats['clean_rows']:,} clean "
        f"(dropped: {d['duplicates']} dup, {d['gps_drift_out_of_bounds']} gps, "
        f"{d['missing_target_duration']} null target, {d['impossible_duration_or_speed']} duration/speed) -> {args.output}"
    )


if __name__ == "__main__":
    main()
