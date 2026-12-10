"""Repeatable ETL pipeline and SQLite staging loader for LogiLA (WBS 1.3.3 - 1.3.7).

Orchestrates:
1. Extract raw trip logs from data/raw/logistics_raw_trips.csv.
2. Clean anomalies & impute recoverable nulls via etl.clean_data.clean_trips_df (WBS 1.3.2).
3. Engineer spatial-temporal, weather, load, and static-baseline features (WBS 1.3.5 - 1.3.6).
4. Persist clean CSV, Parquet, quality-profile JSON, and SQLite staging tables (WBS 1.3.7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from etl.clean_data import clean_trips_df
from etl.corridors import (
    HUB_BY_ID,
    STATIC_BASELINE_SPEED_KMH,
    WEATHER_SEVERITY_MAP,
    all_hubs_records,
    haversine_km,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "logistics_clean_trips.csv"
CLEAN_PARQUET = PROCESSED_DIR / "logistics_clean_trips.parquet"
STAGING_DB = PROCESSED_DIR / "logila_staging.db"
QUALITY_PROFILE_JSON = PROCESSED_DIR / "etl_quality_profile.json"


def _content_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build spatial-temporal, weather-interaction, and baseline ETA features."""
    df = df.copy()

    ts = pd.to_datetime(df["departure_timestamp"])
    df["departure_hour"] = ts.dt.hour.astype(int)
    df["departure_minute"] = ts.dt.minute.astype(int)
    df["day_of_week"] = ts.dt.day_of_week.astype(int)
    df["month"] = ts.dt.month.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_rush_hour"] = (
        (df["is_weekend"] == 0)
        & (df["departure_hour"].between(7, 9) | df["departure_hour"].between(16, 19))
    ).astype(int)
    df["is_wet_season"] = df["month"].isin([10, 11, 12, 1, 2, 3, 4]).astype(int)

    # Cyclical time encodings for smooth boundary representation
    hour_float = df["departure_hour"] + df["departure_minute"] / 60.0
    df["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0).round(5)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0).round(5)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0).round(5)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0).round(5)

    # Geospatial straight-line distance & circuity ratio
    df["haversine_km"] = [
        round(haversine_km(o_lat, o_lon, d_lat, d_lon), 2)
        for o_lat, o_lon, d_lat, d_lon in zip(
            df["origin_lat"], df["origin_lon"], df["dest_lat"], df["dest_lon"]
        )
    ]
    df["route_circuity"] = (df["distance_km"] / df["haversine_km"].clip(lower=1.0)).round(3)

    # Domain corridor attributes
    df["elevation_grade"] = df["destination_hub"].map(lambda h: HUB_BY_ID[h].elevation_grade).astype(float)
    df["congestion_sensitivity"] = df["destination_hub"].map(lambda h: HUB_BY_ID[h].congestion_sensitivity).astype(float)

    # Cargo load ratio & weather interaction features
    df["load_ratio"] = (df["cargo_tonnage"] / df["truck_capacity_ton"]).clip(0.05, 1.15).round(4)
    df["weather_severity"] = df["weather_condition"].map(WEATHER_SEVERITY_MAP).astype(int)
    df["rain_x_rush"] = (df["rain_mm_per_hr"] * df["is_rush_hour"]).round(3)
    df["load_x_grade"] = (df["load_ratio"] * df["elevation_grade"]).round(4)

    # Legacy static baseline ETA (distance / 36.0 km/h * 60)
    df["static_eta_min"] = ((df["distance_km"] / STATIC_BASELINE_SPEED_KMH) * 60.0).round(2)
    df["static_abs_error_min"] = (df["actual_duration_min"] - df["static_eta_min"]).abs().round(2)

    return df.sort_values("trip_id", kind="mergesort").reset_index(drop=True)


def run_etl(raw_path: Path = RAW_CSV) -> Dict[str, object]:
    """Execute full deterministic ETL and load SQLite staging database."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(raw_path)

    # Clean via dedicated WBS 1.3.2 module
    cleaned_df, audit = clean_trips_df(raw_df)

    # Engineer spatial-temporal & weather features
    df = engineer_features(cleaned_df)

    # Persist CSV & Parquet
    df.to_csv(CLEAN_CSV, index=False)
    df.to_parquet(CLEAN_PARQUET, index=False)
    clean_csv_sha256 = _content_sha256(CLEAN_CSV)

    raw_rows = int(audit["raw_rows"])
    clean_rows = int(len(df))
    retention_pct = round((clean_rows / raw_rows) * 100.0, 2)
    static_mae = float(df["static_abs_error_min"].mean())
    dropped = audit["dropped_counts"]

    # Load SQLite staging database
    hubs_df = pd.DataFrame(all_hubs_records())
    with sqlite3.connect(STAGING_DB) as conn:
        hubs_df.to_sql("hubs", conn, if_exists="replace", index=False)
        raw_df.to_sql("raw_trips", conn, if_exists="replace", index=False)
        df.to_sql("clean_trips", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_clean_trip_id ON clean_trips(trip_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_clean_corridor ON clean_trips(corridor_group)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_clean_dest ON clean_trips(destination_hub)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS etl_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                executed_at_utc TEXT NOT NULL,
                raw_rows INTEGER NOT NULL,
                clean_rows INTEGER NOT NULL,
                dropped_duplicates INTEGER NOT NULL,
                dropped_gps_drift INTEGER NOT NULL,
                dropped_missing_target INTEGER NOT NULL,
                dropped_duration_anomalies INTEGER NOT NULL,
                clean_csv_sha256 TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO etl_runs (
                executed_at_utc, raw_rows, clean_rows, dropped_duplicates,
                dropped_gps_drift, dropped_missing_target, dropped_duration_anomalies,
                clean_csv_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                raw_rows,
                clean_rows,
                int(dropped["duplicates"]),
                int(dropped["gps_drift_out_of_bounds"]),
                int(dropped["missing_target_duration"]),
                int(dropped["impossible_duration_or_speed"]),
                clean_csv_sha256,
            ),
        )
        conn.commit()

    profile: Dict[str, object] = {
        "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "clean_csv": str(CLEAN_CSV.relative_to(PROJECT_ROOT)),
        "clean_parquet": str(CLEAN_PARQUET.relative_to(PROJECT_ROOT)),
        "staging_db": str(STAGING_DB.relative_to(PROJECT_ROOT)),
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "retention_pct": retention_pct,
        "raw_duplicate_trip_ids": audit["raw_duplicate_trip_ids"],
        "dropped_counts": dropped,
        "imputed_counts": audit["imputed_counts"],
        "raw_missing_counts": audit["raw_missing_counts"],
        "clean_columns": list(df.columns),
        "clean_column_count": int(len(df.columns)),
        "corridor_counts": {k: int(v) for k, v in df["corridor_group"].value_counts().sort_index().items()},
        "destination_hub_count": int(df["destination_hub"].nunique()),
        "static_baseline_speed_kmh": STATIC_BASELINE_SPEED_KMH,
        "static_baseline_mae_min": round(static_mae, 2),
        "duration_summary_min": {
            "min": round(float(df["actual_duration_min"].min()), 2),
            "median": round(float(df["actual_duration_min"].median()), 2),
            "mean": round(float(df["actual_duration_min"].mean()), 2),
            "p95": round(float(df["actual_duration_min"].quantile(0.95)), 2),
            "max": round(float(df["actual_duration_min"].max()), 2),
        },
        "clean_csv_sha256": clean_csv_sha256,
    }

    QUALITY_PROFILE_JSON.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LogiLA repeatable ETL pipeline.")
    parser.add_argument("--raw", type=Path, default=RAW_CSV, help="Path to raw trip CSV.")
    args = parser.parse_args()

    profile = run_etl(raw_path=args.raw)
    print(
        f"ETL complete: {profile['raw_rows']:,} raw -> {profile['clean_rows']:,} clean "
        f"({profile['retention_pct']}% retained) | Static baseline MAE = {profile['static_baseline_mae_min']} min"
    )


if __name__ == "__main__":
    main()
