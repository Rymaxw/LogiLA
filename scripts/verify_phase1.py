"""Independent verification checks for LogiLA Phase 1 acceptance gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_env() -> None:
    if sys.version_info[:2] != (3, 12):
        _fail(f"Expected Python 3.12, got {sys.version}")
    required = [
        "pandas",
        "numpy",
        "pyarrow",
        "sklearn",
        "xgboost",
        "lightgbm",
        "optuna",
        "joblib",
        "matplotlib",
        "seaborn",
        "fastapi",
        "uvicorn",
        "pydantic",
        "httpx",
    ]
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError as exc:
            _fail(f"Missing package {pkg}: {exc}")
    print("GATE_ENV_VERIFIED")


def check_raw() -> None:
    import pandas as pd
    from etl.corridors import DESTINATION_HUBS, GPS_BOUNDS

    raw_path = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"
    if not raw_path.exists():
        _fail(f"Missing raw dataset: {raw_path}")

    df = pd.read_csv(raw_path)
    if len(df) < 14000:
        _fail(f"Raw dataset too small: {len(df)} rows (< 14,000)")

    expected_hubs = {h.hub_id for h in DESTINATION_HUBS}
    actual_hubs = set(df["destination_hub"].dropna().unique())
    if not expected_hubs.issubset(actual_hubs):
        _fail(f"Missing hubs in raw data: {expected_hubs - actual_hubs}")

    dup_count = int(df["trip_id"].duplicated().sum())
    if dup_count < 100:
        _fail(f"Expected realistic duplicate rows (>=100), got {dup_count}")

    total_nulls = int(df.isna().sum().sum())
    if total_nulls < 500:
        _fail(f"Expected realistic missing values (>=500 cells), got {total_nulls}")

    gps_oob = int(
        (
            ~df["dest_lat"].between(GPS_BOUNDS["lat_min"], GPS_BOUNDS["lat_max"])
            | ~df["dest_lon"].between(GPS_BOUNDS["lon_min"], GPS_BOUNDS["lon_max"])
        ).sum()
    )
    if gps_oob < 100:
        _fail(f"Expected realistic GPS drift anomalies (>=100), got {gps_oob}")

    dur_anom = int(((df["actual_duration_min"] <= 0) | (df["actual_duration_min"] > 540)).sum())
    if dur_anom < 100:
        _fail(f"Expected realistic duration anomalies (>=100), got {dur_anom}")

    print(
        f"raw_rows={len(df)} duplicates={dup_count} nulls={total_nulls} "
        f"gps_oob={gps_oob} duration_anomalies={dur_anom}"
    )
    print("GATE_RAW_VERIFIED")


def check_clean() -> None:
    import pandas as pd
    from etl.corridors import GPS_BOUNDS

    raw_path = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"
    clean_csv = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"
    clean_parquet = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.parquet"

    for p in (raw_path, clean_csv, clean_parquet):
        if not p.exists():
            _fail(f"Missing artifact: {p}")

    raw_df = pd.read_csv(raw_path)
    df = pd.read_csv(clean_csv)
    pq = pd.read_parquet(clean_parquet)

    if len(df) < 10000:
        _fail(f"Clean dataset below WBS target 10,000 rows: {len(df)}")
    if len(df) >= len(raw_df):
        _fail(f"Clean rows ({len(df)}) must be strictly less than raw rows ({len(raw_df)})")
    if len(df) != len(pq):
        _fail(f"CSV ({len(df)}) and Parquet ({len(pq)}) row counts disagree")

    if df["trip_id"].duplicated().any():
        _fail("Clean dataset still contains duplicate trip_id values")

    null_total = int(df.isna().sum().sum())
    if null_total != 0:
        _fail(f"Clean dataset contains {null_total} null cells")

    required_features = [
        "trip_id",
        "departure_timestamp",
        "origin_hub",
        "destination_hub",
        "corridor_group",
        "route_type",
        "distance_km",
        "haversine_km",
        "route_circuity",
        "truck_type",
        "truck_capacity_ton",
        "cargo_tonnage",
        "load_ratio",
        "departure_hour",
        "day_of_week",
        "is_weekend",
        "is_rush_hour",
        "hour_sin",
        "hour_cos",
        "weather_condition",
        "weather_severity",
        "rain_mm_per_hr",
        "rain_x_rush",
        "elevation_grade",
        "load_x_grade",
        "warehouse_queue_min",
        "static_eta_min",
        "actual_duration_min",
    ]
    missing_cols = [c for c in required_features if c not in df.columns]
    if missing_cols:
        _fail(f"Missing engineered columns: {missing_cols}")

    if not df["dest_lat"].between(GPS_BOUNDS["lat_min"], GPS_BOUNDS["lat_max"]).all():
        _fail("Clean dataset has out-of-bounds dest_lat")
    if not df["actual_duration_min"].between(8.0, 540.0).all():
        _fail("Clean dataset has out-of-range actual_duration_min")

    if df["corridor_group"].nunique() < 5:
        _fail(f"Expected 5 spatial corridor groups, got {df['corridor_group'].nunique()}")

    static_mae = float((df["actual_duration_min"] - df["static_eta_min"]).abs().mean())
    if static_mae < 18.0:
        _fail(f"Static baseline MAE ({static_mae:.2f} min) is unrealistically low (< 18 min)")

    print(
        f"clean_rows={len(df)} cols={len(df.columns)} corridors={df['corridor_group'].nunique()} "
        f"static_mae_min={static_mae:.2f}"
    )
    print("GATE_CLEAN_VERIFIED")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sqlite() -> None:
    import pandas as pd

    db_path = PROJECT_ROOT / "data" / "processed" / "logila_staging.db"
    raw_csv = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"
    clean_csv = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"
    if not db_path.exists():
        _fail(f"Missing SQLite staging DB: {db_path}")

    digest_before = _sha256(clean_csv)

    # Re-run ETL to verify repeatability and deterministic output
    proc = subprocess.run(
        [sys.executable, "-m", "etl.run_etl"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        _fail(f"Repeatable ETL rerun failed: {proc.stderr.strip()}")

    digest_after = _sha256(clean_csv)
    if digest_before != digest_after:
        _fail("ETL rerun is non-deterministic: clean CSV SHA-256 changed")

    raw_n = len(pd.read_csv(raw_csv))
    clean_n = len(pd.read_csv(clean_csv))

    with sqlite3.connect(db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for required_tbl in ("hubs", "raw_trips", "clean_trips", "etl_runs"):
            if required_tbl not in tables:
                _fail(f"Missing SQLite table: {required_tbl}")

        db_raw = conn.execute("SELECT COUNT(*) FROM raw_trips").fetchone()[0]
        db_clean = conn.execute("SELECT COUNT(*) FROM clean_trips").fetchone()[0]
        db_hubs = conn.execute("SELECT COUNT(*) FROM hubs").fetchone()[0]
        db_runs = conn.execute("SELECT COUNT(*) FROM etl_runs").fetchone()[0]

    if db_raw != raw_n or db_clean != clean_n:
        _fail(f"DB count mismatch: raw={db_raw}/{raw_n}, clean={db_clean}/{clean_n}")
    if db_hubs != 13:  # 1 origin + 12 destination hubs
        _fail(f"Expected 13 hub records, got {db_hubs}")
    if db_runs < 2:
        _fail(f"Expected at least 2 recorded ETL runs after repeatability check, got {db_runs}")

    print(
        f"sqlite_raw={db_raw} sqlite_clean={db_clean} hubs={db_hubs} "
        f"etl_runs={db_runs} deterministic_sha256={digest_after[:12]}"
    )
    print("GATE_SQLITE_VERIFIED")


def check_docs() -> None:
    import pandas as pd

    doc_path = PROJECT_ROOT / "data" / "data_dictionary.md"
    profile_path = PROJECT_ROOT / "data" / "processed" / "etl_quality_profile.json"
    clean_csv = PROJECT_ROOT / "data" / "processed" / "logistics_clean_trips.csv"

    for p in (doc_path, profile_path, clean_csv):
        if not p.exists():
            _fail(f"Missing file: {p}")

    doc_text = doc_path.read_text(encoding="utf-8")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    cols = list(pd.read_csv(clean_csv, nrows=5).columns)

    undocumented = [c for c in cols if f"`{c}`" not in doc_text]
    if undocumented:
        _fail(f"Columns missing from data_dictionary.md: {undocumented}")

    for key_metric in (
        f"{profile['raw_rows']:,}",
        f"{profile['clean_rows']:,}",
        f"{profile['static_baseline_mae_min']}",
    ):
        if key_metric not in doc_text:
            _fail(f"Measured metric {key_metric} not documented in data_dictionary.md")

    print(f"documented_columns={len(cols)} raw={profile['raw_rows']} clean={profile['clean_rows']}")
    print("GATE_DOCS_VERIFIED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LogiLA Phase 1 gates.")
    parser.add_argument("--gate", required=True, choices=["env", "raw", "clean", "sqlite", "docs"])
    args = parser.parse_args()

    dispatch = {
        "env": check_env,
        "raw": check_raw,
        "clean": check_clean,
        "sqlite": check_sqlite,
        "docs": check_docs,
    }
    dispatch[args.gate]()


if __name__ == "__main__":
    main()
