"""FastAPI microservice and static web dashboard server for LogiLA (WBS 1.5.2 - 1.5.6).

Run locally:
    cd "/Users/jurymaxwell/Life/College/Manajemen Proyek/LogiLA"
    .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

Endpoints:
    GET  /              -> LogiLA Dispatcher Web Dashboard (frontend/index.html)
    GET  /docs          -> Interactive OpenAPI / Swagger UI (WBS 1.5.3)
    GET  /health        -> Service & model readiness
    GET  /hubs          -> Origin + 12 destination hubs from SQLite staging DB
    GET  /shipments     -> Active sandbox fleet sample scored live by model_eta.joblib
    POST /predict-eta   -> Real-time ML ETA inference (< 500 ms target)
    GET  /metrics/model -> Verified ML evaluation, stress test, ETL profile & latency benchmark
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    ActiveShipmentRecord,
    DeleteResponse,
    HealthResponse,
    HubCreateRequest,
    HubRecord,
    HubUpdateRequest,
    ModelMetricsResponse,
    PredictETARequest,
    PredictETAResponse,
    ShipmentCreateRequest,
    ShipmentUpdateRequest,
    SlaRiskLevel,
)
from etl.corridors import (
    HUB_BY_ID,
    ORIGIN_HUB,
    TRUCK_CLASSES,
    get_route_waypoints,
    haversine_km,
    interpolate_along_route,
)
from ml.features import ALL_MODEL_FEATURES, build_single_inference_frame, compute_physics_anchor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "ml" / "artifacts" / "model_eta.joblib"
METRICS_REPORT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "metrics_report.json"
ETL_PROFILE_PATH = PROJECT_ROOT / "data" / "processed" / "etl_quality_profile.json"
STAGING_DB_PATH = PROJECT_ROOT / "data" / "processed" / "logila_staging.db"
BENCHMARK_REPORT_PATH = PROJECT_ROOT / "backend" / "benchmark_report.json"
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class ServiceState:
    def __init__(self) -> None:
        self.bundle: Dict[str, Any] = {}
        self.metrics_report: Dict[str, Any] = {}
        self.etl_profile: Dict[str, Any] = {}
        self.hubs: List[Dict[str, Any]] = []
        self.hub_map: Dict[str, Dict[str, Any]] = {}
        self.clean_trips_count: int = 0
        self.loaded: bool = False

    def _init_crud_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS active_dispatches (
                trip_id TEXT PRIMARY KEY,
                vehicle_id TEXT NOT NULL,
                driver_id TEXT NOT NULL,
                destination_hub TEXT NOT NULL,
                truck_type TEXT NOT NULL,
                cargo_tonnage REAL NOT NULL,
                departure_hour INTEGER NOT NULL,
                departure_minute INTEGER NOT NULL,
                day_of_week INTEGER NOT NULL,
                weather_condition TEXT NOT NULL,
                rain_mm_per_hr REAL,
                warehouse_queue_min REAL NOT NULL,
                progress_pct INTEGER NOT NULL DEFAULT 20,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hidden_trips (
                trip_id TEXT PRIMARY KEY,
                hidden_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()

    def reload_hubs(self) -> None:
        with sqlite3.connect(STAGING_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            self.hubs = [dict(r) for r in conn.execute("SELECT * FROM hubs").fetchall()]
            self.hub_map = {str(h["hub_id"]): h for h in self.hubs}

    def load(self) -> None:
        if not MODEL_BUNDLE_PATH.exists():
            raise RuntimeError(f"Model bundle missing: {MODEL_BUNDLE_PATH}")
        if not STAGING_DB_PATH.exists():
            raise RuntimeError(f"Staging DB missing: {STAGING_DB_PATH}")

        self.bundle = joblib.load(MODEL_BUNDLE_PATH)
        self.metrics_report = json.loads(METRICS_REPORT_PATH.read_text(encoding="utf-8"))
        self.etl_profile = json.loads(ETL_PROFILE_PATH.read_text(encoding="utf-8"))

        with sqlite3.connect(STAGING_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            self._init_crud_tables(conn)
            self.hubs = [dict(r) for r in conn.execute("SELECT * FROM hubs").fetchall()]
            self.hub_map = {str(h["hub_id"]): h for h in self.hubs}
            self.clean_trips_count = int(conn.execute("SELECT COUNT(*) FROM clean_trips").fetchone()[0])

        self.loaded = True


state = ServiceState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="LogiLA ETA Prediction & Fleet Monitoring API",
    description=(
        "Microservice REST API lokal (Proof of Concept / Sandbox) untuk prediksi "
        "Estimated Time of Arrival (ETA) berbasis Machine Learning bagi studi kasus "
        "PT Kerja Bagus Mandiri (Kelompok 1 Manajemen Proyek, S1 Sains Data Telkom University)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _ensure_loaded() -> None:
    if not state.loaded:
        state.load()


def _classify_sla_risk(delay_min: float, rain_mm: float, is_rush: bool) -> Tuple[SlaRiskLevel, str]:
    if delay_min >= 45.0 or (delay_min >= 30.0 and rain_mm >= 15.0):
        return (
            "HIGH_RISK",
            "Deviasi tinggi terhadap estimasi statis; disarankan notifikasi dini ke klien dan penyesuaian slot bongkar.",
        )
    if delay_min >= 20.0 or (is_rush and rain_mm >= 5.0):
        return (
            "WATCH",
            "Potensi perlambatan moderat akibat jam sibuk, cuaca, atau antrean dock; pantau posisi armada berkala.",
        )
    return (
        "ON_TRACK",
        "Durasi prediksi berada dalam toleransi operasional normal koridor pengiriman.",
    )


def _format_arrival_clock(dep_hour: int, dep_min: int, duration_min: float) -> str:
    total_min = int(round(dep_hour * 60 + dep_min + duration_min))
    day_overflow = total_min // (24 * 60)
    rem = total_min % (24 * 60)
    hh, mm = divmod(rem, 60)
    suffix = f" (+{day_overflow}h)" if day_overflow > 0 else ""
    return f"{hh:02d}:{mm:02d} WIB{suffix}"


def _predict_frame(frame: pd.DataFrame) -> np.ndarray:
    pipe = state.bundle["pipeline"]
    anchor = compute_physics_anchor(frame)
    pred_res = pipe.predict(frame[ALL_MODEL_FEATURES])
    return np.clip(pred_res + anchor, 8.0, 600.0)


@app.get("/", include_in_schema=False)
def serve_homepage() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Homepage frontend/index.html not found.")
    return FileResponse(index_path)


@app.get("/app", include_in_schema=False)
def serve_dispatcher_app() -> FileResponse:
    app_path = FRONTEND_DIR / "app.html"
    if not app_path.exists():
        raise HTTPException(status_code=404, detail="Dispatcher app frontend/app.html not found.")
    return FileResponse(app_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    _ensure_loaded()
    return HealthResponse(
        status="ok",
        service="LogiLA ETA Microservice (Sandbox PoC)",
        model_loaded=state.loaded,
        model_name=str(state.bundle["model_name"]),
        model_version=str(state.bundle["model_version"]),
        holdout_mae_min=float(state.bundle["holdout_metrics"]["mae_min"]),
        staging_db_ready=STAGING_DB_PATH.exists(),
        clean_trips_count=state.clean_trips_count,
        hub_count=len(state.hubs),
    )


def _get_hub_waypoints(hub: Dict[str, Any]) -> List[List[float]]:
    hid = str(hub["hub_id"])
    if hid in HUB_BY_ID:
        return get_route_waypoints(hid)
    lat0, lon0 = ORIGIN_HUB.lat, ORIGIN_HUB.lon
    lat1, lon1 = float(hub["lat"]), float(hub["lon"])
    # Smooth 4-point road approximation for newly added custom hubs
    mid1 = [round(lat0 + (lat1 - lat0) * 0.35 + 0.008, 5), round(lon0 + (lon1 - lon0) * 0.32, 5)]
    mid2 = [round(lat0 + (lat1 - lat0) * 0.70 - 0.005, 5), round(lon0 + (lon1 - lon0) * 0.68, 5)]
    return [[lat0, lon0], mid1, mid2, [lat1, lon1]]


def _slugify_hub_id(name: str, existing_ids: set[str]) -> str:
    tokens = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    base = tokens[:32] or "Custom_Hub"
    cand = base
    idx = 2
    while cand in existing_ids:
        cand = f"{base}_{idx}"
        idx += 1
    return cand


def _score_dispatch_row(
    trip_id: str,
    vehicle_id: str,
    driver_id: str,
    hub: Dict[str, Any],
    truck_type: str,
    cargo_tonnage: float,
    departure_hour: int,
    departure_minute: int,
    day_of_week: int,
    weather_condition: str,
    rain_mm_per_hr: Optional[float],
    warehouse_queue_min: float,
    progress_pct: int,
    actual_historical_minutes: Optional[float] = None,
) -> ActiveShipmentRecord:
    cap = float(TRUCK_CLASSES.get(truck_type, {"capacity_ton": 15.0})["capacity_ton"])
    payload: Dict[str, Any] = {
        "destination_hub": str(hub["hub_id"]),
        "distance_km": float(hub["typical_road_km"]),
        "dest_lat": float(hub["lat"]),
        "dest_lon": float(hub["lon"]),
        "route_type": str(hub["route_type"]),
        "elevation_grade": float(hub["elevation_grade"]),
        "congestion_sensitivity": float(hub["congestion_sensitivity"]),
        "truck_type": truck_type,
        "truck_capacity_ton": cap,
        "cargo_tonnage": float(cargo_tonnage),
        "departure_hour": int(departure_hour),
        "departure_minute": int(departure_minute),
        "day_of_week": int(day_of_week),
        "weather_condition": weather_condition,
        "warehouse_queue_min": float(warehouse_queue_min),
    }
    if rain_mm_per_hr is not None:
        payload["rain_mm_per_hr"] = float(rain_mm_per_hr)

    frame = build_single_inference_frame(payload)
    pred_min = round(float(_predict_frame(frame)[0]), 1)
    static_min = round(float(frame["static_eta_min"].iloc[0]), 1)
    delay_min = round(pred_min - static_min, 1)
    is_rush = bool(int(frame["is_rush_hour"].iloc[0]) == 1)
    rain_val = float(frame["rain_mm_per_hr"].iloc[0])
    risk_level, _ = _classify_sla_risk(delay_min, rain_val, is_rush)

    waypoints = _get_hub_waypoints(hub)
    cur_lat, cur_lon = interpolate_along_route(waypoints, progress_pct / 100.0)

    return ActiveShipmentRecord(
        trip_id=trip_id,
        vehicle_id=vehicle_id,
        driver_id=driver_id,
        origin_hub=ORIGIN_HUB.hub_id,
        destination_hub=str(hub["hub_id"]),
        destination_name=str(hub["name"]),
        corridor_group=str(hub["corridor_group"]),
        route_type=str(hub["route_type"]),
        truck_type=truck_type,
        cargo_tonnage=round(float(cargo_tonnage), 2),
        truck_capacity_ton=cap,
        load_ratio=round(float(frame["load_ratio"].iloc[0]), 3),
        distance_km=round(float(hub["typical_road_km"]), 2),
        departure_hour=int(departure_hour),
        departure_minute=int(departure_minute),
        day_of_week=int(day_of_week),
        weather_condition=str(frame["weather_condition"].iloc[0]),
        rain_mm_per_hr=rain_val,
        warehouse_queue_min=round(float(warehouse_queue_min), 1),
        is_rush_hour=is_rush,
        predicted_eta_minutes=pred_min,
        static_baseline_eta_minutes=static_min,
        actual_historical_minutes=round(actual_historical_minutes, 1) if actual_historical_minutes is not None else pred_min,
        estimated_delay_minutes=delay_min,
        sla_risk_level=risk_level,
        progress_pct=int(progress_pct),
        current_lat=cur_lat,
        current_lon=cur_lon,
        origin_coords=(ORIGIN_HUB.lat, ORIGIN_HUB.lon),
        destination_coords=(float(hub["lat"]), float(hub["lon"])),
        route_waypoints=waypoints,
    )


@app.get("/hubs", response_model=List[HubRecord], tags=["Reference Data"])
def list_hubs() -> List[HubRecord]:
    _ensure_loaded()
    state.reload_hubs()
    return [HubRecord(**h) for h in state.hubs]


@app.post("/hubs", response_model=HubRecord, status_code=201, tags=["Reference Data"])
def create_hub(req: HubCreateRequest) -> HubRecord:
    _ensure_loaded()
    state.reload_hubs()
    hub_id = _slugify_hub_id(req.name, set(state.hub_map.keys()))

    hav = haversine_km(ORIGIN_HUB.lat, ORIGIN_HUB.lon, req.lat, req.lon)
    road_km = round(req.typical_road_km if req.typical_road_km is not None else max(3.0, hav * 1.26), 1)
    speed_by_route = {"urban_arterial": 27.0, "toll_mixed": 43.0, "toll_heavy": 54.0}
    cong_by_route = {"urban_arterial": 1.32, "toll_mixed": 1.22, "toll_heavy": 1.06}
    elev = 0.45 if req.corridor_group == "corridor_intercity_jabar" else (0.25 if req.corridor_group == "corridor_south_bogor" else 0.08)

    record = {
        "hub_id": hub_id,
        "name": req.name.strip(),
        "corridor_group": req.corridor_group,
        "lat": round(req.lat, 5),
        "lon": round(req.lon, 5),
        "typical_road_km": road_km,
        "route_type": req.route_type,
        "base_speed_kmh": speed_by_route.get(req.route_type, 42.0),
        "congestion_sensitivity": cong_by_route.get(req.route_type, 1.20),
        "elevation_grade": elev,
        "base_queue_min": round(req.base_queue_min, 1),
    }

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO hubs (
                hub_id, name, corridor_group, lat, lon, typical_road_km,
                route_type, base_speed_kmh, congestion_sensitivity, elevation_grade, base_queue_min
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["hub_id"],
                record["name"],
                record["corridor_group"],
                record["lat"],
                record["lon"],
                record["typical_road_km"],
                record["route_type"],
                record["base_speed_kmh"],
                record["congestion_sensitivity"],
                record["elevation_grade"],
                record["base_queue_min"],
            ),
        )
        conn.commit()

    state.reload_hubs()
    return HubRecord(**record)


@app.put("/hubs/{hub_id}", response_model=HubRecord, tags=["Reference Data"])
def update_hub(hub_id: str, req: HubUpdateRequest) -> HubRecord:
    _ensure_loaded()
    if hub_id == ORIGIN_HUB.hub_id:
        raise HTTPException(status_code=400, detail="Gudang asal Cakung_HQ tidak dapat diubah.")
    state.reload_hubs()
    cur = state.hub_map.get(hub_id)
    if cur is None:
        raise HTTPException(status_code=404, detail=f"Hub '{hub_id}' tidak ditemukan.")

    lat = round(req.lat, 5) if req.lat is not None else float(cur["lat"])
    lon = round(req.lon, 5) if req.lon is not None else float(cur["lon"])
    road_km = (
        round(req.typical_road_km, 1)
        if req.typical_road_km is not None
        else (
            round(max(3.0, haversine_km(ORIGIN_HUB.lat, ORIGIN_HUB.lon, lat, lon) * 1.26), 1)
            if (req.lat is not None or req.lon is not None)
            else float(cur["typical_road_km"])
        )
    )
    updated = {
        **cur,
        "name": req.name.strip() if req.name is not None else str(cur["name"]),
        "corridor_group": req.corridor_group if req.corridor_group is not None else str(cur["corridor_group"]),
        "lat": lat,
        "lon": lon,
        "typical_road_km": road_km,
        "route_type": req.route_type if req.route_type is not None else str(cur["route_type"]),
        "base_queue_min": round(req.base_queue_min, 1) if req.base_queue_min is not None else float(cur["base_queue_min"]),
    }

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        conn.execute(
            """
            UPDATE hubs
            SET name = ?, corridor_group = ?, lat = ?, lon = ?,
                typical_road_km = ?, route_type = ?, base_queue_min = ?
            WHERE hub_id = ?
            """,
            (
                updated["name"],
                updated["corridor_group"],
                updated["lat"],
                updated["lon"],
                updated["typical_road_km"],
                updated["route_type"],
                updated["base_queue_min"],
                hub_id,
            ),
        )
        conn.commit()

    state.reload_hubs()
    return HubRecord(**updated)


@app.delete("/hubs/{hub_id}", response_model=DeleteResponse, tags=["Reference Data"])
def delete_hub(hub_id: str) -> DeleteResponse:
    _ensure_loaded()
    if hub_id == ORIGIN_HUB.hub_id:
        raise HTTPException(status_code=400, detail="Gudang asal Cakung_HQ tidak dapat dihapus.")
    state.reload_hubs()
    if hub_id not in state.hub_map:
        raise HTTPException(status_code=404, detail=f"Hub '{hub_id}' tidak ditemukan.")

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        in_use = conn.execute(
            "SELECT COUNT(*) FROM active_dispatches WHERE destination_hub = ?", (hub_id,)
        ).fetchone()[0]
        if in_use > 0:
            raise HTTPException(
                status_code=409,
                detail=f"Hub '{hub_id}' masih dipakai oleh {in_use} pengiriman aktif. Ubah atau hapus pengirimannya terlebih dahulu.",
            )
        conn.execute("DELETE FROM hubs WHERE hub_id = ?", (hub_id,))
        conn.commit()

    state.reload_hubs()
    return DeleteResponse(deleted=True, id=hub_id, message=f"Lokasi hub '{hub_id}' berhasil dihapus.")


@app.post("/predict-eta", response_model=PredictETAResponse, tags=["ETA Inference"])
def predict_eta(req: PredictETARequest) -> PredictETAResponse:
    _ensure_loaded()
    t0 = time.perf_counter()

    hub = state.hub_map.get(req.destination_hub)
    if hub is None:
        state.reload_hubs()
        hub = state.hub_map.get(req.destination_hub)
    if hub is None or str(hub["hub_id"]) == ORIGIN_HUB.hub_id:
        valid = ", ".join(sorted(k for k in state.hub_map.keys() if k != ORIGIN_HUB.hub_id))
        raise HTTPException(
            status_code=422,
            detail=f"Unknown destination_hub '{req.destination_hub}'. Valid hubs: {valid}",
        )

    payload = req.model_dump(exclude_none=True)
    payload.setdefault("distance_km", float(hub["typical_road_km"]))
    payload["dest_lat"] = float(hub["lat"])
    payload["dest_lon"] = float(hub["lon"])
    payload.setdefault("route_type", str(hub["route_type"]))
    payload.setdefault("elevation_grade", float(hub["elevation_grade"]))
    payload.setdefault("congestion_sensitivity", float(hub["congestion_sensitivity"]))
    payload.setdefault("warehouse_queue_min", float(hub["base_queue_min"]))
    frame = build_single_inference_frame(payload)

    pred_min = float(_predict_frame(frame)[0])
    static_eta = float(frame["static_eta_min"].iloc[0])
    delay_min = round(pred_min - static_eta, 2)

    residual_std = float(state.bundle.get("residual_std_min", 10.0))
    band_low = round(max(8.0, pred_min - residual_std), 1)
    band_high = round(pred_min + residual_std, 1)

    is_rush = bool(int(frame["is_rush_hour"].iloc[0]) == 1)
    rain_mm = float(frame["rain_mm_per_hr"].iloc[0])
    load_ratio = float(frame["load_ratio"].iloc[0])
    risk_level, risk_reason = _classify_sla_risk(delay_min, rain_mm, is_rush)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictETAResponse(
        origin_hub=req.origin_hub,
        destination_hub=str(hub["hub_id"]),
        destination_name=str(hub["name"]),
        corridor_group=str(hub["corridor_group"]),
        distance_km=float(frame["distance_km"].iloc[0]),
        predicted_eta_minutes=round(pred_min, 1),
        static_baseline_eta_minutes=round(static_eta, 1),
        estimated_delay_minutes=delay_min,
        sla_risk_level=risk_level,
        sla_risk_reason=risk_reason,
        confidence_band_minutes=(band_low, band_high),
        estimated_arrival_clock=_format_arrival_clock(req.departure_hour, req.departure_minute, pred_min),
        is_rush_hour=is_rush,
        weather_condition=str(frame["weather_condition"].iloc[0]),
        rain_mm_per_hr=rain_mm,
        load_ratio=round(load_ratio, 3),
        inference_latency_ms=latency_ms,
        model_version=str(state.bundle["model_version"]),
        origin_coords=(ORIGIN_HUB.lat, ORIGIN_HUB.lon),
        destination_coords=(float(hub["lat"]), float(hub["lon"])),
        route_waypoints=_get_hub_waypoints(hub),
    )


@app.get("/shipments", response_model=List[ActiveShipmentRecord], tags=["Fleet Monitoring"])
def list_active_shipments(
    corridor: Optional[str] = Query(default=None, description="Filter berdasarkan corridor_group."),
    risk: Optional[SlaRiskLevel] = Query(default=None, description="Filter berdasarkan sla_risk_level."),
    limit: int = Query(default=18, ge=1, le=50, description="Jumlah maksimum armada sandbox."),
) -> List[ActiveShipmentRecord]:
    """Return custom live dispatches plus recent trips from SQLite staging scored live by the ML model."""
    _ensure_loaded()
    state.reload_hubs()

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        custom_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM active_dispatches ORDER BY updated_at DESC, trip_id DESC"
            ).fetchall()
        ]
        hidden_ids = {str(r["trip_id"]) for r in conn.execute("SELECT trip_id FROM hidden_trips").fetchall()}
        df = pd.read_sql_query(
            """
            SELECT * FROM clean_trips
            WHERE departure_timestamp >= '2026-09-15 00:00:00'
            ORDER BY departure_timestamp DESC, trip_id ASC
            LIMIT 120
            """,
            conn,
        )

    records: List[ActiveShipmentRecord] = []
    seen_trip_ids: set[str] = set()
    seen_vehicles: set[str] = set()

    # 1. Include user-created & edited dispatches first
    for crow in custom_rows:
        tid = str(crow["trip_id"])
        if tid in hidden_ids:
            continue
        hub = state.hub_map.get(str(crow["destination_hub"]))
        if hub is None:
            continue
        rec = _score_dispatch_row(
            trip_id=tid,
            vehicle_id=str(crow["vehicle_id"]),
            driver_id=str(crow["driver_id"]),
            hub=hub,
            truck_type=str(crow["truck_type"]),
            cargo_tonnage=float(crow["cargo_tonnage"]),
            departure_hour=int(crow["departure_hour"]),
            departure_minute=int(crow["departure_minute"]),
            day_of_week=int(crow["day_of_week"]),
            weather_condition=str(crow["weather_condition"]),
            rain_mm_per_hr=crow["rain_mm_per_hr"],
            warehouse_queue_min=float(crow["warehouse_queue_min"]),
            progress_pct=int(crow["progress_pct"]),
        )
        seen_trip_ids.add(tid)
        seen_vehicles.add(rec.vehicle_id)
        if corridor and rec.corridor_group != corridor:
            continue
        if risk and rec.sla_risk_level != risk:
            continue
        records.append(rec)
        if len(records) >= limit:
            return records

    if df.empty:
        return records

    # 2. Fill remaining fleet rows from seeded staging trips
    preds = _predict_frame(df)
    df = df.copy()
    df["predicted_eta_minutes"] = np.round(preds, 1)
    progress_steps = [18, 27, 36, 44, 53, 62, 71, 79, 86, 31, 49, 66, 22, 58, 74, 41, 83, 29]

    for _idx, row in df.iterrows():
        tid = str(row["trip_id"])
        veh = str(row["vehicle_id"])
        if tid in hidden_ids or tid in seen_trip_ids or veh in seen_vehicles:
            continue
        hub = state.hub_map.get(str(row["destination_hub"]))
        if hub is None:
            continue
        pred_min = float(row["predicted_eta_minutes"])
        static_min = float(row["static_eta_min"])
        delay_min = round(pred_min - static_min, 1)
        is_rush = bool(int(row["is_rush_hour"]) == 1)
        rain_mm = float(row["rain_mm_per_hr"])
        risk_level, _ = _classify_sla_risk(delay_min, rain_mm, is_rush)

        if corridor and str(hub["corridor_group"]) != corridor:
            continue
        if risk and risk_level != risk:
            continue

        seen_trip_ids.add(tid)
        seen_vehicles.add(veh)
        pct = progress_steps[len(records) % len(progress_steps)]
        waypoints = _get_hub_waypoints(hub)
        cur_lat, cur_lon = interpolate_along_route(waypoints, pct / 100.0)

        records.append(
            ActiveShipmentRecord(
                trip_id=tid,
                vehicle_id=veh,
                driver_id=str(row["driver_id"]),
                origin_hub=ORIGIN_HUB.hub_id,
                destination_hub=str(hub["hub_id"]),
                destination_name=str(hub["name"]),
                corridor_group=str(hub["corridor_group"]),
                route_type=str(row["route_type"]),
                truck_type=str(row["truck_type"]),
                cargo_tonnage=float(row["cargo_tonnage"]),
                truck_capacity_ton=float(row["truck_capacity_ton"]),
                load_ratio=round(float(row["load_ratio"]), 3),
                distance_km=float(row["distance_km"]),
                departure_hour=int(row["departure_hour"]),
                departure_minute=int(row["departure_minute"]),
                day_of_week=int(row["day_of_week"]),
                weather_condition=str(row["weather_condition"]),
                rain_mm_per_hr=rain_mm,
                warehouse_queue_min=float(row["warehouse_queue_min"]),
                is_rush_hour=is_rush,
                predicted_eta_minutes=pred_min,
                static_baseline_eta_minutes=round(static_min, 1),
                actual_historical_minutes=round(float(row["actual_duration_min"]), 1),
                estimated_delay_minutes=delay_min,
                sla_risk_level=risk_level,
                progress_pct=pct,
                current_lat=cur_lat,
                current_lon=cur_lon,
                origin_coords=(ORIGIN_HUB.lat, ORIGIN_HUB.lon),
                destination_coords=(float(hub["lat"]), float(hub["lon"])),
                route_waypoints=waypoints,
            )
        )
        if len(records) >= limit:
            break

    return records


@app.post("/shipments", response_model=ActiveShipmentRecord, status_code=201, tags=["Fleet Monitoring"])
def create_shipment(req: ShipmentCreateRequest) -> ActiveShipmentRecord:
    _ensure_loaded()
    state.reload_hubs()
    hub = state.hub_map.get(req.destination_hub)
    if hub is None or str(hub["hub_id"]) == ORIGIN_HUB.hub_id:
        raise HTTPException(status_code=422, detail=f"Hub tujuan '{req.destination_hub}' tidak valid.")

    trip_id = f"DSP-{uuid.uuid4().hex[:6].upper()}"
    plate = req.vehicle_id.strip().upper()
    rec = _score_dispatch_row(
        trip_id=trip_id,
        vehicle_id=plate,
        driver_id=req.driver_id.strip(),
        hub=hub,
        truck_type=req.truck_type,
        cargo_tonnage=req.cargo_tonnage,
        departure_hour=req.departure_hour,
        departure_minute=req.departure_minute,
        day_of_week=req.day_of_week,
        weather_condition=req.weather_condition,
        rain_mm_per_hr=req.rain_mm_per_hr,
        warehouse_queue_min=req.warehouse_queue_min,
        progress_pct=req.progress_pct,
    )

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO active_dispatches (
                trip_id, vehicle_id, driver_id, destination_hub, truck_type,
                cargo_tonnage, departure_hour, departure_minute, day_of_week,
                weather_condition, rain_mm_per_hr, warehouse_queue_min, progress_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trip_id,
                plate,
                req.driver_id.strip(),
                req.destination_hub,
                req.truck_type,
                req.cargo_tonnage,
                req.departure_hour,
                req.departure_minute,
                req.day_of_week,
                req.weather_condition,
                req.rain_mm_per_hr,
                req.warehouse_queue_min,
                req.progress_pct,
            ),
        )
        conn.commit()

    return rec


@app.put("/shipments/{trip_id}", response_model=ActiveShipmentRecord, tags=["Fleet Monitoring"])
def update_shipment(trip_id: str, req: ShipmentUpdateRequest) -> ActiveShipmentRecord:
    _ensure_loaded()
    state.reload_hubs()

    with sqlite3.connect(STAGING_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute("SELECT * FROM active_dispatches WHERE trip_id = ?", (trip_id,)).fetchone()
        if existing is None:
            seeded = conn.execute("SELECT * FROM clean_trips WHERE trip_id = ?", (trip_id,)).fetchone()
            if seeded is None:
                raise HTTPException(status_code=404, detail=f"Pengiriman '{trip_id}' tidak ditemukan.")
            base = {
                "vehicle_id": str(seeded["vehicle_id"]),
                "driver_id": str(seeded["driver_id"]),
                "destination_hub": str(seeded["destination_hub"]),
                "truck_type": str(seeded["truck_type"]),
                "cargo_tonnage": float(seeded["cargo_tonnage"]),
                "departure_hour": int(seeded["departure_hour"]),
                "departure_minute": int(seeded["departure_minute"]),
                "day_of_week": int(seeded["day_of_week"]),
                "weather_condition": str(seeded["weather_condition"]),
                "rain_mm_per_hr": float(seeded["rain_mm_per_hr"]),
                "warehouse_queue_min": float(seeded["warehouse_queue_min"]),
                "progress_pct": 35,
            }
        else:
            base = dict(existing)

        merged = {
            "vehicle_id": req.vehicle_id.strip().upper() if req.vehicle_id is not None else str(base["vehicle_id"]),
            "driver_id": str(base["driver_id"]),
            "destination_hub": req.destination_hub if req.destination_hub is not None else str(base["destination_hub"]),
            "truck_type": req.truck_type if req.truck_type is not None else str(base["truck_type"]),
            "cargo_tonnage": req.cargo_tonnage if req.cargo_tonnage is not None else float(base["cargo_tonnage"]),
            "departure_hour": req.departure_hour if req.departure_hour is not None else int(base["departure_hour"]),
            "departure_minute": req.departure_minute if req.departure_minute is not None else int(base["departure_minute"]),
            "day_of_week": req.day_of_week if req.day_of_week is not None else int(base["day_of_week"]),
            "weather_condition": req.weather_condition if req.weather_condition is not None else str(base["weather_condition"]),
            "rain_mm_per_hr": req.rain_mm_per_hr if req.rain_mm_per_hr is not None else base.get("rain_mm_per_hr"),
            "warehouse_queue_min": req.warehouse_queue_min if req.warehouse_queue_min is not None else float(base["warehouse_queue_min"]),
            "progress_pct": req.progress_pct if req.progress_pct is not None else int(base.get("progress_pct", 30)),
        }

        hub = state.hub_map.get(merged["destination_hub"])
        if hub is None or str(hub["hub_id"]) == ORIGIN_HUB.hub_id:
            raise HTTPException(status_code=422, detail=f"Hub tujuan '{merged['destination_hub']}' tidak valid.")

        conn.execute(
            """
            INSERT OR REPLACE INTO active_dispatches (
                trip_id, vehicle_id, driver_id, destination_hub, truck_type,
                cargo_tonnage, departure_hour, departure_minute, day_of_week,
                weather_condition, rain_mm_per_hr, warehouse_queue_min, progress_pct, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (
                trip_id,
                merged["vehicle_id"],
                merged["driver_id"],
                merged["destination_hub"],
                merged["truck_type"],
                merged["cargo_tonnage"],
                merged["departure_hour"],
                merged["departure_minute"],
                merged["day_of_week"],
                merged["weather_condition"],
                merged["rain_mm_per_hr"],
                merged["warehouse_queue_min"],
                merged["progress_pct"],
            ),
        )
        conn.execute("DELETE FROM hidden_trips WHERE trip_id = ?", (trip_id,))
        conn.commit()

    return _score_dispatch_row(
        trip_id=trip_id,
        vehicle_id=merged["vehicle_id"],
        driver_id=merged["driver_id"],
        hub=hub,
        truck_type=merged["truck_type"],
        cargo_tonnage=merged["cargo_tonnage"],
        departure_hour=merged["departure_hour"],
        departure_minute=merged["departure_minute"],
        day_of_week=merged["day_of_week"],
        weather_condition=merged["weather_condition"],
        rain_mm_per_hr=merged["rain_mm_per_hr"],
        warehouse_queue_min=merged["warehouse_queue_min"],
        progress_pct=merged["progress_pct"],
    )


@app.delete("/shipments/{trip_id}", response_model=DeleteResponse, tags=["Fleet Monitoring"])
def delete_shipment(trip_id: str) -> DeleteResponse:
    _ensure_loaded()
    with sqlite3.connect(STAGING_DB_PATH) as conn:
        in_custom = conn.execute("SELECT 1 FROM active_dispatches WHERE trip_id = ?", (trip_id,)).fetchone()
        in_seeded = conn.execute("SELECT 1 FROM clean_trips WHERE trip_id = ?", (trip_id,)).fetchone()
        if not in_custom and not in_seeded:
            raise HTTPException(status_code=404, detail=f"Pengiriman '{trip_id}' tidak ditemukan.")
        if in_custom:
            conn.execute("DELETE FROM active_dispatches WHERE trip_id = ?", (trip_id,))
        if in_seeded:
            conn.execute("INSERT OR IGNORE INTO hidden_trips (trip_id) VALUES (?)", (trip_id,))
        conn.commit()

    return DeleteResponse(deleted=True, id=trip_id, message=f"Pengiriman '{trip_id}' berhasil dihapus.")


@app.get("/metrics/model", response_model=ModelMetricsResponse, tags=["Model Evidence"])
def get_model_metrics() -> ModelMetricsResponse:
    _ensure_loaded()
    rep = state.metrics_report
    bench = None
    if BENCHMARK_REPORT_PATH.exists():
        bench = json.loads(BENCHMARK_REPORT_PATH.read_text(encoding="utf-8"))

    return ModelMetricsResponse(
        winning_model=str(rep["winning_model"]),
        winning_model_version=str(rep["winning_model_version"]),
        target_mae_threshold_min=float(rep["target_mae_threshold_min"]),
        target_mae_passed=bool(rep["target_mae_passed"]),
        mae_improvement_vs_static_pct=float(rep["mae_improvement_vs_static_pct"]),
        winning_holdout_metrics=rep["winning_holdout_metrics"],
        winning_spatial_cv=rep["winning_spatial_cv"],
        model_comparison=rep["model_comparison"],
        robustness=rep["robustness"],
        data_profile={
            "raw_rows": state.etl_profile["raw_rows"],
            "clean_rows": state.etl_profile["clean_rows"],
            "retention_pct": state.etl_profile["retention_pct"],
            "static_baseline_mae_min": state.etl_profile["static_baseline_mae_min"],
            "destination_hub_count": state.etl_profile["destination_hub_count"],
        },
        latency_benchmark=bench,
    )
