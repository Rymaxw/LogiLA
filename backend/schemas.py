"""Pydantic v2 request and response schemas for LogiLA FastAPI service (WBS 1.5.1 - 1.5.3)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

WeatherCondition = Literal[
    "clear",
    "cloudy",
    "light_rain",
    "moderate_rain",
    "heavy_rain",
    "storm",
]

TruckType = Literal[
    "CDD_Box",
    "Fuso_Box",
    "Tronton_Wingbox",
    "Trailer_40ft",
]

RouteType = Literal[
    "urban_arterial",
    "toll_mixed",
    "toll_heavy",
]

SlaRiskLevel = Literal["ON_TRACK", "WATCH", "HIGH_RISK"]


class PredictETARequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "origin_hub": "Cakung_HQ",
                    "destination_hub": "Cikarang_Jababeka",
                    "distance_km": 34.8,
                    "truck_type": "Tronton_Wingbox",
                    "cargo_tonnage": 12.4,
                    "departure_hour": 17,
                    "departure_minute": 15,
                    "day_of_week": 2,
                    "month": 12,
                    "weather_condition": "heavy_rain",
                    "rain_mm_per_hr": 22.0,
                    "warehouse_queue_min": 22.0,
                }
            ]
        }
    )

    origin_hub: str = Field(default="Cakung_HQ", description="Kode gudang asal PT Kerja Bagus Mandiri.")
    destination_hub: str = Field(..., min_length=2, description="Kode hub tujuan pengiriman (lihat GET /hubs).")
    distance_km: Optional[float] = Field(
        default=None,
        ge=3.0,
        le=220.0,
        description="Jarak rute jalan riil (km). Jika dikosongkan, memakai jarak tipikal hub tujuan.",
    )
    truck_type: TruckType = Field(default="Tronton_Wingbox", description="Kelas armada truk.")
    truck_capacity_ton: Optional[float] = Field(default=None, gt=0.5, le=40.0, description="Kapasitas truk (ton).")
    cargo_tonnage: float = Field(default=10.5, ge=0.2, le=30.0, description="Berat muatan kargo aktual (ton).")
    departure_hour: int = Field(default=8, ge=0, le=23, description="Jam keberangkatan (0-23 WIB).")
    departure_minute: int = Field(default=0, ge=0, le=59, description="Menit keberangkatan (0-59).")
    day_of_week: int = Field(default=1, ge=0, le=6, description="Hari dalam minggu (0=Senin .. 6=Minggu).")
    month: int = Field(default=12, ge=1, le=12, description="Bulan kalender (1-12).")
    weather_condition: WeatherCondition = Field(default="clear", description="Kondisi cuaca koridor pengiriman.")
    rain_mm_per_hr: Optional[float] = Field(default=None, ge=0.0, le=120.0, description="Intensitas hujan (mm/jam).")
    visibility_km: Optional[float] = Field(default=None, ge=0.2, le=15.0, description="Jarak pandang jalanan (km).")
    temperature_c: Optional[float] = Field(default=None, ge=15.0, le=42.0, description="Suhu udara sekitar (C).")
    warehouse_queue_min: Optional[float] = Field(
        default=None, ge=0.0, le=120.0, description="Estimasi antrean bongkar-muat di dock gudang (menit)."
    )
    route_type: Optional[RouteType] = Field(default=None, description="Override tipe jalan rute.")


class PredictETAResponse(BaseModel):
    origin_hub: str
    destination_hub: str
    destination_name: str
    corridor_group: str
    distance_km: float
    predicted_eta_minutes: float
    static_baseline_eta_minutes: float
    estimated_delay_minutes: float
    sla_risk_level: SlaRiskLevel
    sla_risk_reason: str
    confidence_band_minutes: Tuple[float, float]
    estimated_arrival_clock: str
    is_rush_hour: bool
    weather_condition: str
    rain_mm_per_hr: float
    load_ratio: float
    inference_latency_ms: float
    model_version: str
    origin_coords: Tuple[float, float]
    destination_coords: Tuple[float, float]
    route_waypoints: List[List[float]]


class HubRecord(BaseModel):
    hub_id: str
    name: str
    corridor_group: str
    lat: float
    lon: float
    typical_road_km: float
    route_type: str
    base_speed_kmh: float
    congestion_sensitivity: float
    elevation_grade: float
    base_queue_min: float


class HubCreateRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=100, description="Nama lokasi hub tujuan baru.")
    corridor_group: str = Field(
        default="corridor_east_industrial",
        min_length=3,
        max_length=60,
        description="Grup koridor distribusi.",
    )
    lat: float = Field(..., ge=-7.35, le=-5.85, description="Lintang lokasi (Jabodetabek / Jabar / Banten).")
    lon: float = Field(..., ge=105.85, le=108.15, description="Bujur lokasi (Jabodetabek / Jabar / Banten).")
    typical_road_km: Optional[float] = Field(
        default=None,
        ge=2.0,
        le=350.0,
        description="Jarak jalan riil dari Cakung HQ (otomatis dihitung bila kosong).",
    )
    route_type: RouteType = Field(default="toll_mixed", description="Karakteristik jalur jalan.")
    base_queue_min: float = Field(default=18.0, ge=0.0, le=90.0, description="Rata-rata antrean bongkar (menit).")


class HubUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=3, max_length=100)
    corridor_group: Optional[str] = Field(default=None, min_length=3, max_length=60)
    lat: Optional[float] = Field(default=None, ge=-7.35, le=-5.85)
    lon: Optional[float] = Field(default=None, ge=105.85, le=108.15)
    typical_road_km: Optional[float] = Field(default=None, ge=2.0, le=350.0)
    route_type: Optional[RouteType] = Field(default=None)
    base_queue_min: Optional[float] = Field(default=None, ge=0.0, le=90.0)


class ShipmentCreateRequest(BaseModel):
    vehicle_id: str = Field(..., min_length=4, max_length=24, description="Plat nomor truk (contoh: B-9214-KBM).")
    driver_id: str = Field(default="DRV-KBM-01", min_length=2, max_length=24)
    destination_hub: str = Field(..., min_length=2, description="Kode hub tujuan (lihat GET /hubs).")
    truck_type: TruckType = Field(default="Tronton_Wingbox")
    cargo_tonnage: float = Field(..., ge=0.5, le=28.0)
    departure_hour: int = Field(default=9, ge=0, le=23)
    departure_minute: int = Field(default=0, ge=0, le=59)
    day_of_week: int = Field(default=2, ge=0, le=6)
    weather_condition: WeatherCondition = Field(default="clear")
    rain_mm_per_hr: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    warehouse_queue_min: float = Field(default=18.0, ge=0.0, le=120.0)
    progress_pct: int = Field(default=20, ge=5, le=95)


class ShipmentUpdateRequest(BaseModel):
    vehicle_id: Optional[str] = Field(default=None, min_length=4, max_length=24)
    destination_hub: Optional[str] = Field(default=None, min_length=2)
    truck_type: Optional[TruckType] = Field(default=None)
    cargo_tonnage: Optional[float] = Field(default=None, ge=0.5, le=28.0)
    departure_hour: Optional[int] = Field(default=None, ge=0, le=23)
    departure_minute: Optional[int] = Field(default=None, ge=0, le=59)
    day_of_week: Optional[int] = Field(default=None, ge=0, le=6)
    weather_condition: Optional[WeatherCondition] = Field(default=None)
    rain_mm_per_hr: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    warehouse_queue_min: Optional[float] = Field(default=None, ge=0.0, le=120.0)
    progress_pct: Optional[int] = Field(default=None, ge=5, le=95)


class DeleteResponse(BaseModel):
    deleted: bool
    id: str
    message: str


class ActiveShipmentRecord(BaseModel):
    trip_id: str
    vehicle_id: str
    driver_id: str
    origin_hub: str
    destination_hub: str
    destination_name: str
    corridor_group: str
    route_type: str
    truck_type: str
    cargo_tonnage: float
    truck_capacity_ton: float
    load_ratio: float
    distance_km: float
    departure_hour: int
    departure_minute: int
    day_of_week: int
    weather_condition: str
    rain_mm_per_hr: float
    warehouse_queue_min: float
    is_rush_hour: bool
    predicted_eta_minutes: float
    static_baseline_eta_minutes: float
    actual_historical_minutes: float
    estimated_delay_minutes: float
    sla_risk_level: SlaRiskLevel
    progress_pct: int
    current_lat: float
    current_lon: float
    origin_coords: Tuple[float, float]
    destination_coords: Tuple[float, float]
    route_waypoints: List[List[float]]


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool
    model_name: str
    model_version: str
    holdout_mae_min: float
    staging_db_ready: bool
    clean_trips_count: int
    hub_count: int


class ModelMetricsResponse(BaseModel):
    winning_model: str
    winning_model_version: str
    target_mae_threshold_min: float
    target_mae_passed: bool
    mae_improvement_vs_static_pct: float
    winning_holdout_metrics: Dict[str, Any]
    winning_spatial_cv: Dict[str, Any]
    model_comparison: Dict[str, Any]
    robustness: Dict[str, Any]
    data_profile: Dict[str, Any]
    latency_benchmark: Optional[Dict[str, Any]] = None
