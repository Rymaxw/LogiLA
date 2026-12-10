"""Shared feature specification and inference preprocessor for LogiLA (WBS 1.4 & 1.5).

Keeping feature definitions and physics-guided residual offset helpers in one module
prevents training-serving skew between ml/train_evaluate.py and backend/main.py.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from etl.corridors import (
    HUB_BY_ID,
    ORIGIN_HUB,
    STATIC_BASELINE_SPEED_KMH,
    TRUCK_CLASSES,
    WEATHER_SEVERITY_MAP,
    haversine_km,
)

# Physical/operational features only (destination_hub & corridor_group intentionally excluded
# so Spatial GroupKFold tests true generalization to unseen destinations without ID memorization).
NUMERIC_FEATURES: List[str] = [
    "distance_km",
    "haversine_km",
    "route_circuity",
    "truck_capacity_ton",
    "cargo_tonnage",
    "load_ratio",
    "departure_hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_rush_hour",
    "is_wet_season",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "weather_severity",
    "rain_mm_per_hr",
    "visibility_km",
    "temperature_c",
    "warehouse_queue_min",
    "elevation_grade",
    "congestion_sensitivity",
    "rain_x_rush",
    "load_x_grade",
]

CATEGORICAL_FEATURES: List[str] = [
    "route_type",
    "truck_type",
    "weather_condition",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ALLOWED_CATEGORIES: Dict[str, List[str]] = {
    "route_type": ["urban_arterial", "toll_mixed", "toll_heavy"],
    "truck_type": list(TRUCK_CLASSES.keys()),
    "weather_condition": list(WEATHER_SEVERITY_MAP.keys()),
}

TARGET_COLUMN = "actual_duration_min"

# Physics-guided anchor: legacy static drive estimate + observed warehouse dock queue.
# Training models on residual = actual_duration_min - physics_anchor allows tree ensembles
# to extrapolate reliably across unseen long-haul distances in Spatial K-Fold CV.
ANCHOR_SPEED_KMH = 42.0


def compute_physics_anchor(df: pd.DataFrame) -> np.ndarray:
    """Compute linear physics anchor (drive baseline at 42 km/h + dock queue)."""
    drive_anchor = (df["distance_km"].to_numpy(dtype=float) / ANCHOR_SPEED_KMH) * 60.0
    queue = df["warehouse_queue_min"].to_numpy(dtype=float)
    return drive_anchor + queue


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build deterministic ColumnTransformer for linear or tree-based pipelines."""
    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        categories=[ALLOWED_CATEGORIES[c] for c in CATEGORICAL_FEATURES],
        handle_unknown="ignore",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_single_inference_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert an API prediction payload into a 1-row feature DataFrame matching training schema."""
    dest_hub_id = str(payload["destination_hub"])
    hub = HUB_BY_ID.get(dest_hub_id)

    distance_km = float(payload.get("distance_km") or (hub.typical_road_km if hub else 35.0))
    if payload.get("dest_lat") is not None and payload.get("dest_lon") is not None:
        hav_km = haversine_km(ORIGIN_HUB.lat, ORIGIN_HUB.lon, float(payload["dest_lat"]), float(payload["dest_lon"]))
        route_type = str(payload.get("route_type") or (hub.route_type if hub else "toll_mixed"))
        elevation_grade = float(payload.get("elevation_grade", hub.elevation_grade if hub else 0.10))
        congestion_sensitivity = float(payload.get("congestion_sensitivity", hub.congestion_sensitivity if hub else 1.15))
    elif hub is not None:
        hav_km = haversine_km(ORIGIN_HUB.lat, ORIGIN_HUB.lon, hub.lat, hub.lon)
        route_type = str(payload.get("route_type") or hub.route_type)
        elevation_grade = float(payload.get("elevation_grade", hub.elevation_grade))
        congestion_sensitivity = float(payload.get("congestion_sensitivity", hub.congestion_sensitivity))
    else:
        hav_km = max(distance_km / 1.28, 1.0)
        route_type = str(payload.get("route_type") or "toll_mixed")
        elevation_grade = float(payload.get("elevation_grade", 0.10))
        congestion_sensitivity = float(payload.get("congestion_sensitivity", 1.15))

    route_circuity = round(distance_km / max(hav_km, 1.0), 3)

    truck_type = str(payload.get("truck_type") or "Tronton_Wingbox")
    default_cap = TRUCK_CLASSES.get(truck_type, {"capacity_ton": 15.0})["capacity_ton"]
    truck_capacity_ton = float(payload.get("truck_capacity_ton") or default_cap)
    cargo_tonnage = float(payload.get("cargo_tonnage", truck_capacity_ton * 0.7))
    load_ratio = float(np.clip(cargo_tonnage / max(truck_capacity_ton, 0.5), 0.05, 1.15))

    departure_hour = int(payload.get("departure_hour", 9))
    departure_minute = int(payload.get("departure_minute", 0))
    day_of_week = int(payload.get("day_of_week", 2))
    month = int(payload.get("month", 12))
    is_weekend = int(payload.get("is_weekend", 1 if day_of_week >= 5 else 0))
    is_rush_hour = int(
        payload.get(
            "is_rush_hour",
            1 if (is_weekend == 0 and (7 <= departure_hour <= 9 or 16 <= departure_hour <= 19)) else 0,
        )
    )
    is_wet_season = int(month in (10, 11, 12, 1, 2, 3, 4))

    hour_float = departure_hour + departure_minute / 60.0
    hour_sin = round(math.sin(2.0 * math.pi * hour_float / 24.0), 5)
    hour_cos = round(math.cos(2.0 * math.pi * hour_float / 24.0), 5)
    dow_sin = round(math.sin(2.0 * math.pi * day_of_week / 7.0), 5)
    dow_cos = round(math.cos(2.0 * math.pi * day_of_week / 7.0), 5)

    weather_condition = str(payload.get("weather_condition", "clear")).strip().lower()
    if weather_condition not in WEATHER_SEVERITY_MAP:
        weather_condition = "cloudy"
    weather_severity = int(WEATHER_SEVERITY_MAP[weather_condition])

    default_rain = {
        "clear": 0.0,
        "cloudy": 0.1,
        "light_rain": 3.0,
        "moderate_rain": 9.5,
        "heavy_rain": 22.0,
        "storm": 42.0,
    }[weather_condition]
    rain_mm_per_hr = float(payload.get("rain_mm_per_hr", default_rain))

    default_vis = {
        "clear": 10.0,
        "cloudy": 8.8,
        "light_rain": 6.5,
        "moderate_rain": 4.6,
        "heavy_rain": 2.7,
        "storm": 1.4,
    }[weather_condition]
    visibility_km = float(payload.get("visibility_km", default_vis))
    temperature_c = float(payload.get("temperature_c", 28.5 if rain_mm_per_hr < 1 else 25.2))
    warehouse_queue_min = float(payload.get("warehouse_queue_min", hub.base_queue_min if hub else 18.0))

    row = {
        "distance_km": round(distance_km, 2),
        "haversine_km": round(hav_km, 2),
        "route_circuity": route_circuity,
        "truck_capacity_ton": round(truck_capacity_ton, 2),
        "cargo_tonnage": round(cargo_tonnage, 2),
        "load_ratio": round(load_ratio, 4),
        "departure_hour": departure_hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "is_wet_season": is_wet_season,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "weather_severity": weather_severity,
        "rain_mm_per_hr": round(rain_mm_per_hr, 2),
        "visibility_km": round(visibility_km, 2),
        "temperature_c": round(temperature_c, 1),
        "warehouse_queue_min": round(warehouse_queue_min, 2),
        "elevation_grade": elevation_grade,
        "congestion_sensitivity": congestion_sensitivity,
        "rain_x_rush": round(rain_mm_per_hr * is_rush_hour, 3),
        "load_x_grade": round(load_ratio * elevation_grade, 4),
        "route_type": route_type,
        "truck_type": truck_type,
        "weather_condition": weather_condition,
        "static_eta_min": round((distance_km / STATIC_BASELINE_SPEED_KMH) * 60.0, 2),
    }
    return pd.DataFrame([row])


def export_feature_schema() -> Dict[str, Any]:
    """Return serializable schema contract shared with FastAPI and verification scripts."""
    return {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_model_features": ALL_MODEL_FEATURES,
        "allowed_categories": ALLOWED_CATEGORIES,
        "target_column": TARGET_COLUMN,
        "residual_anchor_speed_kmh": ANCHOR_SPEED_KMH,
        "static_baseline_speed_kmh": STATIC_BASELINE_SPEED_KMH,
    }
