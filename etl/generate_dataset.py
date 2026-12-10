"""Generate a realistic synthetic logistics trip log for LogiLA (PT Kerja Bagus Mandiri).

Design principles:
- Covers 12 months of historical trips (2025-10-01 to 2026-09-30) from Cakung HQ
  to 12 Jabodetabek/West Java hubs across 5 spatial corridors.
- Models non-linear travel-time physics (corridor road type, weekday rush hour,
  wet-season rainfall x rush-hour interaction, truck tonnage x uphill grade,
  warehouse dock queues, long-haul driver rest) plus irreducible real-world noise.
- Intentionally injects realistic raw-log imperfections (duplicates, GPS drift/swaps,
  missing sensor/weather entries, string casing inconsistencies, impossible durations)
  so the ETL cleaning pipeline performs genuine data-quality remediation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from etl.corridors import DESTINATION_HUBS, ORIGIN_HUB, TRUCK_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "logistics_raw_trips.csv"


def _sample_departure_hours(rng: np.random.Generator, n: int) -> np.ndarray:
    """Realistic 3PL dispatch hour distribution with morning, midday, evening, and night shifts."""
    hour_weights = np.array(
        [
            0.015, 0.012, 0.010, 0.012, 0.025, 0.048,  # 00-05
            0.072, 0.088, 0.082, 0.064, 0.055, 0.052,  # 06-11
            0.048, 0.056, 0.060, 0.062, 0.068, 0.064,  # 12-17
            0.045, 0.028, 0.016, 0.012, 0.008, 0.008,  # 18-23
        ],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()
    return rng.choice(np.arange(24), size=n, p=hour_weights)


def _sample_weather(
    rng: np.random.Generator, months: np.ndarray, hours: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample Jabodetabek seasonal weather: wetter Oct-Apr and afternoon convective rain."""
    categories = np.array(["clear", "cloudy", "light_rain", "moderate_rain", "heavy_rain", "storm"])
    n = len(months)
    weather_cat = np.empty(n, dtype=object)
    rain_mm = np.zeros(n, dtype=float)
    visibility = np.zeros(n, dtype=float)
    temp_c = np.zeros(n, dtype=float)

    for i in range(n):
        is_wet_season = months[i] in (10, 11, 12, 1, 2, 3, 4)
        is_afternoon = 13 <= hours[i] <= 20
        if is_wet_season:
            probs = np.array([0.24, 0.26, 0.21, 0.15, 0.10, 0.04])
        else:
            probs = np.array([0.50, 0.27, 0.13, 0.06, 0.03, 0.01])
        if is_afternoon:
            # Afternoon convective showers more common in Jabodetabek/Bogor
            probs = probs * np.array([0.82, 0.95, 1.10, 1.22, 1.35, 1.45])
            probs /= probs.sum()

        cat = rng.choice(categories, p=probs)
        weather_cat[i] = cat

        if cat == "clear":
            rain_mm[i] = 0.0
            visibility[i] = float(np.clip(rng.normal(10.0, 0.6), 8.0, 12.0))
            temp_c[i] = float(np.clip(rng.normal(31.5 if 10 <= hours[i] <= 16 else 27.5, 1.6), 23.0, 36.5))
        elif cat == "cloudy":
            rain_mm[i] = float(np.clip(rng.exponential(0.15), 0.0, 0.6))
            visibility[i] = float(np.clip(rng.normal(8.8, 0.8), 6.5, 10.5))
            temp_c[i] = float(np.clip(rng.normal(29.2 if 10 <= hours[i] <= 16 else 26.5, 1.4), 22.5, 34.0))
        elif cat == "light_rain":
            rain_mm[i] = float(np.clip(rng.uniform(1.0, 5.0), 1.0, 5.0))
            visibility[i] = float(np.clip(rng.normal(6.5, 0.8), 4.5, 8.5))
            temp_c[i] = float(np.clip(rng.normal(26.8, 1.2), 22.0, 31.0))
        elif cat == "moderate_rain":
            rain_mm[i] = float(np.clip(rng.uniform(5.0, 15.0), 5.0, 15.0))
            visibility[i] = float(np.clip(rng.normal(4.6, 0.7), 2.8, 6.5))
            temp_c[i] = float(np.clip(rng.normal(25.6, 1.1), 21.5, 29.5))
        elif cat == "heavy_rain":
            rain_mm[i] = float(np.clip(rng.uniform(15.0, 35.0), 15.0, 35.0))
            visibility[i] = float(np.clip(rng.normal(2.7, 0.6), 1.2, 4.2))
            temp_c[i] = float(np.clip(rng.normal(24.7, 1.0), 21.0, 28.0))
        else:  # storm
            rain_mm[i] = float(np.clip(rng.uniform(35.0, 62.0), 35.0, 62.0))
            visibility[i] = float(np.clip(rng.normal(1.4, 0.4), 0.5, 2.5))
            temp_c[i] = float(np.clip(rng.normal(23.8, 0.9), 20.5, 27.0))

    return weather_cat, np.round(rain_mm, 2), np.round(visibility, 2), np.round(temp_c, 1)


def _rush_hour_intensity(hour: int, minute: int, day_of_week: int) -> float:
    """Smooth continuous rush-hour congestion curve (0.0 to ~1.25)."""
    t = hour + minute / 60.0
    is_weekend = day_of_week >= 5
    if is_weekend:
        # Weekend midday/late afternoon leisure traffic (lighter than weekday rush)
        midday = 0.35 * np.exp(-0.5 * ((t - 11.5) / 2.2) ** 2)
        evening = 0.42 * np.exp(-0.5 * ((t - 17.5) / 2.0) ** 2)
        return float(midday + evening)

    morning_peak = 0.95 * np.exp(-0.5 * ((t - 8.0) / 1.35) ** 2)
    evening_peak = 1.08 * np.exp(-0.5 * ((t - 17.75) / 1.45) ** 2)
    midday_base = 0.25 * np.exp(-0.5 * ((t - 13.0) / 2.2) ** 2)

    day_mult = 1.0
    if day_of_week == 0 and 6 <= hour <= 10:  # Monday morning surge
        day_mult = 1.12
    elif day_of_week == 4 and 15 <= hour <= 20:  # Friday evening surge
        day_mult = 1.18

    return float((morning_peak + evening_peak + midday_base) * day_mult)


def generate_raw_trips(n_base: int = 14800, seed: int = 20261210) -> pd.DataFrame:
    """Generate realistic synthetic logistics logs including raw data anomalies."""
    rng = np.random.default_rng(seed)

    # Hub dispatch frequency weights (busier industrial & port hubs)
    hub_weights = np.array([0.11, 0.14, 0.11, 0.12, 0.06, 0.10, 0.07, 0.05, 0.07, 0.06, 0.05, 0.06])
    hub_weights /= hub_weights.sum()
    hub_indices = rng.choice(len(DESTINATION_HUBS), size=n_base, p=hub_weights)

    truck_names = list(TRUCK_CLASSES.keys())
    truck_weights = np.array([TRUCK_CLASSES[k]["weight"] for k in truck_names])
    truck_choices = rng.choice(truck_names, size=n_base, p=truck_weights)

    # Random timestamps across 2025-10-01 .. 2026-09-30
    start_ts = pd.Timestamp("2025-10-01")
    day_offsets = rng.integers(0, 365, size=n_base)
    hours = _sample_departure_hours(rng, n_base)
    minutes = rng.integers(0, 60, size=n_base)
    timestamps = pd.to_datetime(start_ts) + pd.to_timedelta(day_offsets, unit="D") + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")

    months = timestamps.month.to_numpy()
    dows = timestamps.day_of_week.to_numpy()

    weather_cat, rain_mm, visibility_km, temp_c = _sample_weather(rng, months, hours)

    # Driver pool (45 realistic fleet drivers)
    driver_ids = [f"DRV-{i:03d}" for i in range(1, 46)]
    vehicle_ids = [f"B-{rng.integers(9000, 9999)}-KBM" for _ in range(60)]
    chosen_drivers = rng.choice(driver_ids, size=n_base)
    chosen_vehicles = rng.choice(vehicle_ids, size=n_base)

    records: List[Dict[str, object]] = []
    for i in range(n_base):
        hub = DESTINATION_HUBS[hub_indices[i]]
        truck_type = str(truck_choices[i])
        truck_spec = TRUCK_CLASSES[truck_type]
        cap = truck_spec["capacity_ton"]

        # Load utilization typically 35% - 98% of truck capacity
        load_ratio = float(np.clip(rng.beta(4.2, 2.0), 0.22, 1.02))
        tonnage = round(cap * load_ratio, 2)

        # Realistic GPS jitter around origin/destination docks (~50-250m)
        orig_lat = round(ORIGIN_HUB.lat + float(rng.normal(0.0, 0.0012)), 6)
        orig_lon = round(ORIGIN_HUB.lon + float(rng.normal(0.0, 0.0012)), 6)
        dest_lat = round(hub.lat + float(rng.normal(0.0, 0.0020)), 6)
        dest_lon = round(hub.lon + float(rng.normal(0.0, 0.0020)), 6)

        # Actual road distance varies slightly per detour/gate
        distance_km = round(float(hub.typical_road_km * rng.normal(1.0, 0.045)), 2)
        distance_km = max(distance_km, 4.0)

        rush_intensity = _rush_hour_intensity(int(hours[i]), int(minutes[i]), int(dows[i]))

        # Warehouse queue time (higher during morning/afternoon dispatch waves)
        wave_queue_bump = 8.0 if (6 <= hours[i] <= 10 or 15 <= hours[i] <= 18) and dows[i] < 5 else 0.0
        queue_min = float(np.clip(rng.gamma(shape=4.0, scale=(hub.base_queue_min + wave_queue_bump) / 4.0), 3.0, 75.0))

        # Effective speed physics (non-linear congestion x rain x load x grade)
        effective_speed = hub.base_speed_kmh * truck_spec["speed_factor"]
        congestion_drop = 1.0 / (1.0 + 0.42 * rush_intensity * hub.congestion_sensitivity)

        # Rain slows traffic sharply above 10 mm/hr, amplified during rush hour (puddles/flooding)
        rain_factor = 1.0 / (
            1.0
            + 0.011 * rain_mm[i]
            + 0.00028 * (rain_mm[i] ** 2)
            + 0.016 * rain_mm[i] * rush_intensity * (1.25 if hub.route_type == "urban_arterial" else 0.90)
        )

        # Heavy cargo on uphill grades slows truck speed
        load_grade_factor = 1.0 / (1.0 + 0.11 * load_ratio + 0.26 * (load_ratio ** 1.6) * hub.elevation_grade)

        realized_speed = max(effective_speed * congestion_drop * rain_factor * load_grade_factor, 8.5)
        drive_min = (distance_km / realized_speed) * 60.0

        # Long-haul mandatory rest stop (> 85 km)
        rest_min = float(rng.uniform(12.0, 22.0)) if distance_km > 85.0 else 0.0

        # Irreducible real-world road noise (traffic lights, toll booth variance, minor slowdowns)
        noise_sigma = 4.2 + 0.032 * distance_km + 0.09 * rain_mm[i] + 1.8 * rush_intensity
        natural_noise = float(rng.normal(0.0, noise_sigma))

        # Rare unpredictable road incident (~4.5% of trips: minor crash, roadwork, flood pocket)
        incident_delay = float(rng.uniform(9.0, 24.0)) if rng.random() < 0.045 else 0.0

        actual_duration_min = round(max(drive_min + queue_min + rest_min + natural_noise + incident_delay, 12.0), 2)

        records.append(
            {
                "trip_id": f"KBM-2026-{i + 1:06d}",
                "departure_timestamp": timestamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                "origin_hub": ORIGIN_HUB.hub_id,
                "destination_hub": hub.hub_id,
                "corridor_group": hub.corridor_group,
                "route_type": hub.route_type,
                "origin_lat": orig_lat,
                "origin_lon": orig_lon,
                "dest_lat": dest_lat,
                "dest_lon": dest_lon,
                "distance_km": distance_km,
                "truck_type": truck_type,
                "truck_capacity_ton": cap,
                "cargo_tonnage": tonnage,
                "driver_id": str(chosen_drivers[i]),
                "vehicle_id": str(chosen_vehicles[i]),
                "weather_condition": str(weather_cat[i]),
                "rain_mm_per_hr": float(rain_mm[i]),
                "visibility_km": float(visibility_km[i]),
                "temperature_c": float(temp_c[i]),
                "warehouse_queue_min": round(queue_min, 2),
                "actual_duration_min": actual_duration_min,
            }
        )

    df = pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Inject realistic raw-log imperfections (WBS 1.3.2 remediation scope)
    # ------------------------------------------------------------------
    n = len(df)

    # 1. GPS coordinate drift / sensor dropout (~2.6%): 0,0 or jumped outside Java
    gps_bad_idx = rng.choice(n, size=int(n * 0.026), replace=False)
    half = len(gps_bad_idx) // 2
    df.loc[gps_bad_idx[:half], ["dest_lat", "dest_lon"]] = [0.0, 0.0]
    df.loc[gps_bad_idx[half:], "dest_lat"] = rng.uniform(1.0, 5.5, size=len(gps_bad_idx) - half).round(6)

    # 2. Impossible durations (~2.4%): negative, zero, teleporting (<4 min), or unlogged overnight (>600 min)
    dur_bad_idx = rng.choice(n, size=int(n * 0.024), replace=False)
    split1 = len(dur_bad_idx) // 3
    split2 = 2 * len(dur_bad_idx) // 3
    df.loc[dur_bad_idx[:split1], "actual_duration_min"] = rng.uniform(-15.0, 0.0, size=split1).round(2)
    df.loc[dur_bad_idx[split1:split2], "actual_duration_min"] = rng.uniform(1.0, 3.8, size=split2 - split1).round(2)
    df.loc[dur_bad_idx[split2:], "actual_duration_min"] = rng.uniform(620.0, 1180.0, size=len(dur_bad_idx) - split2).round(2)

    # 3. Missing values across non-key sensor/API fields
    miss_weather = rng.choice(n, size=int(n * 0.038), replace=False)
    df.loc[miss_weather, ["weather_condition", "rain_mm_per_hr"]] = np.nan

    miss_tonnage = rng.choice(n, size=int(n * 0.030), replace=False)
    df.loc[miss_tonnage, "cargo_tonnage"] = np.nan

    miss_queue = rng.choice(n, size=int(n * 0.028), replace=False)
    df.loc[miss_queue, "warehouse_queue_min"] = np.nan

    miss_target = rng.choice(n, size=int(n * 0.015), replace=False)
    df.loc[miss_target, "actual_duration_min"] = np.nan

    # 4. String formatting noise in weather_condition (~4%)
    dirty_str_idx = rng.choice(df.index[df["weather_condition"].notna()], size=int(n * 0.04), replace=False)
    casing_variants = {
        "clear": "Clear ",
        "cloudy": " CLOUDY",
        "light_rain": "Light Rain",
        "moderate_rain": "Moderate-Rain",
        "heavy_rain": "Heavy Rain ",
        "storm": "STORM",
    }
    df.loc[dirty_str_idx, "weather_condition"] = df.loc[dirty_str_idx, "weather_condition"].map(
        lambda v: casing_variants.get(v, v)
    )

    # 5. Exact duplicate GPS ingestion retries (~2.2%)
    dup_rows = df.sample(n=int(n * 0.022), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle deterministically so anomalies and duplicates are distributed across the log
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate realistic synthetic logistics dataset for LogiLA.")
    parser.add_argument("--rows", type=int, default=14800, help="Base trip count before duplicates.")
    parser.add_argument("--seed", type=int, default=20261210, help="Random seed for reproducibility.")
    parser.add_argument("--output", type=Path, default=RAW_OUTPUT_PATH, help="Output CSV path.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_raw_trips(n_base=args.rows, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Generated raw logistics log: {len(df):,} rows -> {args.output}")


if __name__ == "__main__":
    main()
