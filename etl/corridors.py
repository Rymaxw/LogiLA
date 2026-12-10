"""Shared logistics network metadata for PT Kerja Bagus Mandiri (LogiLA).

Defines the Cakung Cilincing origin warehouse, 12 destination hubs across
5 spatial corridors in Jabodetabek & West Java, fleet truck classes, and
geospatial helpers used across ETL, ML, and the FastAPI/Leaflet prototype.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Hub:
    hub_id: str
    name: str
    corridor_group: str
    lat: float
    lon: float
    typical_road_km: float
    route_type: str  # urban_arterial | toll_mixed | toll_heavy
    base_speed_kmh: float
    congestion_sensitivity: float  # multiplier on rush-hour delay
    elevation_grade: float  # uphill resistance factor (0.0 flat -> 1.0 steep)
    base_queue_min: float  # typical loading/unloading dock queue


ORIGIN_HUB = Hub(
    hub_id="Cakung_HQ",
    name="Gudang Utama Cakung Cilincing (KBM)",
    corridor_group="origin_east_jakarta",
    lat=-6.1683,
    lon=106.9425,
    typical_road_km=0.0,
    route_type="urban_arterial",
    base_speed_kmh=30.0,
    congestion_sensitivity=1.0,
    elevation_grade=0.0,
    base_queue_min=15.0,
)

DESTINATION_HUBS: List[Hub] = [
    # Corridor 1: East Industrial (Bekasi - Cikarang - Karawang)
    Hub(
        hub_id="Bekasi_Tambun",
        name="Hub Distribusi Bekasi Tambun",
        corridor_group="corridor_east_industrial",
        lat=-6.2615,
        lon=107.0650,
        typical_road_km=21.5,
        route_type="toll_mixed",
        base_speed_kmh=39.0,
        congestion_sensitivity=1.28,
        elevation_grade=0.05,
        base_queue_min=16.0,
    ),
    Hub(
        hub_id="Cikarang_Jababeka",
        name="Kawasan Industri Cikarang Jababeka",
        corridor_group="corridor_east_industrial",
        lat=-6.2940,
        lon=107.1520,
        typical_road_km=34.8,
        route_type="toll_mixed",
        base_speed_kmh=44.0,
        congestion_sensitivity=1.22,
        elevation_grade=0.08,
        base_queue_min=22.0,
    ),
    Hub(
        hub_id="Karawang_KIIC",
        name="Kawasan Industri Karawang KIIC",
        corridor_group="corridor_east_industrial",
        lat=-6.3450,
        lon=107.2890,
        typical_road_km=54.2,
        route_type="toll_heavy",
        base_speed_kmh=53.0,
        congestion_sensitivity=1.10,
        elevation_grade=0.10,
        base_queue_min=24.0,
    ),
    # Corridor 2: North Port & Urban Logistics
    Hub(
        hub_id="Tanjung_Priok_Port",
        name="Terminal Kargo Pelabuhan Tanjung Priok",
        corridor_group="corridor_north_port",
        lat=-6.1045,
        lon=106.8805,
        typical_road_km=11.8,
        route_type="urban_arterial",
        base_speed_kmh=24.0,
        congestion_sensitivity=1.45,
        elevation_grade=0.0,
        base_queue_min=28.0,
    ),
    Hub(
        hub_id="Marunda_Center",
        name="Pergudangan Marunda Center",
        corridor_group="corridor_north_port",
        lat=-6.1120,
        lon=106.9760,
        typical_road_km=9.4,
        route_type="urban_arterial",
        base_speed_kmh=27.0,
        congestion_sensitivity=1.30,
        elevation_grade=0.0,
        base_queue_min=19.0,
    ),
    # Corridor 3: West Banten Corridor
    Hub(
        hub_id="Tangerang_Bitung",
        name="Hub Logistik Tangerang Bitung",
        corridor_group="corridor_west_banten",
        lat=-6.2240,
        lon=106.5650,
        typical_road_km=46.5,
        route_type="toll_mixed",
        base_speed_kmh=43.0,
        congestion_sensitivity=1.25,
        elevation_grade=0.06,
        base_queue_min=18.0,
    ),
    Hub(
        hub_id="Balaraja_Logistics",
        name="Sentra Kargo Balaraja",
        corridor_group="corridor_west_banten",
        lat=-6.2010,
        lon=106.4580,
        typical_road_km=59.0,
        route_type="toll_heavy",
        base_speed_kmh=52.0,
        congestion_sensitivity=1.08,
        elevation_grade=0.08,
        base_queue_min=20.0,
    ),
    Hub(
        hub_id="Serang_Cikande",
        name="Kawasan Industri Modern Cikande",
        corridor_group="corridor_west_banten",
        lat=-6.1860,
        lon=106.3510,
        typical_road_km=74.5,
        route_type="toll_heavy",
        base_speed_kmh=56.0,
        congestion_sensitivity=0.98,
        elevation_grade=0.10,
        base_queue_min=21.0,
    ),
    # Corridor 4: South Depok & Bogor Corridor
    Hub(
        hub_id="Depok_Cimanggis",
        name="Hub Distribusi Depok Cimanggis",
        corridor_group="corridor_south_bogor",
        lat=-6.3910,
        lon=106.8650,
        typical_road_km=31.2,
        route_type="toll_mixed",
        base_speed_kmh=40.0,
        congestion_sensitivity=1.26,
        elevation_grade=0.22,
        base_queue_min=15.0,
    ),
    Hub(
        hub_id="Bogor_Cibinong",
        name="Gudang Distribusi Bogor Cibinong",
        corridor_group="corridor_south_bogor",
        lat=-6.4820,
        lon=106.8420,
        typical_road_km=44.6,
        route_type="toll_mixed",
        base_speed_kmh=44.0,
        congestion_sensitivity=1.18,
        elevation_grade=0.38,
        base_queue_min=17.0,
    ),
    # Corridor 5: Intercity West Java (Purwakarta - Bandung)
    Hub(
        hub_id="Purwakarta_BIC",
        name="Bukit Indah City (BIC) Purwakarta",
        corridor_group="corridor_intercity_jabar",
        lat=-6.4450,
        lon=107.4560,
        typical_road_km=78.4,
        route_type="toll_heavy",
        base_speed_kmh=57.0,
        congestion_sensitivity=0.95,
        elevation_grade=0.45,
        base_queue_min=18.0,
    ),
    Hub(
        hub_id="Bandung_Gedebage",
        name="Dry Port & Hub Bandung Gedebage",
        corridor_group="corridor_intercity_jabar",
        lat=-6.9430,
        lon=107.6940,
        typical_road_km=142.0,
        route_type="toll_heavy",
        base_speed_kmh=58.0,
        congestion_sensitivity=1.02,
        elevation_grade=0.85,
        base_queue_min=24.0,
    ),
]

HUB_BY_ID: Dict[str, Hub] = {h.hub_id: h for h in DESTINATION_HUBS}

TRUCK_CLASSES: Dict[str, Dict[str, float]] = {
    "CDD_Box": {"capacity_ton": 4.5, "speed_factor": 1.04, "weight": 0.30},
    "Fuso_Box": {"capacity_ton": 8.0, "speed_factor": 0.99, "weight": 0.32},
    "Tronton_Wingbox": {"capacity_ton": 15.0, "speed_factor": 0.93, "weight": 0.26},
    "Trailer_40ft": {"capacity_ton": 24.0, "speed_factor": 0.87, "weight": 0.12},
}

# Valid Jabodetabek + West Java + Banten GPS bounding box
GPS_BOUNDS = {
    "lat_min": -7.35,
    "lat_max": -5.85,
    "lon_min": 105.85,
    "lon_max": 108.15,
}

# Static baseline speed (km/h) used by legacy manual spreadsheet rule (distance / avg fleet speed)
STATIC_BASELINE_SPEED_KMH = 36.0

WEATHER_SEVERITY_MAP: Dict[str, int] = {
    "clear": 0,
    "cloudy": 1,
    "light_rain": 2,
    "moderate_rain": 3,
    "heavy_rain": 4,
    "storm": 5,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def all_hubs_records() -> List[Dict[str, object]]:
    """Return origin + destination hubs as serializable dictionaries."""
    return [asdict(ORIGIN_HUB)] + [asdict(h) for h in DESTINATION_HUBS]


# Realistic Jabodetabek - West Java highway corridor polylines from Cakung HQ to each hub.
# Coordinates trace major tollways (JORR, Japek, Cipularang, Jagorawi, Jkt-Tangerang-Merak)
# and North Jakarta port arterials so map routes and truck positions follow real road networks.
ROUTE_WAYPOINTS: Dict[str, List[List[float]]] = {
    "Bekasi_Tambun": [
        [-6.1683, 106.9425],  # Cakung HQ
        [-6.2080, 106.9520],  # JORR Cakung
        [-6.2485, 106.9575],  # Simpang Susun Cikunir
        [-6.2555, 106.9990],  # Tol Japek Bekasi Barat
        [-6.2605, 107.0320],  # Bekasi Timur
        [-6.2615, 107.0650],  # Hub Bekasi Tambun
    ],
    "Cikarang_Jababeka": [
        [-6.1683, 106.9425],
        [-6.2080, 106.9520],
        [-6.2485, 106.9575],  # Cikunir
        [-6.2560, 107.0150],  # Bekasi
        [-6.2710, 107.0840],  # Cibitung
        [-6.2890, 107.1250],  # Cikarang Barat
        [-6.2940, 107.1520],  # Cikarang Jababeka
    ],
    "Karawang_KIIC": [
        [-6.1683, 106.9425],
        [-6.2080, 106.9520],
        [-6.2485, 106.9575],  # Cikunir
        [-6.2710, 107.0840],  # Cibitung
        [-6.3065, 107.1580],  # Cikarang Utama
        [-6.3340, 107.2350],  # Karawang Barat
        [-6.3450, 107.2890],  # Karawang KIIC
    ],
    "Tanjung_Priok_Port": [
        [-6.1683, 106.9425],  # Cakung HQ
        [-6.1435, 106.9435],  # Jl. Cakung Cilincing
        [-6.1240, 106.9255],  # Simpang Semper
        [-6.1150, 106.8990],  # Jl. Yos Sudarso / Enggano
        [-6.1045, 106.8805],  # Terminal Tanjung Priok
    ],
    "Marunda_Center": [
        [-6.1683, 106.9425],  # Cakung HQ
        [-6.1430, 106.9440],  # Jl. Cakung Cilincing Utara
        [-6.1205, 106.9535],  # KBN Marunda
        [-6.1120, 106.9760],  # Marunda Center
    ],
    "Tangerang_Bitung": [
        [-6.1683, 106.9425],  # Cakung HQ
        [-6.1630, 106.8780],  # Tol Wiyoto Wiyono / Sunter
        [-6.1695, 106.7920],  # Simpang Tomang
        [-6.1975, 106.7180],  # Karang Tengah / Tol Jkt-Tangerang
        [-6.2195, 106.6250],  # Karawaci
        [-6.2240, 106.5650],  # Tangerang Bitung
    ],
    "Balaraja_Logistics": [
        [-6.1683, 106.9425],
        [-6.1630, 106.8780],
        [-6.1695, 106.7920],  # Tomang
        [-6.2195, 106.6250],  # Karawaci
        [-6.2240, 106.5650],  # Bitung
        [-6.2160, 106.5090],  # Cikupa
        [-6.2010, 106.4580],  # Balaraja
    ],
    "Serang_Cikande": [
        [-6.1683, 106.9425],
        [-6.1630, 106.8780],
        [-6.1695, 106.7920],  # Tomang
        [-6.2195, 106.6250],  # Karawaci
        [-6.2240, 106.5650],  # Bitung
        [-6.2010, 106.4580],  # Balaraja
        [-6.1920, 106.4040],  # Tol Tangerang-Merak
        [-6.1860, 106.3510],  # Cikande Modern
    ],
    "Depok_Cimanggis": [
        [-6.1683, 106.9425],  # Cakung HQ
        [-6.2240, 106.9535],  # JORR Bintara
        [-6.2860, 106.9495],  # JORR Jatiasih
        [-6.3085, 106.8980],  # Simpang TMII / Jagorawi
        [-6.3520, 106.8850],  # Cibubur
        [-6.3910, 106.8650],  # Depok Cimanggis
    ],
    "Bogor_Cibinong": [
        [-6.1683, 106.9425],
        [-6.2240, 106.9535],
        [-6.2860, 106.9495],
        [-6.3085, 106.8980],  # TMII
        [-6.3910, 106.8650],  # Cimanggis
        [-6.4450, 106.8620],  # Citeureup
        [-6.4820, 106.8420],  # Bogor Cibinong
    ],
    "Purwakarta_BIC": [
        [-6.1683, 106.9425],
        [-6.2485, 106.9575],  # Cikunir
        [-6.2890, 107.1250],  # Cikarang
        [-6.3450, 107.2890],  # Karawang
        [-6.3970, 107.4290],  # Dawuan / Cikampek
        [-6.4450, 107.4560],  # BIC Purwakarta
    ],
    "Bandung_Gedebage": [
        [-6.1683, 106.9425],
        [-6.2485, 106.9575],  # Cikunir
        [-6.2890, 107.1250],  # Cikarang
        [-6.3450, 107.2890],  # Karawang
        [-6.4050, 107.4350],  # Dawuan / Tol Cipularang
        [-6.5350, 107.4320],  # Jatiluhur
        [-6.6780, 107.4380],  # Darangdan / KM 97
        [-6.8390, 107.4930],  # Padalarang
        [-6.9450, 107.5850],  # Tol Padaleunyi Kopo
        [-6.9560, 107.6410],  # Buah Batu
        [-6.9430, 107.6940],  # Dry Port Gedebage
    ],
}


def get_route_waypoints(hub_id: str) -> List[List[float]]:
    """Return highway corridor polyline coordinates from Cakung HQ to hub_id."""
    if hub_id in ROUTE_WAYPOINTS:
        return ROUTE_WAYPOINTS[hub_id]
    hub = HUB_BY_ID.get(hub_id)
    if hub is None:
        return [[ORIGIN_HUB.lat, ORIGIN_HUB.lon]]
    return [[ORIGIN_HUB.lat, ORIGIN_HUB.lon], [hub.lat, hub.lon]]


def interpolate_along_route(waypoints: List[List[float]], fraction: float) -> tuple[float, float]:
    """Interpolate a (lat, lon) coordinate at distance fraction in [0, 1] along a polyline."""
    if not waypoints:
        return (ORIGIN_HUB.lat, ORIGIN_HUB.lon)
    if len(waypoints) == 1 or fraction <= 0.0:
        return (waypoints[0][0], waypoints[0][1])
    if fraction >= 1.0:
        return (waypoints[-1][0], waypoints[-1][1])

    seg_lens = [
        haversine_km(waypoints[i][0], waypoints[i][1], waypoints[i + 1][0], waypoints[i + 1][1])
        for i in range(len(waypoints) - 1)
    ]
    total = sum(seg_lens)
    if total <= 0.0:
        return (waypoints[0][0], waypoints[0][1])

    target = total * fraction
    acc = 0.0
    for i, slen in enumerate(seg_lens):
        if acc + slen >= target and slen > 0.0:
            local_t = (target - acc) / slen
            lat = waypoints[i][0] + (waypoints[i + 1][0] - waypoints[i][0]) * local_t
            lon = waypoints[i][1] + (waypoints[i + 1][1] - waypoints[i][1]) * local_t
            return (round(lat, 5), round(lon, 5))
        acc += slen
    return (waypoints[-1][0], waypoints[-1][1])
