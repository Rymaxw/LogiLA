"""Live HTTP latency benchmark for LogiLA FastAPI inference endpoint (WBS 1.5.4).

Measures real end-to-end HTTP round-trip latency (warmup + 250 varied POST /predict-eta calls)
against a live local uvicorn server, records hardware metadata, and saves
backend/benchmark_report.json for Quality Control evidence (< 500 ms target).

Run:
    .venv/bin/python -m backend.benchmark_latency
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_REPORT_PATH = PROJECT_ROOT / "backend" / "benchmark_report.json"

SCENARIO_PAYLOADS: List[Dict[str, Any]] = [
    {
        "origin_hub": "Cakung_HQ",
        "destination_hub": "Cikarang_Jababeka",
        "truck_type": "Tronton_Wingbox",
        "cargo_tonnage": 12.2,
        "departure_hour": 8,
        "day_of_week": 1,
        "weather_condition": "clear",
        "warehouse_queue_min": 20.0,
    },
    {
        "origin_hub": "Cakung_HQ",
        "destination_hub": "Tanjung_Priok_Port",
        "truck_type": "Trailer_40ft",
        "cargo_tonnage": 20.5,
        "departure_hour": 17,
        "day_of_week": 4,
        "weather_condition": "heavy_rain",
        "rain_mm_per_hr": 24.5,
        "warehouse_queue_min": 32.0,
    },
    {
        "origin_hub": "Cakung_HQ",
        "destination_hub": "Bandung_Gedebage",
        "truck_type": "Tronton_Wingbox",
        "cargo_tonnage": 13.8,
        "departure_hour": 6,
        "day_of_week": 2,
        "weather_condition": "moderate_rain",
        "rain_mm_per_hr": 10.0,
        "warehouse_queue_min": 24.0,
    },
    {
        "origin_hub": "Cakung_HQ",
        "destination_hub": "Tangerang_Bitung",
        "truck_type": "Fuso_Box",
        "cargo_tonnage": 6.4,
        "departure_hour": 13,
        "day_of_week": 5,
        "weather_condition": "cloudy",
        "warehouse_queue_min": 16.0,
    },
    {
        "origin_hub": "Cakung_HQ",
        "destination_hub": "Bogor_Cibinong",
        "truck_type": "CDD_Box",
        "cargo_tonnage": 3.9,
        "departure_hour": 18,
        "day_of_week": 3,
        "weather_condition": "storm",
        "rain_mm_per_hr": 44.0,
        "warehouse_queue_min": 19.0,
    },
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout_s: float = 20.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {base_url}: {last_err}")


def run_benchmark(n_requests: int = 250, warmup: int = 20, base_url: str | None = None) -> Dict[str, Any]:
    proc = None
    try:
        if base_url is None:
            port = _find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        health = _wait_for_health(base_url)

        http_latencies_ms: List[float] = []
        server_latencies_ms: List[float] = []
        errors = 0

        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            # Warmup phase (not counted in measured distribution)
            for i in range(warmup):
                r = client.post("/predict-eta", json=SCENARIO_PAYLOADS[i % len(SCENARIO_PAYLOADS)])
                if r.status_code != 200:
                    raise RuntimeError(f"Warmup failed with HTTP {r.status_code}: {r.text}")

            # Measured sequential HTTP round-trip benchmark
            t_total_start = time.perf_counter()
            for i in range(n_requests):
                payload = SCENARIO_PAYLOADS[i % len(SCENARIO_PAYLOADS)]
                t0 = time.perf_counter()
                r = client.post("/predict-eta", json=payload)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if r.status_code == 200:
                    http_latencies_ms.append(dt_ms)
                    server_latencies_ms.append(float(r.json()["inference_latency_ms"]))
                else:
                    errors += 1
            total_wall_s = time.perf_counter() - t_total_start

        arr = np.asarray(http_latencies_ms, dtype=float)
        srv = np.asarray(server_latencies_ms, dtype=float)

        report: Dict[str, Any] = {
            "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "endpoint": "POST /predict-eta",
                "mode": "sequential_http_roundtrip_local_uvicorn",
                "warmup_requests": warmup,
                "measured_requests": n_requests,
                "scenario_variants": len(SCENARIO_PAYLOADS),
                "target_threshold_ms": 500.0,
            },
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python_version": platform.python_version(),
                "model_name": health["model_name"],
                "model_version": health["model_version"],
            },
            "http_roundtrip_ms": {
                "min": round(float(arr.min()), 2),
                "mean": round(float(arr.mean()), 2),
                "p50": round(float(np.quantile(arr, 0.50)), 2),
                "p95": round(float(np.quantile(arr, 0.95)), 2),
                "p99": round(float(np.quantile(arr, 0.99)), 2),
                "max": round(float(arr.max()), 2),
            },
            "server_inference_ms": {
                "mean": round(float(srv.mean()), 2),
                "p50": round(float(np.quantile(srv, 0.50)), 2),
                "p95": round(float(np.quantile(srv, 0.95)), 2),
                "max": round(float(srv.max()), 2),
            },
            "throughput_rps": round(len(http_latencies_ms) / max(total_wall_s, 1e-6), 2),
            "error_count": errors,
            "target_passed": bool(errors == 0 and float(np.quantile(arr, 0.95)) < 500.0 and float(arr.max()) < 500.0),
        }

        BENCHMARK_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"Benchmark complete ({n_requests} HTTP reqs): "
            f"mean={report['http_roundtrip_ms']['mean']} ms | "
            f"p50={report['http_roundtrip_ms']['p50']} ms | "
            f"p95={report['http_roundtrip_ms']['p95']} ms | "
            f"max={report['http_roundtrip_ms']['max']} ms | "
            f"target < 500 ms: {'PASS' if report['target_passed'] else 'FAIL'}"
        )
        return report
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LogiLA FastAPI inference latency (WBS 1.5.4).")
    parser.add_argument("--requests", type=int, default=250)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--url", type=str, default=None, help="Optional running server URL.")
    args = parser.parse_args()
    run_benchmark(n_requests=args.requests, warmup=args.warmup, base_url=args.url)


if __name__ == "__main__":
    main()
