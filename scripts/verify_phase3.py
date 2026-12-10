"""Independent verification checks for LogiLA Phase 3 acceptance gates (GATES_PHASE3.md)."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_api() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        if r_health.status_code != 200:
            _fail(f"/health returned HTTP {r_health.status_code}")
        h = r_health.json()
        if not h.get("model_loaded") or h.get("holdout_mae_min", 99) >= 10.0:
            _fail(f"Unhealthy model state: {h}")
        if h.get("clean_trips_count", 0) < 10000:
            _fail(f"Clean trips below 10k: {h}")

        r_docs = client.get("/docs")
        if r_docs.status_code != 200 or "Swagger UI" not in r_docs.text:
            _fail("/docs Swagger UI missing or failed")

        r_openapi = client.get("/openapi.json")
        if r_openapi.status_code != 200:
            _fail("/openapi.json failed")
        paths = r_openapi.json().get("paths", {})
        for ep in ("/health", "/hubs", "/predict-eta", "/shipments", "/metrics/model"):
            if ep not in paths:
                _fail(f"OpenAPI missing endpoint {ep}")

    print(f"model={h['model_name']} mae={h['holdout_mae_min']} endpoints={len(paths)}")
    print("GATE_API_VERIFIED")


def check_predict() -> None:
    with TestClient(app) as client:
        normal_payload = {
            "origin_hub": "Cakung_HQ",
            "destination_hub": "Cikarang_Jababeka",
            "truck_type": "Tronton_Wingbox",
            "cargo_tonnage": 10.5,
            "departure_hour": 10,
            "day_of_week": 2,
            "weather_condition": "clear",
            "rain_mm_per_hr": 0.0,
            "warehouse_queue_min": 18.0,
        }
        severe_payload = {
            "origin_hub": "Cakung_HQ",
            "destination_hub": "Cikarang_Jababeka",
            "truck_type": "Tronton_Wingbox",
            "cargo_tonnage": 14.5,
            "departure_hour": 17,
            "day_of_week": 4,
            "weather_condition": "storm",
            "rain_mm_per_hr": 45.0,
            "warehouse_queue_min": 35.0,
        }

        r_norm = client.post("/predict-eta", json=normal_payload)
        r_sev = client.post("/predict-eta", json=severe_payload)
        if r_norm.status_code != 200 or r_sev.status_code != 200:
            _fail(f"Valid prediction failed: normal={r_norm.status_code}, severe={r_sev.status_code}")

        d_norm = r_norm.json()
        d_sev = r_sev.json()

        if d_sev["predicted_eta_minutes"] <= d_norm["predicted_eta_minutes"] + 15.0:
            _fail(
                f"Model sensitivity check failed: severe ({d_sev['predicted_eta_minutes']}) "
                f"not meaningfully slower than normal ({d_norm['predicted_eta_minutes']})"
            )

        # Negative control: unknown hub must return 422
        bad_hub = dict(normal_payload, destination_hub="NonExistent_Hub")
        r_bad = client.post("/predict-eta", json=bad_hub)
        if r_bad.status_code != 422:
            _fail(f"Unknown hub should return 422, got {r_bad.status_code}")

        # Negative control: invalid departure_hour must return 422
        bad_hour = dict(normal_payload, departure_hour=29)
        r_bad_hr = client.post("/predict-eta", json=bad_hour)
        if r_bad_hr.status_code != 422:
            _fail(f"Invalid hour should return 422, got {r_bad_hr.status_code}")

    print(
        f"normal_eta={d_norm['predicted_eta_minutes']}m severe_eta={d_sev['predicted_eta_minutes']}m "
        f"severe_risk={d_sev['sla_risk_level']} negative_controls=422"
    )
    print("GATE_PREDICT_VERIFIED")


def check_benchmark() -> None:
    report_path = PROJECT_ROOT / "backend" / "benchmark_report.json"
    if not report_path.exists():
        _fail(f"Missing latency benchmark report: {report_path}")

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    if rep.get("error_count", 1) != 0:
        _fail(f"Benchmark recorded errors: {rep.get('error_count')}")
    if rep.get("protocol", {}).get("measured_requests", 0) < 200:
        _fail("Benchmark ran fewer than 200 measured HTTP requests")

    http_ms = rep.get("http_roundtrip_ms", {})
    if http_ms.get("mean", 999) >= 500.0 or http_ms.get("p95", 999) >= 500.0:
        _fail(f"Latency exceeded 500 ms target: {http_ms}")
    if not rep.get("target_passed"):
        _fail("Benchmark target_passed is False")

    print(f"mean_ms={http_ms['mean']} p95_ms={http_ms['p95']} max_ms={http_ms['max']} rps={rep['throughput_rps']}")
    print("GATE_BENCHMARK_VERIFIED")


def check_frontend() -> None:
    home_html_path = PROJECT_ROOT / "frontend" / "index.html"
    home_css_path = PROJECT_ROOT / "frontend" / "home.css"
    home_js_path = PROJECT_ROOT / "frontend" / "home.js"
    app_html_path = PROJECT_ROOT / "frontend" / "app.html"
    app_css_path = PROJECT_ROOT / "frontend" / "styles.css"
    app_js_path = PROJECT_ROOT / "frontend" / "app.js"
    for p in (home_html_path, home_css_path, home_js_path, app_html_path, app_css_path, app_js_path):
        if not p.exists():
            _fail(f"Missing frontend asset: {p}")

    home_html = home_html_path.read_text(encoding="utf-8")
    home_css = home_css_path.read_text(encoding="utf-8")
    home_js = home_js_path.read_text(encoding="utf-8")
    app_html = app_html_path.read_text(encoding="utf-8")
    app_css = app_css_path.read_text(encoding="utf-8")
    app_js = app_js_path.read_text(encoding="utf-8")

    # Antislop R-02: no em-dashes in UI HTML or JS
    for label, content in (("index.html", home_html), ("home.js", home_js), ("app.html", app_html), ("app.js", app_js)):
        if "\u2014" in content:
            _fail(f"Em-dash character found in {label} (violates antislop R-02)")

    # Semantic landmarks & accessibility checks on Homepage and Dispatcher App
    for token in ('<html lang="id">', "<header", "<nav", "<main", "<footer", "<h1", 'href="/app"', 'href="/docs"'):
        if token not in home_html:
            _fail(f"Homepage HTML missing required semantic/control token: {token}")

    for token in ('<html lang="id">', "<header", "<nav", "<main", "<footer", "<h1", 'id="route-map"', 'href="/docs"'):
        if token not in app_html:
            _fail(f"App HTML missing required semantic/control token: {token}")

    for label, css in (("home.css", home_css), ("styles.css", app_css)):
        if "cursor: pointer" not in css or ":focus-visible" not in css or "prefers-reduced-motion" not in css:
            _fail(f"Frontend {label} missing required pointer/focus/reduced-motion rules")

    if "L.map(" not in app_js or '"/predict-eta"' not in app_js or '"/shipments?limit=25"' not in app_js:
        _fail("Frontend app.js missing Leaflet map or live FastAPI endpoint bindings")
    if "L.map(" not in home_js or '"/metrics/model"' not in home_js:
        _fail("Frontend home.js missing Leaflet preview map or metrics hydration")

    print(
        f"home_bytes={len(home_html)} app_bytes={len(app_html)} "
        f"css_bytes={len(home_css) + len(app_css)} js_bytes={len(home_js) + len(app_js)}"
    )
    print("GATE_FRONTEND_VERIFIED")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_e2e() -> None:
    port = _find_free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.perf_counter() + 20.0
        ready = False
        while time.perf_counter() < deadline:
            try:
                if httpx.get(f"{base}/health", timeout=2.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            _fail("Live uvicorn server failed to start within 20s")

        with httpx.Client(base_url=base, timeout=10.0) as client:
            r_home = client.get("/")
            r_app = client.get("/app")
            r_home_css = client.get("/static/home.css")
            r_home_js = client.get("/static/home.js")
            r_css = client.get("/static/styles.css")
            r_js = client.get("/static/app.js")
            r_hero = client.get("/static/assets/hero_highway.jpg")
            r_hub_img = client.get("/static/assets/hub_operations.jpg")
            r_hubs = client.get("/hubs")
            r_ship = client.get("/shipments?limit=15")
            r_ship_filtered = client.get("/shipments?corridor=corridor_east_industrial")
            r_met = client.get("/metrics/model")
            r_pred = client.post(
                "/predict-eta",
                json={
                    "origin_hub": "Cakung_HQ",
                    "destination_hub": "Bandung_Gedebage",
                    "truck_type": "Tronton_Wingbox",
                    "cargo_tonnage": 13.5,
                    "departure_hour": 7,
                    "day_of_week": 1,
                    "weather_condition": "light_rain",
                    "warehouse_queue_min": 22.0,
                },
            )

            for name, r in (
                ("/", r_home),
                ("/app", r_app),
                ("/static/home.css", r_home_css),
                ("/static/home.js", r_home_js),
                ("/static/styles.css", r_css),
                ("/static/app.js", r_js),
                ("/static/assets/hero_highway.jpg", r_hero),
                ("/static/assets/hub_operations.jpg", r_hub_img),
                ("/hubs", r_hubs),
                ("/shipments", r_ship),
                ("/shipments?corridor", r_ship_filtered),
                ("/metrics/model", r_met),
                ("/predict-eta", r_pred),
            ):
                if r.status_code != 200:
                    _fail(f"Live E2E {name} returned HTTP {r.status_code}")

            hubs = r_hubs.json()
            shipments = r_ship.json()
            met = r_met.json()
            pred = r_pred.json()

            if len(hubs) < 13:
                _fail(f"Expected >=13 hubs, got {len(hubs)}")
            if len(shipments) < 10:
                _fail(f"Expected >=10 live scored shipments, got {len(shipments)}")
            if met["winning_holdout_metrics"]["mae_min"] >= 10.0:
                _fail("Metrics endpoint reports MAE >= 10.0")
            if not met.get("latency_benchmark", {}).get("target_passed"):
                _fail("Metrics endpoint missing passing latency_benchmark")
            if pred["inference_latency_ms"] >= 500.0:
                _fail(f"Single E2E inference too slow: {pred['inference_latency_ms']} ms")

        print(f"hubs={len(hubs)} shipments={len(shipments)} e2e_bandung_eta={pred['predicted_eta_minutes']}m")
        print("GATE_E2E_VERIFIED")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify LogiLA Phase 3 acceptance gates.")
    parser.add_argument("--gate", required=True, choices=["api", "predict", "benchmark", "frontend", "e2e"])
    args = parser.parse_args()

    dispatch = {
        "api": check_api,
        "predict": check_predict,
        "benchmark": check_benchmark,
        "frontend": check_frontend,
        "e2e": check_e2e,
    }
    dispatch[args.gate]()


if __name__ == "__main__":
    main()
