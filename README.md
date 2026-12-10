# LogiLA (Logistics Live Action)

> **Prototipe PoC Tugas Besar Manajemen Proyek (Kelompok 1, S1 Sains Data, Telkom University)**  
> **Proyek:** Sistem Monitoring Logistik dan Prediksi *Estimated Time of Arrival* (ETA) Terintegrasi Berbasis Machine Learning  
> **Studi Kasus:** PT Kerja Bagus Mandiri (3PL & Distribusi Kargo, Cakung Cilincing, Jakarta Timur)

---

## 1. Ringkasan Hasil Terukur

| Area WBS | Target | Hasil Terukur | Status |
| :--- | :--- | :--- | :---: |
| **1.3 Data & ETL** | `>= 10.000` log bersih | `15.125` raw -> **`13.849` log bersih** (`91.56%`, `0` null, 46 fitur, SQLite staging) | PASS |
| **1.4 Pemodelan ML** | Hold-out `MAE < 10 menit` | **`LightGBM_Optuna`**: Hold-out **MAE `7.28 menit`**, RMSE `10.29`, R² `0.9705` (reduksi error **`82.69%`** vs aturan statis `42.08 menit`) | PASS |
| **1.5 Latensi API** | `< 500 ms` per request | 250 request HTTP live: mean **`2.61 ms`**, **p95 `2.76 ms`**, max `3.01 ms`, `0` error | PASS |
| **1.5 Dashboard & Peta** | Peta Leaflet + ETA real-time | Homepage (`/`), Dashboard Armada Live + Simulasi ETA + CRUD Pengiriman & Lokasi Hub (`/app`), Swagger UI (`/docs`) | PASS |

### Perbandingan Model (5-Fold Spatial GroupKFold & Hold-out)

| Model | Spatial CV MAE | Hold-out MAE | Hold-out RMSE | Hold-out R² |
| :--- | :---: | :---: | :---: | :---: |
| Static Rule Baseline (36 km/jam) | 41.54 mnt | 42.08 mnt | 54.67 | 0.1682 |
| Linear Regression | 13.41 mnt | 11.23 mnt | 17.64 | 0.9134 |
| Random Forest | 13.86 mnt | 8.40 mnt | 12.32 | 0.9578 |
| XGBoost Default | 12.65 mnt | 7.33 mnt | 10.44 | 0.9697 |
| LightGBM Default | 11.94 mnt | 7.33 mnt | 10.46 | 0.9696 |
| XGBoost + Optuna | 11.99 mnt | 7.36 mnt | 10.59 | 0.9688 |
| **LightGBM + Optuna (Terpilih)** | **11.72 mnt** | **7.28 mnt** | **10.29** | **0.9705** |

---

## 2. Fitur Utama Prototipe

- **Homepage (`/`)**: Ringkasan operasional, metrik terukur live dari backend, split pratinjau `[ IN ACTION ]` dengan peta gelap Esri Jabodetabek & akordeon interaktif, serta akses langsung ke koridor simulasi.
- **Armada Live & CRUD Pengiriman (`/app`)**: Daftar armada unik diurutkan berdasarkan urgensi risiko SLA (`Berisiko`, `Pantau`, `Lancar`), pencarian & filter koridor, kartu detail armada melayang, serta tambah/edit/hapus pengiriman tersimpan di SQLite (`active_dispatches`) dengan prediksi ETA otomatis.
- **Simulasi ETA (`/app#simulasi`)**: Uji skenario cepat maupun kustom (hub tujuan, jenis truk, tonase muatan, jam berangkat, cuaca, antrean bongkar gudang) lengkap dengan rentang kemungkinan dan saran operasional.
- **CRUD Lokasi Hub & Pilih Koordinat di Peta (`/app` tab Lokasi)**: Tambah, edit, dan hapus lokasi tujuan baru langsung dengan klik peta Leaflet (otomatis mengisi koordinat & estimasi jarak jalan); hub baru langsung bisa diprediksi ETA-nya tanpa retrain model.
- **OpenAPI / Swagger UI (`/docs`)**: Dokumentasi endpoint interaktif untuk seluruh API (`GET/POST/PUT/DELETE /hubs`, `GET/POST/PUT/DELETE /shipments`, `POST /predict-eta`, `GET /health`, `GET /metrics/model`).

---

## 3. Cara Menjalankan Secara Lokal

### Prasyarat
- Python 3.11 atau 3.12

### Instalasi & Jalankan Server
```bash
git clone https://github.com/Rymaxw/LogiLA.git
cd LogiLA

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Buka di browser:
- **Homepage LogiLA:** `http://127.0.0.1:8000`
- **Dashboard Operasional (`/app`):** `http://127.0.0.1:8000/app`
- **Swagger UI (`/docs`):** `http://127.0.0.1:8000/docs`

### Menjalankan Ulang Pipeline ETL, Training ML, & Benchmark (Opsional)
Model (`ml/artifacts/model_eta.joblib`) dan database SQLite (`data/processed/logila_staging.db`) sudah tersedia siap pakai. Jika ingin mereproduksi dari awal:

```bash
# 1. Pipeline ETL + SQLite staging (WBS 1.3)
python -m etl.run_etl

# 2. EDA + 4 grafik diagnostik (WBS 1.4.1)
python -m ml.eda

# 3. Training 7 model + 5-Fold Spatial CV + Optuna + Stress Test (WBS 1.4.2-1.4.7)
python -m ml.train_evaluate

# 4. Benchmark latensi live HTTP (WBS 1.5.4)
python -m backend.benchmark_latency
```

---

## 4. Struktur Folder

```text
LogiLA/
├── backend/                  # FastAPI microservice, Pydantic schemas, & latency benchmark
├── data/
│   ├── raw/                  # Dataset mentah sintetis-realistis (15.125 log + anomali)
│   ├── processed/            # Dataset bersih (13.849 log) + logila_staging.db (SQLite)
│   └── data_dictionary.md    # Kamus data & profil kualitas ETL (WBS 1.3.4)
├── docs/
│   ├── LogiLA_UI.figcraft    # Mockup UI 4 frame (Homepage, Armada Live, Simulasi ETA)
│   └── design.md             # Spesifikasi sistem desain terukur
├── etl/                      # Koridor Jabodetabek-Jabar, generator data, cleaning, & ETL
├── frontend/                 # Homepage (/), Dispatcher App (/app), assets, & Leaflet lokal
├── ml/
│   ├── features.py           # Skema fitur & physics-guided residual anchor
│   ├── eda.py                # Analisis eksplorasi & grafik diagnostik
│   ├── train_evaluate.py     # Spatial K-Fold CV, baseline, ensemble, Optuna, & stress test
│   └── artifacts/            # model_eta.joblib, metrics_report.json, plots/ (9 PNG)
├── scripts/                  # Skrip verifikasi gate per tahap (Phase 1, 2, 3)
└── requirements.txt
```
