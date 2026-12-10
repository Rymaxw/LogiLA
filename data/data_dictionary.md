---
title: Data Dictionary & Data Quality Profile — LogiLA
tags: [manpro, logila, data-dictionary, etl, wbs-1.3]
parent: "[[Knowledge-Tubes-Manajemen Proyek]]"
updated: 2026-12-10
---

# Data Dictionary & Profil Kualitas Data — LogiLA (WBS 1.3.4)

> **Navigasi Vault:** [[Welcome|Dashboard]] > [[Manajemen Proyek]] > [[Knowledge-Tubes-Manajemen Proyek]] > LogiLA Data Dictionary  
> **Sumber Data:** Dataset sintetis-realistis sandbox untuk studi kasus fiksi **PT Kerja Bagus Mandiri** (periode log historis 1 Oktober 2025 – 30 September 2026, origin `Cakung_HQ` ke 12 hub tujuan pada 5 koridor Jabodetabek–Jawa Barat).  
> **Skrip Sumber:** `etl/generate_dataset.py`, `etl/clean_data.py` (WBS 1.3.2), & `etl/run_etl.py` (WBS 1.3.3–1.3.7)  
> **Staging Database:** `data/processed/logila_staging.db` (tabel: `hubs`, `raw_trips`, `clean_trips`, `etl_runs`)

---

## 1. Ringkasan Profil Kualitas Data (Hasil Terukur ETL)

| Metrik Kualitas Data | Nilai Terukur | Keterangan |
| :--- | :---: | :--- |
| **Total Log Mentah (`raw_trips`)** | **15,125** baris | Memuat anomali GPS, duplikat retry, missing values, inkonsistensi string, & outlier durasi |
| **Total Log Bersih (`clean_trips`)** | **13,849** baris | **91.56%** retained — melampaui target WBS 1.3.1 (≥ 10.000 log) |
| **Total Kolom Analitik** | **46** kolom | 22 kolom dasar + 3 flag imputasi + 21 fitur rekayasa spasial-temporal & baseline |
| **Duplikat `trip_id` Dihapus** | 325 baris | Deduplikasi deterministik (`keep="first"` setelah pengurutan `trip_id`) |
| **Anomali GPS Drift Dihapus** | 384 baris | Koordinat di luar bounding box Jabodetabek–Jabar (`lat [-7.35, -5.85]`, `lon [105.85, 108.15]`) |
| **Target Durasi Kosong Dihapus** | 219 baris | Baris dengan `actual_duration_min` kosong tidak diimputasi untuk menghindari bias label |
| **Anomali Durasi / Kecepatan Dihapus** | 348 baris | Durasi ≤ 0, < 8 menit, > 540 menit, atau kecepatan tersirat di luar 4–110 km/jam |
| **Imputasi Cuaca & Curah Hujan** | 527 baris | Normalisasi string + imputasi mode/median (`weather_was_imputed = 1`) |
| **Imputasi Tonase Muatan** | 416 baris | Median per `truck_type` (`tonnage_was_imputed = 1`) |
| **Imputasi Antrean Gudang** | 381 baris | Median per `destination_hub` (`queue_was_imputed = 1`) |
| **Null Tersisa di Dataset Bersih** | **0** sel | Siap langsung untuk tahap pemodelan ML (WBS 1.4) |
| **Ringkasan `actual_duration_min`** | Min 21.23 \| Median 102.05 \| Mean 115.11 \| P95 251.67 \| Max 528.23 menit | Distribusi mencerminkan rute pendek pelabuhan hingga antar-kota Bandung |
| **MAE Metode Statis Lama (36.0 km/jam)** | **41.65** menit | Selaras dengan asumsi masalah bisnis deviasi 35–45 menit pada Project Charter |
| **SHA-256 `logistics_clean_trips.csv`** | `79892921a57046686e481c5c74f1bac16b644221055b7973d8973c7fc827cd5d` | Diverifikasi deterministik pada eksekusi ulang ETL |

### Distribusi Koridor Spasial (Untuk Spatial K-Fold CV — WBS 1.4.2)

| `corridor_group` | Jumlah Trip Bersih | Hub Tujuan |
| :--- | :---: | :--- |
| `corridor_east_industrial` | 4,923 | Bekasi Tambun, Cikarang Jababeka, Karawang KIIC |
| `corridor_west_banten` | 3,094 | Tangerang Bitung, Balaraja Logistics, Serang Cikande |
| `corridor_north_port` | 2,468 | Tanjung Priok Port, Marunda Center |
| `corridor_south_bogor` | 1,829 | Depok Cimanggis, Bogor Cibinong |
| `corridor_intercity_jabar` | 1,535 | Purwakarta BIC, Bandung Gedebage |

---

## 2. Kamus Data Lengkap (46 Kolom `clean_trips`)

### A. Identitas, Rute, & Koordinat Spasial
| Kolom | Tipe | Satuan / Domain | Asal & Aturan Kualitas |
| :--- | :--- | :--- | :--- |
| `trip_id` | string | `KBM-2026-XXXXXX` | ID unik perjalanan; primary key setelah deduplikasi. |
| `departure_timestamp` | datetime | `YYYY-MM-DD HH:MM:SS` | Waktu keberangkatan truk dari gudang asal. |
| `origin_hub` | string | `Cakung_HQ` | Kode gudang asal PT Kerja Bagus Mandiri (Jakarta Timur). |
| `destination_hub` | string | 12 kode hub | Kode hub tujuan distribusi kargo. |
| `corridor_group` | string | 5 koridor spasial | Kelompok koridor geografis untuk validasi Spatial K-Fold. |
| `route_type` | string | `urban_arterial`, `toll_mixed`, `toll_heavy` | Klasifikasi dominasi jalan pada rute tujuan. |
| `origin_lat` | float | derajat (WGS84) | Lintang titik keberangkatan (terfilter bounding box Jabodetabek–Jabar). |
| `origin_lon` | float | derajat (WGS84) | Bujur titik keberangkatan. |
| `dest_lat` | float | derajat (WGS84) | Lintang titik tujuan (noise 0,0 & drift luar Jawa dihapus). |
| `dest_lon` | float | derajat (WGS84) | Bujur titik tujuan. |
| `distance_km` | float | km | Jarak jalan riil perjalanan (tervalidasi 3–220 km). |
| `haversine_km` | float | km | Jarak garis lurus (great-circle) hasil perhitungan Haversine dari koordinat. |
| `route_circuity` | float | rasio (`>= 1.0`) | Rasio `distance_km / haversine_km` yang mengukur kelokan jalan riil. |
| `elevation_grade` | float | indeks `0.0 – 1.0` | Profil tanjakan koridor (datar di pesisir utara hingga curam ke Bogor/Bandung). |
| `congestion_sensitivity` | float | faktor pengali | Sensitivitas koridor terhadap kemacetan jam sibuk. |

### B. Armada, Pengemudi, & Muatan Kargo
| Kolom | Tipe | Satuan / Domain | Asal & Aturan Kualitas |
| :--- | :--- | :--- | :--- |
| `truck_type` | string | `CDD_Box`, `Fuso_Box`, `Tronton_Wingbox`, `Trailer_40ft` | Kelas armada truk pengangkut. |
| `truck_capacity_ton` | float | ton | Kapasitas angkut maksimum per kelas truk (4.5 – 24.0 ton). |
| `cargo_tonnage` | float | ton | Berat muatan aktual; nilai kosong diimputasi median per `truck_type`. |
| `load_ratio` | float | rasio (`0.05 – 1.15`) | Utilisasi beban `cargo_tonnage / truck_capacity_ton`. |
| `load_x_grade` | float | fitur interaksi | Interaksi `load_ratio * elevation_grade` (penalti beban berat di tanjakan). |
| `driver_id` | string | `DRV-001` .. `DRV-045` | ID pengemudi armada (metadata operasional, bukan fitur prediksi langsung). |
| `vehicle_id` | string | `B-XXXX-KBM` | Nomor pelat kendaraan simulasi (metadata operasional). |
| `warehouse_queue_min` | float | menit | Durasi antrean bongkar-muat di dock gudang; kosong diimputasi median per `destination_hub`. |

### C. Fitur Temporal & Siklus Waktu
| Kolom | Tipe | Satuan / Domain | Asal & Aturan Kualitas |
| :--- | :--- | :--- | :--- |
| `departure_hour` | int | `0 – 23` | Jam keberangkatan dari `departure_timestamp`. |
| `departure_minute` | int | `0 – 59` | Menit keberangkatan. |
| `day_of_week` | int | `0` (Senin) – `6` (Minggu) | Hari dalam minggu (`dt.day_of_week`). |
| `month` | int | `1 – 12` | Bulan kalender keberangkatan. |
| `is_weekend` | int | `0` / `1` | Bernilai `1` untuk Sabtu–Minggu (`day_of_week >= 5`). |
| `is_rush_hour` | int | `0` / `1` | Bernilai `1` pada hari kerja pukul 07–09 atau 16–19 WIB. |
| `is_wet_season` | int | `0` / `1` | Bernilai `1` pada musim hujan Jabodetabek (Okt–Apr). |
| `hour_sin` | float | `[-1, 1]` | Transformasi siklikal sinus jam keberangkatan. |
| `hour_cos` | float | `[-1, 1]` | Transformasi siklikal kosinus jam keberangkatan. |
| `dow_sin` | float | `[-1, 1]` | Transformasi siklikal sinus hari dalam minggu. |
| `dow_cos` | float | `[-1, 1]` | Transformasi siklikal kosinus hari dalam minggu. |

### D. Fitur Cuaca & Interaksi Kemacetan (WBS 1.3.6)
| Kolom | Tipe | Satuan / Domain | Asal & Aturan Kualitas |
| :--- | :--- | :--- | :--- |
| `weather_condition` | string | `clear`, `cloudy`, `light_rain`, `moderate_rain`, `heavy_rain`, `storm` | Kondisi cuaca ternormalisasi (casing/spasi kotor diperbaiki, kosong diimputasi `cloudy`). |
| `weather_severity` | int | `0 – 5` | Skala ordinal keparahan cuaca (`clear=0` hingga `storm=5`). |
| `rain_mm_per_hr` | float | mm/jam | Intensitas curah hujan; kosong diimputasi median per kategori cuaca. |
| `visibility_km` | float | km | Jarak pandang jalanan; kosong diimputasi median global. |
| `temperature_c` | float | °C | Suhu udara sekitar saat keberangkatan. |
| `rain_x_rush` | float | fitur interaksi | Interaksi `rain_mm_per_hr * is_rush_hour` (efek genangan & kemacetan jam sibuk). |

### E. Flag Audit Imputasi, Baseline, & Variabel Target
| Kolom | Tipe | Satuan / Domain | Asal & Aturan Kualitas |
| :--- | :--- | :--- | :--- |
| `weather_was_imputed` | int | `0` / `1` | Menandai baris yang data cuacanya hasil imputasi ETL. |
| `tonnage_was_imputed` | int | `0` / `1` | Menandai baris yang `cargo_tonnage`-nya hasil imputasi ETL. |
| `queue_was_imputed` | int | `0` / `1` | Menandai baris yang `warehouse_queue_min`-nya hasil imputasi ETL. |
| `static_eta_min` | float | menit | Estimasi manual lama `distance_km / 36.0 * 60` untuk pembanding bisnis. |
| `static_abs_error_min` | float | menit | Galat absolut metode statis `|actual_duration_min - static_eta_min|`. |
| `actual_duration_min` | float | menit | **Variabel Target (y):** durasi aktual perjalanan hingga selesai bongkar-muat (8–540 menit). |
