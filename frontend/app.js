(() => {
  "use strict";

  const ORIGIN_COORDS = { lat: -6.1683, lon: 106.9425 };

  const WEATHER_LABEL = {
    clear: "Cerah",
    cloudy: "Berawan",
    light_rain: "Hujan Ringan",
    moderate_rain: "Hujan Sedang",
    heavy_rain: "Hujan Deras",
    storm: "Badai",
  };

  const WEATHER_RAIN_MM = {
    clear: 0,
    cloudy: 0.2,
    light_rain: 4,
    moderate_rain: 12,
    heavy_rain: 22,
    storm: 40,
  };

  const TRUCK_LABEL = {
    CDD_Box: "CDD Box",
    Fuso_Box: "Fuso Box",
    Tronton_Wingbox: "Tronton Wingbox",
    Trailer_40ft: "Trailer 40ft",
  };

  const TRUCK_CAP = {
    CDD_Box: 4.5,
    Fuso_Box: 8,
    Tronton_Wingbox: 15,
    Trailer_40ft: 24,
  };

  const CORRIDOR_SHORT = {
    corridor_east_industrial: "Timur",
    corridor_west_banten: "Barat",
    corridor_north_port: "Utara",
    corridor_south_bogor: "Selatan",
    corridor_intercity_jabar: "Antarkota Jabar",
  };

  const PRESETS = {
    cikarang_rain: {
      destination_hub: "Cikarang_Jababeka",
      truck_type: "Tronton_Wingbox",
      cargo_tonnage: 12.4,
      departure_time: "17:15",
      weather_condition: "heavy_rain",
      warehouse_queue_min: 22,
      day_of_week: 2,
    },
    priok_peak: {
      destination_hub: "Tanjung_Priok_Port",
      truck_type: "Trailer_40ft",
      cargo_tonnage: 20.5,
      departure_time: "08:00",
      weather_condition: "moderate_rain",
      warehouse_queue_min: 35,
      day_of_week: 0,
    },
    bandung_heavy: {
      destination_hub: "Bandung_Gedebage",
      truck_type: "Tronton_Wingbox",
      cargo_tonnage: 14.0,
      departure_time: "07:30",
      weather_condition: "light_rain",
      warehouse_queue_min: 20,
      day_of_week: 4,
    },
  };

  const RISK_ORDER = { HIGH_RISK: 0, WATCH: 1, ON_TRACK: 2 };
  const RISK_TEXT = { HIGH_RISK: "Berisiko", WATCH: "Pantau", ON_TRACK: "Lancar" };
  const RISK_BADGE = { HIGH_RISK: "Berisiko SLA", WATCH: "Perlu Pantau", ON_TRACK: "Lancar" };
  const RISK_COLOR = { HIGH_RISK: "#B91C1C", WATCH: "#B45309", ON_TRACK: "#15803D" };

  const state = {
    tab: "armada",
    hubs: [],
    shipments: [],
    selectedTripId: null,
    riskFilter: "ALL",
    corridorFilter: "ALL",
    searchQuery: "",
    hubSearchQuery: "",
    basemap: "esri",
    lastSimResult: null,
    pickingHubLocation: false,
    pendingDelete: null,
  };

  let map = null;
  let tileLayer = null;
  let fleetLayer = null;
  let activeRouteLayer = null;
  let pickMarker = null;
  let toastTimer = null;

  function haversineKm(lat1, lon1, lat2, lon2) {
    const rad = Math.PI / 180;
    const dLat = (lat2 - lat1) * rad;
    const dLon = (lon2 - lon1) * rad;
    const a =
      Math.sin(dLat / 2) ** 2 +
      Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dLon / 2) ** 2;
    return 6371 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }

  function showToast(msg) {
    const el = document.getElementById("app-toast");
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, 3200);
  }

  function formatArrival(depHour, depMin, durationMin) {
    const total = Math.round(depHour * 60 + depMin + durationMin);
    const rem = ((total % 1440) + 1440) % 1440;
    const hh = String(Math.floor(rem / 60)).padStart(2, "0");
    const mm = String(rem % 60).padStart(2, "0");
    return `${hh}:${mm} WIB`;
  }

  function shortHubName(name) {
    return String(name)
      .replace(/^Kawasan Industri\s+/i, "")
      .replace(/^Hub Logistik\s+/i, "")
      .replace(/^Hub Distribusi\s+/i, "")
      .replace(/^Gudang Distribusi\s+/i, "")
      .replace(/^Pergudangan\s+/i, "")
      .replace(/^Sentra Kargo\s+/i, "")
      .replace(/^Pelabuhan\s+/i, "");
  }

  function riskNote(level, weather) {
    if (level === "HIGH_RISK") {
      const cause =
        weather === "storm" || weather === "heavy_rain"
          ? ` akibat ${WEATHER_LABEL[weather].toLowerCase()}`
          : "";
      return `Keterlambatan tinggi${cause}. Informasikan penerima lebih awal dan siapkan slot bongkar cadangan.`;
    }
    if (level === "WATCH") {
      return "Potensi perlambatan moderat di koridor pengiriman. Pantau posisi armada berkala.";
    }
    return "Estimasi perjalanan berada dalam toleransi operasional normal koridor pengiriman.";
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function initMap() {
    const el = document.getElementById("route-map");
    if (!el || typeof L === "undefined") return;

    map = L.map(el, {
      center: [-6.255, 106.87],
      zoom: 11,
      zoomControl: false,
      attributionControl: true,
    });

    setBasemap("esri");

    const hqIcon = L.divIcon({
      className: "hq-marker",
      html: "HQ",
      iconSize: [30, 30],
      iconAnchor: [15, 15],
    });
    L.marker([ORIGIN_COORDS.lat, ORIGIN_COORDS.lon], { icon: hqIcon, zIndexOffset: 900 })
      .bindTooltip("<strong>Cakung HQ</strong><br>Pusat Distribusi PT KBM", { direction: "top" })
      .addTo(map);

    map.on("click", (ev) => {
      if (!state.pickingHubLocation) return;
      const lat = Number(ev.latlng.lat.toFixed(5));
      const lon = Number(ev.latlng.lng.toFixed(5));
      const estKm = Math.max(3, Number((haversineKm(ORIGIN_COORDS.lat, ORIGIN_COORDS.lon, lat, lon) * 1.26).toFixed(1)));
      const latEl = document.getElementById("hub-lat");
      const lonEl = document.getElementById("hub-lon");
      const distEl = document.getElementById("hub-dist");
      if (latEl) latEl.value = String(lat);
      if (lonEl) lonEl.value = String(lon);
      if (distEl) distEl.value = String(estKm);
      setPickPin(lat, lon);
    });

    document.getElementById("btn-zoom-in")?.addEventListener("click", () => map.zoomIn());
    document.getElementById("btn-zoom-out")?.addEventListener("click", () => map.zoomOut());
    document.getElementById("btn-zoom-reset")?.addEventListener("click", () => {
      map.setView([-6.255, 106.87], 11);
    });
  }

  function setPickPin(lat, lon) {
    if (!map || typeof L === "undefined") return;
    if (pickMarker) map.removeLayer(pickMarker);
    pickMarker = L.circleMarker([lat, lon], {
      radius: 9,
      color: "#1C1917",
      weight: 3,
      fillColor: "#FEAE0F",
      fillOpacity: 1,
    })
      .bindTooltip("Titik Lokasi Hub Baru", { permanent: true, direction: "top", offset: [0, -10], className: "map-callout-tooltip" })
      .addTo(map);
  }

  function clearPickPin() {
    if (map && pickMarker) {
      map.removeLayer(pickMarker);
      pickMarker = null;
    }
  }

  function setBasemap(kind) {
    if (!map) return;
    if (tileLayer) map.removeLayer(tileLayer);

    state.basemap = kind;
    const lbl = document.getElementById("basemap-label");
    if (kind === "esri") {
      tileLayer = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        { maxZoom: 18, attribution: "Tiles &copy; Esri" }
      );
      if (lbl) lbl.textContent = "Esri Street";
    } else {
      tileLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 18,
        attribution: "&copy; OpenStreetMap",
      });
      if (lbl) lbl.textContent = "OpenStreetMap";
    }

    tileLayer.on("tileerror", () => {
      if (state.basemap === "esri") setBasemap("osm");
    });
    tileLayer.addTo(map);
  }

  function syncHubSelects() {
    const destHubs = state.hubs;
    const html = destHubs
      .map(
        (h) =>
          `<option value="${escapeHtml(h.hub_id)}">${escapeHtml(shortHubName(h.name))} (${Number(h.typical_road_km).toFixed(1)} km)</option>`
      )
      .join("");

    ["sim-hub", "ship-hub"].forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      const prev = el.value;
      el.innerHTML = html;
      if (prev && destHubs.some((h) => h.hub_id === prev)) {
        el.value = prev;
      }
    });

    const tabCnt = document.getElementById("hub-count-tab");
    if (tabCnt) tabCnt.textContent = String(destHubs.length);
    const ftMeta = document.getElementById("panel-footer-meta");
    if (ftMeta) ftMeta.textContent = `Cakung HQ \u00b7 ${destHubs.length} hub tujuan`;
  }

  function getFilteredShipments() {
    const q = state.searchQuery.trim().toLowerCase();
    return state.shipments.filter((s) => {
      if (state.riskFilter !== "ALL" && s.sla_risk_level !== state.riskFilter) return false;
      if (state.corridorFilter !== "ALL" && s.corridor_group !== state.corridorFilter) return false;
      if (q) {
        const hay = `${s.vehicle_id} ${s.destination_name} ${TRUCK_LABEL[s.truck_type] || s.truck_type}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function updateRiskCounters() {
    const base = state.shipments.filter(
      (s) => state.corridorFilter === "ALL" || s.corridor_group === state.corridorFilter
    );
    const high = base.filter((s) => s.sla_risk_level === "HIGH_RISK").length;
    const watch = base.filter((s) => s.sla_risk_level === "WATCH").length;
    const ok = base.filter((s) => s.sla_risk_level === "ON_TRACK").length;

    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = String(val);
    };
    setText("fleet-count-tab", state.shipments.length);
    setText("cnt-all", base.length);
    setText("cnt-risk", high);
    setText("cnt-watch", watch);
    setText("cnt-ok", ok);
  }

  function renderFleetList() {
    const listEl = document.getElementById("fleet-list");
    if (!listEl) return;

    const rows = getFilteredShipments();
    if (rows.length === 0) {
      listEl.innerHTML = `
        <div class="state-box">
          <p class="state-title">Tidak ada armada yang cocok</p>
          <p class="state-desc">Ubah kata kunci pencarian atau reset filter status dan koridor.</p>
          <button type="button" class="state-btn" id="btn-clear-filters">Reset Filter</button>
        </div>
      `;
      document.getElementById("btn-clear-filters")?.addEventListener("click", () => {
        state.riskFilter = "ALL";
        state.corridorFilter = "ALL";
        state.searchQuery = "";
        const sInput = document.getElementById("fleet-search");
        const cSel = document.getElementById("corridor-filter");
        if (sInput) sInput.value = "";
        if (cSel) cSel.value = "ALL";
        syncRiskChipUI();
        updateRiskCounters();
        renderFleetList();
        renderMap();
      });
      return;
    }

    listEl.innerHTML = rows
      .map((s) => {
        const selected = s.trip_id === state.selectedTripId;
        const arr = formatArrival(s.departure_hour, s.departure_minute, s.predicted_eta_minutes);
        const stClass =
          s.sla_risk_level === "HIGH_RISK"
            ? "is-risk"
            : s.sla_risk_level === "WATCH"
            ? "is-watch"
            : "is-ok";
        const dotClass =
          s.sla_risk_level === "HIGH_RISK"
            ? "dot-risk"
            : s.sla_risk_level === "WATCH"
            ? "dot-watch"
            : "dot-ok";
        const delayStr = `${s.estimated_delay_minutes >= 0 ? "+" : ""}${Math.round(s.estimated_delay_minutes)} mnt`;
        const weatherStr = WEATHER_LABEL[s.weather_condition] || s.weather_condition;
        return `
          <button type="button" class="fleet-row${selected ? " is-selected" : ""}" data-trip="${escapeHtml(s.trip_id)}">
            <span class="fr-top">
              <span class="fr-id-group">
                <span class="fr-plate">${escapeHtml(s.vehicle_id)}</span>
                <span class="fr-truck">${escapeHtml(TRUCK_LABEL[s.truck_type] || s.truck_type)}</span>
              </span>
              <span class="fr-clock">${arr}</span>
            </span>
            <span class="fr-dest">${escapeHtml(s.destination_name)}</span>
            <span class="fr-status ${stClass}">
              <span class="dot ${dotClass}" aria-hidden="true"></span>
              ${RISK_TEXT[s.sla_risk_level]} &middot; ${delayStr} &middot; ${escapeHtml(weatherStr)}
            </span>
          </button>
        `;
      })
      .join("");

    listEl.querySelectorAll(".fleet-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectShipment(btn.dataset.trip, true);
        closeMobilePanel();
      });
    });
  }

  function renderHubList() {
    const listEl = document.getElementById("hub-list");
    if (!listEl) return;

    const q = state.hubSearchQuery.trim().toLowerCase();
    const filtered = state.hubs.filter((h) => {
      if (!q) return true;
      return `${h.name} ${h.hub_id} ${CORRIDOR_SHORT[h.corridor_group] || ""}`.toLowerCase().includes(q);
    });

    const originHtml = !q
      ? `
        <div class="hub-row">
          <button type="button" class="hub-row-main" data-origin="1">
            <span class="hub-row-name">Gudang Utama Cakung Cilincing (KBM)</span>
            <span class="hub-row-meta mono">-6.1683, 106.9425 &middot; Gudang Asal</span>
          </button>
          <span class="hub-origin-tag">HQ</span>
        </div>
      `
      : "";

    if (filtered.length === 0) {
      listEl.innerHTML =
        originHtml +
        `
        <div class="state-box">
          <p class="state-title">Lokasi hub tidak ditemukan</p>
          <p class="state-desc">Ubah kata kunci pencarian atau tambah lokasi hub baru.</p>
        </div>
      `;
      return;
    }

    listEl.innerHTML =
      originHtml +
      filtered
        .map((h) => {
          const corr = CORRIDOR_SHORT[h.corridor_group] || h.corridor_group;
          return `
            <div class="hub-row" data-hub-row="${escapeHtml(h.hub_id)}">
              <button type="button" class="hub-row-main" data-hub-focus="${escapeHtml(h.hub_id)}">
                <span class="hub-row-name">${escapeHtml(h.name)}</span>
                <span class="hub-row-meta">${Number(h.typical_road_km).toFixed(1)} km &middot; ${escapeHtml(corr)} &middot; Antrean ${Math.round(h.base_queue_min)} mnt</span>
              </button>
              <div class="hub-row-actions">
                <button type="button" class="hub-act-btn" data-hub-edit="${escapeHtml(h.hub_id)}">Edit</button>
                <button type="button" class="hub-act-btn hub-act-del" data-hub-del="${escapeHtml(h.hub_id)}">Hapus</button>
              </div>
            </div>
          `;
        })
        .join("");

    listEl.querySelectorAll("[data-origin]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (map) map.setView([ORIGIN_COORDS.lat, ORIGIN_COORDS.lon], 13);
        closeMobilePanel();
      });
    });

    listEl.querySelectorAll("[data-hub-focus]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hub = state.hubs.find((x) => x.hub_id === btn.dataset.hubFocus);
        if (hub && map) {
          map.setView([hub.lat, hub.lon], 13);
        }
        closeMobilePanel();
      });
    });

    listEl.querySelectorAll("[data-hub-edit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hub = state.hubs.find((x) => x.hub_id === btn.dataset.hubEdit);
        if (hub) openHubForm(hub);
      });
    });

    listEl.querySelectorAll("[data-hub-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const hub = state.hubs.find((x) => x.hub_id === btn.dataset.hubDel);
        if (hub) {
          openConfirmModal(
            "Hapus Lokasi Hub",
            `Lokasi "${hub.name}" akan dihapus permanen dari daftar hub tujuan.`,
            async () => {
              const res = await fetch(`/hubs/${encodeURIComponent(hub.hub_id)}`, { method: "DELETE" });
              if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || "Gagal menghapus lokasi hub.");
              }
              await refreshAllData();
              showToast(`Lokasi "${hub.name}" berhasil dihapus.`);
            }
          );
        }
      });
    });
  }

  function renderSelectedSheet(ship) {
    const sheet = document.getElementById("selected-sheet");
    if (!sheet) return;
    if (!ship || state.tab !== "armada") {
      sheet.hidden = true;
      return;
    }

    sheet.hidden = false;
    const arr = formatArrival(ship.departure_hour, ship.departure_minute, ship.predicted_eta_minutes);
    const dur = Math.round(ship.predicted_eta_minutes);
    const delay = Math.round(ship.estimated_delay_minutes);
    const low = Math.max(8, Math.round(ship.predicted_eta_minutes - 10));
    const high = Math.round(ship.predicted_eta_minutes + 10);

    document.getElementById("ss-plate").textContent = ship.vehicle_id;
    document.getElementById("ss-truck").textContent = TRUCK_LABEL[ship.truck_type] || ship.truck_type;

    const badge = document.getElementById("ss-badge");
    badge.textContent = RISK_BADGE[ship.sla_risk_level];
    badge.className = `sla-badge ${
      ship.sla_risk_level === "HIGH_RISK"
        ? "badge-risk"
        : ship.sla_risk_level === "WATCH"
        ? "badge-watch"
        : "badge-ok"
    }`;

    document.getElementById("ss-clock").textContent = arr;
    document.getElementById("ss-dur").textContent = `${dur} mnt`;

    const delayEl = document.getElementById("ss-delay");
    delayEl.textContent = delay >= 0 ? `+${delay} mnt terlambat` : `${delay} mnt lebih cepat`;
    delayEl.className = `ss-delay ${
      ship.sla_risk_level === "HIGH_RISK" ? "" : ship.sla_risk_level === "WATCH" ? "is-watch" : "is-ok"
    }`;

    document.getElementById("ss-dist").textContent = `${Number(ship.distance_km).toFixed(1)} km`;
    document.getElementById("ss-dest-short").textContent = shortHubName(ship.destination_name);

    const destDot = document.getElementById("ss-dot-dest");
    destDot.className = `rs-dot ${
      ship.sla_risk_level === "HIGH_RISK"
        ? "rs-dot-risk"
        : ship.sla_risk_level === "WATCH"
        ? "rs-dot-watch"
        : "rs-dot-ok"
    }`;

    document.getElementById("ss-load").textContent = `${Number(ship.cargo_tonnage).toFixed(1)} / ${Math.round(ship.truck_capacity_ton)} ton`;
    document.getElementById("ss-weather").textContent = WEATHER_LABEL[ship.weather_condition] || ship.weather_condition;
    document.getElementById("ss-band").textContent = `${low}-${high} mnt`;
    document.getElementById("ss-note").textContent = riskNote(ship.sla_risk_level, ship.weather_condition);
  }

  function renderMap(fitActive = false) {
    if (!map || typeof L === "undefined") return;
    if (fleetLayer) map.removeLayer(fleetLayer);
    if (activeRouteLayer) map.removeLayer(activeRouteLayer);

    fleetLayer = L.layerGroup().addTo(map);
    activeRouteLayer = L.layerGroup().addTo(map);

    if (state.tab === "lokasi") {
      state.hubs.forEach((h) => {
        const m = L.circleMarker([h.lat, h.lon], {
          radius: 7,
          color: "#1C1917",
          weight: 2,
          fillColor: "#FEAE0F",
          fillOpacity: 1,
        });
        m.bindTooltip(`<strong>${escapeHtml(h.name)}</strong><br>${Number(h.typical_road_km).toFixed(1)} km`, { direction: "top" });
        m.addTo(fleetLayer);
      });
      return;
    }

    const visible = getFilteredShipments();
    visible.forEach((s) => {
      if (state.tab === "armada" && s.trip_id === state.selectedTripId) return;
      const col = RISK_COLOR[s.sla_risk_level] || "#1C1917";
      const marker = L.circleMarker([s.current_lat, s.current_lon], {
        radius: 5.5,
        color: "#FFFFFF",
        weight: 2,
        fillColor: col,
        fillOpacity: state.tab === "armada" ? 0.95 : 0.65,
      });
      marker.bindTooltip(
        `<strong>${escapeHtml(s.vehicle_id)}</strong><br>${escapeHtml(shortHubName(s.destination_name))}`,
        { direction: "top" }
      );
      marker.on("click", () => {
        switchTab("armada");
        selectShipment(s.trip_id, true);
      });
      marker.addTo(fleetLayer);
    });

    if (state.tab === "armada") {
      const ship = state.shipments.find((s) => s.trip_id === state.selectedTripId);
      if (ship && Array.isArray(ship.route_waypoints) && ship.route_waypoints.length >= 2) {
        const col = RISK_COLOR[ship.sla_risk_level] || "#B91C1C";
        L.polyline(ship.route_waypoints, { color: "#FFFFFF", weight: 9.5, opacity: 0.95 }).addTo(activeRouteLayer);
        L.polyline(ship.route_waypoints, { color: col, weight: 5, opacity: 1 }).addTo(activeRouteLayer);

        const dst = ship.route_waypoints[ship.route_waypoints.length - 1];
        L.circleMarker(dst, { radius: 9, color: col, weight: 2, fillColor: "#FFFFFF", fillOpacity: 1 }).addTo(activeRouteLayer);
        L.circleMarker(dst, { radius: 4, color: col, weight: 0, fillColor: col, fillOpacity: 1 }).addTo(activeRouteLayer);

        const arr = formatArrival(ship.departure_hour, ship.departure_minute, ship.predicted_eta_minutes);
        const wth = WEATHER_LABEL[ship.weather_condition] || ship.weather_condition;
        const activePin = L.circleMarker([ship.current_lat, ship.current_lon], {
          radius: 7.5,
          color: "#FFFFFF",
          weight: 2.5,
          fillColor: col,
          fillOpacity: 1,
        }).addTo(activeRouteLayer);

        activePin
          .bindTooltip(
            `<span class="mct-title">${escapeHtml(ship.vehicle_id)}</span><span class="mct-sub">Tiba ${arr} &middot; ${escapeHtml(wth)}</span>`,
            { permanent: true, direction: "top", offset: [0, -10], className: "map-callout-tooltip" }
          )
          .openTooltip();

        if (fitActive) {
          map.fitBounds(L.latLngBounds(ship.route_waypoints), {
            paddingTopLeft: [60, 80],
            paddingBottomRight: [60, 260],
            maxZoom: 12,
          });
        }
      }
    } else if (state.lastSimResult) {
      const res = state.lastSimResult;
      if (Array.isArray(res.route_waypoints) && res.route_waypoints.length >= 2) {
        L.polyline(res.route_waypoints, { color: "#1C1917", weight: 9, opacity: 0.92 }).addTo(activeRouteLayer);
        L.polyline(res.route_waypoints, { color: "#FEAE0F", weight: 5, opacity: 1 }).addTo(activeRouteLayer);

        const dst = res.route_waypoints[res.route_waypoints.length - 1];
        const pin = L.circleMarker(dst, {
          radius: 8,
          color: "#1C1917",
          weight: 2.5,
          fillColor: "#FEAE0F",
          fillOpacity: 1,
        }).addTo(activeRouteLayer);

        const delay = Math.round(res.estimated_delay_minutes);
        const sign = delay >= 0 ? `+${delay}` : `${delay}`;
        pin
          .bindTooltip(
            `<span class="mct-title">${escapeHtml(shortHubName(res.destination_name))}</span><span class="mct-sub">Tiba ${escapeHtml(res.estimated_arrival_clock)} &middot; ${Math.round(res.predicted_eta_minutes)} mnt (${sign})</span>`,
            { permanent: true, direction: "bottom", offset: [0, 12], className: "map-callout-tooltip" }
          )
          .openTooltip();

        if (fitActive) {
          map.fitBounds(L.latLngBounds(res.route_waypoints), { padding: [70, 70], maxZoom: 12 });
        }
      }
    }
  }

  function selectShipment(tripId, fitMap = false) {
    state.selectedTripId = tripId;
    const ship = state.shipments.find((s) => s.trip_id === tripId) || null;
    renderFleetList();
    renderSelectedSheet(ship);
    renderMap(fitMap);
  }

  function switchTab(nextTab) {
    state.tab = nextTab;
    if (nextTab !== "lokasi") {
      closeHubForm();
    }

    const tabs = [
      ["armada", "tab-armada", "view-armada"],
      ["simulasi", "tab-simulasi", "view-simulasi"],
      ["lokasi", "tab-lokasi", "view-lokasi"],
    ];
    tabs.forEach(([key, tabId, viewId]) => {
      const active = key === nextTab;
      const tEl = document.getElementById(tabId);
      const vEl = document.getElementById(viewId);
      if (tEl) {
        tEl.classList.toggle("is-active", active);
        tEl.setAttribute("aria-selected", String(active));
      }
      if (vEl) vEl.hidden = !active;
    });

    const ship = state.shipments.find((s) => s.trip_id === state.selectedTripId) || null;
    renderSelectedSheet(ship);
    if (nextTab === "lokasi") {
      renderHubList();
    }
    renderMap(true);

    if (nextTab === "simulasi" && !state.lastSimResult) {
      runPrediction();
    }
  }

  function syncRiskChipUI() {
    document.querySelectorAll(".sla-chip").forEach((chip) => {
      const active = chip.dataset.risk === state.riskFilter;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-pressed", String(active));
    });
  }

  function applyPreset(key, triggerPredict = true) {
    const p = PRESETS[key];
    if (!p) return;

    document.querySelectorAll(".preset-chip").forEach((c) => {
      c.classList.toggle("is-active", c.dataset.preset === key);
    });

    const setVal = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.value = String(val);
    };
    setVal("sim-hub", p.destination_hub);
    setVal("sim-truck", p.truck_type);
    setVal("sim-tonnage", p.cargo_tonnage);
    setVal("sim-time", p.departure_time);
    setVal("sim-weather", p.weather_condition);
    setVal("sim-queue", p.warehouse_queue_min);
    setVal("sim-day", p.day_of_week);

    if (triggerPredict) runPrediction();
  }

  async function runPrediction() {
    const box = document.getElementById("sim-result-box");
    const btn = document.getElementById("btn-predict");
    if (!box) return;

    const hub = document.getElementById("sim-hub")?.value || "Cikarang_Jababeka";
    const truck = document.getElementById("sim-truck")?.value || "Tronton_Wingbox";
    const cap = TRUCK_CAP[truck] || 15;
    let tonnage = parseFloat(document.getElementById("sim-tonnage")?.value || "10");
    if (!Number.isFinite(tonnage) || tonnage <= 0) tonnage = 1;
    if (tonnage > cap) {
      tonnage = cap;
      const tEl = document.getElementById("sim-tonnage");
      if (tEl) tEl.value = String(cap);
    }
    const timeVal = document.getElementById("sim-time")?.value || "17:15";
    const [hhStr, mmStr] = timeVal.split(":");
    const depHour = Math.min(23, Math.max(0, parseInt(hhStr, 10) || 0));
    const depMin = Math.min(59, Math.max(0, parseInt(mmStr, 10) || 0));
    const weather = document.getElementById("sim-weather")?.value || "clear";
    const queueMin = Math.max(0, parseFloat(document.getElementById("sim-queue")?.value || "15") || 0);
    const dow = parseInt(document.getElementById("sim-day")?.value || "2", 10);

    if (btn) btn.disabled = true;
    box.innerHTML = `
      <div class="state-box">
        <p class="state-title">Menghitung estimasi tiba...</p>
        <p class="state-desc">Memproses kondisi koridor dan cuaca terpilih.</p>
      </div>
    `;

    try {
      const resp = await fetch("/predict-eta", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          origin_hub: "Cakung_HQ",
          destination_hub: hub,
          truck_type: truck,
          truck_capacity_ton: cap,
          cargo_tonnage: tonnage,
          departure_hour: depHour,
          departure_minute: depMin,
          day_of_week: dow,
          weather_condition: weather,
          rain_mm_per_hr: WEATHER_RAIN_MM[weather] ?? 0,
          warehouse_queue_min: queueMin,
        }),
      });

      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server mengembalikan status ${resp.status}`);
      }

      const data = await resp.json();
      state.lastSimResult = data;
      renderSimResult(data);
      if (state.tab === "simulasi") renderMap(true);
    } catch (err) {
      box.innerHTML = `
        <div class="state-box">
          <p class="state-title">Gagal menghitung estimasi</p>
          <p class="state-desc">${escapeHtml(err.message || "Terjadi gangguan koneksi ke layanan.")}</p>
          <button type="button" class="state-btn" id="btn-retry-sim">Coba Lagi</button>
        </div>
      `;
      document.getElementById("btn-retry-sim")?.addEventListener("click", runPrediction);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderSimResult(d) {
    const box = document.getElementById("sim-result-box");
    if (!box) return;

    const badgeClass =
      d.sla_risk_level === "HIGH_RISK"
        ? "badge-risk"
        : d.sla_risk_level === "WATCH"
        ? "badge-watch"
        : "badge-ok";
    const deltaClass =
      d.sla_risk_level === "HIGH_RISK"
        ? "is-risk"
        : d.sla_risk_level === "WATCH"
        ? "is-watch"
        : "is-ok";
    const dur = Math.round(d.predicted_eta_minutes);
    const base = Math.round(d.static_baseline_eta_minutes);
    const delay = Math.round(d.estimated_delay_minutes);
    const deltaText =
      delay > 0
        ? `+${delay} mnt lebih lama dari jadwal normal (${base} mnt)`
        : `${Math.abs(delay)} mnt lebih cepat dari jadwal normal (${base} mnt)`;
    const low = Math.round(d.confidence_band_minutes[0]);
    const high = Math.round(d.confidence_band_minutes[1]);

    box.innerHTML = `
      <div class="sr-head">
        <p class="sr-kicker">Estimasi Tiba</p>
        <span class="sla-badge ${badgeClass}">${RISK_BADGE[d.sla_risk_level]}</span>
      </div>
      <p class="sr-clock">${escapeHtml(d.estimated_arrival_clock)}</p>
      <p class="sr-dur">${dur} menit perjalanan</p>
      <p class="sr-delta ${deltaClass}">${deltaText}</p>
      <div class="sr-divider"></div>
      <div class="sr-facts">
        <div>
          <span class="sr-fk">Rentang Kemungkinan</span>
          <strong class="sr-fv mono">${low}-${high} menit</strong>
        </div>
        <div>
          <span class="sr-fk">Jarak Rute</span>
          <strong class="sr-fv">${Number(d.distance_km).toFixed(1)} km</strong>
        </div>
      </div>
      <div class="sr-divider"></div>
      <p class="sr-advice-k">Saran Operasional</p>
      <p class="sr-advice-v">${escapeHtml(d.sla_risk_reason)}</p>
    `;
  }

  /* --- CRUD: HUB FORM (INLINE WITH MAP PICK) --- */
  function openHubForm(hub = null) {
    state.pickingHubLocation = true;
    const formWrap = document.getElementById("hub-form-wrap");
    const listBar = document.getElementById("hub-list-bar");
    const hubList = document.getElementById("hub-list");
    const banner = document.getElementById("map-pick-banner");
    const errEl = document.getElementById("hub-form-error");
    if (errEl) errEl.hidden = true;
    if (formWrap) formWrap.hidden = false;
    if (listBar) listBar.hidden = true;
    if (hubList) hubList.hidden = true;
    if (banner) banner.hidden = false;

    const title = document.getElementById("hub-form-title");
    const setVal = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.value = String(v);
    };

    if (hub) {
      if (title) title.textContent = "Edit Lokasi Hub";
      setVal("hub-edit-id", hub.hub_id);
      setVal("hub-name", hub.name);
      setVal("hub-corridor", hub.corridor_group);
      setVal("hub-lat", Number(hub.lat).toFixed(5));
      setVal("hub-lon", Number(hub.lon).toFixed(5));
      setVal("hub-dist", Number(hub.typical_road_km).toFixed(1));
      setVal("hub-queue", Math.round(hub.base_queue_min));
      setVal("hub-route-type", hub.route_type);
      setPickPin(hub.lat, hub.lon);
      if (map) map.setView([hub.lat, hub.lon], 12);
    } else {
      if (title) title.textContent = "Tambah Lokasi Hub";
      setVal("hub-edit-id", "");
      setVal("hub-name", "");
      setVal("hub-corridor", "corridor_west_banten");
      setVal("hub-lat", "-6.2850");
      setVal("hub-lon", "106.6650");
      setVal("hub-dist", "41.5");
      setVal("hub-queue", "18");
      setVal("hub-route-type", "toll_mixed");
      setPickPin(-6.285, 106.665);
    }
    document.getElementById("hub-name")?.focus();
  }

  function closeHubForm() {
    state.pickingHubLocation = false;
    clearPickPin();
    const formWrap = document.getElementById("hub-form-wrap");
    const listBar = document.getElementById("hub-list-bar");
    const hubList = document.getElementById("hub-list");
    const banner = document.getElementById("map-pick-banner");
    if (formWrap) formWrap.hidden = true;
    if (listBar) listBar.hidden = false;
    if (hubList) hubList.hidden = false;
    if (banner) banner.hidden = true;
  }

  async function saveHubForm(e) {
    e.preventDefault();
    const errEl = document.getElementById("hub-form-error");
    const saveBtn = document.getElementById("btn-hub-save");
    if (errEl) errEl.hidden = true;

    const editId = document.getElementById("hub-edit-id")?.value.trim();
    const name = document.getElementById("hub-name")?.value.trim() || "";
    const corridor = document.getElementById("hub-corridor")?.value || "corridor_east_industrial";
    const lat = parseFloat(document.getElementById("hub-lat")?.value || "");
    const lon = parseFloat(document.getElementById("hub-lon")?.value || "");
    const dist = parseFloat(document.getElementById("hub-dist")?.value || "");
    const queue = parseFloat(document.getElementById("hub-queue")?.value || "18");
    const routeType = document.getElementById("hub-route-type")?.value || "toll_mixed";

    if (name.length < 3) {
      if (errEl) {
        errEl.textContent = "Nama lokasi minimal 3 karakter.";
        errEl.hidden = false;
      }
      return;
    }

    if (saveBtn) saveBtn.disabled = true;
    try {
      const url = editId ? `/hubs/${encodeURIComponent(editId)}` : "/hubs";
      const method = editId ? "PUT" : "POST";
      const res = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          corridor_group: corridor,
          lat,
          lon,
          typical_road_km: Number.isFinite(dist) ? dist : null,
          route_type: routeType,
          base_queue_min: Number.isFinite(queue) ? queue : 18,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Gagal menyimpan lokasi hub.");
      }
      const saved = await res.json();
      closeHubForm();
      await refreshAllData();
      renderHubList();
      renderMap(false);
      showToast(editId ? `Lokasi "${saved.name}" diperbarui.` : `Lokasi "${saved.name}" ditambahkan.`);
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message || "Gagal menyimpan lokasi.";
        errEl.hidden = false;
      }
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  /* --- CRUD: SHIPMENT MODAL --- */
  function openShipmentModal(ship = null) {
    const bd = document.getElementById("shipment-modal-backdrop");
    const title = document.getElementById("shipment-modal-title");
    const errEl = document.getElementById("ship-form-error");
    if (errEl) errEl.hidden = true;
    syncHubSelects();

    const setVal = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.value = String(v);
    };

    if (ship) {
      if (title) title.textContent = `Edit Pengiriman ${ship.vehicle_id}`;
      setVal("ship-edit-id", ship.trip_id);
      setVal("ship-plate", ship.vehicle_id);
      setVal("ship-truck", ship.truck_type);
      setVal("ship-hub", ship.destination_hub);
      setVal("ship-tonnage", Number(ship.cargo_tonnage).toFixed(1));
      setVal(
        "ship-time",
        `${String(ship.departure_hour).padStart(2, "0")}:${String(ship.departure_minute).padStart(2, "0")}`
      );
      setVal("ship-weather", ship.weather_condition);
      setVal("ship-queue", Math.round(ship.warehouse_queue_min));
      setVal("ship-day", ship.day_of_week);
      setVal("ship-progress", ship.progress_pct || 25);
    } else {
      if (title) title.textContent = "Catat Pengiriman Baru";
      setVal("ship-edit-id", "");
      setVal("ship-plate", `B-${Math.floor(9000 + Math.random() * 900)}-KBM`);
      setVal("ship-truck", "Tronton_Wingbox");
      if (state.hubs.length > 0) setVal("ship-hub", state.hubs[0].hub_id);
      setVal("ship-tonnage", "11.5");
      setVal("ship-time", "16:30");
      setVal("ship-weather", "light_rain");
      setVal("ship-queue", "18");
      setVal("ship-day", "2");
      setVal("ship-progress", "20");
    }

    if (bd) bd.hidden = false;
    document.getElementById("ship-plate")?.focus();
  }

  function closeShipmentModal() {
    const bd = document.getElementById("shipment-modal-backdrop");
    if (bd) bd.hidden = true;
  }

  async function saveShipmentForm(e) {
    e.preventDefault();
    const errEl = document.getElementById("ship-form-error");
    const saveBtn = document.getElementById("btn-ship-save");
    if (errEl) errEl.hidden = true;

    const editId = document.getElementById("ship-edit-id")?.value.trim();
    const plate = document.getElementById("ship-plate")?.value.trim().toUpperCase() || "";
    const truck = document.getElementById("ship-truck")?.value || "Tronton_Wingbox";
    const hub = document.getElementById("ship-hub")?.value || "";
    const tonnage = parseFloat(document.getElementById("ship-tonnage")?.value || "10");
    const timeVal = document.getElementById("ship-time")?.value || "09:00";
    const [hhStr, mmStr] = timeVal.split(":");
    const depHour = Math.min(23, Math.max(0, parseInt(hhStr, 10) || 0));
    const depMin = Math.min(59, Math.max(0, parseInt(mmStr, 10) || 0));
    const weather = document.getElementById("ship-weather")?.value || "clear";
    const queue = parseFloat(document.getElementById("ship-queue")?.value || "18");
    const dow = parseInt(document.getElementById("ship-day")?.value || "2", 10);
    const prog = parseInt(document.getElementById("ship-progress")?.value || "25", 10);

    if (plate.length < 4) {
      if (errEl) {
        errEl.textContent = "Plat nomor truk minimal 4 karakter.";
        errEl.hidden = false;
      }
      return;
    }

    if (saveBtn) saveBtn.disabled = true;
    try {
      const url = editId ? `/shipments/${encodeURIComponent(editId)}` : "/shipments";
      const method = editId ? "PUT" : "POST";
      const res = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          vehicle_id: plate,
          destination_hub: hub,
          truck_type: truck,
          cargo_tonnage: tonnage,
          departure_hour: depHour,
          departure_minute: depMin,
          day_of_week: dow,
          weather_condition: weather,
          rain_mm_per_hr: WEATHER_RAIN_MM[weather] ?? 0,
          warehouse_queue_min: queue,
          progress_pct: prog,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || "Gagal menyimpan pengiriman.");
      }
      const saved = await res.json();
      closeShipmentModal();
      await refreshAllData(saved.trip_id);
      switchTab("armada");
      selectShipment(saved.trip_id, true);
      showToast(
        editId
          ? `Pengiriman ${saved.vehicle_id} diperbarui.`
          : `Pengiriman ${saved.vehicle_id} tercatat (ETA ${Math.round(saved.predicted_eta_minutes)} mnt).`
      );
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message || "Gagal menyimpan pengiriman.";
        errEl.hidden = false;
      }
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  }

  /* --- CONFIRM DELETE MODAL --- */
  function openConfirmModal(title, msg, onConfirm) {
    state.pendingDelete = onConfirm;
    const bd = document.getElementById("confirm-modal-backdrop");
    const tEl = document.getElementById("confirm-modal-title");
    const mEl = document.getElementById("confirm-modal-msg");
    const eEl = document.getElementById("confirm-modal-err");
    if (tEl) tEl.textContent = title;
    if (mEl) mEl.textContent = msg;
    if (eEl) eEl.hidden = true;
    if (bd) bd.hidden = false;
    document.getElementById("btn-confirm-yes")?.focus();
  }

  function closeConfirmModal() {
    state.pendingDelete = null;
    const bd = document.getElementById("confirm-modal-backdrop");
    if (bd) bd.hidden = true;
  }

  function closeMobilePanel() {
    const panel = document.getElementById("ops-panel");
    const btn = document.getElementById("mobile-panel-toggle");
    if (panel) panel.classList.remove("is-mobile-open");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  async function refreshAllData(preferredTripId = null) {
    const [hubsRes, shipRes] = await Promise.all([
      fetch("/hubs"),
      fetch("/shipments?limit=25"),
    ]);
    if (!hubsRes.ok || !shipRes.ok) {
      throw new Error("Layanan data armada tidak merespons dengan benar.");
    }

    const hubs = await hubsRes.json();
    const shipments = await shipRes.json();

    state.hubs = hubs.filter((h) => h.hub_id !== "Cakung_HQ" && h.typical_road_km > 0);
    syncHubSelects();

    shipments.sort((a, b) => {
      const ra = RISK_ORDER[a.sla_risk_level] ?? 9;
      const rb = RISK_ORDER[b.sla_risk_level] ?? 9;
      if (ra !== rb) return ra - rb;
      return (b.estimated_delay_minutes || 0) - (a.estimated_delay_minutes || 0);
    });

    state.shipments = shipments;
    updateRiskCounters();

    if (preferredTripId && shipments.some((s) => s.trip_id === preferredTripId)) {
      state.selectedTripId = preferredTripId;
    } else if (!shipments.some((s) => s.trip_id === state.selectedTripId)) {
      state.selectedTripId = shipments[0]?.trip_id || null;
    }
  }

  async function loadInitialData() {
    const listEl = document.getElementById("fleet-list");
    try {
      await refreshAllData();

      const params = new URLSearchParams(window.location.search);
      const paramHub = params.get("hub");
      const wantsSim = window.location.hash === "#simulasi";

      applyPreset("cikarang_rain", false);
      if (paramHub && state.hubs.some((h) => h.hub_id === paramHub)) {
        const hEl = document.getElementById("sim-hub");
        if (hEl) hEl.value = paramHub;
      }

      if (wantsSim) {
        switchTab("simulasi");
      } else {
        renderFleetList();
        renderSelectedSheet(state.shipments[0] || null);
        renderMap(true);
      }
    } catch (err) {
      if (listEl) {
        listEl.innerHTML = `
          <div class="state-box">
            <p class="state-title">Gagal memuat data armada</p>
            <p class="state-desc">${escapeHtml(err.message || "Periksa apakah server FastAPI sedang berjalan.")}</p>
            <button type="button" class="state-btn" id="btn-retry-fleet">Muat Ulang</button>
          </div>
        `;
        document.getElementById("btn-retry-fleet")?.addEventListener("click", loadInitialData);
      }
    }
  }

  function bindEvents() {
    document.getElementById("tab-armada")?.addEventListener("click", () => switchTab("armada"));
    document.getElementById("tab-simulasi")?.addEventListener("click", () => switchTab("simulasi"));
    document.getElementById("tab-lokasi")?.addEventListener("click", () => switchTab("lokasi"));

    document.getElementById("fleet-search")?.addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      renderFleetList();
      renderMap(false);
    });

    document.getElementById("hub-search")?.addEventListener("input", (e) => {
      state.hubSearchQuery = e.target.value;
      renderHubList();
    });

    document.querySelectorAll(".sla-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        state.riskFilter = chip.dataset.risk || "ALL";
        syncRiskChipUI();
        renderFleetList();
        renderMap(false);
      });
    });

    document.getElementById("corridor-filter")?.addEventListener("change", (e) => {
      state.corridorFilter = e.target.value;
      updateRiskCounters();
      renderFleetList();
      renderMap(false);
    });

    document.getElementById("btn-basemap")?.addEventListener("click", () => {
      setBasemap(state.basemap === "esri" ? "osm" : "esri");
    });

    document.getElementById("ss-close")?.addEventListener("click", () => {
      const sheet = document.getElementById("selected-sheet");
      if (sheet) sheet.hidden = true;
    });

    document.getElementById("ss-simulate-btn")?.addEventListener("click", () => {
      const ship = state.shipments.find((s) => s.trip_id === state.selectedTripId);
      if (ship) {
        document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("is-active"));
        const setVal = (id, val) => {
          const el = document.getElementById(id);
          if (el) el.value = String(val);
        };
        setVal("sim-hub", ship.destination_hub);
        setVal("sim-truck", ship.truck_type);
        setVal("sim-tonnage", Number(ship.cargo_tonnage).toFixed(1));
        setVal(
          "sim-time",
          `${String(ship.departure_hour).padStart(2, "0")}:${String(ship.departure_minute).padStart(2, "0")}`
        );
        setVal("sim-weather", ship.weather_condition);
        setVal("sim-queue", Math.round(ship.warehouse_queue_min));
        setVal("sim-day", ship.day_of_week);
      }
      switchTab("simulasi");
      runPrediction();
    });

    // Shipment CRUD buttons
    document.getElementById("btn-add-shipment")?.addEventListener("click", () => openShipmentModal(null));
    document.getElementById("ss-edit-btn")?.addEventListener("click", () => {
      const ship = state.shipments.find((s) => s.trip_id === state.selectedTripId);
      if (ship) openShipmentModal(ship);
    });
    document.getElementById("ss-delete-btn")?.addEventListener("click", () => {
      const ship = state.shipments.find((s) => s.trip_id === state.selectedTripId);
      if (!ship) return;
      openConfirmModal(
        `Hapus Pengiriman ${ship.vehicle_id}`,
        `Data pengiriman menuju ${ship.destination_name} akan dihapus dari daftar armada aktif.`,
        async () => {
          const res = await fetch(`/shipments/${encodeURIComponent(ship.trip_id)}`, { method: "DELETE" });
          if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || "Gagal menghapus pengiriman.");
          }
          await refreshAllData();
          renderFleetList();
          renderSelectedSheet(state.shipments.find((s) => s.trip_id === state.selectedTripId) || null);
          renderMap(false);
          showToast(`Pengiriman ${ship.vehicle_id} dihapus.`);
        }
      );
    });

    document.getElementById("btn-close-ship-modal")?.addEventListener("click", closeShipmentModal);
    document.getElementById("btn-ship-cancel")?.addEventListener("click", closeShipmentModal);
    document.getElementById("shipment-form")?.addEventListener("submit", saveShipmentForm);

    // Hub CRUD buttons
    document.getElementById("btn-add-hub")?.addEventListener("click", () => openHubForm(null));
    document.getElementById("btn-hub-cancel")?.addEventListener("click", closeHubForm);
    document.getElementById("btn-hub-cancel-2")?.addEventListener("click", closeHubForm);
    document.getElementById("hub-form")?.addEventListener("submit", saveHubForm);

    // Confirm delete modal buttons
    document.getElementById("btn-confirm-no")?.addEventListener("click", closeConfirmModal);
    document.getElementById("btn-confirm-yes")?.addEventListener("click", async () => {
      if (!state.pendingDelete) return;
      const yesBtn = document.getElementById("btn-confirm-yes");
      const errEl = document.getElementById("confirm-modal-err");
      if (errEl) errEl.hidden = true;
      if (yesBtn) yesBtn.disabled = true;
      try {
        await state.pendingDelete();
        closeConfirmModal();
      } catch (err) {
        if (errEl) {
          errEl.textContent = err.message || "Gagal menghapus data.";
          errEl.hidden = false;
        }
      } finally {
        if (yesBtn) yesBtn.disabled = false;
      }
    });

    document.querySelectorAll(".preset-chip").forEach((chip) => {
      chip.addEventListener("click", () => applyPreset(chip.dataset.preset, true));
    });

    document.getElementById("sim-truck")?.addEventListener("change", (e) => {
      const cap = TRUCK_CAP[e.target.value] || 15;
      const tonEl = document.getElementById("sim-tonnage");
      if (tonEl) {
        tonEl.max = String(cap);
        if (parseFloat(tonEl.value) > cap) tonEl.value = String(cap);
      }
    });

    document.getElementById("eta-form")?.addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction();
      closeMobilePanel();
    });

    document.getElementById("btn-reset")?.addEventListener("click", () => {
      applyPreset("cikarang_rain", true);
    });

    const mBtn = document.getElementById("mobile-panel-toggle");
    const panel = document.getElementById("ops-panel");
    mBtn?.addEventListener("click", () => {
      if (!panel) return;
      const opening = !panel.classList.contains("is-mobile-open");
      panel.classList.toggle("is-mobile-open", opening);
      mBtn.setAttribute("aria-expanded", String(opening));
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeConfirmModal();
        closeShipmentModal();
        closeMobilePanel();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMap();
    bindEvents();
    loadInitialData();
  });
})();
