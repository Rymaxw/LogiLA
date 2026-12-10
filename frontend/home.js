(() => {
  "use strict";

  const SCENARIOS = {
    fleet: {
      hub: "Cikarang_Jababeka",
      id: "B-9381-KBM \u00b7 CDD Box",
      pill: "169 MNT",
      locHtml: "Cikarang Jababeka,<br>Koridor Tol Japek",
      meta: "Tiba 11:28 WIB \u00b7 Hujan Deras \u00b7 +109 mnt",
      waypoints: [
        [-6.1683, 106.9425],
        [-6.211, 106.952],
        [-6.254, 106.958],
        [-6.262, 107.018],
        [-6.278, 107.09],
        [-6.297, 107.133],
        [-6.294, 107.152],
      ],
      truckIdx: 4,
    },
    weather: {
      hub: "Tangerang_Bitung",
      id: "B-9558-KBM \u00b7 Tronton Wingbox",
      pill: "239 MNT",
      locHtml: "Tangerang Bitung,<br>Tol Jakarta-Tangerang",
      meta: "Tiba 12:57 WIB \u00b7 Badai \u00b7 +166 mnt",
      waypoints: [
        [-6.1683, 106.9425],
        [-6.162, 106.875],
        [-6.169, 106.785],
        [-6.199, 106.708],
        [-6.223, 106.611],
        [-6.228, 106.548],
      ],
      truckIdx: 3,
    },
    sla: {
      hub: "Depok_Cimanggis",
      id: "B-9889-KBM \u00b7 Fuso Box",
      pill: "107 MNT",
      locHtml: "Depok Cimanggis,<br>Koridor Tol Jagorawi",
      meta: "Tiba 19:29 WIB \u00b7 Jam Sibuk \u00b7 +54 mnt",
      waypoints: [
        [-6.1683, 106.9425],
        [-6.226, 106.912],
        [-6.288, 106.885],
        [-6.351, 106.875],
        [-6.405, 106.861],
      ],
      truckIdx: 2,
    },
    api: {
      hub: "Marunda_Center",
      id: "POST /predict-eta",
      pill: "2.76 MS",
      locHtml: "Marunda Center,<br>Koridor Pelabuhan Utara",
      meta: "OpenAPI / Swagger UI aktif di /docs",
      waypoints: [
        [-6.1683, 106.9425],
        [-6.142, 106.955],
        [-6.112, 106.976],
      ],
      truckIdx: 1,
    },
  };

  let previewMap = null;
  let routeLayer = null;

  function initStickyNav() {
    const shell = document.getElementById("nav-shell");
    if (!shell) return;

    let ticking = false;
    function updateNav() {
      shell.classList.toggle("is-scrolled", window.scrollY > 36);
      ticking = false;
    }

    window.addEventListener(
      "scroll",
      () => {
        if (!ticking) {
          ticking = true;
          window.requestAnimationFrame(updateNav);
        }
      },
      { passive: true }
    );
    updateNav();
  }

  function initMobileMenu() {
    const btn = document.getElementById("mobile-menu-btn");
    const drawer = document.getElementById("mobile-drawer");
    if (!btn || !drawer) return;

    function closeDrawer() {
      drawer.hidden = true;
      btn.setAttribute("aria-expanded", "false");
    }

    btn.addEventListener("click", () => {
      const opening = drawer.hidden;
      drawer.hidden = !opening;
      btn.setAttribute("aria-expanded", String(opening));
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !drawer.hidden) {
        closeDrawer();
        btn.focus();
      }
    });
  }

  function initHeroForm() {
    const form = document.getElementById("hero-route-form");
    const sel = document.getElementById("hero-hub-select");
    if (!form || !sel) return;

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const hub = encodeURIComponent(sel.value);
      window.location.href = `/app?hub=${hub}#simulasi`;
    });
  }

  function renderMapScenario(key) {
    const sc = SCENARIOS[key] || SCENARIOS.fleet;
    const tcId = document.getElementById("tc-id");
    const tcPill = document.getElementById("tc-pill");
    const tcLoc = document.getElementById("tc-loc");
    const tcMeta = document.getElementById("tc-meta");
    if (tcId) tcId.textContent = sc.id;
    if (tcPill) tcPill.textContent = sc.pill;
    if (tcLoc) tcLoc.innerHTML = sc.locHtml;
    if (tcMeta) tcMeta.textContent = sc.meta;

    if (!previewMap || typeof L === "undefined") return;
    if (routeLayer) {
      previewMap.removeLayer(routeLayer);
    }

    const group = L.layerGroup();
    L.polyline(sc.waypoints, { color: "#FEAE0F", weight: 8, opacity: 0.24 }).addTo(group);
    L.polyline(sc.waypoints, { color: "#FEAE0F", weight: 3.5, opacity: 1 }).addTo(group);

    const hq = sc.waypoints[0];
    const hqIcon = L.divIcon({
      className: "home-hq-icon",
      html: "HQ",
      iconSize: [28, 28],
      iconAnchor: [14, 14],
    });
    L.marker(hq, { icon: hqIcon, interactive: false }).addTo(group);

    const trk = sc.waypoints[Math.min(sc.truckIdx, sc.waypoints.length - 1)];
    L.circleMarker(trk, {
      radius: 7,
      color: "#1C1917",
      weight: 2,
      fillColor: "#FEAE0F",
      fillOpacity: 1,
    }).addTo(group);

    const dst = sc.waypoints[sc.waypoints.length - 1];
    L.circleMarker(dst, {
      radius: 6,
      color: "#FEAE0F",
      weight: 2.5,
      fillColor: "#FFFFFF",
      fillOpacity: 1,
    }).addTo(group);

    group.addTo(previewMap);
    routeLayer = group;

    const bounds = L.latLngBounds(sc.waypoints);
    previewMap.fitBounds(bounds, { padding: [54, 54], maxZoom: 12, animate: false });
  }

  function initPreviewMap() {
    const el = document.getElementById("home-preview-map");
    if (!el || typeof L === "undefined") return;

    previewMap = L.map(el, {
      center: [-6.245, 106.95],
      zoom: 11,
      zoomControl: false,
      scrollWheelZoom: false,
      attributionControl: false,
    });

    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 16 }
    ).addTo(previewMap);

    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 16, opacity: 0.85 }
    ).addTo(previewMap);

    renderMapScenario("fleet");
  }

  function initAccordion() {
    const items = Array.from(document.querySelectorAll(".acc-item"));
    items.forEach((item) => {
      const btn = item.querySelector(".acc-trigger");
      const panel = item.querySelector(".acc-panel");
      const marker = item.querySelector(".acc-marker");
      if (!btn || !panel) return;

      btn.addEventListener("click", () => {
        const scenario = item.dataset.scenario || "fleet";
        items.forEach((other) => {
          const isTarget = other === item;
          other.classList.toggle("is-open", isTarget);
          const obtn = other.querySelector(".acc-trigger");
          const opanel = other.querySelector(".acc-panel");
          const omark = other.querySelector(".acc-marker");
          if (obtn) obtn.setAttribute("aria-expanded", String(isTarget));
          if (opanel) opanel.hidden = !isTarget;
          if (omark) omark.textContent = isTarget ? "[-]" : "[+]";
        });
        renderMapScenario(scenario);
      });
    });
  }

  async function hydrateLiveMetrics() {
    try {
      const [hubsRes, metricsRes] = await Promise.all([
        fetch("/hubs"),
        fetch("/metrics/model"),
      ]);
      if (hubsRes.ok) {
        const hubs = await hubsRes.json();
        const destHubs = hubs.filter((h) => h.hub_id !== "Cakung_HQ" && h.typical_road_km > 0);
        const sel = document.getElementById("hero-hub-select");
        if (sel && destHubs.length > 0) {
          sel.innerHTML = destHubs
            .map(
              (h) =>
                `<option value="${h.hub_id}"${h.hub_id === "Cikarang_Jababeka" ? " selected" : ""}>Cakung HQ -> ${h.name} (${Number(h.typical_road_km).toFixed(1)} km)</option>`
            )
            .join("");
        }
        const hubEl = document.getElementById("metric-hubs");
        if (hubEl && destHubs.length > 0) {
          hubEl.textContent = `${destHubs.length} Hub`;
        }
      }

      if (metricsRes.ok) {
        const m = await metricsRes.json();
        const mae = Number(m?.winning_holdout_metrics?.mae_min);
        const imp = Number(m?.mae_improvement_vs_static_pct);
        const p95 = Number(m?.latency_benchmark?.http_roundtrip_ms?.p95);
        const maeEl = document.getElementById("metric-mae");
        const maeDescEl = document.getElementById("metric-mae-desc");
        const latEl = document.getElementById("metric-latency");
        if (maeEl && Number.isFinite(mae)) {
          maeEl.textContent = `${mae.toFixed(2)} mnt`;
        }
        if (maeDescEl && Number.isFinite(imp)) {
          maeDescEl.textContent = `Rata-rata selisih (${imp.toFixed(1)}% lebih presisi dari statis)`;
        }
        if (latEl && Number.isFinite(p95)) {
          latEl.textContent = `${p95.toFixed(2)} ms`;
        }
      }
    } catch (_err) {
      // Static fallback numbers already match verified artifacts
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initStickyNav();
    initMobileMenu();
    initHeroForm();
    initPreviewMap();
    initAccordion();
    hydrateLiveMetrics();
  });
})();
