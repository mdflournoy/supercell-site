/* Observational Database of Supercells dashboard — reads data.json (built nightly by scripts/build_data.py). */
(async function () {
  "use strict";

  // ---------------------------------------------------------------- helpers
  const $ = (id) => document.getElementById(id);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const pad = (n) => String(n).padStart(2, "0");
  const fmtT = (t) => { const d = new Date(t * 1000); return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}Z`; };
  const fmtHM = (t) => { const d = new Date(t * 1000); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}Z`; };
  const fmtDay = (t) => new Date(t * 1000).toISOString().slice(0, 10);
  const toInput = (t) => new Date(t * 1000).toISOString().slice(0, 16);
  const fromInput = (v) => Date.parse(v + ":00Z") / 1000;
  const dur = (min) => { min = Math.round(min); const h = Math.floor(Math.abs(min) / 60), m = Math.abs(min) % 60; return (min < 0 ? "−" : "") + (h ? `${h} h ${m} m` : `${m} min`); };
  const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
  const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);
  const efNum = (ef) => (ef === "U" || ef == null ? -1 : +ef);
  const efLabel = (ef) => (ef === "U" || ef == null ? "EFU" : "EF" + ef);
  const kmBetween = (la1, lo1, la2, lo2) => {
    const r = Math.PI / 180, dLa = (la2 - la1) * r, dLo = (lo2 - lo1) * r;
    const h = Math.sin(dLa / 2) ** 2 + Math.cos(la1 * r) * Math.cos(la2 * r) * Math.sin(dLo / 2) ** 2;
    return 12742 * Math.asin(Math.sqrt(h));
  };
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const nf = (v, d = 0) => v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const DOT = " · ";
  const nceiLink = (id) => `https://www.ncdc.noaa.gov/stormevents/eventdetails.jsp?id=${id}`;

  // ---------------------------------------------------------------- data
  // ?auto = the automated-track days (MesoNet v2, traced back to 35 dBZ; built separately at 12Z): every file
  // the page loads gets the "-auto" suffix, so nothing from those days touches the hand-tracked statistics
  const AUTO = new URLSearchParams(location.search).has("auto");
  const SFX = AUTO ? "-auto" : "";
  document.body.classList.toggle("auto-mode", AUTO);
  if (AUTO) { // AI part: tornadoes are SPC preliminary reports (points), drawn as red triangles
    $("pathsLbl").lastChild.textContent = " Tornado reports";
    $("showPaths").checked = true;
    $("pathsLbl").title = "SPC preliminary tornado reports (red triangles); a report near a mesocyclone makes it tornadic";
  }
  if ($("autoBtn")) {
    $("autoBtn").setAttribute("aria-pressed", AUTO);
    $("autoBtn").title = AUTO ? "Back to the hand-tracked days" : "Show only the automated-track days (MesoNet v2)";
    $("autoBtn").addEventListener("click", () => { location.href = location.pathname + (AUTO ? "" : "?auto"); });
  }
  let D;
  try {
    D = await fetch(`data${SFX}.json`, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
  } catch (e) {
    $("updated").textContent = AUTO ? "No automated-track days yet — the 12Z update hasn't produced any." : "Couldn't load data.json — has the nightly build run yet?";
    return;
  }
  const S = D.supercells, M = D.mesos, T = D.tornadoes, C = D.cases;

  M.forEach((m, i) => {
    m.i = i; m.t0 = m.pts[0][0]; m.t1 = m.pts[m.pts.length - 1][0];
    m.life = (m.t1 - m.t0) / 60; m.tornadic = m.tor.length > 0;
    m.km = 0;
    for (let k = 1; k < m.pts.length; k++) m.km += kmBetween(m.pts[k - 1][1], m.pts[k - 1][2], m.pts[k][1], m.pts[k][2]);
  });
  S.forEach((s, i) => {
    s.i = i;
    s.tornadic = s.mesos.some((mi) => M[mi].tornadic);
    s.tors = [...new Set(s.mesos.flatMap((mi) => M[mi].tor))];
    const starts = s.tors.map((ti) => T[ti]).filter((t) => t.ncei).map((t) => t.t0);
    s.firstTor = starts.length ? Math.min(...starts) : null;
    s.tt = s.firstTor != null ? (s.firstTor - s.t0) / 60 : null;
    s.date = C[s.case].date;
    const ends = s.mesos.map((mi) => M[mi].end).filter(Boolean);
    s.end = ends.length ? ends.sort((x, y) => ends.filter((e) => e === y).length - ends.filter((e) => e === x).length)[0] : "unknown";
  });
  T.forEach((t, i) => {
    t.i = i; t.sc = M[t.mesos[0]].sc;
    t.drawn = t.segs.filter((g) => g.path);
    t.mlabels = t.mesos.map((mi) => M[mi].label).join(", ");
  });
  const uniq = (ids) => [...new Set(ids)];
  window.__M = M; window.__S = S; window.__T = T;

  // a day with no tracks (automated days only) spans 12Z to 12Z
  const caseSpan = (c) => { const d0 = Date.parse(`${c.date}T12:00:00Z`) / 1000; return [d0, d0 + 86400]; };
  const emptyDays = C.filter((c) => !c.sc.length);
  const tMin = Math.min(...S.map((s) => s.t0), ...emptyDays.map((c) => caseSpan(c)[0]));
  const tMax = Math.max(...S.map((s) => s.t1), ...emptyDays.map((c) => caseSpan(c)[1]));
  const H = 3600, lo = Math.floor(tMin / H) * H, hi = Math.ceil(tMax / H) * H;
  let win = [lo, hi];
  let dayOnly = null; // case index while a single day is picked: only that day's storms are shown

  // header + notices
  const gen = new Date(D.generated);
  // AI part: live note on the morning's 12Z automated run, from auto-status.json on the "status" branch
  // (written by each stage of .github/workflows/auto-tracks.yml); checked every minute while a run is going
  if (AUTO) {
    const STATUS_URL = "https://raw.githubusercontent.com/mdflournoy/supercell-site/status/auto-status.json";
    const STAGE = { model: "running the model", publishing: "computing environments and warnings", deploying: "publishing", radar: "building the radar loop" };
    const have = new Set(C.map((c) => c.file.slice(0, 8)));
    const local = (iso) => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    const ago = (iso) => { const m = Math.round((Date.now() - Date.parse(iso)) / 60000); return m < 1 ? "just now" : m < 60 ? `${m} min ago` : `${Math.round(m / 60)} h ago`; };
    let timer = null;
    const poll = async () => {
      let st;
      try {
        const r = await fetch(`${STATUS_URL}?t=${Math.floor(Date.now() / 60000)}`, { cache: "no-store" });
        if (!r.ok) throw new Error(r.status);
        st = await r.json();
      } catch (_) { return; }
      const day = new Date(`${st.day.slice(0, 4)}-${st.day.slice(4, 6)}-${st.day.slice(6, 8)}T12:00:00Z`)
        .toLocaleDateString([], { month: "short", day: "numeric", timeZone: "UTC" });
      const areas = Object.values(st.areas || {}), nDone = areas.filter((v) => v === "done").length;
      let dot = "run", text;
      if (st.stage === "done") {
        dot = "ok";
        const d0 = new Date(Date.UTC(+st.day.slice(0, 4), +st.day.slice(4, 6) - 1, +st.day.slice(6, 8)));
        const d1 = new Date(d0.getTime() + 86400000);
        const fmt = (d) => `${d.getUTCDate()} ${d.toLocaleString("en-US", { month: "long", timeZone: "UTC" })} ${d.getUTCFullYear()}`;
        text = `12z ${fmt(d0)} - 12z ${fmt(d1)} complete`;
      } else if (st.stage === "failed") {
        dot = "bad";
        text = `${day} run failed · ${st.message || ""} <span class="dim">(${ago(st.updated)})</span>`;
      } else if (Date.now() - Date.parse(st.updated) > 3 * 3600e3) {
        // in progress but silent for 3 h: the run died without saying so; don't show it as running
        dot = "bad";
        text = `${day} run stopped without finishing (last update ${local(st.updated)}, ${ago(st.updated)})`;
      } else {
        const step = STAGE[st.stage] || st.stage;
        const prog = st.stage === "model" && areas.length ? ` (area${areas.length > 1 ? "s" : ""}: ${nDone} of ${areas.length} done)` : "";
        text = `${day} run in progress: ${step}${prog} · started ${local(st.started)} <span class="dim">· updated ${ago(st.updated)}</span>`;
      }
      const link = st.run_url && dot !== "ok" ? ` · <a href="${st.run_url}" target="_blank" rel="noopener">details</a>` : "";
      $("runNote").innerHTML = `<span class="dot ${dot}"></span><span>${text}${link}</span>`;
      $("runNote").hidden = false;
      clearTimeout(timer);
      if (st.stage !== "done" && st.stage !== "failed") timer = setTimeout(poll, 60000);
    };
    poll();
  }
  $("updated").textContent = (AUTO ? `Automated tracks (MesoNet v2, traced back to 35 dBZ; tornadoes from SPC preliminary reports${D.tor_pairing ? ` within ${D.tor_pairing.km} km and ${D.tor_pairing.min} min of a mesocyclone` : ""}) · ` : "")
    + `${C.length} day${C.length === 1 ? "" : "s"} · updated ${gen.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}`;
  $("foot").textContent = `Built from ${C.length} MesoTrack file${C.length === 1 ? "" : "s"}` + (D.problems.length ? ` · ${D.problems.length} parse warning(s), see console` : "");
  if (D.problems.length) console.warn("Data build warnings:\n" + D.problems.join("\n"));
  if (D.ncei_missing) {
    $("ncei-warn").textContent = `${D.ncei_missing} linked tornado${D.ncei_missing === 1 ? " wasn't" : "es weren't"} found in the tornado database or in NCEI Storm Events (NCEI typically publishes ~2–3 months after an event). They still count toward tornadic totals but have no path on the map or start time for the timing chart until the record exists.`;
    $("ncei-warn").classList.add("show");
  }

  // ---------------------------------------------------------------- map
  const map = L.map("map", { preferCanvas: true, zoomSnap: 0.25, worldCopyJump: true }).setView([36, -92], 5);
  const renderer = L.canvas({ tolerance: 6 });
  map.createPane("refPane").style.zIndex = 350; // labels/boundaries: above basemap, below tracks
  map.getPane("refPane").style.pointerEvents = "none";
  // Basemap: OpenFreeMap vector tiles (no API key) rendered by MapLibre, so labels and
  // boundaries stay sharp on high-DPI screens. Falls back to Esri raster tiles if WebGL
  // or OpenFreeMap is unavailable.
  const isDark = () => css("--surface").toLowerCase() === "#1a1a19";
  const OFM = "https://tiles.openfreemap.org/styles/";
  const OFM_ATTR = '<a href="https://openfreemap.org" target="_blank" rel="noopener">OpenFreeMap</a> &copy; <a href="https://www.openmaptiles.org/" target="_blank" rel="noopener">OpenMapTiles</a> &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> contributors';
  const styleCache = {};
  async function vectorStyle(dark) {
    const name = dark ? "dark" : "positron";
    if (styleCache[name]) return styleCache[name];
    const st = await fetch(OFM + name).then((r) => { if (!r.ok) throw new Error("style " + r.status); return r.json(); });
    // Replace sub-national boundary layers with explicit state + county lines.
    const isSub = (l) => l["source-layer"] === "boundary" && /state|boundary_3/.test(l.id);
    const at = Math.max(0, st.layers.findIndex(isSub));
    st.layers = st.layers.filter((l) => !isSub(l));
    const land = ["!=", ["get", "maritime"], 1];
    const mk = (id, lvl, color, w, minzoom) => ({
      id, type: "line", source: "openmaptiles", "source-layer": "boundary", minzoom,
      filter: ["all", ["==", ["get", "admin_level"], lvl], land],
      layout: { "line-join": "round", "line-cap": "round" },
      paint: { "line-color": color, "line-width": ["interpolate", ["linear"], ["zoom"], ...w] },
    });
    st.layers.splice(at, 0,
      mk("mt-county", 6, dark ? "#3b3b38" : "#d2d0c8", [5, 0.3, 8, 0.7, 12, 1.2], 5),
      mk("mt-state", 4, dark ? "#64635e" : "#a8a69e", [3, 0.6, 6, 1.1, 10, 1.8], 2));
    return (styleCache[name] = st);
  }
  const webgl = (() => { try { const c = document.createElement("canvas"); return !!(c.getContext("webgl2") || c.getContext("webgl")); } catch (_) { return false; } })();
  let gl = null, vectorOK = !!(window.maplibregl && L.maplibreGL && webgl), tiles = [];
  const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/";
  async function setTiles() {
    const dark = isDark();
    if (L.isGL) { // globe preview (globe.html + lgl.js): the whole map is MapLibre
      try { map.setBasemap(await vectorStyle(dark), OFM_ATTR); }
      catch (e) {
        console.warn("Vector basemap unavailable; using raster tiles.", e);
        const v = dark ? "Dark" : "Light", src = (n) => ({ type: "raster", tileSize: 256, maxzoom: 16, tiles: [`${ESRI}World_${v}_Gray_${n}/MapServer/tile/{z}/{y}/{x}`] });
        map.setBasemap({ version: 8, sources: { b: src("Base"), r: src("Reference") },
          layers: [{ id: "bg", type: "background", paint: { "background-color": dark ? "#262624" : "#e9e8e4" } }, { id: "b", type: "raster", source: "b" }, { id: "r", type: "raster", source: "r", paint: { "raster-opacity": 0.9 } }] },
        "Basemap &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors");
      }
      return;
    }
    if (vectorOK) {
      try {
        const style = await vectorStyle(dark);
        if (!gl) {
          gl = L.maplibreGL({ style, interactive: false }).addTo(map);
          map.attributionControl.addAttribution(OFM_ATTR);
        } else {
          gl.getMaplibreMap().setStyle(style);
        }
        return;
      } catch (e) {
        console.warn("Vector basemap unavailable; using raster tiles.", e);
        vectorOK = false;
        if (gl) { map.removeLayer(gl); map.attributionControl.removeAttribution(OFM_ATTR); gl = null; }
      }
    }
    setRasterTiles();
  }
  function setRasterTiles() {
    tiles.forEach((t) => map.removeLayer(t));
    const v = isDark() ? "Dark" : "Light";
    const opts = { maxZoom: 16, maxNativeZoom: 16, attribution: "Basemap &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors" };
    const base = L.tileLayer(`${ESRI}World_${v}_Gray_Base/MapServer/tile/{z}/{y}/{x}`, opts);
    const ref = L.tileLayer(`${ESRI}World_${v}_Gray_Reference/MapServer/tile/{z}/{y}/{x}`, { ...opts, attribution: "", pane: "refPane", opacity: 0.9 });
    let failed = 0;
    base.on("tileerror", () => {
      if (++failed === 6) {
        tiles.forEach((t) => map.removeLayer(t));
        tiles = [L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }).addTo(map)];
        tiles[0].bringToBack();
      }
    });
    tiles = [base.addTo(map), ref.addTo(map)];
    base.bringToBack();
  }
  L.control.scale({ imperial: true, metric: true }).addTo(map);

  const layer = L.layerGroup().addTo(map);
  map.createPane("trkLabels").style.zIndex = 450;
  map.getPane("trkLabels").style.pointerEvents = "none";

  // ---- AzShear coloring (MRMS peak AzShear within 2 km, 1e-3 s^-1), plasma colormap
  const PLASMA = ["#0d0887", "#41049d", "#6a00a8", "#8f0da4", "#b12a90", "#cc4778", "#e16462", "#f2844b", "#fca636", "#fcce25", "#f0f921"];
  const AZ_MAX = 15;           // top of the color scale (values above are drawn at the top color)
  const AZ_LEVELS = { lo: { idx: 3, name: "Low-level", layer: "0–2 km AGL" }, mid: { idx: 4, name: "Mid-level", layer: "3–6 km AGL" } };
  let azMode = null;           // null (off) | "lo" | "mid"
  const hexToRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  function azColor(v) {
    const f = Math.max(0, Math.min(1, v / AZ_MAX)) * (PLASMA.length - 1);
    const i = Math.min(PLASMA.length - 2, Math.floor(f)), k = f - i;
    const a = hexToRgb(PLASMA[i]), b = hexToRgb(PLASMA[i + 1]);
    return `rgb(${a.map((x, j) => Math.round(x + (b[j] - x) * k)).join(",")})`;
  }
  const hasAz = M.some((m) => m.az && m.az.length);
  const AzControl = L.Control.extend({
    options: { position: "topright" },
    onAdd() {
      const el = L.DomUtil.create("div", "az-ctl");
      el.innerHTML = `
        <button class="az-toggle" aria-pressed="false" title="${hasAz ? "Color tracks by MRMS AzShear" : "AzShear data not available yet"}" ${hasAz ? "" : "disabled"}>AzShear</button>
        <div class="az-opts" hidden>
          <div class="az-seg" role="radiogroup" aria-label="AzShear level">
            <button role="radio" data-l="lo" aria-checked="true">Low-level</button>
            <button role="radio" data-l="mid" aria-checked="false">Mid-level</button>
          </div>
          <div class="az-bar" style="background:linear-gradient(90deg,${PLASMA.join(",")})"></div>
          <div class="az-scale"><span>0</span><span>${AZ_MAX / 2}</span><span>${AZ_MAX}+</span></div>
          <div class="az-unit" id="azUnit"></div>
          <div class="az-unit"><i class="az-nodata"></i>no data</div>
        </div>`;
      L.DomEvent.disableClickPropagation(el);
      L.DomEvent.disableScrollPropagation(el);
      const tog = el.querySelector(".az-toggle"), opts = el.querySelector(".az-opts");
      const sync = () => {
        tog.setAttribute("aria-pressed", azMode ? "true" : "false");
        opts.hidden = !azMode;
        el.querySelectorAll(".az-seg button").forEach((b) => b.setAttribute("aria-checked", b.dataset.l === azMode ? "true" : "false"));
        if (azMode) el.querySelector("#azUnit").textContent = `Peak AzShear, ${AZ_LEVELS[azMode].layer} (10⁻³ s⁻¹)`;
      };
      tog.addEventListener("click", () => { azMode = azMode ? null : "lo"; sync(); render(); });
      el.querySelectorAll(".az-seg button").forEach((b) => b.addEventListener("click", () => { azMode = b.dataset.l; sync(); render(); }));
      sync();
      return el;
    },
  });
  new AzControl().addTo(map);
  let scLines = {}; // supercell idx -> [meso polylines]
  let scTors = {};  // supercell idx -> [tornado lines/halos/dots]

  function mesoPopup(m) {
    const s = S[m.sc];
    const tors = m.tor.map((ti) => T[ti]);
    const torRows = tors.length
      ? tors.map((t) => t.src === "spc"
        ? `<tr><td><span class="ef-chip">▼</span></td><td>SPC report ${fmtHM(t.t0)} · ${t.where} <span class="dim">(${t.pair_km} km, ${Math.abs(t.pair_min)} min from the track)</span>${t.text ? `<br><span class="dim">${t.text}</span>` : ""}</td></tr>`
        : t.ncei
        ? `<tr><td><span class="ef-chip">${efLabel(t.ef)}</span></td><td>${fmtHM(t.t0)}–${fmtHM(t.t1)} · ${t.where}${t.len != null ? ` · ${t.len} mi` : ""}${t.segs.length > 1 ? ` · ${t.segs.length} segments` : ""}${t.dth ? ` · ${t.dth} death${t.dth > 1 ? "s" : ""}` : ""}</td></tr>`
        : `<tr><td><span class="ef-chip">?</span></td><td>Event ${t.id ?? "—"} not found yet</td></tr>`).join("")
      : `<tr><td>Tornadoes</td><td>None</td></tr>`;
    return `<div class="pop">
      <h3>Meso ${m.label} · supercell ${s.label}</h3>
      <div class="meta">${s.date}</div>
      <table>
        <tr><td>Tracked</td><td>${fmtT(m.t0)} → ${fmtHM(m.t1)} (${dur(m.life)})</td></tr>
        <tr><td>Scans</td><td>${m.pts.length}</td></tr>
        <tr><td>Supercell end</td><td>${s.end}${s.merged_into ? ` (merged into ${s.merged_into})` : ""}</td></tr>
        ${m.az && m.az.length ? `<tr><td>Peak AzShear</td><td>${["lo", "mid"].map((l) => { const vs = m.az.map((p) => p[AZ_LEVELS[l].idx]).filter((v) => v != null); return `${AZ_LEVELS[l].name.toLowerCase()} ${vs.length ? Math.max(...vs) : "—"}`; }).join(" · ")} (10⁻³ s⁻¹)</td></tr>` : ""}
        <tr><td>Supercell</td><td>${s.mesos.length} meso${s.mesos.length > 1 ? "s" : ""}, ${dur((s.t1 - s.t0) / 60)}${s.tt != null ? `, 1st tornado +${dur(s.tt)}` : ""}</td></tr>
        ${torRows}
      </table></div>`;
  }

  function highlight(si, on) {
    (scLines[si] || []).forEach((l) => l.setStyle({ weight: on ? l.options._w + 2 : l.options._w, opacity: on ? 1 : l.options._o }));
    (scTors[si] || []).forEach((l) => {
      if (l.options._r != null) l.setRadius(on ? l.options._r + 1.5 : l.options._r);
      else l.setStyle({ weight: on ? l.options._w + 3 : l.options._w });
    });
    // AI part: that supercell's paired tornado reports (triangles are HTML markers: a class makes them bigger)
    document.querySelectorAll(`.tr-tri[data-sc~="s${si}"]`).forEach((el) => el.classList.toggle("hl", on));
  }

  // automated tracks: why a meso's start/end is likely cut off
  function edgeNote(m) {
    if (!m.edge) return "";
    const why = (w) => w.split("+").map((x) => (x === "area" ? "edge of the analyzed area" : "start/end of the 12Z–12Z window")).join(" and ");
    const parts = [];
    if (m.edge[0]) parts.push(`starts at the ${why(m.edge[0])}`);
    if (m.edge[1]) parts.push(`ends at the ${why(m.edge[1])}`);
    return `<br><span style="color:var(--edge)">⚠ ${parts.join("; ")} — likely cut off</span>`;
  }
  function drawMap(sel) {
    layer.clearLayers(); scLines = {}; scTors = {}; envDots = [];
    const [a, b] = win, clip = true;
    const showNon = $("showNon").checked, showTor = $("showTorM").checked, showPaths = $("showPaths").checked;
    const surface = css("--surface"), nonC = css("--nontor"), torC = css("--tor"), pathC = css("--torpath");
    const order = sel.mesos.slice().sort((x, y) => M[x].tornadic - M[y].tornadic); // tornadic on top
    if ($("showSpc").checked && SPC) drawSpc();
    if ($("showWarn").checked && WARN) drawWarn(sel, a, b, showNon, showTor);
    if ($("showEnv").checked && ENV) drawEnv(sel, a, b, showNon, showTor, torC, nonC);
    const labelsOn = b - a <= 36 * 3600, labels = [];
    for (const mi of order) {
      const m = M[mi];
      if (m.tornadic ? !showTor : !showNon) continue;
      if (scShow && !scShow.has(m.sc)) continue;
      let pts = m.pts;
      if (clip) pts = pts.filter((p) => p[0] >= a && p[0] <= b);
      if (!pts.length) continue;
      const latlngs = pts.map((p) => [p[1], p[2]]);
      let azPts = azMode && m.az ? m.az : null;
      if (azPts && clip) azPts = azPts.filter((p) => p[0] >= a && p[0] <= b);
      const azOn = !!(azPts && azPts.length > 1);
      const w = azOn ? 7 : (m.tornadic ? 3 : 2.25), o = azOn ? 1 : (m.tornadic ? 0.95 : 0.8);
      if (m.edge && latlngs.length > 1) {
        // automated track whose start and/or end is at the edge of the analysed area or time: dashed red outline
        // (not the tornadic color) -- that end is likely cut off
        L.polyline(latlngs, { renderer, color: css("--edge"), weight: w + 7, opacity: 0.9, lineCap: "butt", lineJoin: "round", dashArray: "7 5", _under: true, interactive: false }).addTo(layer);
      }
      // halo in the background color under each track, like the labels' glow, so tracks stand out over the
      // basemap, the outlook and warnings
      if (latlngs.length > 1) L.polyline(latlngs, { renderer, color: css("--surface"), weight: w + 4, opacity: 0.85, lineCap: "round", lineJoin: "round", interactive: false }).addTo(layer);
      const line = (latlngs.length > 1 ? L.polyline(latlngs, { renderer, color: m.tornadic ? torC : nonC, weight: w, opacity: o, lineCap: "round", lineJoin: "round", _w: w, _o: o })
        : L.circleMarker(latlngs[0], { renderer, radius: 3, color: m.tornadic ? torC : nonC, weight: 2, _w: 2, _o: 1 }));
      line.bindTooltip(`<b>${S[m.sc].date} · ${m.label}</b><br>${fmtHM(m.t0)}–${fmtHM(m.t1)} · ${dur(m.life)}${m.tornadic ? ` · ${m.tor.length} tornado${m.tor.length > 1 ? "es" : ""}` : ""}${edgeNote(m)}`, { className: "mt-tip", sticky: true, direction: "top", offset: [0, -8] });
      line.bindPopup(() => mesoPopup(m), { maxWidth: 420 });
      line.on("mouseover", () => highlight(m.sc, true)).on("mouseout", () => highlight(m.sc, false));
      line.addTo(layer);
      (scLines[m.sc] ||= []).push(line);
      if (labelsOn) labels.push([latlngs[0], m.label, m.tornadic ? torC : nonC]);
      if (azOn) {
        // fill: one segment per MRMS interval, colored by the mean of its endpoint values
        const vi = AZ_LEVELS[azMode].idx, noData = css("--az-nodata");
        for (let k = 0; k < azPts.length - 1; k++) {
          const v0 = azPts[k][vi], v1 = azPts[k + 1][vi];
          const v = v0 == null ? v1 : v1 == null ? v0 : (v0 + v1) / 2;
          const seg = L.polyline([[azPts[k][1], azPts[k][2]], [azPts[k + 1][1], azPts[k + 1][2]]],
            { renderer, color: v == null ? noData : azColor(v), weight: 3.5, opacity: 1, lineCap: "round", interactive: false, _w: 3.5, _o: 1 });
          seg.addTo(layer);
          scLines[m.sc].push(seg);
        }
      }
    }

    // a dot where each environment slice's apex sits on its parent track (drawn above the tracks)
    envDots.sort((x, y) => x[2] - y[2]); // pinned dots last, on top
    for (const [e, c, pinned] of envDots) {
      const m = M[e.m];
      const dot = pinned
        ? L.circleMarker([e.lat, e.lon], { renderer, radius: 8, color: css("--ink"), weight: 3, fillColor: c, fillOpacity: 1, _r: 8 })
        : L.circleMarker([e.lat, e.lon], { renderer, radius: 4, color: css("--surface"), weight: 1.5, fillColor: c, fillOpacity: 1, _r: 4 });
      dot.on("mouseover", (ev) => { highlight(m.sc, true); showEnvTip(e, ev.originalEvent); })
        .on("mousemove", (ev) => placeEnvTip(ev.originalEvent))
        .on("mouseout", () => { highlight(m.sc, false); hideEnvTip(); })
        .on("click", (ev) => { L.DomEvent.stop(ev); pinEnv(e, ev.originalEvent); });
      dot.addTo(layer);
      (scTors[m.sc] ||= []).push(dot);
    }
    envDots = [];

    // meso IDs on the map when looking at about one day
    for (const [ll, txt, c] of labels) {
      L.marker(ll, { icon: L.divIcon({ className: "trk-label", html: `<span style="color:${c}">${txt}</span>`, iconSize: null, iconAnchor: [-4, 8] }),
        interactive: false, keyboard: false, pane: "trkLabels" }).addTo(layer);
    }

    if (showPaths) {
      for (const ti of sel.paths) {
        const t = T[ti];
        if (t.src === "spc") continue;   // reports: triangles (below)
        if (scShow && !t.mesos.some((mi) => scShow.has(M[mi].sc))) continue;
        const tip = `<b>${efLabel(t.ef)} tornado</b> <b>(${t.mlabels})</b>${t.segs.length > 1 ? ` · ${t.segs.length} segments` : ""}<br>${fmtT(t.t0)}–${fmtHM(t.t1)}<br>${t.where}${t.len != null ? ` · ${t.len} mi` : ""}${t.wid ? ` · max ${t.wid} yd` : ""}`;
        const segRows = t.segs.map((g) => `<tr><td><span class="ef-chip">${efLabel(g.ef)}</span></td><td>${fmtHM(g.t0)}–${fmtHM(g.t1)} · ${g.where}${g.len != null ? ` · ${g.len} mi` : ""} · <a href="${nceiLink(g.event)}" target="_blank" rel="noopener">${g.event}</a>${t.linked.includes(g.event) ? " ◂ linked" : ""}${g.path ? "" : " (no location)"}</td></tr>`).join("");
        const pop = `<div class="pop"><h3>${efLabel(t.ef)} tornado (${t.mlabels})${t.segs.length > 1 ? ` · ${t.segs.length} segments` : ""}</h3><div class="meta">Meso ${t.mlabels} · supercell ${S[t.sc].label} · ${S[t.sc].date}</div><table>
            <tr><td>Time</td><td>${fmtT(t.t0)} → ${fmtHM(t.t1)} (${dur((t.t1 - t.t0) / 60)})</td></tr><tr><td>Location</td><td>${t.where}</td></tr>
            <tr><td>Path</td><td>${t.len ?? "—"} mi total · max width ${t.wid ?? "—"} yd</td></tr><tr><td>Casualties</td><td>${t.inj} injuries, ${t.dth} deaths</td></tr>
            ${t.partial ? `<tr><td>Note</td><td>From NCEI only; other segments may exist</td></tr>` : ""}
            </table><table style="margin-top:8px">${segRows}</table></div>`;
        // 1) all segment lines (halo, then line); 2) endpoint dots, smallest first so the
        //    wider segment's dot sits on top where two segments meet.
        const shapes = [], dots = [];
        const scList = uniq(t.mesos.map((mi) => M[mi].sc));
        const reg = (l) => { scList.forEach((si) => (scTors[si] ||= []).push(l)); return l; };
        for (const g of t.drawn) {
          const w = [3.5, 4.5, 5.5, 7, 8.5, 10][efNum(g.ef)] ?? 3.5;
          const same = g.path[0][0] === g.path[1][0] && g.path[0][1] === g.path[1][1];
          if (!same) {
            reg(L.polyline(g.path, { renderer, color: surface, weight: w + 3, opacity: 0.9, lineCap: "round", interactive: false, _w: w + 3 })).addTo(layer); // halo
            shapes.push(reg(L.polyline(g.path, { renderer, color: pathC, weight: w, opacity: 1, lineCap: "round", _w: w })));
            dots.push([g.path[0], w], [g.path[1], w]);
          } else {
            dots.push([g.path[0], w]);
          }
        }
        dots.sort((x, y) => x[1] - y[1]);
        for (const [ll, w] of dots) {
          shapes.push(reg(L.circleMarker(ll, { renderer, radius: w / 2 + 1.5, color: surface, weight: 1.75, fillColor: pathC, fillOpacity: 1, _r: w / 2 + 1.5 })));
        }
        shapes.forEach((sh) => sh.bindTooltip(tip, { className: "mt-tip", sticky: true, direction: "top", offset: [0, -8] }).bindPopup(pop, { maxWidth: 440 })
          .on("mouseover", () => scList.forEach((si) => highlight(si, true))).on("mouseout", () => scList.forEach((si) => highlight(si, false))).addTo(layer));
      }
    }
    // AI part, LIFT field case picked: the box(es) the model ran on (dashed gray) and the platform sites
    const liftC = AUTO && dayOnly != null && C[dayOnly].auto && C[dayOnly].auto.source === "lift" ? C[dayOnly].auto : null;
    if (liftC) {
      for (const [la0, la1, lo0, lo1] of liftC.boxes || [])
        L.polyline([[la0, lo0], [la0, lo1], [la1, lo1], [la1, lo0], [la0, lo0]], { renderer, color: css("--muted"), weight: 1.6, opacity: 0.85,
          dashArray: "6 5", interactive: false }).addTo(layer);
      if ($("showPlat").checked) {
        const sites = new Map();
        for (const p of liftC.platforms || []) {
          const k = `${p.lat.toFixed(3)},${p.lon.toFixed(3)}`;
          if (!sites.has(k)) sites.set(k, []);
          sites.get(k).push(p);
        }
        const xIcon = `<svg width="14" height="14" viewBox="0 0 14 14"><path d="M2.5 2.5 L11.5 11.5 M11.5 2.5 L2.5 11.5" stroke="${surface}" stroke-width="4.2" stroke-linecap="round"/><path d="M2.5 2.5 L11.5 11.5 M11.5 2.5 L2.5 11.5" stroke="${css("--platform")}" stroke-width="2.3" stroke-linecap="round"/></svg>`;
        for (const ps of sites.values()) {
          const { lat, lon } = ps[0];
          L.marker([lat, lon], { icon: L.divIcon({ className: "lift-site", html: xIcon, iconSize: null, iconAnchor: [7, 7] }),
            interactive: false, keyboard: false, pane: "trkLabels" }).addTo(layer);
          const rows = ps.sort((x, y) => (x.t0 || 0) - (y.t0 || 0)).map((p) =>
            `<b>${p.i}</b> ${p.t0 ? fmtHM(p.t0) : ""}${p.t1 ? `–${fmtHM(p.t1)}` : ""}${p.scan ? ` · ${p.scan}` : ""}${p.sc ? ` · ${p.sc}` : ""}`).join("<br>");
          L.circleMarker([lat, lon], { renderer, radius: 8, color: surface, weight: 0, opacity: 0, fillColor: surface, fillOpacity: 0.01, _r: 8 })
            .bindTooltip(`<b>LIFT platform site</b> (${lat.toFixed(3)}, ${lon.toFixed(3)})<br>${rows}`, { className: "mt-tip", sticky: true, direction: "top", offset: [0, -8] })
            .addTo(layer);
        }
      }
    }
    // AI part: SPC preliminary tornado reports, red upside-down triangles; paired ones belong to a mesocyclone
    if (showPaths && AUTO && D.reports) {
      const tri = `<svg width="16" height="15" viewBox="0 0 16 15"><path d="M1.5 1.5 H14.5 L8 13.5 Z" fill="${css("--report")}" stroke="${surface}" stroke-width="1.6" stroke-linejoin="round"/></svg>`;
      // unpaired reports (no mesocyclone close enough, e.g. QLCS) stay on the map, faint
      for (const r of D.reports) {
        if (r.t < a || r.t > b || (dayOnly != null && r.case !== dayOnly)) continue;
        const t = r.tor != null ? T[r.tor] : null;
        if (scShow && !(t && t.mesos.some((mi) => scShow.has(M[mi].sc)))) continue;
        const scAttr = t ? uniq(t.mesos.map((mi) => `s${M[mi].sc}`)).join(" ") : "";
        L.marker([r.lat, r.lon], { icon: L.divIcon({ className: "tor-report", html: `<div class="tr-tri${t ? "" : " unpaired"}" data-sc="${scAttr}">${tri}</div>`, iconSize: null, iconAnchor: [8, 7] }),
          interactive: false, keyboard: false, pane: "trkLabels" }).addTo(layer);
        const pair = t ? `paired with meso <b>${t.mlabels}</b> (${t.pair_km} km, ${Math.abs(t.pair_min)} min from its track)` : "not paired with a mesocyclone";
        const hit = L.circleMarker([r.lat, r.lon], { renderer, radius: 8, color: surface, weight: 0, opacity: 0, fillColor: surface, fillOpacity: 0.01, _r: 8 })
          .bindTooltip(`<b>Tornado report</b> ${fmtT(r.t)}<br>${r.where}<br>${pair}`, { className: "mt-tip", sticky: true, direction: "top", offset: [0, -8] })
          .bindPopup(`<div class="pop"><h3>SPC preliminary tornado report</h3><div class="meta">${fmtT(r.t)} · ${r.where}</div><table>
            <tr><td>Mesocyclone</td><td>${pair}</td></tr>${r.text ? `<tr><td>Comments</td><td>${r.text}</td></tr>` : ""}</table></div>`, { maxWidth: 420 });
        if (t) {
          const scList = uniq(t.mesos.map((mi) => M[mi].sc));
          hit.on("mouseover", () => scList.forEach((si) => highlight(si, true))).on("mouseout", () => scList.forEach((si) => highlight(si, false)));
        }
        hit.addTo(layer);
      }
    }
  }

  // ---------------------------------------------------------------- HRRR inflow environments
  let ENV = null, envLoading = null, scShow = null; // scShow: Set of visible supercell indices, or null = all
  let ENV_COLS = [];
  async function loadEnv() {
    if (ENV) return ENV;
    envLoading ||= fetch(`env${SFX}.json`, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then((d) => { ENV_COLS = d.cols || []; ENV = d.recs || d; return ENV; }).catch((err) => { console.warn("env.json:", err); ENV = []; return ENV; });
    return envLoading;
  }
  // AI part: the hand-tracked days' environments, drawn dashed behind the AI violins as a reference
  let REF = null, refLoading = null;
  function loadRef() {
    if (!AUTO) return Promise.resolve(null);
    refLoading ||= Promise.all(["data.json", "env.json"].map((f) => fetch(f, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })))
      .then(([d, e]) => {
        const M = d.mesos, S = d.supercells, T = d.tornadoes;
        M.forEach((m) => { m.t0 = m.pts[0][0]; m.tornadic = m.tor.length > 0; });
        S.forEach((sc) => { sc.tornadic = sc.mesos.some((mi) => M[mi].tornadic); });
        REF = { M, S, T, ENV: e.recs || e, cols: e.cols || [] };
        return REF;
      }).catch((err) => { console.warn("hand-tracked reference:", err); return null; });
    return refLoading;
  }
  const ENV_R = 40, ENV_HALF = 45; // km, degrees (matches scripts/hrrr_env.py)
  function wedge(lat, lon, dir) {
    const pts = [[lat, lon]], kx = 111.2 * Math.cos(lat * Math.PI / 180);
    for (let b = dir - ENV_HALF; b <= dir + ENV_HALF + 1e-6; b += 2.5) {
      const r = b * Math.PI / 180;
      pts.push([lat + ENV_R * Math.cos(r) / 111.2, lon + ENV_R * Math.sin(r) / kx]);
    }
    return pts;
  }
  let envDots = [];
  // soundings currently shown in pinned windows (record -> number of windows showing it): their slice and dot
  // are drawn on top, larger and bolder, so it is obvious where the pinned sounding is from
  const envPinned = new Map();
  const pinShow = (e, d) => {
    const n = (envPinned.get(e) || 0) + d;
    if (n > 0) envPinned.set(e, n); else envPinned.delete(e);
  };
  function drawEnv(sel, a, b, showNon, showTor, torC, nonC) {
    const want = new Set(sel.mesos);
    const recs = ENV.filter((e) => e.dir != null && (envPinned.has(e) || (want.has(e.m) && e.t >= a - 1800 && e.t <= b + 1800)))
      .sort((x, y) => envPinned.has(x) - envPinned.has(y) || M[x.m].tornadic - M[y.m].tornadic);
    for (const e of recs) {
      const m = M[e.m], pinned = envPinned.has(e);
      if (!pinned && (m.tornadic ? !showTor : !showNon)) continue;
      if (!pinned && scShow && !scShow.has(m.sc)) continue;
      const c = m.tornadic ? torC : nonC;
      const W0 = pinned ? 3.5 : 1.25, F0 = pinned ? 0.55 : 0.3;
      const poly = L.polygon(wedge(e.lat, e.lon, e.dir), { renderer, color: c, weight: W0, opacity: pinned ? 1 : 0.9, fillColor: c, fillOpacity: F0, _w: W0 });
      envDots.push([e, c, pinned]);
      const on = (ev) => { poly.setStyle({ weight: pinned ? 4.5 : 3, fillOpacity: pinned ? 0.65 : 0.45 }); highlight(m.sc, true); showEnvTip(e, ev.originalEvent); };
      const off = () => { poly.setStyle({ weight: W0, fillOpacity: F0 }); highlight(m.sc, false); hideEnvTip(); };
      poly.on("mouseover", on).on("mousemove", (ev) => placeEnvTip(ev.originalEvent)).on("mouseout", off)
        .on("click", (ev) => { L.DomEvent.stop(ev); pinEnv(e, ev.originalEvent); });
      poly._envOn = on; poly._envOff = off;
      poly.addTo(layer);
    }
  }

  // ---------------------------------------------------------------- NWS warnings and statements
  // warnings.json (scripts/build_data.py + scripts/nws_products.py): tornado / severe thunderstorm warning
  // polygons as issued and special weather statement polygons, each tied to the mesos it was issued for.
  let WARN = null, warnLoading = null;
  async function loadWarn() {
    if (WARN) return WARN;
    warnLoading ||= fetch(`warnings${SFX}.json`, { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then((d) => { WARN = d.recs || []; return WARN; }).catch((err) => { console.warn("warnings.json:", err); WARN = []; return WARN; });
    return warnLoading;
  }
  const WARN_KIND = {
    TO: { name: "Tornado Warning", box: "warnTor", c: "--w-tor", z: 3 },
    SV: { name: "Severe Thunderstorm Warning", box: "warnSvr", c: "--w-svr", z: 2 },
    SPS: { name: "Special Weather Statement", box: "warnSps", c: "--w-sps", z: 1 },
  };
  const titleCase = (v) => String(v).toLowerCase().replace(/\b\w/g, (x) => x.toUpperCase());
  function warnTags(w) {
    const g = w.tags || {}, out = [];
    if (g.is_emergency || g.max_is_emergency) out.push("Tornado emergency");
    if (g.is_pds || g.max_is_pds) out.push("PDS");
    if (g.tornadotag) out.push(`Tornado: ${titleCase(g.tornadotag)}`);
    if (g.damagetag) out.push(`Damage threat: ${titleCase(g.damagetag)}`);
    const hail = g.max_hailtag ?? g.hailtag ?? g.hail, wind = g.max_windtag ?? g.windtag ?? g.wind;
    if (hail != null && hail !== "" && +hail > 0) out.push(`Hail ${hail} in`);
    if (wind != null && wind !== "" && +wind > 0) out.push(`Wind ${wind} mph`);
    if (g.landspout) out.push(`Landspout: ${titleCase(g.landspout)}`);
    if (g.waterspout) out.push(`Waterspout: ${titleCase(g.waterspout)}`);
    return out;
  }
  function drawWarn(sel, a, b, showNon, showTor) {
    const want = new Set(sel.mesos.filter((mi) => (M[mi].tornadic ? showTor : showNon) && (!scShow || scShow.has(M[mi].sc))));
    const recs = WARN.filter((w) => $(WARN_KIND[w.k].box).checked && w.iss <= b && (w.exp ?? w.iss) >= a && w.m.some((mi) => want.has(mi)))
      .sort((x, y) => WARN_KIND[x.k].z - WARN_KIND[y.k].z || x.iss - y.iss);
    for (const w of recs) {
      const K = WARN_KIND[w.k], c = css(K.c);
      const ms = w.m.filter((mi) => want.has(mi)), scs = uniq(ms.map((mi) => M[mi].sc));
      const mlab = ms.map((mi) => M[mi].label).join(", ");
      const tags = warnTags(w);
      const head = `${K.name}${w.n != null ? ` #${w.n}` : ""} · ${w.wfo}`;
      const when = `${fmtT(w.iss)} → ${w.exp ? fmtHM(w.exp) : "—"}${w.exp ? ` (${dur((w.exp - w.iss) / 60)})` : ""}`;
      const tip = `<b>${head}</b><br>${when}<br>Issued for meso ${mlab}${tags.length ? `<br>${tags.join(" · ")}` : ""}`;
      const pop = `<div class="pop"><h3>${head}</h3><div class="meta">${S[scs[0]].date} · polygon as issued</div><table>
          <tr><td>Valid</td><td>${when}</td></tr>
          <tr><td>Issued for</td><td>meso ${mlab} (supercell${scs.length > 1 ? "s" : ""} ${scs.map((si) => S[si].label).join(", ")})</td></tr>
          ${tags.length ? `<tr><td>Tags</td><td>${tags.join(" · ")}</td></tr>` : ""}
          ${w.url ? `<tr><td>Text</td><td><a href="${w.url}" target="_blank" rel="noopener">Iowa Environmental Mesonet</a></td></tr>` : ""}
        </table></div>`;
      const base = { renderer, color: c, weight: 1.5, opacity: 0.95, fillColor: c, fillOpacity: w.k === "SPS" ? 0.06 : 0.1, dashArray: w.k === "SPS" ? "5 4" : null };
      const poly = L.polygon(w.poly, base);
      poly.bindTooltip(tip, { className: "mt-tip", sticky: true, direction: "top", offset: [0, -8] }).bindPopup(pop, { maxWidth: 420 })
        .on("mouseover", () => { poly.setStyle({ weight: 3, fillOpacity: base.fillOpacity + 0.12 }); scs.forEach((si) => highlight(si, true)); })
        .on("mouseout", () => { poly.setStyle({ weight: base.weight, fillOpacity: base.fillOpacity }); scs.forEach((si) => highlight(si, false)); });
      poly.addTo(layer);
    }
  }
  function warnUI() {
    const on = $("showWarn").checked;
    $("nwsSub").hidden = !on;
    document.querySelectorAll(".nws-key").forEach((k) => { k.hidden = !on || !$(WARN_KIND[k.dataset.k].box).checked; });
  }

  // ---------------------------------------------------------------- radar (lowest-tilt reflectivity loop)
  // radar/<event>/index.json + one PNG per 5-min frame (scripts/radar_frames.py): closest-radar 0.5° reflectivity
  // within 50 km of the storms active at that time. Only for a single picked day; the frame shown is the one at
  // the end of the time window. All of the day's frames are preloaded so dragging the slider loops smoothly.
  map.createPane("radar").style.zIndex = 340; // above the basemap, below place labels and tracks
  map.getPane("radar").style.pointerEvents = "none";
  map.getPane("radar").classList.add("leaflet-radar-pane");
  const RADAR = { pick: null, day: null, idx: null, imgs: [], overlay: null, base: `radar${SFX}/`, fillK: -1 };
  // dashed firebrick outline where the closest radar had no data and a farther one filled in
  const radarFill = L.layerGroup().addTo(map);
  const radarInfo = L.control({ position: "bottomright" });
  radarInfo.onAdd = () => { const d = L.DomUtil.create("div", "radar-time"); d.hidden = true; return d; };
  radarInfo.addTo(map);
  // how-to hint, shown each time Radar is turned on, until the end of the window moves or it is closed
  const radarHint = (() => {
    const d = L.DomUtil.create("div", "radar-hint", map.getContainer());
    d.hidden = true;
    d.innerHTML = `<span>Drag the <b>end</b> (right handle) of the time slider to step the radar — or click the map and use ← →</span><button type="button" aria-label="Close">×</button>`;
    L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d);
    d.querySelector("button").addEventListener("click", () => (d.hidden = true));
    return { getContainer: () => d };
  })();
  let hintEnd = null;
  async function loadRadar(ci) {
    if (RADAR.day === ci && RADAR.idx !== undefined) return RADAR.idx;
    RADAR.day = ci; RADAR.idx = undefined; RADAR.fillK = -1;
    const ev = C[ci].file.replace(/\.csv$/, "");
    try {
      const r = await fetch(`${RADAR.base}${ev}/index.json`, { cache: "no-cache" });
      if (!r.ok) throw new Error(r.status);
      const idx = await r.json();
      if (RADAR.day !== ci) return null;
      idx.dir = `${RADAR.base}${ev}/`;
      RADAR.imgs = idx.frames.map((f) => { const im = new Image(); im.decoding = "async"; im.src = idx.dir + f.f; return im; });
      RADAR.idx = idx;
    } catch (err) { console.warn("radar index:", err); RADAR.idx = null; }
    return RADAR.idx;
  }
  function radarFrame(idx, t) {
    // last frame at or before t (none if t is more than one step past it, i.e. no storm active then);
    // before the first / after the last frame, the first / last frame
    const fr = idx.frames;
    if (!fr.length) return { k: -1 };
    if (t < fr[0].t) return { k: 0, edge: "first" };
    if (t >= fr[fr.length - 1].t) return { k: fr.length - 1, edge: t - fr[fr.length - 1].t > idx.step_s ? "last" : null };
    let lo2 = 0, hi2 = fr.length - 1, k = -1;
    while (lo2 <= hi2) { const m = (lo2 + hi2) >> 1; if (fr[m].t <= t) { k = m; lo2 = m + 1; } else hi2 = m - 1; }
    return { k: t - fr[k].t <= idx.step_s ? k : -1 };
  }
  function drawRadar() {
    const box = radarInfo.getContainer(), hint = radarHint.getContainer();
    if (!$("showRadar").checked) hint.hidden = true;
    else if (hintEnd != null && win[1] !== hintEnd) { hint.hidden = true; hintEnd = null; }
    const on = $("showRadar").checked && RADAR.pick != null && RADAR.day === RADAR.pick && RADAR.idx;
    const { k, edge } = on ? radarFrame(RADAR.idx, win[1]) : { k: -1 };
    if (k < 0) {
      if (RADAR.overlay) { map.removeLayer(RADAR.overlay); RADAR.overlay = null; }
      radarFill.clearLayers(); RADAR.fillK = -1;
      box.hidden = !on;
      if (on) box.innerHTML = `<span class="dim">Radar: no tracked storm active at ${fmtHM(win[1])}</span>`;
      return;
    }
    const f = RADAR.idx.frames[k], url = RADAR.idx.dir + f.f;
    if (!RADAR.overlay) RADAR.overlay = L.imageOverlay(url, f.b, { pane: "radar", opacity: 0.8, interactive: false }).addTo(map);
    else if (RADAR.overlay._url !== url) { RADAR.overlay.setUrl(url); RADAR.overlay.setBounds(L.latLngBounds(f.b)); }
    if (RADAR.fillK !== k) {
      radarFill.clearLayers(); RADAR.fillK = k;
      (f.fill || []).forEach((ring) => L.polyline(ring, { renderer, color: "firebrick", weight: 2, dashArray: "6 5", opacity: 0.95, interactive: false }).addTo(radarFill));
    }
    box.hidden = false;
    const gap = f.missing ? `<br><span style="color:firebrick">- - -</span> <span class="dim">no data from ${f.missing.join(", ")}: filled from ${f.fill_by.join(", ")}</span>` : "";
    box.innerHTML = `0.5° reflectivity <b>${fmtHM(f.t)}</b> <span class="dim">· ${f.radars.join(", ")}${edge ? ` · ${edge} frame of the day` : ""}</span>${gap}`;
  }
  // ---------------------------------------------------------------- SPC Day 1 outlook (outlooks.json, scripts/spc_outlook.py)
  // the 1630Z categorical outlook of the picked day, layered (each category covers its whole area), under everything
  let SPC = null, spcIssue = "1630", spcLoading = null;
  async function loadSpc() {
    if (SPC) return SPC;
    spcLoading ||= fetch("outlooks.json", { cache: "no-cache" }).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then((d) => { SPC = d.days || {}; spcIssue = d.issue || spcIssue; return SPC; }).catch((err) => { console.warn("outlooks.json:", err); SPC = {}; return SPC; });
    return spcLoading;
  }
  function drawSpc() {
    if (dayOnly == null) return;
    const cats = SPC[C[dayOnly].file.slice(0, 8)];
    for (const c of cats || []) {
      const fill = css(`--spc-${c.c}`), line = css(`--spc-${c.c}-l`);
      for (const ring of c.poly) L.polygon(ring, { renderer, color: line, weight: 1.3, opacity: 0.95, fillColor: fill, fillOpacity: 0.1, interactive: false }).addTo(layer);
    }
  }
  function radarUI() {
    const ok = RADAR.pick != null;
    // LIFT field cases: the Platforms toggle exists only while one is picked
    $("platLbl").hidden = !(AUTO && ok && C[RADAR.pick].auto && C[RADAR.pick].auto.source === "lift");
    $("showSpc").disabled = !ok;
    if (!ok) $("showSpc").checked = false;
    $("spcLbl").classList.toggle("is-off", !ok);
    $("spcLbl").title = ok ? `SPC's ${spcIssue}Z Day 1 categorical outlook for this day` : "Pick a single day to show the SPC outlook";
    $("showRadar").disabled = !ok;
    if (!ok) $("showRadar").checked = false;
    $("radarLbl").classList.toggle("is-off", !ok);
    $("radarLbl").title = ok ? "Lowest-tilt (0.5°) reflectivity from the closest radar, within 50 km of the active storms, at the end of the time window" : "Pick a single day to show radar";
    document.querySelector(".radar-key").hidden = !$("showRadar").checked;
  }

  // ---- sounding card (hover tip + pinned, draggable windows) ----
  const envTip = document.createElement("div");
  envTip.className = "env-tip";
  document.body.appendChild(envTip);
  const hideEnvTip = () => { envTip.style.opacity = 0; envTip.style.visibility = "hidden"; };
  function placeEnvTip(oe) {
    if (!oe || envTip.style.visibility !== "visible") return;
    const w = envTip.offsetWidth, h = envTip.offsetHeight, vw = document.documentElement.clientWidth, vh = window.innerHeight, g = 16;
    let x = oe.clientX + g, y = oe.clientY - h / 2;
    if (x + w > vw - 8) x = oe.clientX - g - w;
    if (x < 8) x = Math.max(8, Math.min(vw - w - 8, oe.clientX - w / 2));
    y = Math.max(8, Math.min(vh - h - 8, y));
    envTip.style.left = `${x + window.scrollX}px`; envTip.style.top = `${y + window.scrollY}px`;
  }
  const f0 = (v, u = "") => (v == null ? "—" : `${Math.round(v)}${u}`);
  const f1 = (v) => (v == null ? "—" : v.toFixed(1));
  // all hourly environments of one supercell, in time order (then meso label)
  const scEnvCache = {};
  function scEnv(si) {
    return (scEnvCache[si] ||= ENV.filter((x) => M[x.m].sc === si && x.prof.length)
      .sort((x, y) => x.t - y.t || (M[x.m].label < M[y.m].label ? -1 : 1)));
  }
  // one hodograph frame per supercell, so stepping through hours keeps the same axes
  const hodoFrameCache = {};
  function hodoFrame(si) {
    if (hodoFrameCache[si]) return hodoFrameCache[si];
    const us = [0], vs = [0];
    for (const e of scEnv(si)) {
      e.prof.forEach((r) => { if (r[0] != null && r[0] <= 10000 && r[4] != null) { us.push(r[4]); vs.push(r[5]); } });
      [e.obs, e.rm].forEach((v) => { if (v && v[0] != null) { us.push(v[0]); vs.push(v[1]); } });
    }
    const span = Math.max(20, Math.max(...us) - Math.min(...us), Math.max(...vs) - Math.min(...vs)) + 8;
    return (hodoFrameCache[si] = { span, cu: (Math.max(...us) + Math.min(...us)) / 2, cv: (Math.max(...vs) + Math.min(...vs)) / 2 });
  }
  function envBody(e) {
    const m = M[e.m], s = S[m.sc];
    return `<div class="env-head"><b>${s.date} · ${m.label}</b> · HRRR inflow sounding valid ${fmtT(e.t)}${e.prev ? " (hour before meso formed)" : ""}</div>
      <div class="env-plots">${skewT(e)}${hodo(e.prof, e.obs, e.rm, hodoFrame(m.sc))}</div>
      <table class="env-params">
        <tr><td>T / T<sub>d</sub></td><td>${f1(e.T)} / ${f1(e.Td)} °C</td></tr>
        <tr><td>MLCAPE / MLCIN</td><td>${f0(e.mlcape)} / ${f0(e.mlcin)} J kg⁻¹</td></tr>
        <tr><td>MLLCL / MLLFC</td><td>${f0(e.mllcl)} / ${f0(e.mllfc)} m AGL</td></tr>
        <tr><td>ESRH</td><td>${f0(e.esrh)} m² s⁻² <span class="dim">(obs. motion)</span> · ${f0(e.esrh_b)} <span class="dim">(Bunkers RM)</span></td></tr>
      </table>`;
  }
  function showEnvTip(e, oe) {
    envTip.innerHTML = `<div class="env-pin-hint"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M12 17v5M9 3h6l-1 7 4 4H6l4-4z"/></svg>Click to pin this sounding, then step through the storm's hours</div><div class="env-inner">${envBody(e)}</div>`;
    envTip.style.visibility = "visible"; envTip.style.opacity = 1;
    placeEnvTip(oe);
  }

  // ---- timeseries of one parameter over a supercell's life (pinned windows) ----
  const PARAM_INFO = {
    obs_spd: ["Observed storm speed", "m s⁻¹"], obs_dir: ["Observed storm direction", "°"],
    sbcape: ["SBCAPE", "J kg⁻¹"], sbcin: ["SBCIN", "J kg⁻¹"], sblcl: ["SBLCL", "m AGL"], sblfc: ["SBLFC", "m AGL"], sbel: ["SBEL", "m AGL"],
    mlcape: ["MLCAPE", "J kg⁻¹"], mlcin: ["MLCIN", "J kg⁻¹"], mllcl: ["MLLCL", "m AGL"], mllfc: ["MLLFC", "m AGL"], mlel: ["MLEL", "m AGL"],
    mucape: ["MUCAPE", "J kg⁻¹"], mucin: ["MUCIN", "J kg⁻¹"], mulpl: ["MU parcel level", "m AGL"], mulfc: ["MULFC", "m AGL"], muel: ["MUEL", "m AGL"],
    mlcape03: ["0–3 km MLCAPE", "J kg⁻¹"], ecape: ["ECAPE", "J kg⁻¹"], eff_base: ["Effective inflow base", "m AGL"], eff_top: ["Effective inflow top", "m AGL"],
    eff_depth: ["Effective inflow depth", "m"], dcape: ["DCAPE", "J kg⁻¹"], lr03: ["Sfc–3 km lapse rate", "°C km⁻¹"], lr36: ["3–6 km lapse rate", "°C km⁻¹"],
    lr75: ["700–500 hPa lapse rate", "°C km⁻¹"], t_sfc: ["Surface T", "°C"], td_sfc: ["Surface Td", "°C"], mlmr: ["ML mixing ratio", "g kg⁻¹"],
    pw: ["Precipitable water", "mm"], rh01: ["0–1 km RH", "%"], rh13: ["1–3 km RH", "%"], rh36: ["3–6 km RH", "%"], frz_lvl: ["Freezing level", "m AGL"],
    grw500: ["500 m wind speed", "m s⁻¹"], grw1: ["1 km wind speed", "m s⁻¹"], grw6: ["6 km wind speed", "m s⁻¹"], grw05_3: ["0.5–3 km mean wind speed", "m s⁻¹"],
    bwd500: ["0–500 m bulk shear", "m s⁻¹"], bwd1: ["0–1 km bulk shear", "m s⁻¹"], bwd3: ["0–3 km bulk shear", "m s⁻¹"], bwd6: ["0–6 km bulk shear", "m s⁻¹"],
    bwd13: ["1–3 km bulk shear", "m s⁻¹"], ebwd: ["Effective bulk shear", "m s⁻¹"],
    srh500: ["0–500 m SRH", "m² s⁻²"], srh1: ["0–1 km SRH", "m² s⁻²"], srh3: ["0–3 km SRH", "m² s⁻²"], srh13: ["1–3 km SRH", "m² s⁻²"], esrh: ["ESRH", "m² s⁻²"],
    srf500: ["500 m storm-relative wind", "m s⁻¹"], srf1: ["1 km storm-relative wind", "m s⁻¹"], srf3: ["3 km storm-relative wind", "m s⁻¹"],
    srf13: ["1–3 km mean storm-relative wind", "m s⁻¹"], srf01: ["0–1 km mean storm-relative wind", "m s⁻¹"],
    sw500: ["0–500 m streamwise vorticity", "s⁻¹"], cw500: ["0–500 m crosswise vorticity", "s⁻¹"], psw500: ["0–500 m % streamwise vorticity", "%"],
    mws100: ["0–100 m mean ground-relative wind", "m s⁻¹"], mws250: ["0–250 m mean ground-relative wind", "m s⁻¹"], mws500: ["0–500 m mean ground-relative wind", "m s⁻¹"],
    mws1: ["0–1 km mean ground-relative wind", "m s⁻¹"], mws3: ["0–3 km mean ground-relative wind", "m s⁻¹"],
    srw100: ["0–100 m mean storm-relative wind (obs. motion)", "m s⁻¹"], srw250: ["0–250 m mean storm-relative wind (obs. motion)", "m s⁻¹"],
    srw500: ["0–500 m mean storm-relative wind (obs. motion)", "m s⁻¹"], srw1: ["0–1 km mean storm-relative wind (obs. motion)", "m s⁻¹"],
    srw3: ["0–3 km mean storm-relative wind (obs. motion)", "m s⁻¹"], lr85: ["850–500 hPa lapse rate", "°C km⁻¹"],
    crit_angle: ["Critical angle", "°"], stp_fixed: ["STP (fixed layer)", ""], stp_eff: ["STP (effective layer)", ""], stp500: ["STP (500 m)", ""], scp: ["SCP", ""],
  };
  function paramInfo(col) {
    const m = col.match(/^(.*)_(obs|bunk)$/);
    const [lab, unit] = PARAM_INFO[m ? m[1] : col] || [col, ""];
    return { col, label: m ? `${lab} (${m[2] === "obs" ? "obs. motion" : "Bunkers RM"})` : lab, unit };
  }
  let varList = null;
  function ensureVarList() {
    if (varList) return varList;
    varList = ENV_COLS.map(paramInfo);
    const dl = document.createElement("datalist");
    dl.id = "envVarList";
    dl.innerHTML = varList.map((v) => `<option value="${v.label}">${v.col}</option>`).join("");
    document.body.appendChild(dl);
    return varList;
  }
  const norm = (x) => x.toLowerCase().replace(/[–—]/g, "-").replace(/[()]/g, " ").replace(/\s+/g, " ").trim();
  function findVar(q) {
    q = norm(q || "");
    if (!q) return null;
    const L_ = ensureVarList(), toks = q.split(" ");
    const lab = (v) => norm(v.label);
    return L_.find((v) => lab(v) === q || v.col === q)
      || L_.find((v) => lab(v).startsWith(q) || v.col.startsWith(q))
      || L_.find((v) => toks.every((t) => lab(v).includes(t)))
      || L_.find((v) => v.col.includes(q.replace(/ /g, "_")));
  }
  const niceStep = (span, n) => { const r = span / n, p = Math.pow(10, Math.floor(Math.log10(r))), f = r / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; };
  const fmtNum = (v, step) => { const d = Math.max(0, -Math.floor(Math.log10(step) + 1e-9)); return Math.abs(v) >= 1e4 ? v.toFixed(0) : v.toFixed(Math.min(d, 4)); };
  function tsChart(si, list, cur, col, az) {
    const W = 510, H = 168, ml = 46, mr = az ? 40 : 12, mt = 16, mb = 22, pw = W - ml - mr, ph = H - mt - mb;
    const ink = css("--ink"), grid = css("--grid"), muted = css("--muted"), axis = css("--axis"), surf = css("--surface"), AZC = "#e8711a";
    const k = ENV_COLS.indexOf(col), info = paramInfo(col);
    const mesos = S[si].mesos;
    const azIdx = az === "ml" ? AZ_LEVELS.mid.idx : AZ_LEVELS.lo.idx;
    // time axis: whole supercell life plus any "hour before" environment
    let t0 = Math.min(S[si].t0, ...list.map((x) => x.t)), t1 = Math.max(S[si].t1, ...list.map((x) => x.t));
    if (t1 - t0 < 3600) { t0 -= 1800; t1 += 1800; }
    const X = (t) => ml + (t - t0) / (t1 - t0) * pw;
    const vals = list.map((x) => x.v[k]).filter((v) => v != null);
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (!vals.length) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) { const d = Math.abs(hi) * 0.1 || 1; lo -= d; hi += d; }
    const st = niceStep(hi - lo, 4); lo = Math.floor(lo / st) * st; hi = Math.ceil(hi / st) * st;
    const Y = (v) => mt + ph - (v - lo) / (hi - lo) * ph;
    let g = "";
    for (let v = lo; v <= hi + st / 2; v += st) g += `<line x1="${ml}" x2="${ml + pw}" y1="${Y(v)}" y2="${Y(v)}" stroke="${grid}" stroke-width="0.8"/><text x="${ml - 5}" y="${Y(v) + 3}" text-anchor="end" font-size="9" fill="${muted}">${fmtNum(v, st)}</text>`;
    const hrs = (t1 - t0) / 3600, every = hrs > 10 ? 3 : hrs > 5 ? 2 : 1;
    for (let t = Math.ceil(t0 / 3600) * 3600; t <= t1; t += 3600) {
      const h = new Date(t * 1000).getUTCHours();
      if (h % every) continue;
      g += `<line x1="${X(t)}" x2="${X(t)}" y1="${mt + ph}" y2="${mt + ph + 4}" stroke="${axis}"/><text x="${X(t)}" y="${mt + ph + 14}" text-anchor="middle" font-size="9" fill="${muted}">${pad(h)}Z</text>`;
    }
    // AzShear (right axis), one line per meso, 2-min MRMS series
    if (az) {
      const amax = Math.max(AZ_MAX, ...mesos.flatMap((mi) => (M[mi].az || []).map((p) => p[azIdx] ?? 0)));
      const st2 = niceStep(amax, 3), top = Math.ceil(amax / st2) * st2, YA = (v) => mt + ph - v / top * ph;
      for (let v = 0; v <= top + st2 / 2; v += st2) g += `<text x="${ml + pw + 5}" y="${YA(v) + 3}" font-size="9" fill="${AZC}">${fmtNum(v, st2)}</text>`;
      for (const mi of mesos) {
        let d = "", pen = false;
        for (const p of M[mi].az || []) {
          if (p[azIdx] == null) { pen = false; continue; }
          d += `${pen ? "L" : "M"}${X(p[0]).toFixed(1)},${YA(p[azIdx]).toFixed(1)}`; pen = true;
        }
        if (d) g += `<path d="${d}" fill="none" stroke="${AZC}" stroke-width="1.4" stroke-opacity="0.9" stroke-linejoin="round"/>`;
      }
      g += `<text x="${ml + pw}" y="${mt - 5}" text-anchor="end" font-size="9.5" font-weight="600" fill="${AZC}">${az === "ml" ? "Mid-level (3–6 km)" : "Low-level (0–2 km)"} AzShear (10⁻³ s⁻¹)</text>`;
    }
    // the parameter: black line per meso, dots each hour, current hour's dot twice as big
    const byMeso = {};
    list.forEach((x, j) => (byMeso[x.m] ||= []).push(j));
    let dots = "";
    for (const [mi, js] of Object.entries(byMeso)) {
      const pts = js.filter((j) => list[j].v[k] != null);
      if (pts.length > 1) g += `<path d="${pts.map((j, n) => `${n ? "L" : "M"}${X(list[j].t).toFixed(1)},${Y(list[j].v[k]).toFixed(1)}`).join("")}" fill="none" stroke="${ink}" stroke-width="1.75" stroke-linejoin="round"/>`;
      if (mesos.length > 1 && pts.length) { const j = pts[pts.length - 1]; g += `<text x="${X(list[j].t) + 7}" y="${Y(list[j].v[k]) - 6}" font-size="8.5" fill="${muted}">${M[mi].label}</text>`; }
      for (const j of pts) {
        const big = j === cur, x = list[j];
        dots += `<circle class="ts-dot" data-j="${j}" cx="${X(x.t).toFixed(1)}" cy="${Y(x.v[k]).toFixed(1)}" r="${big ? 7 : 3.5}" fill="${ink}" stroke="${surf}" stroke-width="${big ? 2 : 1.5}"><title>${M[x.m].label} · ${fmtHM(x.t)} · ${fmtNum(x.v[k], st / 100)} ${info.unit}</title></circle>`;
      }
    }
    if (!vals.length) g += `<text x="${ml + pw / 2}" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="${muted}">No values for this storm</text>`;
    return `<svg class="ts-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${info.label} timeseries">
      <text x="${ml}" y="${mt - 5}" font-size="9.5" font-weight="600" fill="${ink}">${info.label}${info.unit ? ` (${info.unit})` : ""}</text>
      ${g}<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="${axis}"/>${dots}</svg>`;
  }

  // Pinned windows: drag bar on top, ‹ › to step hour by hour through the same supercell.
  let pinZ = 2200;
  function pinEnv(e, oe) {
    const si = M[e.m].sc, list = scEnv(si);
    let i = Math.max(0, list.indexOf(e));
    const win = document.createElement("div");
    win.className = "env-tip env-pinned";
    win.style.zIndex = ++pinZ;
    win.innerHTML = `<div class="env-bar" title="Drag to move"><span class="grip" aria-hidden="true">⋮⋮</span><span class="env-bar-title"></span><button class="env-close" aria-label="Close">×</button></div>
      <div class="env-step"><button class="env-arrow prev" aria-label="Previous hour">‹</button><div class="env-inner"></div><button class="env-arrow next" aria-label="Next hour">›</button></div>
      <div class="ts-panel" hidden>
        <div class="ts-head"><input class="ts-search" type="search" list="envVarList" placeholder="Search a parameter (e.g. 0–1 km SRH)" aria-label="Parameter to plot" spellcheck="false"></div>
        <div class="ts-chart"></div><div class="ts-msg"></div>
      </div>
      <button class="ts-toggle" type="button" aria-expanded="false"><span class="ts-arrow">▾</span> Timeseries</button>`;
    document.body.appendChild(win);
    ensureVarList();
    let tsVar = "mlcape", tsAz = "";
    const tsPanel = win.querySelector(".ts-panel"), tsSearch = win.querySelector(".ts-search");
    const drawTs = () => { if (!tsPanel.hidden) win.querySelector(".ts-chart").innerHTML = tsChart(si, list, i, tsVar, tsAz); };
    let shown = null;
    const show = () => {
      if (shown !== list[i]) { if (shown) pinShow(shown, -1); shown = list[i]; pinShow(shown, 1); render(); }
      win.querySelector(".env-inner").innerHTML = envBody(list[i]);
      win.querySelector(".env-bar-title").textContent = `Supercell ${S[si].label} · hour ${i + 1} of ${list.length}`;
      win.querySelector(".prev").disabled = i === 0;
      win.querySelector(".next").disabled = i === list.length - 1;
      drawTs();
    };
    show();
    tsSearch.value = paramInfo(tsVar).label;
    win.querySelector(".ts-toggle").addEventListener("click", (ev) => {
      const open = tsPanel.hidden;
      tsPanel.hidden = !open;
      ev.currentTarget.setAttribute("aria-expanded", open);
      ev.currentTarget.innerHTML = open ? '<span class="ts-arrow">▴</span> Hide timeseries' : '<span class="ts-arrow">▾</span> Timeseries';
      drawTs();
    });
    const pick = () => {
      const v = findVar(tsSearch.value);
      win.querySelector(".ts-msg").textContent = v ? "" : `No parameter matches “${tsSearch.value}”.`;
      if (v) { tsVar = v.col; tsSearch.value = v.label; drawTs(); }
    };
    tsSearch.addEventListener("change", pick);
    tsSearch.addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); pick(); tsSearch.blur(); } });
    tsSearch.addEventListener("focus", () => tsSearch.select());
    win.querySelector(".ts-chart").addEventListener("click", (ev) => {
      const d = ev.target.closest(".ts-dot");
      if (d) { i = +d.dataset.j; show(); }
    });
    win.querySelector(".prev").addEventListener("click", () => { if (i > 0) { i--; show(); } });
    win.querySelector(".next").addEventListener("click", () => { if (i < list.length - 1) { i++; show(); } });
    win.querySelector(".env-close").addEventListener("click", () => { win.remove(); if (shown) pinShow(shown, -1); shown = null; render(); });
    win.addEventListener("pointerdown", () => (win.style.zIndex = ++pinZ));
    // start where the hover card was
    win.style.left = envTip.style.left; win.style.top = envTip.style.top;
    if (envTip.style.visibility !== "visible" && oe) { win.style.left = `${oe.pageX + 16}px`; win.style.top = `${oe.pageY - 150}px`; }
    hideEnvTip();
    const bar = win.querySelector(".env-bar");
    bar.addEventListener("pointerdown", (ev) => {
      if (ev.target.closest("button")) return;
      ev.preventDefault();
      const x0 = ev.clientX, y0 = ev.clientY, l0 = win.offsetLeft, t0 = win.offsetTop;
      bar.setPointerCapture(ev.pointerId);
      const move = (mv) => {
        const vw = document.documentElement.clientWidth;
        win.style.left = `${Math.max(window.scrollX - win.offsetWidth + 60, Math.min(window.scrollX + vw - 60, l0 + mv.clientX - x0))}px`;
        win.style.top = `${Math.max(window.scrollY, t0 + mv.clientY - y0)}px`;
      };
      const up = () => { bar.removeEventListener("pointermove", move); bar.removeEventListener("pointerup", up); bar.removeEventListener("pointercancel", up); };
      bar.addEventListener("pointermove", move); bar.addEventListener("pointerup", up); bar.addEventListener("pointercancel", up);
    });
  }

  // ---- thermodynamics for the ML parcel trace ----
  const RD = 287.04, CPD = 1005.7, LV = 2.501e6, EPS = 0.622, KAP = RD / CPD;
  const esat = (tc) => 6.112 * Math.exp(17.67 * tc / (tc + 243.5)); // hPa
  const mixr = (tc, p) => { const e = esat(tc); return EPS * e / (p - e); };
  const tdFromW = (w, p) => { const e = w * p / (EPS + w), l = Math.log(e / 6.112); return 243.5 * l / (17.67 - l); };
  function moistDTdp(tk, p) {
    const rs = mixr(tk - 273.15, p);
    return (RD * tk + LV * rs) / (CPD + LV * LV * rs * EPS / (RD * tk * tk)) / p;
  }
  // 100-hPa mixed-layer parcel (as MetPy mixed_parcel): mean theta and mixing ratio, lifted from the surface
  function mlParcel(prof) {
    if (prof._ml) return prof._ml;
    const pr = prof.filter((r) => r[1] != null && r[2] != null && r[3] != null);
    if (pr.length < 3) return (prof._ml = []);
    const ps = pr[0][1], ptop = ps - 100;
    let sw = 0, sth = 0, sq = 0;
    for (let k = 1; k < pr.length && pr[k - 1][1] > ptop; k++) {
      const a = pr[k - 1], b = pr[k], pb = Math.max(b[1], ptop), dp = a[1] - pb;
      const fb = (a[1] - pb) / (a[1] - b[1]);
      const th = (r) => (r[2] + 273.15) * Math.pow(1000 / r[1], KAP), w = (r) => mixr(r[3], r[1]);
      const thb = th(a) + fb * (th(b) - th(a)), wb = w(a) + fb * (w(b) - w(a));
      sth += dp * (th(a) + thb) / 2; sq += dp * (w(a) + wb) / 2; sw += dp;
    }
    const th = sth / sw, w = sq / sw, out = [];
    let p = ps, tk = th * Math.pow(p / 1000, KAP);
    // dry ascent to the LCL
    while (p > 100 && tk - 273.15 > tdFromW(w, p)) { out.push([p, tk - 273.15]); p -= 2; tk = th * Math.pow(p / 1000, KAP); }
    // moist (pseudo)adiabatic ascent, RK4
    for (; p > 100; p -= 5) {
      out.push([p, tk - 273.15]);
      const h = -5, k1 = moistDTdp(tk, p), k2 = moistDTdp(tk + h * k1 / 2, p + h / 2), k3 = moistDTdp(tk + h * k2 / 2, p + h / 2), k4 = moistDTdp(tk + h * k3, p + h);
      tk += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
    }
    out.push([100, tk - 273.15]);
    return (prof._ml = out);
  }
  const pAtZ = (prof, z) => {
    for (let k = 1; k < prof.length; k++) {
      const a = prof[k - 1], b = prof[k];
      if (a[0] <= z && b[0] >= z) return Math.exp(Math.log(a[1]) + (z - a[0]) / ((b[0] - a[0]) || 1) * (Math.log(b[1]) - Math.log(a[1])));
    }
    return z <= (prof[0] || [0])[0] ? prof[0][1] : null;
  };

  // Skew-T log-p (SVG). Isotherms skewed 45°, 1050–100 hPa.
  let svgId = 0;
  function skewT(e) {
    const prof = e.prof;
    const W = 230, H = 250, P0 = 1050, P1 = 100, TL = -40, TR = 40, id = `skc${++svgId}`;
    const lnr = Math.log(P0 / P1), yb = (p) => H * Math.log(P0 / p) / lnr; // height above bottom
    const X = (t, p) => (t - TL) / (TR - TL) * W + yb(p), Y = (p) => H - yb(p);
    const grid = css("--grid"), muted = css("--muted"), axis = css("--axis");
    let g = "";
    for (let t = -120; t <= 40; t += 10) if (t !== 0) g += `<line x1="${X(t, P0)}" y1="${H}" x2="${X(t, P1)}" y2="0" stroke="${grid}" stroke-width="0.8"/>`;
    for (let th = 250; th <= 450; th += 20) {
      let d = "";
      for (let p = P0; p >= P1; p -= 25) d += `${d ? "L" : "M"}${X(th * Math.pow(p / 1000, KAP) - 273.15, p).toFixed(1)},${Y(p).toFixed(1)}`;
      g += `<path d="${d}" fill="none" stroke="${grid}" stroke-width="0.6" stroke-dasharray="5 3"/>`;
    }
    let labels = "";
    for (const p of [1000, 850, 700, 500, 300, 200, 100]) {
      g += `<line x1="0" x2="${W}" y1="${Y(p)}" y2="${Y(p)}" stroke="${grid}" stroke-width="0.8"/>`;
      labels += `<text x="-3" y="${Y(p) + 3.5}" text-anchor="end">${p}</text>`;
    }
    g += `<line x1="${X(0, P0)}" y1="${H}" x2="${X(0, P1)}" y2="0" stroke="#8a8a8a" stroke-width="1.8"/>`; // 0 °C
    for (const t of [-30, -20, -10, 0, 10, 20, 30]) labels += `<text x="${X(t, P0)}" y="${H + 11}" text-anchor="middle">${t}</text>`;
    const line = (k) => prof.filter((r) => r[1] != null && r[k] != null).map((r, i) => `${i ? "L" : "M"}${X(r[k], r[1]).toFixed(1)},${Y(r[1]).toFixed(1)}`).join("");
    const parcel = mlParcel(prof).map(([p, t], i) => `${i ? "L" : "M"}${X(t, p).toFixed(1)},${Y(p).toFixed(1)}`).join("");
    // effective inflow layer: cyan bracket in the lower-left corner
    let eff = "";
    const pb = e.eb != null ? pAtZ(prof, e.eb) : null, pt = e.et != null ? pAtZ(prof, e.et) : null;
    if (pb && pt) {
      const x = 14, y0 = Y(pb), y1 = Math.min(Y(pt), y0 - 2);
      eff = `<g stroke="#17becf" stroke-width="2" stroke-linecap="round"><line x1="${x}" x2="${x}" y1="${y0}" y2="${y1}"/><line x1="${x - 5}" x2="${x + 5}" y1="${y0}" y2="${y0}"/><line x1="${x - 5}" x2="${x + 5}" y1="${y1}" y2="${y1}"/></g>
        <g font-size="8" fill="#17becf"><text x="${x + 8}" y="${y0 + 3}">${f0(e.eb)} m</text><text x="${x + 8}" y="${Math.min(y1 + 3, y0 - 6)}">${f0(e.et)} m</text></g>
        <text x="${x + 44}" y="${(y0 + Math.min(y1 + 3, y0 - 6)) / 2 + 3}" font-size="9" font-weight="600" fill="#17becf">${f0(e.esrh)} m² s⁻²</text>`;
    }
    return `<svg class="skewt" viewBox="-28 -4 ${W + 32} ${H + 32}" width="${W + 32}" height="${H + 32}" role="img" aria-label="Skew-T">
      <defs><clipPath id="${id}"><rect x="0" y="0" width="${W}" height="${H}"/></clipPath></defs>
      <g clip-path="url(#${id})">${g}<path d="${parcel}" fill="none" stroke="#9a9a9a" stroke-width="1.5" stroke-dasharray="5 3"/><path d="${line(3)}" fill="none" stroke="#2ca02c" stroke-width="2"/><path d="${line(2)}" fill="none" stroke="#e03131" stroke-width="2"/>${eff}</g>
      <rect x="0" y="0" width="${W}" height="${H}" fill="none" stroke="${axis}"/>
      <g fill="${muted}" font-size="9">${labels}</g>
      <text x="${W / 2}" y="${H + 24}" text-anchor="middle" font-size="9.5" fill="${muted}"><tspan fill="#e03131" font-weight="600">T</tspan>  <tspan fill="#2ca02c" font-weight="600">T<tspan font-size="7.5" dy="2">d</tspan></tspan><tspan dy="-2">  </tspan><tspan fill="#9a9a9a" font-weight="600">ML parcel</tspan>  <tspan fill="#17becf" font-weight="600">eff. inflow</tspan>  °C · hPa</text>
    </svg>`;
  }

  // Hodograph (SVG), 0–10 km AGL, colored by layer; storm motions marked.
  const HODO_LAYERS = [[0, 500, "#9467bd"], [500, 1000, "#d62728"], [1000, 3000, "#2ca02c"], [3000, 6000, "#e6a700"], [6000, 10000, "#1f77b4"]];
  function hodo(prof, obs, rm, frame) {
    const SZ = 236, ink = css("--ink"), grid = css("--grid"), muted = css("--muted"), axis = css("--axis"), surf = css("--surface"), id = `hdc${++svgId}`;
    const pr = prof.filter((r) => r[0] != null && r[4] != null && r[5] != null && r[0] <= 10000);
    const interp = (z) => {
      for (let i = 1; i < pr.length; i++) {
        const a = pr[i - 1], b = pr[i];
        if (b[0] >= z && a[0] <= z) { const f = (z - a[0]) / ((b[0] - a[0]) || 1); return [z, null, null, null, a[4] + f * (b[4] - a[4]), a[5] + f * (b[5] - a[5])]; }
      }
      return null;
    };
    const { span, cu, cv } = frame;
    const k = SZ / span, X = (u) => SZ / 2 + (u - cu) * k, Y = (v) => SZ / 2 - (v - cv) * k;
    const P = (u, v) => `${X(u).toFixed(1)},${Y(v).toFixed(1)}`;
    const ring = span > 70 ? 20 : 10, rmax = Math.hypot(Math.abs(cu) + span, Math.abs(cv) + span);
    let g = "";
    for (let r = ring; r <= rmax; r += ring) {
      g += `<circle cx="${X(0)}" cy="${Y(0)}" r="${r * k}" fill="none" stroke="${grid}" stroke-width="0.8"/>`;
      const lx = X(0) + r * k * 0.707, ly = Y(0) - r * k * 0.707;
      if (lx > 4 && lx < SZ - 12 && ly > 8 && ly < SZ - 2) g += `<text x="${lx + 2}" y="${ly - 2}" font-size="8.5" fill="${muted}">${r}</text>`;
    }
    g += `<line x1="0" x2="${SZ}" y1="${Y(0)}" y2="${Y(0)}" stroke="${axis}" stroke-width="0.8"/><line x1="${X(0)}" x2="${X(0)}" y1="0" y2="${SZ}" stroke="${axis}" stroke-width="0.8"/>`;
    for (const [z0, z1, c] of HODO_LAYERS) {
      const seg = [interp(z0) || pr[0], ...pr.filter((r) => r[0] > z0 && r[0] < z1), interp(z1)].filter(Boolean);
      if (seg.length > 1) g += `<polyline points="${seg.map((r) => P(r[4], r[5])).join(" ")}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
    }
    const gray = "#8a8a8a";
    const circ = (x, y) => `<circle cx="${x}" cy="${y}" r="3.5" fill="none" stroke="${ink}" stroke-width="1.6"/>`;
    const cross = (x, y) => `<path d="M${x - 3.5},${y - 3.5}L${x + 3.5},${y + 3.5}M${x - 3.5},${y + 3.5}L${x + 3.5},${y - 3.5}" stroke="${gray}" stroke-width="1.8"/>`;
    if (obs && obs[0] != null) g += circ(X(obs[0]), Y(obs[1]));
    if (rm && rm[0] != null) g += cross(X(rm[0]), Y(rm[1]));
    // legend, bottom-right
    const lx = SZ - 80, ly = SZ - 30;
    const legend = `<rect x="${lx - 6}" y="${ly - 9}" width="84" height="35" rx="4" fill="${surf}" fill-opacity="0.85" stroke="${grid}"/>
      ${circ(lx + 2, ly)}<text x="${lx + 11}" y="${ly + 3.5}" font-size="9.5" fill="${ink}">Observed</text>
      ${cross(lx + 2, ly + 15)}<text x="${lx + 11}" y="${ly + 18.5}" font-size="9.5" fill="${ink}">Bunkers RM</text>`;
    const key = HODO_LAYERS.map(([z0, z1, c], i) => `<tspan fill="${c}" font-weight="600">${i ? "  " : ""}${z0 / 1000}–${z1 / 1000}</tspan>`).join("");
    return `<svg class="hodo" viewBox="-2 -4 ${SZ + 4} ${SZ + 32}" width="${SZ + 4}" height="${SZ + 32}" role="img" aria-label="Hodograph">
      <defs><clipPath id="${id}"><rect x="0" y="0" width="${SZ}" height="${SZ}"/></clipPath></defs>
      <g clip-path="url(#${id})">${g}</g>${legend}<rect x="0" y="0" width="${SZ}" height="${SZ}" fill="none" stroke="${axis}"/>
      <text x="${SZ / 2}" y="${SZ + 24}" text-anchor="middle" font-size="9.5" fill="${muted}">${key}<tspan>  km · m s⁻¹</tspan></text></svg>`;
  }

  function fitToSelection(sel) {
    const ll = [];
    sel.mesos.forEach((mi) => { if (!scShow || scShow.has(M[mi].sc)) M[mi].pts.forEach((p) => { if (p[0] >= win[0] && p[0] <= win[1]) ll.push([p[1], p[2]]); }); });
    sel.paths.forEach((ti) => T[ti].drawn.forEach((g) => ll.push(...g.path)));
    if (ll.length) map.fitBounds(L.latLngBounds(ll), { padding: [30, 30], maxZoom: 10 });
  }

  // ---------------------------------------------------------------- charts
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.animation.duration = 250;
  const charts = {};

  function baseOpts(xTitle, yTitle) {
    const grid = css("--grid"), muted = css("--muted"), ink2 = css("--ink-2"), surface = css("--surface"), ink = css("--ink");
    return {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false, labels: { color: ink2, boxWidth: 10, boxHeight: 10, useBorderRadius: true, borderRadius: 2 } },
        tooltip: { enabled: false, external: (ctx) => floatingTip(ctx) },
      },
      scales: {
        x: { grid: { display: false }, border: { color: css("--axis") }, ticks: { color: muted, maxRotation: 0, autoSkipPadding: 8 }, title: { display: !!xTitle, text: xTitle, color: muted, font: { size: 11 } } },
        y: { beginAtZero: true, grid: { color: grid }, border: { display: false }, ticks: { color: muted, precision: 0 }, title: { display: !!yTitle, text: yTitle, color: muted, font: { size: 11 } } },
      },
    };
  }
  const barDs = (data, color, label) => ({ label, data, backgroundColor: color, hoverBackgroundColor: color, borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "start", categoryPercentage: 0.92, barPercentage: 0.94 });

  // Hover window for bar charts: x value, count, and % of everything in the chart.
  // opts.withinColumn adds % of that bar's column (all series at that x value).
  const pctStr = (v, tot) => (tot ? `${(Math.round((1000 * v) / tot) / 10).toFixed(1)}%` : "—");
  function barTip(titleFn, noun, plural, { withinColumn = false } = {}) {
    return {
      title: (items) => titleFn(items[0].label),
      label: (c) => {
        const sets = c.chart.data.datasets;
        const all = sets.reduce((n, ds) => n + ds.data.reduce((x, y) => x + y, 0), 0);
        const name = sets.length > 1 ? `${c.dataset.label}: ` : "";
        let out = ` ${name}${c.raw} ${c.raw === 1 ? noun : plural} · ${pctStr(c.raw, all)}${withinColumn ? " of all" : ""}`;
        if (withinColumn) {
          const col = sets.reduce((n, ds) => n + (ds.data[c.dataIndex] || 0), 0);
          out += ` · ${pctStr(c.raw, col)} of ${c.label}`;
          const series = c.dataset.data.reduce((x, y) => x + y, 0);
          out += ` · ${pctStr(c.raw, series)} of ${c.dataset.label.toLowerCase()}`;
        }
        return out;
      },
    };
  }

  function upsert(id, type, data, options, plugins = []) {
    if (charts[id]) { charts[id].data = data; charts[id].options = options; charts[id].update(); return; }
    charts[id] = new Chart($(id), { type, data, options, plugins });
  }

  // Small donut above each non-zero bar: that bar's share of its own series total.
  const barShareDonuts = {
    id: "barShareDonuts",
    afterDatasetsDraw(chart) {
      const ctx = chart.ctx, track = css("--grid");
      chart.data.datasets.forEach((ds, di) => {
        const meta = chart.getDatasetMeta(di);
        if (meta.hidden) return;
        const total = ds.data.reduce((a, b) => a + b, 0);
        meta.data.forEach((bar, i) => {
          const v = ds.data[i];
          if (!v || !total) return;
          const r = Math.max(6, Math.min(bar.width / 2 - 1, 10)), lw = r * 0.5;
          const cx = bar.x, cy = bar.y - r - 5, frac = v / total;
          ctx.save();
          ctx.lineWidth = lw;
          ctx.strokeStyle = track;
          ctx.beginPath(); ctx.arc(cx, cy, r - lw / 2, 0, Math.PI * 2); ctx.stroke();
          ctx.strokeStyle = Array.isArray(ds.backgroundColor) ? ds.backgroundColor[i] : ds.backgroundColor;
          ctx.beginPath(); ctx.arc(cx, cy, r - lw / 2, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2); ctx.stroke();
          ctx.restore();
        });
      });
    },
  };

  function hist(values, width, { minEdge } = {}) {
    if (!values.length) return { labels: [], counts: [] };
    const lo = minEdge ?? Math.floor(Math.min(...values) / width) * width;
    const hiE = Math.max(lo + width, Math.ceil((Math.max(...values) + 1e-9) / width) * width);
    const n = Math.round((hiE - lo) / width), counts = Array(n).fill(0);
    values.forEach((v) => { counts[Math.min(n - 1, Math.floor((v - lo) / width))]++; });
    const labels = counts.map((_, k) => `${lo + k * width}–${lo + (k + 1) * width}`);
    return { labels, counts };
  }
  const niceBin = (vals) => {
    const r = Math.max(...vals, 0) - Math.min(...vals, 0);
    return [5, 10, 15, 20, 30, 60, 120, 180, 360, 720, 1440].find((w) => r / w <= 16) || 2880;
  };

  function donut(id, tor, non, title, labels) {
    const torC = css("--tor"), nonC = css("--nontor"), surface = css("--surface");
    const total = tor + non;
    upsert(id, "doughnut", {
      labels,
      datasets: [{ data: total ? [tor, non] : [0, 1], backgroundColor: total ? [torC, nonC] : [css("--grid"), css("--grid")], borderColor: surface, borderWidth: 2, hoverOffset: 3 }],
    }, {
      responsive: true, maintainAspectRatio: false, cutout: "66%",
      plugins: { legend: { display: false }, tooltip: { enabled: !!total, backgroundColor: surface, titleColor: css("--ink"), bodyColor: css("--ink-2"), borderColor: css("--axis"), borderWidth: 1, cornerRadius: 8,
        callbacks: { label: (c) => ` ${c.label}: ${c.raw} (${pct(c.raw, total)}%)` } } },
    });
    $(id + "C").innerHTML = total ? `<div><b>${pct(tor, total)}%</b><span>tornadic</span></div>` : `<div><span>none</span></div>`;
    $(id + "T").innerHTML = `<h3>${title}</h3>
      <div class="row"><span><i style="background:${torC}"></i>${labels[0]}</span><b>${tor}</b></div>
      <div class="row"><span><i style="background:${nonC}"></i>${labels[1]}</span><b>${non}</b></div>
      <div class="row" style="color:var(--muted)"><span>Total</span><span>${total}</span></div>`;
  }

  // Donut with the nontornadic part split into sub-slices (e.g. before / between / after).
  function donutSplit(id, tor, parts, title) {
    const torC = css("--tor"), surface = css("--surface");
    const non = parts.reduce((n, p) => n + p.value, 0), total = tor + non;
    const labels = ["Tornadic", ...parts.map((p) => `Nontornadic, ${p.label}`)];
    const data = [tor, ...parts.map((p) => p.value)], colors = [torC, ...parts.map((p) => css(p.color))];
    upsert(id, "doughnut", {
      labels,
      datasets: [{ data: total ? data : [1], backgroundColor: total ? colors : [css("--grid")], borderColor: surface, borderWidth: 2, hoverOffset: 3 }],
    }, {
      responsive: true, maintainAspectRatio: false, cutout: "66%",
      plugins: { legend: { display: false }, tooltip: { enabled: false, external: total ? floatingTip : () => {}, filter: (c) => c.raw > 0,
        callbacks: { title: () => title, label: (c) => `${c.label}: ${c.raw} · ${pctStr(c.raw, total)}` } } },
    });
    $(id + "C").innerHTML = total ? `<div><b>${pct(tor, total)}%</b><span>tornadic</span></div>` : `<div><span>none</span></div>`;
    $(id + "T").innerHTML = `<h3>${title}</h3>
      <div class="row"><span><i style="background:${torC}"></i>Tornadic</span><b>${tor}</b></div>
      <div class="row"><span><i style="background:transparent"></i>Nontornadic</span><b>${non}</b></div>
      ${parts.map((p) => `<div class="row sub"><span><i style="background:${css(p.color)}"></i>${p.label}</span><span>${p.value}</span></div>`).join("")}
      <div class="row" style="color:var(--muted)"><span>Total</span><span>${total}</span></div>`;
  }

  // Floating HTML tooltip drawn above the whole page (not clipped by small canvases).
  const tipEl = document.createElement("div");
  tipEl.className = "chart-tip";
  document.body.appendChild(tipEl);
  function floatingTip({ chart, tooltip }) {
    if (!tooltip || tooltip.opacity === 0) { tipEl.style.opacity = 0; return; }
    const color = (dp) => (Array.isArray(dp.dataset.backgroundColor) ? dp.dataset.backgroundColor[dp.dataIndex] : dp.dataset.backgroundColor);
    const body = (tooltip.dataPoints || []).map((dp) => `<div><i style="background:${color(dp)}"></i>${String(chart.options.plugins.tooltip.callbacks.label(dp)).trim()}</div>`).join("");
    tipEl.innerHTML = `<b>${(tooltip.title || []).join(" ")}</b>${body}`;
    const r = chart.canvas.getBoundingClientRect();
    const half = tipEl.offsetWidth / 2, vw = document.documentElement.clientWidth;
    const x = Math.min(Math.max(r.left + tooltip.caretX, half + 8), vw - half - 8);
    tipEl.style.left = `${x + window.scrollX}px`;
    tipEl.style.top = `${r.top + window.scrollY + tooltip.caretY}px`;
    tipEl.style.opacity = 1;
  }

  // ---------------------------------------------------------------- tornado chronology
  // Intensity tab: one donut per EF rating, split by order within the supercell.
  // Order tab: one donut per order position, split by EF rating. Same counts, transposed.
  const ORD = ["Only", "1st", "2nd", "3rd", "4th", "5th+"];
  const ORD_VARS = ["--ord-only", "--ord-1", "--ord-2", "--ord-3", "--ord-4", "--ord-5"];
  const EF_BINS = ["U", "0", "1", "2", "3", "4", "5"];
  const EF_VARS = ["--ef-u", "--ef-0", "--ef-1", "--ef-2", "--ef-3", "--ef-4", "--ef-5"];
  const EF_SHOW = ["0", "1", "2", "3", "4", "5", "U"]; // grid order for the Intensity tab
  let chronoView = "intensity";
  const cell = (id, label, cls = "") => `
    <div class="order-cell ${cls}">
      <div class="order-donut"><canvas id="${id}"></canvas><div class="order-center">${label}</div></div>
      <div class="order-n" id="${id}-n"></div>
    </div>`;
  $("orderGrid").innerHTML = EF_SHOW.map((e) => cell(`ord-${e}`, efLabel(e), `ef${e}`)).join("");
  $("orderGrid2").innerHTML = ORD.map((o, k) => cell(`ordp-${k}`, o)).join("");
  let lastChronoScs = [];

  function smallDonut(id, title, labels, data, colors) {
    const n = data.reduce((a, b) => a + b, 0), surface = css("--surface");
    $(id + "-n").textContent = `n = ${n}`;
    upsert(id, "doughnut", {
      labels,
      datasets: [{ data: n ? data : [1], backgroundColor: n ? colors : [css("--grid")], borderColor: surface, borderWidth: n ? 1.5 : 0, hoverOffset: 2 }],
    }, {
      responsive: true, maintainAspectRatio: false, cutout: "62%", animation: { duration: 250 },
      plugins: {
        legend: { display: false },
        tooltip: {
          enabled: false, external: n ? floatingTip : () => {},
          filter: (c) => c.raw > 0,
          callbacks: { title: () => title, label: (c) => `${c.label}: ${c.raw} · ${pctStr(c.raw, n)}` },
        },
      },
    });
  }

  function renderOrderDonuts(scs) {
    lastChronoScs = scs;
    const counts = Object.fromEntries(EF_BINS.map((e) => [e, Array(ORD.length).fill(0)]));
    for (const s of scs) {
      // whole tornadoes with a known start time, in the order they began
      const seq = s.tors.map((ti) => T[ti]).filter((t) => t.ncei && t.t0 != null).sort((a, b) => a.t0 - b.t0);
      seq.forEach((t, k) => {
        const e = EF_BINS.includes(String(t.ef)) ? String(t.ef) : "U";
        counts[e][seq.length === 1 ? 0 : Math.min(k + 1, ORD.length - 1)]++;
      });
    }
    const ordColors = ORD_VARS.map(css), efColors = EF_VARS.map(css);
    const byIntensity = chronoView === "intensity";
    $("orderGrid").hidden = !byIntensity;
    $("orderGrid2").hidden = byIntensity;
    if (byIntensity) {
      for (const e of EF_BINS) smallDonut("ord-" + e, `${efLabel(e)} tornadoes`, ORD, counts[e], ordColors);
      $("chronoHint").textContent = "Where each tornado fell in its supercell's sequence of tornadoes, by rating";
      $("orderLegend").innerHTML = ORD.map((o, k) => `<span><i style="background:${ordColors[k]}"></i>${o === "Only" ? "Only tornado" : o}</span>`).join("");
    } else {
      ORD.forEach((o, k) => smallDonut("ordp-" + k, o === "Only" ? "Only tornado in supercell" : `${o} tornado in supercell`,
        EF_BINS.map(efLabel), EF_BINS.map((e) => counts[e][k]), efColors));
      $("chronoHint").textContent = "Ratings of the tornadoes at each position in their supercell's sequence";
      $("orderLegend").innerHTML = EF_BINS.map((e, k) => `<span><i style="background:${efColors[k]}"></i>${efLabel(e)}</span>`).join("");
    }
  }
  const setChronoView = (v) => {
    chronoView = v;
    $("tabIntensity").setAttribute("aria-selected", v === "intensity");
    $("tabOrder").setAttribute("aria-selected", v === "order");
    tipEl.style.opacity = 0;
    renderOrderDonuts(lastChronoScs);
  };
  $("tabIntensity").addEventListener("click", () => setChronoView("intensity"));
  $("tabOrder").addEventListener("click", () => setChronoView("order"));

  // ---------------------------------------------------------------- selection + render
  // ---------------------------------------------------------------- Environments tab (violin plots)
  const VIOLIN_VARS = [
    ["mlcape", "MLCAPE", "J kg⁻¹"], ["mlcin", "MLCIN", "J kg⁻¹"], ["mllcl", "MLLCL", "m AGL"], ["mllfc", "MLLFC", "m AGL"],
    ["srh500_obs", "0–500 m SRH", "m² s⁻²"], ["srh1_obs", "0–1 km SRH", "m² s⁻²"], ["srh3_obs", "0–3 km SRH", "m² s⁻²"],
    ["bwd500", "0–500 m bulk shear", "m s⁻¹"], ["bwd1", "0–1 km bulk shear", "m s⁻¹"], ["bwd6", "0–6 km bulk shear", "m s⁻¹"],
    ["mws100", "0–100 m mean ground-relative wind", "m s⁻¹"], ["mws250", "0–250 m mean ground-relative wind", "m s⁻¹"],
    ["mws500", "0–500 m mean ground-relative wind", "m s⁻¹"], ["mws1", "0–1 km mean ground-relative wind", "m s⁻¹"],
    ["mws3", "0–3 km mean ground-relative wind", "m s⁻¹"],
    ["srw100", "0–100 m mean storm-relative wind", "m s⁻¹"], ["srw250", "0–250 m mean storm-relative wind", "m s⁻¹"],
    ["srw500", "0–500 m mean storm-relative wind", "m s⁻¹"], ["srw1", "0–1 km mean storm-relative wind", "m s⁻¹"],
    ["srw3", "0–3 km mean storm-relative wind", "m s⁻¹"],
    ["lr03", "Sfc–3 km lapse rate", "°C km⁻¹"], ["lr36", "3–6 km lapse rate", "°C km⁻¹"],
    ["lr85", "850–500 hPa lapse rate", "°C km⁻¹"], ["lr75", "700–500 hPa lapse rate", "°C km⁻¹"],
    ["stp_eff_obs", "Effective-layer STP (with CIN)", "dimensionless"], ["scp_obs", "SCP", "dimensionless"],
  ];
  // ctx: the storms and environments to sample (default: this page's); scSet: supercell indices to keep (null = all)
  function envSample(sel, ctx = null, scSet = null) {
    const pageEnv = ENV;
    const { M, S, T, ENV: E } = ctx || { M: window.__M, S: window.__S, T: window.__T, ENV: pageEnv };
    const mode = $("envClass").value, subset = $("envSubset").value;
    const peakNon = $("envPeakNon").value, peakTor = $("envPeakTor").value;
    scSet ||= new Set(sel.scs.map((s) => S.indexOf(s)));
    const recs = scSet === "all" ? E.slice() : E.filter((e) => scSet.has(M[e.m].sc));
    const isTor = (e) => (mode === "sc" ? S[M[e.m].sc].tornadic : M[e.m].tornadic);
    const keyOf = (e) => (mode === "sc" ? `s${M[e.m].sc}` : `m${e.m}`);
    if (subset === "all") return { recs, isTor, skipped: 0 };
    const storms = {};
    recs.forEach((e) => (storms[keyOf(e)] ||= []).push(e));
    const out = []; let skipped = 0;
    for (const [key, list] of Object.entries(storms)) {
      if (subset === "initial") {
        out.push(list.reduce((a, b) => (b.t < a.t || (b.t === a.t && M[b.m].t0 < M[a.m].t0) ? b : a)));
        continue;
      }
      // strongest: time of peak AzShear, or of the strongest tornado
      const mesos = key[0] === "s" ? S[+key.slice(1)].mesos : [+key.slice(1)];
      const tor = isTor(list[0]), crit = tor ? peakTor : peakNon;
      let target = null, pref = null;
      if (crit === "tor") {
        const tis = uniq(mesos.flatMap((mi) => M[mi].tor)).map((ti) => T[ti]).filter((t) => t.ncei && t.t0 != null);
        if (tis.length) {
          const best = tis.reduce((a, b) => {
            const d = efNum(b.ef) - efNum(a.ef) || (b.len ?? 0) - (a.len ?? 0) || a.t0 - b.t0;
            return d > 0 ? b : a;
          });
          target = best.t0; pref = best.mesos.find((mi) => mesos.includes(mi)) ?? null;
        }
      } else {
        const idx = AZ_LEVELS[crit].idx; let best = -Infinity;
        for (const mi of mesos) for (const p of M[mi].az || []) if (p[idx] != null && p[idx] > best) { best = p[idx]; target = p[0]; pref = mi; }
      }
      if (target == null) { skipped++; continue; }
      const cands = list.some((e) => e.m === pref) ? list.filter((e) => e.m === pref) : list;
      out.push(cands.reduce((a, b) => (Math.abs(b.t - target) < Math.abs(a.t - target) ? b : a)));
    }
    return { recs: out, isTor, skipped };
  }
  function kde(vals, lo, hi, n = 64) {
    const N = vals.length, mean_ = vals.reduce((a, b) => a + b, 0) / N;
    const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean_) ** 2, 0) / Math.max(1, N - 1));
    const sorted = vals.slice().sort((a, b) => a - b), q = (p) => sorted[Math.min(N - 1, Math.floor(p * (N - 1)))];
    const iqr = q(0.75) - q(0.25);
    let bw = 1.06 * Math.min(sd, iqr / 1.34 || sd) * Math.pow(N, -0.2);
    if (!(bw > 0)) bw = (Math.abs(mean_) || 1) * 0.05;
    const ys = [], ds = [];
    for (let i = 0; i < n; i++) {
      const y = lo + (hi - lo) * i / (n - 1); let d = 0;
      for (const v of vals) { const z = (y - v) / bw; d += Math.exp(-0.5 * z * z); }
      ys.push(y); ds.push(d);
    }
    return { ys, ds, bw };
  }
  const quant = (sorted, p) => { if (!sorted.length) return null; const h = (sorted.length - 1) * p, i = Math.floor(h); return sorted[i] + (h - i) * ((sorted[Math.min(i + 1, sorted.length - 1)]) - sorted[i]); };
  function violinSVG(groups, unit) {
    const W = 290, H = 236, ml = 42, mr = 6, mt = 8, mb = 34, pw = W - ml - mr, ph = H - mt - mb;
    const grid = css("--grid"), muted = css("--muted"), axis = css("--axis"), ink = css("--ink"), surf = css("--surface");
    const allv = groups[1].vals.concat(groups[1].ref || []);
    let lo = Math.min(...allv), hi = Math.max(...allv);
    if (!allv.length) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) { const d = Math.abs(hi) * 0.1 || 1; lo -= d; hi += d; }
    const st = niceStep(hi - lo, 5), y0 = Math.floor(lo / st) * st, y1 = Math.ceil(hi / st) * st;
    const Y = (v) => mt + ph - (v - y0) / (y1 - y0) * ph;
    let g = "";
    for (let v = y0; v <= y1 + st / 2; v += st) g += `<line x1="${ml}" x2="${ml + pw}" y1="${Y(v)}" y2="${Y(v)}" stroke="${grid}" stroke-width="0.8"/><text x="${ml - 5}" y="${Y(v) + 3}" text-anchor="end" font-size="10" fill="${muted}">${nf(v, Math.max(0, -Math.floor(Math.log10(st) + 1e-9)))}</text>`;
    const slot = pw / 3, half = slot * 0.42;
    groups.forEach((gr, gi) => {
      const cx = ml + slot * (gi + 0.5), sorted = gr.vals.slice().sort((a, b) => a - b);
      gr.stats = { n: sorted.length, med: quant(sorted, 0.5), q1: quant(sorted, 0.25), q3: quant(sorted, 0.75), mean: sorted.length ? mean(sorted) : null };
      g += `<text x="${cx}" y="${H - 18}" text-anchor="middle" font-size="11" font-weight="600" fill="${gr.color}">${gr.name}</text><text x="${cx}" y="${H - 6}" text-anchor="middle" font-size="10" fill="${muted}">n = ${sorted.length}</text>`;
      if (gr.ref && gr.ref.length > 1) {   // reference (hand-tracked days): translucent, dashed, behind
        const rs = gr.ref.slice().sort((a, b) => a - b), rc = muted;
        if (rs[rs.length - 1] > rs[0]) {
          const { ys, ds } = kde(rs, rs[0], rs[rs.length - 1]);
          const dmax = Math.max(...ds), w = ds.map((d) => d / dmax * half);
          const right = ys.map((y, i) => `${(cx + w[i]).toFixed(1)},${Y(y).toFixed(1)}`), left = ys.map((y, i) => `${(cx - w[i]).toFixed(1)},${Y(y).toFixed(1)}`).reverse();
          g += `<polygon points="${right.concat(left).join(" ")}" fill="${rc}" fill-opacity="0.07" stroke="${rc}" stroke-opacity="0.75" stroke-width="1.1" stroke-dasharray="4 3" pointer-events="none"/>`;
        }
        const rq1 = quant(rs, 0.25), rq3 = quant(rs, 0.75), rmed = quant(rs, 0.5), rx = cx + 9;
        gr.refStats = { n: rs.length, med: rmed, q1: rq1, q3: rq3 };
        g += `<line x1="${rx}" x2="${rx}" y1="${Y(rq1)}" y2="${Y(rq3)}" stroke="${ink}" stroke-opacity="0.55" stroke-width="2" stroke-dasharray="3 2.5" pointer-events="none"/>`
          + `<line x1="${rx - 7}" x2="${rx + 7}" y1="${Y(rmed)}" y2="${Y(rmed)}" stroke="${ink}" stroke-opacity="0.7" stroke-width="1.6" stroke-dasharray="3 2.5" pointer-events="none"/>`;
      }
      if (!sorted.length) return;
      let shape = "", wAt = () => 0;
      if (sorted.length > 1 && sorted[sorted.length - 1] > sorted[0]) {
        const { ys, ds } = kde(sorted, sorted[0], sorted[sorted.length - 1]);
        const dmax = Math.max(...ds), w = ds.map((d) => d / dmax * half);
        const right = ys.map((y, i) => `${(cx + w[i]).toFixed(1)},${Y(y).toFixed(1)}`), left = ys.map((y, i) => `${(cx - w[i]).toFixed(1)},${Y(y).toFixed(1)}`).reverse();
        shape = `<polygon class="vio" data-g="${gi}" points="${right.concat(left).join(" ")}" fill="${gr.color}" fill-opacity="${gi === 1 ? 0.28 : 0.35}" stroke="${gr.color}" stroke-width="1.25"/>`;
        wAt = (v) => { const f = (v - ys[0]) / (ys[ys.length - 1] - ys[0]) * (ys.length - 1), i = Math.max(0, Math.min(ys.length - 2, Math.floor(f))); return w[i] + (f - i) * (w[i + 1] - w[i]); };
      } else {
        shape = `<line class="vio" data-g="${gi}" x1="${cx - half / 2}" x2="${cx + half / 2}" y1="${Y(sorted[0])}" y2="${Y(sorted[0])}" stroke="${gr.color}" stroke-width="3"/>`;
      }
      g += shape;
      const s = gr.stats;
      g += `<line x1="${cx}" x2="${cx}" y1="${Y(s.q1)}" y2="${Y(s.q3)}" stroke="${ink}" stroke-width="4" stroke-linecap="round" pointer-events="none"/><circle cx="${cx}" cy="${Y(s.med)}" r="3" fill="${surf}" stroke="${ink}" stroke-width="1.25" pointer-events="none"/>`;
    });
    return `<svg class="violin" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Violin plot">${g}<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="none" stroke="${axis}"/></svg>`;
  }
  // tornadic median relative to nontornadic: (tor - non) / |non|
  function pctDiff(tor, non, color) {
    if (tor == null || non == null || non === 0) return "";
    const p = Math.round((tor - non) / Math.abs(non) * 100);
    return ` <span style="color:${color}">(${p > 0 ? "+" : p < 0 ? "−" : "±"}${Math.abs(p)}%)</span>`;
  }
  function renderEnvStats(sel = select()) {
    if (!ENV) return;
    if (!ENV.length) { $("envNote").textContent = "Environment data aren't available yet."; $("violins").innerHTML = ""; return; }
    const { recs, isTor, skipped } = envSample(sel);
    const torC = css("--tor"), nonC = css("--nontor"), grayC = css("--muted");
    const mode = $("envClass").value, subset = $("envSubset").value;
    const nSc = new Set(recs.map((e) => M[e.m].sc)).size, nTor = recs.filter(isTor).length;
    const unit = mode === "sc" ? "supercell" : "mesocyclone";
    const what = subset === "all" ? "every hourly environment" : subset === "initial" ? `the first hourly environment of each ${unit}` : `the hourly environment nearest each ${unit}'s peak`;
    $("envNote").textContent = `${nf(recs.length)} HRRR inflow environments${` (${nf(nTor)} tornadic, ${nf(recs.length - nTor)} nontornadic)`} from ${nSc} supercell${nSc === 1 ? "" : "s"} active in the window, using ${what}${AUTO && REF ? ` (dashed: all ${nf(REF.S.length)} hand-tracked supercells, same choice)` : ""}${`; tornadic = ${mode === "sc" ? "any mesocyclone in a tornadic supercell" : "the mesocyclone itself produced a tornado"}${AUTO ? " (SPC preliminary report paired with it)" : ""}`}.${skipped ? ` ${skipped} ${unit}${skipped === 1 ? "" : "s"} without a peak time (no AzShear data or no timed tornado) left out.` : ""} SRH uses observed storm motion.`;
    if (AUTO && !REF) loadRef().then((r) => r && renderEnvStats());
    const ref = AUTO && REF ? envSample(null, REF, "all").recs : null;
    $("violins").innerHTML = VIOLIN_VARS.map(([col, label, u], vi) => {
      const k = ENV_COLS.indexOf(col), rk = REF ? REF.cols.indexOf(col) : -1;
      const pick = (f) => recs.map((e) => [e.v[k], e]).filter(([v, e]) => v != null && f(e));
      const tor = pick(isTor), non = pick((e) => !isTor(e)), all = pick(() => true);
      const groups = [
        { name: "Tornadic", color: torC, vals: tor.map((x) => x[0]) },
        { name: "All", color: grayC, vals: all.map((x) => x[0]), ref: ref && rk >= 0 ? ref.map((e) => e.v[rk]).filter((v) => v != null) : null },
        { name: "Nontornadic", color: nonC, vals: non.map((x) => x[0]) },
      ];
      const svg = violinSVG(groups, u);
      const md = (gr) => (gr.stats.med == null ? "—" : nf(gr.stats.med, Math.abs(gr.stats.med) < 100 ? 1 : 0));
      envStatsCache[vi] = { groups, label, u };
      const rs = groups[1].refStats;
      const hint = AUTO
        ? `Medians: <span style="color:${torC};font-weight:600">${md(groups[0])}</span> vs. <span style="color:${nonC};font-weight:600">${md(groups[2])}</span>${pctDiff(groups[0].stats.med, groups[2].stats.med, torC)}${rs ? ` <span style="color:var(--muted)">· all hand-tracked (dashed): ${md({ stats: rs })}</span>` : ""}`
        : `Medians: <span style="color:${torC};font-weight:600">${md(groups[0])}</span> vs. <span style="color:${nonC};font-weight:600">${md(groups[2])}</span>${pctDiff(groups[0].stats.med, groups[2].stats.med, torC)}`;
      return `<div class="card violin-card" data-vi="${vi}"><h2>${label}${u === "dimensionless" ? "" : ` <span class="unit">(${u})</span>`}</h2><p class="hint">${hint}</p>${svg}</div>`;
    }).join("");
  }
  const envStatsCache = {};
  $("violins").addEventListener("mousemove", (ev) => {
    const v = ev.target.closest(".vio"), card = ev.target.closest(".violin-card");
    if (!v || !card) { tipEl.style.opacity = 0; return; }
    const { groups, u } = envStatsCache[+card.dataset.vi], gr = groups[+v.dataset.g], s = gr.stats;
    const r1 = (x) => (x == null ? "—" : nf(x, Math.abs(x) < 100 ? 1 : 0));
    tipEl.innerHTML = `<b>${gr.name}</b>n = ${s.n}<br>Median ${r1(s.med)} ${u === "dimensionless" ? "" : u}<br>IQR ${r1(s.q1)} – ${r1(s.q3)}<br>Mean ${r1(s.mean)}`;
    tipEl.style.left = `${ev.pageX}px`; tipEl.style.top = `${ev.pageY - 6}px`; tipEl.style.opacity = 1;
  });
  $("violins").addEventListener("mouseleave", () => (tipEl.style.opacity = 0));

  // tabs under the map
  function setStatTab(env) {
    $("tabGeneral").setAttribute("aria-selected", !env); $("tabEnv").setAttribute("aria-selected", env);
    $("panelGeneral").hidden = env; $("panelEnv").hidden = !env; $("envControls").hidden = !env;
    if (env) { $("envNote").textContent = ENV ? "" : "Loading environments…"; loadEnv().then(() => renderEnvStats()); }
  }
  $("tabGeneral").addEventListener("click", () => setStatTab(false));
  $("tabEnv").addEventListener("click", () => setStatTab(true));
  $("envSubset").addEventListener("change", () => {
    document.querySelectorAll(".strongest-opt").forEach((el) => (el.hidden = $("envSubset").value !== "strongest"));
    renderEnvStats();
  });
  ["envPeakNon", "envPeakTor", "envClass"].forEach((id) => $(id).addEventListener("change", () => renderEnvStats()));

  function select() {
    const [a, b] = win;
    // a picked day shows only its own storms: a long-lived supercell can run past 12Z into the next
    // day's file (and that day's window), which would otherwise mix the two days
    const scs = S.filter((s) => s.t0 <= b && s.t1 >= a && (dayOnly == null || s.case === dayOnly));
    const mesos = scs.flatMap((s) => s.mesos).filter((mi) => M[mi].t0 <= b && M[mi].t1 >= a);
    const dayM = dayOnly == null ? null : new Set((scByDay[dayOnly] || []).flatMap((si) => S[si].mesos));
    const paths = T.filter((t) => t.ncei && t.drawn.length && t.t0 <= b && t.t1 >= a
      && (dayM == null || !t.mesos.length || t.mesos.some((mi) => dayM.has(mi)))).map((t) => t.i);
    return { scs, mesos, paths };
  }

  function render({ fit = false } = {}) {
    const sel = select();
    drawMap(sel);
    const empty = dayOnly != null && !C[dayOnly].sc.length;
    $("dayEmpty").hidden = !empty;
    drawRadar();
    if (!$("panelEnv").hidden) renderEnvStats(sel);
    if (fit) fitToSelection(sel);

    const scs = sel.scs;
    const allMesos = scs.flatMap((s) => s.mesos).map((mi) => M[mi]);
    const torSc = scs.filter((s) => s.tornadic);
    const torScMesos = torSc.flatMap((s) => s.mesos).map((mi) => M[mi]);
    const tors = uniq(scs.flatMap((s) => s.tors)).map((ti) => T[ti]);
    const tts = torSc.map((s) => s.tt).filter((v) => v != null);
    const lifes = allMesos.map((m) => m.life);
    const days = new Set(scs.map((s) => s.case)).size;
    const totKm = allMesos.reduce((n, m) => n + m.km, 0), totMin = lifes.reduce((n, v) => n + v, 0);

    // KPIs
    const sig = tors.filter((t) => t.ncei && efNum(t.ef) >= 2).length;
    const kpi = (v, k, s, tor = false) => `<div class="kpi"><div class="v">${v}</div><div class="k">${k}</div><div class="s">${s}</div></div>`;
    $("kpis").innerHTML =
      kpi(scs.length, "Supercells", `${days} day${days === 1 ? "" : "s"} · ${torSc.length} tornadic`) +
      kpi(allMesos.length, "Mesocyclones", scs.length ? `${(allMesos.length / scs.length).toFixed(2)} per supercell` : "—") +
      kpi(tors.length, AUTO ? "Paired tornado reports" : "Linked tornadoes", AUTO ? "SPC preliminary, unrated" : `${sig} rated EF2+`, true) +
      kpi(tts.length ? dur(median(tts)) : "—", "Median time to 1st tornado", tts.length ? `${tts.length} tornadic supercell${tts.length === 1 ? "" : "s"}` : "no timed tornadoes", true) +
      kpi(`${nf(totKm)} km`, "Total meso track length", allMesos.length ? `${nf(totKm * 0.621371)} mi${DOT}${nf(totKm / allMesos.length)} km per meso` : "—") +
      kpi(`${nf(totMin / 60, totMin < 600 ? 1 : 0)} h`, "Total meso duration", allMesos.length ? `${dur(totMin / allMesos.length)} per meso` : "—");

    // donuts
    donut("pieSc", torSc.length, scs.length - torSc.length, "Supercell count", ["Tornadic", "Nontornadic"]);
    const tm = allMesos.filter((m) => m.tornadic).length;
    donut("pieMeso", tm, allMesos.length - tm, "Mesocyclone count", ["Tornadic", "Nontornadic"]);
    const tmt = torScMesos.filter((m) => m.tornadic).length;
    // nontornadic mesos in tornadic supercells: before the first / between / after the last tornadic meso (by start time)
    const when = { before: 0, between: 0, after: 0 };
    for (const sc of torSc) {
      const ms = sc.mesos.map((mi) => M[mi]), torStarts = ms.filter((m) => m.tornadic).map((m) => m.t0);
      const first = Math.min(...torStarts), last = Math.max(...torStarts);
      for (const m of ms) {
        if (m.tornadic) continue;
        if (m.t0 < first || (m.t0 === first && first === last)) when.before++;
        else if (m.t0 > last) when.after++;
        else when.between++;
      }
    }
    donutSplit("pieMesoTs", tmt, [
      { label: "before", value: when.before, color: "--non-before" },
      { label: "between", value: when.between, color: "--non-between" },
      { label: "after", value: when.after, color: "--non-after" },
    ], "Mesocyclones in tornadic supercells");

    // histogram: mesos per supercell (integer bins)
    const counts = scs.map((s) => s.mesos.length), maxN = Math.max(1, ...counts);
    const mpc = Array.from({ length: maxN }, (_, k) => counts.filter((c) => c === k + 1).length);
    const o1 = baseOpts("Mesocyclone count", "Supercells");
    o1.plugins.tooltip.callbacks = barTip((x) => `${x} meso${x === "1" ? "" : "s"} per supercell`, "supercell", "supercells");
    $("mpcHint").textContent = counts.length ? `Mean: ${nf(mean(counts), 2)}${DOT}Max: ${Math.max(...counts)}` : "No supercells in window";
    upsert("histMeso", "bar", { labels: mpc.map((_, k) => String(k + 1)), datasets: [barDs(mpc, css("--nontor"), "Supercells")] }, o1);

    // histograms: tornadoes per tornadic supercell / per tornadic mesocyclone (bins from 1)
    const countHist = (id, hintId, allVals, xTitle, yTitle, noun, plural, unit) => {
      const vals = allVals.filter((v) => v > 0);
      const maxN = Math.max(1, ...vals);
      const cnt = Array.from({ length: maxN }, (_, k) => vals.filter((v) => v === k + 1).length);
      const o = baseOpts(xTitle, yTitle);
      o.scales.x.ticks.autoSkip = false;
      o.plugins.tooltip.callbacks = barTip((x) => `${x} tornado${x === "1" ? "" : "es"} per ${unit}`, noun, plural);
      upsert(id, "bar", { labels: cnt.map((_, k) => String(k + 1)), datasets: [barDs(cnt, css("--tor"), plural)] }, o);
      $(hintId).textContent = vals.length ? `Mean: ${nf(mean(vals), 2)}${DOT}Max: ${Math.max(...vals)}` : `No tornadic ${plural} in window`;
    };
    countHist("histTPS", "tpsHint", scs.map((x) => x.tors.length), "Tornado count", "Tornadic supercells", "supercell", "supercells", "supercell");
    countHist("histTPM", "tpmHint", allMesos.map((m) => m.tor.length), "Tornado count", "Tornadic mesocyclones", "mesocyclone", "mesocyclones", "mesocyclone");

    // donuts: order of each tornado within its supercell, one donut per EF rating
    renderOrderDonuts(scs);

    // histogram: time to first tornado
    // 20-min bins; label the bin that starts each hour (0–20, 60–80, ...), tilted 30°
    const ttB = hist(tts, 20, { minEdge: tts.length && Math.min(...tts) >= 0 ? 0 : undefined });
    const ttHour = (i) => { const lab = ttB.labels[i]; return lab != null && Number(lab.split("–")[0]) % 60 === 0; };
    const o2 = baseOpts("Minutes", "Supercells");
    Object.assign(o2.scales.x.ticks, {
      autoSkip: false, minRotation: 30, maxRotation: 30,
      callback: (v, i) => (ttHour(i) ? ttB.labels[i] : ""),
    });
    // short, wide gray tick marks below the axis at the labeled (hourly) bars only
    o2.scales.x.grid = {
      display: true, drawOnChartArea: false, drawTicks: true, offset: false,
      tickLength: 7, tickWidth: 2, tickColor: (c) => (ttHour(c.index) ? css("--axis") : "transparent"),
    };
    o2.plugins.tooltip.callbacks = barTip((x) => `${x} min to first tornado`, "supercell", "supercells");
    upsert("histTT", "bar", { labels: ttB.labels, datasets: [barDs(ttB.counts, css("--tor"), "Tornadic supercells")] }, o2);
    $("ttHint").textContent = tts.length ? `Min: ${dur(Math.min(...tts))}${DOT}Mean: ${dur(mean(tts))}${DOT}Max: ${dur(Math.max(...tts))}` : "No tornadic supercells in window";

    // histogram: meso lifetime
    const lB = hist(lifes, niceBin(lifes), { minEdge: 0 });
    const o3 = baseOpts("Minutes", "Mesocyclones");
    o3.plugins.tooltip.callbacks = barTip((x) => `${x} min lifetime`, "mesocyclone", "mesocyclones");
    $("lifeHint").textContent = lifes.length ? `Min: ${dur(Math.min(...lifes))}${DOT}Mean: ${dur(mean(lifes))}${DOT}Max: ${dur(Math.max(...lifes))}` : "No mesocyclones in window";
    upsert("histLife", "bar", { labels: lB.labels, datasets: [barDs(lB.counts, css("--nontor"), "Mesocyclones")] }, o3);

    // supercell dissipation mode, tornadic vs not (2 series), fixed order
    const ORDER = ["dissipate", "merge-sup", "merge-qlcs", "upscale", "unknown"];
    const modes = [...ORDER, ...uniq(scs.map((x) => x.end)).filter((md) => !ORDER.includes(md)).sort()];
    const o4 = baseOpts("", "Supercells");
    o4.scales.x.ticks.autoSkip = false;
    o4.plugins.tooltip.callbacks = barTip((x) => `Dissipation mode: ${x}`, "supercell", "supercells", { withinColumn: true });
    o4.plugins.legend.display = true; o4.plugins.legend.position = "top"; o4.plugins.legend.align = "end";
    o4.scales.y.grace = "35%"; // headroom for the donuts above the bars
    upsert("barEnd", "bar", {
      labels: modes,
      datasets: [
        barDs(modes.map((md) => scs.filter((x) => x.end === md && x.tornadic).length), css("--tor"), "Tornadic"),
        barDs(modes.map((md) => scs.filter((x) => x.end === md && !x.tornadic).length), css("--nontor"), "Nontornadic"),
      ],
    }, o4, [barShareDonuts]);

    // EF ratings
    const efCats = ["0", "1", "2", "3", "4", "5", "U"];
    const efCounts = efCats.map((e) => tors.filter((t) => t.ncei && String(t.ef) === e).length);
    const pending = tors.filter((t) => !t.ncei).length;
    const efLabels = efCats.map((e) => "EF" + e);
    if (pending) { efLabels.push("Pending"); efCounts.push(pending); }
    const o5 = baseOpts("", "Tornadoes");
    o5.scales.x.ticks.autoSkip = false;
    o5.plugins.tooltip.callbacks = barTip((x) => (x === "Pending" ? "Not yet in a tornado record" : `${x} (max segment rating)`), "tornado", "tornadoes");
    upsert("barEF", "bar", { labels: efLabels, datasets: [barDs(efCounts, efLabels.map((l) => (l === "Pending" ? css("--muted") : css("--tor"))), "Tornadoes")] }, o5);

    // window note
    $("windowNote").textContent = `${fmtT(win[0])} → ${fmtT(win[1])} · ${scs.length} supercell${scs.length === 1 ? "" : "s"} active in window. Charts summarize those whole storms; the map shows track segments inside the window only.`;
    location.replace(`#t=${win[0]},${win[1]}` + (range[0] !== lo || range[1] !== hi ? `&r=${range[0]},${range[1]}` : ""));
    renderDays();
  }

  // ---------------------------------------------------------------- days table
  const dayStats = C.map((c, ci) => {
    const scs = c.sc.map((i) => S[i]);
    const tors = uniq(scs.flatMap((s) => s.tors)).map((ti) => T[ti]);
    const efs = tors.filter((t) => t.ncei).map((t) => efNum(t.ef));
    return { ci, date: c.date, sc: scs.length, tsc: scs.filter((s) => s.tornadic).length, m: scs.reduce((n, s) => n + s.mesos.length, 0),
      tor: tors.length, maxef: efs.length ? Math.max(...efs) : -2,
      t0: scs.length ? Math.min(...scs.map((s) => s.t0)) : caseSpan(c)[0], t1: scs.length ? Math.max(...scs.map((s) => s.t1)) : caseSpan(c)[1] };
  });
  let sortKey = "date", sortDir = -1;
  function renderDays() {
    const rows = [...dayStats].sort((x, y) => (x[sortKey] > y[sortKey] ? 1 : x[sortKey] < y[sortKey] ? -1 : 0) * sortDir);
    $("dayRows").innerHTML = rows.map((r) => {
      const active = win[0] <= r.t0 && win[1] >= r.t1 && (win[1] - win[0]) < 2 * 86400;
      return `<tr data-ci="${r.ci}" class="${active ? "active" : ""}"><td>${r.date}</td><td>${r.sc}</td><td>${r.tsc}</td><td>${r.m}</td><td>${r.tor}</td><td>${r.maxef === -2 ? "—" : r.maxef === -1 ? "EFU" : "EF" + r.maxef}</td></tr>`;
    }).join("");
  }
  document.querySelector("table.days thead").addEventListener("click", (e) => {
    const k = e.target.closest("th")?.dataset.k; if (!k) return;
    sortDir = k === sortKey ? -sortDir : -1; sortKey = k; renderDays();
  });
  $("dayRows").addEventListener("click", (e) => {
    const tr = e.target.closest("tr"); if (!tr) return;
    const r = dayStats.find((d) => d.ci === +tr.dataset.ci);
    setPickDay(r.ci);
    zoomToEvent(r.t0, r.t1);
    $("daySelect").value = r.ci;
  });

  // ---------------------------------------------------------------- time controls
  const slider = $("slider");
  noUiSlider.create(slider, { start: win, connect: true, step: 60, range: { min: lo, max: hi }, behaviour: "tap-drag" });
  // The slider's own span ("range") can zoom to one event for finer scrubbing;
  // "All days" (either button) restores the full span.
  let range = [lo, hi];
  function setRange(a, b) {
    range = [Math.max(lo, a), Math.min(hi, b)];
    slider.noUiSlider.updateOptions({ range: { min: range[0], max: range[1] } }, false);
    $("scaleMin").textContent = fmtT(range[0]); $("scaleMax").textContent = fmtT(range[1]);
  }
  const Q = 900; // 15-min padding/rounding for an event's span
  function zoomToEvent(t0, t1) {
    const a = Math.floor((t0 - Q) / Q) * Q, b = Math.ceil((t1 + Q) / Q) * Q;
    setRange(a, b);
    setWindow(a, b, { fit: true });
  }
  $("scaleMin").textContent = fmtT(lo); $("scaleMax").textContent = fmtT(hi);
  let raf = 0, fitNext = false;
  function setWindow(a, b, { fit = false, fromSlider = false } = {}) {
    a = Math.max(lo, Math.min(a, hi)); b = Math.max(lo, Math.min(b, hi));
    if (b < a) [a, b] = [b, a];
    if (a < range[0] || b > range[1]) setRange(lo, hi); // typed/hash window outside the zoomed span
    win = [a, b];
    $("tStart").value = toInput(a); $("tEnd").value = toInput(b);
    if (!fromSlider) slider.noUiSlider.set([a, b], false);
    fitNext = fitNext || fit;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => { render({ fit: fitNext }); fitNext = false; });
  }
  slider.noUiSlider.on("slide", (v) => { setWindow(+v[0], +v[1], { fromSlider: true }); $("yearSelect").value = ""; checkPickDay(); });
  [$("tStart"), $("tEnd")].forEach((el) => el.min = toInput(lo));
  [$("tStart"), $("tEnd")].forEach((el) => el.max = toInput(hi));
  $("tStart").addEventListener("change", () => { setWindow(fromInput($("tStart").value), win[1]); checkPickDay(); });
  $("tEnd").addEventListener("change", () => { setWindow(win[0], fromInput($("tEnd").value)); checkPickDay(); });
  $("allBtn2").addEventListener("click", () => $("allBtn").click());
  $("allBtn").addEventListener("click", () => { setPickDay(null); $("daySelect").value = ""; $("yearSelect").value = ""; setRange(lo, hi); setWindow(lo, hi, { fit: true }); });

  dayStats.slice().sort((x, y) => (x.date < y.date ? 1 : -1)).forEach((d) => {
    // past days from the work machine: 2022-23 Southeast backfill, LIFT field cases
    const src = AUTO && C[d.ci].auto ? C[d.ci].auto.source : null;
    const bf = src === "backfill" ? "Southeast" : src === "lift" ? "LIFT" : "";
    const tip = src === "backfill" ? "Past day, Southeast only: SPC 1300Z Marginal-or-higher + 100 km, within 100 km of LA, AR, MS, AL, GA, TN, KY"
      : src === "lift" ? `${C[d.ci].auto.case || "LIFT field case"} · ${C[d.ci].auto.region || ""}` : "";
    $("daySelect").insertAdjacentHTML("beforeend", `<option value="${d.ci}"${tip ? ` title="${tip.replace(/"/g, "&quot;")}"` : ""}>${d.date} — ${AUTO && !d.sc ? "none found" : `${d.sc} supercells, ${d.tor} ${AUTO ? `paired tornado report${d.tor === 1 ? "" : "s"}` : `tornado${d.tor === 1 ? "" : "es"}`}`}${bf ? ` · ${bf}` : ""}</option>`);
  });
  $("daySelect").addEventListener("change", (e) => {
    if (e.target.value === "") return;
    const d = dayStats.find((x) => x.ci === +e.target.value);
    $("yearSelect").value = ""; setPickDay(d.ci);
    zoomToEvent(d.t0, d.t1);
  });
  [...new Set(C.map((c) => c.date.slice(0, 4)))].sort().reverse().forEach((y) => $("yearSelect").insertAdjacentHTML("beforeend", `<option>${y}</option>`));
  $("yearSelect").addEventListener("change", (e) => {
    if (!e.target.value) return;
    $("daySelect").value = ""; setPickDay(null);
    setRange(lo, hi);
    setWindow(Date.UTC(+e.target.value, 0, 1) / 1000, Date.UTC(+e.target.value + 1, 0, 1) / 1000 - 60, { fit: true });
  });
  // ---------------------------------------------------------------- supercell picker (map only)
  // Appears only once an event (day) is selected, and lists that day's supercells.
  const scByDay = {};
  S.forEach((s, si) => (scByDay[s.case] ||= []).push(si));
  Object.values(scByDay).forEach((l) => l.sort((x, y) => S[x].t0 - S[y].t0));
  let pickDay = null;
  function setScShow(set) {
    const all = pickDay == null ? [] : scByDay[pickDay];
    scShow = set && set.size < all.length ? set : null;
    $("scBtn").firstChild.textContent = scShow ? `Supercells: ${scShow.size} of ${all.length} ` : "Supercells: all ";
    $("scList").querySelectorAll("input[data-si]").forEach((cb) => (cb.checked = !scShow || scShow.has(+cb.dataset.si)));
  }
  function setPickDay(ci) {
    pickDay = ci == null || ci === "" ? null : +ci;
    dayOnly = pickDay;
    $("scPick").hidden = pickDay == null;
    scPanelOpen(false);
    $("scList").innerHTML = pickDay == null ? "" : (scByDay[pickDay] || []).map((si) => {
      const s = S[si];
      return `<label class="sc-row"><input type="checkbox" data-si="${si}" checked><i style="background:var(${s.tornadic ? "--tor" : "--nontor"})"></i><b>${s.label}</b><span class="dim">${fmtHM(s.t0)}–${fmtHM(s.t1)}</span></label>`;
    }).join("");
    setScShow(null);
    RADAR.pick = pickDay;
    radarUI();
    if ($("showRadar").checked) loadRadar(pickDay).then(() => drawRadar());
  }
  function scPanelOpen(open) { $("scPanel").hidden = !open; $("scBtn").setAttribute("aria-expanded", open); }
  $("scBtn").addEventListener("click", (e) => { e.stopPropagation(); scPanelOpen($("scPanel").hidden); });
  document.addEventListener("click", (e) => { if (!$("scPick").contains(e.target)) scPanelOpen(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") scPanelOpen(false); });
  $("scList").addEventListener("change", (e) => {
    const cb = e.target.closest("input[data-si]"); if (!cb) return;
    const next = new Set(scShow || scByDay[pickDay]);
    cb.checked ? next.add(+cb.dataset.si) : next.delete(+cb.dataset.si);
    setScShow(next); render();
  });
  $("scAll").addEventListener("click", () => { setScShow(null); render(); });
  $("scNone").addEventListener("click", () => { setScShow(new Set()); render(); });
  // drop the event selection (and the picker) once the window no longer overlaps that day
  function checkPickDay() {
    if (pickDay == null) return;
    const d = dayStats.find((x) => x.ci === pickDay);
    if (win[1] < d.t0 || win[0] > d.t1) { setPickDay(null); $("daySelect").value = ""; render(); }
  }

  ["showNon", "showTorM", "showPaths"].forEach((id) => $(id).addEventListener("change", () => render()));
  $("showEnv").addEventListener("change", async () => { if ($("showEnv").checked) await loadEnv(); render(); });
  // Warnings: off at load; each time it is turned on, statements start off and both warning types on
  $("showWarn").checked = false;
  $("showWarn").addEventListener("change", async () => {
    if ($("showWarn").checked) { $("warnSps").checked = false; $("warnSvr").checked = true; $("warnTor").checked = true; }
    warnUI();
    if ($("showWarn").checked) await loadWarn();
    render();
  });
  ["warnSps", "warnSvr", "warnTor"].forEach((id) => $(id).addEventListener("change", () => { warnUI(); render(); }));
  // SPC Outlook: off at load, only for a single picked day
  $("showSpc").checked = false;
  $("showPlat").addEventListener("change", () => render());
  $("showSpc").addEventListener("change", async () => {
    if ($("showSpc").checked) await loadSpc();
    radarUI();
    render();
  });
  // Radar: off at load, only for a single picked day
  $("showRadar").checked = false;
  radarUI();
  $("showRadar").addEventListener("change", async () => {
    radarUI();
    if ($("showRadar").checked) { radarHint.getContainer().hidden = false; hintEnd = win[1]; }
    if ($("showRadar").checked && pickDay != null) await loadRadar(pickDay);
    drawRadar();
  });
  // with radar on, the left/right arrow keys move the time window by one radar frame
  document.addEventListener("keydown", (e) => {
    if (!$("showRadar").checked || !RADAR.idx || e.altKey || e.ctrlKey || e.metaKey) return;
    if (!["ArrowLeft", "ArrowRight"].includes(e.key) || e.target.closest("input, select, textarea, .noUi-handle")) return;
    e.preventDefault();
    const d = (e.key === "ArrowRight" ? 1 : -1) * RADAR.idx.step_s;
    setWindow(win[0] + d, win[1] + d);
    checkPickDay();
  });
  $("fitBtn").addEventListener("click", () => fitToSelection(select()));

  // theme
  $("themeBtn").addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (_) {}
    Object.values(charts).forEach((c) => c.destroy()); for (const k in charts) delete charts[k];
    setTiles(); render();
  });
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (_) {}
  setTiles();

  // initial window: from URL hash, else everything
  const m = location.hash.match(/t=(\d+),(\d+)/), mr = location.hash.match(/r=(\d+),(\d+)/);
  if (mr) setRange(+mr[1], +mr[2]);
  if (m) setWindow(+m[1], +m[2], { fit: true }); else setWindow(lo, hi, { fit: true });
})();
