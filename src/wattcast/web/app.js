"use strict";

// WattCast page: plain JavaScript, no dependencies. Data comes from the API of the same origin.

const TZ = "Europe/Paris";
const NUM = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });
const ONE = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const HOUR = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, hour: "2-digit", minute: "2-digit" });
const DAY = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, weekday: "short", day: "numeric", month: "short" });
const LONG_DAY = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, weekday: "long", day: "numeric", month: "long" });
const STAMP = new Intl.DateTimeFormat("en-GB", {
  timeZone: TZ, day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
});
const ISO_DAY = new Intl.DateTimeFormat("en-CA", { timeZone: TZ });  // YYYY-MM-DD
const SVG_NS = "http://www.w3.org/2000/svg";

const state = { days: 6, latest: null, points: [] };
const SOURCES = {
  issued: "archived as issued",
  backtest: "from the out-of-sample backtest",
  recomputed: "recomputed now, not in the archive",
};

function $(id) { return document.getElementById(id); }

async function getJson(path) {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    const error = new Error(`${path}: HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function addDays(isoDay, n) {
  const d = new Date(`${isoDay}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

function mw(value) { return value == null ? "–" : `${NUM.format(value)} MW`; }

// ---------- tiles ----------

function renderTiles(forecast) {
  const points = forecast.points;
  const peak = points.reduce((a, b) => (b.forecast_mw > a.forecast_mw ? b : a));
  const day = new Date(`${forecast.target_day}T12:00:00Z`);
  $("peak-day").textContent = LONG_DAY.format(day);
  $("peak-value").textContent = mw(peak.forecast_mw);
  const at = HOUR.format(new Date(peak.timestamp));
  $("peak-note").textContent = peak.lower_80_mw == null
    ? `at ${at}`
    : `at ${at} · 80 % interval ${NUM.format(peak.lower_80_mw)}–${NUM.format(peak.upper_80_mw)} MW`;

  const energy = points.reduce((sum, p) => sum + p.forecast_mw, 0) / 1000;
  $("energy-value").textContent = `${ONE.format(energy)} GWh`;
  $("energy-note").textContent = `${points.length} hours, average ${NUM.format((energy * 1000) / points.length)} MW`;

  $("issued-value").textContent = `${STAMP.format(new Date(forecast.issued_at))} (Paris)`;
  const note = $("issued-note");
  const parts = [`model ${forecast.model_version}`];
  parts.push(SOURCES[forecast.source] || forecast.source);
  if (!forecast.complete_inputs) parts.push("some inputs were missing at issue time");
  note.textContent = parts.join(" · ");
  note.classList.toggle("warn", !forecast.complete_inputs);
}

// ---------- chart ----------

function niceStep(range, target) {
  const raw = range / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  return unit;
}

function el(name, attrs, parent) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function linePath(points, x, y, key) {
  let d = "";
  let open = false;
  for (const p of points) {
    const v = p[key];
    if (v == null) { open = false; continue; }
    d += `${open ? "L" : "M"}${x(p.t).toFixed(1)},${y(v).toFixed(1)}`;
    open = true;
  }
  return d;
}

function bandPath(points, x, y, low, high) {
  // one closed polygon per run of hours that have both bounds
  const runs = [];
  let run = [];
  for (const p of points) {
    if (p[low] == null || p[high] == null) { if (run.length) runs.push(run); run = []; } else run.push(p);
  }
  if (run.length) runs.push(run);
  return runs.map((r) => {
    const top = r.map((p) => `${x(p.t).toFixed(1)},${y(p[high]).toFixed(1)}`);
    const bottom = r.slice().reverse().map((p) => `${x(p.t).toFixed(1)},${y(p[low]).toFixed(1)}`);
    return `M${top.join("L")}L${bottom.join("L")}Z`;
  }).join("");
}

function renderChart() {
  const container = $("chart");
  container.textContent = "";
  const points = state.points;
  if (!points.length) return;

  const width = container.clientWidth;
  const height = container.clientHeight;
  const margin = { top: 12, right: 12, bottom: 28, left: 56 };
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" }, container);

  const t0 = points[0].t;
  const t1 = points[points.length - 1].t;
  const values = points.flatMap((p) => [p.lower_95_mw, p.upper_95_mw, p.forecast_mw, p.actual_mw]).filter((v) => v != null);
  const step = niceStep(Math.max(...values) - Math.min(...values), 5);
  const vMin = Math.floor(Math.min(...values) / step) * step;
  const vMax = Math.ceil(Math.max(...values) / step) * step;
  const x = (t) => margin.left + ((t - t0) / (t1 - t0)) * (width - margin.left - margin.right);
  const y = (v) => margin.top + (1 - (v - vMin) / (vMax - vMin)) * (height - margin.top - margin.bottom);

  for (let v = vMin; v <= vMax + 1e-9; v += step) {
    el("line", { class: "gridline", x1: margin.left, x2: width - margin.right, y1: y(v), y2: y(v) }, svg);
    const label = el("text", { x: margin.left - 8, y: y(v) + 4, "text-anchor": "end" }, svg);
    label.textContent = NUM.format(v);
  }

  // one tick per local midnight, thinned when the chart is narrow
  const midnights = points.filter((p) => HOUR.format(new Date(p.t)) === "00:00");
  const every = Math.max(1, Math.ceil((midnights.length * 70) / (width - margin.left)));
  midnights.forEach((p, i) => {
    el("line", { class: "gridline", x1: x(p.t), x2: x(p.t), y1: margin.top, y2: height - margin.bottom }, svg);
    if (i % every === 0) {
      const label = el("text", { x: x(p.t) + 4, y: height - 8 }, svg);
      label.textContent = DAY.format(new Date(p.t));
    }
  });

  el("path", { d: bandPath(points, x, y, "lower_95_mw", "upper_95_mw"), fill: "var(--band-95)" }, svg);
  el("path", { d: bandPath(points, x, y, "lower_80_mw", "upper_80_mw"), fill: "var(--band-80)" }, svg);
  const common = { fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" };
  el("path", { ...common, d: linePath(points, x, y, "forecast_mw"), stroke: "var(--series-forecast)" }, svg);
  el("path", { ...common, d: linePath(points, x, y, "actual_mw"), stroke: "var(--series-actual)" }, svg);

  const now = Date.now();
  if (now > t0 && now < t1) {
    el("line", { class: "now", x1: x(now), x2: x(now), y1: margin.top, y2: height - margin.bottom }, svg);
    const label = el("text", { x: x(now) + 4, y: margin.top + 10 }, svg);
    label.textContent = "now";
  }

  // crosshair and tooltip, snapped to the nearest hour
  const cross = el("line", { class: "crosshair", y1: margin.top, y2: height - margin.bottom, visibility: "hidden" }, svg);
  const dotF = el("circle", { r: 4, fill: "var(--series-forecast)", stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }, svg);
  const dotA = el("circle", { r: 4, fill: "var(--series-actual)", stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }, svg);
  const hit = el("rect", { x: margin.left, y: margin.top, width: width - margin.left - margin.right, height: height - margin.top - margin.bottom, fill: "transparent" }, svg);
  const tooltip = $("tooltip");

  function show(event) {
    const box = svg.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * width;
    const t = t0 + ((px - margin.left) / (width - margin.left - margin.right)) * (t1 - t0);
    let p = points[0];
    for (const q of points) if (Math.abs(q.t - t) < Math.abs(p.t - t)) p = q;
    const cx = x(p.t);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
    dotF.setAttribute("cx", cx); dotF.setAttribute("cy", y(p.forecast_mw)); dotF.setAttribute("visibility", "visible");
    if (p.actual_mw != null) {
      dotA.setAttribute("cx", cx); dotA.setAttribute("cy", y(p.actual_mw)); dotA.setAttribute("visibility", "visible");
    } else dotA.setAttribute("visibility", "hidden");
    fillTooltip(tooltip, p);
    const card = container.closest(".card").getBoundingClientRect();
    const left = event.clientX - card.left;
    tooltip.style.left = `${Math.min(left + 14, card.width - 210)}px`;
    tooltip.style.top = `${event.clientY - card.top + 14}px`;
    tooltip.hidden = false;
  }
  function hide() {
    tooltip.hidden = true;
    for (const n of [cross, dotF, dotA]) n.setAttribute("visibility", "hidden");
  }
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerleave", hide);
}

function tooltipRow(parent, keyClass, label, value) {
  const row = document.createElement("div");
  row.className = "row";
  const key = document.createElement("span");
  key.className = `key ${keyClass}`;
  const name = document.createElement("span");
  name.textContent = label;
  const strong = document.createElement("strong");
  strong.textContent = value;
  row.append(key, name, strong);
  parent.appendChild(row);
}

function fillTooltip(tooltip, p) {
  tooltip.textContent = "";
  const when = document.createElement("div");
  when.className = "when";
  const d = new Date(p.t);
  when.textContent = `${DAY.format(d)}, ${HOUR.format(d)}`;
  tooltip.appendChild(when);
  tooltipRow(tooltip, "key-line actual", "Actual", p.actual_mw == null ? "not yet known" : mw(p.actual_mw));
  tooltipRow(tooltip, "key-line forecast", "Forecast", mw(p.forecast_mw));
  if (p.source !== "issued") tooltipRow(tooltip, "", "Source", p.source);
  if (p.lower_80_mw != null) {
    tooltipRow(tooltip, "key-band band80", "80 %", `${NUM.format(p.lower_80_mw)}–${NUM.format(p.upper_80_mw)}`);
    tooltipRow(tooltip, "key-band band95", "95 %", `${NUM.format(p.lower_95_mw)}–${NUM.format(p.upper_95_mw)}`);
  }
}

function renderTable() {
  const table = $("table");
  table.textContent = "";
  const head = table.createTHead().insertRow();
  for (const label of ["Hour (Paris)", "Actual", "Forecast", "80 % interval", "95 % interval"]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  }
  const body = table.createTBody();
  for (const p of state.points.slice().reverse()) {
    const row = body.insertRow();
    const d = new Date(p.t);
    const cells = [
      `${DAY.format(d)} ${HOUR.format(d)}`,
      p.actual_mw == null ? "–" : NUM.format(p.actual_mw),
      NUM.format(p.forecast_mw),
      p.lower_80_mw == null ? "–" : `${NUM.format(p.lower_80_mw)}–${NUM.format(p.upper_80_mw)}`,
      p.lower_95_mw == null ? "–" : `${NUM.format(p.lower_95_mw)}–${NUM.format(p.upper_95_mw)}`,
    ];
    for (const text of cells) row.insertCell().textContent = text;
  }
}

async function loadRange() {
  const days = [];
  for (let i = state.days; i >= 0; i -= 1) days.push(addDays(state.latest.target_day, -i));
  const results = await Promise.allSettled(days.slice(0, -1).map((d) => getJson(`forecast?day=${d}`)));
  const forecasts = results.filter((r) => r.status === "fulfilled").map((r) => r.value);
  forecasts.push(state.latest);
  state.points = forecasts
    .flatMap((f) => f.points.map((p) => ({ ...p, t: Date.parse(p.timestamp), source: f.source })))
    .sort((a, b) => a.t - b.t);
  const notes = [];
  const missing = results.length - forecasts.length + 1;
  if (missing) notes.push(`${missing} day(s) could not be loaded.`);
  const recomputed = forecasts.filter((f) => f.source === "recomputed").map((f) => f.target_day);
  if (recomputed.length) {
    notes.push(`Not in the archive, recomputed now by the current model, which may have been ` +
      `trained on these days: ${recomputed.join(", ")}.`);
  }
  const backtest = forecasts.filter((f) => f.source === "backtest").length;
  if (backtest) notes.push(`${backtest} day(s) before the service started come from the out-of-sample backtest.`);
  const status = $("status");
  status.hidden = notes.length === 0;
  status.textContent = notes.join(" ");
  renderChart();
  renderTable();
}

// ---------- track record ----------

function fact(list, term, value) {
  const dt = document.createElement("dt");
  dt.textContent = term;
  const dd = document.createElement("dd");
  dd.textContent = value;
  list.append(dt, dd);
}

async function renderLive() {
  const list = $("live");
  list.textContent = "";
  let result;
  try {
    result = await getJson("monitoring");
  } catch (error) {
    fact(list, "Status", error.status === 404 ? "no forecast scored yet" : "unavailable");
    return;
  }
  const labels = { ok: "ok", degraded: "degraded: error above the expected level", "insufficient data": "collecting data" };
  fact(list, "Status", labels[result.status] || result.status);
  fact(list, "Days scored", `${result.scored_days} (status needs 14)`);
  if (result.recent_days) {
    fact(list, "Period", `${result.recent_first_day} to ${result.recent_last_day}`);
    fact(list, "MAE", mw(result.recent_mae_mw));
    fact(list, "Inside 80 % interval", `${ONE.format(result.recent_coverage_80_pct)} %`);
    fact(list, "Inside 95 % interval", `${ONE.format(result.recent_coverage_95_pct)} %`);
  }
  if (result.reference_backtest_mae_mw != null) {
    fact(list, "Expected MAE (held out)", mw(result.reference_backtest_mae_mw));
  }
}

async function renderModel() {
  try {
    const model = await getJson("model");
    $("model-line").textContent =
      `Model in service: version ${model.version}, trained on ${ISO_DAY.format(new Date(model.data_start))} ` +
      `to ${ISO_DAY.format(new Date(model.data_end))}, ${model.features} features, weather source ` +
      `${model.weather || "none"}; held-out MAE ${NUM.format(model.holdout_mae_mw)} MW ` +
      `(from ${model.holdout_start}, single split).`;
  } catch {
    $("model-line").textContent = "";
  }
}

async function main() {
  try {
    state.latest = await getJson("forecast");
  } catch (error) {
    const status = $("status");
    status.hidden = false;
    status.textContent = "The forecast is unavailable right now. Please try again later.";
    return;
  }
  renderTiles(state.latest);
  await loadRange();
  renderLive();
  renderModel();
}

for (const button of document.querySelectorAll(".controls button")) {
  button.addEventListener("click", () => {
    for (const b of document.querySelectorAll(".controls button")) b.setAttribute("aria-pressed", String(b === button));
    state.days = Number(button.dataset.days);
    if (state.latest) loadRange();
  });
}

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(renderChart, 150);
});

// Narrow screens start on the shortest period: 7 days of hourly lines are too dense there.
if (window.matchMedia("(max-width: 600px)").matches) {
  state.days = 3;
  for (const b of document.querySelectorAll(".controls button")) {
    b.setAttribute("aria-pressed", String(b.dataset.days === "3"));
  }
}

main();
