import { $, NUM, HOUR, LONG_DAY, STAMP, ONE, mw } from "./format.js";
import { getJson } from "./api.js";
import { renderChart, renderTable } from "./chart.js";

const state = { days: 6, latest: null, points: [] };
const SOURCES = {
  issued: "archived as issued",
  backtest: "from the out-of-sample backtest",
  recomputed: "recomputed now, not in the archive",
};

function addDays(isoDay, n) {
  const d = new Date(`${isoDay}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}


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

const cache = new Map();
let activeRange;
async function loadRange() {
  activeRange?.abort();
  activeRange = new AbortController();
  const { signal } = activeRange;
  $("status").hidden = false;
  $("status").textContent = "Loading hourly forecasts…";
  $("retry").hidden = true;
  state.points = [];
  renderChart([]);
  $("table").replaceChildren();
  const days = [];
  for (let i = state.days; i >= 0; i -= 1) days.push(addDays(state.latest.target_day, -i));
  const results = await Promise.allSettled(days.slice(0, -1).map(async d => {
    const entry = cache.get(d);
    if (entry && Date.now() - entry.time < 60000) return entry.data;
    const data = await getJson(`forecast?day=${d}`, signal);
    if (!data.points.length) throw new Error("Empty day");
    if (!signal.aborted) cache.set(d, { data, time: Date.now() });
    return data;
  }));
  if (signal.aborted) return;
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
  $("retry").hidden = !missing;
  renderChart(state.points);
  if (details.open) renderTable(state.points);
}

async function main() {
  $("retry").hidden = true;
  $("status").hidden = false;
  $("status").textContent = "Loading hourly forecasts…";
  try {
    state.latest = await getJson("forecast");
    if (!state.latest.points.length) throw new Error("empty");
  } catch (error) {
    state.latest = null;
    for (const id of ["peak-value", "energy-value", "issued-value"]) $(id).textContent = "Unavailable";
    $("peak-day").textContent = "latest day";
    $("retry").hidden = false;
    const status = $("status");
    status.hidden = false;
    status.textContent = error.name === "TimeoutError" ? "The forecast request timed out." : error.message === "empty" ? "No hourly forecast is available for this day." : "The forecast is currently unavailable.";
    return;
  }
  renderTiles(state.latest);
  await loadRange();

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
  resizeTimer = setTimeout(() => renderChart(state.points), 150);
});

// Narrow screens start on the shortest period: 7 days of hourly lines are too dense there.
if (window.matchMedia("(max-width: 600px)").matches) {
  state.days = 3;
  for (const b of document.querySelectorAll(".controls button")) {
    b.setAttribute("aria-pressed", String(b.dataset.days === "3"));
  }
}

const details = document.querySelector(".table-view");
details.addEventListener("toggle", () => {
  if (details.open && !$("table").rows.length) renderTable(state.points);
});
$("retry").addEventListener("click", () => state.latest ? loadRange() : main());
function followLegacyLink() {
  const target = { "#track-record": "track-record.html", "#method": "method.html" }[location.hash];
  if (target) location.replace(target);
  return Boolean(target);
}
window.addEventListener("hashchange", followLegacyLink);
if (!followLegacyLink()) main();
