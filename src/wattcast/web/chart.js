import { $, NUM, DAY, HOUR, mw } from "./format.js";
const SVG_NS = "http://www.w3.org/2000/svg";

function niceStep(range, target) {
  const raw = Math.max(1, range) / target;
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
  let previous;
  for (const p of points) {
    if (p.t - previous > 3600000) open = false;
    previous = p.t;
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
    if (run.length && p.t - run.at(-1).t > 3600000) { runs.push(run); run = []; }
    if (p[low] == null || p[high] == null) { if (run.length) runs.push(run); run = []; } else run.push(p);
  }
  if (run.length) runs.push(run);
  return runs.map((r) => {
    const top = r.map((p) => `${x(p.t).toFixed(1)},${y(p[high]).toFixed(1)}`);
    const bottom = r.slice().reverse().map((p) => `${x(p.t).toFixed(1)},${y(p[low]).toFixed(1)}`);
    return `M${top.join("L")}L${bottom.join("L")}Z`;
  }).join("");
}

export function renderChart(points) {
  const container = $("chart");
  container.textContent = "";
  $("tooltip").hidden = true;
  if (!points.length) return;

  const width = container.clientWidth;
  const height = container.clientHeight;
  const margin = { top: 12, right: 12, bottom: 28, left: 56 };
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" }, container);

  const t0 = points[0].t;
  const t1 = points[points.length - 1].t;
  const values = points.flatMap((p) => [p.lower_80_mw, p.upper_80_mw, p.lower_95_mw, p.upper_95_mw, p.forecast_mw, p.actual_mw]).filter((v) => v != null);
  const step = niceStep(Math.max(...values) - Math.min(...values), 5);
  const vMin = Math.floor(Math.min(...values) / step) * step;
  const vMax = Math.max(vMin + step, Math.ceil(Math.max(...values) / step) * step);
  const x = (t) => margin.left + ((t - t0) / Math.max(1, t1 - t0)) * (width - margin.left - margin.right);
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
  el("path", { ...common, d: linePath(points, x, y, "actual_mw"), "stroke-dasharray": "5 3", stroke: "var(--series-actual)" }, svg);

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

export function renderTable(points) {
  const table = $("table");
  table.textContent = "";
  const head = table.createTHead().insertRow();
  for (const label of ["Hour (Paris)", "Actual", "Forecast", "80 % interval", "95 % interval"]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  }
  const body = table.createTBody();
  for (const p of points.slice().reverse()) {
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

