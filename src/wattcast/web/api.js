const validDate = value => typeof value === "string" && Number.isFinite(Date.parse(value));
const day = value => /^\d{4}-\d\d-\d\d$/.test(value) && validDate(value);
const number = Number.isFinite;
const intervals = ["lower_80_mw", "upper_80_mw", "lower_95_mw", "upper_95_mw", "actual_mw"];
const parisDay = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/Paris" });

export function validForecast(data, expectedDay) {
  return data && day(data.target_day) && (!expectedDay || expectedDay === data.target_day)
    && validDate(data.issued_at) && typeof data.model_version === "string"
    && typeof data.complete_inputs === "boolean" && typeof data.source === "string"
    && Array.isArray(data.points) && data.points.length <= 25
    && data.points.every(p => p && validDate(p.timestamp) && number(p.forecast_mw)
      && parisDay.format(new Date(p.timestamp)) === data.target_day
      && intervals.every(key => p[key] == null || number(p[key])))
    && new Set(data.points.map(p => Date.parse(p.timestamp))).size === data.points.length;
}

const validators = {
  forecast: validForecast,
  monitoring: d => d && typeof d.status === "string" && Number.isInteger(d.scored_days)
    && Number.isInteger(d.recent_days) && (d.reference_backtest_mae_mw == null || number(d.reference_backtest_mae_mw))
    && (!d.recent_days || (day(d.recent_first_day) && day(d.recent_last_day)
      && [d.recent_mae_mw, d.recent_coverage_80_pct, d.recent_coverage_95_pct].every(number))),
  model: d => d && typeof d.version === "string" && validDate(d.data_start) && validDate(d.data_end)
    && validDate(d.holdout_start) && Number.isInteger(d.features) && number(d.holdout_mae_mw)
    && (d.weather == null || typeof d.weather === "string"),
};

export async function getJson(path, signal) {
  const [route, query] = path.split("?");
  const timeout = AbortSignal.timeout(20000);
  const response = await fetch(path, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    headers: { Accept: "application/json" }, redirect: "error" });
  if (!response.ok) throw Object.assign(new Error("Service unavailable"), { status: response.status });
  const data = await response.json();
  if (!validators[route](data, new URLSearchParams(query).get("day"))) throw new Error("Invalid response");
  return data;
}
