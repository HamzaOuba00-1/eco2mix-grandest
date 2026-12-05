import { $, mw, ONE } from "./format.js";
import { getJson } from "./api.js";

function fact(list, term, value) {
  const dt = document.createElement("dt");
  dt.textContent = term;
  const dd = document.createElement("dd");
  dd.textContent = value;
  list.append(dt, dd);
}

async function renderLive() {
  const list = $("live");

  let result;
  try {
    result = await getJson("monitoring");
  } catch (error) {
    list.replaceChildren();
    fact(list, "Status", error.status === 404 ? "no forecast scored yet" : "unavailable");
    return;
  }
  list.replaceChildren();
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

renderLive();
