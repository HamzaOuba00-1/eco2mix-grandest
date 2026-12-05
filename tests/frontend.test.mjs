import test from "node:test";
import assert from "node:assert/strict";
import { validForecast, getJson } from "../src/wattcast/web/api.js";

const point = {timestamp: "2026-12-04T23:00:00Z", forecast_mw: 5400, actual_mw: null};
const forecast = {target_day: "2026-12-05", issued_at: "2026-12-04T11:00:00Z", model_version: "v1",
  complete_inputs: true, source: "issued", points: [point]};

test("Paris local day includes the previous UTC evening", () => {
  assert.ok(validForecast(forecast, "2026-12-05"));
  assert.equal(validForecast(forecast, "2026-12-04"), false);
});
test("rejects mixed days, duplicate hours and malformed measurements", () => {
  for (const points of [[point, point], [{...point, actual_mw: "7000"}], [{...point, forecast_mw: Infinity}],
    [{...point, timestamp: "2026-12-05T23:00:00Z"}]]) {
    assert.equal(validForecast({...forecast, points}), false);
  }
});
test("empty day can be distinguished from a malformed response", () => {
  assert.ok(validForecast({...forecast, points: []}));
  assert.equal(validForecast({...forecast, points: null}), false);
});
test("preserves HTTP status and rejects malformed monitoring results", async t => {
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(null, {status: 404}));
  await assert.rejects(getJson("monitoring"), {status: 404});
  fetch.mock.mockImplementation(async () => Response.json({status: "ok"}));
  await assert.rejects(getJson("monitoring"), /Invalid response/);
});
test("rejects model metadata without training dates", async t => {
  t.mock.method(globalThis, "fetch", async () => Response.json({version: "v1"}));
  await assert.rejects(getJson("model"), /Invalid response/);
});
