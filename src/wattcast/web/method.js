import { $, NUM, ISO_DAY } from "./format.js";
import { getJson } from "./api.js";

async function renderModel() {
  try {
    const model = await getJson("model");
    $("model-line").textContent =
      `Model in service: version ${model.version}, trained on ${ISO_DAY.format(new Date(model.data_start))} ` +
      `to ${ISO_DAY.format(new Date(model.data_end))}, ${model.features} features, weather source ` +
      `${model.weather || "none"}; held-out MAE ${NUM.format(model.holdout_mae_mw)} MW ` +
      `(from ${model.holdout_start}, single split).`;
  } catch {
    $("model-line").textContent = "Model details are currently unavailable.";
  }
}

renderModel();
