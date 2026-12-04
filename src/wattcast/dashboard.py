"""Streamlit dashboard (requires the `dashboard` extra).

Temporary: a lighter web page replaces it in a later step.

Run: streamlit run src/wattcast/dashboard.py
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
LOCAL_TZ = "Europe/Paris"

st.set_page_config(page_title="WattCast", page_icon="⚡", layout="wide")


@st.cache_data(ttl=300)
def call(route: str, **params: Any) -> Any:
    response = requests.get(f"{API}{route}", params=params, timeout=30)
    if response.status_code not in (200, 503):
        response.raise_for_status()
    return response.json()


def to_frame(points: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(points)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.tz_convert(LOCAL_TZ)
    return frame


st.title("⚡ WattCast — Grand Est electricity consumption")
st.caption(
    "RTE eCO2mix data via ODRÉ (Licence Ouverte) · day-ahead forecast · not affiliated with RTE"
)

try:
    health = call("/health")
except Exception as error:
    st.error(f"API unreachable at {API} ({error})")
    st.stop()

if health.get("status") != "ok":
    st.warning(f"Stale data: the last observed hour ended {health.get('data_age_hours')} h ago.")

days = st.sidebar.slider("History shown (days)", 1, 30, 7)
if st.sidebar.button("Refresh"):
    st.cache_data.clear()
    st.rerun()

history = to_frame(call("/history", hours=days * 24))
forecast = call("/forecast")
points = pd.DataFrame(forecast["points"])
points["timestamp"] = pd.to_datetime(points["timestamp"]).dt.tz_convert(LOCAL_TZ)

peak_row = points.iloc[int(points["forecast_mw"].to_numpy().argmax())]
columns = st.columns(4)
columns[0].metric("Latest observation", f"{history['consumption_mw'].iloc[-1]:,.0f} MW")
columns[1].metric(f"Forecast peak, {forecast['target_day']}", f"{peak_row['forecast_mw']:,.0f} MW")
columns[2].metric("Peak time", peak_row["timestamp"].strftime("%H:00"))
columns[3].metric("Data age", f"{health['data_age_hours']:.1f} h")
if not forecast["complete_inputs"]:
    st.warning("Some data was missing at issue time: this forecast is degraded.")

figure = go.Figure()
figure.add_trace(
    go.Scatter(
        x=history["timestamp"],
        y=history["consumption_mw"],
        name="Observed",
        line={"color": "#1f77b4", "width": 2},
    )
)
figure.add_trace(
    go.Scatter(
        x=points["timestamp"],
        y=points["forecast_mw"],
        name=f"Day-ahead forecast for {forecast['target_day']}",
        line={"color": "#ff7f0e", "width": 2, "dash": "dash"},
    )
)
figure.update_layout(
    height=480,
    hovermode="x unified",
    yaxis_title="Consumption (MW)",
    legend={"orientation": "h", "y": 1.1},
    margin={"t": 40, "b": 20},
)
st.plotly_chart(figure, use_container_width=True)
st.caption(f"Issued {forecast['issued_at']} (UTC), 12:00 Paris time the day before.")
