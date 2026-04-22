"""
dashboard/components.py — Reusable Streamlit UI Component Helpers

Provides signal badge rendering, ROI overlay drawing,
and Plotly chart builders for the live dashboard.
"""

from __future__ import annotations

import numpy as np
import cv2
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional

from data_models import (
    SignalState, SignalStatus, LaneMetrics, FlowState,
    WeatherData, PredictionResult,
)


# ─────────────────────────────────────────────
# Signal Badge
# ─────────────────────────────────────────────

SIGNAL_COLORS = {
    SignalState.GREEN:  "#00e676",
    SignalState.YELLOW: "#ffea00",
    SignalState.RED:    "#ff1744",
}

FLOW_STATE_EMOJIS = {
    FlowState.FREE:      "🟢",
    FlowState.MODERATE:  "🟡",
    FlowState.CONGESTED: "🔴",
    FlowState.UNKNOWN:   "⚪",
}

WEATHER_EMOJIS = {
    "clear":        "☀️",
    "clouds":       "☁️",
    "rain":         "🌧️",
    "drizzle":      "🌦️",
    "thunderstorm": "⛈️",
    "snow":         "❄️",
    "mist":         "🌫️",
    "fog":          "🌫️",
    "haze":         "🌫️",
    "smoke":        "💨",
    "default":      "🌡️",
}


def render_signal_badge_html(
    lane_id: str,
    status: SignalStatus,
    lane_metric: Optional[object] = None,
) -> str:
    """Return an HTML string for a colored signal badge with vehicle count."""
    color = SIGNAL_COLORS.get(status.state, "#888888")
    time_str = f"{status.time_remaining_seconds:.0f}s"
    count_str = ""
    flow_str = ""
    if lane_metric:
        vehicle_count = _read_lane_metric_value(lane_metric, "vehicle_count", "active_vehicles")
        flow_state = _read_lane_metric_value(lane_metric, "flow_state")
        if vehicle_count is not None:
            count_str = f'<div style="font-size:0.85em">🚗 {vehicle_count} vehicles</div>'
        if flow_state is not None:
            if isinstance(flow_state, str):
                flow_state = getattr(FlowState, flow_state, FlowState.UNKNOWN)
            emoji = FLOW_STATE_EMOJIS.get(flow_state, "⚪")
            flow_str = f'<div style="font-size:0.75em">{emoji} {flow_state.value}</div>'
    return (
        f'<div style="display:inline-block;padding:10px 18px;border-radius:10px;'
        f'background:{color};color:#000;font-weight:bold;margin:4px;text-align:center;'
        f'min-width:120px;box-shadow:0 2px 8px {color}44;">'
        f'<div style="font-size:1.15em">{lane_id}</div>'
        f'<div style="font-size:0.9em">{status.state.value} · {time_str}</div>'
        f'{count_str}{flow_str}'
        f'</div>'
    )


def _read_lane_metric_value(lane_metric: object, *keys: str):
    if isinstance(lane_metric, dict):
        for key in keys:
            if key in lane_metric:
                return lane_metric[key]
        return None

    for key in keys:
        if hasattr(lane_metric, key):
            return getattr(lane_metric, key)
    return None


def render_all_signal_badges_html(
    statuses: Dict[str, SignalStatus],
    lane_metrics: Optional[Dict[str, LaneMetrics]] = None,
) -> str:
    """Render all lane signal badges into one HTML block."""
    lane_metrics = lane_metrics or {}
    badges = [
        render_signal_badge_html(lid, s, lane_metrics.get(lid))
        for lid, s in statuses.items()
    ]
    return '<div style="display:flex;flex-wrap:wrap;gap:6px;">' + "".join(badges) + "</div>"


def render_decision_history_html(decisions: list) -> str:
    """Render a scrollable list of recent signal decisions."""
    if not decisions:
        return '<div class="decision-log">No decisions yet…</div>'
    items = []
    for i, entry in enumerate(reversed(decisions)):
        bg = "#1a1a2e" if i % 2 == 0 else "#16162a"
        items.append(
            f'<div style="padding:6px 10px;background:{bg};border-radius:4px;'
            f'margin-bottom:3px;font-size:0.80em;color:#a6e3a1;font-family:monospace;">'
            f'{entry}</div>'
        )
    return (
        '<div style="max-height:250px;overflow-y:auto;background:#181825;'
        'border-left:3px solid #89b4fa;border-radius:6px;padding:8px;">'
        + "".join(items)
        + "</div>"
    )


# ─────────────────────────────────────────────
# Lane Metrics Table
# ─────────────────────────────────────────────

def lane_metrics_to_dataframe(lane_metrics: Dict[str, LaneMetrics]):
    """Convert lane_metrics dict to a pandas DataFrame for st.dataframe()."""
    import pandas as pd
    rows = []
    for lid, lm in lane_metrics.items():
        rows.append({
            "Lane": lid,
            "Vehicles": lm.vehicle_count,
            "Avg Speed (km/h)": round(lm.avg_speed_kmh, 1),
            "Flow State": f"{FLOW_STATE_EMOJIS.get(lm.flow_state, '?')} {lm.flow_state.value}",
            "Occupancy %": f"{lm.occupancy_ratio * 100:.1f}%",
            "Emergency 🚨": "YES" if lm.emergency_vehicle_present else "—",
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Vehicle Count Chart
# ─────────────────────────────────────────────

def build_vehicle_count_chart(
    history_records: List[dict],
    lane_ids: List[str],
) -> go.Figure:
    """
    Build a Plotly line chart of vehicle counts per lane over time.
    `history_records` is a list of FrameMetrics.to_dict() outputs.
    """
    fig = go.Figure()

    CHART_COLORS = ["#00e5ff", "#69ff47", "#ff6d00", "#e040fb"]

    for i, lane_id in enumerate(lane_ids):
        timestamps, counts = [], []
        for rec in history_records:
            lane_data = rec.get("lanes", {}).get(lane_id)
            if lane_data:
                timestamps.append(rec["timestamp"])
                counts.append(lane_data["vehicle_count"])

        color = CHART_COLORS[i % len(CHART_COLORS)]
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=counts,
            mode="lines",
            name=lane_id,
            line=dict(color=color, width=2),
        ))

    fig.update_layout(
        title="Vehicle Count per Lane",
        xaxis_title="Time",
        yaxis_title="Vehicles",
        template="plotly_dark",
        height=280,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", y=-0.25),
    )
    return fig


# ─────────────────────────────────────────────
# Prediction Chart
# ─────────────────────────────────────────────

def build_prediction_chart(
    predictions: Dict[str, PredictionResult],
    current_metrics: Dict[str, LaneMetrics],
) -> go.Figure:
    """Bar chart comparing current vehicle counts with predictions."""
    lane_ids = list(predictions.keys())
    current_counts  = [current_metrics.get(lid).vehicle_count if current_metrics.get(lid) else 0
                       for lid in lane_ids]
    predicted_counts = [predictions[lid].predicted_vehicle_count for lid in lane_ids]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Current", x=lane_ids, y=current_counts,
                         marker_color="#00e5ff"))
    fig.add_trace(go.Bar(name="Predicted", x=lane_ids, y=predicted_counts,
                         marker_color="#ff6d00", opacity=0.75))

    fig.update_layout(
        title="Traffic Prediction (current vs forecast)",
        barmode="group",
        template="plotly_dark",
        height=260,
        margin=dict(l=0, r=0, t=30, b=0),
    )
    return fig


# ─────────────────────────────────────────────
# Weather Card
# ─────────────────────────────────────────────

def render_weather_card_html(weather: WeatherData) -> str:
    emoji = WEATHER_EMOJIS.get(weather.condition, WEATHER_EMOJIS["default"])
    return (
        f'<div style="background:#1e1e2e;border-radius:10px;padding:12px;color:#cdd6f4;">'
        f'<h4 style="margin:0">{emoji} Weather · {weather.condition.title()}</h4>'
        f'<p style="margin:4px 0;font-size:0.85em;color:#a6adc8;">{weather.description.title()}</p>'
        f'<table style="width:100%;font-size:0.85em;border-collapse:collapse;">'
        f'<tr><td>🌡️ Temp</td><td><b>{weather.temperature_c:.1f}°C</b></td></tr>'
        f'<tr><td>💧 Humidity</td><td><b>{weather.humidity_pct:.0f}%</b></td></tr>'
        f'<tr><td>💨 Wind</td><td><b>{weather.wind_speed_mps:.1f} m/s</b></td></tr>'
        f'<tr><td>👁️ Visibility</td><td><b>{weather.visibility_m/1000:.1f} km</b></td></tr>'
        f'<tr><td>⏱️ Signal multiplier</td><td><b>{weather.multiplier:.2f}×</b></td></tr>'
        f'</table></div>'
    )
