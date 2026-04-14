"""
dashboard/app.py — Streamlit Live Traffic Management Dashboard

Runs the full pipeline inside the Streamlit event loop.
Displays live video feed, lane metrics, signal status, prediction charts,
weather info, and decision reasoning log.

Usage:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
import os
import time
import json
import threading
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional

import cv2
import numpy as np
import streamlit as st

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from data_models import FrameMetrics, SignalStatus, WeatherData, PredictionResult
from vision_engine.video_source import VideoSource
from vision_engine.detector import VehicleDetector
from vision_engine.roi_manager import ROIManager
from tracking_engine.tracker import VehicleTracker
from traffic_metrics.speed_estimator import SpeedEstimator
from traffic_metrics.lane_analyzer import LaneAnalyzer
from traffic_metrics.metrics_stream import MetricsStream
from prediction_engine.history_buffer import HistoryBuffer
from prediction_engine.traffic_predictor import TrafficPredictor
from coordination_engine.network_coordinator import NetworkCoordinator
from dashboard.components import (
    render_all_signal_badges_html,
    lane_metrics_to_dataframe,
    build_vehicle_count_chart,
    build_prediction_chart,
    render_weather_card_html,
)


# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Smart Traffic Management System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark theme CSS
st.markdown("""
<style>
    .main { background-color: #0e0e1a; }
    .stDataFrame { border-radius: 8px; }
    h1,h2,h3,h4 { color: #cdd6f4; }
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        color: #cdd6f4;
    }
    .decision-log {
        background: #181825;
        border-left: 3px solid #89b4fa;
        border-radius: 6px;
        padding: 8px 12px;
        font-family: monospace;
        font-size: 0.80em;
        color: #a6e3a1;
        max-height: 200px;
        overflow-y: auto;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Shared State (session_state)
# ─────────────────────────────────────────────

def _init_session_state():
    defaults = {
        "running": False,
        "frame_bytes": None,
        "latest_frame_metrics": None,
        "signal_statuses": {},
        "weather": None,
        "predictions": {},
        "metrics_history": deque(maxlen=120),
        "decision_log": deque(maxlen=50),
        "frame_count": 0,
        "total_vehicles_seen": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session_state()


# ─────────────────────────────────────────────
# Pipeline (runs in a background thread)
# ─────────────────────────────────────────────

@st.cache_resource
def get_pipeline_components():
    """Build and cache all pipeline components (singleton per session)."""
    roi_manager   = ROIManager()
    speed_est     = SpeedEstimator()
    lane_analyzer = LaneAnalyzer(roi_manager, speed_est)
    metrics_stream = MetricsStream()
    history_buffer = HistoryBuffer()
    predictor     = TrafficPredictor(history_buffer)
    coordinator   = NetworkCoordinator()
    detector      = VehicleDetector()
    tracker       = VehicleTracker()
    video_source  = VideoSource(loop=True)
    return {
        "roi_manager":    roi_manager,
        "speed_est":      speed_est,
        "lane_analyzer":  lane_analyzer,
        "metrics_stream": metrics_stream,
        "history_buffer": history_buffer,
        "predictor":      predictor,
        "coordinator":    coordinator,
        "detector":       detector,
        "tracker":        tracker,
        "video_source":   video_source,
    }


def pipeline_step(components: dict) -> Optional[dict]:
    """
    Process a single frame through the full pipeline.
    Returns a dict of outputs or None if the stream is exhausted.
    """
    vs = components["video_source"]
    frame_data = vs.read_single_frame()
    if frame_data is None:
        return None

    detector      = components["detector"]
    tracker       = components["tracker"]
    speed_est     = components["speed_est"]
    lane_analyzer = components["lane_analyzer"]
    metrics_stream = components["metrics_stream"]
    history_buffer = components["history_buffer"]
    predictor     = components["predictor"]
    coordinator   = components["coordinator"]
    roi_manager   = components["roi_manager"]

    # Detect
    det_result = detector.detect(frame_data)

    # Track
    tracked_objs = tracker.update(det_result, frame_data.frame)

    # Speed estimate
    ppm_map = {
        lid: roi_manager.get_pixel_per_meter(lid)
        for lid in roi_manager.lane_ids
    }
    speed_map = speed_est.update(tracked_objs, ppm_map)
    speed_est.purge_stale([obj.track_id for obj in tracked_objs])

    # Lane analysis
    frame_metrics = lane_analyzer.analyze(
        tracked_objs, frame_data.frame_index, frame_data.timestamp, speed_map
    )
    metrics_stream.push(frame_metrics)
    history_buffer.push(frame_metrics)

    # Prediction
    predictor.update()
    predictions = predictor.predict()

    # Decision (both junctions share the same frame_metrics for this demo)
    all_signal_statuses = {}
    for jid in coordinator.junction_ids:
        coordinator.step(jid, frame_metrics, predictions)
        ctrl = coordinator.get_controller(jid)
        all_signal_statuses.update(ctrl.get_signal_statuses())

    # Weather
    ctrl_a = coordinator.get_controller(coordinator.junction_ids[0])
    weather = ctrl_a.get_current_weather()

    # Annotate frame
    annotated = frame_data.frame.copy()
    annotated = roi_manager.draw_lanes(annotated)
    annotated = detector.annotate_frame(annotated, det_result)
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    frame_bytes = buf.tobytes()

    # Decision log tail
    signal_log_path = Path(config.SIGNAL_LOG_FILE)
    last_decision = ""
    if signal_log_path.exists():
        lines = signal_log_path.read_text().splitlines()
        if lines:
            try:
                rec = json.loads(lines[-1])
                last_decision = (
                    f"[{rec.get('junction_id')}] {rec.get('lane_id')} → "
                    f"{rec.get('target_state')} | {rec.get('reasoning','')[:120]}"
                )
            except Exception:
                pass

    return {
        "frame_bytes":       frame_bytes,
        "frame_metrics":     frame_metrics,
        "signal_statuses":   all_signal_statuses,
        "weather":           weather,
        "predictions":       predictions,
        "history_records":   metrics_stream.all_as_dicts(),
        "last_decision":     last_decision,
        "frame_count":       frame_data.frame_index,
        "total_vehicles":    sum(
            lm.vehicle_count for lm in frame_metrics.lane_metrics.values()
        ),
    }


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/fluency/100/traffic-light.png", width=60)
    st.title("🚦 Traffic Control")
    st.markdown("---")
    st.subheader("⚙️ Settings")
    refresh_ms = st.slider("Refresh interval (ms)", 200, 2000,
                           config.DASHBOARD_REFRESH_RATE_MS, step=100)
    st.markdown("---")
    st.subheader("📹 Video Source")
    st.code(config.VIDEO_SOURCE, language="text")
    st.markdown("---")
    st.markdown("**Junctions**")
    for jid, jcfg in config.JUNCTION_DEFINITIONS.items():
        st.markdown(f"• `{jid}`: {jcfg['lanes']}")
    st.markdown("---")
    st.markdown("**Priority Weights**")
    st.markdown(
        f"- Count: `{config.PRIORITY_WEIGHT_VEHICLE_COUNT}`  \n"
        f"- Speed: `{config.PRIORITY_WEIGHT_INVERSE_SPEED}`  \n"
        f"- Wait:  `{config.PRIORITY_WEIGHT_WAITING_TIME}`"
    )


# ─────────────────────────────────────────────
# Main Dashboard Layout
# ─────────────────────────────────────────────

st.title("🚦 Smart Traffic Management System")
st.markdown("*Real-time AI-powered adaptive signal control*")
st.markdown("---")

# Top KPI row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1_ph = kpi1.empty()
kpi2_ph = kpi2.empty()
kpi3_ph = kpi3.empty()
kpi4_ph = kpi4.empty()

st.markdown("---")

# Middle row: video | signals | weather
col_video, col_right = st.columns([3, 2])

with col_video:
    st.subheader("📹 Live Feed")
    video_ph = st.empty()

with col_right:
    st.subheader("🚦 Signal Status")
    signal_ph = st.empty()
    st.markdown("---")
    st.subheader("🌦️ Weather")
    weather_ph = st.empty()

st.markdown("---")

# Bottom row: count chart | prediction | lane table
col_chart, col_pred = st.columns(2)
with col_chart:
    st.subheader("📊 Vehicle Counts")
    count_chart_ph = st.empty()

with col_pred:
    st.subheader("🔮 Congestion Forecast")
    pred_chart_ph = st.empty()

st.markdown("---")

col_table, col_log = st.columns([3, 2])
with col_table:
    st.subheader("🗃️ Lane Metrics")
    table_ph = st.empty()

with col_log:
    st.subheader("📋 Decision Log")
    log_ph = st.empty()


# ─────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────

components = get_pipeline_components()
# Open video source
if not components["video_source"]._cap:
    components["video_source"].open()

lane_ids = list(config.LANE_ROI_DEFINITIONS.keys())

while True:
    result = pipeline_step(components)
    if result is None:
        st.warning("Video stream ended. Refresh to restart.")
        break

    # ── KPIs ────────────────────────────────────
    kpi1_ph.markdown(
        f'<div class="metric-card"><h2>{result["total_vehicles"]}</h2>'
        f'<p>Total Vehicles</p></div>', unsafe_allow_html=True
    )
    active_greens = sum(
        1 for s in result["signal_statuses"].values()
        if s.state.value == "GREEN"
    )
    kpi2_ph.markdown(
        f'<div class="metric-card"><h2>{active_greens}</h2>'
        f'<p>Active Green Lanes</p></div>', unsafe_allow_html=True
    )
    kpi3_ph.markdown(
        f'<div class="metric-card"><h2>{result["frame_count"]}</h2>'
        f'<p>Frames Processed</p></div>', unsafe_allow_html=True
    )
    weather = result.get("weather")
    mult_str = f"{weather.multiplier:.2f}×" if weather else "—"
    kpi4_ph.markdown(
        f'<div class="metric-card"><h2>{mult_str}</h2>'
        f'<p>Signal Multiplier</p></div>', unsafe_allow_html=True
    )

    # ── Video ────────────────────────────────────
    video_ph.image(
        result["frame_bytes"],
        channels="BGR",
        use_container_width=True,
        output_format="JPEG",
    )

    # ── Signal Badges ────────────────────────────
    signal_ph.markdown(
        render_all_signal_badges_html(result["signal_statuses"]),
        unsafe_allow_html=True,
    )

    # ── Weather ──────────────────────────────────
    if weather:
        weather_ph.markdown(
            render_weather_card_html(weather),
            unsafe_allow_html=True,
        )

    # ── Count Chart ──────────────────────────────
    if result["history_records"]:
        count_chart_ph.plotly_chart(
            build_vehicle_count_chart(result["history_records"], lane_ids),
            use_container_width=True,
            key=f"count_chart_{result['frame_count']}",
        )

    # ── Prediction Chart ─────────────────────────
    preds = result.get("predictions", {})
    fm = result["frame_metrics"]
    if preds and fm:
        pred_chart_ph.plotly_chart(
            build_prediction_chart(preds, fm.lane_metrics),
            use_container_width=True,
            key=f"pred_chart_{result['frame_count']}",
        )

    # ── Lane Table ───────────────────────────────
    if fm:
        df = lane_metrics_to_dataframe(fm.lane_metrics)
        table_ph.dataframe(df, use_container_width=True, hide_index=True)

    # ── Decision Log ─────────────────────────────
    if result.get("last_decision"):
        log_ph.markdown(
            f'<div class="decision-log">{result["last_decision"]}</div>',
            unsafe_allow_html=True,
        )

    time.sleep(refresh_ms / 1000.0)
