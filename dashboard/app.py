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
from data_models import FrameMetrics, SignalStatus, SignalState, WeatherData, PredictionResult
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
from simulation.engine import SimulationEngine
from dashboard.components import (
    render_all_signal_badges_html,
    render_decision_history_html,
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
    .demo-banner {
        background: linear-gradient(90deg, #1e3a5f, #1e1e2e);
        border: 1px solid #89b4fa;
        border-radius: 10px;
        padding: 14px 20px;
        margin-bottom: 16px;
        color: #cdd6f4;
    }
    .demo-banner h4 { margin: 0 0 6px 0; color: #89b4fa; }
    .demo-banner p { margin: 0; font-size: 0.88em; color: #a6adc8; }
    .fps-badge {
        background: #181825;
        border-radius: 6px;
        padding: 6px 12px;
        color: #a6e3a1;
        font-family: monospace;
        font-size: 0.85em;
        display: inline-block;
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
        "decision_log": deque(maxlen=20),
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
    sim_engine    = SimulationEngine()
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
        "sim_engine":     sim_engine,
    }


def pipeline_step(components: dict, frame_counter: int) -> Optional[dict]:
    """
    Process a single frame through the full pipeline.
    Returns a dict of outputs or None if the stream is exhausted.
    """
    t0 = time.perf_counter()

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

    # Frame skip: only run heavy AI on every Nth frame
    skip = getattr(config, "FRAME_SKIP", 1)
    run_detection = (frame_counter % max(skip, 1) == 0)

    if run_detection:
        # Detect
        det_result = detector.detect(frame_data)
        # Track
        tracked_objs = tracker.update(det_result, frame_data.frame)
    else:
        # Reuse last detection — just return the previous annotated frame
        det_result = getattr(pipeline_step, "_last_det", None)
        tracked_objs = getattr(pipeline_step, "_last_tracked", [])
        if det_result is None:
            det_result = detector.detect(frame_data)
            tracked_objs = tracker.update(det_result, frame_data.frame)

    # Cache for skipped frames
    pipeline_step._last_det = det_result
    pipeline_step._last_tracked = tracked_objs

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

    # Determine active green lane
    active_green = None
    for lid, sig in all_signal_statuses.items():
        if sig.state.value == "GREEN":
            active_green = lid
            break

    # Annotate frame with signal-aware ROI overlays
    annotated = frame_data.frame.copy()
    annotated = roi_manager.draw_lanes(
        annotated,
        active_lane=active_green,
        signal_statuses=all_signal_statuses,
    )
    annotated = detector.annotate_frame(annotated, det_result)

    # Draw track IDs on top of annotated frame
    for obj in tracked_objs:
        cx, cy = int(obj.bbox.centroid[0]), int(obj.bbox.centroid[1])
        label = f"ID:{obj.track_id}"
        speed = speed_map.get(obj.track_id, 0.0)
        if speed > 0:
            label += f" {speed:.0f}km/h"
        # Dark background for readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(annotated, (cx - 2, cy - th - 4), (cx + tw + 2, cy + 2), (0, 0, 0), -1)
        cv2.putText(
            annotated, label, (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA,
        )

    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, getattr(config, "JPEG_ENCODE_QUALITY", 75)])
    frame_bytes = buf.tobytes()

    # Run simulation as a separate synthetic traffic system.
    sim_engine = components["sim_engine"]
    sim_frame, sim_metrics, sim_signal_statuses = sim_engine.step()
    _, sim_buf = cv2.imencode(".jpg", sim_frame, [cv2.IMWRITE_JPEG_QUALITY, getattr(config, "JPEG_ENCODE_QUALITY", 75)])
    sim_frame_bytes = sim_buf.tobytes()

    # Compute FPS
    elapsed = time.perf_counter() - t0
    fps = 1.0 / elapsed if elapsed > 0 else 0.0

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
                    f"{rec.get('target_state')} | "
                    f"score={rec.get('priority_score', 0):.3f} | "
                    f"{rec.get('reasoning','')[:100]}"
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
        "fps":               fps,
        "processing_ms":     elapsed * 1000,
        "sim_bytes":         sim_frame_bytes,
        "sim_metrics":       sim_metrics,
        "sim_signal_statuses": sim_signal_statuses,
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
    st.markdown("---")
    st.markdown("**Detection Config**")
    st.markdown(
        f"- Confidence: `{config.YOLO_CONFIDENCE_THRESHOLD}`  \n"
        f"- Frame Skip: `{getattr(config, 'FRAME_SKIP', 1)}`  \n"
        f"- Model: `{config.YOLO_MODEL_PATH}`"
    )
    st.markdown("---")
    st.markdown("**Simulation Config**")
    st.markdown(
        f"- Speed multiplier: `{getattr(config, 'SIMULATION_SPEED_MULTIPLIER', 1.0)}x`  \n"
        f"- Internal substeps: `{getattr(config, 'SIMULATION_SUBSTEPS_PER_FRAME', 1)}`  \n"
        f"- Sim FPS base: `{getattr(config, 'SIMULATION_FPS', 30)}`"
    )


# ─────────────────────────────────────────────
# Main Dashboard Layout
# ─────────────────────────────────────────────

st.title("🚦 Smart Traffic Management System")
st.markdown("*Real-time AI-powered adaptive signal control*")

# Demo Mode Banner
st.markdown("""
<div class="demo-banner">
    <h4>📡 Analysis &amp; Recommendation Mode</h4>
    <p>
        This system uses <b>YOLOv8 detection + DeepSORT tracking</b> to analyze real traffic footage
        in real-time. It computes optimal signal timing decisions based on vehicle counts, speeds,
        wait times, weather, and congestion predictions.
        In a production deployment, these decisions would be sent to physical traffic controllers via IoT protocols.
        The video feed shows the AI's analysis overlay — lane ROIs change color based on recommended signal states.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Top KPI row
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1_ph = kpi1.empty()
kpi2_ph = kpi2.empty()
kpi3_ph = kpi3.empty()
kpi4_ph = kpi4.empty()
kpi5_ph = kpi5.empty()

st.markdown("---")

# Middle row: real system | simulation system
col_video, col_sim = st.columns(2)

with col_video:
    st.subheader("📹 Real System")
    video_ph = st.empty()

with col_sim:
    st.subheader("🚗 Simulation System")
    sim_ph = st.empty()

st.markdown("---")

# Signal Status & Weather Row
col_sig, col_wea, col_sim_sig = st.columns([2, 1, 2])
with col_sig:
    st.subheader("🚦 Real Signal")
    signal_ph = st.empty()
    
with col_wea:
    st.subheader("🌦️ Weather")
    weather_ph = st.empty()
    
with col_sim_sig:
    st.subheader("🚦 Simulation Signal")
    sim_signal_ph = st.empty()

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

col_table, col_log, col_sim_stats = st.columns([2, 2, 2])
with col_table:
    st.subheader("🗃️ Real Lane Metrics")
    table_ph = st.empty()

with col_log:
    st.subheader("📋 Decision Log")
    log_ph = st.empty()

with col_sim_stats:
    st.subheader("📈 Simulation Metrics")
    sim_stats_ph = st.empty()


# ─────────────────────────────────────────────
# Main Loop
# ─────────────────────────────────────────────

components = get_pipeline_components()
# Open video source
if not components["video_source"]._cap:
    components["video_source"].open()

lane_ids = list(config.LANE_ROI_DEFINITIONS.keys())
frame_counter = 0

while True:
    result = pipeline_step(components, frame_counter)
    frame_counter += 1

    if result is None:
        st.warning("Video stream ended. Refresh to restart.")
        break

    # ── KPIs ────────────────────────────────────
    kpi1_ph.markdown(
        f'<div class="metric-card"><h2>{result["total_vehicles"]}</h2>'
        f'<p>Vehicles Detected</p></div>', unsafe_allow_html=True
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
    fps_val = result.get("fps", 0)
    proc_ms = result.get("processing_ms", 0)
    kpi5_ph.markdown(
        f'<div class="metric-card"><h2>{fps_val:.1f}</h2>'
        f'<p>FPS ({proc_ms:.0f}ms/frame)</p></div>', unsafe_allow_html=True
    )

    # ── Video ────────────────────────────────────
    video_ph.image(
        result["frame_bytes"],
        channels="BGR",
        use_container_width=True,
        output_format="JPEG",
    )

    # ── Signal Badges (now with vehicle counts) ──
    fm = result["frame_metrics"]
    signal_ph.markdown(
        render_all_signal_badges_html(
            result["signal_statuses"],
            lane_metrics=fm.lane_metrics if fm else None,
        ),
        unsafe_allow_html=True,
    )

    # ── Simulation Video ─────────────────────────
    sim_ph.image(
        result["sim_bytes"],
        channels="BGR",
        use_container_width=True,
        output_format="JPEG",
    )

    # ── Simulation Signals ───────────────────────
    sim_sig_objs = {}
    for lid, signal in result["sim_signal_statuses"].items():
        state_enum = getattr(SignalState, signal["state"])
        sim_sig_objs[lid] = SignalStatus(
            lane_id=lid,
            state=state_enum,
            time_remaining_seconds=signal.get("remaining_seconds", 0.0),
        )

    sim_signal_ph.markdown(
        render_all_signal_badges_html(sim_sig_objs, lane_metrics=result["sim_metrics"]),
        unsafe_allow_html=True,
    )

    # ── Simulation Analytics ─────────────────────
    import pandas as pd
    sim_df = pd.DataFrame.from_dict(result["sim_metrics"], orient="index")
    sim_df = sim_df.reset_index().rename(columns={
        "index": "Lane",
        "queue_length": "Queue",
        "avg_speed": "Avg Speed",
        "throughput": "Throughput",
        "waiting_time": "Waiting(s)",
        "total_wait_time": "Total Wait(s)",
        "avg_wait_time": "Avg Wait(s)",
        "active_vehicles": "Active",
    })
    for col in ["Avg Speed", "Waiting(s)", "Total Wait(s)", "Avg Wait(s)"]:
        if col in sim_df:
            sim_df[col] = sim_df[col].map("{:.1f}".format)
    sim_stats_ph.dataframe(sim_df, use_container_width=True, hide_index=True)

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

    # ── Decision Log (scrollable history) ────────
    if result.get("last_decision"):
        # Append to session state decision log
        if "decision_log" not in st.session_state:
            st.session_state["decision_log"] = deque(maxlen=20)
        log = st.session_state["decision_log"]
        # Only add if different from the last entry
        if not log or log[-1] != result["last_decision"]:
            log.append(result["last_decision"])
        log_ph.markdown(
            render_decision_history_html(list(log)),
            unsafe_allow_html=True,
        )

    time.sleep(refresh_ms / 1000.0)
