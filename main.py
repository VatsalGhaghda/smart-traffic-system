"""
main.py — Smart Traffic Management System — Pipeline Entry Point

Runs in one of two modes:
  --mode headless   : frame-by-frame loop with console JSON output (no GUI)
  --mode dashboard  : launch Streamlit dashboard (calls `streamlit run`)

Usage:
  python main.py --mode headless --source data/sample_traffic.mp4
  python main.py --mode dashboard
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import subprocess
from pathlib import Path
from loguru import logger

import config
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


# ─────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────

logger.remove()
logger.add(sys.stderr, level=config.LOG_LEVEL, colorize=True,
           format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
logger.add(str(Path(config.LOGS_DIR) / "system.log"), rotation="10 MB", level="DEBUG")


# ─────────────────────────────────────────────
# Headless Pipeline
# ─────────────────────────────────────────────

def run_headless(source: str) -> None:
    """
    Run the full AI pipeline without a GUI.
    Prints JSON metrics to stdout each cycle.
    Press Ctrl+C to stop.
    """
    logger.info(f"Starting headless pipeline — source: {source}")

    # Build components
    roi_manager   = ROIManager()
    speed_est     = SpeedEstimator()
    lane_analyzer = LaneAnalyzer(roi_manager, speed_est)
    metrics_stream = MetricsStream()
    history_buffer = HistoryBuffer()
    predictor     = TrafficPredictor(history_buffer)
    coordinator   = NetworkCoordinator()
    detector      = VehicleDetector()
    tracker       = VehicleTracker()
    sim_engine    = SimulationEngine()

    frame_count = 0
    with VideoSource(source=source, loop=False) as vs:
        for frame_data in vs.stream():
            t0 = time.perf_counter()

            # ── Vision ────────────────────────────────────────────
            det_result = detector.detect(frame_data)

            # ── Tracking ──────────────────────────────────────────
            tracked_objs = tracker.update(det_result, frame_data.frame)

            # ── Speed + Lane Metrics ───────────────────────────────
            ppm_map = {
                lid: roi_manager.get_pixel_per_meter(lid)
                for lid in roi_manager.lane_ids
            }
            speed_map = speed_est.update(tracked_objs, ppm_map)
            speed_est.purge_stale([obj.track_id for obj in tracked_objs])

            frame_metrics = lane_analyzer.analyze(
                tracked_objs, frame_data.frame_index, frame_data.timestamp, speed_map
            )
            metrics_stream.push(frame_metrics)
            history_buffer.push(frame_metrics)

            # ── Prediction ────────────────────────────────────────
            predictor.update()
            predictions = predictor.predict() if frame_count % 10 == 0 else {}

            # ── Decision / Coordination ───────────────────────────
            for jid in coordinator.junction_ids:
                coordinator.step(jid, frame_metrics, predictions)

            # ── Output ────────────────────────────────────────────
            elapsed_ms = (time.perf_counter() - t0) * 1000
            real_output = frame_metrics.to_dict()
            real_output["processing_ms"] = round(elapsed_ms, 1)
            real_output["predictions"] = {
                lid: pred.to_dict() for lid, pred in predictions.items()
            }

            # Print signal statuses
            all_signals = {}
            for jid in coordinator.junction_ids:
                ctrl = coordinator.get_controller(jid)
                for lid, status in ctrl.get_signal_statuses().items():
                    all_signals[lid] = {
                        "state": status.state.value,
                        "remaining_s": round(status.time_remaining_seconds, 1),
                    }
            real_output["signals"] = all_signals

            sim_frame, sim_metrics, sim_signal_statuses = sim_engine.step()
            simulation_output = {
                "metrics": sim_metrics,
                "signals": sim_signal_statuses,
                "frame_shape": list(sim_frame.shape),
            }

            print(json.dumps({
                "real": real_output,
                "simulation": simulation_output,
            }), flush=True)

            frame_count += 1
            if frame_count % 100 == 0:
                logger.info(f"Processed {frame_count} frames")


# ─────────────────────────────────────────────
# Dashboard Launcher
# ─────────────────────────────────────────────

def run_dashboard() -> None:
    """Launch the Streamlit dashboard as a subprocess."""
    dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
    logger.info(f"Launching dashboard: streamlit run {dashboard_path}")
    import os as _os
    env = _os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(dashboard_path)],
        check=True,
        env=env,
    )


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Smart Traffic Management System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode headless --source data/sample_traffic.mp4
  python main.py --mode headless --source 0          # webcam
  python main.py --mode dashboard
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["headless", "dashboard"],
        default="dashboard",
        help="Run mode: headless (console output) or dashboard (Streamlit UI).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=config.VIDEO_SOURCE,
        help="Video source: file path, webcam index (e.g. 0), or RTSP URL.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "headless":
        try:
            run_headless(source=args.source)
        except KeyboardInterrupt:
            logger.info("Pipeline stopped by user.")
    else:
        run_dashboard()
