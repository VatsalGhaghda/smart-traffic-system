"""
tests/test_prediction_engine.py — Unit Tests for Prediction Engine

Tests HistoryBuffer and TrafficPredictor with fully synthetic
time-series data — no video file or API keys needed.
"""

import time
import pytest
import numpy as np

from data_models import (
    FrameMetrics, LaneMetrics, FlowState, PredictionConfidence
)
from prediction_engine.history_buffer import HistoryBuffer
from prediction_engine.traffic_predictor import TrafficPredictor


# ─────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────

def make_lane_metrics(lane_id: str, count: int, speed: float, frame_idx: int = 0) -> LaneMetrics:
    return LaneMetrics(
        lane_id=lane_id,
        timestamp=time.time() + frame_idx * 1.0,
        frame_index=frame_idx,
        vehicle_count=count,
        vehicle_ids=list(range(count)),
        avg_speed_kmh=speed,
        max_speed_kmh=speed,
        min_speed_kmh=speed,
        flow_state=FlowState.MODERATE,
        density=0.3,
        occupancy_ratio=0.2,
        emergency_vehicle_present=False,
    )


def make_frame_metrics(
    lane_counts: dict,
    lane_speeds: dict,
    frame_idx: int = 0,
) -> FrameMetrics:
    ts = time.time() + frame_idx * 1.0
    lane_metrics = {
        lid: LaneMetrics(
            lane_id=lid,
            timestamp=ts,
            frame_index=frame_idx,
            vehicle_count=lane_counts[lid],
            vehicle_ids=list(range(lane_counts[lid])),
            avg_speed_kmh=lane_speeds.get(lid, 30.0),
            max_speed_kmh=lane_speeds.get(lid, 30.0),
            min_speed_kmh=lane_speeds.get(lid, 30.0),
            flow_state=FlowState.MODERATE,
            density=0.3,
            occupancy_ratio=0.2,
        )
        for lid in lane_counts
    }
    return FrameMetrics(frame_index=frame_idx, timestamp=ts, lane_metrics=lane_metrics)


def push_synthetic_history(buffer: HistoryBuffer, n_frames: int = 60) -> None:
    """Push n_frames of synthetic increasing/decreasing traffic into buffer."""
    for i in range(n_frames):
        counts = {
            "lane_1": max(0, 5 + int(3 * np.sin(i / 10.0))),
            "lane_2": max(0, 8 - int(2 * np.cos(i / 8.0))),
        }
        speeds = {
            "lane_1": max(5.0, 40.0 - counts["lane_1"] * 2),
            "lane_2": max(5.0, 35.0 - counts["lane_2"] * 1.5),
        }
        fm = make_frame_metrics(counts, speeds, frame_idx=i)
        buffer.push(fm)


# ─────────────────────────────────────────────────────
# HistoryBuffer Tests
# ─────────────────────────────────────────────────────

class TestHistoryBuffer:
    def test_empty_buffer_not_ready(self):
        buf = HistoryBuffer(max_size=100)
        assert not buf.is_ready(min_samples=10)

    def test_push_increments_count(self):
        buf = HistoryBuffer(max_size=100)
        fm = make_frame_metrics({"lane_1": 3}, {"lane_1": 40.0}, frame_idx=0)
        buf.push(fm)
        assert len(buf) == 1

    def test_max_size_enforced(self):
        buf = HistoryBuffer(max_size=10)
        for i in range(25):
            fm = make_frame_metrics({"lane_1": i % 10}, {"lane_1": 30.0}, frame_idx=i)
            buf.push(fm)
        assert len(buf) == 10   # bounded by max_size

    def test_ready_after_enough_samples(self):
        buf = HistoryBuffer(max_size=100)
        push_synthetic_history(buf, n_frames=20)
        assert buf.is_ready(min_samples=10)

    def test_get_lane_series_shapes(self):
        buf = HistoryBuffer(max_size=100)
        push_synthetic_history(buf, n_frames=30)
        series = buf.get_lane_series("lane_1")
        assert "counts" in series
        assert "speeds" in series
        assert len(series["counts"]) == 30
        assert len(series["speeds"]) == 30

    def test_latest_frame_returns_last(self):
        buf = HistoryBuffer(max_size=50)
        push_synthetic_history(buf, n_frames=5)
        latest = buf.latest_frame()
        assert latest is not None
        assert latest.frame_index == 4

    def test_clear_empties_buffer(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, 10)
        buf.clear()
        assert len(buf) == 0

    def test_all_lane_ids(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, 5)
        ids = buf.get_all_lane_ids()
        assert "lane_1" in ids
        assert "lane_2" in ids


# ─────────────────────────────────────────────────────
# TrafficPredictor Tests
# ─────────────────────────────────────────────────────

class TestTrafficPredictor:
    def test_no_prediction_with_empty_buffer(self):
        buf = HistoryBuffer()
        predictor = TrafficPredictor(buf, horizon=5)
        result = predictor.predict()
        assert result == {}

    def test_prediction_returns_all_lanes(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=40)
        predictor = TrafficPredictor(buf, horizon=5, retrain_interval=1)
        predictor.update()   # force training
        preds = predictor.predict()
        # Should return predictions for both lanes
        assert "lane_1" in preds
        assert "lane_2" in preds

    def test_predicted_count_non_negative(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=40)
        predictor = TrafficPredictor(buf, horizon=5, retrain_interval=1)
        predictor.update()
        preds = predictor.predict()
        for pred in preds.values():
            assert pred.predicted_vehicle_count >= 0.0

    def test_prediction_result_has_flow_state(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=40)
        predictor = TrafficPredictor(buf, horizon=5, retrain_interval=1)
        predictor.update()
        preds = predictor.predict()
        for pred in preds.values():
            assert pred.predicted_flow_state in list(FlowState)

    def test_horizon_stored_in_result(self):
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=40)
        predictor = TrafficPredictor(buf, horizon=8, retrain_interval=1)
        predictor.update()
        preds = predictor.predict()
        for pred in preds.values():
            assert pred.horizon_cycles == 8

    def test_low_confidence_without_model(self):
        """With sparse data, predictor falls back to naive with LOW confidence."""
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=3)  # too sparse to train
        predictor = TrafficPredictor(buf, horizon=5)
        preds = predictor.predict()
        for pred in preds.values():
            assert pred.confidence == PredictionConfidence.LOW

    def test_to_dict_serializable(self):
        """PredictionResult.to_dict() must produce a JSON-serializable dict."""
        import json
        buf = HistoryBuffer()
        push_synthetic_history(buf, n_frames=30)
        predictor = TrafficPredictor(buf, horizon=5, retrain_interval=1)
        predictor.update()
        preds = predictor.predict()
        for pred in preds.values():
            d = pred.to_dict()
            json.dumps(d)  # should not raise


# ─────────────────────────────────────────────────────
# Feature Engineering Helper Tests
# ─────────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_feature_matrix_shape(self):
        from prediction_engine.traffic_predictor import _build_features
        n = 20
        counts    = np.arange(n, dtype=np.float32)
        speeds    = np.ones(n, dtype=np.float32) * 30.0
        occupancy = np.ones(n, dtype=np.float32) * 0.3
        timestamps = np.array([time.time() + i for i in range(n)])
        feat = _build_features(counts, speeds, occupancy, timestamps)
        # Expect n-2 rows (lag-2 requires 3 samples to form first row)
        assert feat.shape == (n - 2, 7)

    def test_insufficient_data_returns_empty(self):
        from prediction_engine.traffic_predictor import _build_features
        counts    = np.array([1.0, 2.0])   # only 2 — not enough
        speeds    = np.array([30.0, 30.0])
        occupancy = np.array([0.2, 0.2])
        timestamps = np.array([time.time(), time.time() + 1])
        feat = _build_features(counts, speeds, occupancy, timestamps)
        assert feat.shape[0] == 0
