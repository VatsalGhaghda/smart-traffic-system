"""
prediction_engine/traffic_predictor.py — Traffic Forecasting Model

Implements a Random Forest regressor (sklearn) for near-future vehicle
count prediction, with a PyTorch LSTM stub ready for swap-in.

Training uses the rolling history from HistoryBuffer.
Features: [count_t, count_t-1, count_t-2, speed_t, occupancy_t, hour_of_day, day_of_week]
Target:    vehicle_count at t + horizon_cycles
"""

from __future__ import annotations

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from loguru import logger

import config
from data_models import (
    LaneMetrics, PredictionResult, PredictionConfidence,
    FlowState, FrameMetrics,
)
from prediction_engine.history_buffer import HistoryBuffer


# ─────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────

def _build_features(counts: np.ndarray, speeds: np.ndarray, occupancy: np.ndarray,
                    timestamps: np.ndarray) -> np.ndarray:
    """
    Build feature matrix from time-series arrays.
    Requires at least 3 samples (for lag features).
    Each row = [count_t, count_t-1, count_t-2, speed_t, occ_t, hour, dow]
    """
    n = len(counts)
    if n < 3:
        return np.empty((0, 7))

    rows = []
    for i in range(2, n):
        ts = timestamps[i]
        import datetime
        dt = datetime.datetime.fromtimestamp(ts)
        row = [
            counts[i],
            counts[i - 1],
            counts[i - 2],
            speeds[i],
            occupancy[i],
            dt.hour,
            dt.weekday(),
        ]
        rows.append(row)
    return np.array(rows, dtype=np.float32)


# ─────────────────────────────────────────────
# Predictor
# ─────────────────────────────────────────────

class TrafficPredictor:
    """
    Random Forest traffic prediction model per lane.

    Args:
        history_buffer: shared HistoryBuffer to draw training data from.
        horizon: number of cycles ahead to predict.
        model_type: "random_forest" (default) or "lstm" (stub).
        retrain_interval: retrain every N push() calls.
    """

    def __init__(
        self,
        history_buffer: HistoryBuffer,
        horizon: int = config.PREDICTION_HORIZON,
        model_type: str = config.PREDICTION_MODEL,
        retrain_interval: int = config.PREDICTOR_RETRAIN_INTERVAL,
    ):
        self.buffer = history_buffer
        self.horizon = horizon
        self.model_type = model_type
        self.retrain_interval = retrain_interval

        # lane_id → trained sklearn model
        self._models: Dict[str, object] = {}
        self._cycle_count = 0
        self._last_trained: float = 0.0

    # ── Public API ────────────────────────────────────────────────────

    def update(self) -> None:
        """
        Called each control cycle. Retrains models when retrain_interval
        cycles have elapsed and enough history is available.
        """
        self._cycle_count += 1
        if self._cycle_count % self.retrain_interval == 0 and self.buffer.is_ready(min_samples=20):
            self._train_all()

    def predict(self) -> Dict[str, PredictionResult]:
        """
        Generate predictions for all lanes currently in the buffer.

        Returns:
            Dict {lane_id: PredictionResult}
        """
        if not self.buffer.is_ready(min_samples=5):
            return {}

        # Ensure at least one training pass if models are empty
        if not self._models and self.buffer.is_ready(min_samples=15):
            self._train_all()

        results: Dict[str, PredictionResult] = {}
        for lane_id in self.buffer.get_all_lane_ids():
            result = self._predict_lane(lane_id)
            if result is not None:
                results[lane_id] = result
        return results

    # ── Internal ──────────────────────────────────────────────────────

    def _train_all(self) -> None:
        for lane_id in self.buffer.get_all_lane_ids():
            self._train_lane(lane_id)
        self._last_trained = time.time()
        logger.info(f"TrafficPredictor: retrained for {len(self._models)} lanes.")

    def _train_lane(self, lane_id: str) -> None:
        series = self.buffer.get_lane_series(lane_id)
        counts = series["counts"]
        speeds = series["speeds"]
        occupancy = series["occupancy"]
        timestamps = series["timestamps"]

        feat = _build_features(counts, speeds, occupancy, timestamps)
        if len(feat) < self.horizon + 3:
            return   # not enough data for this lane yet

        # X = features [0 .. N-horizon-1], y = count [horizon .. N-1]
        X = feat[:len(feat) - self.horizon]
        y = counts[2 + self.horizon: len(counts)]   # offset 2 for lag features

        if len(X) != len(y) or len(X) < 5:
            return

        if self.model_type == "random_forest":
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
            model.fit(X, y)
            self._models[lane_id] = model
        else:
            # LSTM stub — falls back to RF if PyTorch unavailable
            logger.warning("LSTM predictor stub: falling back to RandomForest.")
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=50, random_state=42)
            model.fit(X, y)
            self._models[lane_id] = model

    def _predict_lane(self, lane_id: str) -> Optional[PredictionResult]:
        """Predict vehicle count for next `horizon` cycles for one lane."""
        model = self._models.get(lane_id)
        series = self.buffer.get_lane_series(lane_id)

        counts = series["counts"]
        speeds = series["speeds"]
        occupancy = series["occupancy"]
        timestamps = series["timestamps"]

        if len(counts) < 3:
            # Not enough data: return naive repeat of last value
            last_count = float(counts[-1]) if len(counts) > 0 else 0.0
            return self._naive_prediction(lane_id, last_count)

        # Build feature from the most recent 3 observations
        feat = _build_features(counts, speeds, occupancy, timestamps)
        if len(feat) == 0:
            return self._naive_prediction(lane_id, float(counts[-1]))

        x_latest = feat[-1].reshape(1, -1)

        if model is not None:
            try:
                pred_count = float(model.predict(x_latest)[0])
                confidence = PredictionConfidence.HIGH
            except Exception as exc:
                logger.warning(f"Prediction failed for {lane_id}: {exc}")
                pred_count = float(counts[-1])
                confidence = PredictionConfidence.LOW
        else:
            pred_count = float(counts[-1])
            confidence = PredictionConfidence.LOW

        pred_count = max(0.0, pred_count)
        flow = self._classify_flow(pred_count, float(speeds[-1]))

        return PredictionResult(
            lane_id=lane_id,
            predicted_vehicle_count=pred_count,
            predicted_flow_state=flow,
            horizon_cycles=self.horizon,
            confidence=confidence,
        )

    @staticmethod
    def _naive_prediction(lane_id: str, last_count: float) -> PredictionResult:
        return PredictionResult(
            lane_id=lane_id,
            predicted_vehicle_count=last_count,
            predicted_flow_state=FlowState.UNKNOWN,
            horizon_cycles=config.PREDICTION_HORIZON,
            confidence=PredictionConfidence.LOW,
        )

    @staticmethod
    def _classify_flow(count: float, speed: float) -> FlowState:
        if count <= config.FLOW_STATE_THRESHOLDS["FREE"]["max_vehicles"] and \
                speed >= config.FLOW_STATE_THRESHOLDS["FREE"]["min_speed_kmh"]:
            return FlowState.FREE
        if count <= config.FLOW_STATE_THRESHOLDS["MODERATE"]["max_vehicles"] and \
                speed >= config.FLOW_STATE_THRESHOLDS["MODERATE"]["min_speed_kmh"]:
            return FlowState.MODERATE
        return FlowState.CONGESTED
