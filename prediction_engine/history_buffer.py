"""
prediction_engine/history_buffer.py — Rolling Metrics History Buffer

Maintains a deque-based rolling window of FrameMetrics for use
by the traffic prediction model and proactive scheduling.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional
import numpy as np
from loguru import logger

import config
from data_models import FrameMetrics, LaneMetrics


class HistoryBuffer:
    """
    Rolling window of FrameMetrics objects.

    Provides utilities to extract time-series arrays for each lane,
    which are fed into the TrafficPredictor for model training and inference.

    Args:
        max_size: number of FrameMetrics entries to retain.
    """

    def __init__(self, max_size: int = config.HISTORY_BUFFER_SIZE):
        self.max_size = max_size
        self._buffer: Deque[FrameMetrics] = deque(maxlen=max_size)

    # ── Write ─────────────────────────────────────────────────────────

    def push(self, frame_metrics: FrameMetrics) -> None:
        self._buffer.append(frame_metrics)

    # ── Read ──────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._buffer)

    def is_ready(self, min_samples: int = 10) -> bool:
        """Return True if enough history is available for prediction."""
        return len(self._buffer) >= min_samples

    def get_lane_series(self, lane_id: str) -> Dict[str, np.ndarray]:
        """
        Extract time-series arrays for a single lane.

        Returns:
            Dict with keys:
              "counts"     → np.ndarray shape (N,)
              "speeds"     → np.ndarray shape (N,)
              "occupancy"  → np.ndarray shape (N,)
              "timestamps" → np.ndarray shape (N,)
        """
        counts, speeds, occupancy, timestamps = [], [], [], []
        for fm in self._buffer:
            lm: Optional[LaneMetrics] = fm.lane_metrics.get(lane_id)
            if lm is None:
                continue
            counts.append(lm.vehicle_count)
            speeds.append(lm.avg_speed_kmh)
            occupancy.append(lm.occupancy_ratio)
            timestamps.append(lm.timestamp)

        return {
            "counts":    np.array(counts,    dtype=np.float32),
            "speeds":    np.array(speeds,    dtype=np.float32),
            "occupancy": np.array(occupancy, dtype=np.float32),
            "timestamps": np.array(timestamps, dtype=np.float64),
        }

    def get_all_lane_ids(self) -> List[str]:
        """Return all lane IDs seen in the buffer."""
        if not self._buffer:
            return []
        return list(list(self._buffer)[-1].lane_metrics.keys())

    def latest_frame(self) -> Optional[FrameMetrics]:
        return self._buffer[-1] if self._buffer else None

    def get_recent_records(self, n: int) -> List[FrameMetrics]:
        buf_list = list(self._buffer)
        return buf_list[-n:] if len(buf_list) >= n else buf_list

    def clear(self) -> None:
        self._buffer.clear()
