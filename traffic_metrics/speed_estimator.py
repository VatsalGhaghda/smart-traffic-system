"""
traffic_metrics/speed_estimator.py — Centroid-Based Speed Estimator

Tracks centroid history per vehicle ID and estimates speed in km/h
using pixel displacement over time, calibrated by pixel-per-meter scale.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger

import config
from data_models import TrackedObject


# Centroid history entry: (timestamp, (cx, cy))
HistoryEntry = Tuple[float, Tuple[float, float]]


class SpeedEstimator:
    """
    Estimates vehicle speed using centroid displacement between frames.

    Speed (km/h) = (pixel_displacement / pixel_per_meter) * (1/Δt) * 3.6

    Args:
        smoothing_window: number of recent centroid pairs to average.
        pixel_per_meter_default: fallback calibration factor.
    """

    def __init__(
        self,
        smoothing_window: int = config.SPEED_SMOOTHING_WINDOW,
        pixel_per_meter_default: float = 8.0,
    ):
        self.smoothing_window = smoothing_window
        self.pixel_per_meter_default = pixel_per_meter_default

        # track_id → deque of HistoryEntry
        self._history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=smoothing_window + 1)
        )
        # track_id → last computed speed (km/h)
        self._speed_cache: Dict[int, float] = {}

    # ── Public API ────────────────────────────────────────────────────

    def update(
        self,
        tracked_objects: List[TrackedObject],
        pixel_per_meter_map: Optional[Dict[str, float]] = None,
    ) -> Dict[int, float]:
        """
        Update centroid histories and compute speeds for all tracked objects.

        Args:
            tracked_objects: current frame's tracked vehicles.
            pixel_per_meter_map: {lane_id: ppm} for calibrated scale.
        Returns:
            Dict mapping track_id → speed (km/h). 0.0 if not enough history.
        """
        pixel_per_meter_map = pixel_per_meter_map or {}
        speeds: Dict[int, float] = {}

        for obj in tracked_objects:
            tid = obj.track_id
            cx, cy = obj.bbox.centroid
            ts = obj.timestamp

            self._history[tid].append((ts, (cx, cy)))

            speed = self._compute_speed(tid, pixel_per_meter_map.get(obj.lane_id))
            self._speed_cache[tid] = speed
            speeds[tid] = speed

        return speeds

    def get_speed(self, track_id: int) -> float:
        """Return the last known speed for a track ID (0.0 if unknown)."""
        return self._speed_cache.get(track_id, 0.0)

    def purge_stale(self, active_track_ids: List[int]) -> None:
        """Remove centroid histories for tracks that no longer exist."""
        stale = set(self._history.keys()) - set(active_track_ids)
        for tid in stale:
            del self._history[tid]
            self._speed_cache.pop(tid, None)

    def reset(self) -> None:
        self._history.clear()
        self._speed_cache.clear()

    # ── Internal ──────────────────────────────────────────────────────

    def _compute_speed(self, track_id: int, pixel_per_meter: Optional[float]) -> float:
        """
        Compute speed from the centroid history of a single track.
        Uses rolling window of last N displacement measurements and averages them.
        """
        history = self._history[track_id]
        if len(history) < 2:
            return 0.0

        ppm = pixel_per_meter or self.pixel_per_meter_default
        speeds_mps = []

        history_list = list(history)
        for i in range(1, len(history_list)):
            t0, (x0, y0) = history_list[i - 1]
            t1, (x1, y1) = history_list[i]
            dt = t1 - t0
            if dt <= 0:
                continue
            pixel_disp = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            meters = pixel_disp / ppm
            speed_mps = meters / dt
            speeds_mps.append(speed_mps)

        if not speeds_mps:
            return 0.0

        avg_mps = float(np.mean(speeds_mps))
        speed_kmh = avg_mps * 3.6

        # Sanity clamp: realistic max 200 km/h for any road vehicle
        if speed_kmh > 150.0:
            logger.debug(
                f"SpeedEstimator: track {track_id} raw speed={speed_kmh:.1f} km/h "
                f"(ppm={ppm:.2f}) exceeds 150 km/h \u2014 check pixel_per_meter calibration."
            )
        return min(speed_kmh, 200.0)
