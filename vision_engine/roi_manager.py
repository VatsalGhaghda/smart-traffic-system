"""
vision_engine/roi_manager.py — Polygonal ROI / Lane Manager

Defines traffic lanes as polygons in pixel space.
Provides point-in-polygon checks and frame overlay utilities.
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple
from loguru import logger

import config

# Colors for each lane (BGR)
LANE_OVERLAY_COLORS = {
    "lane_1": (50,  205, 50),   # lime green
    "lane_2": (255, 165, 0),    # orange
    "lane_3": (0,   191, 255),  # deep sky blue
    "lane_4": (238, 130, 238),  # violet
}
DEFAULT_OVERLAY_COLOR = (200, 200, 200)


class ROIManager:
    """
    Manages polygonal Region-of-Interest (ROI) definitions for traffic lanes.

    Each lane is a polygon in pixel coordinates (as LANE_ROI_DEFINITIONS in config).
    Provides:
        - Point-in-polygon membership tests (for lane assignment)
        - Frame annotation (semi-transparent fill + border)
        - Pixel-per-meter scale for each lane (for speed estimation)
    """

    def __init__(self, roi_definitions: Optional[Dict] = None):
        self.roi_definitions = roi_definitions or config.LANE_ROI_DEFINITIONS
        # Pre-compute numpy polygons for cv2.pointPolygonTest
        self._polygons: Dict[str, np.ndarray] = {}
        self._pixel_per_meter: Dict[str, float] = {}
        self._directions: Dict[str, str] = {}
        self._load_rois()

    # ── Init ─────────────────────────────────────────────────────────

    def _load_rois(self) -> None:
        for lane_id, defn in self.roi_definitions.items():
            pts = np.array(defn["polygon"], dtype=np.int32)
            self._polygons[lane_id] = pts
            self._pixel_per_meter[lane_id] = defn.get("pixel_per_meter", 8.0)
            self._directions[lane_id] = defn.get("direction", "unknown")
        logger.info(f"ROIManager loaded {len(self._polygons)} lanes: {list(self._polygons.keys())}")

    # ── Public API ────────────────────────────────────────────────────

    @property
    def lane_ids(self) -> List[str]:
        return list(self._polygons.keys())

    def point_in_lane(self, point: Tuple[float, float], lane_id: str) -> bool:
        """
        Return True if `point` (x, y) is inside the lane polygon.
        Uses cv2.pointPolygonTest — returns distance >= 0 if inside or on edge.
        """
        poly = self._polygons.get(lane_id)
        if poly is None:
            return False
        result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), measureDist=False)
        return result >= 0

    def assign_lane(self, point: Tuple[float, float]) -> Optional[str]:
        """
        Return the lane_id of the first lane that contains `point`.
        Returns None if the point is outside all lanes.
        """
        for lane_id, poly in self._polygons.items():
            result = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), measureDist=False)
            if result >= 0:
                return lane_id
        return None

    def get_pixel_per_meter(self, lane_id: str) -> float:
        return self._pixel_per_meter.get(lane_id, 8.0)

    def get_direction(self, lane_id: str) -> str:
        return self._directions.get(lane_id, "unknown")

    def lane_area_pixels(self, lane_id: str) -> float:
        """Return the pixel area of a lane polygon using the shoelace formula."""
        poly = self._polygons.get(lane_id)
        if poly is None:
            return 0.0
        return float(cv2.contourArea(poly))

    # ── Annotation ───────────────────────────────────────────────────

    # Signal-state aware colors (BGR)
    SIGNAL_STATE_COLORS = {
        "GREEN":  (0, 220, 0),
        "YELLOW": (0, 220, 220),
        "RED":    (0, 0, 220),
    }

    def draw_lanes(
        self,
        frame: np.ndarray,
        active_lane: Optional[str] = None,
        alpha: float = 0.25,
        signal_statuses: Optional[Dict] = None,
    ) -> np.ndarray:
        """
        Draw all lane polygons on `frame` as semi-transparent overlays.
        Each lane is blended individually to avoid the alpha-scoping bug.

        Args:
            frame: BGR image.
            active_lane: if set, this lane gets a brighter fill.
            alpha: base transparency factor for fill (0 = invisible, 1 = opaque).
            signal_statuses: optional dict of {lane_id: SignalStatus} to color-code lanes.
        Returns:
            Annotated frame (BGR).
        """
        result = frame.copy()

        for lane_id, poly in self._polygons.items():
            # Determine color: use signal state if available, else default color
            if signal_statuses and lane_id in signal_statuses:
                state_val = signal_statuses[lane_id].state.value  # "GREEN"/"YELLOW"/"RED"
                color = self.SIGNAL_STATE_COLORS.get(state_val, DEFAULT_OVERLAY_COLOR)
            else:
                color = LANE_OVERLAY_COLORS.get(lane_id, DEFAULT_OVERLAY_COLOR)

            is_active = (lane_id == active_lane)
            fill_alpha = min(0.45, alpha * 1.8) if is_active else alpha

            # Draw filled polygon on a per-lane overlay to fix the alpha bug
            lane_overlay = result.copy()
            cv2.fillPoly(lane_overlay, [poly], color)
            result = cv2.addWeighted(lane_overlay, fill_alpha, result, 1 - fill_alpha, 0)

        # Draw solid borders + labels on the final blended result
        for lane_id, poly in self._polygons.items():
            if signal_statuses and lane_id in signal_statuses:
                state_val = signal_statuses[lane_id].state.value
                color = self.SIGNAL_STATE_COLORS.get(state_val, DEFAULT_OVERLAY_COLOR)
            else:
                color = LANE_OVERLAY_COLORS.get(lane_id, DEFAULT_OVERLAY_COLOR)

            thickness = 3 if lane_id == active_lane else 2
            cv2.polylines(result, [poly], isClosed=True, color=color, thickness=thickness)

            # Compute centroid for label
            M = cv2.moments(poly)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = int(poly[0][0]), int(poly[0][1])

            # Show lane name + signal state
            direction = self._directions.get(lane_id, "")
            if signal_statuses and lane_id in signal_statuses:
                sig = signal_statuses[lane_id]
                label = f"{lane_id} [{sig.state.value} {sig.time_remaining_seconds:.0f}s]"
            else:
                label = f"{lane_id} ({direction})"

            # Draw text with dark background for readability
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(result, (cx - 42, cy - th - 6), (cx - 42 + tw + 4, cy + 4), (0, 0, 0), -1)
            cv2.putText(
                result, label, (cx - 40, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )

        return result
