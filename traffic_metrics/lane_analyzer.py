"""
traffic_metrics/lane_analyzer.py — Per-Lane Traffic Metrics Aggregator

Assigns tracked vehicles to lanes using ROIManager, computes per-lane
vehicle count, speed statistics, flow state classification, and density.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
from loguru import logger

import config
from data_models import TrackedObject, LaneMetrics, FrameMetrics, FlowState
from vision_engine.roi_manager import ROIManager
from traffic_metrics.speed_estimator import SpeedEstimator


class LaneAnalyzer:
    """
    Per-lane traffic metrics aggregator.

    For every frame, assigns each tracked vehicle to a lane polygon,
    aggregates count & speed statistics, classifies flow state, and
    produces typed LaneMetrics / FrameMetrics objects.

    Args:
        roi_manager: ROIManager instance with lane polygon definitions.
        speed_estimator: SpeedEstimator instance (shared with tracking loop).
    """

    def __init__(
        self,
        roi_manager: ROIManager,
        speed_estimator: SpeedEstimator,
    ):
        self.roi_manager = roi_manager
        self.speed_estimator = speed_estimator

    # ── Public API ────────────────────────────────────────────────────

    def analyze(
        self,
        tracked_objects: List[TrackedObject],
        frame_index: int,
        timestamp: float,
        speed_map: Optional[Dict[int, float]] = None,
    ) -> FrameMetrics:
        """
        Compute FrameMetrics for all lanes from the current tracked vehicle list.

        Args:
            tracked_objects: vehicles in the current frame.
            frame_index: current frame number.
            timestamp: wall-clock time.
            speed_map: {track_id: speed_kmh} from SpeedEstimator.update().
        Returns:
            FrameMetrics with per-lane LaneMetrics.
        """
        speed_map = speed_map or {}
        pixel_per_meter_map = {
            lid: self.roi_manager.get_pixel_per_meter(lid)
            for lid in self.roi_manager.lane_ids
        }

        # 1. Assign vehicles to lanes
        lane_vehicles: Dict[str, List[TrackedObject]] = {
            lid: [] for lid in self.roi_manager.lane_ids
        }
        for obj in tracked_objects:
            centroid = obj.bbox.centroid
            lane_id = self.roi_manager.assign_lane(centroid)
            if lane_id is not None:
                obj.lane_id = lane_id
                lane_vehicles[lane_id].append(obj)

        # 2. Compute per-lane metrics
        lane_metrics: Dict[str, LaneMetrics] = {}
        for lane_id in self.roi_manager.lane_ids:
            vehicles = lane_vehicles[lane_id]
            lane_area = self.roi_manager.lane_area_pixels(lane_id)
            ppm = pixel_per_meter_map[lane_id]

            speeds = [speed_map.get(obj.track_id, 0.0) for obj in vehicles]
            avg_speed = float(np.mean(speeds)) if speeds else 0.0
            max_speed = float(np.max(speeds)) if speeds else 0.0
            min_speed = float(np.min(speeds)) if speeds else 0.0

            emergency = any(v.is_emergency for v in vehicles)
            count = len(vehicles)

            # Density: vehicles per 100 metres equivalent
            lane_length_m = (lane_area ** 0.5) / ppm  # rough diagonal length in metres
            density = (count / max(lane_length_m, 1.0)) * 100

            # Occupancy: fraction of lane area covered by vehicle bboxes
            vehicle_area = sum(v.bbox.area for v in vehicles)
            occupancy = vehicle_area / max(lane_area, 1.0)
            occupancy = min(occupancy, 1.0)

            flow_state = self._classify_flow_state(count, avg_speed)

            lane_metrics[lane_id] = LaneMetrics(
                lane_id=lane_id,
                timestamp=timestamp,
                frame_index=frame_index,
                vehicle_count=count,
                vehicle_ids=[v.track_id for v in vehicles],
                avg_speed_kmh=avg_speed,
                max_speed_kmh=max_speed,
                min_speed_kmh=min_speed,
                flow_state=flow_state,
                density=density,
                occupancy_ratio=occupancy,
                emergency_vehicle_present=emergency,
            )

        return FrameMetrics(
            frame_index=frame_index,
            timestamp=timestamp,
            lane_metrics=lane_metrics,
        )

    # ── Internal ──────────────────────────────────────────────────────

    @staticmethod
    def _classify_flow_state(vehicle_count: int, avg_speed_kmh: float) -> FlowState:
        """
        Classify lane traffic flow state based on vehicle count and speed.

        Thresholds (configurable in config.FLOW_STATE_THRESHOLDS):
            FREE:      count ≤ 4  AND speed > 40 km/h
            MODERATE:  count ≤ 10 AND speed > 20 km/h
            CONGESTED: otherwise
        """
        thresholds = config.FLOW_STATE_THRESHOLDS

        if (vehicle_count <= thresholds["FREE"]["max_vehicles"] and
                avg_speed_kmh >= thresholds["FREE"]["min_speed_kmh"]):
            return FlowState.FREE

        if (vehicle_count <= thresholds["MODERATE"]["max_vehicles"] and
                avg_speed_kmh >= thresholds["MODERATE"]["min_speed_kmh"]):
            return FlowState.MODERATE

        return FlowState.CONGESTED
