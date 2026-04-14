"""
tracking_engine/tracker.py — DeepSORT Vehicle Tracker Wrapper

Wraps deep_sort_realtime to maintain persistent track IDs across frames.
Converts raw detection dicts into fully typed TrackedObject instances.
"""

from __future__ import annotations

from typing import List, Optional
from loguru import logger
import numpy as np

import config
from data_models import DetectionResult, TrackedObject, BoundingBox


class VehicleTracker:
    """
    DeepSORT multi-object tracker wrapper.

    Maintains track-to-class-name mapping so that tracked objects
    retain their vehicle class across frames even when temporarily lost.

    Args:
        max_age: frames to retain a lost track.
        n_init: frames needed to confirm a new track.
        max_cosine_distance: appearance descriptor similarity threshold.
    """

    def __init__(
        self,
        max_age: int = config.DEEPSORT_MAX_AGE,
        n_init: int = config.DEEPSORT_N_INIT,
        max_cosine_distance: float = config.DEEPSORT_MAX_COSINE_DIST,
    ):
        self.max_age = max_age
        self.n_init = n_init
        self.max_cosine_distance = max_cosine_distance

        self._tracker = None
        # Remember class name per track ID (tracks can re-appear)
        self._track_class_map: dict[int, str] = {}
        self._track_confidence_map: dict[int, float] = {}
        self._load_tracker()

    # ── Init ─────────────────────────────────────────────────────────

    def _load_tracker(self) -> None:
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            self._tracker = DeepSort(
                max_age=self.max_age,
                n_init=self.n_init,
                max_cosine_distance=self.max_cosine_distance,
                nn_budget=None,
                override_track_class=None,
            )
            logger.info("DeepSORT tracker initialized.")
        except ImportError as exc:
            logger.error(f"deep-sort-realtime not installed: {exc}")
            raise

    # ── Public API ────────────────────────────────────────────────────

    def update(
        self,
        detection_result: DetectionResult,
        frame: np.ndarray,
    ) -> List[TrackedObject]:
        """
        Feed a DetectionResult into DeepSORT and get back TrackedObjects.

        DeepSORT expects detections in format:
            [[x1, y1, w, h], confidence, class_id_or_name]

        Returns:
            List of TrackedObject with persistent IDs.
        """
        if not detection_result.detections:
            # Still call tracker update so it ages out lost tracks
            self._tracker.update_tracks([], frame=frame)
            return []

        # Build DeepSORT input format
        raw_detections = []
        class_map_batch: dict[int, tuple] = {}   # det_index → (class_name, conf)

        for idx, det in enumerate(detection_result.detections):
            bbox: BoundingBox = det["bbox"]
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
            w, h = x2 - x1, y2 - y1
            conf = det["confidence"]
            cls_name = det["class_name"]
            cls_id = det["class_id"]

            raw_detections.append(([x1, y1, w, h], conf, cls_id))
            class_map_batch[idx] = (cls_name, conf)

        tracks = self._tracker.update_tracks(raw_detections, frame=frame)

        tracked_objects: List[TrackedObject] = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id: int = track.track_id

            # Recover class name: prefer stored history, fall back to det_class
            det_class = track.det_class  # may be int (class_id) or None
            if track_id in self._track_class_map:
                cls_name = self._track_class_map[track_id]
                conf = self._track_confidence_map.get(track_id, 0.5)
            else:
                # First time seeing this track ID — find matching detection
                cls_name = "car"   # safe default
                conf = 0.5
                if det_class is not None:
                    for _, (cn, cf) in class_map_batch.items():
                        cls_name = cn
                        conf = cf
                        break
                self._track_class_map[track_id] = cls_name
                self._track_confidence_map[track_id] = conf

            ltrb = track.to_ltrb()  # [x1, y1, x2, y2]
            bbox = BoundingBox(
                x1=ltrb[0], y1=ltrb[1],
                x2=ltrb[2], y2=ltrb[3],
            )

            tracked_objects.append(TrackedObject(
                track_id=track_id,
                bbox=bbox,
                class_name=cls_name,
                class_id=det_class if isinstance(det_class, int) else 0,
                confidence=conf,
                frame_index=detection_result.frame_index,
                timestamp=detection_result.timestamp,
                is_emergency=(cls_name in config.EMERGENCY_VEHICLE_CLASSES),
            ))

        return tracked_objects

    def reset(self) -> None:
        """Clear tracker state (e.g. when switching video sources)."""
        self._track_class_map.clear()
        self._track_confidence_map.clear()
        self._load_tracker()
        logger.info("VehicleTracker reset.")

    @property
    def active_track_count(self) -> int:
        if self._tracker is None:
            return 0
        return len([t for t in self._tracker.tracker.tracks if t.is_confirmed()])
