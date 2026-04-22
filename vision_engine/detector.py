"""
vision_engine/detector.py — YOLOv8 Vehicle Detection Wrapper

Wraps Ultralytics YOLOv8 and returns clean DetectionResult objects.
Filters by vehicle classes defined in config.py.
Supports custom-model emergency vehicle class detection.
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List, Dict, Optional
from loguru import logger

import config
from data_models import DetectionResult, BoundingBox


# Map COCO class IDs to our canonical class names
COCO_VEHICLE_ID_TO_NAME: Dict[int, str] = {
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
}


class VehicleDetector:
    """
    YOLOv8-based vehicle detector.

    Args:
        model_path: path to .pt weights file (e.g. "yolov8n.pt").
        conf_threshold: minimum detection confidence.
        iou_threshold: NMS IoU threshold.
        device: "cpu" | "cuda" | "mps" (auto-detected if None).
    """

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL_PATH,
        conf_threshold: float = config.YOLO_CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.YOLO_IOU_THRESHOLD,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self._model = None
        self._device = device
        self._load_model()

    # ── Model Loading ────────────────────────────────────────────────

    def _load_model(self) -> None:
        try:
            import torch
            # Use all available CPU threads for PyTorch inference.
            # On the i5-12450HX (8 cores / 12 threads) this can give
            # a significant speedup over the conservative default.
            n_threads = getattr(config, "CPU_THREADS", 0)
            if n_threads > 0:
                torch.set_num_threads(n_threads)
                cv2.setNumThreads(max(1, n_threads // 2))
                logger.info(f"VehicleDetector: PyTorch threads={n_threads}, "
                            f"OpenCV threads={max(1, n_threads // 2)}")
            else:
                # 0 = let PyTorch auto-select (uses all logical cores)
                logger.info("VehicleDetector: using auto thread count")

            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            logger.info(f"YOLOv8 model loaded: {self.model_path}")
        except Exception as exc:
            logger.error(f"Failed to load YOLO model: {exc}")
            raise

    # ── Detection ────────────────────────────────────────────────────

    def detect(self, frame_data) -> DetectionResult:
        """
        Run detection on a single FrameData object.

        Returns:
            DetectionResult with a list of vehicle detections.
        """
        frame = frame_data.frame
        h, w = frame.shape[:2]

        raw_results = self._model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=640,      # YOLO's native inference size — avoids upscaling 1280px frames
            verbose=False,
            device=self._device,
        )

        detections: List[Dict] = []

        for result in raw_results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls[0])
                class_name = result.names.get(class_id, "unknown")

                # Resolve class name: use COCO mapping or custom model class names
                canonical_name = COCO_VEHICLE_ID_TO_NAME.get(class_id, class_name.lower())

                # Check against our allowed vehicle classes
                if not self._is_vehicle_class(class_id, class_name):
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])

                detections.append({
                    "bbox": BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    "class_id": class_id,
                    "class_name": canonical_name,
                    "confidence": confidence,
                    "is_emergency": canonical_name in config.EMERGENCY_VEHICLE_CLASSES,
                })

        return DetectionResult(
            frame_index=frame_data.frame_index,
            timestamp=frame_data.timestamp,
            detections=detections,
            frame_shape=(h, w),
        )

    def _is_vehicle_class(self, class_id: int, class_name: str) -> bool:
        """Return True if this detection belongs to a vehicle class we care about."""
        # Standard COCO vehicle IDs
        if class_id in COCO_VEHICLE_ID_TO_NAME:
            return True
        # Custom model class names (ambulance, fire truck, etc.)
        normalized = class_name.lower().strip()
        allowed_names = set(config.VEHICLE_CLASSES.keys())
        return normalized in allowed_names

    # ── Annotation ───────────────────────────────────────────────────

    def annotate_frame(self, frame: np.ndarray, detection_result: DetectionResult) -> np.ndarray:
        """
        Draw bounding boxes and labels on a copy of the frame.
        Returns the annotated frame (BGR).
        """
        annotated = frame.copy()
        CLASS_COLORS = {
            "car":         (0, 220, 0),
            "bus":         (0, 120, 255),
            "truck":       (255, 120, 0),
            "motorcycle":  (255, 255, 0),
            "ambulance":   (0, 0, 255),
        }

        for det in detection_result.detections:
            bbox: BoundingBox = det["bbox"]
            cls_name: str = det["class_name"]
            conf: float = det["confidence"]
            color = CLASS_COLORS.get(cls_name, (200, 200, 200))

            cv2.rectangle(
                annotated,
                (int(bbox.x1), int(bbox.y1)),
                (int(bbox.x2), int(bbox.y2)),
                color, 2,
            )
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(
                annotated, label,
                (int(bbox.x1), max(0, int(bbox.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

        return annotated
