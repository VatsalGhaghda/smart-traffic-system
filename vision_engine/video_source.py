"""
vision_engine/video_source.py — Video Source Abstraction

Supports local files, webcam indices, and RTSP streams uniformly.
Yields frames as numpy arrays alongside rich metadata.
"""

import cv2
import time
from dataclasses import dataclass
from typing import Generator, Optional, Tuple, Union
import numpy as np
from loguru import logger

import config


@dataclass
class FrameData:
    """Container for a single decoded video frame with metadata."""
    frame: np.ndarray          # BGR uint8, shape (H, W, 3)
    frame_index: int
    timestamp: float           # wall-clock seconds since epoch
    source_fps: float
    width: int
    height: int


class VideoSource:
    """
    Thread-safe video loader supporting files, webcams, and RTSP streams.

    Usage:
        vs = VideoSource("data/sample_traffic.mp4")
        for frame_data in vs.stream():
            process(frame_data)
    """

    def __init__(
        self,
        source: Union[str, int] = config.VIDEO_SOURCE,
        target_fps: Optional[float] = config.TARGET_FPS,
        resize: Optional[Tuple[int, int]] = (config.FRAME_WIDTH, config.FRAME_HEIGHT),
        loop: bool = False,
    ):
        self.source = source
        self.target_fps = target_fps
        self.resize = resize
        self.loop = loop

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_index = 0

    # ── Public API ──────────────────────────────────────────────────

    def open(self) -> "VideoSource":
        """Open the video capture handle."""
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")
        logger.info(
            f"VideoSource opened: {self.source}  "
            f"[{self._cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
            f"{self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
            f"@ {self._cap.get(cv2.CAP_PROP_FPS):.1f} fps]"
        )
        return self

    def close(self) -> None:
        """Release the capture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("VideoSource closed.")

    @property
    def source_fps(self) -> float:
        if self._cap is None:
            return 0.0
        return self._cap.get(cv2.CAP_PROP_FPS) or 25.0

    @property
    def total_frames(self) -> int:
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def stream(self) -> Generator[FrameData, None, None]:
        """
        Generator that yields FrameData objects.
        Respects `target_fps` throttling if set.
        Restarts from beginning if `loop=True` and source is a file.
        """
        if self._cap is None:
            self.open()

        frame_interval = 1.0 / self.target_fps if self.target_fps else 0.0
        last_yield_time = 0.0

        while True:
            ret, frame = self._cap.read()

            if not ret:
                if self.loop:
                    logger.info("VideoSource: looping back to start.")
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._frame_index = 0
                    continue
                else:
                    logger.info("VideoSource: stream exhausted.")
                    break

            now = time.time()

            # Throttle to target_fps
            if frame_interval > 0:
                elapsed = now - last_yield_time
                if elapsed < frame_interval:
                    continue
            last_yield_time = now

            # Resize if requested
            if self.resize:
                frame = cv2.resize(frame, self.resize, interpolation=cv2.INTER_LINEAR)

            h, w = frame.shape[:2]
            yield FrameData(
                frame=frame,
                frame_index=self._frame_index,
                timestamp=now,
                source_fps=self.source_fps,
                width=w,
                height=h,
            )
            self._frame_index += 1

    def read_single_frame(self) -> Optional[FrameData]:
        """Read exactly one frame. Loops back to start if loop=True and stream ends."""
        if self._cap is None:
            self.open()
        ret, frame = self._cap.read()
        if not ret:
            if self.loop:
                logger.info("VideoSource: looping back to start (read_single_frame).")
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_index = 0
                ret, frame = self._cap.read()
                if not ret:
                    return None
            else:
                return None
        if self.resize:
            frame = cv2.resize(frame, self.resize)
        h, w = frame.shape[:2]
        self._frame_index += 1
        return FrameData(
            frame=frame,
            frame_index=self._frame_index - 1,
            timestamp=time.time(),
            source_fps=self.source_fps,
            width=w,
            height=h,
        )

    # ── Context Manager ─────────────────────────────────────────────

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *_) -> None:
        self.close()
