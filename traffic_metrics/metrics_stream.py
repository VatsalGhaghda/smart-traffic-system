"""
traffic_metrics/metrics_stream.py — Structured Traffic Metrics Output

Serializes FrameMetrics to JSON, maintains an in-memory deque (for live
dashboard reads), and appends to a .jsonl append-log for persistence.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional
from loguru import logger

import config
from data_models import FrameMetrics


class MetricsStream:
    """
    Metrics output hub that:
      1. Keeps a bounded in-memory ring buffer (for dashboard consumption).
      2. Optionally appends JSONL records to disk for offline analysis.

    Thread safety note: for production multi-threaded use, wrap push/get
    calls with a threading.Lock. For single-threaded pipeline, as is,
    this is safe.

    Args:
        buffer_size: max FrameMetrics entries kept in memory.
        log_file: path to .jsonl file. Set to None to disable disk logging.
    """

    def __init__(
        self,
        buffer_size: int = config.HISTORY_BUFFER_SIZE,
        log_file: Optional[str] = config.METRICS_LOG_FILE,
    ):
        self.buffer_size = buffer_size
        self.log_file = Path(log_file) if log_file else None

        self._buffer: Deque[FrameMetrics] = deque(maxlen=buffer_size)

        if self.log_file:
            self.log_file.parent.mkdir(exist_ok=True)
            logger.info(f"MetricsStream logging to: {self.log_file}")

    # ── Public API ────────────────────────────────────────────────────

    def push(self, frame_metrics: FrameMetrics) -> None:
        """Add a new FrameMetrics record to the buffer and log."""
        self._buffer.append(frame_metrics)
        if self.log_file:
            self._append_to_log(frame_metrics)

    def latest(self) -> Optional[FrameMetrics]:
        """Return the most recent FrameMetrics, or None if empty."""
        return self._buffer[-1] if self._buffer else None

    def get_recent(self, n: int = 10) -> List[FrameMetrics]:
        """Return the n most recent FrameMetrics records (oldest first)."""
        buf_list = list(self._buffer)
        return buf_list[-n:] if len(buf_list) >= n else buf_list

    def all_as_dicts(self) -> List[dict]:
        """Return all buffered FrameMetrics as plain dicts (for dashboard)."""
        return [fm.to_dict() for fm in self._buffer]

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def count(self) -> int:
        return len(self._buffer)

    # ── Internal ──────────────────────────────────────────────────────

    def _append_to_log(self, frame_metrics: FrameMetrics) -> None:
        try:
            record = frame_metrics.to_dict()
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as exc:
            logger.warning(f"MetricsStream: failed to write log: {exc}")
