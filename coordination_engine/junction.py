"""
coordination_engine/junction.py — Junction Data Model

Represents a single traffic junction in the network.
Holds references to its lanes, neighbors, DecisionController, and state snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time

from data_models import JunctionState, SignalStatus, FrameMetrics, PredictionResult


@dataclass
class Junction:
    """
    Represents one traffic junction node in the coordination network.

    Args:
        junction_id: unique string identifier (e.g. "junction_A").
        lane_ids: list of lane IDs managed by this junction.
        neighbor_ids: list of adjacent junction IDs for coordination.
        green_wave_offset_seconds: how far ahead of neighbors to release green.
    """
    junction_id: str
    lane_ids: List[str]
    neighbor_ids: List[str] = field(default_factory=list)
    green_wave_offset_seconds: float = 15.0

    # Runtime state (populated during execution)
    current_signal_statuses: Dict[str, SignalStatus] = field(default_factory=dict)
    latest_frame_metrics: Optional[FrameMetrics] = None
    latest_predictions: Optional[Dict[str, PredictionResult]] = None
    last_updated: float = field(default_factory=time.time)

    # Coordination flags
    _release_pending: bool = field(default=False, init=False, repr=False)
    _release_time: float = field(default=0.0, init=False, repr=False)

    def update_state(
        self,
        signal_statuses: Dict[str, SignalStatus],
        frame_metrics: Optional[FrameMetrics] = None,
        predictions: Optional[Dict[str, PredictionResult]] = None,
    ) -> None:
        """Update runtime state snapshot of this junction."""
        self.current_signal_statuses = signal_statuses
        if frame_metrics is not None:
            self.latest_frame_metrics = frame_metrics
        if predictions is not None:
            self.latest_predictions = predictions
        self.last_updated = time.time()

    def schedule_release(self, offset_seconds: float) -> None:
        """
        Schedule a green-wave release: the junction will signal neighbors
        to prepare GREEN `offset_seconds` from now.
        """
        self._release_pending = True
        self._release_time = time.time() + offset_seconds

    def check_release_due(self) -> bool:
        """Return True if a scheduled release is now due."""
        if not self._release_pending:
            return False
        if time.time() >= self._release_time:
            self._release_pending = False
            return True
        return False

    def to_state(self) -> JunctionState:
        """Convert to a serializable JunctionState."""
        return JunctionState(
            junction_id=self.junction_id,
            lane_ids=self.lane_ids,
            signal_statuses=self.current_signal_statuses,
            frame_metrics=self.latest_frame_metrics,
            predictions=self.latest_predictions,
            last_updated=self.last_updated,
        )
