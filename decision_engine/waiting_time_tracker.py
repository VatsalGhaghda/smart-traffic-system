"""
decision_engine/waiting_time_tracker.py — Per-Lane Waiting Time Tracker

Accumulates time each lane has spent under a RED signal.
Resets to zero when the lane receives a GREEN command.
"""

from __future__ import annotations

import time
from typing import Dict
from loguru import logger

from data_models import SignalState


class WaitingTimeTracker:
    """
    Tracks cumulative waiting time for each lane under RED signal.

    Call `tick(lane_id, signal_state)` every control cycle.
    Call `reset(lane_id)` when a lane transitions to GREEN.

    Waiting time = continuous time (seconds) the lane has been RED.
    Once the lane goes GREEN, waiting resets to zero.
    """

    def __init__(self, lane_ids: list[str]):
        self._waiting_since: Dict[str, float] = {}   # lane_id → timestamp when RED started
        self._cumulative: Dict[str, float] = {}       # lane_id → total waiting seconds
        self._active_state: Dict[str, SignalState] = {}

        _now = time.time()
        for lid in lane_ids:
            self._waiting_since[lid] = _now   # Start timing immediately (lanes begin at RED)
            self._cumulative[lid] = 0.0
            self._active_state[lid] = SignalState.RED  # assume all start at RED

    # ── Public API ────────────────────────────────────────────────────

    def tick(self, lane_id: str, current_signal: SignalState) -> float:
        """
        Update waiting time for a lane given its current signal state.
        Returns the current waiting time for the lane (seconds).
        """
        now = time.time()
        previous = self._active_state.get(lane_id, SignalState.RED)

        if current_signal == SignalState.GREEN:
            # Going green: reset waiting
            if previous != SignalState.GREEN:
                logger.debug(f"WaitingTimeTracker: lane {lane_id} → GREEN, wait reset.")
            self._cumulative[lane_id] = 0.0
            self._waiting_since[lane_id] = 0.0
            self._active_state[lane_id] = SignalState.GREEN

        elif current_signal == SignalState.RED:
            if previous != SignalState.RED:
                # Transition INTO red: record start time
                self._waiting_since[lane_id] = now
                self._active_state[lane_id] = SignalState.RED

            # Accumulate elapsed time since RED started
            since = self._waiting_since.get(lane_id, now)
            self._cumulative[lane_id] = now - since if since > 0 else 0.0

        else:  # YELLOW — still accumulating (conservative)
            since = self._waiting_since.get(lane_id, now)
            self._cumulative[lane_id] = now - since if since > 0 else 0.0

        return self._cumulative[lane_id]

    def get_waiting_time(self, lane_id: str) -> float:
        """Return current waiting seconds for a lane."""
        return self._cumulative.get(lane_id, 0.0)

    def get_all(self) -> Dict[str, float]:
        """Return {lane_id: waiting_seconds} for all lanes."""
        return dict(self._cumulative)

    def reset_lane(self, lane_id: str) -> None:
        """Force-reset waiting time for a specific lane."""
        self._cumulative[lane_id] = 0.0
        self._waiting_since[lane_id] = 0.0
