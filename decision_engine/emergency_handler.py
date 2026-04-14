"""
decision_engine/emergency_handler.py — Emergency Vehicle Override Logic

Monitors tracked objects for emergency vehicles (ambulance etc.)
and issues immediate GREEN corridor commands for the affected lane.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional
from loguru import logger

import config
from data_models import TrackedObject, LaneMetrics, SignalCommand, SignalState


# How long to hold the emergency green (seconds)
EMERGENCY_GREEN_DURATION = 30.0


class EmergencyHandler:
    """
    Monitors tracked objects for emergency vehicles and issues override commands.

    When an ambulance (or other emergency class) is detected in a lane:
      1. Log the event with timestamp and lane ID.
      2. Return an emergency SignalCommand for that lane.
      3. Suppress normal scheduling for the duration.

    Emergency state persists until no emergency vehicle has been seen for
    `cooldown_seconds`.
    """

    def __init__(self, cooldown_seconds: float = EMERGENCY_GREEN_DURATION):
        self.cooldown_seconds = cooldown_seconds
        # lane_id → timestamp of last emergency detection
        self._emergency_active: Dict[str, float] = {}

    def check_and_handle(
        self,
        lane_metrics: Dict[str, LaneMetrics],
        junction_id: str,
    ) -> Optional[SignalCommand]:
        """
        Scan lane metrics for emergency vehicles.

        Args:
            lane_metrics: current frame's per-lane metrics.
            junction_id: which junction this check applies to.

        Returns:
            A SignalCommand with emergency override, or None if no emergency.
        """
        now = time.time()

        # 1. Clear expired emergency states
        self._clear_expired(now)

        # 2. Check for active emergency vehicles
        for lane_id, lm in lane_metrics.items():
            if lm.emergency_vehicle_present:
                self._emergency_active[lane_id] = now
                logger.warning(
                    f"🚨 EMERGENCY VEHICLE detected in {lane_id} "
                    f"[junction={junction_id}] — OVERRIDING SIGNAL"
                )
                return SignalCommand(
                    junction_id=junction_id,
                    lane_id=lane_id,
                    target_state=SignalState.GREEN,
                    duration_seconds=EMERGENCY_GREEN_DURATION,
                    timestamp=now,
                    priority_score=1.0,
                    is_emergency_override=True,
                    reasoning=f"EMERGENCY OVERRIDE: ambulance detected in {lane_id}",
                )

        # 3. Return None if no active emergency
        return None

    def is_emergency_active(self, lane_id: str) -> bool:
        """Return True if an emergency is still active on a lane."""
        if lane_id not in self._emergency_active:
            return False
        return (time.time() - self._emergency_active[lane_id]) < self.cooldown_seconds

    def any_emergency_active(self) -> bool:
        return bool(self._emergency_active)

    # ── Internal ──────────────────────────────────────────────────────

    def _clear_expired(self, now: float) -> None:
        expired = [
            lid for lid, ts in self._emergency_active.items()
            if (now - ts) >= self.cooldown_seconds
        ]
        for lid in expired:
            del self._emergency_active[lid]
            logger.info(f"Emergency cooldown expired for lane {lid}.")
