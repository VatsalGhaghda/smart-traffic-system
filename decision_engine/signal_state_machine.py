"""
decision_engine/signal_state_machine.py — Traffic Signal FSM

Implements a state machine for each lane's traffic signal.
States: GREEN → YELLOW → RED → GREEN (standard cycle)

Emergency override and adaptive durations are handled externally
by DecisionController; this FSM simply manages state transitions
based on duration commands and elapsed time.
"""

from __future__ import annotations

import time
from typing import Dict, Optional
from loguru import logger

import config
from data_models import SignalState, SignalStatus


class SignalStateMachine:
    """
    Per-lane signal state machine.

    Tracks current state and remaining time. Call `tick()` each control cycle
    to advance the FSM based on elapsed time. Call `force_state()` for
    emergency overrides.

    Args:
        lane_id: identifies which lane this FSM controls.
        initial_state: starting state (default RED).
        initial_duration: starting duration in seconds.
    """

    def __init__(
        self,
        lane_id: str,
        initial_state: SignalState = SignalState.RED,
        initial_duration: float = config.SIGNAL_MIN_RED_DURATION,
    ):
        self.lane_id = lane_id
        self._state = initial_state
        self._duration_remaining = initial_duration
        self._last_tick = time.time()

    # ── Core FSM ─────────────────────────────────────────────────────

    def tick(self, dt: Optional[float] = None) -> SignalStatus:
        """
        Advance the FSM by `dt` seconds (auto-computed if None).

        If duration_remaining hits zero, advance to the next state:
            GREEN  → YELLOW (fixed transition)
            YELLOW → RED    (fixed transition)
            RED    → (waits for external command; stays RED)

        Returns:
            Current SignalStatus.
        """
        now = time.time()
        if dt is None:
            dt = now - self._last_tick
        self._last_tick = now

        self._duration_remaining = max(0.0, self._duration_remaining - dt)

        if self._duration_remaining <= 0:
            self._auto_transition()

        return self.status

    def set_green(self, duration: float) -> None:
        """Command the signal to GREEN for a given duration."""
        new_duration = max(
            config.SIGNAL_MIN_GREEN_DURATION,
            min(duration, config.SIGNAL_MAX_GREEN_DURATION),
        )
        if self._state != SignalState.GREEN:
            logger.debug(f"Signal [{self.lane_id}] → GREEN for {new_duration:.1f}s")
        self._state = SignalState.GREEN
        self._duration_remaining = new_duration

    def set_yellow(self) -> None:
        """Transition to YELLOW (always fixed duration)."""
        self._state = SignalState.YELLOW
        self._duration_remaining = config.SIGNAL_YELLOW_DURATION

    def set_red(self, duration: float = config.SIGNAL_MIN_RED_DURATION) -> None:
        """Command the signal to RED."""
        self._state = SignalState.RED
        self._duration_remaining = max(duration, config.SIGNAL_MIN_RED_DURATION)

    def force_state(self, state: SignalState, duration: float) -> None:
        """Force an immediate state (used for emergency override)."""
        logger.warning(f"Signal [{self.lane_id}] FORCED → {state.value} for {duration:.1f}s")
        self._state = state
        self._duration_remaining = duration

    # ── Properties ────────────────────────────────────────────────────

    @property
    def state(self) -> SignalState:
        return self._state

    @property
    def time_remaining(self) -> float:
        return self._duration_remaining

    @property
    def status(self) -> SignalStatus:
        return SignalStatus(
            lane_id=self.lane_id,
            state=self._state,
            time_remaining_seconds=self._duration_remaining,
        )

    # ── Internal ──────────────────────────────────────────────────────

    def _auto_transition(self) -> None:
        """Automatic state transition when duration expires."""
        if self._state == SignalState.GREEN:
            logger.debug(f"Signal [{self.lane_id}]: GREEN expired → YELLOW")
            self._state = SignalState.YELLOW
            self._duration_remaining = config.SIGNAL_YELLOW_DURATION

        elif self._state == SignalState.YELLOW:
            logger.debug(f"Signal [{self.lane_id}]: YELLOW expired → RED")
            self._state = SignalState.RED
            self._duration_remaining = config.SIGNAL_MIN_RED_DURATION

        # RED: stays until DecisionController issues a new GREEN command


class JunctionSignalController:
    """
    Manages SignalStateMachines for all lanes in a junction.
    Enforces mutual exclusion: only one lane GREEN at a time.
    """

    def __init__(self, junction_id: str, lane_ids: list[str]):
        self.junction_id = junction_id
        self._machines: Dict[str, SignalStateMachine] = {
            lid: SignalStateMachine(lid) for lid in lane_ids
        }
        self._active_green_lane: Optional[str] = None

    def tick_all(self) -> Dict[str, SignalStatus]:
        """Tick all FSMs and return current statuses."""
        return {lid: fsm.tick() for lid, fsm in self._machines.items()}

    def set_lane_green(self, lane_id: str, duration: float) -> None:
        """Set one lane to GREEN and all others to RED (mutual exclusion)."""
        if lane_id not in self._machines:
            logger.error(f"Unknown lane {lane_id} in junction {self.junction_id}")
            return

        for lid, fsm in self._machines.items():
            if lid == lane_id:
                fsm.set_green(duration)
            else:
                if fsm.state == SignalState.GREEN:
                    fsm.set_yellow()   # transition through YELLOW before RED

        self._active_green_lane = lane_id

    def force_green(self, lane_id: str, duration: float) -> None:
        """Emergency override: immediately force lane GREEN, all others RED."""
        logger.warning(
            f"EMERGENCY OVERRIDE: Junction {self.junction_id} → {lane_id} GREEN"
        )
        for lid, fsm in self._machines.items():
            if lid == lane_id:
                fsm.force_state(SignalState.GREEN, duration)
            else:
                fsm.force_state(SignalState.RED, duration + config.SIGNAL_YELLOW_DURATION)
        self._active_green_lane = lane_id

    def get_statuses(self) -> Dict[str, SignalStatus]:
        return {lid: fsm.status for lid, fsm in self._machines.items()}

    @property
    def active_green_lane(self) -> Optional[str]:
        return self._active_green_lane
