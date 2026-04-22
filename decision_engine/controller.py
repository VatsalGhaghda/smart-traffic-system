"""
decision_engine/controller.py — Main Decision Controller

Orchestrates all decision sub-components (priority, FSM, emergency, weather)
to produce SignalCommand objects each control cycle. Logs decisions with
full reasoning metadata.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger

import config
from data_models import (
    FrameMetrics, LaneMetrics, SignalCommand, SignalState, SignalStatus,
    WeatherData, PredictionResult,
)
from decision_engine.waiting_time_tracker import WaitingTimeTracker
from decision_engine.priority_scorer import PriorityScorer
from decision_engine.signal_state_machine import JunctionSignalController
from decision_engine.emergency_handler import EmergencyHandler
from decision_engine.weather_adjuster import WeatherAdjuster


class DecisionController:
    """
    Top-level Decision Engine for one junction.

    Each control cycle call `decide()` with the latest FrameMetrics
    and optional PredictionResults. Returns a list of SignalCommands
    and updates the internal signal FSMs.

    Args:
        junction_id: identifier of the junction this controller manages.
        lane_ids: list of lane IDs in this junction.
    """

    def __init__(
        self,
        junction_id: str,
        lane_ids: List[str],
        log_file: Optional[str] = config.SIGNAL_LOG_FILE,
    ):
        self.junction_id = junction_id
        self.lane_ids = lane_ids
        self.log_file = Path(log_file) if log_file else None

        # Sub-components
        self._wait_tracker = WaitingTimeTracker(lane_ids)
        self._scorer = PriorityScorer()
        self._signal_ctrl = JunctionSignalController(junction_id, lane_ids)
        self._emergency = EmergencyHandler()
        self._weather = WeatherAdjuster()

        # State
        self._last_decision_time = time.time()
        self._cycle_counter = 0

        if self.log_file:
            self.log_file.parent.mkdir(exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────

    def decide(
        self,
        frame_metrics: FrameMetrics,
        predictions: Optional[Dict[str, PredictionResult]] = None,
    ) -> List[SignalCommand]:
        """
        Run one decision cycle.

        Returns:
            List of SignalCommand (usually one GREEN command for winner lane,
            plus RED commands for the rest). Empty if emergency override handled.
        """
        now = time.time()
        dt = now - self._last_decision_time
        self._last_decision_time = now
        self._cycle_counter += 1

        # 1. Tick all FSMs
        self._signal_ctrl.tick_all()

        # 2. Update waiting times
        statuses = self._signal_ctrl.get_statuses()
        waiting_times = {
            lid: self._wait_tracker.tick(lid, statuses[lid].state)
            for lid in self.lane_ids
        }

        # 3. Emergency check — takes absolute priority
        lane_metrics = frame_metrics.lane_metrics

        # ── CRITICAL FIX: filter to this junction's own lanes only ────
        # Without this filter, the scorer may select a lane from a different
        # junction, causing set_lane_green() to receive an unknown lane_id
        # and log the "Unknown lane" error.
        own_lane_metrics = {
            lid: lm for lid, lm in lane_metrics.items()
            if lid in self.lane_ids
        }
        own_waiting_times = {
            lid: wt for lid, wt in waiting_times.items()
            if lid in self.lane_ids
        }

        emergency_cmd = self._emergency.check_and_handle(own_lane_metrics, self.junction_id)
        if emergency_cmd:
            self._signal_ctrl.force_green(emergency_cmd.lane_id, emergency_cmd.duration_seconds)
            self._log_command(emergency_cmd)
            return [emergency_cmd]

        # 4. Get weather multiplier
        weather: WeatherData = self._weather.get_weather()

        # 5. Compute priority scores (optionally boosted by predictions)
        boosted_metrics = self._apply_prediction_boost(own_lane_metrics, predictions)
        scores = self._scorer.compute(boosted_metrics, own_waiting_times)

        if not scores:
            return []

        # 6. Select highest-priority lane
        winner = scores[0]

        # 7. Compute adaptive green duration
        base_duration = self._compute_base_duration(winner.score, winner.waiting_time_seconds)
        adjusted_duration = base_duration * weather.multiplier
        adjusted_duration = max(
            config.SIGNAL_MIN_GREEN_DURATION,
            min(adjusted_duration, config.SIGNAL_MAX_GREEN_DURATION),
        )

        # 8. Issue green command to winner, others go/stay RED
        current_statuses = self._signal_ctrl.get_statuses()
        active_green = self._signal_ctrl.active_green_lane

        commands: List[SignalCommand] = []

        # Only change signal if the winner is different from the current green,
        # or if the current green has already expired (state is no longer GREEN).
        current_green_state = (
            current_statuses[winner.lane_id].state
            if winner.lane_id in current_statuses
            else None
        )
        should_switch = (
            active_green != winner.lane_id
            or current_green_state != SignalState.GREEN
        )

        if should_switch:
            self._signal_ctrl.set_lane_green(winner.lane_id, adjusted_duration)
            logger.info(
                f"[{self.junction_id}] → GREEN: {winner.lane_id} "
                f"(score={winner.score:.4f}, wait={winner.waiting_time_seconds:.1f}s) "
                f"for {adjusted_duration:.1f}s | "
                f"Displaced: {active_green or 'none'} | "
                f"cycle={self._cycle_counter}"
            )

            reasoning = (
                f"Winner: {winner.lane_id} | score={winner.score:.4f} | "
                f"{winner.reasoning} | "
                f"base_duration={base_duration:.1f}s × weather({weather.condition})={weather.multiplier:.2f} "
                f"→ {adjusted_duration:.1f}s GREEN | "
                f"cycle={self._cycle_counter}"
            )

            cmd = SignalCommand(
                junction_id=self.junction_id,
                lane_id=winner.lane_id,
                target_state=SignalState.GREEN,
                duration_seconds=adjusted_duration,
                timestamp=now,
                priority_score=winner.score,
                weather_multiplier=weather.multiplier,
                is_emergency_override=False,
                reasoning=reasoning,
            )
            commands.append(cmd)
            self._log_command(cmd)

        return commands

    def get_signal_statuses(self) -> Dict[str, SignalStatus]:
        """Return current signal states for all lanes."""
        return self._signal_ctrl.get_statuses()

    def get_current_weather(self) -> WeatherData:
        return self._weather.get_weather()

    # ── Internal ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_base_duration(priority_score: float, waiting_time: float) -> float:
        """
        Map priority score (0–1) and waiting time to a base green duration.
        High priority (0.8+) → SIGNAL_MAX_GREEN_DURATION.
        Low priority (0–0.2) → SIGNAL_MIN_GREEN_DURATION.
        """
        min_d = config.SIGNAL_MIN_GREEN_DURATION
        max_d = config.SIGNAL_MAX_GREEN_DURATION
        # Linear interpolation by score
        duration = min_d + priority_score * (max_d - min_d)
        # Waiting time bonus: +1s per 10s of wait, cap at 15s extra
        wait_bonus = min(waiting_time / 10.0, 15.0)
        return duration + wait_bonus

    @staticmethod
    def _apply_prediction_boost(
        lane_metrics: Dict[str, LaneMetrics],
        predictions: Optional[Dict[str, PredictionResult]],
    ) -> Dict[str, LaneMetrics]:
        """
        Boost vehicle count in metrics for lanes predicted to become congested.
        This allows the scorer to act proactively.
        """
        if not predictions:
            return lane_metrics

        boosted = dict(lane_metrics)
        for lane_id, pred in predictions.items():
            if lane_id in boosted:
                lm = boosted[lane_id]
                from data_models import FlowState
                if pred.predicted_flow_state == FlowState.CONGESTED:
                    # Create a copy with an inflated count for scoring purposes
                    import copy
                    lm_copy = copy.copy(lm)
                    lm_copy.vehicle_count = max(
                        lm.vehicle_count,
                        int(pred.predicted_vehicle_count),
                    )
                    boosted[lane_id] = lm_copy
        return boosted

    def _log_command(self, cmd: SignalCommand) -> None:
        if self.log_file is None:
            return
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(cmd.to_dict()) + "\n")
        except Exception as exc:
            logger.warning(f"DecisionController: log write failed: {exc}")
