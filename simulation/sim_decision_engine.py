"""
simulation/sim_decision_engine.py — Independent Signal Logic
"""

from __future__ import annotations
from typing import Dict, Any

class SimDecisionEngine:
    def __init__(self, lane_ids: list[str]):
        self.lane_ids = lane_ids

        self.active_green_lane = lane_ids[0] if lane_ids else None
        self.pending_green_lane = self.active_green_lane
        self.state = "GREEN"
        self.state_elapsed = 0.0

        self.min_green = 8.0
        self.max_green = 28.0
        self.yellow_duration = 3.0
        self.all_red_duration = 1.5
        self.current_green_duration = self.min_green

        self.signal_statuses = {
            lid: {"state": "RED", "remaining_seconds": 0.0}
            for lid in lane_ids
        }
        if self.active_green_lane:
            self.signal_statuses[self.active_green_lane] = {
                "state": "GREEN",
                "remaining_seconds": self.current_green_duration,
            }

    def decide(self, sim_metrics: Dict[str, Dict[str, Any]], dt: float) -> Dict[str, Dict[str, Any]]:
        """Determine signal states using simulation-only queue, speed, and wait metrics."""
        if not self.lane_ids:
            return {}

        self.state_elapsed += dt

        if self.state == "GREEN":
            should_switch = False
            best_lane = self._select_highest_priority_lane(sim_metrics)
            self.current_green_duration = self._compute_green_duration(
                sim_metrics.get(self.active_green_lane, {})
            )

            if self.state_elapsed >= self.current_green_duration:
                should_switch = True
            elif self.state_elapsed >= self.min_green:
                active_metrics = sim_metrics.get(self.active_green_lane, {})
                active_q = active_metrics.get("queue_length", 0)
                active_wait = active_metrics.get("waiting_time", 0.0)
                active_count = active_metrics.get("vehicle_count", 0)
                other_lane_wait = sim_metrics.get(best_lane, {}).get("waiting_time", 0.0)
                other_lane_queue = sim_metrics.get(best_lane, {}).get("queue_length", 0)
                if best_lane != self.active_green_lane:
                    should_switch = (
                        (active_q == 0 and active_count <= 1)
                        or (other_lane_queue >= active_q + 3)
                        or (other_lane_wait > active_wait + 6.0 and active_q <= 1)
                    )

            if should_switch:
                self.pending_green_lane = best_lane
                self.state = "YELLOW"
                self.state_elapsed = 0.0

        elif self.state == "YELLOW":
            if self.state_elapsed >= self.yellow_duration:
                self.state = "ALL_RED"
                self.state_elapsed = 0.0

        elif self.state == "ALL_RED":
            if self.state_elapsed >= self.all_red_duration:
                self.active_green_lane = self.pending_green_lane or self._next_lane_round_robin()
                self.state = "GREEN"
                self.state_elapsed = 0.0

        return self._build_signal_snapshot()

    def _select_highest_priority_lane(self, sim_metrics: Dict[str, Dict[str, Any]]) -> str:
        best_lane = self.active_green_lane or self.lane_ids[0]
        best_score = float("-inf")

        max_queue = max((sim_metrics[lid].get("queue_length", 0) for lid in self.lane_ids), default=1)
        max_wait = max((sim_metrics[lid].get("waiting_time", 0.0) for lid in self.lane_ids), default=1.0)
        max_speed = max((sim_metrics[lid].get("avg_speed", 0.0) for lid in self.lane_ids), default=1.0)

        for lane_id in self.lane_ids:
            lane_metrics = sim_metrics.get(lane_id, {})
            queue_score = lane_metrics.get("queue_length", 0) / max(max_queue, 1)
            wait_score = lane_metrics.get("waiting_time", 0.0) / max(max_wait, 1.0)
            speed_score = 1.0 - (lane_metrics.get("avg_speed", 0.0) / max(max_speed, 1.0))
            score = 0.5 * queue_score + 0.3 * wait_score + 0.2 * speed_score
            if score > best_score:
                best_score = score
                best_lane = lane_id

        return best_lane

    def _next_lane_round_robin(self) -> str:
        if self.active_green_lane not in self.lane_ids:
            return self.lane_ids[0]
        idx = self.lane_ids.index(self.active_green_lane)
        return self.lane_ids[(idx + 1) % len(self.lane_ids)]

    def _compute_green_duration(self, active_metrics: Dict[str, Any]) -> float:
        queue_length = active_metrics.get("queue_length", 0)
        waiting_time = active_metrics.get("waiting_time", 0.0)
        vehicle_count = active_metrics.get("vehicle_count", 0)
        adaptive = 8.0 + (queue_length * 2.5) + min(waiting_time * 0.15, 6.0) + min(vehicle_count, 6)
        return max(self.min_green, min(adaptive, self.max_green))

    def _build_signal_snapshot(self) -> Dict[str, Dict[str, Any]]:
        statuses = {
            lane_id: {"state": "RED", "remaining_seconds": 0.0}
            for lane_id in self.lane_ids
        }

        if self.state == "GREEN" and self.active_green_lane:
            statuses[self.active_green_lane] = {
                "state": "GREEN",
                "remaining_seconds": max(0.0, self.current_green_duration - self.state_elapsed),
            }
        elif self.state == "YELLOW" and self.active_green_lane:
            statuses[self.active_green_lane] = {
                "state": "YELLOW",
                "remaining_seconds": max(0.0, self.yellow_duration - self.state_elapsed),
            }
        elif self.state == "ALL_RED":
            for lane_id in self.lane_ids:
                statuses[lane_id] = {
                    "state": "RED",
                    "remaining_seconds": max(0.0, self.all_red_duration - self.state_elapsed),
                }

        self.signal_statuses = statuses
        return statuses
