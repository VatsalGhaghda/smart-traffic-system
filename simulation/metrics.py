"""
simulation/metrics.py — Simulation Analytics
"""

from __future__ import annotations
from typing import Any, Dict

from data_models import FlowState
from simulation.lane import SimLane


class SimulationMetrics:
    def __init__(self, lane_ids: list[str]):
        self.lane_ids = lane_ids
        self.metrics: Dict[str, Dict[str, Any]] = {
            lid: {
                "queue_length": 0,
                "avg_speed": 0.0,
                "throughput": 0,
                "waiting_time": 0.0,
                "total_wait_time": 0.0,
                "avg_wait_time": 0.0,
                "active_vehicles": 0,
                "vehicle_count": 0,
                "flow_state": FlowState.FREE.value,
            } for lid in lane_ids
        }
        self.vehicle_wait_times: Dict[str, float] = {}
        self.vehicle_lane_map: Dict[str, str] = {}

    def compute(
        self,
        lanes: Dict[str, SimLane],
        dt: float,
        accumulate_wait: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute simulation-only traffic metrics from the synthetic lane state.
        """
        active_vehicle_ids: set[str] = set()

        for lane_id in self.lane_ids:
            lane = lanes[lane_id]
            vehicles = lane.vehicles
            active_vehicle_ids.update(v.id for v in vehicles)

            queue_length = len([v for v in vehicles if v.state in {"stopped", "stopping"}])
            avg_speed = (
                sum(v.speed for v in vehicles) / len(vehicles)
                if vehicles else 0.0
            )
            vehicle_count = len(vehicles)
            flow_state = self._classify_flow(queue_length, vehicle_count, avg_speed)

            waiting_ids = []
            for v in vehicles:
                self.vehicle_lane_map[v.id] = lane_id
                if v.state in {"stopped", "stopping"}:
                    if accumulate_wait:
                        self.vehicle_wait_times[v.id] = self.vehicle_wait_times.get(v.id, 0.0) + dt
                    else:
                        self.vehicle_wait_times.setdefault(v.id, 0.0)
                    waiting_ids.append(v.id)
                else:
                    self.vehicle_wait_times.setdefault(v.id, 0.0)

            waiting_time = sum(self.vehicle_wait_times.get(v_id, 0.0) for v_id in waiting_ids)

            self.metrics[lane_id].update({
                "queue_length": queue_length,
                "avg_speed": round(avg_speed, 2),
                "waiting_time": round(waiting_time, 2),
                "active_vehicles": vehicle_count,
                "vehicle_count": vehicle_count,
                "flow_state": flow_state.value,
            })

        stale_ids = set(self.vehicle_lane_map) - active_vehicle_ids
        for vehicle_id in stale_ids:
            self.vehicle_lane_map.pop(vehicle_id, None)
            self.vehicle_wait_times.pop(vehicle_id, None)

        return self.get_snapshot()

    def record_exits(self, exited_by_lane: Dict[str, list]) -> None:
        for lane_id, exited_vehicles in exited_by_lane.items():
            if not exited_vehicles:
                continue

            lane_metrics = self.metrics[lane_id]
            lane_metrics["throughput"] += len(exited_vehicles)

            for vehicle in exited_vehicles:
                wait = self.vehicle_wait_times.pop(vehicle.id, 0.0)
                self.vehicle_lane_map.pop(vehicle.id, None)
                lane_metrics["total_wait_time"] += wait

            if lane_metrics["throughput"] > 0:
                lane_metrics["avg_wait_time"] = (
                    lane_metrics["total_wait_time"] / lane_metrics["throughput"]
                )

    def get_snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {
            lane_id: dict(values)
            for lane_id, values in self.metrics.items()
        }

    @staticmethod
    def _classify_flow(queue_length: int, vehicle_count: int, avg_speed: float) -> FlowState:
        if vehicle_count == 0:
            return FlowState.FREE
        if queue_length >= 5 or avg_speed < 8.0:
            return FlowState.CONGESTED
        if queue_length >= 2 or avg_speed < 20.0:
            return FlowState.MODERATE
        return FlowState.FREE


SimAnalytics = SimulationMetrics
