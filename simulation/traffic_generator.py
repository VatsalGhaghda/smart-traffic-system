"""
simulation/traffic_generator.py — Independent Traffic Spawner
"""

from __future__ import annotations
import random
from typing import Dict, Optional
from simulation.lane import SimLane

class TrafficGenerator:
    def __init__(
        self,
        base_spawn_rate: float = 0.5,
        lane_spawn_rates: Optional[Dict[str, float]] = None,
        jitter_range: tuple[float, float] = (0.75, 1.25),
    ):
        # Average cars per second per lane.
        self.base_spawn_rate = base_spawn_rate
        self.lane_spawn_rates = lane_spawn_rates or {}
        self.jitter_range = jitter_range

    def get_lane_spawn_rate(self, lane_id: str) -> float:
        return self.lane_spawn_rates.get(lane_id, self.base_spawn_rate)

    def generate(self, lanes: Dict[str, SimLane], dt: float) -> Dict[str, int]:
        """Spawn vehicles over time using per-lane stochastic arrival rates."""
        spawned_counts: Dict[str, int] = {}

        for lane_id, lane in lanes.items():
            base_rate = self.get_lane_spawn_rate(lane_id)
            jitter = random.uniform(*self.jitter_range)
            effective_rate = max(0.0, base_rate * jitter)

            lane.spawn_accumulator += effective_rate * dt

            spawned = 0
            if lane.spawn_accumulator >= 1.0:
                if lane.spawn_vehicle():
                    lane.spawn_accumulator -= 1.0
                    spawned = 1
                else:
                    # Keep some pressure so congested lanes still receive arrivals.
                    lane.spawn_accumulator = min(lane.spawn_accumulator, 0.95)

            spawned_counts[lane_id] = spawned

        return spawned_counts
