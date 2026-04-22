"""
simulation/engine.py — Core Simulation Orchestrator
"""

from __future__ import annotations
import numpy as np
import cv2
from typing import Dict, Any

import config
from simulation.lane import SimLane
from simulation.metrics import SimulationMetrics
from simulation.renderer import SimRenderer
from simulation.traffic_generator import TrafficGenerator
from simulation.sim_decision_engine import SimDecisionEngine

class SimulationEngine:
    def __init__(
        self,
        fps: int = config.SIMULATION_FPS,
        speed_multiplier: float = config.SIMULATION_SPEED_MULTIPLIER,
        substeps_per_frame: int = config.SIMULATION_SUBSTEPS_PER_FRAME,
    ):
        self.fps = fps
        self.speed_multiplier = max(0.1, speed_multiplier)
        self.substeps_per_frame = max(1, int(substeps_per_frame))
        self.dt = (1.0 / fps) * self.speed_multiplier
        
        self.renderer = SimRenderer()
        
        # Extract geometry from renderer
        cx, cy = self.renderer.center_x, self.renderer.center_y
        hw = self.renderer.road_width // 2
        lw = self.renderer.lane_width // 2
        
        # Setup lanes
        # Direction indicates the way cars travel.
        # lane_1 (North approach) travels South
        # lane_2 (East approach) travels West
        # lane_3 (South approach) travels North
        # lane_4 (West approach) travels East
        
        self.lanes: Dict[str, SimLane] = {
            "lane_1": SimLane("lane_1", "south", 
                              start_pos=(cx - lw, 0), 
                              stopline_pos=(cx - lw, cy - hw), 
                              end_pos=(cx - lw, self.renderer.height)),
            "lane_2": SimLane("lane_2", "west", 
                              start_pos=(self.renderer.width, cy - lw), 
                              stopline_pos=(cx + hw, cy - lw), 
                              end_pos=(0, cy - lw)),
            "lane_3": SimLane("lane_3", "north", 
                              start_pos=(cx + lw, self.renderer.height), 
                              stopline_pos=(cx + lw, cy + hw), 
                              end_pos=(cx + lw, 0)),
            "lane_4": SimLane("lane_4", "east", 
                              start_pos=(0, cy + lw), 
                              stopline_pos=(cx - hw, cy + lw), 
                              end_pos=(self.renderer.width, cy + lw)),
        }

        self.metrics_engine = SimulationMetrics(list(self.lanes.keys()))
        self.traffic_generator = TrafficGenerator(
            base_spawn_rate=0.4,
            lane_spawn_rates={
                "lane_1": 0.45,
                "lane_2": 0.30,
                "lane_3": 0.40,
                "lane_4": 0.35,
            },
        )
        self.decision_engine = SimDecisionEngine(list(self.lanes.keys()))

    def step(self) -> tuple[np.ndarray, dict, dict]:
        """
        Advance simulation for one rendered frame.
        Operates completely independently of the real pipeline.
        """
        sim_metrics: dict[str, dict] = {}
        sim_signal_statuses: dict[str, dict] = {}

        for _ in range(self.substeps_per_frame):
            sim_metrics, sim_signal_statuses = self._advance_once(self.dt)

        # 7. Render.
        frame = self.renderer.render(self.lanes)

        cv2.putText(frame, "SIMULATION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(
            frame,
            f"{self.speed_multiplier:.1f}x speed",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        return frame, sim_metrics, sim_signal_statuses

    def _advance_once(self, dt: float) -> tuple[dict, dict]:
        """Advance the synthetic world by a single internal simulation tick."""

        # 1. Synthetic traffic generation.
        self.traffic_generator.generate(self.lanes, dt)

        # 2. Compute simulation-only metrics from synthetic lane state.
        decision_metrics = self.metrics_engine.compute(self.lanes, dt, accumulate_wait=True)

        # 3. Make simulation-only signal decisions.
        sim_signal_statuses = self.decision_engine.decide(decision_metrics, dt)

        # 4. Apply signal to each synthetic lane.
        for lid, lane in self.lanes.items():
            lane.signal_state = sim_signal_statuses.get(lid, {}).get("state", "RED")

        # 5. Update synthetic vehicle physics and collect exits.
        exited_by_lane: Dict[str, list] = {}
        for lid, lane in self.lanes.items():
            signal_state = sim_signal_statuses.get(lid, {}).get("state", "RED")
            exited_by_lane[lid] = lane.update(dt, signal_state)

        # 6. Update throughput and waiting-time aggregates.
        self.metrics_engine.record_exits(exited_by_lane)
        sim_metrics = self.metrics_engine.compute(self.lanes, dt, accumulate_wait=False)
        return sim_metrics, sim_signal_statuses
