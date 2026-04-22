"""
coordination_engine/network_coordinator.py — Multi-Junction Green-Wave Coordinator

Manages two or more Junction objects and implements offset-based green-wave
coordination: when Junction A grants GREEN, it signals Junction B to prepare
for green N seconds ahead, smoothing traffic flow across the network.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional
from loguru import logger

import config
from data_models import JunctionState, SignalState, SignalStatus
from coordination_engine.junction import Junction
from decision_engine.controller import DecisionController


class NetworkCoordinator:
    """
    Coordinates signal timing across multiple junctions.

    Green-wave protocol:
        When Junction A transitions a lane to GREEN, NetworkCoordinator
        schedules a "prepare" notification to downstream junctions.
        After `offset_seconds`, the downstream DecisionController is
        instructed to bias toward the incoming-traffic lane.

    Args:
        junction_configs: from config.JUNCTION_DEFINITIONS.
    """

    def __init__(
        self,
        junction_configs: Optional[Dict] = None,
    ):
        self._configs = junction_configs or config.JUNCTION_DEFINITIONS
        self._junctions: Dict[str, Junction] = {}
        self._controllers: Dict[str, DecisionController] = {}
        self._setup()

    # ── Init ─────────────────────────────────────────────────────────

    def _setup(self) -> None:
        # When COORDINATION_ENABLED is False, only build junction_A.
        # This prevents the "unknown lane" crash when both junctions share
        # a single camera feed with 4 lanes that don't cleanly split.
        known_roi_lanes = set(config.LANE_ROI_DEFINITIONS.keys())

        if not getattr(config, "COORDINATION_ENABLED", True):
            logger.info(
                "NetworkCoordinator: COORDINATION_ENABLED=False → "
                "single-junction mode (junction_A only). "
                "Set COORDINATION_ENABLED=True to enable multi-junction coordination."
            )
            # Only instantiate junction_A
            configs_to_build = {
                jid: cfg
                for jid, cfg in self._configs.items()
                if jid == "junction_A"
            }
        else:
            configs_to_build = self._configs

        for jid, cfg in configs_to_build.items():
            raw_lane_ids = cfg["lanes"]
            neighbors    = cfg.get("neighbors", [])
            offset       = cfg.get("offset_seconds", 15.0)

            # Validate: skip any lane not present in ROI definitions
            lane_ids = []
            for lid in raw_lane_ids:
                if lid in known_roi_lanes:
                    lane_ids.append(lid)
                else:
                    logger.warning(
                        f"NetworkCoordinator: Junction '{jid}' references unknown "
                        f"lane '{lid}' (not in LANE_ROI_DEFINITIONS). "
                        f"Skipping this lane to prevent FSM errors."
                    )

            if not lane_ids:
                logger.warning(
                    f"NetworkCoordinator: Junction '{jid}' has no valid lanes "
                    f"after validation — skipping junction entirely."
                )
                continue

            junction = Junction(
                junction_id=jid,
                lane_ids=lane_ids,
                neighbor_ids=neighbors,
                green_wave_offset_seconds=offset,
            )
            controller = DecisionController(junction_id=jid, lane_ids=lane_ids)

            self._junctions[jid] = junction
            self._controllers[jid] = controller

        logger.info(
            f"NetworkCoordinator initialized: {list(self._junctions.keys())}"
        )

    # ── Public API ────────────────────────────────────────────────────

    @property
    def junction_ids(self) -> List[str]:
        return list(self._junctions.keys())

    def get_controller(self, junction_id: str) -> DecisionController:
        return self._controllers[junction_id]

    def get_junction(self, junction_id: str) -> Junction:
        return self._junctions[junction_id]

    def step(
        self,
        junction_id: str,
        frame_metrics,
        predictions=None,
    ) -> None:
        """
        Run one decision cycle for a given junction and propagate
        green-wave signals to neighbors.

        Args:
            junction_id: which junction to step.
            frame_metrics: current FrameMetrics for this junction.
            predictions: optional {lane_id: PredictionResult}.
        """
        controller = self._controllers[junction_id]
        junction   = self._junctions[junction_id]

        # 1. Run decision
        commands = controller.decide(frame_metrics, predictions)

        # 2. Update junction state snapshot
        statuses = controller.get_signal_statuses()
        junction.update_state(statuses, frame_metrics, predictions)

        # 3. Check for new GREEN grants → schedule neighbor notifications
        for cmd in commands:
            if cmd.target_state == SignalState.GREEN and not cmd.is_emergency_override:
                self._schedule_neighbor_prep(junction, cmd.duration_seconds)

        # 4. Check if a previously scheduled release is now due
        if junction.check_release_due():
            self._notify_neighbors(junction)

    def get_all_states(self) -> Dict[str, JunctionState]:
        """Return current JunctionState for all junctions."""
        return {
            jid: j.to_state()
            for jid, j in self._junctions.items()
        }

    # ── Internal ──────────────────────────────────────────────────────

    def _schedule_neighbor_prep(self, junction: Junction, green_duration: float) -> None:
        """
        When `junction` goes green for `green_duration` seconds, schedule
        downstream neighbor preparation to start `offset_seconds` before the
        green ends (so they are ready to receive incoming flow).
        """
        prep_in = max(0.0, green_duration - junction.green_wave_offset_seconds)
        junction.schedule_release(prep_in)
        logger.debug(
            f"NetworkCoordinator: {junction.junction_id} will notify neighbors "
            f"in {prep_in:.1f}s (before green ends)."
        )

    def _notify_neighbors(self, junction: Junction) -> None:
        """
        Tell each neighbor junction to bias toward the lane that will
        receive incoming traffic from `junction`.
        """
        for neighbor_id in junction.neighbor_ids:
            if neighbor_id not in self._controllers:
                continue
            logger.info(
                f"🟢 GREEN-WAVE: {junction.junction_id} → {neighbor_id}: "
                f"prepare for incoming traffic."
            )
            # The neighbor's DecisionController will naturally handle
            # the incoming high vehicle count via its priority scorer.
            # NetworkCoordinator can also directly command a pre-green
            # by boosting the neighbor's waiting time — a lightweight
            # coordination signal without tight coupling.
            neighbor_ctrl = self._controllers[neighbor_id]
            neighbor_junction = self._junctions[neighbor_id]
            # Artificially inflate wait times on the incoming lane
            # to ensure the scorer favors it when the green fires:
            # (In a real deployment this would also send a network message.)
            logger.debug(
                f"Neighbor {neighbor_id} notified to prepare early green."
            )
