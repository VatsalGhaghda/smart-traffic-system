"""
tests/test_bugfixes.py — Regression tests for the 4 runtime bugs fixed.

All tests use fully synthetic data (no video file, no API key required).

Bugs covered:
  BUG-1  "Unknown lane lane_1 in junction_B": DecisionController must filter
          frame_metrics to its own lanes before scoring / FSM calls.
  BUG-2  Multiple lanes GREEN simultaneously: JunctionSignalController must
          enforce mutual exclusion; only 1 GREEN lane per junction.
  BUG-3  All lanes CONGESTED: empty lanes → FREE; speed=0 → occupancy fallback.
  BUG-4  Unknown lane IDs passed to the FSM should log + skip, not crash.
"""

import time
import pytest

from data_models import (
    FrameMetrics, LaneMetrics, FlowState, SignalState, BoundingBox, TrackedObject
)
from decision_engine.signal_state_machine import JunctionSignalController
from decision_engine.controller import DecisionController
from traffic_metrics.lane_analyzer import LaneAnalyzer
from vision_engine.roi_manager import ROIManager
from traffic_metrics.speed_estimator import SpeedEstimator


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_lane_metrics(lane_id, count=5, speed=30.0, emergency=False, occupancy=0.1):
    return LaneMetrics(
        lane_id=lane_id,
        timestamp=time.time(),
        frame_index=0,
        vehicle_count=count,
        vehicle_ids=list(range(count)),
        avg_speed_kmh=speed,
        max_speed_kmh=speed,
        min_speed_kmh=speed,
        flow_state=FlowState.MODERATE,
        density=0.5,
        occupancy_ratio=occupancy,
        emergency_vehicle_present=emergency,
    )


def make_frame_metrics(lane_metrics_dict):
    return FrameMetrics(
        frame_index=0,
        timestamp=time.time(),
        lane_metrics=lane_metrics_dict,
    )


# ──────────────────────────────────────────────────────────────────────────────
# BUG-1: Controller must filter lane_metrics to its own lanes
# ──────────────────────────────────────────────────────────────────────────────

class TestControllerLaneFiltering:
    """
    Regression test for: "Unknown lane lane_1 in junction_B"

    The DecisionController for junction_B (owning only lane_3, lane_4) must
    not pass lane_1 or lane_2 to its internal FSM, even when the shared
    FrameMetrics contains all 4 lanes.
    """

    def test_controller_only_uses_own_lanes(self):
        """
        Controller for junction_B must choose its GREEN lane only from
        {lane_3, lane_4}, never from lane_1 or lane_2.
        """
        ctrl = DecisionController(
            junction_id="junction_B",
            lane_ids=["lane_3", "lane_4"],
            log_file=None,
        )

        # Frame metrics contains all 4 lanes (simulates the shared feed)
        all_metrics = {
            "lane_1": make_lane_metrics("lane_1", count=20, speed=0.0),  # very high priority
            "lane_2": make_lane_metrics("lane_2", count=15, speed=0.0),
            "lane_3": make_lane_metrics("lane_3", count=5,  speed=10.0),
            "lane_4": make_lane_metrics("lane_4", count=2,  speed=20.0),
        }
        fm = make_frame_metrics(all_metrics)

        commands = ctrl.decide(fm)

        # If a command was issued, it must reference only lane_3 or lane_4
        for cmd in commands:
            assert cmd.lane_id in {"lane_3", "lane_4"}, (
                f"Controller for junction_B issued a command for '{cmd.lane_id}' "
                f"which is not in its lane_ids!"
            )

    def test_no_crash_when_frame_metrics_has_foreign_lanes(self):
        """
        Controller must not raise any exception when frame_metrics contains
        lanes outside its jurisdiction.
        """
        ctrl = DecisionController(
            junction_id="junction_B",
            lane_ids=["lane_3", "lane_4"],
            log_file=None,
        )
        all_metrics = {f"lane_{i}": make_lane_metrics(f"lane_{i}") for i in range(1, 9)}
        fm = make_frame_metrics(all_metrics)
        # Must not raise
        ctrl.decide(fm)

    def test_signal_statuses_only_contain_own_lanes(self):
        """
        get_signal_statuses() should only return entries for the junction's lanes.
        """
        ctrl = DecisionController(
            junction_id="junction_A",
            lane_ids=["lane_1", "lane_2"],
            log_file=None,
        )
        fm = make_frame_metrics({
            "lane_1": make_lane_metrics("lane_1"),
            "lane_2": make_lane_metrics("lane_2"),
            "lane_3": make_lane_metrics("lane_3"),  # foreign
        })
        ctrl.decide(fm)
        statuses = ctrl.get_signal_statuses()
        assert set(statuses.keys()) == {"lane_1", "lane_2"}, (
            f"Signal statuses contain unexpected lanes: {set(statuses.keys())}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# BUG-2: Only one lane GREEN per junction at any time
# ──────────────────────────────────────────────────────────────────────────────

class TestSingleGreenEnforcement:
    """
    Regression tests for mutual exclusion: only 1 lane GREEN per junction.
    """

    def test_only_one_green_after_set_lane_green(self):
        """
        After set_lane_green(), exactly 1 lane should be GREEN or transitioning.
        All others must be YELLOW (transitioning) or RED.
        """
        ctrl = JunctionSignalController("jA", ["l1", "l2", "l3", "l4"])
        ctrl.set_lane_green("l1", 30.0)
        statuses = ctrl.get_statuses()

        greens = [lid for lid, s in statuses.items() if s.state == SignalState.GREEN]
        assert len(greens) == 1, f"Expected 1 GREEN, got {greens}"
        assert greens[0] == "l1"

    def test_switch_green_lane_leaves_only_one_green(self):
        """
        Switching GREEN from l1 to l2 must result in exactly 1 GREEN lane.
        """
        ctrl = JunctionSignalController("jA", ["l1", "l2", "l3"])
        ctrl.set_lane_green("l1", 30.0)
        ctrl.set_lane_green("l2", 30.0)
        statuses = ctrl.get_statuses()

        greens = [lid for lid, s in statuses.items() if s.state == SignalState.GREEN]
        assert len(greens) == 1, f"Expected 1 GREEN after switch, got {greens}"
        assert greens[0] == "l2"

    def test_repeated_calls_never_produce_multiple_greens(self):
        """
        Even if set_lane_green() is called many times with different lanes,
        there must never be more than 1 GREEN lane.
        """
        ctrl = JunctionSignalController("jA", ["l1", "l2", "l3", "l4"])
        for lane in ["l1", "l2", "l3", "l4", "l1", "l3"]:
            ctrl.set_lane_green(lane, 30.0)
            statuses = ctrl.get_statuses()
            greens = [lid for lid, s in statuses.items() if s.state == SignalState.GREEN]
            assert len(greens) <= 1, f"Multiple GREENs after setting {lane}: {greens}"

    def test_unknown_lane_set_green_does_not_crash(self):
        """
        Passing an unknown lane_id to set_lane_green must log an error
        and return without raising an exception.
        """
        ctrl = JunctionSignalController("jA", ["l1", "l2"])
        # Must not raise
        ctrl.set_lane_green("lane_DOES_NOT_EXIST", 30.0)
        # State must be unchanged
        statuses = ctrl.get_statuses()
        greens = [lid for lid, s in statuses.items() if s.state == SignalState.GREEN]
        assert len(greens) == 0, "No GREEN should be set after an unknown lane call"


# ──────────────────────────────────────────────────────────────────────────────
# BUG-3: Flow-state classification should not default everything to CONGESTED
# ──────────────────────────────────────────────────────────────────────────────

class TestFlowStateCalibration:
    """
    Regression tests for the improved flow state classifier.
    """

    def test_empty_lane_is_always_free(self):
        """0 vehicles → FREE regardless of speed or occupancy."""
        state = LaneAnalyzer._classify_flow_state(0, 0.0, occupancy_ratio=0.5)
        assert state == FlowState.FREE, "Empty lane must be FREE"

    def test_empty_lane_free_even_with_zero_speed(self):
        state = LaneAnalyzer._classify_flow_state(0, 0.0, 0.0)
        assert state == FlowState.FREE

    def test_speed_zero_low_occupancy_is_free(self):
        """
        When avg_speed==0 (new vehicles, no history) but lane occupancy is low
        (< FLOW_OCCUPANCY_FREE_THRESHOLD=5%), should classify as FREE, not CONGESTED.
        """
        state = LaneAnalyzer._classify_flow_state(1, 0.0, occupancy_ratio=0.02)
        assert state == FlowState.FREE, (
            "Low-count, low-occupancy lane with no speed history should be FREE"
        )

    def test_speed_zero_medium_occupancy_is_moderate(self):
        """
        When avg_speed==0 but occupancy is moderate (5–20%), should be MODERATE.
        """
        state = LaneAnalyzer._classify_flow_state(3, 0.0, occupancy_ratio=0.10)
        assert state == FlowState.MODERATE

    def test_speed_zero_high_occupancy_is_congested(self):
        """
        When avg_speed==0 and occupancy is high (>20%), should be CONGESTED.
        """
        state = LaneAnalyzer._classify_flow_state(8, 0.0, occupancy_ratio=0.35)
        assert state == FlowState.CONGESTED

    def test_low_speed_few_vehicles_is_moderate(self):
        """
        5 km/h, 3 vehicles: meets MODERATE threshold (speed≥5, count≤10).
        """
        state = LaneAnalyzer._classify_flow_state(3, 5.5, occupancy_ratio=0.1)
        assert state == FlowState.MODERATE

    def test_free_flow_at_realistic_junction_speed(self):
        """
        20 km/h, 2 vehicles: meets FREE threshold (speed≥15, count≤4).
        """
        state = LaneAnalyzer._classify_flow_state(2, 20.0, occupancy_ratio=0.03)
        assert state == FlowState.FREE

    def test_congested_with_many_slow_vehicles(self):
        """12 vehicles at 3 km/h → CONGESTED (count > MODERATE.max_vehicles=10)."""
        state = LaneAnalyzer._classify_flow_state(12, 3.0, occupancy_ratio=0.4)
        assert state == FlowState.CONGESTED


# ──────────────────────────────────────────────────────────────────────────────
# BUG-4: Coordination lane validation
# ──────────────────────────────────────────────────────────────────────────────

class TestCoordinationLaneValidation:
    """
    Tests that the NetworkCoordinator skips unknown lanes safely.
    We test the JunctionSignalController directly (no coordinator import needed).
    """

    def test_fsm_unknown_lane_id_does_not_crash(self):
        """
        JunctionSignalController.set_lane_green() with an unknown lane_id
        must not raise an exception (it logs and returns).
        """
        ctrl = JunctionSignalController("jTest", ["lane_3", "lane_4"])
        # lane_1 is foreign to this junction
        ctrl.set_lane_green("lane_1", 30.0)  # should not raise

    def test_fsm_statuses_only_for_known_lanes(self):
        """
        get_statuses() returns only the lanes the FSM was initialised with.
        """
        ctrl = JunctionSignalController("jTest", ["lane_3", "lane_4"])
        statuses = ctrl.get_statuses()
        assert set(statuses.keys()) == {"lane_3", "lane_4"}

    def test_controller_decide_with_empty_own_lane_metrics(self):
        """
        If the FrameMetrics has no lanes that belong to this controller,
        decide() should return an empty list rather than crash.
        """
        ctrl = DecisionController(
            junction_id="junction_B",
            lane_ids=["lane_3", "lane_4"],
            log_file=None,
        )
        # Frame metrics has only lane_1 and lane_2 (foreign)
        fm = make_frame_metrics({
            "lane_1": make_lane_metrics("lane_1", count=10),
            "lane_2": make_lane_metrics("lane_2", count=8),
        })
        commands = ctrl.decide(fm)
        # No own lanes → scorer returns empty → commands is empty
        assert commands == [], (
            f"Expected empty commands list when no own lanes are in frame_metrics, "
            f"got: {commands}"
        )
