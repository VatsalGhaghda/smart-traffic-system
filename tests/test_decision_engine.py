"""
tests/test_decision_engine.py — Unit Tests for the Decision Engine

Tests PriorityScorer, SignalStateMachine, EmergencyHandler, and
WaitingTimeTracker entirely with synthetic data.
"""

import time
import pytest

from data_models import LaneMetrics, FlowState, SignalState
from decision_engine.priority_scorer import PriorityScorer
from decision_engine.signal_state_machine import SignalStateMachine, JunctionSignalController
from decision_engine.emergency_handler import EmergencyHandler
from decision_engine.waiting_time_tracker import WaitingTimeTracker


# ─────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────

def make_lane_metrics(lane_id, count=5, speed=30.0, emergency=False):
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
        occupancy_ratio=0.3,
        emergency_vehicle_present=emergency,
    )


# ─────────────────────────────────────────────────────
# PriorityScorer Tests
# ─────────────────────────────────────────────────────

class TestPriorityScorer:
    def test_scores_all_lanes_returned(self):
        scorer = PriorityScorer()
        lane_metrics = {
            "lane_1": make_lane_metrics("lane_1", count=10, speed=10.0),
            "lane_2": make_lane_metrics("lane_2", count=2,  speed=60.0),
        }
        waiting = {"lane_1": 60.0, "lane_2": 5.0}
        scores = scorer.compute(lane_metrics, waiting)
        assert len(scores) == 2

    def test_congested_lane_scores_higher(self):
        """A congested, slow, long-waiting lane should outrank a free/fast/fresh lane."""
        scorer = PriorityScorer()
        lane_metrics = {
            "lane_A": make_lane_metrics("lane_A", count=15, speed=5.0),
            "lane_B": make_lane_metrics("lane_B", count=1,  speed=80.0),
        }
        waiting = {"lane_A": 120.0, "lane_B": 2.0}
        scores = scorer.compute(lane_metrics, waiting)
        assert scores[0].lane_id == "lane_A"

    def test_score_range_zero_to_one(self):
        scorer = PriorityScorer()
        lm = {
            "l1": make_lane_metrics("l1", count=8, speed=20.0),
            "l2": make_lane_metrics("l2", count=3, speed=50.0),
            "l3": make_lane_metrics("l3", count=0, speed=0.0),
        }
        waiting = {"l1": 30, "l2": 10, "l3": 0}
        for s in scorer.compute(lm, waiting):
            assert 0.0 <= s.score <= 1.0

    def test_empty_metrics_returns_empty(self):
        scorer = PriorityScorer()
        assert scorer.compute({}, {}) == []

    def test_weights_normalize_if_not_sum_to_one(self):
        """Weights that don't sum to 1 should be auto-normalized without crash."""
        scorer = PriorityScorer(w_count=2.0, w_speed=2.0, w_wait=2.0)  # sum = 6
        lm = {"l": make_lane_metrics("l", count=3, speed=30.0)}
        result = scorer.compute(lm, {"l": 10.0})
        assert len(result) == 1


# ─────────────────────────────────────────────────────
# SignalStateMachine Tests
# ─────────────────────────────────────────────────────

class TestSignalStateMachine:
    def test_initial_state_red(self):
        fsm = SignalStateMachine("lane_1")
        assert fsm.state == SignalState.RED

    def test_set_green_transitions(self):
        fsm = SignalStateMachine("lane_1")
        fsm.set_green(30.0)
        assert fsm.state == SignalState.GREEN
        assert fsm.time_remaining == 30.0

    def test_green_expires_to_yellow(self):
        fsm = SignalStateMachine("lane_1")
        # Use force_state to bypass the MIN_GREEN clamp (10s)
        fsm.force_state(SignalState.GREEN, 0.01)
        time.sleep(0.20)       # generous sleep for Windows timer resolution
        fsm.tick()
        assert fsm.state == SignalState.YELLOW

    def test_yellow_expires_to_red(self):
        fsm = SignalStateMachine("lane_1")
        # Use force_state to bypass the MIN_GREEN clamp (10s)
        fsm.force_state(SignalState.GREEN, 0.01)
        time.sleep(0.20)
        fsm.tick()  # → YELLOW
        fsm.force_state(SignalState.YELLOW, 0.01)
        time.sleep(0.20)
        fsm.tick()
        assert fsm.state == SignalState.RED

    def test_force_state_override(self):
        fsm = SignalStateMachine("lane_1")
        fsm.force_state(SignalState.GREEN, 60.0)
        assert fsm.state == SignalState.GREEN
        assert fsm.time_remaining == 60.0


class TestJunctionSignalController:
    def test_mutual_exclusion(self):
        ctrl = JunctionSignalController("jA", ["l1", "l2", "l3"])
        ctrl.set_lane_green("l1", 30.0)
        statuses = ctrl.get_statuses()
        assert statuses["l1"].state == SignalState.GREEN
        # Others should be YELLOW (transitioning) or RED
        for lid in ["l2", "l3"]:
            assert statuses[lid].state in (SignalState.YELLOW, SignalState.RED)


# ─────────────────────────────────────────────────────
# WaitingTimeTracker Tests
# ─────────────────────────────────────────────────────

class TestWaitingTimeTracker:
    def test_initial_wait_zero(self):
        tracker = WaitingTimeTracker(["lane_1"])
        # First tick with RED starts the clock
        wait = tracker.tick("lane_1", SignalState.RED)
        # Should be near 0 (just started)
        assert wait >= 0.0

    def test_wait_accumulates(self):
        tracker = WaitingTimeTracker(["lane_1"])
        tracker.tick("lane_1", SignalState.RED)
        time.sleep(0.20)       # generous sleep for Windows timer resolution
        wait = tracker.tick("lane_1", SignalState.RED)
        assert wait >= 0.10    # at least 100ms accumulated

    def test_wait_resets_on_green(self):
        tracker = WaitingTimeTracker(["lane_1"])
        tracker.tick("lane_1", SignalState.RED)
        time.sleep(0.1)
        tracker.tick("lane_1", SignalState.RED)
        # Now switch to green
        wait = tracker.tick("lane_1", SignalState.GREEN)
        assert wait == 0.0


# ─────────────────────────────────────────────────────
# EmergencyHandler Tests
# ─────────────────────────────────────────────────────

class TestEmergencyHandler:
    def test_no_emergency_returns_none(self):
        handler = EmergencyHandler()
        metrics = {
            "lane_1": make_lane_metrics("lane_1", emergency=False),
            "lane_2": make_lane_metrics("lane_2", emergency=False),
        }
        result = handler.check_and_handle(metrics, "junction_A")
        assert result is None

    def test_emergency_returns_command(self):
        handler = EmergencyHandler()
        metrics = {
            "lane_1": make_lane_metrics("lane_1", emergency=True),
        }
        cmd = handler.check_and_handle(metrics, "junction_A")
        assert cmd is not None
        assert cmd.is_emergency_override is True
        assert cmd.target_state == SignalState.GREEN
        assert cmd.lane_id == "lane_1"

    def test_emergency_active_flag(self):
        handler = EmergencyHandler(cooldown_seconds=10)
        metrics = {"lane_2": make_lane_metrics("lane_2", emergency=True)}
        handler.check_and_handle(metrics, "junction_A")
        assert handler.is_emergency_active("lane_2")

    def test_no_emergency_active_initially(self):
        handler = EmergencyHandler()
        assert not handler.any_emergency_active()
