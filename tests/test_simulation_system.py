from simulation.engine import SimulationEngine
from simulation.metrics import SimulationMetrics
from simulation.sim_decision_engine import SimDecisionEngine
from simulation.traffic_generator import TrafficGenerator
from simulation.vehicle import SimVehicle


def test_traffic_generator_uses_per_lane_spawn_rates():
    engine = SimulationEngine(fps=10)
    generator = TrafficGenerator(
        base_spawn_rate=0.0,
        lane_spawn_rates={
            "lane_1": 25.0,
            "lane_2": 0.0,
            "lane_3": 0.0,
            "lane_4": 0.0,
        },
        jitter_range=(1.0, 1.0),
    )

    for _ in range(5):
        generator.generate(engine.lanes, dt=0.2)

    assert len(engine.lanes["lane_1"].vehicles) > 0
    assert len(engine.lanes["lane_2"].vehicles) == 0


def test_simulation_metrics_compute_independently_from_lanes():
    engine = SimulationEngine(fps=10)
    lane = engine.lanes["lane_1"]
    lane.spawn_vehicle()
    lane.vehicles[0].state = "stopped"
    lane.vehicles[0].speed = 0.0

    metrics = SimulationMetrics(list(engine.lanes.keys()))
    snapshot = metrics.compute(engine.lanes, dt=0.5, accumulate_wait=True)

    assert snapshot["lane_1"]["queue_length"] == 1
    assert snapshot["lane_1"]["avg_speed"] == 0.0
    assert snapshot["lane_1"]["waiting_time"] >= 0.5


def test_sim_decision_engine_outputs_independent_signal_states():
    decision_engine = SimDecisionEngine(["lane_1", "lane_2"])
    decision_engine.active_green_lane = "lane_1"
    decision_engine.pending_green_lane = "lane_2"
    decision_engine.state = "ALL_RED"
    decision_engine.state_elapsed = decision_engine.all_red_duration + 0.1

    metrics = {
        "lane_1": {"queue_length": 0, "avg_speed": 20.0, "waiting_time": 0.0, "vehicle_count": 0},
        "lane_2": {"queue_length": 5, "avg_speed": 0.0, "waiting_time": 10.0, "vehicle_count": 5},
    }

    statuses = decision_engine.decide(metrics, dt=0.1)

    assert statuses["lane_2"]["state"] == "GREEN"
    assert statuses["lane_1"]["state"] == "RED"


def test_simulation_engine_keeps_persistent_state_across_steps():
    engine = SimulationEngine(fps=10)
    engine.traffic_generator = TrafficGenerator(
        base_spawn_rate=0.0,
        lane_spawn_rates={"lane_1": 15.0},
        jitter_range=(1.0, 1.0),
    )

    _, first_metrics, _ = engine.step()
    _, second_metrics, _ = engine.step()

    total_vehicles_after_first = sum(
        lane_metrics["active_vehicles"] for lane_metrics in first_metrics.values()
    )
    total_vehicles_after_second = sum(
        lane_metrics["active_vehicles"] for lane_metrics in second_metrics.values()
    )

    assert total_vehicles_after_second >= total_vehicles_after_first


def test_simulation_engine_can_run_faster_than_render_rate():
    engine = SimulationEngine(fps=10, speed_multiplier=4.0, substeps_per_frame=2)
    expected_dt = (1.0 / 10.0) * 4.0

    assert engine.dt == expected_dt
    assert engine.substeps_per_frame == 2


def test_adaptive_green_holds_longer_for_congested_lane():
    decision_engine = SimDecisionEngine(["lane_1", "lane_2"])
    short_green = decision_engine._compute_green_duration({
        "queue_length": 1,
        "waiting_time": 1.0,
        "vehicle_count": 1,
    })
    long_green = decision_engine._compute_green_duration({
        "queue_length": 6,
        "waiting_time": 20.0,
        "vehicle_count": 8,
    })

    assert long_green > short_green


def test_vehicle_stops_before_stopline_on_red():
    vehicle = SimVehicle("lane_1", x=0.0, y=0.0, direction="south")
    vehicle.speed = 25.0

    for _ in range(5):
        vehicle.update(
            dt=0.1,
            dist_to_vehicle_ahead=9999.0,
            dist_to_stopline=8.0,
            signal_state="RED",
        )

    assert vehicle.speed <= 25.0
    assert vehicle.has_crossed_stopline is False


def test_simulation_metrics_expose_flow_state_and_vehicle_count():
    engine = SimulationEngine(fps=10)
    lane = engine.lanes["lane_1"]
    lane.spawn_vehicle()
    lane.vehicles[0].y += 60.0
    lane.spawn_vehicle()
    for vehicle in lane.vehicles:
        vehicle.state = "stopped"
        vehicle.speed = 0.0

    metrics = SimulationMetrics(list(engine.lanes.keys()))
    snapshot = metrics.compute(engine.lanes, dt=0.5, accumulate_wait=True)

    assert snapshot["lane_1"]["vehicle_count"] == 2
    assert snapshot["lane_1"]["flow_state"] in {"FREE", "MODERATE", "CONGESTED"}
