"""
data_models.py — Shared Pydantic Data Models for Smart Traffic Management System

These models are the "contract" between all engines. Every component
produces and consumes these structured objects — no raw dicts across boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import time


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class FlowState(str, Enum):
    FREE = "FREE"
    MODERATE = "MODERATE"
    CONGESTED = "CONGESTED"
    UNKNOWN = "UNKNOWN"


class SignalState(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class PredictionConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# ─────────────────────────────────────────────
# Vision / Detection Layer
# ─────────────────────────────────────────────

@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def centroid(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class DetectionResult:
    """Raw output from YOLOv8 for a single frame."""
    frame_index: int
    timestamp: float
    detections: List[Dict]   # [{bbox, class_id, class_name, confidence}, ...]
    frame_shape: Tuple[int, int]   # (height, width)


@dataclass
class TrackedObject:
    """A vehicle tracked by DeepSORT with a persistent ID."""
    track_id: int
    bbox: BoundingBox
    class_name: str
    class_id: int
    confidence: float
    frame_index: int
    timestamp: float
    lane_id: Optional[str] = None
    speed_kmh: Optional[float] = None
    is_emergency: bool = False


# ─────────────────────────────────────────────
# Traffic Metrics Layer
# ─────────────────────────────────────────────

@dataclass
class LaneMetrics:
    """All traffic metrics for a single lane at a single point in time."""
    lane_id: str
    timestamp: float
    frame_index: int
    vehicle_count: int
    vehicle_ids: List[int]
    avg_speed_kmh: float
    max_speed_kmh: float
    min_speed_kmh: float
    flow_state: FlowState
    density: float              # vehicles per 100m equivalent
    occupancy_ratio: float      # 0.0 – 1.0
    emergency_vehicle_present: bool = False

    def to_dict(self) -> Dict:
        return {
            "lane_id": self.lane_id,
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
            "vehicle_count": self.vehicle_count,
            "vehicle_ids": self.vehicle_ids,
            "avg_speed_kmh": round(self.avg_speed_kmh, 2),
            "max_speed_kmh": round(self.max_speed_kmh, 2),
            "min_speed_kmh": round(self.min_speed_kmh, 2),
            "flow_state": self.flow_state.value,
            "density": round(self.density, 4),
            "occupancy_ratio": round(self.occupancy_ratio, 4),
            "emergency_vehicle_present": self.emergency_vehicle_present,
        }


@dataclass
class FrameMetrics:
    """Aggregated metrics across all lanes for a single frame/cycle."""
    frame_index: int
    timestamp: float
    lane_metrics: Dict[str, LaneMetrics]   # lane_id → LaneMetrics

    @property
    def total_vehicles(self) -> int:
        return sum(lm.vehicle_count for lm in self.lane_metrics.values())

    @property
    def any_emergency(self) -> bool:
        return any(lm.emergency_vehicle_present for lm in self.lane_metrics.values())

    def to_dict(self) -> Dict:
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "total_vehicles": self.total_vehicles,
            "any_emergency": self.any_emergency,
            "lanes": {lid: lm.to_dict() for lid, lm in self.lane_metrics.items()},
        }


# ─────────────────────────────────────────────
# Decision Engine Layer
# ─────────────────────────────────────────────

@dataclass
class LanePriorityScore:
    """Computed priority for a lane in a given decision cycle."""
    lane_id: str
    score: float                         # 0.0 – 1.0 normalised
    vehicle_score: float
    speed_score: float
    wait_score: float
    waiting_time_seconds: float
    reasoning: str


@dataclass
class SignalCommand:
    """Instruction issued by the Decision Engine to a Signal Controller."""
    junction_id: str
    lane_id: str
    target_state: SignalState
    duration_seconds: float
    timestamp: float = field(default_factory=time.time)
    priority_score: float = 0.0
    weather_multiplier: float = 1.0
    is_emergency_override: bool = False
    reasoning: str = ""

    def to_dict(self) -> Dict:
        return {
            "junction_id": self.junction_id,
            "lane_id": self.lane_id,
            "target_state": self.target_state.value,
            "duration_seconds": self.duration_seconds,
            "timestamp": self.timestamp,
            "priority_score": round(self.priority_score, 4),
            "weather_multiplier": self.weather_multiplier,
            "is_emergency_override": self.is_emergency_override,
            "reasoning": self.reasoning,
        }


@dataclass
class SignalStatus:
    """Current state of one lane's signal."""
    lane_id: str
    state: SignalState
    time_remaining_seconds: float
    last_changed: float = field(default_factory=time.time)


# ─────────────────────────────────────────────
# Weather Layer
# ─────────────────────────────────────────────

@dataclass
class WeatherData:
    """Weather snapshot from OpenWeather API."""
    condition: str         # e.g. "rain", "clear"
    description: str
    temperature_c: float
    humidity_pct: float
    wind_speed_mps: float
    visibility_m: float
    multiplier: float      # computed green-time multiplier
    fetched_at: float = field(default_factory=time.time)


# ─────────────────────────────────────────────
# Prediction Engine Layer
# ─────────────────────────────────────────────

@dataclass
class PredictionResult:
    """Near-future congestion forecast for a lane."""
    lane_id: str
    predicted_vehicle_count: float
    predicted_flow_state: FlowState
    horizon_cycles: int
    confidence: PredictionConfidence
    generated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "lane_id": self.lane_id,
            "predicted_vehicle_count": round(self.predicted_vehicle_count, 2),
            "predicted_flow_state": self.predicted_flow_state.value,
            "horizon_cycles": self.horizon_cycles,
            "confidence": self.confidence.value,
            "generated_at": self.generated_at,
        }


# ─────────────────────────────────────────────
# Coordination Layer
# ─────────────────────────────────────────────

@dataclass
class JunctionState:
    """Full state snapshot of one junction, shared with coordinator."""
    junction_id: str
    lane_ids: List[str]
    signal_statuses: Dict[str, SignalStatus]   # lane_id → SignalStatus
    frame_metrics: Optional[FrameMetrics] = None
    predictions: Optional[Dict[str, PredictionResult]] = None
    last_updated: float = field(default_factory=time.time)
