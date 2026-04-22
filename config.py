"""
config.py — Global Configuration for Smart Traffic Management System
All tunable parameters are centralized here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

for _d in [DATA_DIR, LOGS_DIR, MODELS_DIR]:
    _d.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# Video Source
# ─────────────────────────────────────────────
VIDEO_SOURCE = str(DATA_DIR / "traffic_test.mp4")
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 25

# ─────────────────────────────────────────────
# YOLOv8 Detection
# ─────────────────────────────────────────────
YOLO_MODEL_PATH = "yolov8n.pt"          # nano model; swap to yolov8m.pt for better accuracy
YOLO_CONFIDENCE_THRESHOLD = 0.25
YOLO_IOU_THRESHOLD = 0.45
FRAME_SKIP = 1                     # process every Nth frame — set >1 to reduce CPU load
# CPU thread count for PyTorch inference (0 = auto).
# i5-12450HX: 8 cores / 12 threads — set to 12 for full utilization.
CPU_THREADS = 12
VEHICLE_CLASSES = {
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    # COCO does not have "ambulance"; use custom-trained weights or class-name override
    "ambulance": 999,  # placeholder; enable via custom YOLO model
}
EMERGENCY_VEHICLE_CLASSES = {"ambulance"}

# ─────────────────────────────────────────────
# DeepSORT Tracking
# ─────────────────────────────────────────────
DEEPSORT_MAX_AGE = 30           # frames to keep lost track alive
DEEPSORT_N_INIT = 3             # frames before track is confirmed
DEEPSORT_MAX_COSINE_DIST = 0.4

# ─────────────────────────────────────────────
# Lane / ROI Definitions
# Each lane is a polygon defined in pixel coords for FRAME_WIDTH x FRAME_HEIGHT
# Auto-calibrated from vehicle detection clustering
# ─────────────────────────────────────────────
LANE_ROI_DEFINITIONS = {
    "lane_1": {
        "polygon": [(560, 189), (749, 211), (949, 7), (778, 1)],
        "direction": "north",
        "pixel_per_meter": 8.0,
    },
    "lane_2": {
        "polygon": [(948, 508), (1044, 327), (1277, 383), (1276, 574)],
        "direction": "east",
        "pixel_per_meter": 8.0,
    },
    "lane_3": {
        "polygon": [(244, 714), (318, 648), (523, 678), (488, 718)],
        "direction": "south",
        "pixel_per_meter": 8.0,
    },
    "lane_4": {
        "polygon": [(2, 310), (166, 339), (2, 453), (2, 317)],
        "direction": "west",
        "pixel_per_meter": 8.0,
    },
}

# ─────────────────────────────────────────────
# Speed Estimation
# ─────────────────────────────────────────────
SPEED_SMOOTHING_WINDOW = 5      # frames for rolling average
SPEED_FREE_FLOW_KMH = 40.0
SPEED_CONGESTED_KMH = 15.0

# ─────────────────────────────────────────────
# Traffic Flow State Thresholds
# ─────────────────────────────────────────────
# Speed thresholds calibrated for CCTV junction-approach footage:
# Vehicles at a junction queue at 0–20 km/h; free-flowing is ~25+ km/h.
# Previous thresholds (40/20 km/h) caused every lane to read CONGESTED
# because centroid displacement at low speeds + frame-skip = ~1–3 km/h.
FLOW_STATE_THRESHOLDS = {
    "FREE":       {"max_vehicles": 4,  "min_speed_kmh": 15.0},
    "MODERATE":   {"max_vehicles": 10, "min_speed_kmh": 5.0},
    "CONGESTED":  {"max_vehicles": 999, "min_speed_kmh": 0.0},
}

# When avg_speed == 0.0 (no speed history yet), fall back to occupancy
# to decide flow state instead of defaulting to CONGESTED.
FLOW_USE_OCCUPANCY_FALLBACK = True
# Occupancy ratio thresholds for the speed-fallback path:
FLOW_OCCUPANCY_FREE_THRESHOLD      = 0.05   # < 5% lane occupied → FREE
FLOW_OCCUPANCY_MODERATE_THRESHOLD  = 0.20   # < 20% → MODERATE, else CONGESTED

# ─────────────────────────────────────────────
# Signal Timing (seconds)
# ─────────────────────────────────────────────
SIGNAL_MIN_GREEN_DURATION = 8
SIGNAL_MAX_GREEN_DURATION = 90
SIGNAL_YELLOW_DURATION = 4
SIGNAL_MIN_RED_DURATION = 5
SIGNAL_CONTROL_CYCLE_SECONDS = 1.0   # how often decision engine re-evaluates

# ─────────────────────────────────────────────
# Priority Scorer Weights  (must sum to 1.0)
# ─────────────────────────────────────────────
PRIORITY_WEIGHT_VEHICLE_COUNT = 0.35
PRIORITY_WEIGHT_INVERSE_SPEED = 0.30
PRIORITY_WEIGHT_WAITING_TIME  = 0.35

# ─────────────────────────────────────────────
# Weather Adjustment Multipliers
# OpenWeatherMap condition code → green-time multiplier
# ─────────────────────────────────────────────
WEATHER_CONDITION_MULTIPLIERS = {
    "clear":          1.00,
    "clouds":         1.05,
    "drizzle":        1.15,
    "rain":           1.20,
    "thunderstorm":   1.30,
    "snow":           1.35,
    "mist":           1.25,
    "fog":            1.30,
    "smoke":          1.20,
    "haze":           1.15,
    "default":        1.10,
}
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "YOUR_API_KEY_HERE")
OPENWEATHER_CITY = os.getenv("OPENWEATHER_CITY", "Mumbai")
WEATHER_REFRESH_INTERVAL_SECONDS = 300  # 5 minutes

# ─────────────────────────────────────────────
# Prediction Engine
# ─────────────────────────────────────────────
HISTORY_BUFFER_SIZE = 120       # number of control cycles to retain
PREDICTION_HORIZON = 10         # cycles ahead to predict
PREDICTION_MODEL = "random_forest"   # "random_forest" | "lstm"
PREDICTOR_RETRAIN_INTERVAL = 300    # retrain every N cycles

# ─────────────────────────────────────────────
# Multi-Junction Coordination
# ─────────────────────────────────────────────
# COORDINATION_ENABLED = False → single-junction mode (all 4 lanes under
# junction_A). This is the safe default for a single-camera prototype.
# Set to True only when multiple physical junctions are present and each
# junction has its own dedicated camera + lane set.
COORDINATION_ENABLED = False

# Single-junction mode: all lanes are managed by junction_A.
# junction_B is defined but will be ignored when COORDINATION_ENABLED=False.
JUNCTION_DEFINITIONS = {
    "junction_A": {
        "lanes": ["lane_1", "lane_2", "lane_3", "lane_4"],
        "neighbors": [],          # no neighbours in single-junction mode
        "offset_seconds": 15,
    },
    # junction_B below is kept for reference and activated by setting
    # COORDINATION_ENABLED=True. Lanes must not overlap with junction_A.
    "junction_B": {
        "lanes": ["lane_3", "lane_4"],
        "neighbors": ["junction_A"],
        "offset_seconds": 15,
    },
}

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
LOG_LEVEL = "DEBUG"
METRICS_LOG_FILE = str(LOGS_DIR / "metrics.jsonl")
SIGNAL_LOG_FILE  = str(LOGS_DIR / "signal_decisions.jsonl")

# ─────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────
DASHBOARD_REFRESH_RATE_MS = 500
DASHBOARD_VIDEO_MAX_WIDTH = 800
JPEG_ENCODE_QUALITY = 75           # 75 is visually near-lossless; lower = faster encode

# Simulation
# The synthetic 2D simulation is independent from the real video loop.
# Increase these values to make the simulation progress faster per dashboard update.
SIMULATION_FPS = 30
SIMULATION_SPEED_MULTIPLIER = 3.0
SIMULATION_SUBSTEPS_PER_FRAME = 3
