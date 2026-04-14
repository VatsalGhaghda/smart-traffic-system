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
VIDEO_SOURCE = str(DATA_DIR / "Traffic Intersection Drone View - 4K [bfc2wsX29zk].mp4")
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 25

# ─────────────────────────────────────────────
# YOLOv8 Detection
# ─────────────────────────────────────────────
YOLO_MODEL_PATH = "yolov8n.pt"          # nano model; swap to yolov8m.pt for better accuracy
YOLO_CONFIDENCE_THRESHOLD = 0.40
YOLO_IOU_THRESHOLD = 0.50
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
# Adjust these to match your actual video feed
# ─────────────────────────────────────────────
LANE_ROI_DEFINITIONS = {
    "lane_1": {
        "polygon": [(50, 400), (350, 400), (350, 680), (50, 680)],
        "direction": "north",
        "pixel_per_meter": 8.0,
    },
    "lane_2": {
        "polygon": [(400, 400), (700, 400), (700, 680), (400, 680)],
        "direction": "south",
        "pixel_per_meter": 8.0,
    },
    "lane_3": {
        "polygon": [(750, 400), (1050, 400), (1050, 680), (750, 680)],
        "direction": "east",
        "pixel_per_meter": 8.0,
    },
    "lane_4": {
        "polygon": [(1100, 400), (1260, 400), (1260, 680), (1100, 680)],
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
FLOW_STATE_THRESHOLDS = {
    "FREE":       {"max_vehicles": 4,  "min_speed_kmh": 40.0},
    "MODERATE":   {"max_vehicles": 10, "min_speed_kmh": 20.0},
    "CONGESTED":  {"max_vehicles": 999,"min_speed_kmh": 0.0},
}

# ─────────────────────────────────────────────
# Signal Timing (seconds)
# ─────────────────────────────────────────────
SIGNAL_MIN_GREEN_DURATION = 10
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
JUNCTION_DEFINITIONS = {
    "junction_A": {
        "lanes": ["lane_1", "lane_2"],
        "neighbors": ["junction_B"],
        "offset_seconds": 15,     # green-wave offset
    },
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
