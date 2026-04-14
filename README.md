# 🚦 Smart Traffic Management System

A **research-level, production-like AI Traffic Control System** built in Python. Uses CCTV video, YOLOv8 detection, DeepSORT tracking, and a multi-stage decision engine to adaptively control traffic signals across multiple junctions — with emergency vehicle override, live weather integration, and congestion prediction.

---

## 📁 Project Structure

```
AI Project/
├── config.py                    # All tunable parameters (single source of truth)
├── data_models.py               # Typed data contracts (dataclasses + enums)
├── main.py                      # Pipeline entry point (headless CLI or dashboard)
├── requirements.txt
├── .env.example                 # Copy to .env and fill in API keys
│
├── vision_engine/               # Phase 1: Video → Detections
│   ├── video_source.py          # VideoSource: OpenCV stream abstraction
│   ├── detector.py              # VehicleDetector: YOLOv8 vehicle detection
│   └── roi_manager.py           # ROIManager: polygonal lane zone definitions
│
├── tracking_engine/             # Phase 1: Detections → Tracked objects
│   └── tracker.py               # VehicleTracker: DeepSORT persistent IDs
│
├── traffic_metrics/             # Phase 1: Tracked objects → Lane metrics
│   ├── speed_estimator.py       # SpeedEstimator: centroid-displacement speed
│   ├── lane_analyzer.py         # LaneAnalyzer: counts, flow state, density
│   └── metrics_stream.py        # MetricsStream: JSON ring buffer + JSONL log
│
├── decision_engine/             # Phase 2: Metrics → Signal commands
│   ├── waiting_time_tracker.py  # Tracks per-lane RED signal waiting time
│   ├── priority_scorer.py       # Weighted fusion: count + speed + wait
│   ├── signal_state_machine.py  # Signal FSM + JunctionSignalController
│   ├── emergency_handler.py     # Ambulance override logic
│   ├── weather_adjuster.py      # OpenWeather API → green-time multiplier
│   └── controller.py            # DecisionController: orchestrates all above
│
├── prediction_engine/           # Phase 3: Proactive scheduling
│   ├── history_buffer.py        # Rolling FrameMetrics deque
│   └── traffic_predictor.py     # Random Forest predictor (LSTM stub included)
│
├── coordination_engine/         # Phase 3: Multi-junction coordination
│   ├── junction.py              # Junction dataclass + green-wave scheduling
│   └── network_coordinator.py  # NetworkCoordinator: offset-based green-wave
│
├── dashboard/                   # Live Streamlit UI
│   ├── app.py                   # Main dashboard (video + charts + signals)
│   └── components.py            # Signal badges, charts, weather card helpers
│
├── tests/                       # Pytest unit tests (no video/API required)
│   ├── test_metrics.py
│   ├── test_decision_engine.py
│   └── test_prediction_engine.py
│
├── data/                        # Place your sample_traffic.mp4 here
├── logs/                        # Auto-generated JSONL logs
└── models/                      # Custom YOLO weights (optional)
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Tip:** Use a virtual environment:  
> `python -m venv venv && venv\Scripts\activate` (Windows)

### 2. Configure environment

```bash
copy .env.example .env
# Edit .env and set OPENWEATHER_API_KEY (optional — falls back to mock)
```

### 3. Add a traffic video

Place any traffic footage at:
```
data/sample_traffic.mp4
```
Or change `VIDEO_SOURCE` in `config.py`.

---

## 🚀 Running the System

### Streamlit Dashboard (recommended)

```bash
python main.py --mode dashboard
# or directly:
streamlit run dashboard/app.py
```

### Headless / Console Mode

```bash
python main.py --mode headless --source data/sample_traffic.mp4
```
Outputs structured JSON per frame to stdout and logs to `logs/`.

---

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

All tests use **synthetic data only** — no video file or API key needed.

---

## 🏗️ Architecture

```
Video → YOLOv8 Detector → DeepSORT Tracker
           ↓                     ↓
      ROI Manager ←── Speed Estimator
           ↓
      Lane Analyzer → FrameMetrics (JSON)
           ↓                ↓
    MetricsStream     HistoryBuffer → TrafficPredictor
           ↓                              ↓
      DecisionController ←── predictions (proactive)
        ├── WaitingTimeTracker
        ├── PriorityScorer (weighted fusion)
        ├── SignalStateMachine (GREEN→YELLOW→RED FSM)
        ├── EmergencyHandler (ambulance override 🚨)
        └── WeatherAdjuster (OpenWeather API 🌦️)
               ↓ SignalCommands
      NetworkCoordinator → Junction A + Junction B
               ↓ (green-wave offset coordination)
        Streamlit Dashboard
```

---

## 🔧 Key Configuration (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `YOLO_MODEL_PATH` | `yolov8n.pt` | YOLO weights (swap to `yolov8m.pt` for accuracy) |
| `LANE_ROI_DEFINITIONS` | 4 polygons | Pixel-coord lane polygons — **adjust to your video** |
| `PRIORITY_WEIGHT_*` | 0.35 / 0.30 / 0.35 | Count / Speed / Wait priority weights |
| `SIGNAL_MIN_GREEN_DURATION` | 10s | Minimum green signal time |
| `SIGNAL_MAX_GREEN_DURATION` | 90s | Maximum green signal time |
| `PREDICTION_MODEL` | `random_forest` | `random_forest` or `lstm` |
| `HISTORY_BUFFER_SIZE` | 120 | Cycles of history retained |

---

## 🌦️ Weather Integration

Set `OPENWEATHER_API_KEY` in `.env`. The system:
- Fetches weather every 5 minutes
- Maps conditions to green-time multipliers (rain → +20%, fog → +30%)
- Falls back to a clear-sky mock if no API key is set

---

## 🚨 Emergency Vehicle Override

When an ambulance is detected in a lane:
1. Immediate **GREEN override** for 30 seconds
2. All other lanes → **RED**
3. Event logged to `logs/signal_decisions.jsonl`
4. 30s cooldown before normal scheduling resumes

---

## 📊 Dashboard Panels

| Panel | What it shows |
|---|---|
| 📹 Live Feed | Annotated video with bounding boxes + ROI overlays |
| 🚦 Signal Status | Color-coded badges per lane (GREEN/YELLOW/RED + countdown) |
| 🌦️ Weather | Condition, temperature, humidity, signal multiplier |
| 📊 Vehicle Counts | Real-time Plotly line chart per lane |
| 🔮 Forecast | Current vs. predicted vehicle counts bar chart |
| 🗃️ Lane Metrics | Vehicle count, speed, flow state, occupancy per lane |
| 📋 Decision Log | Last N signal decisions with full reasoning |

---

## 🛣️ Roadmap / Extensions

- [ ] Custom YOLOv8 fine-tuned on ambulance / fire truck class
- [ ] LSTM predictor swap-in (stub already in `traffic_predictor.py`)
- [ ] WebSocket-based IoT signal controller integration
- [ ] N-junction grid coordination
- [ ] Historical analytics export dashboard
- [ ] Docker + Kafka deployment for multi-camera streams
