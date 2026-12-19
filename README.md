# SPECTRA AI

**Smart Perception and Environmental Control for Robotic Autonomy**

SPECTRA AI is a modular, safety-first autonomous 2WD robotic vehicle software platform built with a **Flask REST backend**, **OpenCV + Ultralytics YOLO perception pipeline**, **rule-based safety & decision engine**, **SQLite/SQLAlchemy persistence**, **ESP32 firmware template**, and a **dark-mode Streamlit control dashboard**.

> **Safety Notice:** SPECTRA AI is an educational/research prototype platform. It is **NOT** road-certified or safe for public-road autonomous operation.

---

## Architecture

```
ESP32-CAM OV3660 (Wi-Fi MJPEG/HTTP)
            |
            v
Python Flask Backend (backend/server.py)
  ├── CameraManager / FrameBuffer / HealthMonitor / ReconnectManager
  ├── ObjectDetectionEngine (Ultralytics YOLO — no fake boxes)
  ├── TrafficLightRecognizer (ROI + HSV + multi-frame confirmation)
  ├── LaneDetectionEngine (Canny + ROI + HoughLinesP + confidence gating)
  ├── FogDetectionEngine & ImageEnhancementEngine (CLAHE / DCP / Gamma / WB)
  ├── ObstacleAnalysisEngine + UltrasonicSensorManager (fast watchdog loop)
  ├── DecisionEngine + VehicleStateManager + AutonomySafetyManager
  ├── L298NController + MotorCommandValidator + MotorSafetyManager
  ├── ESP32WiFiClient / SerialESP32Client / HardwareSimulator (labelled)
  └── SQLite Repository (8 tables + CSV export)
            |
            v
Streamlit Control Dashboard (app.py — 12 live pages)
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Optional on laptop dev before hardware arrives: `ultralytics` for YOLO weights and `pyserial` for USB serial.)*

### 2. Configure Environment
```bash
cp .env.example .env
```
By default, `SPECTRA_CAMERA_URL` and `SPECTRA_ESP32_BASE_URL` are explicitly set to `http://NOT_CONFIGURED` so real hardware absence is never disguised.

### 3. Start the Flask Backend
```bash
python backend/server.py
```
Health check: `http://127.0.0.1:5000/api/system/health`

### 4. Start the Streamlit Dashboard (in a second terminal)
```bash
streamlit run app.py
```

### 5. Run Automated Tests
With pytest:
```bash
pytest -v
```
Or with built-in unittest (no extra install required):
```bash
python -m unittest discover -s tests -v
```

---

## Downloading YOLO Weights

See [models/README.md](models/README.md). Without `ultralytics` or weights present, `ObjectDetectionEngine` explicitly reports `UNAVAILABLE` / `MODEL_NOT_FOUND` and returns empty detections — never fabricated bounding boxes.

---

## Hardware Integration & Firmware

See [firmware/README.md](firmware/README.md) for wiring, power separation, voltage-level protection, CP2102 flashing, and the JSON HTTP protocol. Pin assignments in `firmware/esp32_firmware/spectra_esp32_motor.ino` are intentionally left as `-1` until your exact board revision is verified.

---

## Using the Hardware-Free Simulator

While waiting for physical hardware, open **Hardware Connections** in the dashboard, choose **`SIMULATOR`**, and click **Connect Hardware**. Every simulated reading and motor acknowledgement is explicitly tagged `SIMULATION MODE` (`simulation=True`) and is never confused with real hardware telemetry.

---

## Troubleshooting

- **Backend Offline in Dashboard:** Confirm `python backend/server.py` is running on port `5000` (or set `SPECTRA_API_BASE_URL`).
- **Camera shows `CAMERA NOT CONFIGURED`:** Set a real MJPEG/HTTP snapshot URL in `.env` or on the **Live Camera** page.
- **Motor commands rejected:** Verify you connected hardware (or explicitly enabled `SIMULATOR`), reset any active Emergency Stop, and clicked **Arm Motors**.
- **YOLO `MODEL_NOT_FOUND` / `UNAVAILABLE`:** Install `ultralytics` and place `yolov8n.pt` in `models/`.

# spectra
