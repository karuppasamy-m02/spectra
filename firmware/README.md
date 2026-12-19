# SPECTRA AI — Hardware Wiring & Firmware Guide

> **Safety Warning:** Do NOT finalize or flash ESP32-CAM GPIO pin assignments until you verify your exact ESP32-CAM PCB revision and camera module pin mapping. Camera, PSRAM, flash LED, and boot-strapping pins conflict with motor driver pins on most ESP32-CAM boards.

## 1. Recommended Two-Board Architecture (Avoids GPIO Conflicts)

- **ESP32-CAM OV3660:** Dedicated strictly to Wi-Fi MJPEG/HTTP camera streaming.
- **ESP32 DevKit (separate board):** Handles L298N motor control and HC-SR04/ultrasonic sensor reading using `firmware/esp32_firmware/spectra_esp32_motor.ino`.

## 2. Power Distribution (Critical)

- **Separate regulated 5V supply** for the ESP32-CAM OV3660 (do **NOT** power it from the L298N onboard 5V regulator).
- **18650 battery pack** (with proper BMS/protection, inline **fuse**, and physical **power switch**) for the L298N motor supply.
- **Common ground** between ESP32 logic GND and L298N GND.
- **Never route motor current through a solderless breadboard.**
- Check DC geared motor stall current against the L298N's thermal limit (~2 A peak per channel; add heatsink/ensure ventilation).

## 3. L298N Dual H-Bridge Connections

| L298N Terminal | Connection |
|---|---|
| `OUT1` / `OUT2` | Left DC geared motor |
| `OUT3` / `OUT4` | Right DC geared motor |
| `12V` (Motor Supply) | Protected 18650 battery pack (+) via fuse & switch |
| `GND` | Battery (-) AND common ground to ESP32 GND |
| `IN1`, `IN2`, `ENA` | Verified free ESP32 GPIO pins (PWM on `ENA`) |
| `IN3`, `IN4`, `ENB` | Verified free ESP32 GPIO pins (PWM on `ENB`) |

## 4. Ultrasonic Sensor (HC-SR04)

| Sensor Pin | Connection |
|---|---|
| `VCC` | Regulated 5V (or 3.3V if using HC-SR04P) |
| `GND` | Common ground |
| `TRIG` | Verified free ESP32 output GPIO |
| `ECHO` | Verified free ESP32 input GPIO **via voltage divider (5V -> 3.3V)** |

> Standard HC-SR04 `ECHO` outputs 5V logic which can damage 3.3V ESP32 GPIOs. Use a resistor voltage divider (e.g. 1 kΩ + 2 kΩ) or a logic level shifter.

## 5. Programming ESP32-CAM via CP2102 USB-to-TTL

1. Connect `CP2102 TX -> ESP32-CAM U0R`, `CP2102 RX -> ESP32-CAM U0T`, `GND -> GND`, and regulated `5V -> 5V`.
2. Pull `GPIO0 -> GND` to enter bootloader/upload mode.
3. Press RESET, select the correct COM port in Arduino IDE, and upload.
4. Remove the `GPIO0 -> GND` jumper and press RESET to boot normally.
5. Note the printed IP address and set `SPECTRA_CAMERA_URL=http://<ESP32_IP>/stream` in `.env` or the dashboard.

## 6. Firmware HTTP Protocol

- `GET /status` -> `{ "ok": true, "pins_configured": true, "watchdog_ms": 1000, "ip": "..." }`
- `GET /ultrasonic` -> `{ "ok": true, "distance_cm": 42.5 }`
- `POST /motor` -> Request: `{ "command_id": "...", "direction": "FORWARD", "left_pwm": 128, "right_pwm": 128, "sequence": 1, "timestamp": ... }`
  - Response: `{ "command_id": "...", "ok": true, "status": "ACK", "direction": "FORWARD", "left_pwm": 128, "right_pwm": 128, "sequence": 1 }`
