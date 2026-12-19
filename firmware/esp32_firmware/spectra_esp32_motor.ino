/*
 * SPECTRA AI — ESP32 Motor & Ultrasonic Firmware (Template)
 * ---------------------------------------------------------
 * IMPORTANT:
 * Do NOT guess GPIO pin assignments for an ESP32-CAM board.
 * First verify your exact ESP32-CAM PCB revision and camera pinout
 * (or use a dedicated ESP32 DevKit for L298N + Ultrasonic and keep
 * ESP32-CAM OV3660 dedicated to camera streaming).
 *
 * Replace the PLACEHOLDER (-1) pin constants below ONLY after verifying
 * there are no conflicts with camera, PSRAM, flash LED, or boot strapping pins.
 */

#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoJson.h>

// Wi-Fi credentials — configure before flashing (never commit real secrets)
const char* WIFI_SSID = "REPLACE_WITH_WIFI_SSID";
const char* WIFI_PASSWORD = "REPLACE_WITH_WIFI_PASSWORD";

// PLACEHOLDER pins — MUST be assigned after board verification!
const int PIN_L_IN1 = -1;
const int PIN_L_IN2 = -1;
const int PIN_L_ENA = -1;
const int PIN_R_IN3 = -1;
const int PIN_R_IN4 = -1;
const int PIN_R_ENB = -1;
const int PIN_TRIG  = -1;
const int PIN_ECHO  = -1;  // Use a voltage divider if sensor Echo is 5V!

const unsigned long WATCHDOG_TIMEOUT_MS = 1000;
unsigned long lastCommandMs = 0;

WebServer server(80);

bool pinsConfigured() {
  return (PIN_L_IN1 >= 0 && PIN_L_IN2 >= 0 && PIN_L_ENA >= 0 &&
          PIN_R_IN3 >= 0 && PIN_R_IN4 >= 0 && PIN_R_ENB >= 0);
}

void stopMotors() {
  if (!pinsConfigured()) return;
  digitalWrite(PIN_L_IN1, LOW);
  digitalWrite(PIN_L_IN2, LOW);
  digitalWrite(PIN_R_IN3, LOW);
  digitalWrite(PIN_R_IN4, LOW);
  analogWrite(PIN_L_ENA, 0);
  analogWrite(PIN_R_ENB, 0);
}

void applyMotorCommand(const String& dir, int leftPwm, int rightPwm) {
  if (!pinsConfigured()) return;
  leftPwm = constrain(leftPwm, 0, 255);
  rightPwm = constrain(rightPwm, 0, 255);

  if (dir == "FORWARD") {
    digitalWrite(PIN_L_IN1, HIGH); digitalWrite(PIN_L_IN2, LOW);
    digitalWrite(PIN_R_IN3, HIGH); digitalWrite(PIN_R_IN4, LOW);
  } else if (dir == "BACKWARD") {
    digitalWrite(PIN_L_IN1, LOW);  digitalWrite(PIN_L_IN2, HIGH);
    digitalWrite(PIN_R_IN3, LOW);  digitalWrite(PIN_R_IN4, HIGH);
  } else if (dir == "LEFT") {
    digitalWrite(PIN_L_IN1, LOW);  digitalWrite(PIN_L_IN2, HIGH);
    digitalWrite(PIN_R_IN3, HIGH); digitalWrite(PIN_R_IN4, LOW);
  } else if (dir == "RIGHT") {
    digitalWrite(PIN_L_IN1, HIGH); digitalWrite(PIN_L_IN2, LOW);
    digitalWrite(PIN_R_IN3, LOW);  digitalWrite(PIN_R_IN4, HIGH);
  } else {
    stopMotors();
    return;
  }
  analogWrite(PIN_L_ENA, leftPwm);
  analogWrite(PIN_R_ENB, rightPwm);
}

float readUltrasonicCm() {
  if (PIN_TRIG < 0 || PIN_ECHO < 0) return -1.0f;
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long duration = pulseIn(PIN_ECHO, HIGH, 25000UL);
  if (duration == 0) return -1.0f;
  return (duration * 0.0343f) / 2.0f;
}

void handleStatus() {
  StaticJsonDocument<256> doc;
  doc["ok"] = true;
  doc["pins_configured"] = pinsConfigured();
  doc["watchdog_ms"] = WATCHDOG_TIMEOUT_MS;
  doc["ip"] = WiFi.localIP().toString();
  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleUltrasonic() {
  StaticJsonDocument<256> doc;
  float dist = readUltrasonicCm();
  if (dist < 0) {
    doc["ok"] = false;
    doc["error"] = (PIN_TRIG < 0 || PIN_ECHO < 0)
      ? "Ultrasonic pins not configured."
      : "Ultrasonic echo timeout.";
  } else {
    doc["ok"] = true;
    doc["distance_cm"] = dist;
  }
  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleMotor() {
  if (!server.hasArg("plain")) {
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"Missing JSON body\"}");
    return;
  }
  StaticJsonDocument<512> req;
  DeserializationError err = deserializeJson(req, server.arg("plain"));
  if (err) {
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"Invalid JSON\"}");
    return;
  }

  String cmdId = req["command_id"] | "";
  String dir = req["direction"] | "STOP";
  int leftPwm = req["left_pwm"] | 0;
  int rightPwm = req["right_pwm"] | 0;
  long seq = req["sequence"] | 0;

  StaticJsonDocument<384> ack;
  ack["command_id"] = cmdId;
  ack["sequence"] = seq;
  ack["direction"] = dir;
  ack["left_pwm"] = leftPwm;
  ack["right_pwm"] = rightPwm;

  if (!pinsConfigured() && dir != "STOP") {
    ack["ok"] = false;
    ack["status"] = "REJECTED";
    ack["message"] = "GPIO pins not configured after board verification.";
    String out;
    serializeJson(ack, out);
    server.send(409, "application/json", out);
    return;
  }

  applyMotorCommand(dir, leftPwm, rightPwm);
  lastCommandMs = millis();
  ack["ok"] = true;
  ack["status"] = "ACK";
  ack["message"] = "Applied";
  String out;
  serializeJson(ack, out);
  server.send(200, "application/json", out);
}

void setup() {
  Serial.begin(115200);
  if (pinsConfigured()) {
    pinMode(PIN_L_IN1, OUTPUT); pinMode(PIN_L_IN2, OUTPUT); pinMode(PIN_L_ENA, OUTPUT);
    pinMode(PIN_R_IN3, OUTPUT); pinMode(PIN_R_IN4, OUTPUT); pinMode(PIN_R_ENB, OUTPUT);
    stopMotors();
  }
  if (PIN_TRIG >= 0 && PIN_ECHO >= 0) {
    pinMode(PIN_TRIG, OUTPUT);
    pinMode(PIN_ECHO, INPUT);
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/ultrasonic", HTTP_GET, handleUltrasonic);
  server.on("/motor", HTTP_POST, handleMotor);
  server.begin();
}

void loop() {
  server.handleClient();
  // Safety watchdog: stop motors if no command received within timeout
  if (lastCommandMs > 0 && (millis() - lastCommandMs) > WATCHDOG_TIMEOUT_MS) {
    stopMotors();
    lastCommandMs = 0;
  }
}
