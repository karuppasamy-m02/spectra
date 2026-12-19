"""Hardware communication package for SPECTRA AI."""

from hardware.esp32_client import ESP32WiFiClient
from hardware.motor_controller import (
    L298NController,
    MotorCommandValidator,
    MotorController,
    MotorSafetyManager,
)
from hardware.protocol import CommandAck, MotorCommand, MotorDirection, VALID_DIRECTIONS
from hardware.serial_client import SerialESP32Client
from hardware.simulator import HardwareSimulator
from hardware.ultrasonic import UltrasonicReading, UltrasonicSensorManager

__all__ = [
    "CommandAck",
    "ESP32WiFiClient",
    "HardwareSimulator",
    "L298NController",
    "MotorCommand",
    "MotorCommandValidator",
    "MotorController",
    "MotorDirection",
    "MotorSafetyManager",
    "SerialESP32Client",
    "UltrasonicReading",
    "UltrasonicSensorManager",
    "VALID_DIRECTIONS",
]
