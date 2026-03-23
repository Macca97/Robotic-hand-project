"""Serial communication interfaces for MightyZAP actuators.

Two protocols are used:
- Finger motors (ESP32 #1): `m {motor_id} {position} {speed}`
- Thumb motors (ESP32 #2): `T {target}` with range query via `R`
"""

import time
import serial


class FingerSerialInterface:
    """Controls 4 finger motors via ESP32 using position commands.

    Protocol: `m {motor_id} {position} {speed}\n`
    Position range: 0-4095
    Motor IDs: 0=index, 1=middle, 2=ring, 3=pinky
    """

    DEFAULT_PORT = "/dev/cu.usbserial-0001"
    BAUD_RATE = 115200
    DEFAULT_SPEED = 1023

    def __init__(self, port=None, baud_rate=None):
        self.port = port or self.DEFAULT_PORT
        self.baud_rate = baud_rate or self.BAUD_RATE
        self.ser = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baud_rate, timeout=0.05)
        time.sleep(0.5)

    def send(self, motor_id, position, speed=None):
        """Send position command to a finger motor."""
        speed = speed or self.DEFAULT_SPEED
        self.ser.write(f"m {motor_id} {int(position)} {speed}\n".encode())

    def close(self):
        if self.ser:
            self.ser.close()


class ThumbSerialInterface:
    """Controls thumb motors via ESP32 using target commands.

    Protocol: `T {target}\n` for position, `R\n` to query motor range.
    The ESP32 responds with RIGHT_HOME and LEFT_LIMIT values.
    """

    DEFAULT_PORT = "/dev/cu.usbmodem5AF61114701"
    BAUD_RATE = 115200

    def __init__(self, port=None, baud_rate=None):
        self.port = port or self.DEFAULT_PORT
        self.baud_rate = baud_rate or self.BAUD_RATE
        self.ser = None
        self.right_home = None
        self.left_limit = None

    def connect(self):
        self.ser = serial.Serial(self.port, self.baud_rate, timeout=0.1)
        time.sleep(2.0)
        self._read_range()

    def _read_range(self):
        """Query ESP32 for motor travel range."""
        self.ser.reset_input_buffer()
        self.ser.write(b"R\n")
        time.sleep(0.3)

        deadline = time.time() + 2.0
        while time.time() < deadline:
            line = self.ser.readline().decode(errors="ignore").strip()
            if line.startswith("RIGHT_HOME="):
                self.right_home = int(line.split("=")[1])
            elif line.startswith("LEFT_LIMIT="):
                self.left_limit = int(line.split("=")[1])
            if self.right_home is not None and self.left_limit is not None:
                return

        raise RuntimeError("Could not read motor range from ESP32")

    def send(self, target):
        """Send target position to thumb motor."""
        self.ser.write(f"T {int(target)}\n".encode())

    def close(self):
        if self.ser:
            self.ser.close()
