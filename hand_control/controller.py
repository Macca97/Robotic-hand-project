"""Unified 6-DOF hand controller.

Combines finger tracking, thumb curl, and thumb sweep into a single
controller that drives all 6 motors from one webcam feed.
"""

import time
import cv2
from .hand_tracker import HandTracker
from .serial_interface import FingerSerialInterface, ThumbSerialInterface
from .calibration import load_calibration


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _map_angle_to_position(angle, open_angle, closed_angle, pos_min=0, pos_max=4095):
    """Map a measured angle to a motor position using calibration endpoints."""
    if open_angle is None or closed_angle is None:
        return None
    t = (open_angle - angle) / (open_angle - closed_angle)
    t = _clamp(t, 0.0, 1.0)
    return int(pos_min + t * (pos_max - pos_min))


def _map_to_thumb_target(value, open_val, closed_val, right_home, left_limit):
    """Map a measurement to thumb motor target using calibration + motor range."""
    if open_val is None or closed_val is None:
        return None
    t = (open_val - value) / (open_val - closed_val)
    t = _clamp(t, 0.0, 1.0)
    return int(round(right_home + t * (left_limit - right_home)))


# Joint name → motor ID for finger serial interface
FINGER_MOTOR_MAP = {"index": 0, "middle": 1, "ring": 2, "pinky": 3}

SEND_HZ = 60
DEADBAND_FINGER = 10
DEADBAND_THUMB = 2


class HandController:
    """Drives all 6 hand motors from a single webcam feed.

    Reads calibration from config/calibration.json and maps MediaPipe
    hand landmarks to motor positions in real time.
    """

    def __init__(self, finger_port=None, thumb_port=None):
        self.cal = load_calibration()
        self.tracker = HandTracker()

        self.finger_serial = FingerSerialInterface(port=finger_port)
        self.thumb_serial = ThumbSerialInterface(port=thumb_port)

        self.last_positions = {}
        self.last_send_time = 0

    def connect(self):
        """Open serial connections to both ESP32 controllers."""
        print("Connecting to finger controller...")
        self.finger_serial.connect()
        print(f"  Connected on {self.finger_serial.port}")

        print("Connecting to thumb controller...")
        self.thumb_serial.connect()
        print(f"  Connected on {self.thumb_serial.port}")
        print(f"  Thumb range: right_home={self.thumb_serial.right_home}, "
              f"left_limit={self.thumb_serial.left_limit}")

    def get_joint_positions(self, measurements):
        """Convert hand measurements to motor positions using calibration.

        Returns:
            dict mapping joint name to normalized position [0, 1] and raw motor target.
        """
        positions = {}

        # Finger angles → motor positions (0-4095)
        for name in ["index", "middle", "ring", "pinky"]:
            angle = measurements.get(name)
            if angle is None:
                continue
            cal = self.cal.get(name, {})
            pos = _map_angle_to_position(angle, cal.get("open"), cal.get("closed"))
            if pos is not None:
                positions[name] = {"motor_pos": pos, "normalized": pos / 4095.0}

        # Thumb curl → motor target
        thumb_angle = measurements.get("thumb_curl")
        if thumb_angle is not None:
            cal = self.cal.get("thumb_curl", {})
            target = _map_to_thumb_target(
                thumb_angle, cal.get("open"), cal.get("closed"),
                self.thumb_serial.right_home, self.thumb_serial.left_limit,
            )
            if target is not None:
                rng = abs(self.thumb_serial.left_limit - self.thumb_serial.right_home)
                norm = abs(target - self.thumb_serial.right_home) / rng if rng > 0 else 0
                positions["thumb_curl"] = {"motor_pos": target, "normalized": norm}

        # Thumb sweep → motor target
        sweep_ratio = measurements.get("thumb_sweep")
        if sweep_ratio is not None:
            cal = self.cal.get("thumb_sweep", {})
            target = _map_to_thumb_target(
                sweep_ratio, cal.get("open"), cal.get("closed"),
                self.thumb_serial.right_home, self.thumb_serial.left_limit,
            )
            if target is not None:
                rng = abs(self.thumb_serial.left_limit - self.thumb_serial.right_home)
                norm = abs(target - self.thumb_serial.right_home) / rng if rng > 0 else 0
                positions["thumb_sweep"] = {"motor_pos": target, "normalized": norm}

        return positions

    def send_commands(self, positions):
        """Send motor commands with rate limiting and deadband filtering."""
        now = time.time()
        if now - self.last_send_time < (1.0 / SEND_HZ):
            return

        for name, data in positions.items():
            pos = data["motor_pos"]
            last = self.last_positions.get(name)
            deadband = DEADBAND_THUMB if "thumb" in name else DEADBAND_FINGER

            if last is not None and abs(pos - last) <= deadband:
                continue

            if name in FINGER_MOTOR_MAP:
                self.finger_serial.send(FINGER_MOTOR_MAP[name], pos)
            elif name in ("thumb_curl", "thumb_sweep"):
                self.thumb_serial.send(pos)

            self.last_positions[name] = pos

        self.last_send_time = now

    def run(self):
        """Main control loop: webcam → tracking → motor commands."""
        self.connect()
        cap = cv2.VideoCapture(0)
        print("Hand controller running. Press ESC to quit.")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            measurements, frame = self.tracker.process_frame(frame)

            if measurements:
                positions = self.get_joint_positions(measurements)
                self.send_commands(positions)

                # Draw joint info on frame
                y = 30
                for name, data in positions.items():
                    cv2.putText(frame, f"{name}: {data['normalized']:.2f}",
                                (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    y += 28

            cv2.imshow("Hand Controller", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        self.finger_serial.close()
        self.thumb_serial.close()
        self.tracker.release()
        cv2.destroyAllWindows()

    def close(self):
        self.finger_serial.close()
        self.thumb_serial.close()
        self.tracker.release()


if __name__ == "__main__":
    controller = HandController()
    controller.run()
