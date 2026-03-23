"""Interactive calibration tool for the 6-DOF robotic hand.

Records open/closed positions for each joint by tracking the operator's
hand via webcam. Calibration data is saved to config/calibration.json.
"""

import json
import os
import cv2
from .hand_tracker import HandTracker

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")
CAL_FILE = os.path.join(CONFIG_DIR, "calibration.json")

JOINTS = {
    1: "index",
    2: "middle",
    3: "ring",
    4: "pinky",
    5: "thumb_curl",
    6: "thumb_sweep",
}

DEFAULT_CAL = {name: {"open": None, "closed": None} for name in JOINTS.values()}


def load_calibration():
    """Load calibration from disk, or return defaults."""
    if os.path.exists(CAL_FILE):
        with open(CAL_FILE, "r") as f:
            return json.load(f)
    return DEFAULT_CAL.copy()


def save_calibration(cal):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CAL_FILE, "w") as f:
        json.dump(cal, f, indent=2)


def run_calibration():
    """Interactive calibration loop.

    Keys:
        1-6: Select joint
        o: Set current measurement as open position
        c: Set current measurement as closed position
        ESC: Save and exit
    """
    cal = load_calibration()
    tracker = HandTracker()
    cap = cv2.VideoCapture(0)
    selected = 1

    print("Calibration Tool — 6-DOF Robotic Hand")
    print("Keys: 1-6 select joint | o = open | c = closed | ESC = save & quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        measurements, frame = tracker.process_frame(frame)

        joint_name = JOINTS[selected]
        cv2.putText(frame, f"Selected: {joint_name.upper()} (key {selected})",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        y = 80
        for name in JOINTS.values():
            o = cal[name]["open"]
            c = cal[name]["closed"]
            o_str = f"{o:.1f}" if o is not None else "-"
            c_str = f"{c:.1f}" if c is not None else "-"
            cv2.putText(frame, f"{name}: open={o_str} closed={c_str}",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            y += 28

        if measurements:
            val = measurements.get(joint_name)
            if val is not None:
                cv2.putText(frame, f"Current: {val:.2f}",
                            (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Hand Calibration", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == 27:
            break
        if k in [ord(str(i)) for i in range(1, 7)]:
            selected = int(chr(k))
        if k == ord("o") and measurements:
            val = measurements.get(joint_name)
            if val is not None:
                cal[joint_name]["open"] = val
                print(f"{joint_name} OPEN = {val:.2f}")
        if k == ord("c") and measurements:
            val = measurements.get(joint_name)
            if val is not None:
                cal[joint_name]["closed"] = val
                print(f"{joint_name} CLOSED = {val:.2f}")

        save_calibration(cal)

    cap.release()
    tracker.release()
    cv2.destroyAllWindows()
    print(f"Calibration saved to {CAL_FILE}")


if __name__ == "__main__":
    run_calibration()
