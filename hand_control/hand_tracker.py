"""MediaPipe hand tracking wrapper for 6-DOF robotic hand control.

Extracts finger bend angles and thumb sweep ratio from webcam input
using MediaPipe hand landmarks.
"""

import math
import cv2
import mediapipe as mp


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _angle(a, b, c):
    """Compute angle at point b formed by points a-b-c in degrees."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    dot = bax * bcx + bay * bcy
    mag1 = math.hypot(bax, bay)
    mag2 = math.hypot(bcx, bcy)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 180.0
    return math.degrees(math.acos(_clamp(dot / (mag1 * mag2), -1, 1)))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# MediaPipe landmark triplets for each finger bend angle
FINGER_LANDMARKS = {
    "index": (5, 6, 7),
    "middle": (9, 10, 11),
    "ring": (13, 14, 15),
    "pinky": (17, 18, 19),
    "thumb_curl": (2, 3, 4),
}

# Thumb sweep uses distance ratio instead of angle
THUMB_SWEEP_LANDMARKS = {
    "thumb_ip": 3,    # thumb IP joint
    "pinky_mcp": 17,  # pinky MCP
    "index_mcp": 5,   # index MCP (reference width)
}


class HandTracker:
    """Wraps MediaPipe hand detection and extracts joint measurements.

    Provides per-frame finger angles and thumb sweep ratio from a single
    webcam feed. All measurements are returned as a dict keyed by joint name.
    """

    def __init__(self, max_hands=1, detection_confidence=0.6, tracking_confidence=0.6):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process_frame(self, frame):
        """Process a BGR frame and return joint measurements.

        Args:
            frame: BGR image from cv2.VideoCapture (already flipped if needed).

        Returns:
            dict with keys: index, middle, ring, pinky (angles in degrees),
            thumb_curl (angle), thumb_sweep (distance ratio), or None if no hand.
            Also returns the annotated frame.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if not result.multi_hand_landmarks:
            return None, frame

        hand = result.multi_hand_landmarks[0]
        self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)

        h, w, _ = frame.shape
        lm = hand.landmark

        measurements = {}

        # Finger bend angles
        for name, (a, b, c) in FINGER_LANDMARKS.items():
            pa = (lm[a].x * w, lm[a].y * h)
            pb = (lm[b].x * w, lm[b].y * h)
            pc = (lm[c].x * w, lm[c].y * h)
            measurements[name] = _angle(pa, pb, pc)

        # Thumb sweep ratio (distance-based)
        thumb_ip = (lm[3].x * w, lm[3].y * h)
        pinky_mcp = (lm[17].x * w, lm[17].y * h)
        index_mcp = (lm[5].x * w, lm[5].y * h)

        hand_width = _dist(index_mcp, pinky_mcp)
        if hand_width > 1e-6:
            measurements["thumb_sweep"] = _dist(thumb_ip, pinky_mcp) / hand_width
        else:
            measurements["thumb_sweep"] = 1.0

        return measurements, frame

    def release(self):
        self.hands.close()
