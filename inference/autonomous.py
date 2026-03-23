"""Autonomous hand control using a fine-tuned GR00T N1.5 model.

Loads a trained checkpoint and runs inference in a loop: captures a camera
frame, feeds it through the VLA model with a task instruction, and sends
the predicted joint positions to the hand motors.

Usage:
    python -m inference.autonomous --checkpoint path/to/checkpoint --task "close hand"
"""

import argparse
import time
import cv2
import numpy as np

from hand_control.serial_interface import FingerSerialInterface, ThumbSerialInterface

JOINT_NAMES = ["index", "middle", "ring", "pinky", "thumb_curl", "thumb_sweep"]
FINGER_MOTOR_MAP = {"index": 0, "middle": 1, "ring": 2, "pinky": 3}
INFERENCE_HZ = 10


def load_model(checkpoint_path):
    """Load a fine-tuned GR00T N1.5 model from checkpoint.

    Returns the model and processor ready for inference.
    """
    try:
        from gr00t.model.gr00t_n1 import GR00T_N1_5
        model = GR00T_N1_5.from_pretrained(checkpoint_path)
        model.eval()
        print(f"Loaded model from {checkpoint_path}")
        return model
    except ImportError:
        print("GR00T SDK not available. Install Isaac-GR00T for model inference.")
        print("Falling back to mock inference for testing.")
        return None


def preprocess_frame(frame, target_size=(640, 480)):
    """Preprocess a camera frame for model input."""
    frame = cv2.resize(frame, target_size)
    # Convert BGR to RGB and normalize to [0, 1]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def predict_actions(model, frame, task_description, current_state):
    """Run model inference to predict next joint positions.

    Args:
        model: Fine-tuned GR00T model (or None for mock).
        frame: Preprocessed camera frame (H, W, 3) float32.
        task_description: Natural language task instruction.
        current_state: Current joint positions, shape (6,) float32.

    Returns:
        Predicted joint positions, shape (6,) float32, values in [0, 1].
    """
    if model is None:
        # Mock inference: smoothly interpolate toward a target
        target = np.array([0.8, 0.8, 0.8, 0.8, 0.6, 0.5], dtype=np.float32)
        alpha = 0.05
        return current_state + alpha * (target - current_state)

    # Real model inference
    import torch
    with torch.no_grad():
        observation = {
            "observation.images.front": torch.from_numpy(frame).unsqueeze(0),
            "observation.state": torch.from_numpy(current_state).unsqueeze(0),
            "annotation.human.task_description": [task_description],
        }
        actions = model.predict_action(observation)
        return actions[0].cpu().numpy()


def actions_to_motor_commands(actions, thumb_serial):
    """Convert normalized [0,1] actions to motor positions.

    Returns:
        dict mapping joint name to integer motor position.
    """
    commands = {}

    # Fingers: 0-4095 range
    for i, name in enumerate(["index", "middle", "ring", "pinky"]):
        commands[name] = int(np.clip(actions[i], 0, 1) * 4095)

    # Thumb curl and sweep: map to ESP32 motor range
    if thumb_serial.right_home is not None and thumb_serial.left_limit is not None:
        rh = thumb_serial.right_home
        ll = thumb_serial.left_limit
        for i, name in enumerate(["thumb_curl", "thumb_sweep"], start=4):
            t = np.clip(actions[i], 0, 1)
            commands[name] = int(round(rh + t * (ll - rh)))

    return commands


def run_autonomous(checkpoint_path, task_description, finger_port=None, thumb_port=None):
    """Main autonomous control loop."""
    model = load_model(checkpoint_path)

    finger_serial = FingerSerialInterface(port=finger_port)
    thumb_serial = ThumbSerialInterface(port=thumb_port)

    print("Connecting to hand hardware...")
    finger_serial.connect()
    thumb_serial.connect()

    cap = cv2.VideoCapture(0)
    current_state = np.zeros(6, dtype=np.float32)
    interval = 1.0 / INFERENCE_HZ

    print(f"Running autonomous control: '{task_description}'")
    print("Press ESC to stop.")

    while True:
        start = time.time()

        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        processed = preprocess_frame(frame)

        # Model inference
        actions = predict_actions(model, processed, task_description, current_state)
        actions = np.clip(actions, 0, 1)

        # Send to motors
        commands = actions_to_motor_commands(actions, thumb_serial)
        for name, pos in commands.items():
            if name in FINGER_MOTOR_MAP:
                finger_serial.send(FINGER_MOTOR_MAP[name], pos)
            elif name in ("thumb_curl", "thumb_sweep"):
                thumb_serial.send(pos)

        current_state = actions.copy()

        # Display
        y = 30
        for i, name in enumerate(JOINT_NAMES):
            cv2.putText(frame, f"{name}: {actions[i]:.3f}",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y += 28
        cv2.putText(frame, f"Task: {task_description}",
                    (20, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "AUTONOMOUS MODE",
                    (20, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Autonomous Control", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

        # Rate limit
        elapsed = time.time() - start
        if elapsed < interval:
            time.sleep(interval - elapsed)

    cap.release()
    finger_serial.close()
    thumb_serial.close()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Autonomous hand control with GR00T")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to fine-tuned model checkpoint")
    parser.add_argument("--task", type=str, default="close hand",
                        help="Task instruction for the model")
    parser.add_argument("--finger-port", type=str, default=None)
    parser.add_argument("--thumb-port", type=str, default=None)
    args = parser.parse_args()

    run_autonomous(args.checkpoint, args.task, args.finger_port, args.thumb_port)


if __name__ == "__main__":
    main()
