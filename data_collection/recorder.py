"""Record teleoperation episodes in LeRobot format for GR00T fine-tuning.

Captures synchronized camera frames and joint positions while the operator
controls the hand via webcam tracking. Episodes are saved as parquet files
with metadata compatible with the LeRobot dataset specification.

Usage:
    python -m data_collection.recorder --task "close hand" --episodes 50
"""

import argparse
import json
import os
import time
import cv2
import numpy as np

try:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pd = None

from hand_control.hand_tracker import HandTracker
from hand_control.calibration import load_calibration


DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
FPS = 30
JOINT_NAMES = ["index", "middle", "ring", "pinky", "thumb_curl", "thumb_sweep"]


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _normalize_joint(value, cal_open, cal_closed):
    """Normalize a raw measurement to [0, 1] using calibration."""
    if cal_open is None or cal_closed is None or abs(cal_open - cal_closed) < 1e-6:
        return 0.0
    t = (cal_open - value) / (cal_open - cal_closed)
    return _clamp(t, 0.0, 1.0)


def record_episode(episode_index, task_description, cal, tracker, cap, chunk_dir, video_dir):
    """Record a single teleoperation episode.

    Returns:
        Number of frames recorded, or 0 if cancelled.
    """
    frames = []
    states = []
    actions = []
    timestamps = []

    # Video writer for front camera
    os.makedirs(video_dir, exist_ok=True)
    video_path = os.path.join(video_dir, f"episode_{episode_index:06d}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None

    print(f"\n  Episode {episode_index}: '{task_description}'")
    print("  Press SPACE to start recording, ESC to skip")

    # Wait for start signal
    while True:
        ok, frame = cap.read()
        if not ok:
            return 0
        frame = cv2.flip(frame, 1)
        _, frame = tracker.process_frame(frame)
        cv2.putText(frame, "SPACE to record | ESC to skip",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Data Collection", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            break
        if k == 27:
            return 0

    print("  Recording... press SPACE to stop")
    start_time = time.time()
    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        measurements, annotated = tracker.process_frame(frame)

        if writer is None:
            h, w, _ = frame.shape
            writer = cv2.VideoWriter(video_path, fourcc, FPS, (w, h))

        writer.write(frame)

        # Extract normalized joint state
        state = np.zeros(6, dtype=np.float32)
        if measurements:
            for i, name in enumerate(JOINT_NAMES):
                raw = measurements.get(name, 0.0)
                joint_cal = cal.get(name, {})
                state[i] = _normalize_joint(raw, joint_cal.get("open"), joint_cal.get("closed"))

        states.append(state.copy())
        timestamps.append(time.time() - start_time)

        # Action = next state (will be shifted by 1 frame in post-processing)
        if len(states) > 1:
            actions.append(states[-1].copy())

        cv2.putText(annotated, f"REC  frame {frame_index}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Data Collection", annotated)

        frame_index += 1

        # Rate limit to target FPS
        elapsed = time.time() - start_time
        expected = frame_index / FPS
        if expected > elapsed:
            time.sleep(expected - elapsed)

        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") or k == 27:
            break

    if writer:
        writer.release()

    # Pad last action (repeat final state)
    if states:
        actions.append(states[-1].copy())

    num_frames = len(states)
    if num_frames == 0:
        return 0

    # Save as parquet
    os.makedirs(chunk_dir, exist_ok=True)
    parquet_path = os.path.join(chunk_dir, f"episode_{episode_index:06d}.parquet")

    records = []
    global_index = episode_index * 1000  # offset for global indexing
    for i in range(num_frames):
        record = {
            "observation.state": states[i].tolist(),
            "action": actions[i].tolist(),
            "timestamp": np.float32(timestamps[i]),
            "frame_index": np.int64(i),
            "episode_index": np.int64(episode_index),
            "index": np.int64(global_index + i),
            "task_index": np.int64(0),
        }
        records.append(record)

    if pd is not None:
        df = pd.DataFrame(records)
        df.to_parquet(parquet_path, index=False)
    else:
        # Fallback: save as JSON lines
        json_path = parquet_path.replace(".parquet", ".jsonl")
        with open(json_path, "w") as f:
            for r in records:
                f.write(json.dumps(r, default=str) + "\n")

    print(f"  Saved {num_frames} frames → {parquet_path}")
    return num_frames


def write_metadata(dataset_dir, episodes_info, task_description, total_frames):
    """Write LeRobot-compatible metadata files."""
    meta_dir = os.path.join(dataset_dir, "meta")
    os.makedirs(meta_dir, exist_ok=True)

    # info.json
    info = {
        "codebase_version": "v2.1",
        "robot_type": "hand_6dof",
        "total_episodes": len(episodes_info),
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": len(episodes_info),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{len(episodes_info)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "action": {
                "dtype": "float32",
                "shape": [6],
                "names": [f"{n}.pos" for n in JOINT_NAMES],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [6],
                "names": [f"{n}.pos" for n in JOINT_NAMES],
            },
            "observation.images.front": {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channels"],
                "video_info": {
                    "video.fps": FPS,
                    "video.height": 480,
                    "video.width": 640,
                    "video.codec": "mp4v",
                    "video.channels": 3,
                },
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    with open(os.path.join(meta_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # tasks.jsonl
    with open(os.path.join(meta_dir, "tasks.jsonl"), "w") as f:
        f.write(json.dumps({"task_index": 0, "task": task_description}) + "\n")

    # episodes.jsonl
    with open(os.path.join(meta_dir, "episodes.jsonl"), "w") as f:
        for ep in episodes_info:
            f.write(json.dumps(ep) + "\n")

    # modality.json (GR00T data config)
    modality = {
        "state": {"hand": {"start": 0, "end": 6}},
        "action": {"hand": {"start": 0, "end": 6}},
        "video": {"front": {"original_key": "observation.images.front"}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    with open(os.path.join(meta_dir, "modality.json"), "w") as f:
        json.dump(modality, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Record teleoperation episodes")
    parser.add_argument("--task", type=str, default="close hand",
                        help="Task description for this recording session")
    parser.add_argument("--episodes", type=int, default=10,
                        help="Number of episodes to record")
    parser.add_argument("--output", type=str, default=DATASET_DIR,
                        help="Output dataset directory")
    args = parser.parse_args()

    cal = load_calibration()
    tracker = HandTracker()
    cap = cv2.VideoCapture(0)

    chunk_dir = os.path.join(args.output, "data", "chunk-000")
    video_dir = os.path.join(args.output, "videos", "chunk-000", "observation.images.front")

    episodes_info = []
    total_frames = 0

    print(f"Recording {args.episodes} episodes for task: '{args.task}'")

    for ep in range(args.episodes):
        n_frames = record_episode(ep, args.task, cal, tracker, cap, chunk_dir, video_dir)
        if n_frames > 0:
            episodes_info.append({
                "episode_index": ep,
                "tasks": [args.task],
                "length": n_frames,
            })
            total_frames += n_frames

    write_metadata(args.output, episodes_info, args.task, total_frames)

    cap.release()
    tracker.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Recorded {len(episodes_info)} episodes, {total_frames} total frames.")
    print(f"Dataset saved to {args.output}")


if __name__ == "__main__":
    main()
