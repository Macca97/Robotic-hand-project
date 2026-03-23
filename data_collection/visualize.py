"""Visualize and validate a recorded dataset.

Loads a LeRobot-format dataset and displays joint trajectories
and episode statistics for quality checking before training.

Usage:
    python -m data_collection.visualize --dataset dataset/
"""

import argparse
import json
import os
import sys

JOINT_NAMES = ["index", "middle", "ring", "pinky", "thumb_curl", "thumb_sweep"]


def load_dataset_info(dataset_dir):
    info_path = os.path.join(dataset_dir, "meta", "info.json")
    if not os.path.exists(info_path):
        print(f"No info.json found at {info_path}")
        sys.exit(1)
    with open(info_path) as f:
        return json.load(f)


def load_episodes(dataset_dir):
    ep_path = os.path.join(dataset_dir, "meta", "episodes.jsonl")
    episodes = []
    if os.path.exists(ep_path):
        with open(ep_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
    return episodes


def summarize(dataset_dir):
    info = load_dataset_info(dataset_dir)
    episodes = load_episodes(dataset_dir)

    print(f"Dataset: {dataset_dir}")
    print(f"  Robot type:     {info.get('robot_type', 'unknown')}")
    print(f"  Total episodes: {info.get('total_episodes', 0)}")
    print(f"  Total frames:   {info.get('total_frames', 0)}")
    print(f"  FPS:            {info.get('fps', 0)}")
    print(f"  Action dims:    {info.get('features', {}).get('action', {}).get('shape', '?')}")

    if episodes:
        lengths = [ep.get("length", 0) for ep in episodes]
        print(f"\n  Episode lengths:")
        print(f"    Min:  {min(lengths)}")
        print(f"    Max:  {max(lengths)}")
        print(f"    Mean: {sum(lengths) / len(lengths):.1f}")

    # Check data files exist
    data_dir = os.path.join(dataset_dir, "data", "chunk-000")
    if os.path.exists(data_dir):
        files = [f for f in os.listdir(data_dir) if f.endswith(".parquet")]
        print(f"\n  Parquet files: {len(files)}")
    else:
        print(f"\n  No data directory found at {data_dir}")

    # Check video files
    video_dir = os.path.join(dataset_dir, "videos", "chunk-000")
    if os.path.exists(video_dir):
        video_count = sum(1 for _, _, files in os.walk(video_dir)
                         for f in files if f.endswith(".mp4"))
        print(f"  Video files:   {video_count}")

    # Validate joint names
    action_names = info.get("features", {}).get("action", {}).get("names", [])
    print(f"\n  Joint names: {action_names}")


def main():
    parser = argparse.ArgumentParser(description="Visualize dataset statistics")
    parser.add_argument("--dataset", type=str, default="dataset/",
                        help="Path to dataset directory")
    args = parser.parse_args()
    summarize(args.dataset)


if __name__ == "__main__":
    main()
