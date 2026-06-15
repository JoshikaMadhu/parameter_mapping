#!/usr/bin/env python3
"""
Example usage of the Quaternion Biomechanics Engine.

Demonstrates calibration, live frame processing, pose comparison,
and feedback generation for Warrior I pose.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quaternion_biomechanics_engine import QuaternionBiomechanicsEngine
from quaternion_biomechanics_engine.quaternion_utils import from_euler, multiply


def make_frame(segment_eulers: dict) -> dict:
    """
    Build a sensor frame from per-segment Euler angles (degrees).

    segment_eulers keys match BodySegmentName values, values are [roll, pitch, yaw].
    """
    from quaternion_biomechanics_engine.sensor_mapping import SENSOR_TO_SEGMENT

    sensor_eulers = {}
    segment_to_sensor = {v.value: k for k, v in SENSOR_TO_SEGMENT.items()}

    for segment, euler in segment_eulers.items():
        sensor_id = segment_to_sensor[segment]
        q = from_euler(euler, seq="xyz", degrees=True)
        sensor_eulers[sensor_id] = q.tolist()

    return sensor_eulers


def generate_calibration_frames(n: int = 30) -> list:
    """Generate neutral standing calibration frames with tiny noise."""
    neutral = {
        "right_upper_arm": [0, 0, 0],
        "right_forearm": [0, 0, 0],
        "left_upper_arm": [0, 0, 0],
        "left_forearm": [0, 0, 0],
        "upper_spine": [0, 0, 0],
        "lower_spine": [0, 0, 0],
        "right_thigh": [0, 0, 0],
        "left_thigh": [0, 0, 0],
        "left_shin": [0, 0, 0],
        "right_shin": [0, 0, 0],
    }
    frames = []
    rng = np.random.default_rng(42)
    for _ in range(n):
        noisy = {
            seg: [a + rng.normal(0, 0.3) for a in angles]
            for seg, angles in neutral.items()
        }
        frames.append(make_frame(noisy))
    return frames


def generate_warrior_frame() -> dict:
    """Simulate a Warrior I pose with left knee bent and arms raised."""
    return make_frame({
        "right_upper_arm": [0, -160, 0],
        "right_forearm": [0, -160, 0],
        "left_upper_arm": [0, -160, 0],
        "left_forearm": [0, -160, 0],
        "upper_spine": [0, 0, 0],
        "lower_spine": [0, 0, 0],
        "right_thigh": [0, -10, 0],
        "left_thigh": [0, 45, 0],
        "left_shin": [0, -5, 0],
        "right_shin": [0, 10, 0],
    })


def generate_tadasana_frame() -> dict:
    """Simulate a near-perfect Mountain pose."""
    return make_frame({
        "right_upper_arm": [0, 5, 0],
        "right_forearm": [0, 0, 0],
        "left_upper_arm": [0, 5, 0],
        "left_forearm": [0, 0, 0],
        "upper_spine": [0, 0, 0],
        "lower_spine": [0, 0, 0],
        "right_thigh": [0, 0, 0],
        "left_thigh": [0, 0, 0],
        "left_shin": [0, 0, 0],
        "right_shin": [0, 0, 0],
    })


def main() -> None:
    engine = QuaternionBiomechanicsEngine()

    print("=" * 60)
    print("Quaternion Biomechanics Engine — Example Run")
    print("=" * 60)

    # Step 1: Calibration
    print("\n[1] Calibrating from neutral standing frames...")
    cal_frames = generate_calibration_frames()
    engine.calibrate(cal_frames)
    print(f"    Calibrated: {engine.is_calibrated}")

    # Step 2: Process Tadasana
    print("\n[2] Analyzing Tadasana (Mountain Pose)...")
    tadasana_frame = generate_tadasana_frame()
    tadasana_result = engine.analyze(tadasana_frame, "tadasana")
    print_result("Tadasana", tadasana_result)

    # Step 3: Process Warrior Pose
    print("\n[3] Analyzing Warrior I Pose...")
    warrior_frame = generate_warrior_frame()
    warrior_result = engine.analyze(warrior_frame, "warrior_pose")
    print_result("Warrior I", warrior_result)

    # Save example I/O
    examples_dir = Path(__file__).parent
    with open(examples_dir / "example_input.json", "w") as f:
        json.dump({
            "calibration_frames": cal_frames[:3],
            "warrior_pose_frame": warrior_frame,
            "tadasana_frame": tadasana_frame,
        }, f, indent=2)

    with open(examples_dir / "example_output.json", "w") as f:
        json.dump({
            "tadasana": tadasana_result,
            "warrior_pose": warrior_result,
        }, f, indent=2)

    print(f"\nExample I/O saved to {examples_dir}/")


def print_result(pose_name: str, result: dict) -> None:
    print(f"\n  --- {pose_name} ---")
    print(f"  Pose Score: {result['pose_score']}%")
    print(f"  Joint Angles:")
    for k, v in result["joint_angles"].items():
        print(f"    {k}: {v}°")
    print(f"  Pose Parameters:")
    for k, v in result["pose_parameters"].items():
        print(f"    {k}: {v}")
    print(f"  Feedback:")
    for msg in result["feedback"]:
        print(f"    • {msg}")


if __name__ == "__main__":
    main()
