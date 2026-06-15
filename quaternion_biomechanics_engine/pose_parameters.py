"""
High-level posture parameter extraction for yoga pose analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .joint_angles import JointAngles
from .quaternion_utils import rotate_vector, to_euler
from .relative_orientation import RelativeOrientations
from .sensor_mapping import BodySegmentName, VERTICAL_AXIS


@dataclass
class PoseParameters:
    """Structured posture parameters derived from joint angles and orientations."""

    arm_symmetry: float = 0.0
    knee_symmetry: float = 0.0
    spine_straightness: float = 100.0
    torso_tilt: float = 0.0
    torso_rotation: float = 0.0
    shoulder_alignment: float = 0.0
    posture_stability: float = 100.0
    right_arm_elevation: float = 0.0
    left_arm_elevation: float = 0.0
    weight_distribution: float = 50.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "arm_symmetry": round(self.arm_symmetry, 2),
            "knee_symmetry": round(self.knee_symmetry, 2),
            "spine_straightness": round(self.spine_straightness, 2),
            "torso_tilt": round(self.torso_tilt, 2),
            "torso_rotation": round(self.torso_rotation, 2),
            "shoulder_alignment": round(self.shoulder_alignment, 2),
            "posture_stability": round(self.posture_stability, 2),
            "right_arm_elevation": round(self.right_arm_elevation, 2),
            "left_arm_elevation": round(self.left_arm_elevation, 2),
            "weight_distribution": round(self.weight_distribution, 2),
        }


class PoseParameterExtractor:
    """
    Derives high-level posture metrics from joint angles, relative
    orientations, and raw segment quaternions.
    """

    def __init__(self) -> None:
        self._prev_params: PoseParameters | None = None

    def extract(
        self,
        joint_angles: JointAngles,
        relatives: RelativeOrientations,
        segments: Dict[BodySegmentName, np.ndarray],
    ) -> PoseParameters:
        right_arm_elev = self._arm_elevation(relatives.right_shoulder)
        left_arm_elev = self._arm_elevation(relatives.left_shoulder)

        arm_symmetry = 100.0 - min(abs(right_arm_elev - left_arm_elev), 100.0)
        knee_symmetry = 100.0 - min(
            abs(joint_angles.right_knee - joint_angles.left_knee), 100.0
        )

        spine_straightness = max(0.0, 100.0 - abs(joint_angles.spine_bend) * 2.0)

        torso_tilt = self._torso_tilt(segments)

        shoulder_alignment = 100.0 - min(
            abs(joint_angles.right_shoulder_flexion - joint_angles.left_shoulder_flexion),
            100.0,
        )

        stability = self._posture_stability(joint_angles)

        weight_dist = self._weight_distribution(joint_angles)

        params = PoseParameters(
            arm_symmetry=arm_symmetry,
            knee_symmetry=knee_symmetry,
            spine_straightness=spine_straightness,
            torso_tilt=torso_tilt,
            torso_rotation=joint_angles.torso_rotation,
            shoulder_alignment=shoulder_alignment,
            posture_stability=stability,
            right_arm_elevation=right_arm_elev,
            left_arm_elevation=left_arm_elev,
            weight_distribution=weight_dist,
        )

        self._prev_params = params
        return params

    @staticmethod
    def _arm_elevation(q_shoulder: np.ndarray) -> float:
        """Elevation of upper arm from vertical (0 = hanging, 180 = overhead)."""
        longitudinal = np.array([0.0, 0.0, -1.0])
        rotated = rotate_vector(q_shoulder, longitudinal)
        angle_from_down = np.degrees(np.arccos(np.clip(-rotated[2], -1.0, 1.0)))
        return float(angle_from_down)

    @staticmethod
    def _torso_tilt(segments: Dict[BodySegmentName, np.ndarray]) -> float:
        """
        Lateral tilt of the torso in degrees.

        Derived from the lower spine segment orientation relative to vertical.
        Positive = tilt to the right.
        """
        lower_spine_q = segments[BodySegmentName.LOWER_SPINE]
        up_vector = rotate_vector(lower_spine_q, np.array([0.0, 0.0, 1.0]))
        lateral_tilt = np.degrees(np.arcsin(np.clip(up_vector[0], -1.0, 1.0)))
        return float(lateral_tilt)

    @staticmethod
    def _posture_stability(joint_angles: JointAngles) -> float:
        """
        Single-frame stability estimate based on joint angle symmetry
        and spine alignment. Higher = more stable.
        """
        symmetry_score = (
            (100.0 - min(abs(joint_angles.right_elbow - joint_angles.left_elbow), 100.0))
            + (100.0 - min(abs(joint_angles.right_knee - joint_angles.left_knee), 100.0))
        ) / 2.0
        spine_score = max(0.0, 100.0 - abs(joint_angles.spine_bend) * 3.0)
        return (symmetry_score + spine_score) / 2.0

    @staticmethod
    def _weight_distribution(joint_angles: JointAngles) -> float:
        """
        Estimate weight distribution as percentage on left leg.

        50 = even, >50 = more weight on left, <50 = more weight on right.
        Based on relative knee flexion asymmetry.
        """
        knee_diff = joint_angles.left_knee - joint_angles.right_knee
        return float(np.clip(50.0 + knee_diff * 0.5, 0.0, 100.0))
