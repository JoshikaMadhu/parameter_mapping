"""
Joint angle extraction from relative quaternions.

Uses swing-twist decomposition for hinge joints and direct quaternion
analysis for spine/torso angles. All angles returned in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .quaternion_utils import (
    rotate_vector,
    signed_twist_angle,
    to_euler,
    twist_angle,
)
from .relative_orientation import RelativeOrientations
from .sensor_mapping import LATERAL_AXIS, SAGITTAL_AXIS, VERTICAL_AXIS


@dataclass
class JointAngles:
    """All extracted joint angles in degrees."""

    right_elbow: float = 0.0
    left_elbow: float = 0.0
    right_knee: float = 0.0
    left_knee: float = 0.0
    spine_bend: float = 0.0
    torso_rotation: float = 0.0
    right_shoulder_flexion: float = 0.0
    left_shoulder_flexion: float = 0.0
    right_hip_flexion: float = 0.0
    left_hip_flexion: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "right_elbow": round(self.right_elbow, 2),
            "left_elbow": round(self.left_elbow, 2),
            "right_knee": round(self.right_knee, 2),
            "left_knee": round(self.left_knee, 2),
            "spine_bend": round(self.spine_bend, 2),
            "torso_rotation": round(self.torso_rotation, 2),
            "right_shoulder_flexion": round(self.right_shoulder_flexion, 2),
            "left_shoulder_flexion": round(self.left_shoulder_flexion, 2),
            "right_hip_flexion": round(self.right_hip_flexion, 2),
            "left_hip_flexion": round(self.left_hip_flexion, 2),
        }


class JointAngleExtractor:
    """
    Derives joint angles from relative orientations using quaternion math.

    Hinge joints (elbow, knee): swing-twist decomposition about lateral axis.
    Spine: sagittal bend and axial rotation from spine relative quaternion.
    Shoulder/hip: flexion angle from relative quaternion twist about lateral axis.
    """

    def extract(self, relatives: RelativeOrientations) -> JointAngles:
        return JointAngles(
            right_elbow=self._extension_angle(relatives.right_elbow),
            left_elbow=self._extension_angle(relatives.left_elbow),
            right_knee=self._extension_angle(relatives.right_knee),
            left_knee=self._extension_angle(relatives.left_knee),
            spine_bend=self._spine_bend(relatives.spine),
            torso_rotation=self._torso_rotation(relatives.spine),
            right_shoulder_flexion=self._extension_angle(relatives.right_shoulder),
            left_shoulder_flexion=self._extension_angle(relatives.left_shoulder),
            right_hip_flexion=self._extension_angle(relatives.right_hip),
            left_hip_flexion=self._extension_angle(relatives.left_hip),
        )

    @staticmethod
    def _extension_angle(q_rel: np.ndarray) -> float:
        """
        Hinge joint angle in extension convention (degrees).

        180° = fully extended/straight, decreasing values = more flexion.
        Uses swing-twist decomposition about the lateral axis.
        """
        flexion = twist_angle(q_rel, LATERAL_AXIS)
        return float(np.clip(180.0 - flexion, 0.0, 180.0))

    @staticmethod
    def _hinge_angle(q_rel: np.ndarray) -> float:
        """Alias for extension angle (kept for backward compatibility)."""
        return JointAngleExtractor._extension_angle(q_rel)

    @staticmethod
    def _spine_bend(q_spine: np.ndarray) -> float:
        """
        Forward/backward spine bend (sagittal flexion) in degrees.

        Positive = forward bend, negative = backward extension.
        Uses signed twist about the lateral axis of the lower spine.
        """
        return signed_twist_angle(q_spine, LATERAL_AXIS)

    @staticmethod
    def _torso_rotation(q_spine: np.ndarray) -> float:
        """
        Axial torso rotation in degrees.

        Positive = rotation to the right (clockwise from above).
        Uses signed twist about the vertical axis.
        """
        return signed_twist_angle(q_spine, VERTICAL_AXIS)

    @staticmethod
    def _arm_elevation(q_shoulder: np.ndarray) -> float:
        """
        Arm elevation angle from shoulder relative quaternion.

        Measures how far the upper arm is raised from hanging position
        by examining the rotation of the segment's longitudinal axis.
        """
        longitudinal = np.array([0.0, 0.0, -1.0])
        rotated = rotate_vector(q_shoulder, longitudinal)
        elevation = 90.0 - np.degrees(np.arccos(np.clip(rotated[2], -1.0, 1.0)))
        return float(elevation)
