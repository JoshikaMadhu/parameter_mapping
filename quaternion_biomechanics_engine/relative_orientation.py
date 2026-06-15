"""
Relative orientation computation between connected body segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .quaternion_utils import relative_quaternion
from .sensor_mapping import BodySegmentName


@dataclass
class RelativeOrientations:
    """Container for all computed relative orientations."""

    right_elbow: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    left_elbow: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    right_knee: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    left_knee: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    spine: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    right_shoulder: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    left_shoulder: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    right_hip: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    left_hip: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))

    def as_dict(self) -> Dict[str, list]:
        return {
            "right_elbow": self.right_elbow.tolist(),
            "left_elbow": self.left_elbow.tolist(),
            "right_knee": self.right_knee.tolist(),
            "left_knee": self.left_knee.tolist(),
            "spine": self.spine.tolist(),
            "right_shoulder": self.right_shoulder.tolist(),
            "left_shoulder": self.left_shoulder.tolist(),
            "right_hip": self.right_hip.tolist(),
            "left_hip": self.left_hip.tolist(),
        }


class RelativeOrientationComputer:
    """
    Computes relative orientations between anatomically connected segments.

    For each joint:
        Q_relative = inverse(parent) * child
    """

    def compute(self, segments: Dict[BodySegmentName, np.ndarray]) -> RelativeOrientations:
        """
        Parameters
        ----------
        segments : dict
            Calibrated quaternions keyed by BodySegmentName.

        Returns
        -------
        RelativeOrientations
        """
        def q(name: BodySegmentName) -> np.ndarray:
            return segments[name]

        return RelativeOrientations(
            right_elbow=relative_quaternion(
                q(BodySegmentName.RIGHT_UPPER_ARM),
                q(BodySegmentName.RIGHT_FOREARM),
            ),
            left_elbow=relative_quaternion(
                q(BodySegmentName.LEFT_UPPER_ARM),
                q(BodySegmentName.LEFT_FOREARM),
            ),
            right_knee=relative_quaternion(
                q(BodySegmentName.RIGHT_THIGH),
                q(BodySegmentName.RIGHT_SHIN),
            ),
            left_knee=relative_quaternion(
                q(BodySegmentName.LEFT_THIGH),
                q(BodySegmentName.LEFT_SHIN),
            ),
            spine=relative_quaternion(
                q(BodySegmentName.LOWER_SPINE),
                q(BodySegmentName.UPPER_SPINE),
            ),
            right_shoulder=relative_quaternion(
                q(BodySegmentName.UPPER_SPINE),
                q(BodySegmentName.RIGHT_UPPER_ARM),
            ),
            left_shoulder=relative_quaternion(
                q(BodySegmentName.UPPER_SPINE),
                q(BodySegmentName.LEFT_UPPER_ARM),
            ),
            right_hip=relative_quaternion(
                q(BodySegmentName.LOWER_SPINE),
                q(BodySegmentName.RIGHT_THIGH),
            ),
            left_hip=relative_quaternion(
                q(BodySegmentName.LOWER_SPINE),
                q(BodySegmentName.LEFT_THIGH),
            ),
        )
