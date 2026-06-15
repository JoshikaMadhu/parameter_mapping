"""
Main orchestrator for the Quaternion Biomechanics Engine.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .calibration import CalibrationManager
from .feedback_engine import FeedbackEngine
from .joint_angles import JointAngleExtractor, JointAngles
from .pose_comparison import PoseComparisonEngine, PoseComparisonResult
from .pose_parameters import PoseParameterExtractor, PoseParameters
from .pose_templates import PoseTemplate, get_pose, list_poses
from .relative_orientation import RelativeOrientationComputer, RelativeOrientations
from .sensor_mapping import SensorMapper


class QuaternionBiomechanicsEngine:
    """
    Top-level engine that processes synchronized IMU quaternion frames
    and produces joint angles, pose parameters, scores, and feedback.
    """

    def __init__(self) -> None:
        self.mapper = SensorMapper()
        self.calibration = CalibrationManager(self.mapper)
        self.relative_computer = RelativeOrientationComputer()
        self.joint_extractor = JointAngleExtractor()
        self.pose_extractor = PoseParameterExtractor()
        self.comparison_engine = PoseComparisonEngine()
        self.feedback_engine = FeedbackEngine()

        self._last_joint_angles: Optional[JointAngles] = None
        self._last_pose_params: Optional[PoseParameters] = None
        self._last_relatives: Optional[RelativeOrientations] = None

    def calibrate(self, frames: List[Dict[str, list]]) -> None:
        """Run neutral-pose calibration from a list of sensor frames."""
        self.calibration.calibrate_from_frames(frames)

    def process_frame(
        self,
        frame: Dict[str, list],
        target_pose: Optional[str] = None,
    ) -> dict:
        """
        Process a single synchronized sensor frame.

        Parameters
        ----------
        frame : dict
            Sensor quaternions keyed by S1..S10, values [qw, qx, qy, qz].
        target_pose : str, optional
            Name of target yoga pose for comparison and feedback.

        Returns
        -------
        dict
            {
                "joint_angles": {...},
                "pose_parameters": {...},
                "pose_score": float | None,
                "feedback": [...],
                "comparison": {...} | None,
            }
        """
        missing = self.mapper.validate_frame(frame)
        if missing:
            raise ValueError(f"Missing sensors in frame: {missing}")

        calibrated = self.calibration.apply_frame(frame)
        relatives = self.relative_computer.compute(calibrated)
        joint_angles = self.joint_extractor.extract(relatives)
        pose_params = self.pose_extractor.extract(joint_angles, relatives, calibrated)

        self._last_joint_angles = joint_angles
        self._last_pose_params = pose_params
        self._last_relatives = relatives

        result = {
            "joint_angles": joint_angles.as_dict(),
            "pose_parameters": pose_params.as_dict(),
            "pose_score": None,
            "feedback": [],
            "comparison": None,
        }

        if target_pose:
            template = get_pose(target_pose)
            comparison = self.comparison_engine.compare(template, joint_angles, pose_params)
            feedback = self.feedback_engine.generate(comparison)
            result["pose_score"] = round(comparison.pose_score, 1)
            result["feedback"] = feedback
            result["comparison"] = comparison.as_dict()

        return result

    def analyze(
        self,
        frame: Dict[str, list],
        target_pose: str,
    ) -> dict:
        """Convenience alias for process_frame with a required target pose."""
        return self.process_frame(frame, target_pose=target_pose)

    def compare_pose(
        self,
        target_pose: str,
        joint_angles: Optional[JointAngles] = None,
        pose_params: Optional[PoseParameters] = None,
    ) -> PoseComparisonResult:
        """Compare cached or provided parameters against a pose template."""
        ja = joint_angles or self._last_joint_angles
        pp = pose_params or self._last_pose_params
        if ja is None or pp is None:
            raise RuntimeError("No processed data available. Call process_frame first.")
        template = get_pose(target_pose)
        return self.comparison_engine.compare(template, ja, pp)

    @staticmethod
    def available_poses() -> Dict[str, str]:
        return list_poses()

    @property
    def is_calibrated(self) -> bool:
        return self.calibration.is_calibrated
