"""
Neutral-pose calibration system.

Stores per-sensor quaternion offsets captured during a calibration pose and
applies them to live data:

    corrected = inverse(calibration) * live
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .quaternion_utils import inverse, multiply, normalize
from .sensor_mapping import BodySegmentName, SensorMapper


@dataclass
class CalibrationState:
    """Holds calibration quaternions keyed by body segment."""

    offsets: Dict[BodySegmentName, np.ndarray] = field(default_factory=dict)
    is_calibrated: bool = False
    frame_count: int = 0

    def reset(self) -> None:
        self.offsets.clear()
        self.is_calibrated = False
        self.frame_count = 0


class CalibrationManager:
    """
    Manages neutral-pose calibration for all body-mounted sensors.

    During calibration the user stands in a known neutral pose (Tadasana).
    Multiple frames are averaged to reduce noise before storing offsets.
    """

    def __init__(self, mapper: Optional[SensorMapper] = None) -> None:
        self.mapper = mapper or SensorMapper()
        self.state = CalibrationState()
        self._accumulator: Dict[BodySegmentName, List[np.ndarray]] = {}
        self._target_frames: int = 30

    @property
    def is_calibrated(self) -> bool:
        return self.state.is_calibrated

    def set_target_frames(self, count: int) -> None:
        self._target_frames = max(1, count)

    def begin_calibration(self) -> None:
        """Reset accumulator and start a new calibration session."""
        self.state.reset()
        self._accumulator.clear()

    def add_calibration_frame(self, frame: Dict[str, list]) -> bool:
        """
        Ingest one calibration frame.

        Returns True when enough frames have been collected and calibration
        is complete.
        """
        segment_quats = self.mapper.map_frame(frame)
        for segment, quat in segment_quats.items():
            self._accumulator.setdefault(segment, []).append(normalize(quat))

        self.state.frame_count += 1
        if self.state.frame_count >= self._target_frames:
            self._finalize()
            return True
        return False

    def calibrate_from_frames(self, frames: List[Dict[str, list]]) -> None:
        """Calibrate from a list of frames in one shot."""
        self.begin_calibration()
        for frame in frames:
            segment_quats = self.mapper.map_frame(frame)
            for segment, quat in segment_quats.items():
                self._accumulator.setdefault(segment, []).append(normalize(quat))
        self._finalize()

    def _finalize(self) -> None:
        """Average accumulated quaternions and store as calibration offsets."""
        for segment, quats in self._accumulator.items():
            avg = self._average_quaternions(quats)
            self.state.offsets[segment] = avg
        self.state.is_calibrated = True

    @staticmethod
    def _average_quaternions(quats: List[np.ndarray]) -> np.ndarray:
        """
        Compute the mean orientation of a set of quaternions via
        eigenvector method (Markley et al.).
        """
        if not quats:
            return np.array([1.0, 0.0, 0.0, 0.0])

        M = np.zeros((4, 4))
        for q in quats:
            q = normalize(q)
            if q[0] < 0:
                q = -q
            M += np.outer(q, q)

        eigenvalues, eigenvectors = np.linalg.eigh(M)
        avg = eigenvectors[:, np.argmax(eigenvalues)]
        return normalize(avg)

    def apply(self, segment_quats: Dict[BodySegmentName, np.ndarray]) -> Dict[BodySegmentName, np.ndarray]:
        """
        Apply calibration offsets to live segment quaternions.

        corrected = inverse(calibration) * live
        """
        if not self.state.is_calibrated:
            return {k: normalize(v) for k, v in segment_quats.items()}

        corrected: Dict[BodySegmentName, np.ndarray] = {}
        for segment, live_q in segment_quats.items():
            if segment in self.state.offsets:
                cal_q = self.state.offsets[segment]
                corrected[segment] = normalize(multiply(inverse(cal_q), live_q))
            else:
                corrected[segment] = normalize(live_q)
        return corrected

    def apply_frame(self, frame: Dict[str, list]) -> Dict[BodySegmentName, np.ndarray]:
        """Map and calibrate a raw sensor frame in one step."""
        segment_quats = self.mapper.map_frame(frame)
        return self.apply(segment_quats)

    def get_offsets(self) -> Dict[str, list]:
        """Return calibration offsets as serializable dict."""
        return {
            segment.value: self.state.offsets[segment].tolist()
            for segment in self.state.offsets
        }

    def load_offsets(self, offsets: Dict[str, list]) -> None:
        """Load previously saved calibration offsets."""
        self.state.offsets = {
            BodySegmentName(k): normalize(np.asarray(v, dtype=float))
            for k, v in offsets.items()
        }
        self.state.is_calibrated = len(self.state.offsets) > 0
