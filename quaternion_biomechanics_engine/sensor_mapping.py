"""
Body segment registry and sensor-to-segment mapping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np


class BodySegmentName(str, Enum):
    RIGHT_UPPER_ARM = "right_upper_arm"
    RIGHT_FOREARM = "right_forearm"
    LEFT_UPPER_ARM = "left_upper_arm"
    LEFT_FOREARM = "left_forearm"
    UPPER_SPINE = "upper_spine"
    LOWER_SPINE = "lower_spine"
    RIGHT_THIGH = "right_thigh"
    LEFT_THIGH = "left_thigh"
    LEFT_SHIN = "left_shin"
    RIGHT_SHIN = "right_shin"


@dataclass
class BodySegment:
    """Represents a single anatomical body segment tracked by an IMU."""

    name: BodySegmentName
    sensor_id: str
    parent: Optional[BodySegmentName] = None
    children: List[BodySegmentName] = field(default_factory=list)
    flexion_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))

    def __post_init__(self) -> None:
        self.flexion_axis = np.asarray(self.flexion_axis, dtype=float)


# Default sensor-to-segment mapping
SENSOR_TO_SEGMENT: Dict[str, BodySegmentName] = {
    "S1": BodySegmentName.RIGHT_UPPER_ARM,
    "S2": BodySegmentName.RIGHT_FOREARM,
    "S3": BodySegmentName.LEFT_UPPER_ARM,
    "S4": BodySegmentName.LEFT_FOREARM,
    "S5": BodySegmentName.UPPER_SPINE,
    "S6": BodySegmentName.LOWER_SPINE,
    "S7": BodySegmentName.RIGHT_THIGH,
    "S8": BodySegmentName.LEFT_THIGH,
    "S9": BodySegmentName.LEFT_SHIN,
    "S10": BodySegmentName.RIGHT_SHIN,
}

# Parent-child kinematic chain
SEGMENT_HIERARCHY: Dict[BodySegmentName, Optional[BodySegmentName]] = {
    BodySegmentName.RIGHT_UPPER_ARM: BodySegmentName.UPPER_SPINE,
    BodySegmentName.RIGHT_FOREARM: BodySegmentName.RIGHT_UPPER_ARM,
    BodySegmentName.LEFT_UPPER_ARM: BodySegmentName.UPPER_SPINE,
    BodySegmentName.LEFT_FOREARM: BodySegmentName.LEFT_UPPER_ARM,
    BodySegmentName.UPPER_SPINE: BodySegmentName.LOWER_SPINE,
    BodySegmentName.LOWER_SPINE: None,
    BodySegmentName.RIGHT_THIGH: BodySegmentName.LOWER_SPINE,
    BodySegmentName.LEFT_THIGH: BodySegmentName.LOWER_SPINE,
    BodySegmentName.RIGHT_SHIN: BodySegmentName.RIGHT_THIGH,
    BodySegmentName.LEFT_SHIN: BodySegmentName.LEFT_THIGH,
}

# Flexion axes in each segment's local frame (medial-lateral for limbs)
LATERAL_AXIS = np.array([0.0, 1.0, 0.0])
SAGITTAL_AXIS = np.array([1.0, 0.0, 0.0])
VERTICAL_AXIS = np.array([0.0, 0.0, 1.0])


def _build_registry() -> Dict[BodySegmentName, BodySegment]:
    """Construct the full body segment registry."""
    registry: Dict[BodySegmentName, BodySegment] = {}

    flexion_axes = {
        BodySegmentName.RIGHT_UPPER_ARM: LATERAL_AXIS,
        BodySegmentName.RIGHT_FOREARM: LATERAL_AXIS,
        BodySegmentName.LEFT_UPPER_ARM: LATERAL_AXIS,
        BodySegmentName.LEFT_FOREARM: LATERAL_AXIS,
        BodySegmentName.RIGHT_THIGH: LATERAL_AXIS,
        BodySegmentName.LEFT_THIGH: LATERAL_AXIS,
        BodySegmentName.RIGHT_SHIN: LATERAL_AXIS,
        BodySegmentName.LEFT_SHIN: LATERAL_AXIS,
        BodySegmentName.UPPER_SPINE: SAGITTAL_AXIS,
        BodySegmentName.LOWER_SPINE: SAGITTAL_AXIS,
    }

    segment_to_sensor = {v: k for k, v in SENSOR_TO_SEGMENT.items()}

    for segment_name in BodySegmentName:
        parent = SEGMENT_HIERARCHY.get(segment_name)
        children = [
            child for child, p in SEGMENT_HIERARCHY.items() if p == segment_name
        ]
        registry[segment_name] = BodySegment(
            name=segment_name,
            sensor_id=segment_to_sensor[segment_name],
            parent=parent,
            children=children,
            flexion_axis=flexion_axes[segment_name],
        )

    return registry


class SensorMapper:
    """Maps raw sensor frame data to named body segments."""

    def __init__(self) -> None:
        self.registry = _build_registry()
        self._sensor_to_segment = dict(SENSOR_TO_SEGMENT)

    @property
    def sensor_ids(self) -> List[str]:
        return list(self._sensor_to_segment.keys())

    @property
    def segment_names(self) -> List[BodySegmentName]:
        return list(self.registry.keys())

    def get_segment(self, name: BodySegmentName) -> BodySegment:
        return self.registry[name]

    def get_segment_for_sensor(self, sensor_id: str) -> BodySegment:
        segment_name = self._sensor_to_segment[sensor_id]
        return self.registry[segment_name]

    def get_sensor_for_segment(self, name: BodySegmentName) -> str:
        for sensor_id, seg in self._sensor_to_segment.items():
            if seg == name:
                return sensor_id
        raise KeyError(f"No sensor mapped to segment {name}")

    def map_frame(self, frame: Dict[str, list]) -> Dict[BodySegmentName, np.ndarray]:
        """
        Convert a raw sensor frame to a dict keyed by BodySegmentName.

        Parameters
        ----------
        frame : dict
            Keys are sensor IDs (S1..S10), values are [qw, qx, qy, qz].

        Returns
        -------
        dict
            BodySegmentName -> quaternion ndarray [qw, qx, qy, qz]
        """
        result: Dict[BodySegmentName, np.ndarray] = {}
        for sensor_id, quat in frame.items():
            if sensor_id not in self._sensor_to_segment:
                continue
            segment_name = self._sensor_to_segment[sensor_id]
            result[segment_name] = np.asarray(quat, dtype=float)
        return result

    def validate_frame(self, frame: Dict[str, list]) -> List[str]:
        """Return list of missing sensor IDs."""
        return [sid for sid in self.sensor_ids if sid not in frame]
