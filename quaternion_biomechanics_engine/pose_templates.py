"""
Yoga pose template definitions with acceptable parameter ranges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class ParameterRange:
    """Acceptable min/max range for a single biomechanical parameter."""

    min_value: float
    max_value: float
    weight: float = 1.0
    label: str = ""

    def contains(self, value: float) -> bool:
        return self.min_value <= value <= self.max_value

    def deviation(self, value: float) -> float:
        """Signed deviation from nearest boundary (0 if in range)."""
        if value < self.min_value:
            return value - self.min_value
        if value > self.max_value:
            return value - self.max_value
        return 0.0

    def normalized_error(self, value: float) -> float:
        """Error as fraction of range width (0 = perfect, 1+ = out of range)."""
        mid = (self.min_value + self.max_value) / 2.0
        half_width = max((self.max_value - self.min_value) / 2.0, 1e-6)
        return abs(value - mid) / half_width


@dataclass
class PoseTemplate:
    """Defines acceptable ranges for all biomechanical parameters of a yoga pose."""

    name: str
    display_name: str
    description: str
    ranges: Dict[str, ParameterRange] = field(default_factory=dict)

    def get_range(self, param: str) -> Optional[ParameterRange]:
        return self.ranges.get(param)


TADASANA = PoseTemplate(
    name="tadasana",
    display_name="Tadasana (Mountain Pose)",
    description="Standing upright with arms at sides, spine straight, weight evenly distributed.",
    ranges={
        "right_elbow": ParameterRange(170, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(170, 180, weight=0.5, label="Left elbow"),
        "right_knee": ParameterRange(175, 180, weight=1.0, label="Right knee"),
        "left_knee": ParameterRange(175, 180, weight=1.0, label="Left knee"),
        "spine_bend": ParameterRange(-5, 5, weight=1.5, label="Spine bend"),
        "torso_rotation": ParameterRange(-5, 5, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(-3, 3, weight=1.0, label="Torso tilt"),
        "right_arm_elevation": ParameterRange(0, 15, weight=0.8, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(0, 15, weight=0.8, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(90, 100, weight=1.0, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(90, 100, weight=1.0, label="Knee symmetry"),
        "spine_straightness": ParameterRange(90, 100, weight=1.5, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(85, 100, weight=1.0, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(45, 55, weight=0.8, label="Weight distribution"),
    },
)

VRIKSHASANA = PoseTemplate(
    name="vrikshasana",
    display_name="Vrikshasana (Tree Pose)",
    description="Single-leg balance with opposite foot on inner thigh, arms raised overhead.",
    ranges={
        "right_elbow": ParameterRange(170, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(170, 180, weight=0.5, label="Left elbow"),
        "right_knee": ParameterRange(170, 180, weight=1.0, label="Right knee (standing leg)"),
        "left_knee": ParameterRange(150, 170, weight=1.5, label="Left knee (raised leg)"),
        "spine_bend": ParameterRange(-5, 5, weight=1.5, label="Spine bend"),
        "torso_rotation": ParameterRange(-5, 5, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(-3, 3, weight=1.0, label="Torso tilt"),
        "right_arm_elevation": ParameterRange(160, 180, weight=1.2, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(160, 180, weight=1.2, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(90, 100, weight=1.0, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(0, 40, weight=0.5, label="Knee symmetry"),
        "spine_straightness": ParameterRange(85, 100, weight=1.5, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(85, 100, weight=1.0, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(70, 90, weight=1.0, label="Weight on standing leg"),
    },
)

WARRIOR_POSE = PoseTemplate(
    name="warrior_pose",
    display_name="Virabhadrasana I (Warrior I)",
    description="Lunge with front knee bent ~90°, back leg straight, arms raised overhead.",
    ranges={
        "right_elbow": ParameterRange(170, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(170, 180, weight=0.5, label="Left elbow"),
        "left_knee": ParameterRange(85, 100, weight=2.0, label="Left knee (front)"),
        "right_knee": ParameterRange(170, 180, weight=1.5, label="Right knee (back)"),
        "spine_bend": ParameterRange(-5, 5, weight=1.5, label="Spine bend"),
        "torso_rotation": ParameterRange(-10, 10, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(-5, 5, weight=0.8, label="Torso tilt"),
        "right_arm_elevation": ParameterRange(160, 180, weight=1.2, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(160, 180, weight=1.2, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(90, 100, weight=1.0, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(0, 50, weight=0.5, label="Knee symmetry"),
        "spine_straightness": ParameterRange(80, 100, weight=1.0, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(85, 100, weight=1.0, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(55, 75, weight=0.8, label="Weight on front leg"),
    },
)

POSE_REGISTRY: Dict[str, PoseTemplate] = {
    "tadasana": TADASANA,
    "vrikshasana": VRIKSHASANA,
    "warrior_pose": WARRIOR_POSE,
}


def get_pose(name: str) -> PoseTemplate:
    """Retrieve a pose template by name."""
    key = name.lower().replace(" ", "_")
    if key not in POSE_REGISTRY:
        available = ", ".join(POSE_REGISTRY.keys())
        raise KeyError(f"Unknown pose '{name}'. Available: {available}")
    return POSE_REGISTRY[key]


def list_poses() -> Dict[str, str]:
    """Return pose name -> display name mapping."""
    return {p.name: p.display_name for p in POSE_REGISTRY.values()}
