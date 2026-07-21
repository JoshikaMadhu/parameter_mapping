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

# TODO: verify these ranges with instructor/domain expert
PADA_HASTASANA = PoseTemplate(
    name="pada_hastasana",
    display_name="Pada Hastasana (Standing Forward Bend)",
    description=(
        "Deep forward flexion at the hips with a long spine, "
        "straight or slightly bent knees, head released toward the shins."
    ),
    ranges={
        "right_elbow": ParameterRange(165, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(165, 180, weight=0.5, label="Left elbow"),
        "right_knee": ParameterRange(155, 180, weight=1.2, label="Right knee"),
        "left_knee": ParameterRange(155, 180, weight=1.2, label="Left knee"),
        "spine_bend": ParameterRange(45, 85, weight=2.0, label="Spine bend (forward)"),
        "torso_rotation": ParameterRange(-5, 5, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(-5, 5, weight=1.0, label="Torso tilt"),
        "right_arm_elevation": ParameterRange(0, 40, weight=0.8, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(0, 40, weight=0.8, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(85, 100, weight=1.0, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(85, 100, weight=1.0, label="Knee symmetry"),
        "spine_straightness": ParameterRange(30, 70, weight=1.0, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(80, 100, weight=1.0, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(45, 55, weight=0.8, label="Weight distribution"),
    },
)

# TODO: verify these ranges with instructor/domain expert
ARDHA_CHAKRASANA = PoseTemplate(
    name="ardha_chakrasana",
    display_name="Ardha Chakrasana (Standing Backward Bend)",
    description=(
        "Standing backward spinal extension with hips pushed forward, "
        "arms raised overhead or hands supporting the lower back."
    ),
    ranges={
        "right_elbow": ParameterRange(165, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(165, 180, weight=0.5, label="Left elbow"),
        "right_knee": ParameterRange(170, 180, weight=1.0, label="Right knee"),
        "left_knee": ParameterRange(170, 180, weight=1.0, label="Left knee"),
        "spine_bend": ParameterRange(-50, -15, weight=2.0, label="Spine bend (backward)"),
        "torso_rotation": ParameterRange(-5, 5, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(-5, 5, weight=1.2, label="Torso tilt"),
        "right_arm_elevation": ParameterRange(140, 180, weight=1.2, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(140, 180, weight=1.2, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(85, 100, weight=1.0, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(85, 100, weight=1.0, label="Knee symmetry"),
        "spine_straightness": ParameterRange(40, 80, weight=1.0, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(80, 100, weight=1.0, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(45, 55, weight=1.2, label="Weight distribution"),
    },
)

# TODO: verify these ranges with instructor/domain expert
ARDHA_KATI_CHAKRASANA = PoseTemplate(
    name="ardha_kati_chakrasana",
    display_name="Ardha Kati Chakrasana (Standing Side Bend)",
    description=(
        "Lateral spinal flexion to one side with stable hips and legs; "
        "one arm extends overhead in the direction of the bend."
    ),
    ranges={
        "right_elbow": ParameterRange(165, 180, weight=0.5, label="Right elbow"),
        "left_elbow": ParameterRange(165, 180, weight=0.5, label="Left elbow"),
        "right_knee": ParameterRange(170, 180, weight=1.0, label="Right knee"),
        "left_knee": ParameterRange(170, 180, weight=1.0, label="Left knee"),
        "spine_bend": ParameterRange(-8, 8, weight=1.0, label="Spine bend"),
        "torso_rotation": ParameterRange(-8, 8, weight=1.0, label="Torso rotation"),
        "torso_tilt": ParameterRange(15, 45, weight=2.0, label="Torso tilt (lateral)"),
        "right_arm_elevation": ParameterRange(140, 180, weight=1.5, label="Right arm elevation"),
        "left_arm_elevation": ParameterRange(0, 60, weight=1.0, label="Left arm elevation"),
        "arm_symmetry": ParameterRange(0, 50, weight=0.3, label="Arm symmetry"),
        "knee_symmetry": ParameterRange(0, 50, weight=0.3, label="Knee symmetry"),
        "spine_straightness": ParameterRange(70, 100, weight=1.0, label="Spine straightness"),
        "shoulder_alignment": ParameterRange(0, 50, weight=0.3, label="Shoulder alignment"),
        "weight_distribution": ParameterRange(40, 60, weight=1.2, label="Weight distribution"),
    },
)

POSE_REGISTRY: Dict[str, PoseTemplate] = {
    "tadasana": TADASANA,
    "vrikshasana": VRIKSHASANA,
    "warrior_pose": WARRIOR_POSE,
    "pada_hastasana": PADA_HASTASANA,
    "ardha_chakrasana": ARDHA_CHAKRASANA,
    "ardha_kati_chakrasana": ARDHA_KATI_CHAKRASANA,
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
