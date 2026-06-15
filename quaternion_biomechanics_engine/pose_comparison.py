"""
Pose comparison engine — compares live parameters against pose templates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .joint_angles import JointAngles
from .pose_parameters import PoseParameters
from .pose_templates import ParameterRange, PoseTemplate


@dataclass
class ParameterMismatch:
    """Details of a single parameter deviation from the target pose."""

    parameter: str
    label: str
    current_value: float
    target_min: float
    target_max: float
    deviation: float
    normalized_error: float
    in_range: bool
    weight: float


@dataclass
class PoseComparisonResult:
    """Full comparison result between live data and a pose template."""

    pose_name: str
    pose_score: float
    parameter_errors: Dict[str, float] = field(default_factory=dict)
    parameter_accuracies: Dict[str, float] = field(default_factory=dict)
    mismatches: List[ParameterMismatch] = field(default_factory=list)
    overall_accuracy: float = 0.0

    def as_dict(self) -> dict:
        return {
            "pose_name": self.pose_name,
            "pose_score": round(self.pose_score, 1),
            "overall_accuracy": round(self.overall_accuracy, 1),
            "parameter_errors": {
                k: round(v, 2) for k, v in self.parameter_errors.items()
            },
            "parameter_accuracies": {
                k: round(v, 1) for k, v in self.parameter_accuracies.items()
            },
            "mismatches": [
                {
                    "parameter": m.parameter,
                    "label": m.label,
                    "current_value": round(m.current_value, 2),
                    "target_min": m.target_min,
                    "target_max": m.target_max,
                    "deviation": round(m.deviation, 2),
                    "in_range": m.in_range,
                }
                for m in self.mismatches
            ],
        }


class PoseComparisonEngine:
    """
    Compares live joint angles and pose parameters against a target
    pose template and computes scores and mismatch details.
    """

    def compare(
        self,
        template: PoseTemplate,
        joint_angles: JointAngles,
        pose_params: PoseParameters,
    ) -> PoseComparisonResult:
        live_values = self._merge_values(joint_angles, pose_params)
        mismatches: List[ParameterMismatch] = []
        errors: Dict[str, float] = {}
        accuracies: Dict[str, float] = {}
        weighted_score_sum = 0.0
        total_weight = 0.0

        for param_name, param_range in template.ranges.items():
            if param_name not in live_values:
                continue

            current = live_values[param_name]
            deviation = param_range.deviation(current)
            norm_error = param_range.normalized_error(current)
            in_range = param_range.contains(current)

            accuracy = max(0.0, (1.0 - norm_error) * 100.0)
            if in_range:
                accuracy = min(100.0, 100.0 - abs(norm_error) * 10.0)

            mismatch = ParameterMismatch(
                parameter=param_name,
                label=param_range.label or param_name,
                current_value=current,
                target_min=param_range.min_value,
                target_max=param_range.max_value,
                deviation=deviation,
                normalized_error=norm_error,
                in_range=in_range,
                weight=param_range.weight,
            )
            mismatches.append(mismatch)
            errors[param_name] = abs(deviation)
            accuracies[param_name] = accuracy

            param_score = accuracy * param_range.weight
            weighted_score_sum += param_score
            total_weight += param_range.weight * 100.0

        pose_score = (weighted_score_sum / total_weight * 100.0) if total_weight > 0 else 0.0
        overall_accuracy = sum(accuracies.values()) / len(accuracies) if accuracies else 0.0

        mismatches.sort(key=lambda m: abs(m.deviation) * m.weight, reverse=True)

        return PoseComparisonResult(
            pose_name=template.name,
            pose_score=min(100.0, max(0.0, pose_score)),
            parameter_errors=errors,
            parameter_accuracies=accuracies,
            mismatches=mismatches,
            overall_accuracy=overall_accuracy,
        )

    @staticmethod
    def _merge_values(
        joint_angles: JointAngles,
        pose_params: PoseParameters,
    ) -> Dict[str, float]:
        values = joint_angles.as_dict()
        values.update(pose_params.as_dict())
        return values
