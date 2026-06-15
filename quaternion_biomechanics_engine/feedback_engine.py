"""
Human-readable feedback generation based on pose parameter deviations.
"""

from __future__ import annotations

from typing import Dict, List

from .pose_comparison import ParameterMismatch, PoseComparisonResult


FEEDBACK_TEMPLATES: Dict[str, Dict[str, str]] = {
    "right_elbow": {
        "low": "Bend your right elbow more.",
        "high": "Straighten your right elbow.",
    },
    "left_elbow": {
        "low": "Bend your left elbow more.",
        "high": "Straighten your left elbow.",
    },
    "right_knee": {
        "low": "Bend your right knee more.",
        "high": "Straighten your right knee.",
    },
    "left_knee": {
        "low": "Bend your left knee more.",
        "high": "Straighten your left knee.",
    },
    "spine_bend": {
        "low": "Arch your back slightly — you're leaning too far forward.",
        "high": "Bend forward slightly — you're leaning too far back.",
    },
    "torso_rotation": {
        "low": "Rotate your torso slightly to the right.",
        "high": "Rotate your torso less — you're turned too far.",
    },
    "torso_tilt": {
        "low": "Level your hips — you're tilting to the left.",
        "high": "Level your hips — you're tilting to the right.",
    },
    "right_arm_elevation": {
        "low": "Raise your right arm slightly.",
        "high": "Lower your right arm slightly.",
    },
    "left_arm_elevation": {
        "low": "Raise your left arm slightly.",
        "high": "Lower your left arm slightly.",
    },
    "arm_symmetry": {
        "low": "Balance your arm positions — one arm is higher than the other.",
        "high": "Balance your arm positions — one arm is higher than the other.",
    },
    "knee_symmetry": {
        "low": "Adjust your knee bend — your legs should be asymmetric for this pose.",
        "high": "Adjust your knee bend — your legs should be asymmetric for this pose.",
    },
    "spine_straightness": {
        "low": "Straighten your spine.",
        "high": "Straighten your spine.",
    },
    "shoulder_alignment": {
        "low": "Level your shoulders — one shoulder is higher than the other.",
        "high": "Level your shoulders — one shoulder is higher than the other.",
    },
    "weight_distribution": {
        "low": "Shift more weight to your right leg.",
        "high": "Shift more weight to your left leg.",
    },
}


class FeedbackEngine:
    """
    Generates actionable, human-readable correction feedback from
    pose comparison results.
    """

    def __init__(self, max_feedback: int = 5, deviation_threshold: float = 0.5) -> None:
        self.max_feedback = max_feedback
        self.deviation_threshold = deviation_threshold

    def generate(self, comparison: PoseComparisonResult) -> List[str]:
        """
        Produce a prioritized list of correction messages.

        Parameters
        ----------
        comparison : PoseComparisonResult
            Output from PoseComparisonEngine.

        Returns
        -------
        list of str
            Human-readable feedback messages, most important first.
        """
        feedback: List[str] = []

        if comparison.pose_score >= 95.0:
            feedback.append("Excellent form! Hold this pose.")
            return feedback

        out_of_range = [m for m in comparison.mismatches if not m.in_range]
        out_of_range.sort(key=lambda m: abs(m.deviation) * m.weight, reverse=True)

        for mismatch in out_of_range[: self.max_feedback]:
            msg = self._format_mismatch(mismatch)
            if msg and msg not in feedback:
                feedback.append(msg)

        if not feedback and comparison.pose_score >= 80.0:
            feedback.append("Good form. Make minor adjustments for perfection.")

        if not feedback:
            feedback.append("Adjust your posture to match the target pose more closely.")

        return feedback

    def _format_mismatch(self, mismatch: ParameterMismatch) -> str:
        templates = FEEDBACK_TEMPLATES.get(mismatch.parameter)
        if not templates:
            return self._generic_feedback(mismatch)

        if abs(mismatch.deviation) < self.deviation_threshold:
            return ""

        if mismatch.deviation < 0:
            return templates["low"]
        return templates["high"]

    @staticmethod
    def _generic_feedback(mismatch: ParameterMismatch) -> str:
        direction = "increase" if mismatch.deviation < 0 else "decrease"
        label = mismatch.label or mismatch.parameter.replace("_", " ")
        return (
            f"Please {direction} your {label} "
            f"(current: {mismatch.current_value:.1f}, "
            f"target: {mismatch.target_min:.0f}–{mismatch.target_max:.0f})."
        )

    def generate_detailed(self, comparison: PoseComparisonResult) -> List[dict]:
        """Return structured feedback with severity levels."""
        messages = []
        for mismatch in comparison.mismatches:
            if mismatch.in_range:
                continue
            severity = "minor" if abs(mismatch.deviation) < 5 else "major"
            messages.append({
                "parameter": mismatch.parameter,
                "message": self._format_mismatch(mismatch),
                "severity": severity,
                "deviation": round(mismatch.deviation, 2),
                "current_value": round(mismatch.current_value, 2),
                "target_range": [mismatch.target_min, mismatch.target_max],
            })
        messages.sort(key=lambda m: abs(m["deviation"]), reverse=True)
        return messages[: self.max_feedback]
