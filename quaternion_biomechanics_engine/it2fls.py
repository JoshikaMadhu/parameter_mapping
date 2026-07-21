"""
Interval Type-2 Fuzzy Logic System (IT2FLS) for yoga pose scoring.

Replaces threshold-based scoring with Gaussian interval type-2 membership
functions, Karnik-Mendel type reduction, and pose-specific rule bases
derived automatically from pose template ParameterRange definitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .feedback_engine import FEEDBACK_TEMPLATES
from .pose_templates import ParameterRange, PoseTemplate, get_pose

# ---------------------------------------------------------------------------
# Interval Type-2 Gaussian Membership Functions
# ---------------------------------------------------------------------------

@dataclass
class GaussianIT2MF:
    """Gaussian interval type-2 membership function (upper + lower MFs)."""

    center: float
    sigma_upper: float
    sigma_lower: float

    def evaluate(self, x: float) -> Tuple[float, float]:
        """Return (lower_mu, upper_mu) for input *x*."""
        upper = math.exp(-0.5 * ((x - self.center) / max(self.sigma_upper, 1e-9)) ** 2)
        lower = math.exp(-0.5 * ((x - self.center) / max(self.sigma_lower, 1e-9)) ** 2)
        return (min(lower, upper), upper)


@dataclass
class LinguisticVariable:
    """Three-term linguistic variable (LOW / MEDIUM / HIGH)."""

    name: str
    low: GaussianIT2MF
    medium: GaussianIT2MF
    high: GaussianIT2MF

    def memberships(self, x: float) -> Dict[str, Tuple[float, float]]:
        return {
            "LOW": self.low.evaluate(x),
            "MEDIUM": self.medium.evaluate(x),
            "HIGH": self.high.evaluate(x),
        }


def build_linguistic_variable(
    param_range: ParameterRange,
    uncertainty: float = 0.25,
) -> LinguisticVariable:
    """
    Derive LOW / MEDIUM / HIGH IT2 Gaussians from a ParameterRange.

    LOW is centred at min_value, HIGH at max_value, MEDIUM at the midpoint.
    Sigma is proportional to half the range width so boundary values classify
    correctly (e.g. 174° in a 170–180° range scores HIGH, not MEDIUM).
    """
    lo = param_range.min_value
    hi = param_range.max_value
    mid = (lo + hi) / 2.0
    half_width = max((hi - lo) / 2.0, 1e-6)

    base_sigma = max(half_width / 1.5, 1.0)
    sigma_upper = base_sigma * (1.0 + uncertainty)
    sigma_lower = base_sigma * (1.0 - uncertainty)

    return LinguisticVariable(
        name=param_range.label or "",
        low=GaussianIT2MF(lo, sigma_upper, sigma_lower),
        medium=GaussianIT2MF(mid, sigma_upper, sigma_lower),
        high=GaussianIT2MF(hi, sigma_upper, sigma_lower),
    )


# ---------------------------------------------------------------------------
# Rule base
# ---------------------------------------------------------------------------

ALIGNMENT_PARAMS = frozenset({
    "right_elbow", "left_elbow",
    "right_knee", "left_knee",
    "spine_bend",
    "right_arm_elevation", "left_arm_elevation",
    "torso_rotation",
})

STABILITY_PARAMS = frozenset({
    "spine_straightness",
    "torso_tilt",
    "torso_rotation",
    "weight_distribution",
})

BALANCE_PARAMS = frozenset({
    "arm_symmetry",
    "knee_symmetry",
    "shoulder_alignment",
    "weight_distribution",
})

# Poses where left/right symmetry is expected to differ — do not penalise it.
ASYMMETRIC_POSES = frozenset({"warrior_pose", "ardha_kati_chakrasana"})

# Consequent intervals for output linguistic terms (score out of 100).
CONSEQUENT_GOOD: Tuple[float, float] = (80.0, 100.0)
CONSEQUENT_FAIR: Tuple[float, float] = (50.0, 70.0)
CONSEQUENT_POOR: Tuple[float, float] = (10.0, 40.0)

OVERALL_WEIGHTS = {"alignment": 0.60, "stability": 0.20, "balance": 0.20}


@dataclass
class FuzzyRule:
    """Single IF-THEN rule with interval consequent."""

    param: str
    antecedent: str  # LOW | MEDIUM | HIGH
    consequent: Tuple[float, float]
    weight: float
    fis_type: str  # alignment | stability | balance


def _build_rules_for_pose(template: PoseTemplate) -> Dict[str, List[FuzzyRule]]:
    """Build alignment, stability, and balance rule sets for one pose."""
    alignment_rules: List[FuzzyRule] = []
    stability_rules: List[FuzzyRule] = []
    balance_rules: List[FuzzyRule] = []

    skip_balance = set()
    if template.name in ASYMMETRIC_POSES:
        skip_balance = {"arm_symmetry", "knee_symmetry", "shoulder_alignment"}

    for param, pr in template.ranges.items():
        w = pr.weight

        if param in ALIGNMENT_PARAMS:
            alignment_rules.extend([
                FuzzyRule(param, "MEDIUM", CONSEQUENT_GOOD, w, "alignment"),
                FuzzyRule(param, "LOW", CONSEQUENT_POOR, w, "alignment"),
                FuzzyRule(param, "HIGH", CONSEQUENT_POOR, w, "alignment"),
            ])
        if param in STABILITY_PARAMS:
            stability_rules.extend([
                FuzzyRule(param, "MEDIUM", CONSEQUENT_GOOD, w, "stability"),
                FuzzyRule(param, "LOW", CONSEQUENT_FAIR, w * 0.7, "stability"),
                FuzzyRule(param, "HIGH", CONSEQUENT_FAIR, w * 0.7, "stability"),
            ])
        if param in BALANCE_PARAMS and param not in skip_balance:
            balance_rules.extend([
                FuzzyRule(param, "MEDIUM", CONSEQUENT_GOOD, w, "balance"),
                FuzzyRule(param, "LOW", CONSEQUENT_POOR, w, "balance"),
                FuzzyRule(param, "HIGH", CONSEQUENT_POOR, w, "balance"),
            ])

    return {
        "alignment": alignment_rules,
        "stability": stability_rules,
        "balance": balance_rules,
    }


# ---------------------------------------------------------------------------
# Karnik-Mendel type reduction
# ---------------------------------------------------------------------------

def _km_algorithm(
    y: Sequence[float],
    w_lower: Sequence[float],
    w_upper: Sequence[float],
) -> Tuple[float, float]:
    """
    Karnik-Mendel algorithm for type reduction.

    Returns the reduced interval [y_left, y_right].
    """
    n = len(y)
    if n == 0:
        return (0.0, 0.0)

    y_arr = list(y)
    wl = list(w_lower)
    wu = list(w_upper)

    # --- y_left (lower bound of the centroid interval) ---
    indices = sorted(range(n), key=lambda i: y_arr[i])
    y_sorted = [y_arr[i] for i in indices]
    wl_sorted = [wl[i] for i in indices]
    wu_sorted = [wu[i] for i in indices]

    y_left = _km_left(y_sorted, wl_sorted, wu_sorted)

    # --- y_right (upper bound) ---
    indices_desc = sorted(range(n), key=lambda i: y_arr[i], reverse=True)
    y_desc = [y_arr[i] for i in indices_desc]
    wl_desc = [wl[i] for i in indices_desc]
    wu_desc = [wu[i] for i in indices_desc]

    y_right = _km_right(y_desc, wl_desc, wu_desc)

    return (min(y_left, y_right), max(y_left, y_right))


def _km_left(y: List[float], wl: List[float], wu: List[float]) -> float:
    n = len(y)
    w_total = sum(wu)
    if w_total < 1e-12:
        return y[0] if y else 0.0

    k = 0
    for k in range(n - 1):
        num = sum(wl[i] * y[i] for i in range(k + 1)) + sum(wu[i] * y[i] for i in range(k + 1, n))
        den = sum(wl[i] for i in range(k + 1)) + sum(wu[i] for i in range(k + 1, n))
        if den < 1e-12:
            continue
        y_prime = num / den
        if y[k] <= y_prime <= y[k + 1]:
            return y_prime

    num = sum(wl[i] * y[i] for i in range(n))
    den = sum(wl[i] for i in range(n))
    return num / den if den > 1e-12 else y[-1]


def _km_right(y: List[float], wl: List[float], wu: List[float]) -> float:
    n = len(y)
    w_total = sum(wl)
    if w_total < 1e-12:
        return y[0] if y else 0.0

    for k in range(n - 1):
        num = sum(wu[i] * y[i] for i in range(k + 1)) + sum(wl[i] * y[i] for i in range(k + 1, n))
        den = sum(wu[i] for i in range(k + 1)) + sum(wl[i] for i in range(k + 1, n))
        if den < 1e-12:
            continue
        y_prime = num / den
        if y[k] >= y_prime >= y[k + 1]:
            return y_prime

    num = sum(wu[i] * y[i] for i in range(n))
    den = sum(wu[i] for i in range(n))
    return num / den if den > 1e-12 else y[-1]


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------

def _firing_strength(
    value: float,
    antecedent: str,
    param_range: ParameterRange,
    linguistic_var: LinguisticVariable,
) -> Tuple[float, float]:
    """
    Compute IT2 firing strength for the dominant antecedent.

    In-range values use the MEDIUM membership grade.  Out-of-range values
    use the LOW/HIGH grade boosted by normalized_error so that values far
    outside the template range produce strong POOR consequent activation
    even when they are distant from the Gaussian centre at min/max.
    """
    mu_lower, mu_upper = linguistic_var.memberships(value)[antecedent]

    if antecedent != "MEDIUM":
        norm_err = min(param_range.normalized_error(value), 3.0) / 3.0
        mu_upper = max(mu_upper, norm_err)
        mu_lower = max(mu_lower, norm_err * (1.0 - 0.25))

    return (mu_lower, mu_upper)


def _dominant_antecedent(value: float, param_range: ParameterRange) -> str:
    """Pick the single antecedent that applies to *value* relative to the template range."""
    if value < param_range.min_value:
        return "LOW"
    if value > param_range.max_value:
        return "HIGH"
    return "MEDIUM"


def _infer_fis(
    rules: List[FuzzyRule],
    features: Dict[str, float],
    linguistic_vars: Dict[str, LinguisticVariable],
    param_ranges: Dict[str, ParameterRange],
) -> Tuple[float, Tuple[float, float]]:
    """
    Evaluate one FIS and return (defuzzified_score, km_interval).

    Each parameter activates only its dominant antecedent (LOW if below range,
    MEDIUM if in range, HIGH if above) so in-range values are not penalised by
    the POOR consequents of the non-dominant terms.
    """
    if not rules:
        return (50.0, (50.0, 50.0))

    rules_by_param: Dict[str, List[FuzzyRule]] = {}
    for rule in rules:
        rules_by_param.setdefault(rule.param, []).append(rule)

    y_vals: List[float] = []
    w_lower: List[float] = []
    w_upper: List[float] = []

    for param, param_rules in rules_by_param.items():
        if param not in features or param not in linguistic_vars:
            continue

        value = features[param]
        pr = param_ranges[param]
        antecedent = _dominant_antecedent(value, pr)
        lv = linguistic_vars[param]
        mu_lower, mu_upper = _firing_strength(value, antecedent, pr, lv)

        if mu_upper < 1e-9:
            continue

        rule = next(r for r in param_rules if r.antecedent == antecedent)
        y_center = (rule.consequent[0] + rule.consequent[1]) / 2.0
        y_vals.append(y_center)
        w_lower.append(mu_lower * rule.weight)
        w_upper.append(mu_upper * rule.weight)

    if not y_vals:
        return (50.0, (50.0, 50.0))

    interval = _km_algorithm(y_vals, w_lower, w_upper)
    defuzzified = (interval[0] + interval[1]) / 2.0
    defuzzified = max(0.0, min(100.0, defuzzified))
    interval = (max(0.0, interval[0]), min(100.0, interval[1]))
    return (defuzzified, interval)


# ---------------------------------------------------------------------------
# Feedback generation
# ---------------------------------------------------------------------------

def _generate_feedback(
    features: Dict[str, float],
    template: PoseTemplate,
    alignment_score: float,
    max_feedback: int = 5,
) -> List[str]:
    """Map out-of-range features to corrective feedback strings."""
    if alignment_score >= 95.0:
        return ["Excellent form! Hold this pose."]

    issues: List[Tuple[float, str]] = []

    for param, pr in template.ranges.items():
        if param not in features:
            continue
        value = features[param]
        if pr.contains(value):
            continue

        deviation = pr.deviation(value)
        templates = FEEDBACK_TEMPLATES.get(param)
        if templates:
            msg = templates["low"] if deviation < 0 else templates["high"]
        else:
            label = pr.label or param.replace("_", " ")
            direction = "increase" if deviation < 0 else "decrease"
            msg = f"Please {direction} your {label}."

        issues.append((abs(deviation) * pr.weight, msg))

    issues.sort(key=lambda x: x[0], reverse=True)
    feedback = []
    seen = set()
    for _, msg in issues[:max_feedback]:
        if msg not in seen:
            feedback.append(msg)
            seen.add(msg)

    if not feedback and alignment_score >= 80.0:
        feedback.append("Good form. Make minor adjustments for perfection.")
    if not feedback:
        feedback.append("Adjust your posture to match the target pose more closely.")

    return feedback


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class IT2FLSResult:
    alignment_score: float
    stability_score: float
    balance_score: float
    overall_score: float
    alignment_interval: Tuple[float, float]
    feedback: List[str] = field(default_factory=list)


class IT2FLS:
    """
    Interval Type-2 Fuzzy Logic System for yoga pose evaluation.

    Parameters
    ----------
    uncertainty : float
        Controls the width of the footprint of uncertainty (FOU) around
        each Gaussian membership function.  Default 0.25.
    """

    def __init__(self, uncertainty: float = 0.25) -> None:
        self.uncertainty = uncertainty
        self._linguistic_cache: Dict[str, Dict[str, LinguisticVariable]] = {}
        self._rule_cache: Dict[str, Dict[str, List[FuzzyRule]]] = {}

    def _get_linguistic_vars(self, template: PoseTemplate) -> Dict[str, LinguisticVariable]:
        if template.name not in self._linguistic_cache:
            self._linguistic_cache[template.name] = {
                param: build_linguistic_variable(pr, self.uncertainty)
                for param, pr in template.ranges.items()
            }
        return self._linguistic_cache[template.name]

    def _get_rules(self, template: PoseTemplate) -> Dict[str, List[FuzzyRule]]:
        if template.name not in self._rule_cache:
            self._rule_cache[template.name] = _build_rules_for_pose(template)
        return self._rule_cache[template.name]

    def evaluate(self, features: dict, pose_name: str) -> IT2FLSResult:
        """
        Score a pose from a flat feature dictionary.

        Parameters
        ----------
        features : dict
            Merged joint_angles and pose_parameters.
        pose_name : str
            Registry key for the target pose (e.g. ``"tadasana"``).

        Returns
        -------
        IT2FLSResult
        """
        template = get_pose(pose_name)
        lv = self._get_linguistic_vars(template)
        rules = self._get_rules(template)

        param_ranges = template.ranges
        align_score, align_interval = _infer_fis(
            rules["alignment"], features, lv, param_ranges,
        )
        stab_score, _ = _infer_fis(rules["stability"], features, lv, param_ranges)
        bal_score, _ = _infer_fis(rules["balance"], features, lv, param_ranges)

        overall = (
            OVERALL_WEIGHTS["alignment"] * align_score
            + OVERALL_WEIGHTS["stability"] * stab_score
            + OVERALL_WEIGHTS["balance"] * bal_score
        )
        overall = max(0.0, min(100.0, overall))

        feedback = _generate_feedback(features, template, align_score)

        return IT2FLSResult(
            alignment_score=round(align_score, 2),
            stability_score=round(stab_score, 2),
            balance_score=round(bal_score, 2),
            overall_score=round(overall, 2),
            alignment_interval=(round(align_interval[0], 2), round(align_interval[1], 2)),
            feedback=feedback,
        )
