"""Unit tests for the Interval Type-2 Fuzzy Logic System."""

import pytest

from quaternion_biomechanics_engine.it2fls import (
    IT2FLS,
    build_linguistic_variable,
    _km_algorithm,
)
from quaternion_biomechanics_engine.pose_templates import ParameterRange, get_pose


def _mid(pr: ParameterRange) -> float:
    return (pr.min_value + pr.max_value) / 2.0


def _good_features(pose_name: str) -> dict:
    """Build feature dict at template midpoints for a well-formed pose."""
    template = get_pose(pose_name)
    return {param: _mid(pr) for param, pr in template.ranges.items()}


def _bad_features(pose_name: str) -> dict:
    """Build feature dict deliberately outside template ranges."""
    features = _good_features(pose_name)
    template = get_pose(pose_name)

    if pose_name == "tadasana":
        features.update({
            "right_knee": 130.0,
            "left_knee": 130.0,
            "spine_bend": 35.0,
            "torso_tilt": 18.0,
            "arm_symmetry": 45.0,
        })
    elif pose_name == "vrikshasana":
        features.update({
            "left_knee": 178.0,
            "right_arm_elevation": 20.0,
            "left_arm_elevation": 20.0,
            "weight_distribution": 50.0,
        })
    elif pose_name == "warrior_pose":
        features.update({
            "left_knee": 170.0,
            "right_knee": 170.0,
            "right_arm_elevation": 30.0,
            "left_arm_elevation": 30.0,
        })
    elif pose_name == "pada_hastasana":
        features.update({
            "spine_bend": 5.0,
            "right_knee": 140.0,
            "left_knee": 140.0,
        })
    elif pose_name == "ardha_chakrasana":
        features.update({
            "spine_bend": 15.0,
            "right_arm_elevation": 20.0,
            "left_arm_elevation": 20.0,
        })
    elif pose_name == "ardha_kati_chakrasana":
        features.update({
            "torso_tilt": 2.0,
            "right_arm_elevation": 10.0,
            "left_arm_elevation": 10.0,
        })
    else:
        for param, pr in template.ranges.items():
            features[param] = pr.min_value - 20.0

    return features


POSES = [
    "tadasana",
    "vrikshasana",
    "warrior_pose",
    "pada_hastasana",
    "ardha_chakrasana",
    "ardha_kati_chakrasana",
]


class TestLinguisticVariables:
    def test_boundary_high_membership(self):
        """179° near the max of a 170–180° range should strongly activate HIGH."""
        pr = ParameterRange(170, 180, weight=1.0)
        lv = build_linguistic_variable(pr, uncertainty=0.25)
        mfs = lv.memberships(179.0)
        _, high_upper = mfs["HIGH"]
        _, med_upper = mfs["MEDIUM"]
        assert high_upper > med_upper

    def test_high_center_at_max_not_beyond(self):
        """HIGH MF centre must sit at max_value, not beyond the range ceiling."""
        pr = ParameterRange(170, 180, weight=1.0)
        lv = build_linguistic_variable(pr, uncertainty=0.25)
        assert lv.high.center == 180.0
        assert lv.low.center == 170.0
        # 174° is in-range; dominant antecedent is MEDIUM, and HIGH centre
        # at 180 (not 185) gives stronger HIGH activation near the ceiling.
        mfs_174 = lv.memberships(174.0)
        _, high_at_174 = mfs_174["HIGH"]
        assert high_at_174 > 0.1

    def test_boundary_low_membership(self):
        pr = ParameterRange(170, 180, weight=1.0)
        lv = build_linguistic_variable(pr, uncertainty=0.25)
        mfs = lv.memberships(171.0)
        low_lower, _ = mfs["LOW"]
        _, med_upper = mfs["MEDIUM"]
        assert low_lower > med_upper * 0.5


class TestKMAlgorithm:
    def test_ordered_interval(self):
        y = [30.0, 50.0, 70.0, 90.0]
        wl = [0.8, 0.6, 0.4, 0.2]
        wu = [1.0, 0.8, 0.6, 0.4]
        lo, hi = _km_algorithm(y, wl, wu)
        assert lo <= hi

    def test_empty_input(self):
        lo, hi = _km_algorithm([], [], [])
        assert lo == 0.0 and hi == 0.0


class TestIT2FLS:
    @pytest.fixture
    def fls(self):
        return IT2FLS(uncertainty=0.25)

    @pytest.mark.parametrize("pose_name", POSES)
    def test_good_scores_higher_than_bad(self, fls, pose_name):
        good = fls.evaluate(_good_features(pose_name), pose_name)
        bad = fls.evaluate(_bad_features(pose_name), pose_name)
        assert good.alignment_score > bad.alignment_score, (
            f"{pose_name}: good={good.alignment_score}, bad={bad.alignment_score}"
        )

    @pytest.mark.parametrize("pose_name", POSES)
    def test_scores_bounded(self, fls, pose_name):
        for features in (_good_features(pose_name), _bad_features(pose_name)):
            result = fls.evaluate(features, pose_name)
            for score in (
                result.alignment_score,
                result.stability_score,
                result.balance_score,
                result.overall_score,
            ):
                assert 0.0 <= score <= 100.0

    @pytest.mark.parametrize("pose_name", POSES)
    def test_km_interval_ordered(self, fls, pose_name):
        result = fls.evaluate(_good_features(pose_name), pose_name)
        lo, hi = result.alignment_interval
        assert lo <= hi

    @pytest.mark.parametrize("pose_name", POSES)
    def test_feedback_is_list(self, fls, pose_name):
        result = fls.evaluate(_bad_features(pose_name), pose_name)
        assert isinstance(result.feedback, list)
        assert len(result.feedback) > 0

    def test_overall_weights_alignment(self, fls):
        """Poor alignment should drag overall score below stability/balance."""
        good = fls.evaluate(_good_features("tadasana"), "tadasana")
        bad = fls.evaluate(_bad_features("tadasana"), "tadasana")
        assert good.overall_score > bad.overall_score

    def test_warrior_does_not_penalize_knee_asymmetry(self, fls):
        """Warrior I expects different front/back knee angles."""
        features = _good_features("warrior_pose")
        result = fls.evaluate(features, "warrior_pose")
        assert result.balance_score >= 50.0

    def test_side_bend_does_not_penalize_arm_asymmetry(self, fls):
        features = _good_features("ardha_kati_chakrasana")
        result = fls.evaluate(features, "ardha_kati_chakrasana")
        assert result.balance_score >= 50.0

    def test_unknown_pose_raises(self, fls):
        with pytest.raises(KeyError):
            fls.evaluate(_good_features("tadasana"), "nonexistent_pose")
