"""Tests for the Quaternion Biomechanics Engine."""

import numpy as np
import pytest

from quaternion_biomechanics_engine import (
    QuaternionBiomechanicsEngine,
    conjugate,
    from_euler,
    get_pose,
    inverse,
    multiply,
    normalize,
    relative_quaternion,
    rotation_angle,
    to_euler,
    to_rotation_matrix,
    twist_angle,
)
from quaternion_biomechanics_engine.calibration import CalibrationManager
from quaternion_biomechanics_engine.feedback_engine import FeedbackEngine
from quaternion_biomechanics_engine.joint_angles import JointAngleExtractor
from quaternion_biomechanics_engine.pose_comparison import PoseComparisonEngine
from quaternion_biomechanics_engine.pose_parameters import PoseParameterExtractor
from quaternion_biomechanics_engine.relative_orientation import RelativeOrientationComputer
from quaternion_biomechanics_engine.sensor_mapping import BodySegmentName, SensorMapper


IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def make_identity_frame() -> dict:
    return {f"S{i}": IDENTITY.tolist() for i in range(1, 11)}


def make_frame_from_eulers(eulers: dict) -> dict:
    """eulers: segment_name -> [roll, pitch, yaw] in degrees."""
    mapper = SensorMapper()
    frame = {}
    for segment_name, euler in eulers.items():
        sensor_id = mapper.get_sensor_for_segment(BodySegmentName(segment_name))
        q = from_euler(euler, degrees=True)
        frame[sensor_id] = q.tolist()
    return frame


class TestQuaternionUtils:
    def test_normalize(self):
        q = normalize(np.array([2.0, 0.0, 0.0, 0.0]))
        assert np.allclose(q, IDENTITY)

    def test_multiply_identity(self):
        q = from_euler([30, 0, 0], degrees=True)
        result = multiply(IDENTITY, q)
        assert np.allclose(result, q, atol=1e-10)

    def test_inverse(self):
        q = from_euler([45, 30, 15], degrees=True)
        product = multiply(q, inverse(q))
        assert np.allclose(product, IDENTITY, atol=1e-10)

    def test_conjugate_unit_is_inverse(self):
        q = normalize(from_euler([10, 20, 30], degrees=True))
        assert np.allclose(conjugate(q), inverse(q), atol=1e-10)

    def test_relative_quaternion(self):
        q_a = from_euler([0, 0, 0], degrees=True)
        q_b = from_euler([0, 90, 0], degrees=True)
        rel = relative_quaternion(q_a, q_b)
        angle = rotation_angle(rel)
        assert abs(angle - 90.0) < 1.0

    def test_rotation_matrix_shape(self):
        mat = to_rotation_matrix(from_euler([30, 45, 60], degrees=True))
        assert mat.shape == (3, 3)
        assert np.allclose(mat @ mat.T, np.eye(3), atol=1e-10)

    def test_euler_roundtrip(self):
        original = [30.0, 45.0, 60.0]
        q = from_euler(original, degrees=True)
        recovered = to_euler(q, degrees=True)
        assert np.allclose(original, recovered, atol=1e-10)

    def test_twist_angle(self):
        q = from_euler([0, 90, 0], degrees=True)
        axis = np.array([0.0, 1.0, 0.0])
        angle = twist_angle(q, axis)
        assert abs(angle - 90.0) < 2.0


class TestSensorMapping:
    def test_all_sensors_mapped(self):
        mapper = SensorMapper()
        assert len(mapper.sensor_ids) == 10
        assert len(mapper.segment_names) == 10

    def test_map_frame(self):
        mapper = SensorMapper()
        frame = make_identity_frame()
        segments = mapper.map_frame(frame)
        assert len(segments) == 10
        assert BodySegmentName.RIGHT_UPPER_ARM in segments

    def test_validate_frame_missing(self):
        mapper = SensorMapper()
        incomplete = {"S1": IDENTITY.tolist()}
        missing = mapper.validate_frame(incomplete)
        assert len(missing) == 9


class TestCalibration:
    def test_calibration_and_apply(self):
        manager = CalibrationManager()
        frames = [make_identity_frame() for _ in range(10)]
        manager.calibrate_from_frames(frames)
        assert manager.is_calibrated

        live = make_identity_frame()
        corrected = manager.apply_frame(live)
        for q in corrected.values():
            assert np.allclose(q, IDENTITY, atol=1e-6)

    def test_calibration_offset(self):
        manager = CalibrationManager()
        offset_euler = [0, 10, 0]
        cal_frame = make_frame_from_eulers({
            "right_upper_arm": offset_euler,
            "right_forearm": offset_euler,
            "left_upper_arm": offset_euler,
            "left_forearm": offset_euler,
            "upper_spine": offset_euler,
            "lower_spine": offset_euler,
            "right_thigh": offset_euler,
            "left_thigh": offset_euler,
            "left_shin": offset_euler,
            "right_shin": offset_euler,
        })
        manager.calibrate_from_frames([cal_frame])

        # Same pose as calibration → corrected should be near identity
        corrected = manager.apply_frame(cal_frame)
        for q in corrected.values():
            angle = rotation_angle(q)
            assert angle < 1.0


class TestRelativeOrientation:
    def test_elbow_relative(self):
        computer = RelativeOrientationComputer()
        extractor = JointAngleExtractor()
        segments = {
            BodySegmentName.RIGHT_UPPER_ARM: from_euler([0, 0, 0], degrees=True),
            BodySegmentName.RIGHT_FOREARM: from_euler([0, 45, 0], degrees=True),
            BodySegmentName.LEFT_UPPER_ARM: IDENTITY,
            BodySegmentName.LEFT_FOREARM: IDENTITY,
            BodySegmentName.UPPER_SPINE: IDENTITY,
            BodySegmentName.LOWER_SPINE: IDENTITY,
            BodySegmentName.RIGHT_THIGH: IDENTITY,
            BodySegmentName.LEFT_THIGH: IDENTITY,
            BodySegmentName.RIGHT_SHIN: IDENTITY,
            BodySegmentName.LEFT_SHIN: IDENTITY,
        }
        relatives = computer.compute(segments)
        angles = extractor.extract(relatives)
        assert abs(angles.right_elbow - 135.0) < 5.0


class TestJointAngles:
    def test_spine_bend(self):
        computer = RelativeOrientationComputer()
        extractor = JointAngleExtractor()
        segments = {
            BodySegmentName.RIGHT_UPPER_ARM: IDENTITY,
            BodySegmentName.RIGHT_FOREARM: IDENTITY,
            BodySegmentName.LEFT_UPPER_ARM: IDENTITY,
            BodySegmentName.LEFT_FOREARM: IDENTITY,
            BodySegmentName.UPPER_SPINE: from_euler([0, 15, 0], degrees=True),
            BodySegmentName.LOWER_SPINE: IDENTITY,
            BodySegmentName.RIGHT_THIGH: IDENTITY,
            BodySegmentName.LEFT_THIGH: IDENTITY,
            BodySegmentName.RIGHT_SHIN: IDENTITY,
            BodySegmentName.LEFT_SHIN: IDENTITY,
        }
        relatives = computer.compute(segments)
        angles = extractor.extract(relatives)
        assert abs(angles.spine_bend) > 5.0


class TestPoseTemplates:
    def test_registry(self):
        assert "tadasana" in get_pose("tadasana").name
        assert "warrior_pose" in get_pose("warrior_pose").name

    def test_unknown_pose(self):
        with pytest.raises(KeyError):
            get_pose("unknown_pose")


class TestFullPipeline:
    def test_engine_end_to_end(self):
        engine = QuaternionBiomechanicsEngine()
        cal_frames = [make_identity_frame() for _ in range(30)]
        engine.calibrate(cal_frames)

        result = engine.analyze(make_identity_frame(), "tadasana")
        assert "joint_angles" in result
        assert "pose_parameters" in result
        assert "overall_score" in result
        assert "alignment_score" in result
        assert "feedback" in result
        assert isinstance(result["overall_score"], float)
        assert result["overall_score"] > 50.0

    def test_warrior_pose_feedback(self):
        engine = QuaternionBiomechanicsEngine()
        engine.calibrate([make_identity_frame() for _ in range(30)])

        warrior = make_frame_from_eulers({
            "right_upper_arm": [0, -160, 0],
            "right_forearm": [0, -160, 0],
            "left_upper_arm": [0, -160, 0],
            "left_forearm": [0, -160, 0],
            "upper_spine": [0, 0, 0],
            "lower_spine": [0, 0, 0],
            "right_thigh": [0, -10, 0],
            "left_thigh": [0, 45, 0],
            "left_shin": [0, -5, 0],
            "right_shin": [0, 10, 0],
        })
        result = engine.analyze(warrior, "warrior_pose")
        assert result["overall_score"] is not None
        assert len(result["feedback"]) > 0

    def test_comparison_engine(self):
        engine = QuaternionBiomechanicsEngine()
        engine.calibrate([make_identity_frame() for _ in range(30)])
        engine.process_frame(make_identity_frame())

        comparison = engine.compare_pose("tadasana")
        assert comparison.pose_score > 0
        assert len(comparison.mismatches) > 0

    def test_feedback_engine(self):
        engine = QuaternionBiomechanicsEngine()
        engine.calibrate([make_identity_frame() for _ in range(30)])
        result = engine.process_frame(make_identity_frame(), target_pose="warrior_pose")
        assert isinstance(result["feedback"], list)
