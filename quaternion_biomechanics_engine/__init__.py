"""
Quaternion Biomechanics Engine — Yoga Pose Correction System

Converts body-segment quaternion orientations from calibrated IMU sensors
into biomechanical parameters for real-time yoga pose analysis and feedback.
"""

from .calibration import CalibrationManager, CalibrationState
from .engine import QuaternionBiomechanicsEngine
from .feedback_engine import FeedbackEngine
from .joint_angles import JointAngleExtractor, JointAngles
from .pose_comparison import PoseComparisonEngine, PoseComparisonResult
from .pose_parameters import PoseParameterExtractor, PoseParameters
from .it2fls import IT2FLS, IT2FLSResult
from .pose_templates import (
    POSE_REGISTRY,
    ARDHA_CHAKRASANA,
    ARDHA_KATI_CHAKRASANA,
    PADA_HASTASANA,
    TADASANA,
    VRIKSHASANA,
    WARRIOR_POSE,
    PoseTemplate,
    get_pose,
    list_poses,
)
from .quaternion_utils import (
    conjugate,
    from_euler,
    inverse,
    multiply,
    normalize,
    relative_quaternion,
    rotate_vector,
    rotation_angle,
    signed_twist_angle,
    slerp,
    to_euler,
    to_rotation_matrix,
    twist_angle,
)
from .relative_orientation import RelativeOrientationComputer, RelativeOrientations
from .sensor_mapping import (
    SENSOR_TO_SEGMENT,
    BodySegment,
    BodySegmentName,
    SensorMapper,
)

__version__ = "1.0.0"

__all__ = [
    "QuaternionBiomechanicsEngine",
    "CalibrationManager",
    "CalibrationState",
    "SensorMapper",
    "BodySegment",
    "BodySegmentName",
    "RelativeOrientationComputer",
    "RelativeOrientations",
    "JointAngleExtractor",
    "JointAngles",
    "PoseParameterExtractor",
    "PoseParameters",
    "PoseComparisonEngine",
    "PoseComparisonResult",
    "FeedbackEngine",
    "IT2FLS",
    "IT2FLSResult",
    "PoseTemplate",
    "TADASANA",
    "VRIKSHASANA",
    "WARRIOR_POSE",
    "PADA_HASTASANA",
    "ARDHA_CHAKRASANA",
    "ARDHA_KATI_CHAKRASANA",
    "POSE_REGISTRY",
    "get_pose",
    "list_poses",
    "normalize",
    "multiply",
    "inverse",
    "conjugate",
    "relative_quaternion",
    "to_rotation_matrix",
    "to_euler",
    "from_euler",
    "rotation_angle",
    "twist_angle",
    "signed_twist_angle",
    "rotate_vector",
    "slerp",
]
