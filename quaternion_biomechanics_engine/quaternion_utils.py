"""
Quaternion mathematics utilities for biomechanical analysis.

Convention: all quaternions are stored as [qw, qx, qy, qz] (scalar-first / wxyz).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def normalize(q: np.ndarray) -> np.ndarray:
    """Return a unit quaternion. Falls back to identity if near-zero magnitude."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / norm


def multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Hamilton product q1 * q2.

    Applies rotation q2 first, then q1 (active rotation convention).
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def conjugate(q: np.ndarray) -> np.ndarray:
    """Return the conjugate (inverse for unit quaternions) of q."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def inverse(q: np.ndarray) -> np.ndarray:
    """Return the multiplicative inverse of q."""
    q = np.asarray(q, dtype=float)
    norm_sq = np.dot(q, q)
    if norm_sq < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return conjugate(q) / norm_sq


def relative_quaternion(q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
    """
    Compute orientation of q_to relative to q_from.

    Q_rel = inverse(q_from) * q_to
    """
    return normalize(multiply(inverse(q_from), q_to))


def to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert [qw, qx, qy, qz] to a 3x3 rotation matrix."""
    q = normalize(q)
    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])  # scipy uses xyzw
    return r.as_matrix()


def to_euler(q: np.ndarray, seq: str = "xyz", degrees: bool = True) -> np.ndarray:
    """Convert quaternion to Euler angles."""
    q = normalize(q)
    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    return r.as_euler(seq, degrees=degrees)


def from_euler(angles: np.ndarray, seq: str = "xyz", degrees: bool = True) -> np.ndarray:
    """Build a quaternion from Euler angles."""
    r = Rotation.from_euler(seq, angles, degrees=degrees)
    xyzw = r.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])


def rotation_angle(q: np.ndarray) -> float:
    """
    Extract the total rotation angle (degrees) encoded by a unit quaternion.

    theta = 2 * atan2(||v||, w)
    """
    q = normalize(q)
    w, v = q[0], q[1:4]
    v_norm = np.linalg.norm(v)
    return float(np.degrees(2.0 * np.arctan2(v_norm, abs(w))))


def twist_angle(q: np.ndarray, axis: np.ndarray) -> float:
    """
    Extract rotation angle (degrees) about a specified unit axis using
    swing-twist decomposition.

    This is the preferred method for hinge-joint flexion angles.
    """
    q = normalize(q)
    axis = np.asarray(axis, dtype=float)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        return 0.0
    axis = axis / axis_norm

    v = q[1:4]
    projection = np.dot(v, axis)
    twist = np.array([q[0], projection * axis[0], projection * axis[1], projection * axis[2]])
    twist = normalize(twist)

    twist_v_norm = np.linalg.norm(twist[1:4])
    angle = 2.0 * np.arctan2(twist_v_norm, twist[0])
    return float(np.degrees(angle))


def rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3D vector by quaternion q."""
    q = normalize(q)
    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    return r.apply(v)


def signed_twist_angle(q: np.ndarray, axis: np.ndarray) -> float:
    """
    Signed rotation angle (degrees) about axis using swing-twist decomposition.
    Sign follows the right-hand rule around the given axis.
    """
    q = normalize(q)
    axis = np.asarray(axis, dtype=float)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        return 0.0
    axis = axis / axis_norm

    v = q[1:4]
    projection = np.dot(v, axis)
    twist = np.array([q[0], projection * axis[0], projection * axis[1], projection * axis[2]])
    twist = normalize(twist)

    twist_v = twist[1:4]
    twist_v_norm = np.linalg.norm(twist_v)
    if twist_v_norm < 1e-12:
        return 0.0

    sign = np.sign(np.dot(twist_v, axis))
    angle = sign * 2.0 * np.arctan2(twist_v_norm, twist[0])
    return float(np.degrees(angle))


def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions."""
    q1 = normalize(q1)
    q2 = normalize(q2)
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return normalize(result)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    w1 = np.sin((1.0 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta
    return normalize(w1 * q1 + w2 * q2)
