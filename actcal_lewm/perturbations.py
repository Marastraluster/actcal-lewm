"""Experimenter-side test-time shift operators (never exposed to the policy)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PerturbationSpec:
    """Immutable per-episode test-time intervention specification."""

    name: str
    onset_step: int
    matrix: np.ndarray  # (d, d) applied as clip(matrix @ u + bias, -1, 1)
    bias: np.ndarray    # (d,)
    brightness_scale: float = 1.0
    rgb_offset: Optional[Sequence[float]] = None


def make_domain_shift_matrix(
    domain: str,
    condition: str,
    *,
    angle_rad: float = 0.0,
    rot_sign: int = 1,
    step2c_rotation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the exact (M, b) shift parameters reported in Section IV and Table VI."""
    dom = domain.lower()
    cond = condition.lower()

    if dom in ("pusht", "two_room", "tworoom", "reacher"):
        if cond == "clean":
            return np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
        if cond in ("gain", "visual_gain"):
            gain = 0.65 if dom == "pusht" else 0.55
            bias = 0.08 * np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=np.float64)
            return gain * np.eye(2, dtype=np.float64), bias
        if cond == "rotation":
            deg = 30.0 if (dom == "pusht" and step2c_rotation) else 45.0
            gain = 0.80 if (dom == "pusht" and step2c_rotation) else 0.75
            theta = math.radians(deg * (1 if step2c_rotation else rot_sign))
            c, s = math.cos(theta), math.sin(theta)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            return gain * rot, np.zeros(2, dtype=np.float64)
        raise ValueError(f"Unsupported 2D condition: {condition}")

    if dom == "cube":
        if cond == "clean":
            return np.eye(5, dtype=np.float64), np.zeros(5, dtype=np.float64)
        if cond in ("gain", "visual_gain"):
            mat = np.diag([0.55, 0.55, 0.55, 0.55, 1.0]).astype(np.float64)
            bias = np.array([
                0.18 * math.cos(angle_rad),
                0.18 * math.sin(angle_rad),
                -0.10,
                0.0,
                0.0,
            ], dtype=np.float64)
            return mat, bias
        if cond == "rotation":
            theta = math.radians(45.0 * rot_sign)
            c, s = math.cos(theta), math.sin(theta)
            mat = np.eye(5, dtype=np.float64)
            mat[:2, :2] = 0.75 * np.array([[c, -s], [s, c]], dtype=np.float64)
            return mat, np.zeros(5, dtype=np.float64)
        raise ValueError(f"Unsupported 5D Cube condition: {condition}")

    raise ValueError(f"Unknown domain: {domain}")


def apply_action_shift(command: np.ndarray, step: int, spec: PerturbationSpec) -> np.ndarray:
    """Apply persistent actuator distortion at step >= onset_step, saturating to [-1, 1]."""
    u = np.asarray(command, dtype=np.float64)
    if step < spec.onset_step:
        return u.copy()
    return np.clip(spec.matrix @ u + spec.bias, -1.0, 1.0)


def apply_visual_shift(rgb_uint8: np.ndarray, step: int, spec: PerturbationSpec) -> np.ndarray:
    """Apply persistent camera brightness scale or RGB offset at step >= onset_step."""
    if step < spec.onset_step:
        return rgb_uint8
    img = rgb_uint8.astype(np.float32)
    if spec.brightness_scale != 1.0:
        img = img * float(spec.brightness_scale)
    if spec.rgb_offset is not None:
        img = img + np.asarray(spec.rgb_offset, dtype=np.float32).reshape(1, 1, 3)
    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)
