"""数学辅助函数 — S-curve 插值、四元数旋转等。

合并自 benchmark_v2 的 _mix_sin / _combine_convex_3d
与 custom_pnp_v3 main.py 的 _quat_rotate。
"""
from __future__ import annotations

import numpy as np


def mix_sin(t: float) -> float:
    """S 型缓动曲线 (正弦), 实现平滑加减速。t ∈ [0, 1] → alpha ∈ [0, 1]。"""
    return 0.5 * (1.0 - np.cos(t * np.pi))


def combine_convex_3d(p1: np.ndarray, p2: np.ndarray, alpha: float) -> np.ndarray:
    """3D 向量的线性插值: (1 - alpha) * p1 + alpha * p2。"""
    return (1.0 - alpha) * p1 + alpha * p2


def quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用四元数旋转向量 (wxyz 格式)。"""
    w, x, y, z = q_wxyz
    t = 2.0 * np.cross([x, y, z], v)
    return v + w * t + np.cross([x, y, z], t)
