"""InspireHandController — 右手 7 指关节 open/close 位置控制。

来自 custom_pnp_v3, 修改为通过构造函数接收参数。
"""
from __future__ import annotations

import numpy as np
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction


class InspireHandController:
    """
    直接对右手 7 个手指关节下发位置目标。每帧返回一个 ArticulationAction，
    joint_indices 只包含手指下标，不会影响 RMPflow 驱动的臂关节。
    """

    def __init__(
        self,
        robot: SingleArticulation,
        joint_names: list[str],
        open_q: np.ndarray,
        closed_q: np.ndarray,
    ):
        dof_names = list(robot.dof_names)
        missing = [n for n in joint_names if n not in dof_names]
        if missing:
            raise RuntimeError(
                f"[HAND] missing joints in articulation: {missing}\n"
                f"       available dof_names = {dof_names}"
            )
        self._indices = np.array(
            [dof_names.index(n) for n in joint_names],
            dtype=np.int32,
        )
        self._open_q = np.asarray(open_q, dtype=np.float64).copy()
        self._closed_q = np.asarray(closed_q, dtype=np.float64).copy()
        self._target_q = self._open_q.copy()
        print(f"[HAND] right-hand dof indices = {self._indices.tolist()}")

    def open(self):
        self._target_q = self._open_q.copy()

    def close(self):
        self._target_q = self._closed_q.copy()

    def step(self) -> ArticulationAction:
        return ArticulationAction(
            joint_positions=self._target_q.copy(),
            joint_indices=self._indices.copy(),
        )
