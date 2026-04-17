"""LeftArmHolder — 每帧硬锁左臂 7 关节，覆盖 RMPflow 的弱 cspace 吸引。

来自 custom_pnp_v3, 原样保留。
"""
from __future__ import annotations

import numpy as np
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction


LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]


class LeftArmHolder:
    """
    RMPflow 14-DOF cspace 会对左臂输出弱 cspace_target_rmp 指令，
    不足以抵抗重力和右臂运动的耦合力，导致左臂 "乱飞"。

    LeftArmHolder 在 RMPflow apply_action 之后再 apply 一次，
    用硬位置目标把左臂 7 关节覆盖回指定姿态 (后写优先)。
    """

    def __init__(self, robot: SingleArticulation, hold_q: np.ndarray | None = None):
        dof_names = list(robot.dof_names)
        missing = [n for n in LEFT_ARM_JOINT_NAMES if n not in dof_names]
        if missing:
            raise RuntimeError(
                f"[LEFT_ARM] missing joints: {missing}\n"
                f"           dof_names = {dof_names}"
            )
        self._indices = np.array(
            [dof_names.index(n) for n in LEFT_ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        if hold_q is None:
            current_q = robot.get_joint_positions()
            hold_q = current_q[self._indices]
        self._hold_q = np.asarray(hold_q, dtype=np.float64).copy()
        print(f"[LEFT_ARM] hold dof indices = {self._indices.tolist()}")
        print(f"[LEFT_ARM] hold_q = {self._hold_q.round(4).tolist()}")

    def step(self) -> ArticulationAction:
        return ArticulationAction(
            joint_positions=self._hold_q.copy(),
            joint_indices=self._indices.copy(),
        )
