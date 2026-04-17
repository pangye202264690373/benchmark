"""G1DualArmRmpFlow — 同一 14-DOF cspace, 双 EE, action merge。

来自 custom_pnp_v3, 修改为通过构造函数接收 Config 参数。

修复要点 (参考 stack_bowls/rmp_tracking.py):
  1. 合并 positions + velocities (不能只合并 positions)
  2. 不调用 update_world() (ArticulationMotionPolicy 内部已自动读取状态)
  3. 锁定腰关节 (waist) 防止被臂力拽歪
"""
from __future__ import annotations

import numpy as np
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot_motion.motion_generation import RmpFlow, ArticulationMotionPolicy

# ── 左右臂关节名 ─────────────────────────────────────────────────────────────
LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",   "left_elbow_joint",
    "left_wrist_roll_joint",     "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_joint",
    "right_wrist_roll_joint",     "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def _expand_action(action: ArticulationAction, num_dofs: int):
    """将 policy 输出展开到全 DOF 空间, 返回 (pos_full, vel_full), 未覆盖为 NaN。"""
    indices = getattr(action, "joint_indices", None)

    def _expand(values):
        if values is None:
            return None
        values = np.array(values, dtype=np.float64)
        if indices is not None:
            full = np.full(num_dofs, np.nan, dtype=np.float64)
            full[np.array(indices, dtype=np.int64)] = values
            return full
        if len(values) == num_dofs:
            return values.copy()
        full = np.full(num_dofs, np.nan, dtype=np.float64)
        full[:min(len(values), num_dofs)] = values[:num_dofs]
        return full

    return _expand(action.joint_positions), _expand(action.joint_velocities)


def _apply_arm_slice(target: np.ndarray, source, arm_indices: np.ndarray):
    """将 source 中 arm_indices 对应的有效值写入 target。"""
    if source is None:
        return
    valid = ~np.isnan(source[arm_indices])
    if np.any(valid):
        target[arm_indices[valid]] = source[arm_indices[valid]]


class G1DualArmRmpFlow:
    """双臂独立 RmpFlow: 同一 14-DOF cspace，两个 EE，action merge + 腰锁定。

    Args:
        robot: G1 SingleArticulation 实例。
        physics_dt: 物理时间步长。
        robot_desc: robot_description yaml 路径。
        urdf_path: URDF 路径。
        rmp_config: rmpflow_config yaml 路径。
        max_substep: RMPflow 最大子步长。
        waist_joints: {关节名: 锁定角度} 字典。
        dual_arm: True=双臂, False=仅右臂。
    """

    def __init__(
        self,
        robot: SingleArticulation,
        physics_dt: float,
        robot_desc: str,
        urdf_path: str,
        rmp_config: str,
        max_substep: float = 0.00334,
        waist_joints: dict | None = None,
        dual_arm: bool = True,
    ):
        self._robot = robot
        self._dual_arm = dual_arm
        dof_names = list(robot.dof_names)
        self._num_dofs = len(dof_names)
        self._left_dof_idx = np.array(
            [dof_names.index(n) for n in LEFT_ARM_JOINTS], dtype=np.int64)
        self._right_dof_idx = np.array(
            [dof_names.index(n) for n in RIGHT_ARM_JOINTS], dtype=np.int64)

        # 腰关节锁定
        if waist_joints:
            waist_names = list(waist_joints.keys())
            missing = [n for n in waist_names if n not in dof_names]
            if missing:
                print(f"[WARN] 腰关节未找到: {missing}, 跳过腰锁定")
                self._waist_idx = None
                self._waist_lock_q = None
            else:
                self._waist_idx = np.array(
                    [dof_names.index(n) for n in waist_names], dtype=np.int64)
                self._waist_lock_q = np.array(
                    list(waist_joints.values()), dtype=np.float64)
                print(f"[RMP] 腰关节已锁定: {waist_names} -> idx {self._waist_idx.tolist()}")
        else:
            self._waist_idx = None
            self._waist_lock_q = None

        # 右臂 RmpFlow
        self._rmp_right = RmpFlow(
            robot_description_path=robot_desc,
            urdf_path=urdf_path,
            rmpflow_config_path=rmp_config,
            end_effector_frame_name="right_hand_palm_link",
            maximum_substep_size=max_substep,
        )
        self._amp_right = ArticulationMotionPolicy(
            robot_articulation=robot,
            motion_policy=self._rmp_right,
            default_physics_dt=physics_dt,
        )

        # 左臂 RmpFlow (可选)
        if dual_arm:
            self._rmp_left = RmpFlow(
                robot_description_path=robot_desc,
                urdf_path=urdf_path,
                rmpflow_config_path=rmp_config,
                end_effector_frame_name="left_hand_palm_link",
                maximum_substep_size=max_substep,
            )
            self._amp_left = ArticulationMotionPolicy(
                robot_articulation=robot,
                motion_policy=self._rmp_left,
                default_physics_dt=physics_dt,
            )
        else:
            self._rmp_left = None
            self._amp_left = None

        self._sync_base()

    def _sync_base(self):
        pos, orient = self._robot.get_world_pose()
        p = np.asarray(pos, dtype=np.float64)
        o = np.asarray(orient, dtype=np.float64)
        self._rmp_right.set_robot_base_pose(robot_position=p, robot_orientation=o)
        if self._rmp_left is not None:
            self._rmp_left.set_robot_base_pose(robot_position=p, robot_orientation=o)

    def set_right_target(self, position, orientation=None):
        self._rmp_right.set_end_effector_target(
            target_position=np.asarray(position, dtype=np.float64),
            target_orientation=(
                np.asarray(orientation, dtype=np.float64)
                if orientation is not None else None
            ),
        )

    def set_left_target(self, position, orientation=None):
        if self._rmp_left is None:
            return
        self._rmp_left.set_end_effector_target(
            target_position=np.asarray(position, dtype=np.float64),
            target_orientation=(
                np.asarray(orientation, dtype=np.float64)
                if orientation is not None else None
            ),
        )

    def step(self) -> ArticulationAction:
        """返回合并后的 action (positions + velocities, 含腰锁定)。"""
        self._sync_base()

        # 不调用 update_world() — ArticulationMotionPolicy 内部已自动读取状态
        action_right = self._amp_right.get_next_articulation_action()

        # 展开到全 DOF 空间
        right_pos, right_vel = _expand_action(action_right, self._num_dofs)

        # 以当前关节角为底
        cur_q = self._robot.get_joint_positions()
        merged_pos = np.array(cur_q, dtype=np.float64) if cur_q is not None else np.zeros(self._num_dofs, dtype=np.float64)
        merged_vel = np.zeros(self._num_dofs, dtype=np.float64)

        # 合并左臂
        if self._amp_left is not None:
            action_left = self._amp_left.get_next_articulation_action()
            left_pos, left_vel = _expand_action(action_left, self._num_dofs)
            _apply_arm_slice(merged_pos, left_pos,  self._left_dof_idx)
            _apply_arm_slice(merged_vel, left_vel,  self._left_dof_idx)

        # 合并右臂
        _apply_arm_slice(merged_pos, right_pos, self._right_dof_idx)
        _apply_arm_slice(merged_vel, right_vel, self._right_dof_idx)

        # 锁定腰关节
        if self._waist_idx is not None:
            merged_pos[self._waist_idx] = self._waist_lock_q
            merged_vel[self._waist_idx] = 0.0

        return ArticulationAction(
            joint_positions=merged_pos,
            joint_velocities=merged_vel,
        )

    def reset(self):
        self._rmp_right.reset()
        if self._rmp_left is not None:
            self._rmp_left.reset()
        self._sync_base()
