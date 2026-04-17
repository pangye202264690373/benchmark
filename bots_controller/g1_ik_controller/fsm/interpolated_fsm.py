"""InterpolatedFSM — 10 相位时间驱动 S-curve 插值状态机。

重写自 benchmark_v2/g1_pick_and_place_controller.py:
  - 解耦 cspace_controller: 不再内部调用 IK, 只输出 target_pos / target_orient
  - 继承 BaseFSM 抽象接口, 与 AxisLockedFSM 对主循环完全透明

坐标系假设: X 左右, Y 深度 (指向货架), Z 高度。

相位:
  0 PRE_ALIGN : 移动到目标正前方 (Y 留安全距离)
  1 INSERT    : 沿 Y 轴平滑伸入, 套住目标
  2 WAIT_1    : 等待物理稳定
  3 GRASP     : 闭合夹爪
  4 LIFT      : Z 轴微抬
  5 EXTRACT   : 沿 Y 轴向后撤出
  6 TO_BASKET : 平滑移动到篮子 XY, Z 保持安全高度
  7 DESCEND   : 沿 Z 轴垂直下降放入
  8 RELEASE   : 张开夹爪
  9 WAIT_2    : 等待物理稳定
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .base_fsm import BaseFSM
from robot.hand_ctrl import InspireHandController
from utils.math_helpers import mix_sin, combine_convex_3d


class InterpolatedFSM(BaseFSM):

    PHASES = [
        "PRE_ALIGN", "INSERT", "WAIT_1", "GRASP", "LIFT",
        "EXTRACT", "TO_BASKET", "DESCEND", "RELEASE", "WAIT_2",
    ]

    def __init__(
        self,
        picking_pos: np.ndarray,
        placing_pos: np.ndarray,
        hand_ctrl: InspireHandController,
        end_effector_orientation: Optional[np.ndarray] = None,
        *,
        approach_distance: float = 0.2,
        lift_height: float = 0.05,
        basket_safe_height: float = 0.4,
        events_dt: Optional[list[float]] = None,
    ):
        self._picking_pos = np.asarray(picking_pos, dtype=np.float64).copy()
        self._placing_pos = np.asarray(placing_pos, dtype=np.float64).copy()
        self._hand = hand_ctrl
        self._ee_orient = (
            np.asarray(end_effector_orientation, dtype=np.float64).copy()
            if end_effector_orientation is not None else None
        )

        self._approach = approach_distance
        self._lift = lift_height
        self._safe = basket_safe_height

        self._events_dt = list(events_dt) if events_dt is not None else [
            0.008, 0.008, 0.05, 0.04, 0.01, 0.015, 0.015, 0.015, 0.04, 0.05,
        ]

        self._event = 0
        self._t = 0.0
        self._announced_done = False

        # 预计算关键位姿
        self._recompute_keypoints()

        # 初始 target
        self._target_pos = self._p_pre_grasp.copy()
        self._hand.open()

    def _recompute_keypoints(self):
        pick = self._picking_pos
        place = self._placing_pos
        appr = self._approach
        lift = self._lift
        safe = self._safe

        self._p_pre_grasp = np.array([pick[0], pick[1] - appr, pick[2]])
        self._p_grasp     = pick.copy()
        self._p_lift      = np.array([pick[0], pick[1], pick[2] + lift])
        self._p_extract   = np.array([pick[0], pick[1] - appr, pick[2] + lift])
        self._p_hover     = np.array([place[0], place[1], place[2] + safe])
        self._p_drop      = place.copy()

    # ── BaseFSM 接口 ────────────────────────────────────────────────────────

    @property
    def target_pos(self) -> np.ndarray:
        return self._target_pos

    @property
    def target_orient(self) -> Optional[np.ndarray]:
        return self._ee_orient

    @property
    def phase_name(self) -> str:
        if self._event >= len(self.PHASES):
            return "DONE"
        return self.PHASES[self._event]

    @property
    def done(self) -> bool:
        return self._event >= len(self._events_dt)

    def update(self, ee_pos: np.ndarray):
        if self.done:
            if not self._announced_done:
                print("[FSM] ========== PICK-AND-PLACE DONE ==========")
                self._announced_done = True
            return

        event = self._event
        alpha = mix_sin(max(0.0, self._t))

        # 根据当前 event 计算 target_pos 并处理手部动作
        if event == 0:  # PRE_ALIGN
            self._target_pos = self._p_pre_grasp.copy()
        elif event == 1:  # INSERT
            self._target_pos = combine_convex_3d(self._p_pre_grasp, self._p_grasp, alpha)
        elif event == 2:  # WAIT_1
            self._target_pos = self._p_grasp.copy()
        elif event == 3:  # GRASP
            self._target_pos = self._p_grasp.copy()
            if self._t == 0.0:
                self._hand.close()
        elif event == 4:  # LIFT
            self._target_pos = combine_convex_3d(self._p_grasp, self._p_lift, alpha)
        elif event == 5:  # EXTRACT
            self._target_pos = combine_convex_3d(self._p_lift, self._p_extract, alpha)
        elif event == 6:  # TO_BASKET
            self._target_pos = combine_convex_3d(self._p_extract, self._p_hover, alpha)
        elif event == 7:  # DESCEND
            self._target_pos = combine_convex_3d(self._p_hover, self._p_drop, alpha)
        elif event == 8:  # RELEASE
            self._target_pos = self._p_drop.copy()
            if self._t == 0.0:
                self._hand.open()
        elif event == 9:  # WAIT_2
            self._target_pos = self._p_drop.copy()

        # 推进时间
        self._t += self._events_dt[event]
        if self._t >= 1.0:
            old_phase = self.phase_name
            self._event += 1
            self._t = 0.0
            new_phase = self.phase_name
            print(f"[FSM] -> phase {self._event} {new_phase} (from {old_phase})")

    def reset(self) -> None:
        self._event = 0
        self._t = 0.0
        self._announced_done = False
        self._recompute_keypoints()
        self._target_pos = self._p_pre_grasp.copy()
        self._hand.open()
