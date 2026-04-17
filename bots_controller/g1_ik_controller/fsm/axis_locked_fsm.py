"""AxisLockedFSM — 11 相位显式 XYZ 状态机 (axis-locked trajectory)。

来自 custom_pnp_v3/fsm.py, 修改为:
  1. 继承 BaseFSM 抽象接口
  2. 通过构造函数参数接收 Config 值 (不直接 import Config)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .base_fsm import BaseFSM
from robot.hand_ctrl import InspireHandController


class AxisLockedFSM(BaseFSM):
    """
    每相位只沿指定轴修改 target 的某几个分量, 其余分量继承上一相位末的值。

    相位:
      0 TUCK       : YZ  → home + TUCK_OFFSET
      1 PREPARE    : Z   → picking.Z + offset
      2 ALIGN      : XZ  → picking.XZ, Y 退后
      3 REACH      : Y   → picking.Y
      4 BUFFER     : 等待 settle (手 open)
      5 GRASP      : 手 close, 等待 settle
      6 LIFT_Z     : Z   → Z1_SAFE
      7 RETRACT_Y  : Y   → Y1_SAFE
      8 HORIZONTAL : XY  → placing.XY
      9 RELEASE    : 手 open, 等待 settle
     10 DONE       : terminal
    """

    PHASES = [
        "TUCK", "PREPARE", "ALIGN", "REACH", "BUFFER", "GRASP",
        "LIFT_Z", "RETRACT_Y", "HORIZONTAL", "RELEASE", "DONE",
    ]

    def __init__(
        self,
        home_pos: np.ndarray,
        picking_pos: np.ndarray,
        placing_pos: np.ndarray,
        hand_ctrl: InspireHandController,
        affordance_orient: Optional[np.ndarray] = None,
        palm_forward=None,
        *,
        tuck_offset: np.ndarray,
        prepare_z_offset: float,
        align_y_retreat: float,
        y1_safe: float,
        z1_safe: float,
        dist_tol: float = 0.025,
        align_tol: float = 0.09,
        carry_tol: float = 0.06,
        lift_tol: float = 0.10,
        lift_y_retreat: float = 0.05,
        lift_z_extra: float = 0.03,
        retract_blend: float = 0.7,
        buffer_steps: int = 30,
        close_settle_steps: int = 30,
        open_settle_steps: int = 30,
        max_steps_per_phase: int = 400,
    ):
        self._home_pos    = home_pos.astype(np.float64).copy()
        self._picking_pos = picking_pos.astype(np.float64).copy()
        self._placing_pos = placing_pos.astype(np.float64).copy()
        self._hand = hand_ctrl
        self._palm_orient = (
            affordance_orient.astype(np.float64).copy()
            if affordance_orient is not None
            else palm_forward
        )

        # 几何参数
        self._tuck_offset = np.asarray(tuck_offset, dtype=np.float64)
        self._prepare_z_offset = prepare_z_offset
        self._align_y_retreat = align_y_retreat
        self._y1_safe = y1_safe
        self._z1_safe = z1_safe
        self._lift_y_retreat = lift_y_retreat
        self._lift_z_extra = lift_z_extra
        self._lift_tol = lift_tol
        self._retract_blend = retract_blend

        # 容忍度
        self._dist_tol = dist_tol
        self._align_tol = align_tol
        self._carry_tol = carry_tol
        self._buffer_steps = buffer_steps
        self._close_settle_steps = close_settle_steps
        self._open_settle_steps = open_settle_steps
        self._max_steps = max_steps_per_phase

        self._phase_idx = 0
        self._phase_steps = 0
        self._target_pos = self._home_pos.copy()
        self._target_orient = self._palm_orient
        self._announced_done = False
        self._enter_phase(0)

    # ── BaseFSM 接口 ────────────────────────────────────────────────────────

    @property
    def target_pos(self) -> np.ndarray:
        return self._target_pos

    @property
    def target_orient(self) -> Optional[np.ndarray]:
        if self.phase_name in ("REACH", "BUFFER", "GRASP"):
            return self._target_orient
        return None

    @property
    def phase_name(self) -> str:
        return self.PHASES[self._phase_idx]

    @property
    def done(self) -> bool:
        return self.phase_name == "DONE"

    def update(self, ee_pos: np.ndarray):
        if self.done:
            return
        self._phase_steps += 1
        phase = self.phase_name
        dist = float(np.linalg.norm(ee_pos - self._target_pos))

        advance = False
        if phase == "BUFFER":
            if self._phase_steps >= self._buffer_steps:
                advance = True
        elif phase == "GRASP":
            if self._phase_steps >= self._close_settle_steps:
                advance = True
        elif phase == "RELEASE":
            if self._phase_steps >= self._open_settle_steps:
                advance = True
        elif phase == "TUCK":
            y_dist = abs(ee_pos[1] - self._target_pos[1])
            if y_dist < self._dist_tol or self._phase_steps >= self._max_steps:
                advance = True
        elif phase == "PREPARE":
            z_dist = abs(ee_pos[2] - self._target_pos[2])
            if z_dist < self._dist_tol or self._phase_steps >= self._max_steps:
                advance = True
        elif phase == "ALIGN":
            xz_dist = float(np.sqrt(
                (ee_pos[0] - self._target_pos[0]) ** 2 +
                (ee_pos[2] - self._target_pos[2]) ** 2))
            if xz_dist < self._align_tol or self._phase_steps >= self._max_steps:
                advance = True
        elif phase == "REACH":
            y_dist = abs(ee_pos[1] - self._target_pos[1])
            if y_dist < self._dist_tol:
                advance = True
        elif phase == "LIFT_Z":
            if dist < self._lift_tol or self._phase_steps >= self._max_steps:
                advance = True
        elif phase in ("RETRACT_Y", "HORIZONTAL"):
            if dist < self._carry_tol or self._phase_steps >= self._max_steps:
                advance = True
        else:
            if dist < self._dist_tol:
                advance = True

        if advance:
            self._enter_phase(self._phase_idx + 1)

    def reset(self) -> None:
        self._phase_idx = 0
        self._phase_steps = 0
        self._target_pos = self._home_pos.copy()
        self._target_orient = self._palm_orient
        self._announced_done = False
        self._enter_phase(0)

    # ── phase transition ─────────────────────────────────────────────────────

    def _enter_phase(self, new_idx: int):
        if new_idx >= len(self.PHASES):
            new_idx = len(self.PHASES) - 1

        self._phase_idx = new_idx
        self._phase_steps = 0
        phase = self.phase_name

        pick  = self._picking_pos
        place = self._placing_pos
        tp    = self._target_pos.copy()

        if phase == "TUCK":
            tuck = self._home_pos + self._tuck_offset
            tp[1] = tuck[1]
            tp[2] = tuck[2]
            self._hand.close()
        elif phase == "PREPARE":
            tp[2] = pick[2] + self._prepare_z_offset
            self._hand.close()
        elif phase == "ALIGN":
            tp[0] = pick[0]
            tp[2] = pick[2]
            tp[1] = pick[1] - self._align_y_retreat
            self._hand.open()
        elif phase == "REACH":
            tp[1] = pick[1]
            self._hand.open()
        elif phase == "BUFFER":
            self._hand.open()
        elif phase == "GRASP":
            self._hand.close()
        elif phase == "LIFT_Z":
            tp[2] = self._z1_safe + self._lift_z_extra   # 比 z1_safe 再高一点
            tp[1] -= self._lift_y_retreat                 # 同时往后退一点
            self._hand.close()
        elif phase == "RETRACT_Y":
            # blend: 不要一步退到 y1_safe 那么远
            tp[1] = tp[1] + (self._y1_safe - tp[1]) * self._retract_blend
            self._hand.close()
        elif phase == "HORIZONTAL":
            tp[0] = place[0]
            # Y 方向也做 blend, 不要直接冲到 place[1]
            tp[1] = tp[1] + (place[1] - tp[1]) * self._retract_blend
            self._hand.close()
        elif phase == "RELEASE":
            self._hand.open()
        elif phase == "DONE":
            self._hand.open()
            if not self._announced_done:
                print("[FSM] ========== PICK-AND-PLACE DONE ==========")
                self._announced_done = True
            self._target_pos = tp
            self._target_orient = self._palm_orient
            return

        self._target_pos = tp
        self._target_orient = self._palm_orient
        print(f"[FSM] -> phase {self._phase_idx} {phase}, "
              f"target={self._target_pos.round(3)}")
