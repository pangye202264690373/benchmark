"""Debug 可视化 — FSM 目标球体 + 朝向箭头。

提取自 custom_pnp_v3/main.py 的调试可视化代码。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pxr import UsdGeom, Gf

from utils.math_helpers import quat_rotate


def _make_sphere(stage, path: str, radius: float, color: tuple, pos):
    sp = UsdGeom.Sphere.Define(stage, path)
    sp.GetRadiusAttr().Set(radius)
    sp.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
    xf = UsdGeom.Xformable(sp.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    return path


def _move_prim(stage, path: str, pos):
    ops = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
    if ops:
        ops[0].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))


def _set_visible(stage, path: str, vis: bool):
    p = stage.GetPrimAtPath(path)
    if p.IsValid():
        UsdGeom.Imageable(p).GetVisibilityAttr().Set(
            "inherited" if vis else "invisible")


class DebugViz:
    """管理 FSM 目标的 debug 球体和朝向箭头。"""

    ARROW_LEN = 0.10

    def __init__(self, stage, phases: list[str], waypoints: dict[str, np.ndarray]):
        self._stage = stage
        self._phases = phases
        self._waypoints = waypoints
        self._last_phase = None

        z = [0., 0., 0.]
        _make_sphere(stage, "/World/_dbg_prev",    0.015, (0.5, 0.5, 0.5), z)
        _make_sphere(stage, "/World/_dbg_current", 0.025, (0.0, 1.0, 0.0), z)
        _make_sphere(stage, "/World/_dbg_next",    0.015, (1.0, 1.0, 0.0), z)
        _make_sphere(stage, "/World/_dbg_arrow_shaft", 0.008, (1.0, 1.0, 1.0), z)
        _make_sphere(stage, "/World/_dbg_arrow_tip",   0.012, (1.0, 0.0, 0.0), z)

    def update(self, phase_idx: int, target_pos: np.ndarray, target_orient: Optional[np.ndarray]):
        stage = self._stage
        phases = self._phases
        wp = self._waypoints

        # 只在相位切换时更新球位置 & 可见性
        if self._last_phase != phase_idx:
            self._last_phase = phase_idx

            _move_prim(stage, "/World/_dbg_current", wp[phases[phase_idx]])
            _set_visible(stage, "/World/_dbg_current", True)

            if phase_idx > 0:
                _move_prim(stage, "/World/_dbg_prev", wp[phases[phase_idx - 1]])
                _set_visible(stage, "/World/_dbg_prev", True)
            else:
                _set_visible(stage, "/World/_dbg_prev", False)

            if phase_idx + 1 < len(phases):
                _move_prim(stage, "/World/_dbg_next", wp[phases[phase_idx + 1]])
                _set_visible(stage, "/World/_dbg_next", True)
            else:
                _set_visible(stage, "/World/_dbg_next", False)

        # 朝向箭头 — 每帧跟着 current target 走
        if target_orient is not None:
            fwd = quat_rotate(target_orient, np.array([0., 0., 1.]))
            shaft_pos = target_pos + fwd * (self.ARROW_LEN * 0.5)
            tip_pos   = target_pos + fwd * self.ARROW_LEN
            _move_prim(stage, "/World/_dbg_arrow_shaft", shaft_pos)
            _move_prim(stage, "/World/_dbg_arrow_tip",   tip_pos)
            _set_visible(stage, "/World/_dbg_arrow_shaft", True)
            _set_visible(stage, "/World/_dbg_arrow_tip",   True)
        else:
            _set_visible(stage, "/World/_dbg_arrow_shaft", False)
            _set_visible(stage, "/World/_dbg_arrow_tip",   False)


def compute_axis_locked_waypoints(
    home_pos: np.ndarray,
    picking_pos: np.ndarray,
    placing_pos: np.ndarray,
    cfg,
) -> dict[str, np.ndarray]:
    """预计算 AxisLockedFSM 全部阶段的 waypoint (用于 DebugViz 查表)。"""
    wp = home_pos.copy()
    toff = cfg.TUCK_OFFSET
    all_wp = {}

    wp[1] = home_pos[1] + toff[1]
    wp[2] = home_pos[2] + toff[2]
    all_wp["TUCK"] = wp.copy()

    wp[2] = picking_pos[2] + cfg.PREPARE_Z_OFFSET
    all_wp["PREPARE"] = wp.copy()

    wp[0] = picking_pos[0]
    wp[2] = picking_pos[2]
    wp[1] = picking_pos[1] - cfg.ALIGN_Y_RETREAT
    all_wp["ALIGN"] = wp.copy()

    wp[1] = picking_pos[1]
    all_wp["REACH"] = wp.copy()
    all_wp["BUFFER"] = wp.copy()
    all_wp["GRASP"] = wp.copy()

    wp[2] = cfg.Z1_SAFE + getattr(cfg, "LIFT_Z_EXTRA", 0.0)
    wp[1] -= getattr(cfg, "LIFT_Y_RETREAT", 0.0)
    all_wp["LIFT_Z"] = wp.copy()

    blend = getattr(cfg, "RETRACT_BLEND", 1.0)
    wp[1] = wp[1] + (cfg.Y1_SAFE - wp[1]) * blend
    all_wp["RETRACT_Y"] = wp.copy()

    wp[0] = placing_pos[0]
    wp[1] = wp[1] + (placing_pos[1] - wp[1]) * blend
    all_wp["HORIZONTAL"] = wp.copy()
    all_wp["RELEASE"] = wp.copy()
    all_wp["DONE"] = wp.copy()

    return all_wp
