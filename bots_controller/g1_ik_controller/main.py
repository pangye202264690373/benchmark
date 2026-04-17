"""
G1 Pick-and-Place — 统一入口。

合并 custom_pnp_v3 (模块化控制) 与 benchmark_v2 (插值 FSM / 人体 IK) 的能力。

运行:
  conda run -n env_isaaclab python /home/pangye/workspace/Market_scene/benchmark_unified/bots_controller/g1_ik_controller/main.py
  conda run -n env_isaaclab python /home/pangye/workspace/Market_scene/benchmark_unified/bots_controller/g1_ik_controller/main.py --fsm-type interpolated
"""

import os, sys, argparse, traceback

# 确保包内模块可通过 relative import 或 absolute import 找到
_pkg_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_pkg_dir)
for _p in (_pkg_dir, _parent_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaacsim import SimulationApp

# ── 命令行参数 ───────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description="G1 Pick-and-Place Unified")
    p.add_argument("--fsm-type", choices=["axis_locked", "interpolated"],
                   default=None, help="FSM 类型 (默认读 Config.FSM_TYPE)")
    p.add_argument("--headless", action="store_true", help="无头模式")
    p.add_argument("--no-debug-viz", action="store_true", help="关闭 debug 可视化")
    return p.parse_args()

args = _parse_args()
simulation_app = SimulationApp({"headless": args.headless})

# ─── stdlib & third-party ───────────────────────────────────────────────────
import numpy as np
from isaacsim.core.prims import SingleXFormPrim

# ─── 统一模块 ──────────────────────────────────────────────────────────────
from config.base_config import Config
from utils.logging import _log
from utils.usd_helpers import get_prim_world_pos
from robot.g1_setup import setup_scene
from robot.rmpflow_ctrl import G1DualArmRmpFlow
from robot.hand_ctrl import InspireHandController
from scene.object_scanner import read_affordance, scan_real_bottles, validate_target_bottle
from scene.debug_viz import DebugViz, compute_axis_locked_waypoints
from fsm.axis_locked_fsm import AxisLockedFSM
from fsm.interpolated_fsm import InterpolatedFSM


# ============================================================================
#  Main
# ============================================================================
def main():
    cfg = Config

    # 命令行覆盖
    fsm_type = args.fsm_type or cfg.FSM_TYPE
    if args.no_debug_viz:
        cfg.DEBUG_FSM_TARGETS = False

    # ── 1. 场景初始化 ────────────────────────────────────────────────────────
    result = setup_scene(simulation_app, cfg)
    if result is None:
        return
    world, g1, stage, dof_names = result

    # ── 2. 扫描瓶子 + 验证目标瓶 ────────────────────────────────────────────
    scan_real_bottles(stage, cfg.BOTTLE_KEYWORDS)

    bottle_pos, err = validate_target_bottle(stage, cfg.TARGET_BOTTLE_PRIM)
    if err:
        print(f"[ERROR] {err}")
        print("        Edit Config.TARGET_BOTTLE_PRIM and re-run.")
        return
    print(f"[INFO] target = {cfg.TARGET_BOTTLE_PRIM} at {bottle_pos.round(3)}")

    # 打印瓶子质量
    from pxr import UsdPhysics as _UP3, Usd, UsdShade
    _bottle_prim = stage.GetPrimAtPath(cfg.TARGET_BOTTLE_PRIM)
    _mass_api = _UP3.MassAPI(_bottle_prim) if _bottle_prim.HasAPI(_UP3.MassAPI) else None
    if _mass_api and _mass_api.GetMassAttr().Get() is not None:
        print(f"[INFO] bottle mass = {_mass_api.GetMassAttr().Get():.4f} kg")
    else:
        print("[INFO] bottle mass = (no MassAPI, auto-computed from density)")
    for _cp in Usd.PrimRange(_bottle_prim):
        if _cp.HasAPI(_UP3.CollisionAPI):
            _bind = UsdShade.MaterialBindingAPI(_cp)
            _mat_rel = _bind.GetDirectBindingRel()
            if _mat_rel:
                for _mt in _mat_rel.GetTargets():
                    _mp = stage.GetPrimAtPath(_mt)
                    if _mp.IsValid() and _mp.HasAPI(_UP3.MaterialAPI):
                        _phys_mat = _UP3.MaterialAPI(_mp)
                        _d = _phys_mat.GetDensityAttr().Get()
                        _sf = _phys_mat.GetStaticFrictionAttr().Get()
                        _df = _phys_mat.GetDynamicFrictionAttr().Get()
                        print(f"[INFO] bottle phys material: density={_d}, "
                              f"static_friction={_sf}, dynamic_friction={_df}")

    # ── 3. Affordance → home_pos ─────────────────────────────────────────────
    aff_init_pos, aff_orient = read_affordance(stage, cfg.AFFORDANCE_PATH)
    if aff_init_pos is None:
        aff_init_pos = get_prim_world_pos(stage, cfg.EE_PATH)
        aff_orient = cfg.PALM_FORWARD
        if np.allclose(aff_init_pos, 0.0):
            print("[ERROR] Both AFFORDANCE_PATH and EE_PATH have zero transform.")
            return
        print(f"[WARN]  using EE_PATH as fallback home: {aff_init_pos.round(3)}")
    home_pos = aff_init_pos.copy()
    print(f"[INFO] home_pos (affordance init) = {home_pos.round(3)}")

    # ── 4. 控制器初始化 ──────────────────────────────────────────────────────
    _log("[INFO] Initializing dual-arm RMPflow controller ...")
    try:
        rmp_ctrl = G1DualArmRmpFlow(
            robot=g1,
            physics_dt=cfg.PHYSICS_DT,
            robot_desc=cfg.ROBOT_DESC,
            urdf_path=cfg.URDF_PATH,
            rmp_config=cfg.RMP_CONFIG,
            max_substep=cfg.MAX_SUBSTEP,
            waist_joints=cfg.WAIST_JOINTS,
            dual_arm=True,
        )
        rmp_ctrl.reset()
        _log("[INFO] Dual-arm RMPflow ready ✓")
    except Exception as e:
        _log(f"[ERROR] RMPflow init failed: {type(e).__name__}: {e}")
        traceback.print_exc()
        return

    art_ctrl = g1.get_articulation_controller()

    ee_xform = SingleXFormPrim(prim_path=cfg.AFFORDANCE_PATH)
    _log(f"[INFO] EE tracker: SingleXFormPrim({cfg.AFFORDANCE_PATH})")

    left_ee_xform = SingleXFormPrim(prim_path=cfg.LEFT_AFFORDANCE_PATH)
    left_home_pos, _ = left_ee_xform.get_world_pose()
    left_home_pos = np.asarray(left_home_pos, dtype=np.float64).copy()
    _log(f"[INFO] left arm home = {left_home_pos.round(3)}")

    try:
        hand_ctrl = InspireHandController(
            robot=g1,
            joint_names=cfg.HAND_JOINT_NAMES,
            open_q=cfg.HAND_OPEN_Q,
            closed_q=cfg.HAND_CLOSED_Q,
        )
    except Exception as e:
        _log(f"[ERROR] InspireHandController init failed: {e}")
        traceback.print_exc()
        return

    # ── 5. FSM 实例化 ────────────────────────────────────────────────────────
    picking_pos = bottle_pos + cfg.GRASP_OFFSET
    placing_pos = cfg.PLACING_POS.copy()
    print(f"[INFO] picking_pos = {picking_pos.round(3)}")
    print(f"[INFO] placing_pos = {placing_pos.round(3)}")
    print(f"[INFO] FSM type    = {fsm_type}")

    if fsm_type == "axis_locked":
        print(f"[INFO] Y1_SAFE     = {cfg.Y1_SAFE}")
        print(f"[INFO] Z1_SAFE     = {cfg.Z1_SAFE}")
        fsm = AxisLockedFSM(
            home_pos=home_pos,
            picking_pos=picking_pos,
            placing_pos=placing_pos,
            hand_ctrl=hand_ctrl,
            affordance_orient=aff_orient,
            palm_forward=cfg.PALM_FORWARD,
            tuck_offset=cfg.TUCK_OFFSET,
            prepare_z_offset=cfg.PREPARE_Z_OFFSET,
            align_y_retreat=cfg.ALIGN_Y_RETREAT,
            y1_safe=cfg.Y1_SAFE,
            z1_safe=cfg.Z1_SAFE,
            dist_tol=cfg.DIST_TOL,
            align_tol=cfg.ALIGN_TOL,
            carry_tol=cfg.CARRY_TOL,
            lift_tol=cfg.LIFT_TOL,
            lift_y_retreat=cfg.LIFT_Y_RETREAT,
            lift_z_extra=cfg.LIFT_Z_EXTRA,
            retract_blend=cfg.RETRACT_BLEND,
            buffer_steps=cfg.BUFFER_STEPS,
            close_settle_steps=cfg.CLOSE_SETTLE_STEPS,
            open_settle_steps=cfg.OPEN_SETTLE_STEPS,
            max_steps_per_phase=cfg.MAX_STEPS_PER_PHASE,
        )
    elif fsm_type == "interpolated":
        fsm = InterpolatedFSM(
            picking_pos=picking_pos,
            placing_pos=placing_pos,
            hand_ctrl=hand_ctrl,
            end_effector_orientation=aff_orient,
            approach_distance=cfg.APPROACH_DISTANCE,
            lift_height=cfg.LIFT_HEIGHT,
            basket_safe_height=cfg.BASKET_SAFE_HEIGHT,
            events_dt=cfg.INTERP_EVENTS_DT,
        )
    else:
        print(f"[ERROR] Unknown FSM type: {fsm_type}")
        return

    # ── 6. Debug 可视化 ──────────────────────────────────────────────────────
    dbg = None
    if cfg.DEBUG_FSM_TARGETS and fsm_type == "axis_locked":
        all_wp = compute_axis_locked_waypoints(home_pos, picking_pos, placing_pos, cfg)
        dbg = DebugViz(stage, AxisLockedFSM.PHASES, all_wp)
        for _ in range(5):
            simulation_app.update()

    # ── 7. DEBUG 静态姿态模式 ────────────────────────────────────────────────
    if cfg.DEBUG_STATIC_POSE:
        static_target = np.array([home_pos[0], home_pos[1], picking_pos[2]])
        print(f"[DEBUG] DEBUG_STATIC_POSE=True, target={static_target.round(3)}")
        while simulation_app.is_running():
            rmp_ctrl.set_right_target(static_target, aff_orient)
            rmp_ctrl.set_left_target(left_home_pos)
            art_ctrl.apply_action(rmp_ctrl.step())
            art_ctrl.apply_action(hand_ctrl.step())
            world.step(render=True)
        return

    # ── 8. 主循环 ────────────────────────────────────────────────────────────
    print("[INFO] FSM loop started.\n")
    step = 0
    while simulation_app.is_running():
        ee_pos, _ = ee_xform.get_world_pose()
        ee_pos = np.asarray(ee_pos, dtype=np.float64)
        fsm.update(ee_pos)

        rmp_ctrl.set_right_target(fsm.target_pos, fsm.target_orient)
        rmp_ctrl.set_left_target(left_home_pos)

        art_ctrl.apply_action(rmp_ctrl.step())
        art_ctrl.apply_action(hand_ctrl.step())

        world.step(render=True)

        # debug viz
        if dbg is not None:
            dbg.update(fsm._phase_idx, fsm.target_pos, fsm.target_orient)

        if step % 60 == 0:
            dist = float(np.linalg.norm(ee_pos - fsm.target_pos))
            orient = fsm.target_orient
            orient_str = f"orient={np.round(orient, 3)}" if orient is not None else "orient=None"
            print(
                f"[{step:6d}] phase={fsm.phase_name:12s} "
                f"EE={ee_pos.round(3)} "
                f"target={fsm.target_pos.round(3)} "
                f"dist={dist:.3f} m  "
                f"{orient_str}"
            )

        step += 1


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log(f"[FATAL] {type(e).__name__}: {e}")
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        sys.stderr.flush()
        print(tb, flush=True)
    finally:
        simulation_app.close()
