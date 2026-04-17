"""G1 场景加载、关节初始化、warmup、drive 增强。

提取自 custom_pnp_v3/main.py, 合并 v2 的 lock_g1_pelvis_to_world。
"""
from __future__ import annotations

import numpy as np

from utils.logging import _log
from utils.usd_helpers import lock_g1_pelvis_to_world


def configure_drives(robot, dof_names: list[str], cfg) -> None:
    """提升臂 + 腰 + 手关节的 PD 刚度/阻尼/最大力矩。"""
    left_arm = [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    right_arm = [
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]

    arm_idx = np.array([dof_names.index(n) for n in left_arm + right_arm], dtype=np.int64)
    waist_names = list(cfg.WAIST_JOINTS.keys())
    waist_idx = np.array([dof_names.index(n) for n in waist_names
                          if n in dof_names], dtype=np.int64)
    hand_idx = np.array([dof_names.index(n) for n in cfg.HAND_JOINT_NAMES], dtype=np.int64)
    boost_idx = np.concatenate([arm_idx, waist_idx, hand_idx])

    controller = robot.get_articulation_controller()
    kps, kds = controller.get_gains()
    kps = np.array(kps, dtype=np.float64)
    kds = np.array(kds, dtype=np.float64)

    kps[arm_idx] = np.maximum(kps[arm_idx], cfg.ARM_STIFFNESS)
    kds[arm_idx] = np.maximum(kds[arm_idx], cfg.ARM_DAMPING)
    kps[waist_idx] = np.maximum(kps[waist_idx], cfg.WAIST_STIFFNESS)
    kds[waist_idx] = np.maximum(kds[waist_idx], cfg.WAIST_DAMPING)
    kps[hand_idx] = np.maximum(kps[hand_idx], cfg.HAND_STIFFNESS)
    kds[hand_idx] = np.maximum(kds[hand_idx], cfg.HAND_DAMPING)
    controller.set_gains(kps=kps, kds=kds)

    max_eff = robot._articulation_view.get_max_efforts()[0].copy()
    max_eff = np.array(max_eff, dtype=np.float32)
    max_eff[boost_idx] = np.maximum(max_eff[boost_idx], cfg.ARM_MAX_EFFORT)
    max_eff[hand_idx] = np.maximum(max_eff[hand_idx], cfg.HAND_MAX_EFFORT)
    robot._articulation_view.set_max_efforts(values=max_eff.reshape(1, -1))

    _log(f"[INFO] 驱动增强: arm stiffness={cfg.ARM_STIFFNESS}, damping={cfg.ARM_DAMPING}")
    _log(f"[INFO] 驱动增强: waist stiffness={cfg.WAIST_STIFFNESS}, damping={cfg.WAIST_DAMPING}")
    _log(f"[INFO] 驱动增强: hand stiffness={cfg.HAND_STIFFNESS}, damping={cfg.HAND_DAMPING}")


def setup_scene(simulation_app, cfg):
    """
    完整的场景初始化流程:
    打开 USD → 验证 G1 → 锁基座 → 创建 World + Articulation → warmup → drive 增强。

    Args:
        simulation_app: SimulationApp 实例。
        cfg: Config 类。

    Returns:
        (world, g1, stage, dof_names) 元组。None 表示初始化失败。
    """
    import omni.usd
    from pxr import UsdPhysics as _UP

    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation

    # 1. 打开场景
    _log(f"[INFO] Opening scene: {cfg.SCENE_USD}")
    ctx = omni.usd.get_context()
    ctx.open_stage(cfg.SCENE_USD)
    for _ in range(50):
        simulation_app.update()
    stage = ctx.get_stage()

    # 2. 预检: ArticulationRootAPI
    g1_prim = stage.GetPrimAtPath(cfg.G1_ROOT)
    if not g1_prim.IsValid():
        _log(f"[ERROR] G1_ROOT prim {cfg.G1_ROOT} does not exist")
        return None
    if not g1_prim.HasAPI(_UP.ArticulationRootAPI):
        _log(f"[ERROR] {cfg.G1_ROOT} has no ArticulationRootAPI.")
        from pxr import Usd as _Usd
        roots = [
            str(p.GetPath())
            for p in _Usd.PrimRange(stage.GetPrimAtPath("/World"))
            if p.HasAPI(_UP.ArticulationRootAPI)
        ]
        _log(f"        Articulation roots in scene: {roots}")
        return None
    _log(f"[INFO] G1_ROOT {cfg.G1_ROOT} has ArticulationRootAPI ✓")

    # 3. 锁基座
    if cfg.LOCK_BASE:
        lock_g1_pelvis_to_world(stage, g1_root=cfg.G1_ROOT, log_fn=_log)

    # 4. World + Articulation
    world = World(stage_units_in_meters=1.0, physics_dt=cfg.PHYSICS_DT)
    g1 = world.scene.add(
        SingleArticulation(prim_path=cfg.G1_ROOT, name="g1")
    )
    world.reset()

    # 5. 设置双臂默认关节角
    dof_names = list(g1.dof_names or [])
    try:
        arm_idx = np.array(
            [dof_names.index(n) for n in cfg.ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        g1.set_joint_positions(cfg.ARM_DEFAULT_Q, joint_indices=arm_idx)
        _log(f"[INFO] arms set to default_q = {cfg.ARM_DEFAULT_Q.round(4).tolist()}")
    except ValueError as e:
        _log(f"[ERROR] arm joint name not found in articulation: {e}")
        return None

    # 6. Warmup
    for _ in range(cfg.WARMUP_STEPS):
        world.step(render=True)

    # 7. Drive 增强
    configure_drives(g1, dof_names, cfg)

    _log(f"[INFO] g1.dof_names ({g1.num_dof} dof):")
    for i, n in enumerate(g1.dof_names or []):
        _log(f"         [{i:2d}] {n}")
    if not g1.dof_names:
        _log("[ERROR] articulation has 0 dofs - wrong G1_ROOT or USD not loaded")
        return None

    return world, g1, stage, dof_names
