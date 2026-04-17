"""USD prim 读取、基座锁定等辅助函数。

合并自 custom_pnp_v3/utils.py 与 benchmark_v2/g1_fixed_base.py。
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics


# ── prim 位姿读取 ────────────────────────────────────────────────────────────

def get_prim_world_pos(stage, prim_path: str) -> np.ndarray:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return np.zeros(3, dtype=np.float64)
    m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    t = m.ExtractTranslation()
    return np.array([t[0], t[1], t[2]], dtype=np.float64)


def get_prim_world_pose(stage, prim_path: str):
    """返回 (pos[3], orient_wxyz[4])。prim 不存在则返回 (zeros, identity)。"""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return np.zeros(3, dtype=np.float64), np.array([1., 0., 0., 0.])
    m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    t = m.ExtractTranslation()
    q = m.ExtractRotationQuat()
    pos = np.array([t[0], t[1], t[2]], dtype=np.float64)
    orient = np.array([q.GetReal(),
                       q.GetImaginary()[0],
                       q.GetImaginary()[1],
                       q.GetImaginary()[2]], dtype=np.float64)
    return pos, orient


# ── 基座锁定 (来自 benchmark_v2/g1_fixed_base.py) ───────────────────────────

def lock_g1_pelvis_to_world(
    stage,
    g1_root: str = "/World/g1/pelvis",
    joint_suffix: str = "_world_fixed",
    log_fn: Optional[Callable[[str], None]] = None,
) -> str:
    """
    创建 (或复用) UsdPhysics.FixedJoint, 将 G1 pelvis 焊接到世界坐标系。

    在 World(...) 和 world.reset() 之前调用, 使 PhysX 初始化时包含此约束。

    Returns:
        fixed-joint prim path。
    Raises:
        RuntimeError: g1_root 不存在或不是 articulation root。
    """
    def _emit(msg: str):
        if log_fn is not None:
            log_fn(msg)

    g1_prim = stage.GetPrimAtPath(g1_root)
    if not g1_prim.IsValid():
        raise RuntimeError(f"G1 root prim does not exist: {g1_root}")
    if not g1_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(f"G1 root has no ArticulationRootAPI: {g1_root}")

    fixed_joint_path = g1_root + joint_suffix
    if stage.GetPrimAtPath(fixed_joint_path).IsValid():
        _emit(f"[INFO] fixed joint already exists at {fixed_joint_path}, skip")
        return fixed_joint_path

    fixed_joint = UsdPhysics.FixedJoint.Define(stage, fixed_joint_path)
    fixed_joint.CreateBody1Rel().SetTargets([g1_root])

    xform_cache = UsdGeom.XformCache()
    world_tf = xform_cache.GetLocalToWorldTransform(g1_prim)
    translation = world_tf.ExtractTranslation()
    rotation = world_tf.ExtractRotationQuat()
    imag = rotation.GetImaginary()

    fixed_joint.CreateLocalPos0Attr().Set(
        Gf.Vec3f(float(translation[0]), float(translation[1]), float(translation[2]))
    )
    fixed_joint.CreateLocalRot0Attr().Set(
        Gf.Quatf(float(rotation.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
    )
    fixed_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fixed_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    _emit(f"[INFO] G1 base locked via FixedJoint at {fixed_joint_path}")
    return fixed_joint_path
