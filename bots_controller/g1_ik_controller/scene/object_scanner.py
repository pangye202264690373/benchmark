"""物体扫描、验证、affordance 读取。

来自 custom_pnp_v3/utils.py。
"""
from __future__ import annotations

import numpy as np

from utils.usd_helpers import get_prim_world_pos, get_prim_world_pose


def read_affordance(stage, affordance_path: str):
    """
    读取 affordance_path 的世界位姿。
    返回 (aff_pos, aff_orient_wxyz) 或 (None, None)。
    """
    aff_pos, aff_orient = get_prim_world_pose(stage, affordance_path)
    if np.allclose(aff_pos, 0.0):
        print(f"[AFFORD] WARNING: {affordance_path} not found or at "
              f"origin — falling back to EE_PATH / PALM_FORWARD")
        return None, None
    print(f"[AFFORD] affordance world pos   = {aff_pos.round(4)}")
    print(f"[AFFORD] affordance orient wxyz = {aff_orient.round(4)}")
    return aff_pos, aff_orient


def scan_real_bottles(stage, keywords: list[str]) -> dict:
    """递归扫描 /World，找出真身瓶子实例 (translate 非零)。"""
    from pxr import Usd
    world = stage.GetPrimAtPath("/World")
    if not world.IsValid():
        print("[SCAN] /World not found")
        return {}
    found = {}
    for p in Usd.PrimRange(world):
        name = p.GetName()
        if not any(k in name for k in keywords):
            continue
        pos = get_prim_world_pos(stage, str(p.GetPath()))
        if np.allclose(pos, 0.0):
            continue
        found[str(p.GetPath())] = pos
    print("[SCAN] real bottle instances under /World:")
    for kw in keywords:
        group = sorted(
            [(path, pos) for path, pos in found.items() if kw in path.split("/")[-1]],
            key=lambda x: x[0],
        )
        for path, pos in group:
            print(f"       {path:48s} pos={pos.round(3)}")
    return found


def validate_target_bottle(stage, target_path: str):
    """返回 (pos, None) 或 (None, error_msg)。"""
    prim = stage.GetPrimAtPath(target_path)
    if not prim.IsValid():
        return None, f"prim {target_path} does not exist"
    pos = get_prim_world_pos(stage, target_path)
    if np.allclose(pos, 0.0):
        return None, (
            f"prim {target_path} has zero world transform "
            f"(probably a Scope container - point to a specific instance child instead)"
        )
    return pos, None
