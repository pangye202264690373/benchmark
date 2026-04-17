import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 为了避免在外部脚本导入此模块时过早初始化 Isaac Sim，
# 我们将 pxr 和 omni 相关的导入放在函数内部，或者确保外部脚本先启动 SimulationApp。

def _log_info(message: str) -> None:
    print(f"[INFO] {message}")

def _log_warn(message: str) -> None:
    print(f"[WARN] {message}")

def _log_error(message: str) -> None:
    print(f"[ERROR] {message}")

# ==========================================
# 基础数学与四元数辅助函数 (保持不变，作为模块级私有函数)
# ==========================================
def _norm(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return None
    return v / n

def _normalize_token(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())

def _to_np_vec3(vec3) -> np.ndarray:
    return np.array([float(vec3[0]), float(vec3[1]), float(vec3[2])], dtype=np.float64)

def _quat_from_two_vectors(from_axis: np.ndarray, to_axis: np.ndarray) -> Optional[np.ndarray]:
    from_unit = _norm(np.asarray(from_axis, dtype=np.float64))
    to_unit = _norm(np.asarray(to_axis, dtype=np.float64))
    if from_unit is None or to_unit is None:
        return None
    dot = float(np.clip(np.dot(from_unit, to_unit), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-8:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(np.dot(from_unit, fallback)) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = _norm(np.cross(from_unit, fallback))
        if axis is None:
            return None
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    axis = np.cross(from_unit, to_unit)
    s = math.sqrt((1.0 + dot) * 2.0)
    inv_s = 1.0 / s
    quat = np.array([0.5 * s, axis[0] * inv_s, axis[1] * inv_s, axis[2] * inv_s], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return quat

def _clip_quat_step(quat_wxyz: np.ndarray, max_step_rad: float) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    quat /= np.linalg.norm(quat)
    w = float(np.clip(quat[0], -1.0, 1.0))
    angle = 2.0 * math.acos(w)
    if angle <= max_step_rad:
        return quat
    axis = _norm(quat[1:])
    if axis is None:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half = 0.5 * max_step_rad
    s = math.sin(half)
    clipped = np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)
    clipped /= np.linalg.norm(clipped)
    return clipped

def _build_side_joint_candidates(side: str) -> Dict[str, List[str]]:
    side = side.upper()
    long = "Right" if side == "R" else "Left"
    short = "r" if side == "R" else "l"
    return {
        "shoulder": [f"{side}_Upperarm", f"{long}Arm", f"{long}UpperArm", f"upperarm_{short}"],
        "elbow": [f"{side}_Forearm", f"{long}ForeArm", f"{long}LowerArm", f"forearm_{short}"],
        "hand": [f"{side}_Hand", f"{long}Hand", f"hand_{short}"],
        "index1": [f"{side}_Index1", f"{long}Index1", "Index1"],
        "index2": [f"{side}_Index2", f"{long}Index2", "Index2"],
        "index3": [f"{side}_Index3", f"{long}Index3", "Index3"],
        "thumb1": [f"{side}_Thumb1", f"{long}Thumb1", "Thumb1"],
        "thumb2": [f"{side}_Thumb2", f"{long}Thumb2", "Thumb2"],
        "thumb3": [f"{side}_Thumb3", f"{long}Thumb3", "Thumb3"],
        "mid1": [f"{side}_Mid1", f"{long}Mid1", "Mid1"],
        "mid2": [f"{side}_Mid2", f"{long}Mid2", "Mid2"],
        "mid3": [f"{side}_Mid3", f"{long}Mid3", "Mid3"],
        "ring1": [f"{side}_Ring1", f"{long}Ring1", "Ring1"],
        "ring2": [f"{side}_Ring2", f"{long}Ring2", "Ring2"],
        "ring3": [f"{side}_Ring3", f"{long}Ring3", "Ring3"],
        "pinky1": [f"{side}_Pinky1", f"{long}Pinky1", "Pinky1"],
        "pinky2": [f"{side}_Pinky2", f"{long}Pinky2", "Pinky2"],
        "pinky3": [f"{side}_Pinky3", f"{long}Pinky3", "Pinky3"],
    }

# ==========================================
# 核心控制器类 (供外部调用)
# ==========================================
class HumanPointingController:
    """
    人类指向动作控制器。
    该类封装了所有的 IK (逆运动学) 逻辑，允许用户在外部代码中动态指定不同的人类骨骼和不同的目标物体。
    """
    def __init__(self, stage):
        """
        初始化控制器。
        :param stage: Usd.Stage 实例 (当前场景)
        """
        self.stage = stage
        
    def get_world_pose(self, prim_path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """获取指定 Prim 的世界坐标和旋转"""
        from isaacsim.core.prims import SingleXFormPrim
        
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return None, None
            
        prim_obj = SingleXFormPrim(prim_path=prim_path)
        pos, quat = prim_obj.get_world_pose()
        return np.asarray(pos, dtype=np.float64), np.asarray(quat, dtype=np.float64)
    
    def set_human_position(self, human_root_path: str, position: Tuple[float, float, float]) -> bool:
        """
        【接口】设置 3D 人物/物体的位置。
        
        :param human_root_path: 目标 Prim 的根节点路径 (例如 "/World/human1")
        :param position: 目标位置的 (x, y, z) 坐标
        :return: 是否成功设置
        """
        from isaacsim.core.prims import SingleXFormPrim
        
        prim = self.stage.GetPrimAtPath(human_root_path)
        if not prim.IsValid():
            _log_error(f"找不到指定的 Prim 路径: {human_root_path}")
            return False
            
        try:
            prim_obj = SingleXFormPrim(prim_path=human_root_path)
            # 将传入的坐标转换为 numpy array 并设置位置
            new_pos = np.array(position, dtype=np.float64)
            prim_obj.set_world_pose(position=new_pos)
            _log_info(f"已将 {human_root_path} 移动到新位置: {new_pos}")
            return True
        except Exception as e:
            _log_error(f"移动人物失败: {e}")
            return False
        
    def resolve_skeleton_path(self, human_root_path: str, preferred_skeleton_path: str) -> Optional[str]:
        """解析并找到人类模型下的有效 Skeleton 路径"""
        from pxr import Usd
        
        preferred = self.stage.GetPrimAtPath(preferred_skeleton_path)
        if preferred.IsValid() and preferred.GetTypeName() == "Skeleton":
            return preferred_skeleton_path

        # 如果给定的路径无效，尝试在人类 root 下搜索第一个 Skeleton
        root = self.stage.GetPrimAtPath(human_root_path)
        if root.IsValid():
            for prim in Usd.PrimRange(root):
                if prim.GetTypeName() == "Skeleton":
                    return str(prim.GetPath())
        return None

    def point_at_object(
        self, 
        human_root_path: str, 
        skeleton_path: str, 
        target_prim_path: str, 
        target_z_offset: float = 0.08,
        ik_iterations: int = 48,
        ik_tolerance: float = 0.03
    ) -> bool:
        """
        【核心接口】让指定的人类指向指定的目标物体。
        
        :param human_root_path: 人类模型的根节点路径 (用于距离计算时的 fallback)
        :param skeleton_path: 人类模型的 Skeleton 节点完整路径
        :param target_prim_path: 目标的绝对 USD 路径 (例如 "/World/Apple")
        :param target_z_offset: 目标点在 Z 轴向上的偏移量(米)，防止手插进物体中心
        :param ik_iterations: 求解 IK 的最大迭代次数
        :param ik_tolerance: 求解 IK 的误差容忍度(米)
        :return: 是否成功执行
        """
        # 1. 验证目标路径是否有效
        if not self.stage.GetPrimAtPath(target_prim_path).IsValid():
            _log_error(f"找不到目标 Prim 或路径无效: {target_prim_path}")
            return False

        # 2. 获取目标位置并加上偏移量
        target_pos, _ = self.get_world_pose(target_prim_path)
        if target_pos is None:
            _log_error(f"无法获取目标的坐标: {target_prim_path}")
            return False
            
        adjusted_target_pos = target_pos + np.array([0.0, 0.0, target_z_offset], dtype=np.float64)

        # 3. 验证并获取骨骼路径
        valid_skeleton_path = self.resolve_skeleton_path(human_root_path, skeleton_path)
        if not valid_skeleton_path:
            _log_error(f"无效的骨骼路径: {skeleton_path}")
            return False

        _log_info(f"开始执行指向动作 -> 人: {valid_skeleton_path}, 目标: {target_prim_path} at {adjusted_target_pos}")

        # 4. 执行底层 IK 算法
        return self._apply_skeleton_ik(
            valid_skeleton_path, 
            adjusted_target_pos, 
            ik_iterations, 
            ik_tolerance
        )

    def _apply_skeleton_ik(self, skeleton_path: str, target_world_pos: np.ndarray, iterations: int, tolerance: float) -> bool:
        """
        【内部方法】底层 CCD IK 求解及手指局部旋转逻辑。
        """
        from pxr import Gf, UsdGeom, UsdSkel

        skeleton_prim = self.stage.GetPrimAtPath(skeleton_path)
        if not skeleton_prim.IsValid() or skeleton_prim.GetTypeName() != "Skeleton":
            return False

        skeleton = UsdSkel.Skeleton(skeleton_prim)
        joints = list(skeleton.GetJointsAttr().Get() or [])
        local_xforms = list(skeleton.GetRestTransformsAttr().Get() or [])
        if not joints or len(joints) != len(local_xforms):
            return False

        topology = UsdSkel.Topology(joints)
        joint_paths = [str(j) for j in joints]
        joint_leaf_to_index = {str(j).split("/")[-1]: i for i, j in enumerate(joints)}

        def _find_joint_index(candidates: Sequence[str]) -> Optional[int]:
            for name in candidates:
                if name in joint_leaf_to_index: return joint_leaf_to_index[name]
            normalized = {_normalize_token(k): v for k, v in joint_leaf_to_index.items()}
            for name in candidates:
                idx = normalized.get(_normalize_token(name))
                if idx is not None: return idx
            return None

        def _resolve_side(side: str) -> Optional[Dict[str, int]]:
            names = _build_side_joint_candidates(side)
            out: Dict[str, int] = {}
            for key, candidates in names.items():
                idx = _find_joint_index(candidates)
                if idx is not None: out[key] = idx
            required = ["shoulder", "elbow", "hand", "index1", "index2", "index3"]
            if not all(k in out for k in required): return None
            return out

        side_indices: Dict[str, Optional[Dict[str, int]]] = {
            "R": _resolve_side("R"),
            "L": _resolve_side("L"),
        }
        valid_sides = [s for s in ["R", "L"] if side_indices[s] is not None]
        if not valid_sides:
            return False

        xform_cache = UsdGeom.XformCache()
        skel_world = xform_cache.GetLocalToWorldTransform(skeleton_prim)
        skel_world_inv = skel_world.GetInverse()
        fruit_target_local = skel_world_inv.Transform(
            Gf.Vec3d(float(target_world_pos[0]), float(target_world_pos[1]), float(target_world_pos[2]))
        )
        fruit_target_np = _to_np_vec3(fruit_target_local)
        arm_target_np = np.array(fruit_target_np, dtype=np.float64)

        subtree_cache: Dict[int, List[int]] = {}
        def _subtree_indices(joint_idx: int) -> List[int]:
            if joint_idx in subtree_cache: return subtree_cache[joint_idx]
            prefix = joint_paths[joint_idx] + "/"
            ids = [i for i, p in enumerate(joint_paths) if i == joint_idx or p.startswith(prefix)]
            subtree_cache[joint_idx] = ids
            return ids

        def _make_delta_around_joint(quat_wxyz: np.ndarray, joint_world_pos: np.ndarray):
            delta_rot = Gf.Matrix4d(1.0)
            delta_rot.SetRotateOnly(Gf.Rotation(Gf.Quatd(float(quat_wxyz[0]), Gf.Vec3d(float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])))))
            joint_pos = Gf.Vec3d(float(joint_world_pos[0]), float(joint_world_pos[1]), float(joint_world_pos[2]))
            t_neg, t_pos = Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)
            t_neg.SetTranslateOnly(-joint_pos)
            t_pos.SetTranslateOnly(joint_pos)
            return t_neg * delta_rot * t_pos

        def _apply_delta_to_subtree(global_xforms, joint_idx: int, delta):
            for i in _subtree_indices(joint_idx): global_xforms[i] = global_xforms[i] * delta

        def _run_chain_ccd(local_in, joint_order, effector_idx, chain_target, max_iters, step_rad, stop_tol):
            local_cur = list(local_in)
            for _ in range(max(1, int(max_iters))):
                global_xforms = list(UsdSkel.ConcatJointTransforms(topology, local_cur))
                eff_pos = _to_np_vec3(global_xforms[effector_idx].ExtractTranslation())
                if float(np.linalg.norm(chain_target - eff_pos)) <= float(stop_tol): break

                moved = False
                for joint_idx in joint_order:
                    global_xforms = list(UsdSkel.ConcatJointTransforms(topology, local_cur))
                    joint_pos = _to_np_vec3(global_xforms[joint_idx].ExtractTranslation())
                    eff_pos = _to_np_vec3(global_xforms[effector_idx].ExtractTranslation())
                    from_vec, to_vec = eff_pos - joint_pos, chain_target - joint_pos
                    quat = _quat_from_two_vectors(from_vec, to_vec)
                    if quat is None: continue
                    quat = _clip_quat_step(quat, step_rad)
                    delta = _make_delta_around_joint(quat, joint_pos)
                    _apply_delta_to_subtree(global_xforms, joint_idx, delta)
                    local_cur = list(UsdSkel.ComputeJointLocalTransforms(topology, global_xforms))
                    moved = True
                if not moved: break
            return local_cur

        # --- 1. 最近手选择 ---
        initial_global = list(UsdSkel.ConcatJointTransforms(topology, local_xforms))
        side_dist: Dict[str, float] = {"R": float("inf"), "L": float("inf")}
        for side in valid_sides:
            hand_idx = side_indices[side]["hand"] 
            hand_pos = _to_np_vec3(initial_global[hand_idx].ExtractTranslation())
            side_dist[side] = float(np.linalg.norm(fruit_target_np - hand_pos))

        selected_side = min(valid_sides, key=lambda s: side_dist[s])
        selected = side_indices[selected_side]
        
        shoulder_idx, elbow_idx, hand_idx = selected["shoulder"], selected["elbow"], selected["hand"]
        idx_index1, idx_index2, idx_index3 = selected["index1"], selected["index2"], selected["index3"]
        idx_thumb1, idx_thumb2, idx_thumb3 = selected.get("thumb1"), selected.get("thumb2"), selected.get("thumb3")
        idx_mid1, idx_mid2, idx_mid3 = selected.get("mid1"), selected.get("mid2"), selected.get("mid3")
        idx_ring1, idx_ring2, idx_ring3 = selected.get("ring1"), selected.get("ring2"), selected.get("ring3")
        idx_pinky1, idx_pinky2, idx_pinky3 = selected.get("pinky1"), selected.get("pinky2"), selected.get("pinky3")

        # --- 2. 手臂自然弯曲 IK ---
        shoulder_pos = _to_np_vec3(initial_global[shoulder_idx].ExtractTranslation())
        shoulder_to_fruit = fruit_target_np - shoulder_pos
        dist_to_fruit = float(np.linalg.norm(shoulder_to_fruit))
        
        if dist_to_fruit > 1e-6:
            aim = shoulder_to_fruit / dist_to_fruit
            clamped_dist = min(max(dist_to_fruit, 0.22), 0.62)
            arm_target_np = shoulder_pos + aim * clamped_dist
        else:
            aim = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            arm_target_np = shoulder_pos + aim * 0.30

        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        bend_axis = _norm(np.cross(aim, up))
        if bend_axis is None:
            bend_axis = _norm(np.cross(aim, np.array([0.0, 1.0, 0.0], dtype=np.float64)))
        if bend_axis is None:
            bend_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        side_sign = 1.0 if selected_side == "L" else -1.0
        elbow_hint = shoulder_pos + (arm_target_np - shoulder_pos) * 0.46 + bend_axis * (0.11 * side_sign)

        local_xforms = _run_chain_ccd(local_xforms, [shoulder_idx], elbow_idx, elbow_hint, 8, math.radians(10.0), 0.02)
        local_xforms = _run_chain_ccd(local_xforms, [elbow_idx, shoulder_idx], hand_idx, arm_target_np, iterations, math.radians(12.0), tolerance)

        # --- 3. 手指自然微弯 (局部旋转) ---
        def _curl_finger_local(joint_idx: Optional[int], local_axis: Gf.Vec3d, angle_deg: float) -> None:
            if joint_idx is None: return
            mat = local_xforms[joint_idx]
            pos, rot = mat.ExtractTranslation(), mat.ExtractRotationQuat()
            delta_rot = Gf.Rotation(local_axis, angle_deg).GetQuat()
            new_mat = Gf.Matrix4d(1.0)
            new_mat.SetRotateOnly(rot * delta_rot)
            new_mat.SetTranslateOnly(pos)
            local_xforms[joint_idx] = new_mat

        # 【修改这里】根据选中的是左手(L)还是右手(R)动态分配轴向
        if selected_side == "L":
            BEND_AXIS = Gf.Vec3d(0, 0, -1)
            THUMB_AXIS = Gf.Vec3d(-1, 0, 0)   # 左手拇指轴向
        else:
            BEND_AXIS = Gf.Vec3d(0, 0, 1)
            THUMB_AXIS = Gf.Vec3d(-1, 0, 0)  # 右手拇指轴向
        _curl_finger_local(idx_mid1, BEND_AXIS, 20.0)
        _curl_finger_local(idx_mid2, BEND_AXIS, 35.0)
        _curl_finger_local(idx_mid3, BEND_AXIS, 35.0)
        _curl_finger_local(idx_ring1, BEND_AXIS, 25.0)
        _curl_finger_local(idx_ring2, BEND_AXIS, 40.0)
        _curl_finger_local(idx_ring3, BEND_AXIS, 40.0)
        _curl_finger_local(idx_pinky1, BEND_AXIS, 30.0)
        _curl_finger_local(idx_pinky2, BEND_AXIS, 45.0)
        _curl_finger_local(idx_pinky3, BEND_AXIS, 45.0)
        
        _curl_finger_local(idx_thumb1, THUMB_AXIS, 15.0)  # 拇指根部
        _curl_finger_local(idx_thumb2, THUMB_AXIS, 20.0)  # 拇指第二节
        if idx_thumb3 is not None: 
            _curl_finger_local(idx_thumb3, THUMB_AXIS, 20.0) # 拇指指尖

        # --- 4. 优化食指指向 ---
        for _ in range(24):
            improved = False
            global_xforms = list(UsdSkel.ConcatJointTransforms(topology, local_xforms))
            p1, p2, p3 = [_to_np_vec3(global_xforms[idx].ExtractTranslation()) for idx in (idx_index1, idx_index2, idx_index3)]
            seg1, seg2, desired = _norm(p2 - p1), _norm(p3 - p2), _norm(fruit_target_np - p2)
            if seg1 is None or seg2 is None or desired is None: break

            tip_deg = float(np.degrees(math.acos(float(np.clip(np.dot(seg2, desired), -1.0, 1.0)))))
            if tip_deg > 6.0:
                q2 = _quat_from_two_vectors(seg2, desired)
                if q2 is not None:
                    _apply_delta_to_subtree(global_xforms, idx_index2, _make_delta_around_joint(_clip_quat_step(q2, math.radians(5.0)), p2))
                    local_xforms = list(UsdSkel.ComputeJointLocalTransforms(topology, global_xforms))
                    improved = True

            global_xforms = list(UsdSkel.ConcatJointTransforms(topology, local_xforms))
            p1, p2 = _to_np_vec3(global_xforms[idx_index1].ExtractTranslation()), _to_np_vec3(global_xforms[idx_index2].ExtractTranslation())
            seg1, desired = _norm(p2 - p1), _norm(fruit_target_np - p2)
            if seg1 is not None and desired is not None:
                q1 = _quat_from_two_vectors(seg1, desired)
                if q1 is not None:
                    _apply_delta_to_subtree(global_xforms, idx_index1, _make_delta_around_joint(_clip_quat_step(q1, math.radians(3.0)), p1))
                    local_xforms = list(UsdSkel.ComputeJointLocalTransforms(topology, global_xforms))
                    improved = True
            
            if not improved: break

        # 将更新后的局部变换写入 Skeleton 属性
        skeleton.GetRestTransformsAttr().Set(local_xforms)
        return True