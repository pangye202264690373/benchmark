"""Config — 统一 PnP 常量集中管理。

合并 custom_pnp_v3 与 benchmark_v2 的所有可调参数。
"""

import os
import numpy as np


class Config:
    # ── 场景 ─────────────────────────────────────────────────────────────────
    SCENE_USD = "/home/pangye/workspace/Market_scene/g1_scene/Goods_shelf_g1_v1.usd"
    LOCK_BASE = True

    # ── G1 路径 ─────────────────────────────────────────────────────────────
    G1_ROOT = "/World/g1/pelvis"
    EE_PATH = "/World/g1/right_hand/right_hand_palm_link"

    # ── 末端 Affordance 点 ──────────────────────────────────────────────────
    RIGHT_AFFORDANCE_PATH = "/World/g1/right_hand/right_hand_palm_link/right_affordance_point"
    LEFT_AFFORDANCE_PATH  = "/World/g1/left_hand/left_hand_palm_link/left_affordance_point"
    AFFORDANCE_PATH = RIGHT_AFFORDANCE_PATH

    # ── RMPflow 配置 (14 DOF 双臂统一 cspace) ──────────────────────────────
    RMP_DIR    = "/home/pangye/workspace/Market_scene/Others/g1/rmpflow"
    ROBOT_DESC = os.path.join(RMP_DIR, "g1_robot_description.yaml")
    RMP_CONFIG = os.path.join(RMP_DIR, "g1_rmpflow_config.yaml")
    URDF_PATH  = "/home/pangye/workspace/Market_scene/Others/g1/g1_29dof_with_hand_rev_1_0.urdf"
    EE_FRAME   = "right_hand_palm_link"
    MAX_SUBSTEP = 0.00334

    # ── 物理 ─────────────────────────────────────────────────────────────────
    PHYSICS_DT   = 1.0 / 60.0
    WARMUP_STEPS = 60

    # ── 驱动增强 (防止追踪不住 / 拧麻花) ────────────────────────────────────
    ARM_STIFFNESS   = 1.0e5
    ARM_DAMPING     = 1.0e4
    ARM_MAX_EFFORT  = 1.0e5

    # ── 腰关节锁定 (防止腰乱扭) ──────────────────────────────────────────────
    WAIST_JOINTS = {
        "waist_yaw_joint":   -0.0006,
        "waist_roll_joint":  -1e-04,
        "waist_pitch_joint":  0.0037,
    }
    WAIST_STIFFNESS  = 1.0e5
    WAIST_DAMPING    = 1.0e4

    # ── 双臂初始构型 (与 g1_robot_description.yaml default_q 一致) ─────────
    ARM_JOINT_NAMES = [
        "left_shoulder_pitch_joint",
        "right_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "right_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "right_shoulder_yaw_joint",
        "left_elbow_joint",
        "right_elbow_joint",
        "left_wrist_roll_joint",
        "right_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "right_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_wrist_yaw_joint",
    ]
    ARM_DEFAULT_Q = np.array([
        0.0012, 0.0014,   # shoulder_pitch   (L, R)
        0.0,    0.0,      # shoulder_roll    (L, R)
        1e-04, -0.0,      # shoulder_yaw     (L, R)
       -0.0,    0.002,    # elbow            (L, R)
        0.0,    1e-04,    # wrist_roll       (L, R)
        0.0,    0.0024,   # wrist_pitch      (L, R)
        0.0,    0.0003,   # wrist_yaw        (L, R)
    ], dtype=np.float64)

    # ── 左臂锁定 ─────────────────────────────────────────────────────────────
    LEFT_ARM_JOINT_NAMES = [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ]
    LEFT_ARM_HOLD_Q = None  # None = warmup 后自动读取当前物理关节位置

    # ── 目标瓶 ───────────────────────────────────────────────────────────────
    TARGET_BOTTLE_PRIM = "/World/Canned_Coca_Cola/Canned_Coca_Cola_02"
    BOTTLE_KEYWORDS = [
        "Lced_tea", "Mineral_water", "Bottled_Coca_Cola", "Canned_Coca_Cola",
        "Sprite", "Plum_juice", "Mirinda", "Chrysanthemum", "Orange_juice",
        "TeaDrink",
    ]

    # ── 抓取几何 (axis-locked) ──────────────────────────────────────────────
    GRASP_OFFSET = np.array([0.06, 0.0, 0.0], dtype=np.float64)
    PREPARE_Z_OFFSET = 0.1
    ALIGN_Y_RETREAT  = 0.08
    TUCK_OFFSET = np.array([0.0, -0.10, 0.12], dtype=np.float64)
    PLACING_POS  = np.array([0.55, 1.95, -0.25], dtype=np.float64)
    Y1_SAFE      = 1.85
    Z1_SAFE      = -0.15

    # ── LIFT / RETRACT 调优 ─────────────────────────────────────────────────
    LIFT_Y_RETREAT  = 0.05    # LIFT_Z 阶段同时 Y 后退量
    LIFT_Z_EXTRA    = 0.03    # 比 Z1_SAFE 再多抬的高度
    LIFT_TOL        = 0.10    # LIFT_Z 阶段放宽的距离容忍度
    RETRACT_BLEND   = 0.7     # RETRACT_Y / HORIZONTAL 的 Y 混合因子 (1.0=全量, <1 更保守)

    # ── 末端姿态 ─────────────────────────────────────────────────────────────
    PALM_FORWARD = None

    # ── FSM 通用参数 ─────────────────────────────────────────────────────────
    FSM_TYPE = "axis_locked"  # "axis_locked" 或 "interpolated"

    DIST_TOL            = 0.025
    ALIGN_TOL           = 0.09
    CARRY_TOL           = 0.06
    RETURN_TOL          = 0.05
    BUFFER_STEPS        = 30
    CLOSE_SETTLE_STEPS  = 30
    OPEN_SETTLE_STEPS   = 30
    MAX_STEPS_PER_PHASE = 400

    # ── 插值 FSM 参数 (来自 benchmark_v2) ───────────────────────────────────
    APPROACH_DISTANCE    = 0.2    # 预抓取 Y 轴安全距离
    LIFT_HEIGHT          = 0.05   # 抓取后 Z 抬升
    BASKET_SAFE_HEIGHT   = 0.4    # 篮子上方悬停高度
    # 10 阶段的步长 (值越小 → 越慢)
    INTERP_EVENTS_DT = [0.008, 0.008, 0.05, 0.04, 0.01, 0.015, 0.015, 0.015, 0.04, 0.05]

    # ── 灵巧手 (右手) ───────────────────────────────────────────────────────
    HAND_JOINT_NAMES = [
        "right_hand_thumb_0_joint",
        "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
        "right_hand_index_0_joint",
        "right_hand_index_1_joint",
        "right_hand_middle_0_joint",
        "right_hand_middle_1_joint",
    ]
    HAND_OPEN_Q   = np.zeros(7, dtype=np.float64)
    HAND_CLOSED_Q = np.array(
        [0.0, 0.8, -1.3, 1.5, 1.2, 1.5, 1.2],
        dtype=np.float64,
    )

    # ── 手指驱动增强 ─────────────────────────────────────────────────────────
    HAND_STIFFNESS  = 1.0e4
    HAND_DAMPING    = 1.0e3
    HAND_MAX_EFFORT = 1.0e4

    # ── 调试 ─────────────────────────────────────────────────────────────────
    DEBUG_STATIC_POSE = False
    DEBUG_FSM_TARGETS = True
