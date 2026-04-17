"""BaseFSM — 抽象 FSM 接口, 供 AxisLockedFSM 与 InterpolatedFSM 共同实现。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class BaseFSM(ABC):
    """Pick-and-place 状态机的统一接口。

    主循环只通过此接口与 FSM 交互:
        fsm.update(ee_pos)
        target = fsm.target_pos
        orient = fsm.target_orient
        if fsm.done: ...
    """

    @abstractmethod
    def update(self, ee_pos: np.ndarray) -> None:
        """每步调用一次, 根据当前 EE 位置判断是否切换相位。"""

    @property
    @abstractmethod
    def target_pos(self) -> np.ndarray:
        """当前阶段的 3D 目标位置。"""

    @property
    @abstractmethod
    def target_orient(self) -> Optional[np.ndarray]:
        """当前阶段的目标朝向 (wxyz 四元数), 或 None 表示让 RMPflow 自由求解。"""

    @property
    @abstractmethod
    def phase_name(self) -> str:
        """当前阶段名称 (用于日志)。"""

    @property
    @abstractmethod
    def done(self) -> bool:
        """整个 pick-and-place 流程是否完成。"""

    @abstractmethod
    def reset(self) -> None:
        """重置状态机到初始阶段。"""
