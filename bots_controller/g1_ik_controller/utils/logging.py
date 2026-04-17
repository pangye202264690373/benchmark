"""日志工具 — Print + flush, 让消息在 Isaac Sim 提前退出时也能打出来。"""
from __future__ import annotations

import sys


def _log(msg: str):
    print(msg, flush=True)
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()
