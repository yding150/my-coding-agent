"""
models.py - 目标驱动循环核心数据模型 (Goal Loop Data Models)

在架构中的角色：
    为 `coding_agent.goal` 提供纯数据结构定义与领域异常，串联独立评估器
    （`PromptGoalEvaluator` / `MockGoalEvaluator`）、控制器（`GoalController`）
    以及主循环退出拦截边界（`Stop Hook`）之间的数据契约。

暴露的核心类：
    - `GoalError`: 目标指令参数或评估器格式异常
    - `GoalState`: 当前活跃目标元数据与迭代计数
    - `GoalEvaluation`: 独立评估器单次裁决输出（不可变）
    - `StopDecision`: Stop Hook 返回的控制动作（allow/block/defer/achieved/failed/limit/error）
    - `SessionResult`: 主循环会话终态返回值封装
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


class GoalError(Exception):
    """目标命令合法性校验或独立评估器解析异常。"""


@dataclass
class GoalState:
    """会话级活跃目标状态元数据。"""

    condition: str
    iterations: int
    set_at: float
    tokens_at_start: int = 0
    last_reason: Optional[str] = None


@dataclass(frozen=True)
class GoalEvaluation:
    """独立评估器返回的不可变客观裁决结果。"""

    ok: bool
    reason: str
    impossible: bool = False


@dataclass(frozen=True)
class StopDecision:
    """停止切面（Stop Hook）的流程决策指示。"""

    # 允许取值："allow" | "block" | "defer" | "achieved" | "failed" | "limit" | "error"
    action: str
    reason: str = ""


@dataclass(frozen=True)
class SessionResult:
    """带目标自驱动闭环语义的会话执行终态结果封装。"""

    text: str
    status: str
    reason: str = ""
