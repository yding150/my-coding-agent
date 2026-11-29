"""
coding_agent.goal - 目标自驱动闭环体系 (Goal Loop Architecture)

核心机制：
    “模型不再调用工具，只代表这一轮想停；目标是否完成，再交给一个独立判断器。”
    - 独立判断器 (`PromptGoalEvaluator` / `MockGoalEvaluator`)：仅读 Transcript 对话记录，无工具、防 Prompt 注入；
    - 会话级 Stop Hook (`GoalController`)：拦截过早退出 (`block`)、后台运行挂起 (`defer`)、熔断 (`limit`)；
    - 安全隔离 (`register_goal_tools`)：仅暴露只读 `goal_status`，严禁模型拥有 `set_goal` / `clear_goal`。
"""

from coding_agent.goal.controller import (
    CLEAR_ALIASES,
    DEFAULT_STOP_HOOK_BLOCK_CAP,
    MAX_GOAL_LENGTH,
    GoalController,
)
from coding_agent.goal.evaluator import (
    MockGoalEvaluator,
    PromptGoalEvaluator,
    transcript_text,
)
from coding_agent.goal.models import (
    GoalError,
    GoalEvaluation,
    GoalState,
    SessionResult,
    StopDecision,
)
from coding_agent.goal.tools import register_goal_tools

__all__ = [
    "CLEAR_ALIASES",
    "DEFAULT_STOP_HOOK_BLOCK_CAP",
    "GoalController",
    "GoalError",
    "GoalEvaluation",
    "GoalState",
    "MAX_GOAL_LENGTH",
    "MockGoalEvaluator",
    "PromptGoalEvaluator",
    "SessionResult",
    "StopDecision",
    "register_goal_tools",
    "transcript_text",
]
