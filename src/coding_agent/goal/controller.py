"""
controller.py - 目标状态与停止切面控制器 (Goal Controller)

在架构中的角色：
    管理会话级 `/goal` 活跃验收目标的完整生命周期，并在主循环每次准备结束对话时作为
    Stop Hook 仲裁器决定：直接放行 (`allow`)、拦截并注入缺失证据 (`block`)、
    后台挂起等待 (`defer`)、宣布完成 (`achieved`)、判定不可行 (`failed`) 或熔断交还控制权 (`limit`)。

解决的核心痛点：
    1. 异步任务/工作流未结束误判：当后台命令或工作流仍在执行时，先返回 `defer` 暂停评估，
       避免独立评估器在产物尚未回注时过早判错；
    2. 死循环续轮成本失控：通过 `consecutive_blocks > block_cap` 触发熔断 `limit`，
       同时保留活跃目标状态交还控制权给用户拍板；
    3. 异常容错：评估模型或网络临时抖动时转化为 `error` 决策而非弄崩整个会话。

暴露的核心接口：
    - `CLEAR_ALIASES`、`DEFAULT_STOP_HOOK_BLOCK_CAP`、`MAX_GOAL_LENGTH`
    - `GoalController`: 目标设立/清除/状态查询与 Stop Hook 仲裁控制器
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from coding_agent.config import DEFAULT_GOAL_BLOCK_CAP
from coding_agent.goal.models import GoalError, GoalState, StopDecision

DEFAULT_STOP_HOOK_BLOCK_CAP = DEFAULT_GOAL_BLOCK_CAP
MAX_GOAL_LENGTH = 4000
CLEAR_ALIASES = {
    "clear",
    "stop",
    "off",
    "reset",
    "none",
    "cancel",
    "清除",
    "重置",
    "取消",
    "关闭",
    "停止",
}


class GoalController:
    """
    会话级活跃目标状态管理器与 Stop Hook 仲裁器。

    生命周期：
        随会话或 REPL 实例化；由宿主的 `/goal` 命令调用 `set_goal()` / `clear()` 变更目标，
        每次用户提问前调用 `begin_query()` 清零连续拦截次数，并在主循环停止边界调用
        `evaluate_after_turn()` 完成状态仲裁；亦支持从审计事件流 `restore()` 重放恢复。
    """

    def __init__(
        self,
        evaluator: Any,
        block_cap: int = DEFAULT_STOP_HOOK_BLOCK_CAP,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if block_cap < 1:
            raise GoalError("block_cap 连续阻止上限必须大于等于 1")
        self.evaluator = evaluator
        self.block_cap = block_cap
        self.events: List[Dict[str, Any]] = events if events is not None else []
        self.active: Optional[GoalState] = None
        self.last_status: Optional[Dict[str, Any]] = None
        self.consecutive_blocks: int = 0

    def begin_query(self) -> None:
        """在每次新用户提问或新轮次开始时重置连续拦截计数器。"""
        self.consecutive_blocks = 0

    def set_goal(self, condition: str, tokens_at_start: int = 0) -> GoalState:
        """
        设定或覆盖当前会话级活跃目标。

        参数:
            condition: 验收条件描述（非空，且不超过 `MAX_GOAL_LENGTH` 字符）。
            tokens_at_start: 设定目标时刻的基准 Token 计数，用于统计目标消耗增量。

        返回值:
            新建的 `GoalState` 实例。

        异常:
            GoalError: 当验收条件为空白或长度超限时抛出。
        """
        condition = condition.strip()
        if not condition:
            raise GoalError("目标完成条件不能为空")
        if len(condition) > MAX_GOAL_LENGTH:
            raise GoalError(f"目标完成条件字符长度不能超过 {MAX_GOAL_LENGTH} 字符")

        if self.active is not None:
            self._record(
                active=False,
                met=False,
                failed=False,
                reason="被新设定的目标覆盖替换",
            )

        self.active = GoalState(
            condition=condition,
            iterations=0,
            set_at=time.time(),
            tokens_at_start=tokens_at_start,
        )
        self.consecutive_blocks = 0
        self._record(active=True, met=False, failed=False, reason="目标已设定")
        return self.active

    def clear(self, reason: str = "用户主动清除") -> str:
        """清除当前活跃目标并记录审计事件。"""
        if self.active is None:
            return "当前没有活跃的目标"
        condition = self.active.condition
        self._record(
            active=False,
            met=False,
            failed=False,
            reason=reason,
        )
        self.active = None
        self.consecutive_blocks = 0
        return f"目标已清除: {condition}"

    def status(self, current_tokens: int = 0) -> str:
        """格式化生成供终端 `/goal` 或大模型只读 `goal_status` 查看的目标进展报告。"""
        if self.active is None:
            if self.last_status and self.last_status.get("met"):
                return (
                    f"【目标已达成】: {self.last_status.get('condition')}\n"
                    f"达成原因: {self.last_status.get('reason', '')}"
                )
            if self.last_status and self.last_status.get("failed"):
                return (
                    f"【目标已失败/不可行】: {self.last_status.get('condition')}\n"
                    f"失败原因: {self.last_status.get('reason', '')}"
                )
            return "当前没有活跃的目标"

        elapsed = max(0, int(time.time() - self.active.set_at))
        spent = max(0, current_tokens - self.active.tokens_at_start)
        lines = [
            f"【目标进行中 (Active)】: {self.active.condition}",
            f"已执行时长: {elapsed} 秒",
            f"独立评估次数: {self.active.iterations} 次",
            f"已消耗 Token: {spent}",
        ]
        if self.active.last_reason:
            lines.append(f"最近评估反馈: {self.active.last_reason}")
        return "\n".join(lines)

    def evaluate_after_turn(
        self,
        messages: List[Dict[str, Any]],
        background_running: bool = False,
    ) -> StopDecision:
        """
        在主循环模型停止调用工具（企图退出）时执行 Stop Hook 目标裁决。

        决策规则：
            - 无活跃目标 -> `StopDecision("allow")`；
            - 后台任务或工作流尚在运行 (`background_running=True`) -> `StopDecision("defer")` 暂缓评估；
            - 调用独立评估器 `self.evaluator.evaluate()`：
              * `ok=True` -> 清空活跃目标并返回 `achieved`；
              * `impossible=True` -> 清空活跃目标并返回 `failed`；
              * `ok=False` -> 递增 `consecutive_blocks`，超 `block_cap` 则熔断返回 `limit`（保留活跃状态），否则返回 `block`。
        """
        if self.active is None:
            return StopDecision("allow")

        if background_running:
            # Why: 异步后台或工作流尚在产出过程中，立即判错会导致虚假 block 浪费迭代配额
            return StopDecision("defer", "后台异步任务或工作流仍在运行中，暂缓评估等待产物返回")

        state = self.active
        try:
            evaluation = self.evaluator.evaluate(state.condition, messages)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            state.last_reason = reason
            self._record(
                active=True,
                met=False,
                failed=False,
                reason=reason,
            )
            return StopDecision("error", reason)

        state.iterations += 1
        state.last_reason = evaluation.reason

        if evaluation.ok:
            self._record(
                active=False,
                met=True,
                failed=False,
                reason=evaluation.reason,
            )
            self.active = None
            self.consecutive_blocks = 0
            return StopDecision("achieved", evaluation.reason)

        if evaluation.impossible:
            self._record(
                active=False,
                met=False,
                failed=True,
                reason=evaluation.reason,
            )
            self.active = None
            self.consecutive_blocks = 0
            return StopDecision("failed", evaluation.reason)

        self.consecutive_blocks += 1
        self._record(
            active=True,
            met=False,
            failed=False,
            reason=evaluation.reason,
        )

        # Why: 连续阻塞超过上限后熔断转为 limit 并保留 active 状态，把最终决策权交还人类用户
        if self.consecutive_blocks > self.block_cap:
            return StopDecision(
                "limit",
                f"目标仍保持活跃，但已连续阻止退出达到上限 ({self.block_cap} 次)，暂停自动续轮并交还控制权",
            )

        return StopDecision("block", evaluation.reason)

    def _record(
        self,
        *,
        active: bool,
        met: bool,
        failed: bool,
        reason: str,
    ) -> None:
        """向事件历史列表追加一条结构化 `goal_status` 状态变更快照。"""
        state = self.active
        event = {
            "type": "goal_status",
            "condition": state.condition if state else "",
            "active": active,
            "met": met,
            "failed": failed,
            "reason": reason,
            "iterations": state.iterations if state else 0,
            "duration": (max(0, time.time() - state.set_at) if state else 0),
        }
        self.events.append(event)
        self.last_status = event

    @classmethod
    def restore(
        cls,
        evaluator: Any,
        events: List[Dict[str, Any]],
        block_cap: int = DEFAULT_STOP_HOOK_BLOCK_CAP,
    ) -> "GoalController":
        """从历史事件流重放恢复最近一次 `goal_status` 活跃目标或终态记录。"""
        controller = cls(
            evaluator=evaluator,
            block_cap=block_cap,
            events=list(events),
        )
        for event in reversed(events):
            if event.get("type") != "goal_status":
                continue
            controller.last_status = dict(event)
            if event.get("active"):
                controller.active = GoalState(
                    condition=str(event["condition"]),
                    iterations=0,
                    set_at=time.time(),
                    tokens_at_start=0,
                    last_reason=None,
                )
            break
        return controller
