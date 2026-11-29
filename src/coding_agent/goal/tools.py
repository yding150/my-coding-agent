"""
tools.py - 目标驱动循环只读工具集 (Goal Read-Only Tools)

在架构中的角色：
    向主循环大模型提供可主动感知当前验收目标进展与驳回反馈的只读查询入口。

安全与权限隔离原则：
    - 目标的设立（`set_goal`）与清除（`clear`）必须严格由用户或宿主通过 `/goal` 命令独占控制；
    - 严禁向大模型工具集暴露 `set_goal` / `clear_goal`，从机制上防止：
      1. 模型擅自设立不可达或跑偏目标导致空耗轮数；
      2. 模型在被 Stop Hook 拦截退回时直接清除或改写验收条件以绕过独立校验。
    - 因此本模块仅注册只读工具 `goal_status`。

暴露的核心函数：
    - `register_goal_tools`: 向目标 `ToolManager` 仅注册 `goal_status`。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coding_agent.goal.controller import GoalController
    from coding_agent.tools.manager import ToolManager


def register_goal_tools(tool_mgr: ToolManager, controller: GoalController) -> ToolManager:
    """
    向工具管理器注册只读的目标状态查询工具 (`goal_status`)。

    参数:
        tool_mgr: 目标 `ToolManager` 实例。
        controller: 关联的会话级 `GoalController`。

    返回值:
        原 `ToolManager` 实例（便于链式初始化）。
    """

    @tool_mgr.register(
        name="goal_status",
        description="只读查询当前会话的活跃验收目标状态、耗时、评估次数与最近独立评估器的反馈。",
        parameters={"type": "object", "properties": {}},
    )
    def goal_status() -> str:
        return controller.status()

    return tool_mgr
