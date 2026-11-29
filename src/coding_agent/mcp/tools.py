"""
tools.py - MCP 连接与服务发现工具注册器

在架构中的角色：
    将 `MCPManager` 的服务生命周期控制能力暴露为宿主原生工具（挂载于父级 `parent_tools`，
    而不进入隔离子代理 `shared_tools`），让主 Agent 能自主探索、挂载并回收外部插件能力。

解决的核心痛点：
    1. 外部插件工具不预设写死进初始工具池，模型仅在需要特定领域能力时按需调用
       `connect_mcp` 将工具引入下一轮工具池，降低无关上下文噪音；
    2. `list_mcp_servers` 清晰展示已连接服务下各工具在宿主侧的授权策略（`allow` / `confirm`），
       帮助模型预判调用风险并在任务结束后通过 `disconnect_mcp` 回收上下文。

暴露的核心函数：
    - `register_mcp_tools`: 向目标 `ToolManager` 注册 `connect_mcp`、`list_mcp_servers`、`disconnect_mcp`。
"""

from __future__ import annotations

from coding_agent.mcp.manager import MCPManager
from coding_agent.tools.manager import ToolManager


def register_mcp_tools(tool_mgr: ToolManager, mcp_mgr: MCPManager) -> None:
    """
    向目标 `ToolManager` 注册 MCP 管理相关工具，并绑定 `_mcp_manager` 引用供主循环协同装配。

    参数:
        tool_mgr: 要注册工具的 `ToolManager` 实例（通常为父级 `parent_tools`）。
        mcp_mgr: 目标工作区/会话绑定的 `MCPManager` 实例。
    """

    @tool_mgr.register(
        name="connect_mcp",
        description="连接外部 MCP (Model Context Protocol) 服务并动态加载其暴露的工具集。",
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要连接的 MCP 服务名称（如 'docs', 'deploy'）",
                }
            },
            "required": ["name"],
        },
    )
    def connect_mcp(name: str) -> str:
        return mcp_mgr.connect(name)

    @tool_mgr.register(
        name="list_mcp_servers",
        description="列出系统支持的所有 MCP 外部服务，以及它们当前的连接状态与暴露工具清单。",
        parameters={
            "type": "object",
            "properties": {},
        },
    )
    def list_mcp_servers() -> str:
        info = mcp_mgr.list_servers()
        lines = ["=== 外部 MCP 服务清单 ==="]
        for name, data in info.items():
            status_str = "已连接 (Connected)" if data["connected"] else "未连接 (Disconnected)"
            lines.append(f"\n【服务: {name}】 状态: {status_str}")
            if data["connected"]:
                lines.append("  暴露的工具:")
                for t in data["tools"]:
                    policy_str = "直接放行 (allow)" if t["policy"] == "allow" else "需人工确认 (confirm)"
                    lines.append(f"    - mcp__{name}__{t['name']}: {t['description']} [策略: {policy_str}]")
        return "\n".join(lines)

    @tool_mgr.register(
        name="disconnect_mcp",
        description="断开并卸载已连接的外部 MCP 服务，回收其注册的动态工具。",
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要断开连接的 MCP 服务名称",
                }
            },
            "required": ["name"],
        },
    )
    def disconnect_mcp(name: str) -> str:
        return mcp_mgr.disconnect(name)

    # Why: 在 ToolManager 上留存对应的 MCPManager 引用，使局部构建 create_default_tools() 的单测
    # 也能在 run_agent_turn 中自动消费该隔离的 MCPManager，避免污染全局 default_mcp_manager。
    setattr(tool_mgr, "_mcp_manager", mcp_mgr)
