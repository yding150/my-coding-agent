"""
client.py - MCP 客户端实现与异常隔离边界

在架构中的角色：
    位于 `coding_agent.mcp` 底层传输/代理适配层，充当 Agent Harness 与外部（或进程内模拟）
    MCP Server 之间的标准能力代理（支持 `tools/list` 元数据存储与 `tools/call` 工具分发）。

解决的核心痛点：
    外部插件工具的参数模式和运行时稳定性不可控。如果直接裸调外部函数，缺少参数（`TypeError`）
    或服务端内部异常会直接抛出到主循环导致整轮会话崩溃。`MCPClient` 通过严格的注册校验与
    异常隔离边界（Error Boundary Isolation），将所有调用期异常收敛为 `"MCP 错误: ..."` 字符串，
    让大模型在下一轮拿到清晰反馈并自主纠错。

暴露的核心类：
    - `MCPClient`: 轻量级进程内 MCP 客户端，提供 `register()` 与 `call_tool()`。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class MCPClient:
    """
    轻量级进程内 MCP 客户端（支持 `tools/list` 元数据登记与 `tools/call` 隔离调用）。

    生命周期：
        实例化后调用 `register(tool_defs, handlers)` 完成工具清单与执行函数的绑定与校验；
        随后由上层 `MCPManager` 或直接调用方读取 `self.tools` 并通过 `call_tool()` 触发执行。
    """

    def __init__(self, name: str):
        """
        初始化 MCP 客户端代理。

        参数:
            name: MCP 服务器标识名（例如 `"docs"`、`"deploy"`）。
        """
        self.name = name
        self.tools: List[Dict[str, Any]] = []
        self._handlers: Dict[str, Callable[..., Any]] = {}

    def register(self, tool_defs: List[Dict[str, Any]], handlers: Dict[str, Callable[..., Any]]) -> None:
        """
        向客户端注册从 MCP Server 发现的工具定义列表与对应的执行函数。

        参数:
            tool_defs: 符合 MCP 规范的工具定义字典列表（每项须含非空 `name`，可选
                `description`、`inputSchema`、`annotations`）。
            handlers: 工具名到可调用执行函数的映射表，必须完整覆盖 `tool_defs` 中的每个名称。

        异常:
            ValueError: 当工具名空缺/非字符串、存在重复工具名，或 `handlers` 缺失实现时抛出。
        """
        names = [tool.get("name") for tool in tool_defs]
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError(f"MCP 服务 '{self.name}' 中的所有工具必须包含非空的 name 字段")

        # 防止同一 Server 注册同名工具导致路由覆盖或装配阶段 Schema 冲突
        if len(set(names)) != len(names):
            raise ValueError(f"MCP 服务 '{self.name}' 存在重复的工具定义名称: {names}")

        missing = [name for name in names if name not in handlers]
        if missing:
            raise ValueError(f"MCP 服务 '{self.name}' 缺少工具实现函数 (handler): {', '.join(missing)}")

        # 拷贝外层容器引用，避免调用方后续修改原列表/字典影响已注册状态
        self.tools = list(tool_defs)
        self._handlers = dict(handlers)

    def call_tool(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """
        调用指定工具并捕获全部执行异常，输出标准化文本结果或错误响应。

        参数:
            tool_name: Server 内注册的原始工具名（不含 `mcp__<server>__` 前缀）。
            args: 传递给目标工具的关键字参数字典；传入 `None` 时视为空参数 `{}`。

        返回值:
            工具执行结果的字符串表示；若工具不存在或执行抛错，返回 `"MCP 错误: ..."` 提示文本。
        """
        if args is None:
            args = {}

        handler = self._handlers.get(tool_name)
        if not handler:
            return f"MCP 错误: 服务 '{self.name}' 不存在工具 '{tool_name}'"

        # 异常隔离边界：外部 MCP 插件（或模型传错参数触发 TypeError）绝不允许击穿 Agent 主循环，
        # 而是统一收敛成 role="tool" 可消费的诊断文本，由模型在下一轮参数自愈。
        try:
            result = handler(**args)
            return str(result)
        except Exception as exc:
            return f"MCP 错误: {type(exc).__name__}: {exc}"
