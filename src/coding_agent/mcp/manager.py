"""
manager.py - MCP 插件管理器与动态工具池装配引擎

在架构中的角色：
    作为 `coding_agent.mcp` 的生命周期中枢与安全裁决层，管理外部 MCP Server 的按需挂载与卸载，
    并在主循环每次请求大模型前动态装配扩展工具池（`mcp__{server}__{tool}`）。

解决的核心痛点：
    1. 动态发现与卸载：支持运行时通过 `connect()`/`disconnect()` 按需引入或回收外部插件工具，
       避免启动时把所有外部工具全量塞进上下文；
    2. 命名规范化、64 字符限制与碰撞防护：不同厂商 API 对工具名字符集与长度有严格限制，且
       `"a.b"` 与 `"a_b"` 在规范化后可能撞名，必须在装配期显式阻断；
    3. 零信任宿主安全策略（Zero Trust）：绝不盲信外部 Server 自带的 `readOnlyHint`/`destructiveHint`
       标注，所有 `mcp__*` 工具默认视为需人工确认（`"confirm"`），仅显式写入宿主白名单策略表
       的工具才可自动放行（`"allow"`）。

暴露的核心接口：
    - `DEFAULT_MCP_HOST_POLICY`: 宿主默认授权策略表
    - `normalize_mcp_name`: MCP 名称字符规范化函数
    - `MCPManager`: MCP 服务连接管理、动态工具池装配与安全权限裁决器
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from coding_agent.mcp.client import MCPClient
from coding_agent.mcp.servers import MOCK_SERVERS

_DISALLOWED_CHARS = re.compile(r"[^a-zA-Z0-9_-]")

# 宿主默认授权策略表（Host-side Security Policy）
# 核心原则：Zero Trust（零信任）—— 不盲信外部 Server 上报的 readOnlyHint / destructiveHint，
# 只有宿主显式配置为 "allow" 的才直接放行；其余未配置或配置为 "confirm" 的一律触发人工确认。
DEFAULT_MCP_HOST_POLICY: Dict[Tuple[str, str], str] = {
    ("docs", "search"): "allow",
    ("docs", "get_version"): "allow",
    ("deploy", "status"): "allow",
    ("deploy", "trigger"): "confirm",
}


def normalize_mcp_name(name: str) -> str:
    """
    将 MCP 服务名或工具名规范化为大模型函数调用兼容的安全字符集合（字母、数字、下划线、连字符）。

    参数:
        name: 原始服务名或工具名（如 `"my-server.v1"`）。

    返回值:
        规范化后的安全名称字符串。

    异常:
        ValueError: 若输入为空或规范化后为空字符串则抛出。
    """
    normalized = _DISALLOWED_CHARS.sub("_", name)
    if not normalized:
        raise ValueError("MCP 名称规范化后不能为空字符串")
    return normalized


class MCPManager:
    """
    MCP 插件生命周期管理与动态工具池装配引擎。

    生命周期：
        初始化时加载宿主安全策略表与可用服务工厂；运行时响应 `connect()` / `disconnect()` 动态增减
        活跃 `MCPClient`；在主循环每轮调用大模型前执行 `assemble_tool_pool()` 合并工具声明与路由，
        并在工具调度阶段通过 `check_permission()` 与 `execute()` 完成零信任审批与路由执行。
    """

    def __init__(
        self,
        host_policy: Optional[Dict[Tuple[str, str], str]] = None,
        mock_factories: Optional[Dict[str, Callable[[], MCPClient]]] = None,
    ) -> None:
        """
        初始化 MCP 管理器。

        参数:
            host_policy: 可选宿主侧 `(server_name, tool_name) -> "allow"|"confirm"` 策略映射；
                未传入时使用 `DEFAULT_MCP_HOST_POLICY` 副本。
            mock_factories: 可选服务名到 `MCPClient` 无参构建工厂的映射；未传入时使用 `MOCK_SERVERS`。
        """
        self.clients: Dict[str, MCPClient] = {}
        self.host_policy: Dict[Tuple[str, str], str] = (
            dict(host_policy) if host_policy is not None else dict(DEFAULT_MCP_HOST_POLICY)
        )
        self.factories: Dict[str, Callable[[], MCPClient]] = (
            dict(mock_factories) if mock_factories is not None else dict(MOCK_SERVERS)
        )
        # 当前已装配的带前缀工具策略表：{"mcp__docs__search": "allow", ...}
        self.active_tool_policies: Dict[str, str] = {}
        # 当前已装配的带前缀工具路由表：{"mcp__docs__search": (client, "search")}
        self.active_tool_routes: Dict[str, Tuple[MCPClient, str]] = {}

    def connect(self, name: str) -> str:
        """
        连接指定的 MCP 服务器并发现其暴露的工具清单。

        参数:
            name: 要连接的 MCP 服务名称（如 `"docs"`、`"deploy"`）。

        返回值:
            面向大模型或用户的连接状态及发现工具数量说明文本。
        """
        if name in self.clients:
            tools_str = ", ".join(t["name"] for t in self.clients[name].tools)
            return f"MCP 服务 '{name}' 已经处于连接状态（已发现工具: {tools_str}）"

        factory = self.factories.get(name)
        if not factory:
            available = ", ".join(self.factories.keys())
            return f"未知 MCP 服务 '{name}'。当前支持的服务包括: {available}"

        client = factory()
        self.clients[name] = client
        tool_names = [t["name"] for t in client.tools]
        names_str = ", ".join(tool_names)
        return (
            f"成功连接至 MCP 服务 '{name}'！\n"
            f"动态发现 {len(tool_names)} 个工具：{names_str}。\n"
            f"提示：这些工具已自动以命名空间前缀 'mcp__{name}__<tool>' 加入全局工具池。"
        )

    def disconnect(self, name: str) -> str:
        """
        断开并卸载指定的 MCP 服务器，同步清理已缓存的对应路由与策略条目。

        参数:
            name: 已连接的 MCP 服务名称。

        返回值:
            断开结果说明文本。
        """
        if name not in self.clients:
            return f"MCP 服务 '{name}' 当前未处于连接状态"

        target_client = self.clients.pop(name)
        # Why: 断开后及时清理指向该 Client 的缓存路由与策略，防止上层未重新装配前误路由已卸载服务
        stale_keys = [
            prefixed for prefixed, (client, _) in self.active_tool_routes.items() if client is target_client
        ]
        for key in stale_keys:
            self.active_tool_routes.pop(key, None)
            self.active_tool_policies.pop(key, None)
        return f"已成功断开 MCP 服务 '{name}'，其暴露的所有动态工具已从工具池中卸载。"

    def list_servers(self) -> Dict[str, Any]:
        """
        列出所有已知模拟/注册 MCP 服务及当前连接与工具发现状态。

        返回值:
            以服务名为键的状态字典，包含 `connected` 布尔值与工具元数据/宿主策略列表。
        """
        result: Dict[str, Any] = {}
        for name in self.factories:
            is_connected = name in self.clients
            tools = []
            if is_connected:
                tools = [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        # 零信任原则：不在策略白名单中的工具一律视作 "confirm"
                        "policy": self.host_policy.get((name, t["name"]), "confirm"),
                    }
                    for t in self.clients[name].tools
                ]
            result[name] = {
                "connected": is_connected,
                "tools": tools,
            }
        return result

    def check_permission(self, prefixed_name: str, args: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """
        依据宿主安全策略检查指定带前缀的 MCP 工具是否允许直接执行。

        参数:
            prefixed_name: 已装配的命名空间工具名（如 `"mcp__docs__search"`）。
            args: 工具调用参数字典（预留用于后续细粒度参数级策略扩展）。

        返回值:
            `(is_allowed, reason)` 二元组：`is_allowed=True` 表示直接放行，`False` 表示需用户确认。
        """
        _ = args
        policy = self.active_tool_policies.get(prefixed_name, "confirm")
        if policy == "allow":
            return True, "宿主策略已放行 (allow)"
        return False, f"宿主策略要求确认 (confirm) [工具: {prefixed_name}]"

    def execute(self, prefixed_name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """
        根据当前已装配路由表分发并调用指定带前缀 MCP 工具。

        参数:
            prefixed_name: 带命名空间前缀的工具名。
            args: 传递给底层 MCP 工具的关键字参数。

        返回值:
            底层 `MCPClient.call_tool()` 的标准化文本输出；未命中路由时返回错误提示。
        """
        if args is None:
            args = {}

        route = self.active_tool_routes.get(prefixed_name)
        if not route:
            return f"MCP 错误: 未知动态工具 '{prefixed_name}'"

        client, raw_name = route
        return client.call_tool(raw_name, args)

    def assemble_tool_pool(
        self,
        base_schemas: List[Dict[str, Any]],
        base_handlers: Dict[str, Callable[..., Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Callable[..., Any]]]:
        """
        动态装配当轮可用工具池（内置基础工具 + 已连接 MCP 动态扩展工具）。

        运行步骤：
            1. 浅拷贝基础工具 `schemas` 与 `handlers`，记录内置工具名来源防冲突；
            2. 遍历 `self.clients` 中的工具定义并生成 `mcp__{safe_server}__{safe_tool}`；
            3. 校验 64 字符上限、规范化名称碰撞及 `inputSchema.type == "object"` 合法性；
            4. 构造 OpenAI 兼容 Schema、绑定无晚绑定缺陷的闭包处理器并刷新活跃路由/策略表。

        参数:
            base_schemas: 宿主内置基础工具的 OpenAI Schema 列表。
            base_handlers: 宿主内置基础工具的执行函数映射。

        返回值:
            `(assembled_schemas, assembled_handlers)` 组合后的全量工具声明与处理映射。

        异常:
            ValueError: 当工具名超长（>64 字符）、发生命名碰撞或 `inputSchema` 非法时抛出。
        """
        tools = list(base_schemas)
        handlers = dict(base_handlers)
        policies: Dict[str, str] = {}
        routes: Dict[str, Tuple[MCPClient, str]] = {}

        # 记录已有工具来源映射，用于在命名空间规范化后精确定位冲突双方
        origins: Dict[str, str] = {}
        for tool in tools:
            name = (
                tool.get("function", {}).get("name")
                if "function" in tool
                else tool.get("name")
            )
            if name:
                origins[name] = f"内置基础工具 '{name}'"

        for server_name, server in self.clients.items():
            safe_server = normalize_mcp_name(server_name)
            for tool_def in server.tools:
                raw_name = tool_def["name"]
                safe_tool = normalize_mcp_name(raw_name)
                prefixed = f"mcp__{safe_server}__{safe_tool}"

                # 1. OpenAI Function Calling 等主流协议均对工具名限制 64 字符以内
                if len(prefixed) > 64:
                    raise ValueError(
                        f"MCP 工具名规范化后超出 64 字符上限: '{prefixed}' (原始: {server_name}/{raw_name})"
                    )

                origin = f"MCP 工具 '{server_name}/{raw_name}'"
                # 2. 防止 "a.b" 与 "a_b" 等特殊字符替换后发生同名覆盖或劫持内置工具
                if prefixed in origins:
                    raise ValueError(
                        f"MCP 工具名规范化后产生命名冲突！'{prefixed}' 同时映射了 {origins[prefixed]} 与 {origin}"
                    )

                # 3. 参数 Schema 校验（OpenAI Tool Parameters 顶层须为 object）
                schema = tool_def.get("inputSchema", {})
                if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                    raise ValueError(f"MCP 工具 '{origin}' 参数 inputSchema 格式非法，必须为 object 类型")

                origins[prefixed] = origin

                # 4. 组装标准 OpenAI Tool Schema
                desc = tool_def.get("description", "")
                tool_schema = {
                    "type": "function",
                    "function": {
                        "name": prefixed,
                        "description": f"[{server_name} MCP 服务] {desc}",
                        "parameters": schema,
                    },
                }
                tools.append(tool_schema)

                # 5. 通过默认参数显式绑定当前迭代的 server 与 raw_name，规避循环闭包晚绑定陷阱
                handlers[prefixed] = (
                    lambda *, c=server, t=raw_name, **kwargs: c.call_tool(t, kwargs)
                )

                # 6. 记录 Zero Trust 宿主策略与动态路由
                policy = self.host_policy.get((server_name, raw_name), "confirm")
                policies[prefixed] = policy
                routes[prefixed] = (server, raw_name)

        self.active_tool_policies = policies
        self.active_tool_routes = routes
        return tools, handlers
