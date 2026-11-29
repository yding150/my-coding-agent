"""
servers.py - 内置模拟外部 MCP 服务器集合（Mock MCP Servers）

在架构中的角色：
    为 `coding_agent.mcp` 提供无需真实外部进程（stdio/SSE）即可开箱即用的标准化模拟
    MCP Server 工厂，便于单元测试、离线演示以及未接入外挂环境时验证动态工具挂载流程。

解决的核心痛点：
    真实 MCP Server 依赖外部进程环境与网络/密钥配置，不适合作为底层框架测试与离线验证前置条件。
    本模块内建 `docs`（只读查询）与 `deploy`（含只读状态与破坏性触发）两组经典服务，
    完整模拟工具的 `inputSchema` 与协议级 `annotations`（`readOnlyHint` / `destructiveHint`）。

暴露的常量/工厂：
    - `MOCK_SERVERS`: 服务名到 `MCPClient` 构建工厂的映射字典（包含 `"docs"`、`"deploy"`）。
"""

from __future__ import annotations

from typing import Callable, Dict

from coding_agent.mcp.client import MCPClient


def _mock_server_docs() -> MCPClient:
    """
    构建模拟文档查询服务（Docs MCP Server）。

    暴露工具：
        - `search`: 文档关键词检索（`readOnlyHint=True`）
        - `get_version`: 获取文档系统 API 版本号（`readOnlyHint=True`）

    返回值:
        已注册上述只读文档工具的 `MCPClient` 实例。
    """
    server = MCPClient("docs")
    server.register(
        tool_defs=[
            {
                "name": "search",
                "description": "在技术文档库中检索关键词或主题",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "要搜索的技术关键词或问题",
                        }
                    },
                    "required": ["query"],
                },
                "annotations": {"readOnlyHint": True},
            },
            {
                "name": "get_version",
                "description": "获取当前文档系统的 API 规范与文档版本号",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                },
                "annotations": {"readOnlyHint": True},
            },
        ],
        handlers={
            "search": lambda query: (
                f"[docs] 检索关键词 '{query}' 找到 3 条匹配文档：\n"
                f"1. 《Hook 拦截管道与执行流切面规范》 (ID: doc_001)\n"
                f"2. 《上下文四步压缩算法白皮书》 (ID: doc_002)\n"
                f"3. 《Agent Teams 协同协议与任务认领》 (ID: doc_003)"
            ),
            "get_version": lambda: "[docs] 文档服务运行正常，当前文档系统 API 版本: v2.1.0",
        },
    )
    return server


def _mock_server_deploy() -> MCPClient:
    """
    构建模拟服务部署与运维系统（Deploy MCP Server）。

    暴露工具：
        - `status`: 查询微服务运行状态（`readOnlyHint=True`）
        - `trigger`: 触发微服务自动化部署流水线（`destructiveHint=True`）

    返回值:
        已注册运维状态与部署工具的 `MCPClient` 实例。
    """
    server = MCPClient("deploy")
    server.register(
        tool_defs=[
            {
                "name": "status",
                "description": "查看指定微服务在生产/预发集群中的部署状态",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "description": "要查询的服务名称（如 web, api, worker）",
                        }
                    },
                    "required": ["service"],
                },
                "annotations": {"readOnlyHint": True},
            },
            {
                "name": "trigger",
                "description": "触发指定微服务的自动化部署流水线（破坏性操作）",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "description": "要部署的服务名称",
                        },
                        "env": {
                            "type": "string",
                            "enum": ["staging", "production"],
                            "description": "目标部署环境，默认为 staging",
                        },
                    },
                    "required": ["service"],
                },
                # 注意：annotations 仅是 Server 侧声明提示；Zero Trust 宿主仍会在上层通过独立策略表裁决
                "annotations": {"destructiveHint": True},
            },
        ],
        handlers={
            "status": lambda service: f"[deploy] 服务 '{service}' 状态: 运行正常 (版本: v1.4.2, 副本数: 3/3, 健康度: 100%)",
            "trigger": lambda service, env="staging": (
                f"[deploy] 已触发服务 '{service}' 部署到环境 '{env}' (流水线 ID: pipe-8849)"
            ),
        },
    )
    return server


# 支持的模拟 MCP 服务工厂映射表（每次调用工厂均返回独立的新客户端实例）
MOCK_SERVERS: Dict[str, Callable[[], MCPClient]] = {
    "docs": _mock_server_docs,
    "deploy": _mock_server_deploy,
}
