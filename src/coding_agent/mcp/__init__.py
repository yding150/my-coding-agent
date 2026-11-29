"""
coding_agent.mcp - Model Context Protocol (MCP) 外部插件与动态工具池体系

包含组件：
    - `MCPClient`: 进程内 MCP 客户端代理与调用异常隔离边界
    - `MOCK_SERVERS`: 内置模拟服务工厂集合（`"docs"`、`"deploy"`）
    - `normalize_mcp_name`: MCP 服务/工具名安全字符规范化函数
    - `DEFAULT_MCP_HOST_POLICY`: 零信任宿主侧默认授权策略表
    - `MCPManager`: MCP 服务生命周期、动态工具池装配与安全权限裁决器
    - `register_mcp_tools`: 注册 `connect_mcp` / `list_mcp_servers` / `disconnect_mcp` 工具
"""

from coding_agent.mcp.client import MCPClient
from coding_agent.mcp.manager import (
    DEFAULT_MCP_HOST_POLICY,
    MCPManager,
    normalize_mcp_name,
)
from coding_agent.mcp.servers import MOCK_SERVERS
from coding_agent.mcp.tools import register_mcp_tools

__all__ = [
    "MCPClient",
    "MOCK_SERVERS",
    "normalize_mcp_name",
    "DEFAULT_MCP_HOST_POLICY",
    "MCPManager",
    "register_mcp_tools",
]
