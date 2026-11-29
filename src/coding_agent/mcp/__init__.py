"""
coding_agent.mcp - Model Context Protocol (MCP) 外部插件与工具扩展体系

当前已落地组件：
    - `MCPClient`: 进程内 MCP 客户端代理与调用异常隔离边界
    - `MOCK_SERVERS`: 内置模拟服务工厂集合（`"docs"` 只读检索与 `"deploy"` 运维部署）

后续节点规划：
    - `MCPManager`、`normalize_mcp_name`、`DEFAULT_MCP_HOST_POLICY`、`register_mcp_tools`
      将在动态工具池装配与宿主零信任安全审批阶段迁入并接入 `runtime.py`。
"""

from coding_agent.mcp.client import MCPClient
from coding_agent.mcp.servers import MOCK_SERVERS

__all__ = [
    "MCPClient",
    "MOCK_SERVERS",
]
