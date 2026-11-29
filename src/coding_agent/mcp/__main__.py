"""
__main__.py - `coding_agent.mcp` 客户端隔离、内置服务与动态工具池分级审批离线演示入口

用法：
    uv run python -m coding_agent.mcp
"""

from __future__ import annotations

from coding_agent.config import configure_utf8_console
from coding_agent.mcp import MOCK_SERVERS, MCPClient, MCPManager, register_mcp_tools
from coding_agent.tools import ToolManager


def main() -> int:
    """运行 MCPClient 异常隔离、MOCK_SERVERS 直连与 MCPManager 动态装配审批演示。"""
    configure_utf8_console()

    print("=" * 70)
    print("演示第一部分：MCPClient 工具注册校验与调用异常隔离边界")
    print("=" * 70)

    custom = MCPClient("demo_custom")
    custom.register(
        tool_defs=[
            {
                "name": "divide",
                "description": "安全整数除法演示工具",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                    "required": ["a", "b"],
                },
            }
        ],
        handlers={"divide": lambda a, b: f"{a} / {b} = {a / b}"},
    )

    print(f"[注册发现] 服务 '{custom.name}' 已注册工具: {[t['name'] for t in custom.tools]}")
    print(f"[正常调用] divide(10, 2) -> {custom.call_tool('divide', {'a': 10, 'b': 2})}")
    print(f"[缺失参数隔离] divide(a=10) -> {custom.call_tool('divide', {'a': 10})}")
    print(f"[内部异常隔离] divide(10, 0) -> {custom.call_tool('divide', {'a': 10, 'b': 0})}")
    print(f"[未知工具隔离] non_exist() -> {custom.call_tool('non_exist')}")

    print("\n" + "=" * 70)
    print("演示第二部分：内置模拟服务 MOCK_SERVERS ('docs', 'deploy') 直连")
    print("=" * 70)

    print(f"[可用模拟服务] {list(MOCK_SERVERS.keys())}")
    docs_client = MOCK_SERVERS["docs"]()
    print("\n[docs] 发现工具元数据:")
    for tool in docs_client.tools:
        print(f"  - {tool['name']}: annotations={tool.get('annotations')}")
    print(f"[docs.get_version] -> {docs_client.call_tool('get_version')}")
    print(f"[docs.search] ->\n{docs_client.call_tool('search', {'query': 'Hooks'})}")

    deploy_client = MOCK_SERVERS["deploy"]()
    print("\n[deploy] 发现工具元数据:")
    for tool in deploy_client.tools:
        print(f"  - {tool['name']}: annotations={tool.get('annotations')}")
    print(f"[deploy.status] -> {deploy_client.call_tool('status', {'service': 'api'})}")
    print(
        f"[deploy.trigger] -> "
        f"{deploy_client.call_tool('trigger', {'service': 'api', 'env': 'staging'})}"
    )

    print("\n" + "=" * 70)
    print("演示第三部分：MCPManager 动态工具池装配与零信任分级安全审批")
    print("=" * 70)

    tool_mgr = ToolManager()
    mcp_mgr = MCPManager()
    register_mcp_tools(tool_mgr, mcp_mgr)

    print("[连接 docs] ->", tool_mgr.execute("connect_mcp", {"name": "docs"}).splitlines()[0])
    print("[连接 deploy] ->", tool_mgr.execute("connect_mcp", {"name": "deploy"}).splitlines()[0])

    schemas, _ = mcp_mgr.assemble_tool_pool(tool_mgr.get_schemas(), tool_mgr.get_handlers())
    prefixed_names = [s["function"]["name"] for s in schemas if s["function"]["name"].startswith("mcp__")]
    print(f"[动态工具池] 已装配 MCP 前缀工具 ({len(prefixed_names)}): {prefixed_names}")

    allow_search, reason_search = mcp_mgr.check_permission("mcp__docs__search", {"query": "MCP"})
    allow_trigger, reason_trigger = mcp_mgr.check_permission(
        "mcp__deploy__trigger", {"service": "web", "env": "production"}
    )
    print(f"[安全策略-只读] mcp__docs__search -> allowed={allow_search}, reason={reason_search}")
    print(f"[安全策略-高危] mcp__deploy__trigger -> allowed={allow_trigger}, reason={reason_trigger}")
    print(f"[路由执行] mcp__docs__get_version -> {mcp_mgr.execute('mcp__docs__get_version')}")
    print(f"[卸载回收] -> {tool_mgr.execute('disconnect_mcp', {'name': 'deploy'})}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
