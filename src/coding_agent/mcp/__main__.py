"""
__main__.py - `coding_agent.mcp` 底层客户端异常隔离与内置模拟服务离线演示入口

用法：
    uv run python -m coding_agent.mcp
"""

from __future__ import annotations

from coding_agent.config import configure_utf8_console
from coding_agent.mcp import MOCK_SERVERS, MCPClient


def main() -> int:
    """运行 MCPClient 注册校验、异常隔离边界与内置 MOCK_SERVERS 直连演示。"""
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
