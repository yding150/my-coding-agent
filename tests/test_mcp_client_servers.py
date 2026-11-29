"""
test_mcp_client_servers.py - MCP 客户端异常隔离 (`MCPClient`) 与内置模拟服务 (`MOCK_SERVERS`) 单元测试
"""

import io
import unittest
from contextlib import redirect_stdout

from coding_agent.mcp import MOCK_SERVERS, MCPClient
from coding_agent.mcp.__main__ import main as mcp_demo_main


class TestMCPClient(unittest.TestCase):
    """测试 `MCPClient` 工具定义登记校验、能力发现与异常隔离边界。"""

    def test_register_validation_rejects_invalid_definitions(self):
        """空工具名、纯空白名、非字符串名、重复定义或缺失 handler 时必须抛出 ValueError。"""
        client = MCPClient("bad_server")

        with self.assertRaises(ValueError):
            client.register([{"name": ""}], {})

        with self.assertRaises(ValueError):
            client.register([{"name": "   "}], {"   ": lambda: "x"})

        with self.assertRaises(ValueError):
            client.register([{"description": "missing name"}], {})

        with self.assertRaises(ValueError):
            client.register(
                [{"name": "dup"}, {"name": "dup"}],
                {"dup": lambda: "ok"},
            )

        with self.assertRaises(ValueError):
            client.register([{"name": "ping"}], {})

        # 失败注册不应污染已有客户端状态
        self.assertEqual(client.tools, [])

    def test_register_copies_containers_and_isolates_call_errors(self):
        """测试正常调用、未知工具提示、TypeError 缺失参数与业务 RuntimeError 的隔离收敛。"""
        source_defs = [
            {
                "name": "echo",
                "description": "Echoes input message",
                "inputSchema": {
                    "type": "object",
                    "properties": {"msg": {"type": "string"}},
                    "required": ["msg"],
                },
            },
            {
                "name": "boom",
                "description": "Raises runtime error",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]
        source_handlers = {
            "echo": lambda msg: f"Echo: {msg}",
            "boom": lambda: (_ for _ in ()).throw(RuntimeError("downstream crashed")),
        }

        client = MCPClient("isolated_server")
        client.register(source_defs, source_handlers)

        # 外部修改原列表与字典不应破坏客户端内部注册表
        source_defs.clear()
        source_handlers.clear()
        self.assertEqual(len(client.tools), 2)

        self.assertEqual(client.call_tool("echo", {"msg": "hello"}), "Echo: hello")

        unknown_res = client.call_tool("non_exist", {})
        self.assertIn("MCP 错误:", unknown_res)
        self.assertIn("不存在工具", unknown_res)

        missing_arg_res = client.call_tool("echo", None)
        self.assertIn("MCP 错误: TypeError", missing_arg_res)

        runtime_err_res = client.call_tool("boom", {})
        self.assertIn("MCP 错误: RuntimeError: downstream crashed", runtime_err_res)


class TestMockMCPServers(unittest.TestCase):
    """测试内置 `MOCK_SERVERS`（`docs` / `deploy`）工厂、工具元数据及直接调用输出。"""

    def test_mock_servers_registry_creates_independent_clients(self):
        """每次通过工厂构建的 MCPClient 应相互独立且包含经典 docs / deploy 服务。"""
        self.assertEqual(set(MOCK_SERVERS.keys()), {"docs", "deploy"})
        c1 = MOCK_SERVERS["docs"]()
        c2 = MOCK_SERVERS["docs"]()
        self.assertIsNot(c1, c2)
        self.assertEqual(c1.name, "docs")

    def test_docs_server_schema_annotations_and_calls(self):
        """验证 docs 模拟服务的只读声明（readOnlyHint）及 search / get_version 响应。"""
        docs = MOCK_SERVERS["docs"]()
        tool_map = {t["name"]: t for t in docs.tools}
        self.assertEqual(set(tool_map.keys()), {"search", "get_version"})
        self.assertTrue(tool_map["search"]["annotations"]["readOnlyHint"])
        self.assertTrue(tool_map["get_version"]["annotations"]["readOnlyHint"])
        self.assertEqual(tool_map["search"]["inputSchema"]["required"], ["query"])

        search_out = docs.call_tool("search", {"query": "Hook"})
        self.assertIn("[docs]", search_out)
        self.assertIn("Hook", search_out)

        ver_out = docs.call_tool("get_version")
        self.assertIn("[docs]", ver_out)
        self.assertIn("v2.1.0", ver_out)

        # 缺少必填参数仍被异常边界隔离
        err_out = docs.call_tool("search", {})
        self.assertIn("MCP 错误: TypeError", err_out)

    def test_deploy_server_schema_annotations_and_calls(self):
        """验证 deploy 模拟服务的只读/高危区分标注及 status / trigger 默认环境行为。"""
        deploy = MOCK_SERVERS["deploy"]()
        tool_map = {t["name"]: t for t in deploy.tools}
        self.assertEqual(set(tool_map.keys()), {"status", "trigger"})
        self.assertTrue(tool_map["status"]["annotations"]["readOnlyHint"])
        self.assertTrue(tool_map["trigger"]["annotations"]["destructiveHint"])
        self.assertEqual(
            tool_map["trigger"]["inputSchema"]["properties"]["env"]["enum"],
            ["staging", "production"],
        )

        status_out = deploy.call_tool("status", {"service": "web"})
        self.assertIn("[deploy]", status_out)
        self.assertIn("web", status_out)

        trigger_default = deploy.call_tool("trigger", {"service": "api"})
        self.assertIn("[deploy]", trigger_default)
        self.assertIn("api", trigger_default)
        self.assertIn("staging", trigger_default)

        trigger_prod = deploy.call_tool("trigger", {"service": "api", "env": "production"})
        self.assertIn("production", trigger_prod)

    def test_mcp_demo_main_runs_cleanly(self):
        """离线直连演示入口 `python -m coding_agent.mcp` 应稳定完成全部校验并输出预期信息。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = mcp_demo_main()

        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("[注册发现]", out)
        self.assertIn("[内部异常隔离]", out)
        self.assertIn("MCP 错误: ZeroDivisionError", out)
        self.assertIn("[docs.get_version]", out)
        self.assertIn("[deploy.trigger]", out)


if __name__ == "__main__":
    unittest.main()
