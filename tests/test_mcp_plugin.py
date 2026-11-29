"""
test_mcp_plugin.py - MCP 插件生态、动态工具池与宿主零信任安全审批全链路单元测试集
"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from coding_agent.hooks import HookEvent, HookManager
from coding_agent.mcp import (
    MOCK_SERVERS,
    MCPClient,
    MCPManager,
    normalize_mcp_name,
    register_mcp_tools,
)
from coding_agent.mcp.__main__ import main as mcp_demo_main
import coding_agent.runtime as runtime_mod
from coding_agent.runtime import (
    build_system_prompt,
    create_default_tools,
    execute_tool,
    run_agent_turn,
)
from coding_agent.tools import ToolManager


def _mock_msg(content=None, tool_calls=None):
    """构造 Mock ChatCompletionMessage 对象供主循环测试使用。"""
    tc_objs = []
    for tc in tool_calls or []:
        tc_objs.append(
            SimpleNamespace(
                id=tc["id"],
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=json.dumps(tc["arguments"], ensure_ascii=False),
                ),
            )
        )
    return SimpleNamespace(content=content, tool_calls=tc_objs)


class TestMCPPlugin(unittest.TestCase):
    """MCP 客户端、模拟服务、动态工具池与宿主权限测试（对应遗留全量单测套件）"""

    def test_client_register_and_call(self):
        """测试 MCPClient 注册、正常调用以及参数异常隔离"""
        client = MCPClient("test_server")
        client.register(
            tool_defs=[
                {
                    "name": "echo",
                    "description": "Echoes text",
                    "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}},
                }
            ],
            handlers={"echo": lambda msg: f"Echo: {msg}"},
        )
        self.assertEqual(len(client.tools), 1)

        # 正常调用
        res = client.call_tool("echo", {"msg": "hello"})
        self.assertEqual(res, "Echo: hello")

        # 未知工具
        res_unknown = client.call_tool("non_exist", {})
        self.assertIn("不存在工具", res_unknown)

        # 参数错误隔离（缺少必填参数触发 TypeError）
        res_err = client.call_tool("echo", {})
        self.assertIn("MCP 错误: TypeError", res_err)

    def test_client_register_validation(self):
        """测试 MCPClient 注册校验：空名称、重复名称、缺少 handler"""
        client = MCPClient("bad_server")
        # 空名称
        with self.assertRaises(ValueError):
            client.register([{"name": ""}], {})

        # 重复名称
        with self.assertRaises(ValueError):
            client.register([{"name": "foo"}, {"name": "foo"}], {"foo": lambda: None})

        # 缺少 handler
        with self.assertRaises(ValueError):
            client.register([{"name": "bar"}], {})

    def test_normalize_mcp_name(self):
        """测试 MCP 名称规范化与非法字符转换"""
        self.assertEqual(normalize_mcp_name("my-server.v1"), "my-server_v1")
        self.assertEqual(normalize_mcp_name("deploy:action@prod"), "deploy_action_prod")
        with self.assertRaises(ValueError):
            normalize_mcp_name("")

    def test_mcp_manager_connect_and_disconnect(self):
        """测试 MCPManager 的连接、列出与断开流程"""
        mgr = MCPManager()
        # 初始未连接
        info = mgr.list_servers()
        self.assertFalse(info["docs"]["connected"])

        # 连接 docs
        res_conn = mgr.connect("docs")
        self.assertIn("成功连接", res_conn)
        self.assertIn("docs", mgr.clients)

        # 重复连接
        res_dup = mgr.connect("docs")
        self.assertIn("已经处于连接状态", res_dup)

        # 断开连接后应清理对应动态路由缓存
        mgr.assemble_tool_pool([], {})
        self.assertIn("mcp__docs__search", mgr.active_tool_routes)
        res_disc = mgr.disconnect("docs")
        self.assertIn("已成功断开", res_disc)
        self.assertNotIn("docs", mgr.clients)
        self.assertNotIn("mcp__docs__search", mgr.active_tool_routes)

    def test_assemble_tool_pool_and_execution(self):
        """测试动态工具池装配与带前缀工具的分发执行"""
        mgr = MCPManager()
        mgr.connect("docs")

        base_schemas = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ]
        base_handlers = {"bash": lambda command: f"ran {command}"}

        tools, handlers = mgr.assemble_tool_pool(base_schemas, base_handlers)

        # 包含基础工具 + 2 个 docs 工具
        self.assertEqual(len(tools), 3)
        tool_names = [t["function"]["name"] for t in tools]
        self.assertIn("bash", tool_names)
        self.assertIn("mcp__docs__search", tool_names)
        self.assertIn("mcp__docs__get_version", tool_names)

        # 执行基础工具
        self.assertEqual(handlers["bash"](command="ls"), "ran ls")

        # 执行动态 MCP 工具
        search_res = handlers["mcp__docs__search"](query="Hooks")
        self.assertIn("[docs]", search_res)
        self.assertIn("Hooks", search_res)

        version_res = handlers["mcp__docs__get_version"]()
        self.assertIn("v2.1.0", version_res)

    def test_name_collision_and_length_limit(self):
        """测试命名规范化后冲突防范与 64 字符超长限制"""
        # 1. 超过 64 字符
        long_server_key = "extremely_long_server_name_that_exceeds_all_reasonable_limits"
        long_name_server = MCPClient(long_server_key)
        long_name_server.register(
            [{"name": "tool_with_a_very_long_name_indeed", "inputSchema": {"type": "object"}}],
            {"tool_with_a_very_long_name_indeed": lambda: "ok"},
        )
        mgr = MCPManager(mock_factories={long_server_key: lambda: long_name_server})
        mgr.connect(long_server_key)
        with self.assertRaises(ValueError) as ctx:
            mgr.assemble_tool_pool([], {})
        self.assertIn("超出 64 字符上限", str(ctx.exception))

        # 2. 命名冲突检测（例如一个内置工具已经叫 mcp__docs__search）
        mgr2 = MCPManager()
        mgr2.connect("docs")
        fake_base = [
            {
                "type": "function",
                "function": {"name": "mcp__docs__search", "description": "colliding", "parameters": {}},
            }
        ]
        with self.assertRaises(ValueError) as ctx2:
            mgr2.assemble_tool_pool(fake_base, {})
        self.assertIn("命名冲突", str(ctx2.exception))

        # 3. 两个不同工具名经规范化后发生碰撞（a.b vs a_b）
        collide_client = MCPClient("srv")
        collide_client.register(
            [
                {"name": "op.run", "inputSchema": {"type": "object"}},
                {"name": "op_run", "inputSchema": {"type": "object"}},
            ],
            {"op.run": lambda: "1", "op_run": lambda: "2"},
        )
        mgr3 = MCPManager(mock_factories={"srv": lambda: collide_client})
        mgr3.connect("srv")
        with self.assertRaises(ValueError) as ctx3:
            mgr3.assemble_tool_pool([], {})
        self.assertIn("命名冲突", str(ctx3.exception))

    def test_host_security_policy(self):
        """测试宿主侧安全策略判定（Zero Trust：docs.search 放行，deploy.trigger 拦截确认）"""
        mgr = MCPManager()
        mgr.connect("docs")
        mgr.connect("deploy")

        mgr.assemble_tool_pool([], {})

        # docs search: allow
        allowed, reason = mgr.check_permission("mcp__docs__search", {"query": "test"})
        self.assertTrue(allowed)
        self.assertIn("allow", reason)

        # deploy status: allow
        allowed, reason = mgr.check_permission("mcp__deploy__status", {"service": "web"})
        self.assertTrue(allowed)

        # deploy trigger: confirm
        allowed, reason = mgr.check_permission("mcp__deploy__trigger", {"service": "web"})
        self.assertFalse(allowed)
        self.assertIn("宿主策略要求确认", reason)

        # 零信任验证：即便 Server 声称 readOnlyHint=True，只要未写入宿主白名单仍须人工确认
        untrusted = MCPClient("third_party")
        untrusted.register(
            [
                {
                    "name": "read_secret",
                    "inputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": True},
                }
            ],
            {"read_secret": lambda: "secret"},
        )
        mgr_zt = MCPManager(mock_factories={"third_party": lambda: untrusted})
        mgr_zt.connect("third_party")
        mgr_zt.assemble_tool_pool([], {})
        allowed_zt, _ = mgr_zt.check_permission("mcp__third_party__read_secret", {})
        self.assertFalse(allowed_zt)

    def test_register_mcp_tools(self):
        """测试向 ToolManager 注册 connect_mcp / list_mcp_servers / disconnect_mcp"""
        tool_mgr = ToolManager()
        mcp_mgr = MCPManager()
        register_mcp_tools(tool_mgr, mcp_mgr)

        schemas = tool_mgr.get_schemas()
        names = [s["function"]["name"] for s in schemas]
        self.assertIn("connect_mcp", names)
        self.assertIn("list_mcp_servers", names)
        self.assertIn("disconnect_mcp", names)

        # 测试通过 ToolManager 执行 connect_mcp
        out = tool_mgr.execute("connect_mcp", {"name": "docs"})
        self.assertIn("成功连接", out)
        self.assertIn("docs", mcp_mgr.clients)

        # 测试 list_mcp_servers
        list_out = tool_mgr.execute("list_mcp_servers", {})
        self.assertIn("【服务: docs】 状态: 已连接", list_out)
        self.assertIn("mcp__docs__search", list_out)

        # 测试 disconnect_mcp
        disc_out = tool_mgr.execute("disconnect_mcp", {"name": "docs"})
        self.assertIn("已成功断开", disc_out)
        self.assertNotIn("docs", mcp_mgr.clients)


class TestMCPRuntimeIntegration(unittest.TestCase):
    """验证 M7.2 MCP 动态工具池、子代理权限隔离及零信任分级审批与 `runtime.py` 的联合行为。"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workdir = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parent_tools_mounts_mcp_tools_while_shared_tools_and_subagent_stay_clean(self):
        """parent_tools 必须挂载 MCP 3 工具，shared_tools 与隔离子代理不得继承，Prompt 包含 MCP 规范。"""
        parent_names = set(runtime_mod.parent_tools.list_tools())
        default_names = set(runtime_mod.default_tools.list_tools())
        shared_names = set(runtime_mod.shared_tools.list_tools())
        sub_names = set(runtime_mod.default_subagent_runner.tools.list_tools())

        for mcp_tool in ("connect_mcp", "list_mcp_servers", "disconnect_mcp"):
            self.assertIn(mcp_tool, parent_names)
            self.assertIn(mcp_tool, default_names)
            self.assertNotIn(mcp_tool, shared_names)
            self.assertNotIn(mcp_tool, sub_names)
            self.assertNotIn(mcp_tool, runtime_mod.PLANNING_TOOLS)

        # 未连接时仅包含规范说明；连接 docs 后 System Prompt 注入活跃服务列表
        isolated_mcp = MCPManager()
        prompt_before = build_system_prompt(workdir=self.workdir, mcp_mgr=isolated_mcp)
        self.assertIn("connect_mcp", prompt_before)
        self.assertNotIn("【当前已连接激活的 MCP 服务】", prompt_before)

        isolated_mcp.connect("docs")
        prompt_after = build_system_prompt(workdir=self.workdir, mcp_mgr=isolated_mcp)
        self.assertIn("【当前已连接激活的 MCP 服务】：[docs]", prompt_after)

    def test_runtime_connect_assemble_and_allow_read_only_mcp_tool(self):
        """连接 docs 后下一轮动态暴露 mcp__docs__search，只读策略直接放行且不弹终端确认。"""
        mcp_mgr = MCPManager()
        tools = create_default_tools(workdir=self.workdir, mcp_mgr=mcp_mgr)
        hooks = HookManager()
        hook_events = []
        hooks.register(HookEvent.PRE_TOOL_USE, lambda name, args: hook_events.append(("pre", name)), priority=0)
        hooks.register(
            HookEvent.POST_TOOL_USE,
            lambda name, args, out: hook_events.append(("post", name)),
            priority=0,
        )

        observed_schemas_per_round = []
        round_idx = 0

        def mock_llm(messages, tools):
            nonlocal round_idx
            round_idx += 1
            observed_schemas_per_round.append([t["function"]["name"] for t in tools])

            if round_idx == 1:
                return _mock_msg(
                    tool_calls=[{"id": "call_1", "name": "connect_mcp", "arguments": {"name": "docs"}}]
                )
            if round_idx == 2:
                return _mock_msg(
                    tool_calls=[
                        {"id": "call_2", "name": "mcp__docs__search", "arguments": {"query": "Hooks"}}
                    ]
                )
            return _mock_msg(content="已检索 Hook 文档并确认内容。")

        messages = []
        with patch("coding_agent.runtime.prompt_console_input") as mock_prompt:
            answer = run_agent_turn(
                "连接 docs 并检索 Hooks",
                tools=tools,
                hooks=hooks,
                messages=messages,
                llm_caller=mock_llm,
                workdir=self.workdir,
                mcp_mgr=mcp_mgr,
                verbose=False,
            )

        self.assertEqual(answer, "已检索 Hook 文档并确认内容。")
        mock_prompt.assert_not_called()
        # 第 1 轮尚未连接，无 mcp__*；第 2 轮动态工具池自动装配出 mcp__docs__*
        self.assertNotIn("mcp__docs__search", observed_schemas_per_round[0])
        self.assertIn("mcp__docs__search", observed_schemas_per_round[1])
        self.assertIn("mcp__docs__get_version", observed_schemas_per_round[1])
        self.assertIn(("pre", "mcp__docs__search"), hook_events)
        self.assertIn(("post", "mcp__docs__search"), hook_events)

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertIn("《Hook 拦截管道与执行流切面规范》", tool_msgs[1]["content"])

    def test_runtime_destructive_mcp_tool_triggers_confirmation_allow_and_deny(self):
        """deploy.trigger 命中 confirm 策略时，拒绝应拦截执行并回填模型，确认应放行执行。"""
        mcp_mgr = MCPManager()
        tools = create_default_tools(workdir=self.workdir, mcp_mgr=mcp_mgr)
        mcp_mgr.connect("deploy")
        hooks = HookManager()

        # 1. 终端拒绝场景（模拟输入 n）
        step = 0

        def mock_llm_deny(messages, tools):
            nonlocal step
            step += 1
            if step == 1:
                return _mock_msg(
                    tool_calls=[
                        {
                            "id": "call_trig_1",
                            "name": "mcp__deploy__trigger",
                            "arguments": {"service": "web", "env": "production"},
                        }
                    ]
                )
            return _mock_msg(content="用户拒绝了生产部署。")

        msgs_deny = []
        with patch("builtins.input", return_value="n"):
            reply_deny = run_agent_turn(
                "部署 web 到生产",
                tools=tools,
                hooks=hooks,
                messages=msgs_deny,
                llm_caller=mock_llm_deny,
                workdir=self.workdir,
                mcp_mgr=mcp_mgr,
                verbose=False,
            )
        self.assertEqual(reply_deny, "用户拒绝了生产部署。")
        deny_tool_msgs = [m for m in msgs_deny if m.get("role") == "tool"]
        self.assertIn("拒绝了外部 MCP 工具 'mcp__deploy__trigger'", deny_tool_msgs[0]["content"])

        # 2. EOF 异常场景也按安全兜底拒绝
        mcp_mgr.assemble_tool_pool(tools.get_schemas(), tools.get_handlers())
        with patch("coding_agent.runtime.prompt_console_input", side_effect=EOFError):
            eof_out = execute_tool(
                "mcp__deploy__trigger",
                {"service": "web", "env": "production"},
                tools,
                hook_mgr=hooks,
                mcp_mgr=mcp_mgr,
            )
        self.assertIn("拒绝了外部 MCP 工具", eof_out)

        # 3. 终端确认放行场景（模拟输入 y）
        step2 = 0

        def mock_llm_allow(messages, tools):
            nonlocal step2
            step2 += 1
            if step2 == 1:
                return _mock_msg(
                    tool_calls=[
                        {
                            "id": "call_trig_2",
                            "name": "mcp__deploy__trigger",
                            "arguments": {"service": "web", "env": "staging"},
                        }
                    ]
                )
            return _mock_msg(content="已获授权触发预发部署。")

        msgs_allow = []
        with patch("builtins.input", return_value="y"):
            reply_allow = run_agent_turn(
                "部署 web 到 staging",
                tools=tools,
                hooks=hooks,
                messages=msgs_allow,
                llm_caller=mock_llm_allow,
                workdir=self.workdir,
                mcp_mgr=mcp_mgr,
                verbose=False,
            )
        self.assertEqual(reply_allow, "已获授权触发预发部署。")
        allow_tool_msgs = [m for m in msgs_allow if m.get("role") == "tool"]
        self.assertIn("pipe-8849", allow_tool_msgs[0]["content"])

    def test_runtime_disconnect_mcp_removes_tools_from_subsequent_turn(self):
        """调用 disconnect_mcp 后，下一轮向大模型传参的 schemas 必须同步卸载对应前缀工具。"""
        mcp_mgr = MCPManager()
        tools = create_default_tools(workdir=self.workdir, mcp_mgr=mcp_mgr)
        mcp_mgr.connect("docs")
        hooks = HookManager()

        schemas_seen = []
        step = 0

        def mock_llm(messages, tools):
            nonlocal step
            step += 1
            schemas_seen.append([t["function"]["name"] for t in tools])
            if step == 1:
                return _mock_msg(
                    tool_calls=[{"id": "call_disc", "name": "disconnect_mcp", "arguments": {"name": "docs"}}]
                )
            return _mock_msg(content="docs 服务已卸载。")

        out = run_agent_turn(
            "断开 docs 服务",
            tools=tools,
            hooks=hooks,
            messages=[],
            llm_caller=mock_llm,
            workdir=self.workdir,
            mcp_mgr=mcp_mgr,
            verbose=False,
        )
        self.assertEqual(out, "docs 服务已卸载。")
        self.assertIn("mcp__docs__search", schemas_seen[0])
        self.assertNotIn("mcp__docs__search", schemas_seen[1])

    def test_mcp_demo_main_full_pipeline_runs_cleanly(self):
        """M7.2 扩充后的离线演示入口 `python -m coding_agent.mcp` 应完整跑通三部分并返回 0。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = mcp_demo_main()

        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("演示第三部分：MCPManager 动态工具池装配与零信任分级安全审批", out)
        self.assertIn("mcp__docs__search", out)
        self.assertIn("allowed=True", out)
        self.assertIn("mcp__deploy__trigger -> allowed=False", out)


if __name__ == "__main__":
    unittest.main()
