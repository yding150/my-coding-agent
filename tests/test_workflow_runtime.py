"""
test_workflow_runtime.py - 工作流注册表、执行器与主循环挂载全链路单元测试集
"""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from coding_agent.config import build_agent_paths
from coding_agent.hooks import HookManager
import coding_agent.runtime as runtime_mod
from coding_agent.runtime import (
    build_system_prompt,
    create_default_tools,
    run_agent_turn,
)
from coding_agent.tools import ToolManager
from coding_agent.workflow import (
    ExecutionState,
    FINDINGS_SCHEMA,
    MockAgentRunner,
    SimpleJsonSchema,
    WorkflowAgentRunner,
    WorkflowInputError,
    WorkflowJournal,
    WorkflowRegistry,
    WorkflowTool,
    _stable_hash,
    register_workflow_tools,
    validate_meta,
)
from coding_agent.workflow.__main__ import main as workflow_demo_main


def _mock_msg(content=None, tool_calls=None):
    """构造 Mock ChatCompletionMessage 对象供主循环集成测试使用。"""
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


class TestWorkflowRuntime(unittest.TestCase):
    """测试工作流注册表、确定性哈希、结构化校验、Journal 与断点续跑（对应遗留全量单测套件）"""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.registry = WorkflowRegistry()
        self.mock_runner = MockAgentRunner()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_meta_validation(self):
        """测试工作流元数据校验（非空、slug 规则、phases 列表）"""
        valid = {"name": "code-review", "description": "Review code", "phases": ["P1", "P2"]}
        self.assertEqual(validate_meta(valid), valid)

        # 非法字符
        with self.assertRaises(WorkflowInputError):
            validate_meta({"name": "bad name!", "description": "desc"})

        # 缺少描述
        with self.assertRaises(WorkflowInputError):
            validate_meta({"name": "good-name"})

    def test_simple_json_schema(self):
        """测试轻量级结构化 Schema 验证器"""
        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "count": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "level": {"type": "string", "enum": ["A", "B"]},
            },
            "required": ["title", "count", "level"],
        }
        validator = SimpleJsonSchema(schema)

        # 正常
        ok, err = validator.validate({"title": "test", "count": 10, "level": "A", "tags": ["x"]})
        self.assertTrue(ok)
        self.assertIsNone(err)

        # 缺少必填字段
        ok, err = validator.validate({"title": "test", "level": "A"})
        self.assertFalse(ok)
        self.assertIn("缺少必填属性 'count'", err)

        # 枚举值不匹配
        ok, err = validator.validate({"title": "test", "count": 5, "level": "C"})
        self.assertFalse(ok)
        self.assertIn("不在允许的枚举列表", err)

    def test_stable_hash(self):
        """测试确定性哈希：相同内容在任何进程下哈希值绝对相同"""
        h1 = _stable_hash("hello-world")
        h2 = _stable_hash("hello-world")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, _stable_hash("hello-other"))

    def test_workflow_journal_and_caching(self):
        """测试 Journal 追加写入与缓存回放"""
        run_id = "wf_test_0123456789abcdef"
        journal1 = WorkflowJournal(run_id=run_id, resume=False, store_dir=self.temp_dir)
        key = journal1.key("agent", "audit", "check sql injection", {"type": "object"})
        journal1.record(key, {"safe": True})
        journal1.close()

        # 模拟 resume：读取已有 journal
        journal2 = WorkflowJournal(run_id=run_id, resume=True, store_dir=self.temp_dir)
        cached_val = journal2.cached(key)
        self.assertEqual(cached_val, {"safe": True})
        journal2.close()

    def test_full_review_changes_workflow_and_resume(self):
        """测试完整的 review-changes 工作流执行，以及利用 resume_from_run_id 断点续跑全部命中缓存"""
        wf_tool = WorkflowTool(store_dir=self.temp_dir, registry=self.registry)

        changes_code = (
            "def authenticate(user, password):\n"
            "    # TODO: potential security flaw here\n"
            "    query = f'SELECT * FROM users WHERE user={user}'\n"
            "    return db.execute(query)\n"
        )

        # 1. 首次全量运行
        first_run = wf_tool.run_sync(
            name="review-changes",
            runner=self.mock_runner,
            args={"changes": changes_code},
        )

        self.assertEqual(first_run["status"], "completed")
        self.assertEqual(first_run["workflow"], "review-changes")
        self.assertIn("run_id", first_run)
        first_run_id = first_run["run_id"]
        first_agents = first_run["usage"]["agents"]
        self.assertGreater(first_agents, 0)
        self.assertIn("confirmed_findings", first_run["result"])

        # 确认 output 文件与 journal 文件已生成
        output_file = self.temp_dir / f"{first_run_id}.output.json"
        journal_file = self.temp_dir / f"{first_run_id}.journal.jsonl"
        self.assertTrue(output_file.exists())
        self.assertTrue(journal_file.exists())

        # 2. 第二次带 resume_from_run_id 续跑（不传 args 时应从快照自动恢复入参）
        second_run = wf_tool.run_sync(
            name="review-changes",
            runner=self.mock_runner,
            args=None,
            resume_from_run_id=first_run_id,
        )

        self.assertEqual(second_run["status"], "completed")
        self.assertEqual(second_run["run_id"], first_run_id)
        # 核心断言：由于所有步骤均命中 Journal 缓存，实际触发新 agent 的次数为 0！
        self.assertEqual(second_run["usage"]["agents"], 0)
        self.assertEqual(second_run["usage"]["tokens"], 0)
        # 结果与第一次完全一致
        self.assertEqual(
            len(second_run["result"]["confirmed_findings"]),
            len(first_run["result"]["confirmed_findings"]),
        )

    def test_register_workflow_tools(self):
        """测试向全局 ToolManager 挂载 Workflow 与 list_workflows 工具"""
        tool_mgr = ToolManager()
        register_workflow_tools(
            tool_mgr=tool_mgr,
            registry=self.registry,
            runner=self.mock_runner,
            store_dir=self.temp_dir,
        )

        schemas = tool_mgr.get_schemas()
        names = [s["function"]["name"] for s in schemas]
        self.assertIn("Workflow", names)
        self.assertIn("list_workflows", names)

        # 执行 list_workflows
        list_res = tool_mgr.execute("list_workflows", {})
        self.assertIn("review-changes", list_res)
        self.assertIn("多维度", list_res)

        # 执行 Workflow 工具调用
        exec_res = tool_mgr.execute(
            "Workflow",
            {"name": "review-changes", "args": {"changes": "print('hello')"}},
        )
        self.assertIn("completed", exec_res)
        self.assertIn("review-changes", exec_res)


class TestWorkflowRuntimeIntegration(unittest.TestCase):
    """验证 M8.2 Workflow 工具挂载、Runner JSON 提取与主循环 `runtime.py` 全链路协同行为。"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workdir = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parent_tools_mounts_workflow_tools_while_shared_tools_and_subagent_stay_clean(self):
        """parent_tools 必须挂载 Workflow/list_workflows 并纳入 PLANNING_TOOLS，shared_tools 与子代理不得继承。"""
        parent_names = set(runtime_mod.parent_tools.list_tools())
        default_names = set(runtime_mod.default_tools.list_tools())
        shared_names = set(runtime_mod.shared_tools.list_tools())
        sub_names = set(runtime_mod.default_subagent_runner.tools.list_tools())

        for wf_tool in ("Workflow", "list_workflows"):
            self.assertIn(wf_tool, parent_names)
            self.assertIn(wf_tool, default_names)
            self.assertNotIn(wf_tool, shared_names)
            self.assertNotIn(wf_tool, sub_names)

        self.assertIn("Workflow", runtime_mod.PLANNING_TOOLS)
        self.assertEqual(
            runtime_mod.default_workflow_tool.store_dir,
            build_agent_paths(runtime_mod.WORKDIR).workflow_runtime_dir,
        )

        prompt_text = build_system_prompt(workdir=self.workdir)
        self.assertIn("Workflow(name='review-changes'", prompt_text)
        self.assertIn("resume_from_run_id", prompt_text)

    def test_workflow_agent_runner_parses_fenced_json_and_triggers_self_heal_on_garbage(self):
        """WorkflowAgentRunner 应容错提取 Markdown JSON 围栏与前后缀，乱码时交由上层自愈重试。"""
        responses = iter(
            [
                SimpleNamespace(content='好的，审查结果如下：\n```json\n{"findings": []}\n```\n祝好'),
                SimpleNamespace(content="这是无法解析的非 JSON 回复"),
                SimpleNamespace(content='{"findings": [{"title": "unused var", "severity": "low"}]}'),
            ]
        )

        runner = WorkflowAgentRunner(llm_caller=lambda **_kwargs: next(responses))
        first = runner.run("scan diff", schema=FINDINGS_SCHEMA, label="audit:style")
        self.assertEqual(first.value, {"findings": []})

        store_dir = build_agent_paths(self.workdir).workflow_runtime_dir
        journal = WorkflowJournal("wf_runner_0123456789abcdef", resume=False, store_dir=store_dir)
        try:
            import asyncio

            from coding_agent.workflow import LocalWorkflowTask

            task = LocalWorkflowTask("t", journal.run_id, {"name": "runner-test"})
            ctx = ExecutionState(task=task, journal=journal, runner=runner, args={})
            healed = asyncio.run(ctx.agent("scan diff 2", schema=FINDINGS_SCHEMA, label="audit:perf"))
            self.assertEqual(healed, {"findings": [{"title": "unused var", "severity": "low"}]})
        finally:
            journal.close()

    def test_runtime_executes_review_changes_and_resumes_under_dot_agent(self):
        """主循环应支持 list_workflows -> Workflow(review-changes) -> resume_from_run_id 零重算回放与计划计数清零。"""
        tools = create_default_tools(workdir=self.workdir, workflow_runner=MockAgentRunner())
        wf_tool = getattr(tools, "_workflow_tool")
        expected_dir = build_agent_paths(self.workdir).workflow_runtime_dir
        self.assertEqual(wf_tool.store_dir, expected_dir)

        hooks = HookManager()
        planning_state = {"rounds_since_planning": 4}
        captured_run_id = None

        step = 0

        def mock_llm_first(messages, tools):
            nonlocal step, captured_run_id
            step += 1
            if step == 1:
                return _mock_msg(tool_calls=[{"id": "wf_1", "name": "list_workflows", "arguments": {}}])
            if step == 2:
                return _mock_msg(
                    tool_calls=[
                        {
                            "id": "wf_2",
                            "name": "Workflow",
                            "arguments": {
                                "name": "review-changes",
                                "args": {"changes": "def foo(): pass"},
                            },
                        }
                    ]
                )
            wf_payload = json.loads(messages[-1]["content"])
            captured_run_id = wf_payload["run_id"]
            return _mock_msg(content=f"初次审查已完成，Run ID: {captured_run_id}")

        with redirect_stdout(io.StringIO()):
            reply1 = run_agent_turn(
                "请用工作流审查代码变更",
                tools=tools,
                hooks=hooks,
                messages=[],
                llm_caller=mock_llm_first,
                workdir=self.workdir,
                planning_state=planning_state,
                verbose=False,
            )

        self.assertIsNotNone(captured_run_id)
        self.assertIn(captured_run_id, reply1)
        # 调用 Workflow 属于 PLANNING_TOOLS，应重置未规划守卫计数
        self.assertEqual(planning_state["rounds_since_planning"], 0)
        self.assertTrue((expected_dir / f"{captured_run_id}.journal.jsonl").exists())
        self.assertTrue((expected_dir / f"{captured_run_id}.output.json").exists())

        # 第二次对话通过 resume_from_run_id 续跑，验证 0 次新 agent 调用命中全部缓存
        step2 = 0
        replay_usage = {}

        def mock_llm_resume(messages, tools):
            nonlocal step2, replay_usage
            step2 += 1
            if step2 == 1:
                return _mock_msg(
                    tool_calls=[
                        {
                            "id": "wf_resume",
                            "name": "Workflow",
                            "arguments": {
                                "name": "review-changes",
                                "resume_from_run_id": captured_run_id,
                            },
                        }
                    ]
                )
            replay_payload = json.loads(messages[-1]["content"])
            replay_usage = replay_payload["usage"]
            return _mock_msg(content="已从 Journal 缓存秒级回放审查结果。")

        with redirect_stdout(io.StringIO()):
            reply2 = run_agent_turn(
                f"请续跑 {captured_run_id}",
                tools=tools,
                hooks=hooks,
                messages=[],
                llm_caller=mock_llm_resume,
                workdir=self.workdir,
                verbose=False,
            )

        self.assertEqual(reply2, "已从 Journal 缓存秒级回放审查结果。")
        self.assertEqual(replay_usage, {"agents": 0, "tokens": 0})

    def test_workflow_demo_main_full_pipeline_runs_cleanly(self):
        """M8.2 扩充后的离线演示入口 `python -m coding_agent.workflow` 应完成四部分演示并返回 0。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = workflow_demo_main()

        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("演示第四部分：M8.2 WorkflowRegistry + ToolManager", out)
        self.assertIn("[M8.2 review-changes 首次]", out)
        self.assertIn("resume_agents=0, resume_tokens=0", out)


if __name__ == "__main__":
    unittest.main()
