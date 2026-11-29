"""
test_workflow_primitives.py - M8.1 工作流 6 大原语、SimpleJsonSchema、WorkflowJournal 与运行锁单元测试
"""

import asyncio
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from coding_agent.config import WORKFLOW_RUNTIME_DIR, build_agent_paths
from coding_agent.workflow import (
    ExecutionLimits,
    ExecutionState,
    LocalWorkflowTask,
    MISS,
    SimpleJsonSchema,
    WorkflowInputError,
    WorkflowJournal,
    _stable_hash,
    create_run_id,
    validate_run_id,
    workflow_run_lock,
)
from coding_agent.workflow.__main__ import main as workflow_demo_main


@dataclass(frozen=True)
class _FakeRunnerOutput:
    value: Any
    tokens: int = 10


class _ScriptedRunner:
    """可编程工作流模型模拟器，用于验证缓存命中、并发受控与 Schema 自愈重试。"""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def run(self, prompt: str, schema: Optional[Dict[str, Any]] = None, label: Optional[str] = None):
        self.calls.append((label, prompt, schema))
        return self.handler(len(self.calls), prompt, schema, label)


class TestWorkflowPrimitives(unittest.TestCase):
    """测试工作流确定性标识、锁机制、Schema 校验、断点日志与 ExecutionState 6 大原语。"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workdir = Path(self.temp_dir.name).resolve()
        self.store_dir = build_agent_paths(self.workdir).workflow_runtime_dir

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_stable_hash_and_run_id_lifecycle(self):
        """验证 SHA-256 确定性哈希、`create_run_id` 与 `validate_run_id` 安全规则。"""
        self.assertEqual(_stable_hash("workflow-key"), _stable_hash("workflow-key"))
        self.assertNotEqual(_stable_hash("workflow-a"), _stable_hash("workflow-b"))

        run_id = create_run_id({"name": "review-changes"})
        self.assertEqual(validate_run_id(run_id), run_id)
        self.assertTrue(run_id.startswith("wf_review-changes_"))

        for bad in ("", "../escape", "wf_bad/slash_0123456789abcdef", "not_a_wf_id"):
            with self.assertRaises(WorkflowInputError):
                validate_run_id(bad)

    def test_workflow_run_lock_excludes_concurrent_reentry_and_blocks_escape(self):
        """同一 run_id 活跃时必须拒绝并发重入；释放后可再次获取；路径穿越 ID 必须拒绝。"""
        run_id = create_run_id({"name": "locktest"})
        self.assertTrue(str(self.store_dir).endswith(str(Path(".agent") / "workflows")))
        self.assertEqual(WORKFLOW_RUNTIME_DIR.name, "workflows")

        with workflow_run_lock(run_id, self.store_dir):
            self.assertTrue((self.store_dir / f"{run_id}.lock").exists())
            with self.assertRaises(WorkflowInputError):
                with workflow_run_lock(run_id, self.store_dir):
                    pass

        # 锁释放后应允许同一进程顺序重入（如 resume）
        with workflow_run_lock(run_id, self.store_dir):
            pass

        for bad_id in ("../outside", "sub/run", "a\\b"):
            with self.assertRaises(WorkflowInputError):
                with workflow_run_lock(bad_id, self.store_dir):
                    pass

    def test_simple_json_schema_validation_all_types_and_bool_guard(self):
        """测试 object/array/string/boolean/number/integer/enum 及 bool 非数字防护。"""
        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "count": {"type": "integer"},
                "score": {"type": "number"},
                "passed": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "level": {"type": "string", "enum": ["A", "B"]},
            },
            "required": ["title", "count", "passed", "level"],
        }
        validator = SimpleJsonSchema(schema)

        ok, err = validator.validate(
            {
                "title": "ok",
                "count": 3,
                "score": 9.5,
                "passed": True,
                "tags": ["x", "y"],
                "level": "A",
            }
        )
        self.assertTrue(ok)
        self.assertIsNone(err)

        # bool 不得伪装成 integer/number
        ok_bool, err_bool = validator.validate(
            {"title": "ok", "count": True, "passed": True, "level": "A"}
        )
        self.assertFalse(ok_bool)
        self.assertIn("count:", err_bool)

        # 数组元素类型错误报告精确下标
        ok_arr, err_arr = validator.validate(
            {"title": "ok", "count": 1, "passed": False, "level": "B", "tags": ["ok", 123]}
        )
        self.assertFalse(ok_arr)
        self.assertIn("tags: [1]:", err_arr)

        # 枚举值非法
        ok_enum, err_enum = validator.validate(
            {"title": "ok", "count": 1, "passed": True, "level": "C"}
        )
        self.assertFalse(ok_enum)
        self.assertIn("不在允许的枚举列表", err_enum)

    def test_workflow_journal_persistence_resume_and_corruption_guard(self):
        """验证 Journal 写入与 resume 回放、缺失日志报错及损坏行检测。"""
        run_id = "wf_journal_0123456789abcdef"

        # 未创建日志时 resume 必须报错
        with self.assertRaises(WorkflowInputError):
            WorkflowJournal(run_id=run_id, resume=True, store_dir=self.store_dir)

        j1 = WorkflowJournal(run_id=run_id, resume=False, store_dir=self.store_dir)
        k1 = j1.key("agent", "step1", "prompt-1", {"type": "object"})
        k2 = j1.key("agent", "step1", "prompt-1", {"type": "string"})
        self.assertNotEqual(k1, k2)
        self.assertIs(j1.cached(k1), MISS)
        j1.record(k1, {"answer": 42})
        j1.close()

        j2 = WorkflowJournal(run_id=run_id, resume=True, store_dir=self.store_dir)
        self.assertEqual(j2.cached(k1), {"answer": 42})
        self.assertIs(j2.cached(k2), MISS)
        j2.close()

        # 损坏的 JSON 行应被明确拦截报错
        bad_id = "wf_corrupt_0123456789abcdef"
        j_bad = WorkflowJournal(run_id=bad_id, resume=False, store_dir=self.store_dir)
        j_bad.close()
        (self.store_dir / f"{bad_id}.journal.jsonl").write_text("{broken json\n", encoding="utf-8")
        with self.assertRaises(WorkflowInputError) as ctx:
            WorkflowJournal(run_id=bad_id, resume=True, store_dir=self.store_dir)
        self.assertIn("日志文件损坏", str(ctx.exception))

    def test_execution_state_agent_schema_self_heal_and_cache_replay(self):
        """验证 agent() 首次 Schema 校验失败自愈重试、二次失败抛错与续跑命中缓存。"""
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
        run_id = create_run_id({"name": "selfheal"})
        task = LocalWorkflowTask("t1", run_id, {"name": "selfheal"})

        # 第 1 次返回错误结构，触发纠偏提示并第 2 次返回正确结果
        def heal_handler(call_idx, prompt, _schema, _label):
            if call_idx == 1:
                return _FakeRunnerOutput(value={"wrong": 1}, tokens=11)
            self.assertIn("系统校验报错提示", prompt)
            return _FakeRunnerOutput(value={"ok": True}, tokens=22)

        runner = _ScriptedRunner(heal_handler)
        journal = WorkflowJournal(run_id=run_id, resume=False, store_dir=self.store_dir)
        try:
            ctx = ExecutionState(task=task, journal=journal, runner=runner, args={})
            res = asyncio.run(ctx.agent("check health", schema=schema, label="health"))
            self.assertEqual(res, {"ok": True})
            self.assertEqual(len(runner.calls), 2)
            self.assertEqual(task.usage, {"agents": 1, "tokens": 33})
        finally:
            journal.close()

        # 同 run_id resume=True 时应 0 次调用 runner 直接回放缓存
        replay_runner = _ScriptedRunner(lambda *_args: _FakeRunnerOutput(value={"ok": False}, tokens=99))
        replay_task = LocalWorkflowTask("t2", run_id, {"name": "selfheal"})
        journal2 = WorkflowJournal(run_id=run_id, resume=True, store_dir=self.store_dir)
        try:
            ctx2 = ExecutionState(task=replay_task, journal=journal2, runner=replay_runner, args={})
            replayed = asyncio.run(ctx2.agent("check health", schema=schema, label="health"))
            self.assertEqual(replayed, {"ok": True})
            self.assertEqual(len(replay_runner.calls), 0)
            self.assertEqual(replay_task.usage, {"agents": 0, "tokens": 0})
        finally:
            journal2.close()

        # 二次校验仍失败应抛出 WorkflowInputError
        bad_run = create_run_id({"name": "doublefail"})
        bad_runner = _ScriptedRunner(lambda *_args: _FakeRunnerOutput(value="not an object", tokens=5))
        journal3 = WorkflowJournal(run_id=bad_run, resume=False, store_dir=self.store_dir)
        try:
            ctx3 = ExecutionState(
                task=LocalWorkflowTask("t3", bad_run, {"name": "doublefail"}),
                journal=journal3,
                runner=bad_runner,
                args={},
            )
            with self.assertRaises(WorkflowInputError) as ctx_err:
                asyncio.run(ctx3.agent("bad output", schema=schema, label="bad"))
            self.assertIn("二次失败", str(ctx_err.exception))
        finally:
            journal3.close()

    def test_execution_state_six_primitives_limits_and_nesting_guard(self):
        """全面验证 phase/log/agent/parallel/pipeline/workflow 六大原语及配额、嵌套深度限制。"""
        run_id = create_run_id({"name": "primitives"})
        meta = {"name": "primitives", "description": "demo"}
        task = LocalWorkflowTask("t_all", run_id, meta)
        runner = _ScriptedRunner(lambda idx, prompt, _schema, label: _FakeRunnerOutput(f"{label}:{prompt}", tokens=10))

        test_case = self

        class _FakeRegistry:
            def get(self, name: str):
                async def child(ctx: ExecutionState, args: Dict[str, Any]):
                    ctx.phase("ChildPhase")
                    val = await ctx.agent(f"child:{args['x']}", label="child_step")
                    # 子工作流处于 depth=1，再嵌套调用第 2 层必须被阻断
                    with test_case.assertRaises(WorkflowInputError):
                        await ctx.workflow("child", {"x": 2})
                    return val

                return ({"name": name}, child)

        journal = WorkflowJournal(run_id=run_id, resume=False, store_dir=self.store_dir)
        try:
            ctx = ExecutionState(
                task=task,
                journal=journal,
                runner=runner,
                args={"seed": 1},
                limits=ExecutionLimits(concurrency=4, agent_cap=20),
                workflow_registry=_FakeRegistry(),
            )

            async def _exercise():
                # 1. phase 去重 & 2. log
                ctx.phase("InitStage")
                ctx.phase("InitStage")
                ctx.log("started")

                # 3. pipeline 流式流水线
                async def s1(v, _orig, _i):
                    return await ctx.agent(f"s1:{v}", label=f"s1:{v}")

                async def s2(v, orig, _i):
                    return f"{orig}->{v}"

                pipe_out = await ctx.pipeline(["a", "b"], s1, s2)

                # 4. parallel + 5. workflow 1层嵌套
                par_out = await ctx.parallel(
                    [
                        lambda: ctx.agent("p1", label="p1"),
                        lambda: ctx.workflow("child", {"x": 99}),
                    ]
                )
                return pipe_out, par_out

            pipe_res, par_res = asyncio.run(_exercise())
            self.assertEqual(pipe_res, ["a->s1:a:s1:a", "b->s1:b:s1:b"])
            self.assertEqual(par_res, ["p1:p1", "child_step:child:99"])

            phase_events = [e for e in task.progress if e["type"] == "workflow_phase"]
            self.assertEqual([e["title"] for e in phase_events], ["InitStage", "ChildPhase"])
            log_events = [e for e in task.progress if e["type"] == "workflow_log"]
            self.assertEqual(len(log_events), 1)
            self.assertEqual(task.usage["agents"], 4)
        finally:
            journal.close()

        # 验证 AGENT_CAP 配额上限拦截
        cap_journal = WorkflowJournal(run_id=create_run_id({"name": "cap"}), resume=False, store_dir=self.store_dir)
        try:
            cap_ctx = ExecutionState(
                task=LocalWorkflowTask("t_cap", cap_journal.run_id, meta),
                journal=cap_journal,
                runner=runner,
                args={},
                limits=ExecutionLimits(concurrency=2, agent_cap=1),
            )
            asyncio.run(cap_ctx.agent("first", label="first"))
            with self.assertRaises(WorkflowInputError) as cap_err:
                asyncio.run(cap_ctx.agent("second", label="second"))
            self.assertIn("配额限制", str(cap_err.exception))
        finally:
            cap_journal.close()

    def test_workflow_primitives_demo_main_runs_cleanly(self):
        """离线演示脚本 `python -m coding_agent.workflow` 应完成首次运行、断点续跑与嵌套拦截并返回 0。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = workflow_demo_main()

        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("[Schema 拦截示例] valid=False", out)
        self.assertIn("[续跑缓存统计] runner实际调用=0, agents=0, tokens=0", out)
        self.assertIn("[嵌套深度护栏]", out)


if __name__ == "__main__":
    unittest.main()
