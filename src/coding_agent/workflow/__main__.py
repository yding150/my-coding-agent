"""
__main__.py - `coding_agent.workflow` 编排原语、Schema 自愈、`review-changes` 流水线与断点续跑演示入口

用法：
    uv run python -m coding_agent.workflow
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from coding_agent.config import build_agent_paths, configure_utf8_console
from coding_agent.tools import ToolManager
from coding_agent.workflow import (
    ExecutionState,
    LocalWorkflowTask,
    MockAgentRunner,
    SimpleJsonSchema,
    WorkflowInputError,
    WorkflowJournal,
    WorkflowRegistry,
    _stable_hash,
    create_run_id,
    register_workflow_tools,
    workflow_run_lock,
)


@dataclass(frozen=True)
class _DemoRunnerOutput:
    value: Any
    tokens: int


class _DemoSelfHealRunner:
    """演示用 Runner：首次结构化调用故意返回残缺对象以展示自愈重试，其余步骤确定性响应。"""

    def __init__(self, fail_once_label: Optional[str] = None) -> None:
        self.fail_once_label = fail_once_label
        self._failed_once = False
        self.calls = 0

    def run(self, prompt: str, schema: Optional[Dict[str, Any]] = None, label: Optional[str] = None) -> _DemoRunnerOutput:
        self.calls += 1
        _ = prompt
        if label == self.fail_once_label and not self._failed_once:
            self._failed_once = True
            return _DemoRunnerOutput(value={"status": "incomplete_missing_score"}, tokens=15)

        if schema is not None:
            return _DemoRunnerOutput(
                value={"item": label or "item", "score": 95, "passed": True},
                tokens=40,
            )
        return _DemoRunnerOutput(value=f"summary:{label}", tokens=25)


class _StubRegistry:
    """用于演示 1 层 `workflow()` 嵌套与深度限制的极简注册表。"""

    def get(self, name: str):
        async def _sub(ctx: ExecutionState, args: Dict[str, Any]) -> Dict[str, Any]:
            ctx.phase("SubWorkflow")
            res = await ctx.agent(f"sub-check:{args.get('target')}", label="sub_audit")
            return {"nested_workflow": name, "sub_result": res}

        return ({"name": name, "description": "nested demo"}, _sub)


def main() -> int:
    """运行 M8.1 底层原语演示与 M8.2 `review-changes` 离线执行及断点续跑回放。"""
    configure_utf8_console()

    print("=" * 70)
    print("演示第一部分：确定性哈希、Schema 校验与 .agent/workflows 运行目录")
    print("=" * 70)

    schema_def = {
        "type": "object",
        "properties": {
            "item": {"type": "string"},
            "score": {"type": "integer"},
            "passed": {"type": "boolean"},
        },
        "required": ["item", "score", "passed"],
    }
    validator = SimpleJsonSchema(schema_def)
    ok_bad, err_bad = validator.validate({"item": "mod_a", "score": 90})
    print(f"[确定性哈希] hash('review|style') == same: {_stable_hash('review|style') == _stable_hash('review|style')}")
    print(f"[Schema 拦截示例] valid={ok_bad}, err={err_bad}")

    with tempfile.TemporaryDirectory() as tmp:
        demo_workdir = Path(tmp).resolve()
        wf_store = build_agent_paths(demo_workdir).workflow_runtime_dir
        meta = {"name": "demo-audit", "description": "Workflow primitives demo"}
        run_id = create_run_id(meta)
        print(f"[工作流日志目录] {wf_store} (run_id={run_id})")

        async def _run_pipeline(resume: bool, runner: _DemoSelfHealRunner) -> Dict[str, Any]:
            with workflow_run_lock(run_id, wf_store):
                task = LocalWorkflowTask(task_id=f"task_{run_id}", run_id=run_id, meta=meta)
                journal = WorkflowJournal(run_id=run_id, resume=resume, store_dir=wf_store)
                try:
                    ctx = ExecutionState(
                        task=task,
                        journal=journal,
                        runner=runner,
                        args={"targets": ["auth", "cache"]},
                        workflow_registry=_StubRegistry(),
                    )
                    ctx.phase("Scan")
                    ctx.log(f"开始执行工作流 (resume={resume})")

                    async def stage_scan(val: str, _orig: str, _idx: int) -> Dict[str, Any]:
                        return await ctx.agent(f"scan:{val}", schema=schema_def, label=f"scan:{val}")

                    async def stage_note(val: Dict[str, Any], orig: str, _idx: int) -> Dict[str, Any]:
                        note = await ctx.agent(f"note:{orig}:{val['score']}", label=f"note:{orig}")
                        return {**val, "note": note}

                    pipe_results = await ctx.pipeline(["auth", "cache"], stage_scan, stage_note)

                    ctx.phase("ParallelAndNest")
                    parallel_res, nested_res = await ctx.parallel(
                        [
                            lambda: ctx.agent("final-synthesis", label="synthesis"),
                            lambda: ctx.workflow("nested-check", {"target": "core"}),
                        ]
                    )
                    return {
                        "pipe": pipe_results,
                        "parallel_synthesis": parallel_res,
                        "nested": nested_res,
                        "usage": dict(task.usage),
                    }
                finally:
                    journal.close()

        print("\n" + "=" * 70)
        print("演示第二部分：首次全量执行（含 Schema 校验自愈、pipeline/parallel/workflow）")
        print("=" * 70)
        first_runner = _DemoSelfHealRunner(fail_once_label="scan:auth")
        first_out = asyncio.run(_run_pipeline(resume=False, runner=first_runner))
        print(
            f"[首次执行统计] runner实际调用={first_runner.calls}, "
            f"agents={first_out['usage']['agents']}, tokens={first_out['usage']['tokens']}"
        )

        print("\n" + "=" * 70)
        print("演示第三部分：断点续跑（resume=True 全量命中 Journal 缓存）")
        print("=" * 70)
        resume_runner = _DemoSelfHealRunner()
        resume_out = asyncio.run(_run_pipeline(resume=True, runner=resume_runner))
        print(
            f"[续跑缓存统计] runner实际调用={resume_runner.calls}, "
            f"agents={resume_out['usage']['agents']}, tokens={resume_out['usage']['tokens']}"
        )
        assert resume_runner.calls == 0 and resume_out["usage"]["agents"] == 0

        try:
            journal_chk = WorkflowJournal(run_id=run_id, resume=True, store_dir=wf_store)
            deep_ctx = ExecutionState(
                task=LocalWorkflowTask("t", run_id, meta),
                journal=journal_chk,
                runner=resume_runner,
                args={},
                depth=1,
                workflow_registry=_StubRegistry(),
            )
            asyncio.run(deep_ctx.workflow("nested-check"))
        except WorkflowInputError as exc:
            print(f"[嵌套深度护栏] 成功拦截第 2 层嵌套: {exc}")
        finally:
            journal_chk.close()

        print("\n" + "=" * 70)
        print("演示第四部分：M8.2 WorkflowRegistry + ToolManager 离线 review-changes 与续跑回放")
        print("=" * 70)
        tool_mgr = ToolManager()
        registry = WorkflowRegistry()
        mock_runner = MockAgentRunner()
        register_workflow_tools(
            tool_mgr=tool_mgr,
            registry=registry,
            runner=mock_runner,
            store_dir=wf_store,
        )
        print(tool_mgr.execute("list_workflows", {}))

        sample_diff = (
            "def login(user, pwd):\n"
            "    sql = f'SELECT * FROM users WHERE name={user}'\n"
            "    return db.execute(sql)\n"
        )
        first_json = json.loads(
            tool_mgr.execute("Workflow", {"name": "review-changes", "args": {"changes": sample_diff}})
        )
        wf_run_id = first_json["run_id"]
        print(
            f"[M8.2 review-changes 首次] run_id={wf_run_id}, status={first_json['status']}, "
            f"agents={first_json['usage']['agents']}, confirmed={first_json['result']['total_confirmed']}"
        )

        replay_json = json.loads(
            tool_mgr.execute("Workflow", {"name": "review-changes", "resume_from_run_id": wf_run_id})
        )
        print(
            f"[M8.2 review-changes 续跑] run_id={replay_json['run_id']}, "
            f"resume_agents={replay_json['usage']['agents']}, resume_tokens={replay_json['usage']['tokens']}, "
            f"confirmed={replay_json['result']['total_confirmed']}"
        )
        assert replay_json["usage"]["agents"] == 0 and replay_json["usage"]["tokens"] == 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
