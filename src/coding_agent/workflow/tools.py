"""
tools.py - 工作流工具注册器与适配执行器 (Workflow Tool Adapter)

在架构中的角色：
    连接底层 `WorkflowRegistry` + `ExecutionState` 与上层 `ToolManager` / `runtime.py`，
    统一管理工作流实例生命周期（`run_id` 分配与续跑校验、`workflow_run_lock` 抢锁、
    `WorkflowJournal` 开关、结果与快照持久化），并将 `Workflow` 与 `list_workflows` 暴露给主 Agent。

解决的核心痛点：
    1. 在主循环既有同步工具体系内安全驱动 `asyncio` 异步工作流（同时兼容外层已运行事件循环的场景，
       通过单线程执行池避免 `asyncio.run()` 嵌套报错）；
    2. 将 `<run_id>.json`、`journal.jsonl`、`output.json` 与 `.lock` 全部收拢到 `WORKFLOW_RUNTIME_DIR`
       （`.agent/workflows/`），且支持仅传 `resume_from_run_id` 自动从快照回填历史入参 `args`；
    3. 通过 `_active_runs` 维护活跃状态，供后续目标闭环（`has_running_workflows()`）感知后台编排运行态。

暴露的核心接口：
    - `WorkflowTool`: 工作流生命周期协调执行器
    - `register_workflow_tools`: 向目标 `ToolManager` 挂载 `Workflow` 与 `list_workflows` 工具
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Set

from coding_agent.config import WORKFLOW_RUNTIME_DIR
from coding_agent.tools.manager import ToolManager
from coding_agent.workflow.primitives import (
    ExecutionState,
    LocalWorkflowTask,
    WorkflowJournal,
    create_run_id,
    validate_run_id,
    workflow_run_lock,
)
from coding_agent.workflow.registry import WorkflowRegistry


class WorkflowTool:
    """工作流运行时适配执行器：管理锁、Journal 持久化、事件日志及快照产物落盘。"""

    def __init__(
        self,
        store_dir: Optional[Path] = None,
        registry: Optional[WorkflowRegistry] = None,
    ) -> None:
        """
        初始化工作流执行适配器。

        参数:
            store_dir: 运行快照与 Journal 日志目录；未传入时统一收拢至 `WORKFLOW_RUNTIME_DIR`（`.agent/workflows/`）。
            registry: 工作流脚本注册表；未传入时新建默认 `WorkflowRegistry()`。
        """
        self.store_dir: Path = Path(
            store_dir if store_dir is not None else WORKFLOW_RUNTIME_DIR
        ).resolve()
        self.registry: WorkflowRegistry = registry or WorkflowRegistry()
        self._active_runs: Set[str] = set()
        self._lock = threading.Lock()

    def has_running_workflows(self) -> bool:
        """检查当前是否有仍在运行中的工作流实例（供目标闭环延迟裁决参考）。"""
        with self._lock:
            return len(self._active_runs) > 0

    def run_sync(
        self,
        name: str,
        runner: Any,
        args: Optional[Dict[str, Any]] = None,
        resume_from_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """在同步工具调用上下文中安全驱动异步工作流协程执行并返回汇总结果。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Why: 若外层已经启动事件循环（例如测试或嵌套异步壳层），直接调 asyncio.run 会报错，
            # 改用独立工作线程启动专属事件循环隔离运行。
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self.execute(name, runner, args, resume_from_run_id),
                ).result()
        return asyncio.run(self.execute(name, runner, args, resume_from_run_id))

    async def execute(
        self,
        name: str,
        runner: Any,
        args: Optional[Dict[str, Any]] = None,
        resume_from_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        完整生命周期编排执行核心：校验元数据 -> 分配/校验 run_id -> 抢占实例锁 ->
        打开 Journal -> 运行脚本 -> 写入 `.output.json` 与 `.json` 状态快照。
        """
        meta, script_fn = self.registry.get(name)
        resume = resume_from_run_id is not None
        run_id = validate_run_id(resume_from_run_id) if resume else create_run_id(meta)
        task_id = f"task_{run_id}"

        self.store_dir.mkdir(parents=True, exist_ok=True)

        # 若断点续跑且调用方未重新传入 args，自动从已有运行快照恢复初始入参（确保 Semantic Key 一致）
        if resume:
            snapshot_path = self.store_dir / f"{run_id}.json"
            if snapshot_path.exists():
                try:
                    saved_snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
                    if not args and isinstance(saved_snap, dict) and "args" in saved_snap:
                        args = saved_snap["args"]
                except Exception:
                    pass

        print(f"\n⚡ [Workflow 编排触发] 工作流: '{name}' (Run ID: {run_id}, 断点续跑: {resume})")

        with self._lock:
            self._active_runs.add(run_id)

        try:
            with workflow_run_lock(run_id, self.store_dir):
                task = LocalWorkflowTask(task_id=task_id, run_id=run_id, meta=meta)
                task.event("task_started", run_id=run_id, workflow=name, resume=resume)

                journal = WorkflowJournal(run_id=run_id, resume=resume, store_dir=self.store_dir)
                try:
                    state = ExecutionState(
                        task=task,
                        journal=journal,
                        runner=runner,
                        args=args or {},
                        workflow_registry=self.registry,
                    )
                    snapshot_file = self.store_dir / f"{run_id}.json"
                    snapshot_file.write_text(
                        json.dumps(
                            {"name": name, "meta": meta, "args": args or {}, "status": "running"},
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    result = await script_fn(state, args or {})

                    task.status = "completed"
                    task.event(
                        "task_notification",
                        status="completed",
                        agents=task.usage["agents"],
                        tokens=task.usage["tokens"],
                    )

                    output_file = self.store_dir / f"{run_id}.output.json"
                    output_file.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                    snapshot_file.write_text(
                        json.dumps(
                            {
                                "name": name,
                                "meta": meta,
                                "args": args or {},
                                "status": "completed",
                                "usage": task.usage,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                    return {
                        "status": "completed",
                        "run_id": run_id,
                        "workflow": name,
                        "usage": task.usage,
                        "result": result,
                    }
                except Exception as exc:
                    task.status = "failed"
                    task.event("task_notification", status="failed", error=str(exc))
                    raise
                finally:
                    journal.close()
        finally:
            with self._lock:
                self._active_runs.discard(run_id)


def register_workflow_tools(
    tool_mgr: ToolManager,
    registry: WorkflowRegistry,
    runner: Any,
    store_dir: Optional[Path] = None,
) -> WorkflowTool:
    """
    向目标 `ToolManager` 挂载 `Workflow` 与 `list_workflows` 工具，返回关联的 `WorkflowTool` 适配器。
    """
    wf_tool = WorkflowTool(store_dir=store_dir, registry=registry)

    @tool_mgr.register(
        name="Workflow",
        description=(
            "启动一个保存好的可信工作流编排运行时（Workflow Runtime）。"
            "通过脚本预设流水线（支持 agent / parallel / pipeline 原语）协调多次自动化调用，具备断点续跑（resume）能力。"
            "当需要执行代码审查 (review-changes) 或标准化批量流水线时优先调用本工具。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要执行的工作流名称（如 'review-changes'）",
                },
                "args": {
                    "type": "object",
                    "description": "传递给工作流脚本的入参字典（如 {'changes': '...代码改动...'}）",
                },
                "resume_from_run_id": {
                    "type": "string",
                    "description": "可选。需要断点续跑的历史 run_id。传入后将直接重放已完成的步骤缓存，仅重试失败或未执行步骤。",
                },
            },
            "required": ["name"],
        },
    )
    def run_workflow_entry(
        name: str,
        args: Optional[Dict[str, Any]] = None,
        resume_from_run_id: Optional[str] = None,
    ) -> str:
        try:
            out = wf_tool.run_sync(
                name=name,
                runner=runner,
                args=args,
                resume_from_run_id=resume_from_run_id,
            )
            return json.dumps(out, ensure_ascii=False, indent=2)
        except Exception as exc:
            return f"Workflow 执行失败: {type(exc).__name__}: {exc}"

    @tool_mgr.register(
        name="list_workflows",
        description="列出当前系统所有已注册并可调用的工作流编排清单与各阶段说明。",
        parameters={"type": "object", "properties": {}},
    )
    def list_workflows_entry() -> str:
        workflows = registry.list_workflows()
        lines = ["=== 系统已就绪的工作流列表 ==="]
        for wf in workflows:
            phases_str = " -> ".join(wf.get("phases", []))
            lines.append(f"\n【工作流: {wf['name']}】")
            lines.append(f"  说明: {wf['description']}")
            if phases_str:
                lines.append(f"  编排阶段: {phases_str}")
        return "\n".join(lines)

    setattr(tool_mgr, "_workflow_tool", wf_tool)
    return wf_tool
