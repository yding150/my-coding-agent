"""
coding_agent.workflow - 确定性工作流编排运行时核心体系 (Workflow Runtime)

包含组件：
    - `ExecutionState`、`ExecutionLimits`、`LocalWorkflowTask`: 编排上下文与 6 大原语 (`agent`, `parallel`, `pipeline`, `phase`, `log`, `workflow`)
    - `WorkflowJournal`: 只追加日志与确定性 SHA-256 语义 Key 断点续跑引擎
    - `WorkflowInputError`: 工作流异常类型
    - `SimpleJsonSchema`: 结构化输出校验器
    - `WorkflowAgentRunner`、`MockAgentRunner`、`RunnerOutput`: 工作流子任务执行器
    - `WorkflowRegistry`、`validate_meta`、`workflow_review_changes`: 工作流注册表与内置多维审查脚本
    - `WorkflowTool`、`register_workflow_tools`: 运行时生命周期适配器与 `Workflow` / `list_workflows` 工具挂载
"""

from coding_agent.workflow.primitives import (
    AGENT_CAP,
    CONCURRENCY,
    MISS,
    RUN_ID_RE,
    WORKFLOW_NAME_RE,
    ExecutionLimits,
    ExecutionState,
    LocalWorkflowTask,
    SimpleJsonSchema,
    WorkflowInputError,
    WorkflowJournal,
    _stable_hash,
    create_run_id,
    validate_run_id,
    workflow_run_lock,
)
from coding_agent.workflow.registry import (
    DIMENSIONS,
    FINDINGS_SCHEMA,
    REVIEW_CHANGES_META,
    VERDICT_SCHEMA,
    WorkflowRegistry,
    validate_meta,
    workflow_review_changes,
)
from coding_agent.workflow.runner import (
    MockAgentRunner,
    RunnerOutput,
    WorkflowAgentRunner,
)
from coding_agent.workflow.tools import (
    WorkflowTool,
    register_workflow_tools,
)

__all__ = [
    "MISS",
    "AGENT_CAP",
    "CONCURRENCY",
    "WORKFLOW_NAME_RE",
    "RUN_ID_RE",
    "ExecutionLimits",
    "ExecutionState",
    "LocalWorkflowTask",
    "SimpleJsonSchema",
    "WorkflowInputError",
    "WorkflowJournal",
    "_stable_hash",
    "create_run_id",
    "validate_run_id",
    "workflow_run_lock",
    "validate_meta",
    "WorkflowRegistry",
    "REVIEW_CHANGES_META",
    "DIMENSIONS",
    "FINDINGS_SCHEMA",
    "VERDICT_SCHEMA",
    "workflow_review_changes",
    "RunnerOutput",
    "WorkflowAgentRunner",
    "MockAgentRunner",
    "WorkflowTool",
    "register_workflow_tools",
]
