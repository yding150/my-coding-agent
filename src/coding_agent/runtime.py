"""
runtime.py - Coding Agent 单 Agent 主循环驱动引擎（已集成 M2~M9.2 全套运行时与 Goal 自驱动闭环）

架构角色：
    连接“大模型大脑 (`coding_agent.llm`)”、“本地工具手脚 (`coding_agent.tools`)”、
    “生命周期切面门禁 (`coding_agent.hooks`)”、“按需专业技能 (`coding_agent.skills`)”、
    “双轨计划系统 (`coding_agent.tasks`: 会话 Todo + 持久 DAG 任务图)”、“四步上下文压缩 (`coding_agent.context`)”、
    “跨会话持久记忆 (`coding_agent.memory`)”、“双轨代理 (`coding_agent.subagent` + `coding_agent.teams`)”、
    “异步后台任务 (`coding_agent.background`)”、“Cron 定时调度及并发唤醒 (`coding_agent.cron`)”、
    “MCP 外部插件与零信任动态工具池 (`coding_agent.mcp`)”、“确定性工作流编排 (`coding_agent.workflow`)”
    以及“目标自驱动闭环与独立评估器 (`coding_agent.goal`)”的核心驱动引擎。

解决的核心痛点：
    1. 将大模型纯文本对话升级为“思考 -> 切面审批/执行工具 -> 观察真实输出 -> 总结回复”的多轮闭环；
    2. 通过 `SkillLoader` 两层加载机制在不撑爆 System Prompt 的前提下赋予 Agent 领域专家技能；
    3. 通过双轨计划（`todo_write` 内存清单 + `.agent/tasks/` 持久 DAG 任务依赖图）与 `rounds_since_planning` 守卫对抗长链条思维漂移；
    4. 通过 `ContextCompactor` 四步压缩与 `reactive_compact` 防止上下文超限崩溃，支持 `compact` 主动归档至 `.agent/transcripts/`；
    5. 通过 `MemoryManager` 在会话启动前按需召回 `.agent/memory/` 历史偏好并在结束时提炼落盘；
    6. 通过 `shared_tools` / `parent_tools` 工具分层与 `SubagentRunner`，让主代理经 `task` 外包探索且隔离上下文噪音、杜绝递归套娃；
    7. 通过 `BackgroundTaskManager` 将耗时命令非阻塞派发到后台线程执行，并在后续推理轮次前合法注入 `<task_notification>`；
    8. 通过 `CronSchedulerManager`、`agent_lock` 互斥锁与 `cron_scheduler_loop`/`queue_processor_loop` 实现定时唤醒与防竞态；
    9. 通过 `MessageBus` + `TeamProtocols` + `TeamManager` 启动常驻队友并在 `queue_processor_loop` 中消费 Lead 收件箱自动唤醒；
    10. 通过 `MCPManager.assemble_tool_pool()` 每轮动态拼接 `mcp__*` 工具并实施零信任分级人工审批；
    11. 通过 `WorkflowRegistry` + `WorkflowTool` 暴露确定性并发工作流流水线并支持 `.agent/workflows/` 断点续跑；
    12. 通过 `/goal` 与 `GoalController` 在退出边界触发无工具防注入独立评估器，阻止虚报早退并自动续轮推进直到目标达成；
    13. 严格遵守 OpenAI `assistant(tool_calls)` 与 `tool(tool_call_id)` 的消息配对协议，并受 `MAX_AGENT_TURNS` 保护。

暴露的核心接口：
    - `build_system_prompt`: 生成绑定工作区、轻量技能目录、Goal/工作流/MCP/双轨计划/代理规范、后台定时指引及召回记忆的系统提示词
    - `create_shared_tools` / `create_default_*` (`subagent_runner`, `task_store`, `bg_manager`, `cron_manager`, `bus`, `protocols`, `team_manager`, `mcp_manager`, `workflow_registry`, `workflow_runner`, `goal_evaluator`, `goal_controller`, `tools`, `hooks`, `compactor`, `memory_manager`)
    - `shared_tools` / `parent_tools` / `default_tools` / `BG_MANAGER` / `CRON_MANAGER` / `BUS` / `PROTOCOLS` / `TEAM_MGR` / `MCP_MGR` / `WORKFLOW_REGISTRY` / `WORKFLOW_RUNNER` / `WF_TOOL_ADAPTER` / `GOAL_EVALUATOR` / `GOAL_CONTROLLER`
    - `agent_lock` / `RUNTIME_STOP` / `runtime_threads` / `last_session_result` / `format_team_events` / `cron_scheduler_loop` / `queue_processor_loop` / `start_runtime_threads` / `stop_runtime_threads`
    - `execute_tool`: 经由 `PreToolUse` / `PostToolUse` 切面与 MCP 零信任审批包装的安全工具执行函数
    - `run_agent_turn`: 执行单次用户输入（含 `/goal`）、定时唤醒或团队事件驱动的多轮闭环
    - `create_session_messages` / `session_messages` / `default_*`
"""

from __future__ import annotations

import json
import threading
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from coding_agent.background import BackgroundTaskManager, register_background_tools
from coding_agent.config import (
    GOAL_BLOCK_CAP,
    GOAL_EVALUATOR_MODEL_ID,
    MAILBOX_DIR,
    MAX_AGENT_TURNS,
    MEMORY_DIR,
    SCHEDULED_TASKS_FILE,
    SKILLS_DIR,
    TASKS_DIR,
    TOOL_RESULTS_DIR,
    TRANSCRIPT_DIR,
    WORKDIR,
    WORKFLOW_RUNTIME_DIR,
    build_agent_paths,
    configure_utf8_console,
    prompt_console_input,
)
from coding_agent.context import ContextCompactor
from coding_agent.cron import CronSchedulerManager, register_cron_tools
from coding_agent.goal import (
    CLEAR_ALIASES,
    GoalController,
    PromptGoalEvaluator,
    SessionResult,
    register_goal_tools,
)
from coding_agent.hooks import HookEvent, HookManager, register_default_hooks
from coding_agent.hooks.builtins import turn_tool_summary_scope
from coding_agent.llm import assistant_message_to_dict, call_llm, parse_tool_arguments
from coding_agent.mcp import MCPManager, register_mcp_tools
from coding_agent.memory import MemoryManager
from coding_agent.skills import SkillLoader, register_skill_tools
from coding_agent.subagent import SubagentRunner, register_subagent_tools
from coding_agent.tasks import (
    TaskStore,
    TodoManager,
    register_task_tools,
    register_todo_tools,
)
from coding_agent.teams import MessageBus, TeamManager, TeamProtocols, register_team_tools
from coding_agent.tools import ToolManager, register_core_tools
from coding_agent.workflow import (
    WorkflowAgentRunner,
    WorkflowRegistry,
    WorkflowTool,
    register_workflow_tools,
)

configure_utf8_console()

# 默认技能加载器、双轨计划管理器、后台与定时调度器、团队协同基础设施、压缩器、记忆管理器与并发控制原语
default_skill_loader: SkillLoader = SkillLoader(SKILLS_DIR)
default_todo_mgr: TodoManager = TodoManager()
default_task_store: TaskStore = TaskStore(TASKS_DIR, workdir=WORKDIR)
default_bg_manager: BackgroundTaskManager = BackgroundTaskManager(workdir=WORKDIR)
BG_MANAGER: BackgroundTaskManager = default_bg_manager
default_cron_manager: CronSchedulerManager = CronSchedulerManager(
    workdir=WORKDIR,
    durable_file=SCHEDULED_TASKS_FILE,
)
CRON_MANAGER: CronSchedulerManager = default_cron_manager
default_bus: MessageBus = MessageBus(workdir=WORKDIR, mailbox_dir=MAILBOX_DIR)
BUS: MessageBus = default_bus
default_protocols: TeamProtocols = TeamProtocols()
PROTOCOLS: TeamProtocols = default_protocols
default_team_manager: TeamManager = TeamManager(
    bus=default_bus,
    task_store=default_task_store,
    protocols=default_protocols,
    workdir=WORKDIR,
)
TEAM_MGR: TeamManager = default_team_manager
default_mcp_manager: MCPManager = MCPManager()
MCP_MGR: MCPManager = default_mcp_manager
default_workflow_registry: WorkflowRegistry = WorkflowRegistry()
WORKFLOW_REGISTRY: WorkflowRegistry = default_workflow_registry
default_workflow_runner: WorkflowAgentRunner = WorkflowAgentRunner()
WORKFLOW_RUNNER: WorkflowAgentRunner = default_workflow_runner
default_goal_evaluator: PromptGoalEvaluator = PromptGoalEvaluator(model=GOAL_EVALUATOR_MODEL_ID)
GOAL_EVALUATOR: PromptGoalEvaluator = default_goal_evaluator
default_goal_controller: GoalController = GoalController(
    evaluator=default_goal_evaluator,
    block_cap=GOAL_BLOCK_CAP,
)
GOAL_CONTROLLER: GoalController = default_goal_controller
default_compactor: ContextCompactor = ContextCompactor(TRANSCRIPT_DIR, TOOL_RESULTS_DIR)
default_memory_mgr: MemoryManager = MemoryManager(MEMORY_DIR, workdir=WORKDIR)
# Why: 前台用户输入、后台 Cron 消费者与 Lead 团队事件线程共享 session_messages，
# 采用 RLock 允许同一线程内（例如 cli 外层与 run_agent_turn 内部）安全重入，同时跨线程严格互斥。
agent_lock: threading.RLock = threading.RLock()
RUNTIME_STOP: threading.Event = threading.Event()
runtime_threads: List[threading.Thread] = []
session_messages: List[Dict[str, Any]] = []
last_session_result: Optional[SessionResult] = None
rounds_since_planning: int = 0
PLANNING_GUARD_THRESHOLD: int = 5
# 规划与任务分解类工具（调用 Todo、持久 DAG 任务图、Subagent、团队队友或确定性工作流均视为主动推进计划）
PLANNING_TOOLS: tuple[str, ...] = (
    "todo_write",
    "task",
    "create_task",
    "update_task",
    "claim_task",
    "complete_task",
    "spawn_teammate",
    "Workflow",
)


def build_system_prompt(
    workdir: Optional[Path] = None,
    skill_loader: Optional[SkillLoader] = None,
    relevant_memories: str = "",
    mcp_mgr: Optional[MCPManager] = None,
) -> str:
    """
    构建包含工作区约束、第一层轻量技能目录、规划规范、MCP 外部插件规范、压缩说明与历史相关记忆的系统提示词。

    :param workdir: 当前绑定的沙箱工作区路径，默认使用 `WORKDIR`。
    :param skill_loader: 技能加载器实例，默认使用 `default_skill_loader`。
    :param relevant_memories: 本轮按需召回的相关跨会话记忆 JSON 字符串（空串时不追加段落）。
    :param mcp_mgr: 可选 MCP 插件管理器，用于注入已连接活跃服务摘要；默认使用 `default_mcp_manager`。
    :return: 完整的系统提示词文本。
    """
    base = (workdir or WORKDIR).resolve()
    active_loader = skill_loader if skill_loader is not None else default_skill_loader
    active_mcp = mcp_mgr if mcp_mgr is not None else default_mcp_manager

    mcp_lines = [
        "【MCP (Model Context Protocol) 外部插件工具调用规范】：",
        "1. 按需连接：系统支持 `docs`（技术文档查询）与 `deploy`（服务部署运维）等外部 MCP 插件（可用 `list_mcp_servers` 查看）；",
        "2. 自动挂载：调用 `connect_mcp(name)` 连接成功后，外部工具将在下一轮自动以命名空间前缀 `mcp__{server}__{tool}` 加入当前可用工具集；用完可用 `disconnect_mcp(name)` 卸载回收。",
    ]
    if active_mcp.clients:
        connected_names = ", ".join(active_mcp.clients.keys())
        mcp_lines.append(f"【当前已连接激活的 MCP 服务】：[{connected_names}]")
    mcp_section = "\n".join(mcp_lines)
    workflow_section = (
        "【工作流编排运行时规范 (Workflow Runtime Rules)】：\n"
        "“模型决定单步，脚本决定编排”——当面对标准化、多阶段、高并发审查或可复现流水线任务时，优先使用 `Workflow` 与 `list_workflows` 工具！\n"
        "1. 脚本化流水线：无需在主循环逐轮协调，调用 `Workflow(name='review-changes', args={'changes': ...})` 即可在受信任编排运行时内并发执行多维审查与对抗核验；\n"
        "2. 确定性断点续跑：所有步骤日志持久化于 `.agent/workflows/`，传入历史 `resume_from_run_id` 可直接命中缓存回放，免去重复开销。"
    )
    goal_section = (
        "【目标自驱动闭环规范 (Goal Loop Rules)】：\n"
        "“模型不再调用工具，只代表这一轮想停；目标是否完成，再交给独立判断器。”\n"
        "1. 务实汇报：每次执行测试、编译、校验或修复命令后，必须在对话中明确报告完整命令与实际输出/退出码（如 `exit_code=0`）；\n"
        "2. 严禁口头谎报：独立评估器只读对话事实且没有任何工具权限，仅凭确凿日志与退出码判断，禁止仅口头声称“已经修好”而缺少运行验证凭证；\n"
        "3. 自动纠错续轮：若独立评估器判定未满足并被 Stop Hook 拦截退回，系统会将缺少证据的反馈注回对话，必须继续调用工具排查验证；\n"
        "4. 只读查询边界：你可通过只读工具 `goal_status` 查看当前活跃目标及驳回反馈；验收目标仅由用户通过 `/goal` 命令设立或清除，模型无权自设或篡改。"
    )

    sections = [
        (
            f"你是一个位于工作区 {base} 的务实 Coding Agent（编程助手）。\n"
            f"你可以使用内置工具读写文件、搜索目录、执行命令行指令、维护双轨计划（会话待办与持久 DAG 任务图）、压缩长上下文、按需加载专业技能，并通过 `task` 委派一次性隔离子代理、连接 MCP 外部插件或调用 `Workflow` 确定性编排流水线来解决用户的工程问题。\n\n"
            f"【可用专业技能目录（轻量元数据）】：\n"
            f"{active_loader.catalog()}\n\n"
            f"【双轨计划分工规范 (Two-Tier Planning Rules)】：\n"
            f"1. 计划第一轨·轻量会话待办（`todo_write`）：纯内存整表覆盖更新，适合当前会话内 3~8 步短期步骤跟踪，防止长工具链思维漂移；\n"
            f"2. 计划第二轨·持久 DAG 任务图（`create_task` / `update_task` / `list_tasks` / `get_task` / `claim_task` / `complete_task`）：持久化保存于 `.agent/tasks/`，适合多阶段依赖编排与跨会话断点恢复；必须严格走两阶段建图——先 `create_task` 获取真实 `task_xxxxxxxx` ID，再 `update_task(task_id, addBlockedBy)` 建立依赖边，随后 `claim_task` 认领与 `complete_task` 完成解锁下游。\n\n"
            f"【双轨代理分工与团队协同规范 (Dual-Track Delegation & Team Rules)】：\n"
            f"1. 代理第一轨·一次性隔离子代理（`task`）：针对单点探索、目录摸底或大文件只读检索，同步运行且中间噪声彻底隔离，仅返回精炼摘要；\n"
            f"2. 代理第二轨·持久化多 Agent 团队（`spawn_teammate` / `send_message` / `request_plan` / `approve_plan` / `request_shutdown` / `list_teammates` / `read_inbox`）："
            f"面对跨模块长期并行工程，应先向用户简述分工方案并等待用户批准后再调用 `spawn_teammate`；收到队友的 `plan_approval_request` 时须调用 `approve_plan` 放行或驳回；"
            f"严禁在主循环使用 `Start-Sleep` 忙等，也严禁用 `read_file` 或 Shell 直接读取 `.agent/mailboxes/`（请使用 `read_inbox` 或等待系统在轮次间自动注入收件箱）；"
            f"若已在当前轮次内完成审批、核验与关机，请仅输出一次最终总结；当因 `[Team events 团队动态事件]` 被后台唤醒且仅包含 `shutdown_response`（关机下线）或 `idle_notification`（状态就绪）、无新增业务结果时，只需一句话简短确认状态即可，不要重复输出已汇报过的完整任务总结。\n\n"
            f"{goal_section}\n\n"
            f"{workflow_section}\n\n"
            f"{mcp_section}\n\n"
            f"【基本工作准则】：\n"
            f"1. 行动优先：查看文件、列目录、修改代码或验证结果时，直接调用工具获取真实信息，不要凭空猜测；\n"
            f"2. 规划防漂移：面对多步骤复杂任务，按上述双轨分工选择 `todo_write` 或持久 DAG 任务图管理进度，保持焦点不偏离目标；\n"
            f"3. 隔离子代理调研：遇到需要大范围检索、探索目录结构或读取多份文件的独立子任务，优先调用 `task` 委派一次性子代理在隔离上下文中处理，仅回收精炼摘要；\n"
            f"4. 异步后台命令：运行耗时较长的构建、测试或服务命令时，调用 `run_shell(..., run_in_background=true)` 立即拿到 `bg_xxxx` 并继续并行工作，可用 `check_bg_task` / `list_bg_tasks` / `kill_bg_task` 管理，任务完成后系统会自动注入 `<task_notification>` 通知；\n"
            f"5. 定时调度唤醒：当需要周期巡检或定时延迟执行任务时，可通过 `schedule_cron` / `list_crons` / `cancel_cron` 管理五段式 Unix Cron 任务（持久化于 `.agent/scheduled_tasks.json`），到期且会话空闲时系统将自动唤醒执行；\n"
            f"6. 按需加载技能：若任务命中上方某项专业技能领域，请先调用 `load_skill` 读取完整操作规范后再执行；\n"
            f"7. 上下文管理：遇到包含 `[Compacted]` 或 `[Emergency Compact]` 的历史压缩通知时，专注当前最新目标；上下文过长时可调用 `compact` 归档历史；\n"
            f"8. 路径约束：所有文件操作均相对于工作区 {base} 进行；\n"
            f"9. 实事求是：若工具返回报错，请根据错误信息调整参数重试，并在最终回答中如实汇报结果。"
        )
    ]

    if relevant_memories:
        sections.append(
            "【历史跨会话记忆（自动激活）】：\n"
            "以下是与当前任务高度相关的历史知识与用户偏好，请优先遵循：\n"
            f"{relevant_memories}"
        )

    return "\n\n".join(sections)


def create_default_compactor(
    transcript_dir: Optional[Path] = None,
    tool_results_dir: Optional[Path] = None,
) -> ContextCompactor:
    """创建绑定 `.agent/transcripts` 与 `.agent/tool-results` 的 `ContextCompactor` 实例。"""
    return ContextCompactor(
        transcript_dir=transcript_dir or TRANSCRIPT_DIR,
        tool_results_dir=tool_results_dir or TOOL_RESULTS_DIR,
    )


def create_default_memory_manager(
    memory_dir: Optional[Path] = None,
    workdir: Optional[Path] = None,
    llm_caller: Optional[Callable[..., Any]] = None,
) -> MemoryManager:
    """创建绑定 `.agent/memory` 的 `MemoryManager` 实例。"""
    base = (workdir or WORKDIR).resolve()
    return MemoryManager(
        memory_dir=memory_dir or MEMORY_DIR,
        workdir=base,
        llm_caller=llm_caller,
    )


def create_shared_tools(
    workdir: Optional[Path] = None,
    skill_loader: Optional[SkillLoader] = None,
    todo_mgr: Optional[TodoManager] = None,
) -> ToolManager:
    """
    创建共享基础工具集 `shared_tools`（5 大核心工具 + `load_skill` + `todo_write`）。

    Why:
        将基础工具与父循环专属工具（`compact`、`task` 等）显式分层拆开，既让一次性子代理与
        后续持久队友可以安全克隆 `shared_tools` 而不会继承递归委派或会话压缩工具，
        也便于父代理在此基础上增量挂载控制工具。
    """
    target_workdir = workdir or WORKDIR
    manager = register_core_tools(ToolManager(), workdir=target_workdir)
    active_loader = skill_loader if skill_loader is not None else default_skill_loader
    active_todo = todo_mgr if todo_mgr is not None else default_todo_mgr
    register_skill_tools(manager, active_loader)
    register_todo_tools(manager, active_todo)
    return manager


def create_default_task_store(
    workdir: Optional[Path] = None,
    tasks_dir: Optional[Path] = None,
) -> TaskStore:
    """创建并绑定目标工作区 `.agent/tasks/` 的持久化 DAG 任务图存储器。"""
    target_workdir = (workdir or WORKDIR).resolve()
    target_dir = tasks_dir if tasks_dir is not None else build_agent_paths(target_workdir).tasks_dir
    return TaskStore(directory=target_dir, workdir=target_workdir)


def create_default_bg_manager(workdir: Optional[Path] = None) -> BackgroundTaskManager:
    """创建并绑定目标工作区的异步后台任务管理器（`BackgroundTaskManager`）。"""
    target_workdir = (workdir or WORKDIR).resolve()
    return BackgroundTaskManager(workdir=target_workdir)


def create_default_cron_manager(
    workdir: Optional[Path] = None,
    durable_file: Optional[Path] = None,
) -> CronSchedulerManager:
    """创建并绑定目标工作区 `.agent/scheduled_tasks.json` 的定时调度管理器。"""
    target_workdir = (workdir or WORKDIR).resolve()
    return CronSchedulerManager(workdir=target_workdir, durable_file=durable_file)


def create_default_bus(
    workdir: Optional[Path] = None,
    mailbox_dir: Optional[Path | str] = None,
) -> MessageBus:
    """创建并绑定目标工作区 `.agent/mailboxes/` 的异步 JSONL 邮箱总线。"""
    target_workdir = (workdir or WORKDIR).resolve()
    target_mailbox = (
        mailbox_dir if mailbox_dir is not None else build_agent_paths(target_workdir).mailbox_dir
    )
    return MessageBus(workdir=target_workdir, mailbox_dir=target_mailbox)


def create_default_protocols() -> TeamProtocols:
    """创建默认团队控制协议与计划审批闸门管理器。"""
    return TeamProtocols()


def create_default_team_manager(
    workdir: Optional[Path] = None,
    bus: Optional[MessageBus] = None,
    task_store: Optional[TaskStore] = None,
    protocols: Optional[TeamProtocols] = None,
    llm_caller: Optional[Callable[..., Any]] = None,
) -> TeamManager:
    """创建并绑定工作区消息总线、任务图与控制协议的团队管理器。"""
    target_workdir = (workdir or WORKDIR).resolve()
    active_bus = bus if bus is not None else create_default_bus(workdir=target_workdir)
    active_store = task_store if task_store is not None else create_default_task_store(workdir=target_workdir)
    active_protocols = protocols if protocols is not None else create_default_protocols()
    return TeamManager(
        bus=active_bus,
        task_store=active_store,
        protocols=active_protocols,
        workdir=target_workdir,
        llm_caller=llm_caller,
    )


def create_default_mcp_manager(
    host_policy: Optional[Dict[tuple[str, str], str]] = None,
    mock_factories: Optional[Dict[str, Callable[[], Any]]] = None,
) -> MCPManager:
    """创建默认 MCP 插件与动态工具池管理器实例。"""
    return MCPManager(host_policy=host_policy, mock_factories=mock_factories)


def create_default_workflow_registry() -> WorkflowRegistry:
    """创建默认受信任工作流脚本注册表（内置 `review-changes` 流水线）。"""
    return WorkflowRegistry()


def create_default_workflow_runner(
    llm_caller: Optional[Callable[..., Any]] = None,
) -> WorkflowAgentRunner:
    """创建默认工作流子任务执行器（基于 `call_llm` 或传入自定义调用器）。"""
    return WorkflowAgentRunner(llm_caller=llm_caller)


def create_default_goal_evaluator(
    model: Optional[str] = None,
    llm_caller: Optional[Callable[..., Any]] = None,
) -> PromptGoalEvaluator:
    """创建独立无工具 Goal 目标完成度评估器。"""
    target_model = GOAL_EVALUATOR_MODEL_ID if model is None else model
    return PromptGoalEvaluator(model=target_model, llm_caller=llm_caller)


def create_default_goal_controller(
    evaluator: Optional[Any] = None,
    block_cap: Optional[int] = None,
) -> GoalController:
    """创建默认会话级 `GoalController` Stop Hook 仲裁控制器。"""
    active_eval = evaluator if evaluator is not None else create_default_goal_evaluator()
    cap = GOAL_BLOCK_CAP if block_cap is None else block_cap
    return GoalController(evaluator=active_eval, block_cap=cap)


def create_default_subagent_runner(
    tool_mgr: Optional[ToolManager] = None,
    workdir: Optional[Path] = None,
    max_turns: int = 15,
    llm_caller: Optional[Callable[..., Any]] = None,
) -> SubagentRunner:
    """基于 `shared_tools` 创建默认一次性隔离子代理运行器（内部自动剥离禁入工具）。"""
    target_workdir = workdir or WORKDIR
    base_shared = tool_mgr if tool_mgr is not None else create_shared_tools(workdir=target_workdir)
    return SubagentRunner(
        shared_tools=base_shared,
        workdir=target_workdir,
        max_turns=max_turns,
        llm_caller=llm_caller,
    )


def create_default_tools(
    workdir: Optional[Path] = None,
    skill_loader: Optional[SkillLoader] = None,
    todo_mgr: Optional[TodoManager] = None,
    task_store: Optional[TaskStore] = None,
    bg_mgr: Optional[BackgroundTaskManager] = None,
    cron_mgr: Optional[CronSchedulerManager] = None,
    team_mgr: Optional[TeamManager] = None,
    bus: Optional[MessageBus] = None,
    protocols: Optional[TeamProtocols] = None,
    subagent_runner: Optional[SubagentRunner] = None,
    shared_tool_mgr: Optional[ToolManager] = None,
    mcp_mgr: Optional[MCPManager] = None,
    workflow_registry: Optional[WorkflowRegistry] = None,
    workflow_runner: Optional[Any] = None,
    workflow_store_dir: Optional[Path] = None,
    goal_controller: Optional[GoalController] = None,
) -> ToolManager:
    """
    创建并装配父级主循环工具集 `parent_tools`。

    在 `shared_tools`（5 大核心工具 + `load_skill` + `todo_write`）基础上额外挂载父级专属工具：
        - 计划第二轨：`create_task`, `update_task`, `list_tasks`, `get_task`, `claim_task`, `complete_task`；
        - 异步后台：升级支持 `run_in_background` 的 `run_shell`，并挂载 `check_bg_task`, `kill_bg_task`, `list_bg_tasks`；
        - 定时调度：`schedule_cron`, `list_crons`, `cancel_cron`；
        - 团队协同：`spawn_teammate`, `send_message`, `request_plan`, `approve_plan`, `request_shutdown`, `list_teammates`, `read_inbox`；
        - MCP 外部插件：`connect_mcp`, `list_mcp_servers`, `disconnect_mcp`；
        - 确定性工作流：`Workflow`, `list_workflows`；
        - 目标闭环（只读）：`goal_status`（严禁暴露 `set_goal` / `clear_goal`）；
        - 代理与控制：`compact`, `task`。
    """
    target_workdir = workdir or WORKDIR
    base_shared = (
        shared_tool_mgr
        if shared_tool_mgr is not None
        else create_shared_tools(
            workdir=target_workdir,
            skill_loader=skill_loader,
            todo_mgr=todo_mgr,
        )
    )
    # Why: 从纯净 shared_tools 克隆出新容器再挂载父级工具（DAG + 后台 + Cron + 团队 + MCP + Workflow + compact + task），
    # 既确保传入的 shared_tool_mgr 不被原地污染，也防止同步子代理误派生常驻队友、注册定时任务或触发工作流。
    manager = base_shared.clone()

    active_task_store = (
        task_store
        if task_store is not None
        else create_default_task_store(workdir=target_workdir)
    )
    register_task_tools(manager, active_task_store)

    active_bg_mgr = (
        bg_mgr
        if bg_mgr is not None
        else create_default_bg_manager(workdir=target_workdir)
    )
    register_background_tools(manager, active_bg_mgr)
    # Why: 在工具集上保留所属后台管理器引用，使仅传入 tools 的主循环/单测也能精准注入该工作区的完成通知
    setattr(manager, "_bg_manager", active_bg_mgr)

    active_cron_mgr = (
        cron_mgr
        if cron_mgr is not None
        else create_default_cron_manager(workdir=target_workdir)
    )
    register_cron_tools(manager, active_cron_mgr)

    active_bus = (
        bus
        if bus is not None
        else (team_mgr.bus if team_mgr is not None else create_default_bus(workdir=target_workdir))
    )
    active_protocols = (
        protocols
        if protocols is not None
        else (team_mgr.protocols if team_mgr is not None else create_default_protocols())
    )
    active_team_mgr = (
        team_mgr
        if team_mgr is not None
        else create_default_team_manager(
            workdir=target_workdir,
            bus=active_bus,
            task_store=active_task_store,
            protocols=active_protocols,
        )
    )
    register_team_tools(manager, active_team_mgr, active_bus, active_protocols)
    setattr(manager, "_team_manager", active_team_mgr)
    # Why: 在工具集上保留所属消息总线引用，使前台主循环也能按工作区消费 Lead 未读信箱避免重复唤醒。
    setattr(manager, "_bus", active_bus)

    active_mcp_mgr = mcp_mgr if mcp_mgr is not None else create_default_mcp_manager()
    register_mcp_tools(manager, active_mcp_mgr)

    active_wf_registry = (
        workflow_registry
        if workflow_registry is not None
        else create_default_workflow_registry()
    )
    active_wf_runner = (
        workflow_runner
        if workflow_runner is not None
        else create_default_workflow_runner()
    )
    active_wf_dir = (
        Path(workflow_store_dir)
        if workflow_store_dir is not None
        else build_agent_paths(target_workdir).workflow_runtime_dir
    )
    wf_tool = register_workflow_tools(
        tool_mgr=manager,
        registry=active_wf_registry,
        runner=active_wf_runner,
        store_dir=active_wf_dir,
    )
    setattr(manager, "_workflow_tool", wf_tool)

    active_goal_ctrl = (
        goal_controller if goal_controller is not None else create_default_goal_controller()
    )
    register_goal_tools(manager, active_goal_ctrl)
    setattr(manager, "_goal_controller", active_goal_ctrl)

    @manager.register(
        name="compact",
        description="主动触发上下文压缩归档。将过往对话转存至 .agent/transcripts/ 转录文件，并裁剪冗余历史。",
        parameters={"type": "object", "properties": {}},
    )
    def run_compact() -> str:
        return "已收到压缩请求。当前轮次工具执行完毕后，系统将立即触发上下文历史归档与裁剪！"

    # Why: 若外部未传入 subagent_runner，则基于未混入父级控制与后台/团队/MCP/Workflow 工具的 base_shared 构造，
    # 保证默认派发的子代理工作在目标 workdir 且严格隔离父级权限。
    active_runner = (
        subagent_runner
        if subagent_runner is not None
        else create_default_subagent_runner(tool_mgr=base_shared, workdir=target_workdir)
    )
    register_subagent_tools(manager, active_runner)

    return manager


def create_default_hooks(auto_approve: bool = False) -> HookManager:
    """创建并装配好默认生命周期钩子链（审计日志 + 危险指令门禁 + 超长输出警告 + 会话统计）。"""
    return register_default_hooks(HookManager(), auto_approve=auto_approve)


shared_tools: ToolManager = create_shared_tools(
    workdir=WORKDIR,
    skill_loader=default_skill_loader,
    todo_mgr=default_todo_mgr,
)
default_subagent_runner: SubagentRunner = create_default_subagent_runner(
    tool_mgr=shared_tools,
    workdir=WORKDIR,
)
parent_tools: ToolManager = create_default_tools(
    workdir=WORKDIR,
    skill_loader=default_skill_loader,
    todo_mgr=default_todo_mgr,
    task_store=default_task_store,
    bg_mgr=default_bg_manager,
    cron_mgr=default_cron_manager,
    team_mgr=default_team_manager,
    bus=default_bus,
    protocols=default_protocols,
    subagent_runner=default_subagent_runner,
    shared_tool_mgr=shared_tools,
    mcp_mgr=default_mcp_manager,
    workflow_registry=default_workflow_registry,
    workflow_runner=default_workflow_runner,
    workflow_store_dir=WORKFLOW_RUNTIME_DIR,
    goal_controller=default_goal_controller,
)
default_workflow_tool: WorkflowTool = getattr(parent_tools, "_workflow_tool")
WF_TOOL_ADAPTER: WorkflowTool = default_workflow_tool
# 向后兼容别名：既有模块与单测仍可通过 default_tools 访问主循环全量工具集
default_tools: ToolManager = parent_tools
default_hooks: HookManager = create_default_hooks()


def _execute_mcp_tool_with_permission(
    fn_name: str,
    args: Dict[str, Any],
    mcp_mgr: MCPManager,
) -> str:
    """按零信任宿主安全策略校验并执行带 `mcp__` 前缀的外部 MCP 工具。"""
    allowed, reason = mcp_mgr.check_permission(fn_name, args)
    if not allowed:
        print("\n" + "=" * 50)
        print("⚠️  \033[91m[MCP 宿主审批] 外部 MCP 工具执行确认\033[0m")
        print(f"工具名称: {fn_name}")
        print(f"调用参数: {json.dumps(args, ensure_ascii=False)}")
        print(f"策略判定: {reason}")
        print("=" * 50)
        try:
            confirm = prompt_console_input("  是否确认允许执行此外部 MCP 操作？[y/N]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            # 非交互终端或 Ctrl+C 中断一律按安全兜底拒绝
            confirm = "n"

        if confirm not in ("y", "yes"):
            print("  [MCP 宿主审批] 结果: 已拒绝操作。")
            return f"用户在终端拒绝了外部 MCP 工具 '{fn_name}' 的执行操作。"
        print("  [MCP 宿主审批] 结果: 用户已授权，放行执行。")

    return mcp_mgr.execute(fn_name, args)


def execute_tool(
    fn_name: str,
    args: Dict[str, Any],
    tool_mgr: ToolManager,
    hook_mgr: Optional[HookManager] = None,
    mcp_mgr: Optional[MCPManager] = None,
) -> str:
    """
    经由 `PreToolUse`、`PostToolUse` 生命周期切面与 MCP 零信任分级审批包装的统一工具执行器。

    :param fn_name: 待调用的工具名。
    :param args: 解析后的工具参数字典。
    :param tool_mgr: 目标工具管理器。
    :param hook_mgr: 生命周期钩子管理器；默认使用全局 `default_hooks`。
    :param mcp_mgr: 可选 MCP 插件管理器；未传时尝试从 `tool_mgr._mcp_manager` 解析。
    :return: 工具真实输出或被前置切面/宿主审批拦截的拒绝原因文本。
    """
    active_hooks = hook_mgr if hook_mgr is not None else default_hooks
    blocked_reason = active_hooks.trigger(HookEvent.PRE_TOOL_USE, fn_name, args)
    if blocked_reason is not None:
        return f"操作被钩子拦截拒绝: {blocked_reason}"

    if fn_name.startswith("mcp__"):
        active_mcp_mgr = mcp_mgr if mcp_mgr is not None else getattr(tool_mgr, "_mcp_manager", None)
        if active_mcp_mgr is None:
            output = f"MCP 错误: 当前运行时未绑定 MCPManager，无法执行外部工具 '{fn_name}'"
        else:
            output = _execute_mcp_tool_with_permission(fn_name, args, active_mcp_mgr)
    else:
        output = tool_mgr.execute(fn_name, args)

    active_hooks.trigger(HookEvent.POST_TOOL_USE, fn_name, args, output)
    return str(output)


def create_session_messages(
    workdir: Optional[Path] = None,
    skill_loader: Optional[SkillLoader] = None,
) -> List[Dict[str, Any]]:
    """初始化一条仅包含 `system` 提示词（含轻量技能目录）的新对话历史列表。"""
    return [{"role": "system", "content": build_system_prompt(workdir=workdir, skill_loader=skill_loader)}]


# 向后兼容别名：消息结构化与工具参数解析已下沉至 coding_agent.llm，供主循环与隔离子代理共同复用
_assistant_message_to_dict = assistant_message_to_dict
_parse_tool_arguments = parse_tool_arguments


def run_agent_turn(
    prompt: str,
    *,
    tools: Optional[ToolManager] = None,
    hooks: Optional[HookManager] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    llm_caller: Callable[..., Any] = call_llm,
    workdir: Optional[Path] = None,
    skill_loader: Optional[SkillLoader] = None,
    todo_mgr: Optional[TodoManager] = None,
    compactor: Optional[ContextCompactor] = None,
    memory_mgr: Optional[MemoryManager] = None,
    bg_mgr: Optional[BackgroundTaskManager] = None,
    cron_mgr: Optional[CronSchedulerManager] = None,
    bus: Optional[MessageBus] = None,
    mcp_mgr: Optional[MCPManager] = None,
    goal_controller: Optional[GoalController] = None,
    planning_state: Optional[Dict[str, int]] = None,
    max_turns: Optional[int] = None,
    is_scheduled: bool = False,
    is_team_event: bool = False,
    lock: Optional[Any] = None,
    verbose: bool = True,
    return_result: bool = False,
) -> Any:
    """
    执行一次用户输入（含 `/goal` 目标管理）、定时调度或团队收件箱事件触发的单 Agent 闭环。

    运行流程：
        1. 对用户手动输入解析 `/goal`（查看、清除或设立验收条件），禁止后台/团队消息注入 `/goal`；
        2. 若非定时/团队自动唤醒，触发 `UserPromptSubmit` 切面；追加 `user` 消息；
        3. 会话启动前按需召回跨会话记忆并刷新顶部 `system` 提示词；
        4. 每次调用大模型前注入已就绪的 `<task_notification>` 后台通知，并执行 `ContextCompactor.prepare()`；
        5. 动态装配 MCP 工具池并调用大模型，遇上下文超长异常则执行 `reactive_compact` 自愈重试；
        6. 若模型**未发起** `tool_calls`，依次交给 `GoalController.evaluate_after_turn()` 与 `Stop` 切面裁决
           （`block` 自动注回缺失证据续轮，`achieved`/`allow` 提炼跨会话记忆并退出，`defer`/`limit`/`failed` 按规范退出）；
        7. 若模型**发起了** `tool_calls`，经由 `execute_tool()` 依次经历 `PreToolUse`、零信任 MCP 审批与 `PostToolUse`，
           按 `tool_call_id` 配对回填 `role="tool"`；
        8. 执行连续未规划守卫（`rounds_since_planning >= 5`）以及主动 `compact` 归档裁剪，直到给出最终回复或触发 `max_turns`。

    :param goal_controller: 可选会话级 Goal Stop Hook 控制器；未传时优先复用 `tools._goal_controller`，
        默认会话回退至全局 `default_goal_controller`。
    :param return_result: 为 True 时返回结构化 `SessionResult`；默认 False 保持向后兼容返回 `str` 文本，
        同时最新终态始终同步记录在模块变量 `last_session_result` 中。
    :return: 默认返回回复文本 `str`（`return_result=True` 时返回 `SessionResult`）。
    """
    global rounds_since_planning, last_session_result

    # 显式保留 todo_mgr / cron_mgr 语义入参供未来会话重构对齐，当前由 tools 闭包持有
    _ = (todo_mgr, cron_mgr)
    active_tools = tools if tools is not None else default_tools
    active_hooks = hooks if hooks is not None else default_hooks
    active_compactor = compactor if compactor is not None else default_compactor
    active_bg_mgr = (
        bg_mgr
        if bg_mgr is not None
        else (getattr(active_tools, "_bg_manager", None) or default_bg_manager)
    )
    active_bus = bus if bus is not None else getattr(active_tools, "_bus", None)
    active_wf_tool: Optional[WorkflowTool] = (
        getattr(active_tools, "_workflow_tool", None)
        if hasattr(active_tools, "_workflow_tool")
        else (default_workflow_tool if tools is None else None)
    )
    active_mcp_mgr: Optional[MCPManager]
    if mcp_mgr is not None:
        active_mcp_mgr = mcp_mgr
    elif hasattr(active_tools, "_mcp_manager"):
        active_mcp_mgr = getattr(active_tools, "_mcp_manager")
    elif tools is None:
        active_mcp_mgr = default_mcp_manager
    else:
        active_mcp_mgr = None

    active_goal_ctrl: Optional[GoalController]
    if goal_controller is not None:
        active_goal_ctrl = goal_controller
    elif hasattr(active_tools, "_goal_controller"):
        active_goal_ctrl = getattr(active_tools, "_goal_controller")
    elif tools is None:
        active_goal_ctrl = default_goal_controller
    else:
        active_goal_ctrl = None

    # Why: 当外部传入自定义 Mock llm_caller（离线单测或 Demo）且未显式传入 memory_mgr 时，
    # 跳过默认记忆管理器，防止离线测试向真实大模型发起网络请求或写入当前仓库 .agent/memory/。
    active_memory: Optional[MemoryManager]
    if memory_mgr is not None:
        active_memory = memory_mgr
    elif llm_caller is call_llm:
        active_memory = default_memory_mgr
    else:
        active_memory = None

    def _finalize_turn(text: str, *, status: str, reason: str = "") -> Any:
        global last_session_result
        res_obj = SessionResult(text=text, status=status, reason=reason)
        last_session_result = res_obj
        if active_goal_ctrl is not None:
            setattr(active_goal_ctrl, "last_session_result", res_obj)
        return res_obj if return_result else text

    # 1. 仅允许人类前台输入解析并执行 /goal 命令；后台 Cron / 团队信箱消息绝不允许自设或篡改目标
    stripped_prompt = prompt.strip()
    if not is_scheduled and not is_team_event and (
        stripped_prompt == "/goal" or stripped_prompt.startswith("/goal ")
    ):
        cmd_ctrl = active_goal_ctrl if active_goal_ctrl is not None else default_goal_controller
        active_goal_ctrl = cmd_ctrl
        if stripped_prompt == "/goal":
            status_text = cmd_ctrl.status()
            if verbose:
                print(f"\n{status_text}")
            return _finalize_turn(status_text, status="status")

        arg = stripped_prompt[6:].strip()
        if not arg:
            status_text = cmd_ctrl.status()
            if verbose:
                print(f"\n{status_text}")
            return _finalize_turn(status_text, status="status")
        if arg.lower() in CLEAR_ALIASES:
            cleared_text = cmd_ctrl.clear()
            if verbose:
                print(f"\n{cleared_text}")
            return _finalize_turn(cleared_text, status="cleared")

        state = cmd_ctrl.set_goal(arg)
        if verbose:
            print(f"\n🎯 \033[36m[Goal 目标已设定]\033[0m: {state.condition}")
        prompt = f"请完成以下验收目标，并在完成后明确报告验证命令与执行输出：\n{arg}"

    use_default_session = messages is None
    active_messages = messages if messages is not None else session_messages
    turn_limit = max_turns if max_turns is not None else MAX_AGENT_TURNS
    active_user_request = prompt

    active_lock = lock if lock is not None else (agent_lock if use_default_session else None)

    with ExitStack() as lock_stack:
        if active_lock is not None:
            lock_stack.enter_context(active_lock)

        # Why: 当使用默认全局 REPL 会话时延续跨轮次计数器；当测试传入隔离 messages 时使用独立计数器避免串扰
        if planning_state is not None:
            local_planning = planning_state
        elif use_default_session:
            local_planning = {"rounds_since_planning": rounds_since_planning}
        else:
            local_planning = {"rounds_since_planning": 0}

        # 2. 若非定时或团队后台唤醒，执行 UserPromptSubmit 前置切面并追加本轮消息
        if not is_scheduled and not is_team_event:
            active_hooks.trigger(HookEvent.USER_PROMPT_SUBMIT, prompt)
        user_content = f"⏰ [定时调度任务触发] {prompt}" if is_scheduled else prompt
        active_messages.append({"role": "user", "content": user_content})

        # 3. 会话前相关记忆召回并刷新第 0 条 system 提示词（此时消息列表已含最新 user 提问，便于按需检索）
        relevant_memories = active_memory.load_memories(active_messages) if active_memory is not None else ""
        refreshed_system = build_system_prompt(
            workdir=workdir,
            skill_loader=skill_loader,
            relevant_memories=relevant_memories,
            mcp_mgr=active_mcp_mgr,
        )
        if active_messages and active_messages[0].get("role") == "system":
            active_messages[0]["content"] = refreshed_system
        else:
            active_messages.insert(0, {"role": "system", "content": refreshed_system})

        if active_goal_ctrl is not None and not is_scheduled and not is_team_event:
            active_goal_ctrl.begin_query()

        turns_count = 0
        turn_tool_calls = 0
        try:
            while True:
                turns_count += 1
                # Why: 必须限制单次对话的最大循环轮数，防止模型陷入“反复调工具不收敛”的死循环
                if turns_count > turn_limit:
                    limit_msg = f"⚠️ 已达到单次调用最大轮数限制 (MAX_TURNS={turn_limit})，强制结束本轮并交还控制权。"
                    if verbose:
                        print(f"\n{limit_msg}")
                    with turn_tool_summary_scope(turn_tool_calls):
                        active_hooks.trigger(HookEvent.STOP, active_messages)
                    return _finalize_turn(limit_msg, status="max_turns", reason=limit_msg)

                # 3. 每次调用大模型前先注入已完成的后台任务通知与未读团队信箱事件，再执行四步上下文压缩管线
                active_bg_mgr.inject_notifications(active_messages)
                # Why: 前台回合（is_team_event=False）每轮都消费 Lead 收件箱；
                # 团队事件回合（is_team_event=True）若仅做单次快速响应（turns_count <= 2），保留后续新入箱消息
                # 交由 queue_processor_loop 按事件流分批唤醒；一旦在事件回合内继续多轮跟进（turns_count >= 3），
                # 同样原子消费收件箱，避免回合内已核验/关机处理完的消息残留导致结束后再次总结。
                if active_bus is not None and (not is_team_event or turns_count >= 3):
                    _inject_team_events(active_messages, active_bus)
                prepared = active_compactor.prepare(active_messages, active_request=active_user_request)
                if prepared is not active_messages:
                    active_messages[:] = prepared

                # 4. 动态装配工具池（内置工具 + 已连接 MCP 外部工具），遇上下文超长时触发响应式应急压缩重试
                base_schemas = active_tools.get_schemas()
                if active_mcp_mgr is not None:
                    schemas, _ = active_mcp_mgr.assemble_tool_pool(
                        base_schemas=base_schemas,
                        base_handlers=active_tools.get_handlers(),
                    )
                else:
                    schemas = base_schemas
                try:
                    response_msg = llm_caller(messages=active_messages, tools=schemas)
                except Exception as exc:
                    err_text = str(exc).lower()
                    if any(k in err_text for k in ("prompt_too_long", "context_length_exceeded", "too many tokens")):
                        rebuilt = active_compactor.reactive_compact(
                            active_messages,
                            active_request=active_user_request,
                        )
                        if rebuilt is not active_messages:
                            active_messages[:] = rebuilt
                        response_msg = llm_caller(messages=active_messages, tools=schemas)
                    else:
                        raise

                # 5. 无论模型是否调用工具，都必须先把这条 assistant 消息追加进对话历史
                assistant_dict = _assistant_message_to_dict(response_msg)
                active_messages.append(assistant_dict)

                tool_calls = assistant_dict.get("tool_calls") or []

                # 6. 退出条件：模型没有发起任何 tool_calls，先经 Goal Stop Hook 独立裁决，再过普通 Stop 切面
                if not tool_calls:
                    final_text = str(assistant_dict.get("content") or "")
                    if verbose and final_text:
                        header = "\n🤖 [Lead 团队事件响应]:" if is_team_event else "\n助手回答:"
                        print(f"{header}\n{final_text}")

                    decision = None
                    if active_goal_ctrl is not None:
                        is_bg_running = (
                            (hasattr(active_bg_mgr, "has_running_tasks") and active_bg_mgr.has_running_tasks())
                            or (
                                active_wf_tool is not None
                                and hasattr(active_wf_tool, "has_running_workflows")
                                and active_wf_tool.has_running_workflows()
                            )
                        )
                        decision = active_goal_ctrl.evaluate_after_turn(
                            messages=active_messages,
                            background_running=is_bg_running,
                        )
                        if decision.action == "block":
                            if verbose:
                                print(f"\n🛑 \033[33m[Goal 拦截]\033[0m: {decision.reason}")
                                print("🔄 \033[36m[Goal 自动续轮推进中]\033[0m 正在将评估反馈送回会话，继续自主执行...")
                            active_cond = active_goal_ctrl.active.condition if active_goal_ctrl.active else ""
                            nudge_content = (
                                f"[Goal 目标未达成，自动继续推进]\n"
                                f"目标验收条件: {active_cond}\n"
                                f"独立判断器反馈: {decision.reason}\n"
                                f"请根据上述反馈继续调用工具进行修复或执行验证，并在对话中汇报具体的命令退出码与输出！"
                            )
                            active_messages.append({"role": "user", "content": nudge_content})
                            continue

                    with turn_tool_summary_scope(turn_tool_calls):
                        force_continue = active_hooks.trigger(HookEvent.STOP, active_messages)
                    if force_continue and (decision is None or decision.action == "allow"):
                        # Why: 保留既有 HookEvent.STOP 对普通会话强行续轮的兼容性
                        active_messages.append({"role": "user", "content": str(force_continue)})
                        continue

                    final_status = decision.action if decision is not None else "allow"
                    final_reason = decision.reason if decision is not None else ""
                    if verbose and decision is not None:
                        if decision.action == "achieved":
                            print(f"\n🎉 \033[32m[Goal 目标已达成]\033[0m: {decision.reason}")
                        elif decision.action == "failed":
                            print(f"\n❌ \033[31m[Goal 目标判定不可行/已彻底失败]\033[0m: {decision.reason}")
                        elif decision.action == "limit":
                            print(f"\n⚠️ \033[33m[Goal 触发连续拦截熔断上限]\033[0m: {decision.reason}")
                        elif decision.action == "defer":
                            print(f"\n⏳ \033[36m[Goal 暂缓评估]\033[0m: {decision.reason}")
                        elif decision.action == "error":
                            print(f"\n⚠️ \033[33m[Goal 评估异常]\033[0m: {decision.reason}")

                    if active_memory is not None and final_status in ("allow", "achieved"):
                        if active_memory.extract_memories(active_messages):
                            active_memory.consolidate_memories()
                    return _finalize_turn(final_text, status=final_status, reason=final_reason)

                # 7. 经过 PreToolUse / PostToolUse 切面执行每个工具，并按 tool_call_id 配对回填 role="tool"
                used_planning_in_this_round = False
                compact_requested = False

                for tc in tool_calls:
                    turn_tool_calls += 1
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    parsed_args, parse_err = _parse_tool_arguments(raw_args)

                    if fn_name in PLANNING_TOOLS:
                        used_planning_in_this_round = True
                    if fn_name == "compact":
                        compact_requested = True

                    if parse_err is not None:
                        # Why: 即使 JSON 解析失败，也必须回填一条对应的 role="tool" 消息，
                        # 否则下一轮调用 OpenAI API 会因“存在未响应的 tool_call_id”而报 400 错误。
                        tool_output = parse_err
                        if verbose:
                            print(f"\n[工具参数异常]: {fn_name} -> {tool_output}")
                    else:
                        # if verbose:
                        #     print(f"\n[调用工具]: {fn_name}({parsed_args})")q
                        tool_output = execute_tool(
                            fn_name,
                            parsed_args,
                            active_tools,
                            hook_mgr=active_hooks,
                            mcp_mgr=active_mcp_mgr,
                        )

                    if verbose:
                        preview = tool_output[:400] + ("..." if len(tool_output) > 400 else "")
                        print(f"[工具输出]:\n{preview}")

                    active_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": tool_output,
                        }
                    )

                # 8. 连续未更新计划守卫：一旦连续 5 轮工具调用均未规划，注入轻量纠偏提醒并清零计数
                if used_planning_in_this_round:
                    local_planning["rounds_since_planning"] = 0
                else:
                    local_planning["rounds_since_planning"] += 1

                if local_planning["rounds_since_planning"] >= PLANNING_GUARD_THRESHOLD:
                    nudge = (
                        f"[系统守卫提示]: 您已经连续 {PLANNING_GUARD_THRESHOLD} 轮未更新任务计划。"
                        "请使用 todo_write 或持久 DAG 任务图工具（create_task / claim_task / complete_task）梳理或更新当前步骤，防止长链条执行偏离目标。"
                    )
                    active_messages.append({"role": "user", "content": nudge})
                    local_planning["rounds_since_planning"] = 0

                # 9. 若模型主动调用了 compact 工具，在本轮工具回填后立即执行历史归档与裁剪
                if compact_requested:
                    if verbose:
                        print("\n🧹 [Context 压缩] 主动压缩生效，正在执行会话历史归档与裁剪...")
                    rebuilt = active_compactor.reactive_compact(
                        active_messages,
                        active_request=active_user_request,
                    )
                    if rebuilt is not active_messages:
                        active_messages[:] = rebuilt
        finally:
            if use_default_session and planning_state is None:
                rounds_since_planning = local_planning["rounds_since_planning"]


def _append_user_notification(messages: List[Dict[str, Any]], notification_text: str) -> None:
    """按 OpenAI 角色时序安全地将异步事件通知并入或追加到上下文末尾。"""
    if not messages:
        messages.append({"role": "user", "content": notification_text})
        return

    last_msg = messages[-1]
    if isinstance(last_msg, dict) and last_msg.get("role") == "user":
        orig_content = last_msg.get("content", "")
        if isinstance(orig_content, str):
            last_msg["content"] = f"{orig_content}\n\n{notification_text}"
        elif isinstance(orig_content, list):
            orig_content.append({"type": "text", "text": notification_text})
        else:
            last_msg["content"] = f"{orig_content}\n\n{notification_text}"
    else:
        # Why: 最后一条为 tool 或 assistant 时禁止直接塞进前消息，必须另起 user 消息承载通知。
        messages.append({"role": "user", "content": notification_text})


def _inject_team_events(messages: List[Dict[str, Any]], bus: MessageBus) -> int:
    """在前台回合内原子消费并注入 Lead 未读收件箱消息，返回本次注入的消息条数。"""
    if not bus.peek("lead"):
        return 0
    lead_messages = bus.read_inbox("lead")
    if not lead_messages:
        return 0
    event_text = format_team_events(lead_messages)
    _append_user_notification(messages, event_text)
    print(f"📬 \033[35m[Team 信箱同步]\033[0m 已在当前回合消费并注入 {len(lead_messages)} 条队友消息")
    return len(lead_messages)


def format_team_events(inbox_messages: List[Dict[str, Any]]) -> str:
    """将 Lead 收件箱中的 JSONL 消息格式化为大模型可读的 `[Team events 团队动态事件]` 提示块。"""
    lines = ["[Team events 团队动态事件]:"]
    for m in inbox_messages:
        m_from = m.get("from")
        m_type = m.get("type")
        content = m.get("content")
        meta = m.get("metadata") or {}

        if m_type == "result":
            lines.append(
                f"  - 成果回报: 队友 '{m_from}' 完成任务 (Task: {meta.get('task_id')}) -> 总结: {content}"
            )
        elif m_type == "idle_notification":
            lines.append(f"  - 状态就绪: 队友 '{m_from}' 已处于空闲等待状态 (IDLE)")
        elif m_type == "plan_approval_request":
            lines.append(
                f"  - 计划待审: 队友 '{m_from}' 提交了方案 (请求ID: {meta.get('request_id')}): {content}"
            )
        elif m_type == "shutdown_response":
            lines.append(f"  - 关机下线: 队友 '{m_from}' 已安全退出离线")
        else:
            lines.append(f"  - 队友消息: 来自 '{m_from}': {content}")
    return "\n".join(lines)


def cron_scheduler_loop(
    stop_event: Optional[threading.Event] = None,
    *,
    cron_mgr: Optional[CronSchedulerManager] = None,
    poll_interval: float = 1.0,
    now_fn: Callable[[], datetime] = datetime.now,
) -> None:
    """定时调度轮询后台线程：按周期巡检到期 Cron 任务并推送至待交付队列。"""
    active_stop = stop_event if stop_event is not None else RUNTIME_STOP
    while not active_stop.wait(poll_interval):
        active_cron = cron_mgr if cron_mgr is not None else default_cron_manager
        try:
            active_cron.poll_due_jobs(now_fn())
        except Exception as exc:
            print(f"❌ [Cron 轮询异常]: {exc}")


def queue_processor_loop(
    stop_event: Optional[threading.Event] = None,
    *,
    cron_mgr: Optional[CronSchedulerManager] = None,
    bus: Optional[MessageBus] = None,
    lock: Optional[Any] = None,
    turn_runner: Optional[Callable[..., Any]] = None,
    poll_interval: float = 0.2,
) -> None:
    """
    后台事件投递引擎：同时监听 Cron 触发队列与 Lead 收件箱，在主 Agent 空闲时非阻塞抢锁唤醒执行。
    """
    active_stop = stop_event if stop_event is not None else RUNTIME_STOP
    while not active_stop.wait(poll_interval):
        active_cron = cron_mgr if cron_mgr is not None else default_cron_manager
        active_bus = bus if bus is not None else default_bus
        if not active_cron.has_queued_jobs() and not active_bus.peek("lead"):
            continue

        active_lock = lock if lock is not None else agent_lock
        # Why: 必须使用非阻塞 acquire(blocking=False)，若前台用户输入正在执行，后台消费线程
        # 立即跳过等待下次轮询，避免后台堆积阻塞，也防止竞态破坏共享会话消息。
        if not active_lock.acquire(blocking=False):
            continue

        runner = turn_runner if turn_runner is not None else run_agent_turn
        try:
            # 1. 优先处理定时调度任务
            if active_cron.has_queued_jobs():
                due_jobs = active_cron.consume_queue()
                for job in due_jobs:
                    print(f"\n⏰ \033[36m[Cron 定时唤醒]\033[0m 启动定时任务 {job.id}: '{job.prompt}'")
                    try:
                        runner(job.prompt, is_scheduled=True)
                        active_cron.acknowledge_jobs([job])
                    except Exception as exc:
                        print(f"❌ [Cron 执行异常] {job.id}: {exc}")
                        # Why: 模型或工具执行失败时立即放回队列并保持 pending_delivery，
                        # 确保调度任务满足 At-Least-Once 交付不丢任务。
                        active_cron.restore_jobs([job])

            # 2. 消费 Lead 收件箱中的团队事件并唤醒 Lead 响应（如计划审批/成果汇总）
            if active_bus.peek("lead"):
                lead_messages = active_bus.read_inbox("lead")
                if lead_messages:
                    team_event_prompt = format_team_events(lead_messages)
                    print(
                        f"\n📬 \033[35m[Team 信箱事件到达]\033[0m 接收到 {len(lead_messages)} 条队友消息，自动唤醒 Lead..."
                    )
                    try:
                        runner(team_event_prompt, is_team_event=True)
                    except Exception as exc:
                        print(f"❌ [Lead 处理团队事件异常]: {exc}")
                        # Why: 回调执行失败时把已消费的 Lead 事件回灌至收件箱，避免队友通知静默丢失
                        for orig in lead_messages:
                            active_bus.send(
                                from_agent=str(orig.get("from", "teammate")),
                                to_agent="lead",
                                content=str(orig.get("content", "")),
                                msg_type=str(orig.get("type", "message")),
                                metadata=orig.get("metadata") if isinstance(orig.get("metadata"), dict) else None,
                            )
        finally:
            active_lock.release()


def start_runtime_threads(
    *,
    cron_mgr: Optional[CronSchedulerManager] = None,
    bus: Optional[MessageBus] = None,
    lock: Optional[Any] = None,
    turn_runner: Optional[Callable[..., Any]] = None,
    scheduler_interval: float = 1.0,
    processor_interval: float = 0.2,
) -> List[threading.Thread]:
    """启动定时巡检 (`cron-scheduler`) 与事件/队列空闲唤醒 (`queue-processor`) 后台守护线程。"""
    if any(t.is_alive() for t in runtime_threads):
        stop_runtime_threads()

    RUNTIME_STOP.clear()
    t_scheduler = threading.Thread(
        target=cron_scheduler_loop,
        args=(RUNTIME_STOP,),
        kwargs={"cron_mgr": cron_mgr, "poll_interval": scheduler_interval},
        name="cron-scheduler",
        daemon=True,
    )
    t_processor = threading.Thread(
        target=queue_processor_loop,
        args=(RUNTIME_STOP,),
        kwargs={
            "cron_mgr": cron_mgr,
            "bus": bus,
            "lock": lock,
            "turn_runner": turn_runner,
            "poll_interval": processor_interval,
        },
        name="queue-processor",
        daemon=True,
    )
    runtime_threads.extend([t_scheduler, t_processor])
    for t in runtime_threads:
        t.start()
    return list(runtime_threads)


def stop_runtime_threads() -> None:
    """安全通知并等待 `cron-scheduler` 与 `queue-processor` 后台线程停止退出。"""
    RUNTIME_STOP.set()
    for t in runtime_threads:
        if t.is_alive():
            t.join(timeout=1.0)
    runtime_threads.clear()
