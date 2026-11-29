"""
primitives.py - 工作流编排运行时核心原语与基础设施 (Workflow Primitives)

在架构中的角色：
    构成 `coding_agent.workflow` 的确定性执行底座，负责为可信工作流脚本提供
    可复现的并发编排原语、断点续跑日志持久化、结构化输出校验与运行实例锁。

解决的核心痛点：
    1. 多阶段工作流一旦中途因网络超时或 API 异常失败，全盘重跑既慢又浪费 Token；
       `WorkflowJournal` 使用基于 `sha256` 的确定性语义哈希（而不依赖 Python 内置加盐
       `hash()` 或并发调度顺序），确保跨进程 `resume` 精准命中未变步骤缓存；
    2. `asyncio` 并发 fan-out 场景下需要显式的等齐屏障（`parallel`）与流式流水线
       （`pipeline`），并通过 `ExecutionLimits` 的信号量与 `AGENT_CAP` 防止失控风暴；
    3. 针对大模型结构化输出幻觉，`ExecutionState.agent()` 内建 `SimpleJsonSchema`
       校验与一次性错误提示自愈重试；
    4. 所有持久日志与锁文件默认收拢于 `config.WORKFLOW_RUNTIME_DIR`（`.agent/workflows/`），
       并通过 `workflow_run_lock` 杜绝同一 `run_id` 的并发写入冲突。

暴露的核心接口：
    - `ExecutionState`、`ExecutionLimits`、`LocalWorkflowTask`
    - `WorkflowJournal`、`SimpleJsonSchema`、`WorkflowInputError`
    - `_stable_hash`、`create_run_id`、`validate_run_id`、`workflow_run_lock`
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import secrets
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from coding_agent.config import WORKFLOW_RUNTIME_DIR

MISS = object()  # Journal 缓存未命中哨兵对象
AGENT_CAP = 1000  # 单次工作流运行内 agent() 调用上限
CONCURRENCY = 8  # 默认最大并发度（信号量控制）
WORKFLOW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RUN_ID_RE = re.compile(r"^wf_[A-Za-z0-9][A-Za-z0-9._-]{0,63}_[0-9a-f]{16}$")


class WorkflowInputError(Exception):
    """工作流元数据、参数、Schema 校验或输入非法异常。"""


def _stable_hash(s: str) -> int:
    """
    计算跨进程确定性 SHA-256 哈希整数值。

    Why:
        Python 内置 `hash()` 会在每次解释器进程启动时随机加盐（PYTHONHASHSEED），
        导致相同输入在不同进程中产生不同键值；断点续跑必须依赖跨进程稳定哈希。
    """
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def create_run_id(meta: Dict[str, Any]) -> str:
    """根据工作流元数据生成全局唯一的运行实例 ID（格式 `wf_<name>_<16hex>`）。"""
    name = meta.get("name", "workflow")
    return f"wf_{name}_{secrets.token_hex(8)}"


def validate_run_id(run_id: str) -> str:
    """严格校验 `run_id` 格式合法性（防路径穿越与非法字符）。"""
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise WorkflowInputError(f"非法的 workflow run_id: {run_id!r}")
    return run_id


def _ensure_safe_run_id_segment(run_id: str) -> str:
    """校验运行 ID 不包含路径分隔符或父目录跳转段，保护 `.agent/workflows/` 落盘边界。"""
    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or "/" in run_id
        or "\\" in run_id
        or ".." in run_id
    ):
        raise WorkflowInputError(f"非法的 workflow run_id（包含路径穿越或不安全字符）: {run_id!r}")
    return run_id


_run_locks_guard = threading.Lock()
_run_locks: Dict[str, threading.Lock] = {}


@contextmanager
def workflow_run_lock(run_id: str, store_dir: Optional[Path] = None) -> Iterator[None]:
    """
    跨线程与跨进程的生命周期互斥锁。

    Why:
        避免同一 `run_id` 同时被两个线程或两个进程执行 `resume`，导致 `.journal.jsonl`
        出现交叉写入或重复消耗大模型 Token。

    参数:
        run_id: 工作流运行实例标识。
        store_dir: 锁文件存储目录；未传时默认收拢至 `WORKFLOW_RUNTIME_DIR`（`.agent/workflows/`）。

    异常:
        WorkflowInputError: 当相同 `run_id` 已被当前进程其他线程或外部进程锁定时抛出。
    """
    safe_run_id = _ensure_safe_run_id_segment(run_id)
    target_dir = Path(store_dir if store_dir is not None else WORKFLOW_RUNTIME_DIR).resolve()

    with _run_locks_guard:
        local_lock = _run_locks.setdefault(safe_run_id, threading.Lock())
    # Why: 必须非阻塞抢锁；并发对同一 run_id 发起续跑应立即拒绝而非排队破坏状态一致
    if not local_lock.acquire(blocking=False):
        raise WorkflowInputError(f"工作流运行实例 '{safe_run_id}' 当前已处于活跃执行状态")

    target_dir.mkdir(parents=True, exist_ok=True)
    lock_file = target_dir / f"{safe_run_id}.lock"
    handle = None
    try:
        handle = lock_file.open("a+", encoding="utf-8")
        # Windows / POSIX 跨平台文件锁适配
        if sys.platform != "win32":
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                raise WorkflowInputError(f"工作流运行实例 '{safe_run_id}' 正在被其他进程锁定") from exc
        yield
    finally:
        if handle is not None:
            if sys.platform != "win32":
                try:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            try:
                handle.close()
            except Exception:
                pass
        local_lock.release()
        with _run_locks_guard:
            if not local_lock.locked() and _run_locks.get(safe_run_id) is local_lock:
                _run_locks.pop(safe_run_id, None)


# ==========================================
# 1. 结构化 JSON Schema 校验器 (SimpleJsonSchema)
# ==========================================
class SimpleJsonSchema:
    """
    零外部依赖的轻量级 JSON Schema 验证器。

    支持类型：`object`（含 `required` 与递归 `properties`）、`array`（含递归 `items`）、
    `string`、`boolean`、`number`、`integer` 以及 `enum` 枚举约束。
    """

    def __init__(self, schema: Dict[str, Any]):
        """使用目标 JSON Schema 字典初始化校验器。"""
        self.schema = schema

    def validate(self, value: Any, schema: Optional[Dict[str, Any]] = None) -> Tuple[bool, Optional[str]]:
        """
        递归校验输入值是否满足 Schema 规范。

        参数:
            value: 待校验的 Python 数据结构（通常来自大模型 JSON 反序列化结果）。
            schema: 当前递归层使用的 Schema 节点；顶层调用默认使用 `self.schema`。

        返回值:
            `(is_valid, error_message)`；校验通过时返回 `(True, None)`。
        """
        schema = self.schema if schema is None else schema
        if "enum" in schema and value not in schema["enum"]:
            return False, f"字段值不在允许的枚举列表 {schema['enum']} 中: {value!r}"

        t = schema.get("type")
        if t == "object":
            if not isinstance(value, dict):
                return False, f"期望 object 类型，实际收到: {type(value).__name__}"
            for req in schema.get("required", []):
                if req not in value:
                    return False, f"缺少必填属性 '{req}'"
            for prop, sub_schema in schema.get("properties", {}).items():
                if prop in value:
                    ok, err = self.validate(value[prop], sub_schema)
                    if not ok:
                        return False, f"{prop}: {err}"
            return True, None

        if t == "array":
            if not isinstance(value, list):
                return False, f"期望 array 类型，实际收到: {type(value).__name__}"
            items = schema.get("items")
            if items:
                for idx, item in enumerate(value):
                    ok, err = self.validate(item, items)
                    if not ok:
                        return False, f"[{idx}]: {err}"
            return True, None

        if t == "string":
            return (isinstance(value, str), None if isinstance(value, str) else "期望 string 类型")
        if t == "boolean":
            return (isinstance(value, bool), None if isinstance(value, bool) else "期望 boolean 类型")
        if t in ("number", "integer"):
            # Why: Python 中 bool 是 int 的子类，必须显式排除 True/False 被误判为数字
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
            return (ok, None if ok else "期望 number/integer 类型")

        return True, None


# ==========================================
# 2. 断点续跑与审计日志 (WorkflowJournal)
# ==========================================
class WorkflowJournal:
    """
    基于只追加 JSONL 文件的工作流执行审计与断点续跑缓存（`<runId>.journal.jsonl`）。

    生命周期：
        全新运行时以写模式初始化空日志；`resume=True` 时先加载历史记录恢复缓存索引再以追加模式打开；
        执行结束务必调用 `close()`（或在 `finally` 中关闭）确保文件句柄及时释放。
    """

    def __init__(self, run_id: str, resume: bool, store_dir: Optional[Path] = None):
        """
        打开或恢复指定工作流实例的 Journal 日志文件。

        参数:
            run_id: 工作流运行实例 ID。
            resume: 为 True 时从现有日志回放已成功步骤的缓存结果。
            store_dir: 日志存放目录；默认使用 `WORKFLOW_RUNTIME_DIR`（`.agent/workflows/`）。

        异常:
            WorkflowInputError: 当 `run_id` 非法、`resume=True` 且日志不存在或日志损坏时抛出。
        """
        safe_run_id = _ensure_safe_run_id_segment(run_id)
        target_dir = Path(store_dir if store_dir is not None else WORKFLOW_RUNTIME_DIR).resolve()

        self.run_id = safe_run_id
        self.resume = resume
        self.path = target_dir / f"{safe_run_id}.journal.jsonl"
        self.cache: Dict[str, Any] = {}
        self._lock = threading.RLock()

        target_dir.mkdir(parents=True, exist_ok=True)
        if resume:
            if not self.path.exists():
                raise WorkflowInputError(f"未找到运行实例 '{safe_run_id}' 的断点续跑日志文件: {self.path}")
            lines = self.path.read_text(encoding="utf-8").splitlines()
            for line_no, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if isinstance(record, dict) and "key" in record and "value" in record:
                        self.cache[record["key"]] = record["value"]
                except Exception as exc:
                    raise WorkflowInputError(f"日志文件损坏 (第 {line_no} 行): {exc}") from exc
            # 断点续跑以追加模式继续记录新增或重试步骤
            self._file = self.path.open("a", encoding="utf-8")
        else:
            # 全新运行截断创建
            self._file = self.path.open("w", encoding="utf-8")

    def key(self, kind: str, label: str, prompt: str, schema: Optional[Dict[str, Any]] = None) -> str:
        """
        基于内容语义生成确定性缓存键。

        Why:
            并发原语 `parallel` / `pipeline` 下多个协程的触发顺序不固定，若使用自增序号作 Key，
            续跑时一旦并发时序微小变化就会错位命中；纯内容组合哈希保证了并行重放的精确性。
        """
        schema_str = json.dumps(schema, sort_keys=True) if schema else ""
        basis = f"{kind}|{label}|{prompt}|{schema_str}"
        return f"{kind}-{_stable_hash(basis) % 10**10:010d}"

    def cached(self, key: str) -> Any:
        """查询指定确定性键的缓存结果；未命中返回 `MISS` 哨兵对象。"""
        with self._lock:
            return self.cache.get(key, MISS)

    def record(self, key: str, value: Any) -> None:
        """将步骤结果立即刷盘写入 JSONL 日志并同步更新内存缓存。"""
        line = json.dumps({"key": key, "value": value}, ensure_ascii=False)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()
            self.cache[key] = value

    def close(self) -> None:
        """安全关闭底层日志文件句柄。"""
        with self._lock:
            try:
                self._file.close()
            except Exception:
                pass


# ==========================================
# 3. 本地任务与进度事件追踪器 (LocalWorkflowTask)
# ==========================================
class LocalWorkflowTask:
    """维护单次工作流运行的元信息、Agent/Token 消耗统计与结构化进度事件流。"""

    def __init__(self, task_id: str, run_id: str, meta: Dict[str, Any]):
        self.task_id = task_id
        self.run_id = run_id
        self.meta = meta
        self.status = "running"
        self.usage = {"agents": 0, "tokens": 0}
        self.progress: List[Dict[str, Any]] = []

    def event(self, name: str, **data: Any) -> None:
        """输出工作流生命周期事件（如 `task_started` / `task_notification`）。"""
        line = " ".join(f"{k}={v}" for k, v in data.items())
        print(f"  [工作流事件] {name:<18} {line}")

    def progress_event(self, ptype: str, **data: Any) -> None:
        """记录并打印编排内部细粒度进度事件（`workflow_phase` / `workflow_log` / `workflow_agent`）。"""
        self.progress.append({"type": ptype, **data})
        line = " ".join(f"{k}={v}" for k, v in data.items())
        print(f"  [工作流进度] {ptype:<16} {line}")


# ==========================================
# 4. 编排运行时上下文与核心原语 (ExecutionState)
# ==========================================
class ExecutionLimits:
    """工作流并发控制信号量与单次运行最大 `agent()` 调用配额防护。"""

    def __init__(self, concurrency: int = CONCURRENCY, agent_cap: int = AGENT_CAP):
        self.agents = 0
        self.agent_cap = agent_cap
        self.semaphore = asyncio.Semaphore(concurrency)

    def claim_agent(self) -> None:
        """申请一次 `agent()` 调用配额，超出上限立即抛错熔断防止死循环费用爆炸。"""
        self.agents += 1
        if self.agents > self.agent_cap:
            raise WorkflowInputError(f"超出单次工作流最大 agent() 调用配额限制 ({self.agent_cap})")


class ExecutionState:
    """
    注入可信工作流脚本的执行上下文对象，对外暴露 6 大编排原语：
    `phase`、`log`、`agent`、`parallel`、`pipeline`、`workflow`。
    """

    def __init__(
        self,
        task: LocalWorkflowTask,
        journal: WorkflowJournal,
        runner: Any,
        args: Dict[str, Any],
        depth: int = 0,
        limits: Optional[ExecutionLimits] = None,
        workflow_registry: Optional[Any] = None,
    ):
        """
        构造工作流执行上下文。

        参数:
            task: 进度与消耗统计载体 `LocalWorkflowTask`。
            journal: 断点续跑审计日志实例。
            runner: 提供同步 `.run(prompt, schema, label)` 方法的 Agent 执行代理。
            args: 外部调用传入的工作流脚本参数字典。
            depth: 当前嵌套深度（顶层为 `0`，只允许最多 `1` 层嵌套）。
            limits: 并发度与配额控制器；子工作流必须与父级共享同一实例。
            workflow_registry: 可选工作流注册表，用于 `workflow()` 嵌套原语查询目标脚本。
        """
        self.task = task
        self.journal = journal
        self.runner = runner
        self.args = args or {}
        self._depth = depth
        self._phase = "Init"
        self._phases_seen: Set[str] = set()
        self._limits = limits or ExecutionLimits()
        self._registry = workflow_registry

    def phase(self, title: str) -> None:
        """
        原语 1：`phase(title)` —— 声明当前编排阶段（同阶段多次调用自动去重上报）。
        """
        self._phase = title
        if title not in self._phases_seen:
            self._phases_seen.add(title)
            self.task.progress_event("workflow_phase", title=title)

    def log(self, message: str) -> None:
        """
        原语 2：`log(message)` —— 记录一行业务编排进度日志。
        """
        self.task.progress_event("workflow_log", message=message)

    async def agent(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        label: Optional[str] = None,
        phase: Optional[str] = None,
    ) -> Any:
        """
        原语 3：`agent(prompt, schema=..., label=..., phase=...)` —— 执行单个结构化子任务。

        流程：配额申请 -> 尝试命中 `WorkflowJournal` 缓存 -> 信号量受控异步执行 ->
        可选 `SimpleJsonSchema` 校验与一次自动纠偏重试 -> 刷盘写入 `WorkflowJournal`。
        """
        label = label or (prompt[:24] + "...")
        self._limits.claim_agent()

        # 1. 尝试从 Journal 中命中缓存（resume 零额外模型开销）
        key = self.journal.key("agent", label, prompt, schema)
        cached = self.journal.cached(key)
        if cached is not MISS:
            if schema is not None:
                ok, err = SimpleJsonSchema(schema).validate(cached)
                if not ok:
                    raise WorkflowInputError(f"命中缓存的 agent 输出与当前 Schema 不符: {err}")
            self.task.progress_event(
                "workflow_agent",
                label=label,
                phase=phase or self._phase,
                status="cached",
            )
            return cached

        # 2. 未命中缓存，并发受信号量保护执行底层 runner（同步模型调用 offload 到线程池防止阻塞事件循环）
        self.task.progress_event(
            "workflow_agent",
            label=label,
            phase=phase or self._phase,
            status="running",
        )
        async with self._limits.semaphore:
            run = await asyncio.to_thread(self.runner.run, prompt, schema, label)
            result = run.value
            self.task.usage["agents"] += 1
            self.task.usage["tokens"] += run.tokens

        # 3. 结构化 Schema 校验与一次性自愈重试，对抗大模型输出格式幻觉
        if schema is not None:
            ok, err = SimpleJsonSchema(schema).validate(result)
            if not ok:
                retry_prompt = (
                    f"{prompt}\n\n"
                    f"【系统校验报错提示】：上一次输出未严格符合 JSON Schema 要求：{err}。\n"
                    f"请务必输出合法的单对象 JSON，格式符合 Schema 定义！"
                )
                async with self._limits.semaphore:
                    retry_run = await asyncio.to_thread(self.runner.run, retry_prompt, schema, label)
                    result = retry_run.value
                    self.task.usage["tokens"] += retry_run.tokens

                ok, err = SimpleJsonSchema(schema).validate(result)
                if not ok:
                    raise WorkflowInputError(f"agent 结构化输出校验二次失败: {err}")

        # 4. 校验通过后立即落盘持久化，作为后续 resume 断点
        self.journal.record(key, result)
        return result

    async def parallel(self, thunks: List[Callable[[], Any]]) -> List[Any]:
        """
        原语 4：`parallel(thunks)` —— 等齐屏障（Wait-all Barrier）。

        Why:
            使用 `return_exceptions=True` 等待所有并发分支全部落定后再检查异常，
            保证已完成分支有机会写入 Journal 且避免部分未结束协程成为游离任务。
        """
        if not thunks:
            return []

        async def _run_thunk(thunk: Callable[[], Any]) -> Any:
            res = thunk()
            if inspect.isawaitable(res):
                return await res
            return res

        results = await asyncio.gather(
            *[_run_thunk(thunk) for thunk in thunks],
            return_exceptions=True,
        )
        for res in results:
            if isinstance(res, BaseException):
                raise res
        return results

    async def pipeline(self, items: List[Any], *stages: Callable[[Any, Any, int], Any]) -> List[Any]:
        """
        原语 5：`pipeline(items, *stages)` —— 流式多阶段流水线（Streaming Pipeline）。

        每个 item 独立依次穿过全部 stage（`await stage(val, orig_item, idx)`），
        不同 item 间互不强等齐前一阶段全部结束，兼顾多维并行吞吐。
        """

        async def run_item(item: Any, idx: int) -> Any:
            val = item
            for stage in stages:
                out = stage(val, item, idx)
                val = await out if inspect.isawaitable(out) else out
            return val

        return await self.parallel([lambda it=it, i=i: run_item(it, i) for i, it in enumerate(items)])

    async def workflow(self, name: str, args: Optional[Dict[str, Any]] = None) -> Any:
        """
        原语 6：`workflow(name, args)` —— 嵌套子工作流（最大深度限定 1 层防无限递归）。
        """
        if self._depth >= 1:
            raise WorkflowInputError("工作流编排仅允许最大 1 层子工作流嵌套")
        if not self._registry:
            raise WorkflowInputError("未配置工作流注册表，无法执行嵌套工作流")

        _meta, script_fn = self._registry.get(name)
        sub_state = ExecutionState(
            task=self.task,
            journal=self.journal,
            runner=self.runner,
            args=args or {},
            depth=self._depth + 1,
            limits=self._limits,
            workflow_registry=self._registry,
        )
        return await script_fn(sub_state, args or {})
