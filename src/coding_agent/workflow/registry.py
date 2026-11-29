"""
registry.py - 工作流注册表与标准编排脚本集合 (Workflow Registry)

在架构中的角色：
    作为受信任工作流脚本（Trusted Workflow Scripts）的集中注册与元数据准入中心，
    防止未经校验的非法工作流名或损坏阶段定义污染执行引擎，并内置标准多维代码审查流水线。

解决的核心痛点：
    1. 将“多步骤固定流水线”从大模型多轮自由发挥中剥离为受信任的 Python 异步脚本，
       兼顾大模型单步智能判断与代码级确定性并发编排（`pipeline` + `parallel`）；
    2. 内置 `review-changes` 工作流采用“多维并发初审 -> 逐条对抗性复核 -> 汇总报告”双阶段设计，
       显著压低单次大模型泛扫产生的代码审查误报率。

暴露的核心接口：
    - `DIMENSIONS`、`FINDINGS_SCHEMA`、`VERDICT_SCHEMA`、`REVIEW_CHANGES_META`
    - `validate_meta`、`workflow_review_changes`、`WorkflowRegistry`
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from coding_agent.workflow.primitives import (
    WORKFLOW_NAME_RE,
    ExecutionState,
    WorkflowInputError,
)

FINDINGS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["title", "severity"],
            },
        }
    },
    "required": ["findings"],
}

VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "isReal": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["isReal", "reason"],
}

DIMENSIONS: List[str] = ["style", "correctness", "performance"]


def validate_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    严格校验工作流元数据字典。

    参数:
        meta: 包含 `name`、`description` 与可选 `phases` 的工作流描述字典。

    返回值:
        原样返回校验通过的 `meta` 字典。

    异常:
        WorkflowInputError: 当缺少必填字段、名称不符合安全 slug 规则或 `phases` 非法时抛出。
    """
    if not isinstance(meta, dict):
        raise WorkflowInputError("工作流 meta 必须是字典对象")
    if not meta.get("name") or not meta.get("description"):
        raise WorkflowInputError("工作流 meta 必须包含非空的 'name' 与 'description'")
    if not isinstance(meta["name"], str) or not WORKFLOW_NAME_RE.fullmatch(meta["name"]):
        raise WorkflowInputError(
            "meta.name 必须是 1-64 个字符的安全标识符 (仅支持字母、数字、点、下划线与连字符)"
        )
    if not isinstance(meta["description"], str):
        raise WorkflowInputError("meta.description 必须是字符串")
    if "phases" in meta:
        if not isinstance(meta["phases"], list) or not all(isinstance(p, str) and p for p in meta["phases"]):
            raise WorkflowInputError("meta.phases 必须包含非空字符串列表")
    return meta


# ==========================================
# 1. 内置标准工作流：代码多维度审查流水线 (review-changes)
# ==========================================
REVIEW_CHANGES_META: Dict[str, Any] = {
    "name": "review-changes",
    "description": "对代码改动执行多维度（代码风格、逻辑正确性、性能隐患）并行深度审查与真实性对抗验证。",
    "phases": ["Review", "Verify", "Summary"],
}


async def workflow_review_changes(ctx: ExecutionState, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    代码多维度并行审计与对抗性验证流水线：
        1. `Review` 阶段：针对 `style` / `correctness` / `performance` 维度并行产出候选问题清单；
        2. `Verify` 阶段：对每条候选问题并发执行独立对抗性复审，剔除幻觉与误报；
        3. `Summary` 阶段：汇总结算经复审确认的真实隐患列表与摘要。
    """
    ctx.phase("Review")
    changes = str(args.get("changes", "(无具体改动文本，执行常规静态巡检)"))

    # 阶段 1：各维度并行初审
    async def audit(_val: Any, dimension: str, _idx: int) -> Dict[str, Any]:
        prompt = (
            f"请审查以下代码变更中是否存在关于【{dimension}】维度的问题或漏洞：\n"
            f"----------------------------------------\n"
            f"{changes}\n"
            f"----------------------------------------\n"
            f"请提取你发现的具体问题清单。"
        )
        out = await ctx.agent(
            prompt=prompt,
            schema=FINDINGS_SCHEMA,
            label=f"audit:{dimension}",
            phase="Review",
        )
        findings = out.get("findings", []) if isinstance(out, dict) else []
        ctx.log(f"维度 '{dimension}' 初审发现 {len(findings)} 个潜在隐患")
        return {"dimension": dimension, "findings": findings}

    # 阶段 2：逐项对抗性复审验证 (Verify)
    async def verify(audited: Dict[str, Any], dimension: str, _idx: int) -> Dict[str, Any]:
        ctx.phase("Verify")
        findings = audited.get("findings", [])
        if not findings:
            return {"dimension": dimension, "confirmed": []}

        # Why: 通过默认参数 f=f 显式绑定循环迭代项，避免列表推导式闭包晚绑定导致重复验证最后一条问题
        verdicts = await ctx.parallel(
            [
                (
                    lambda f=f: ctx.agent(
                        prompt=f"请依据代码变更严格复核该潜在问题是否确实存在（排除误报）：\n问题：{f}\n代码：\n{changes}",
                        schema=VERDICT_SCHEMA,
                        label=f"verify:{dimension}:{f.get('title', 'finding')}",
                        phase="Verify",
                    )
                )
                for f in findings
            ]
        )

        confirmed = []
        for f, v in zip(findings, verdicts):
            if isinstance(v, dict) and v.get("isReal"):
                confirmed.append({**f, "reason": v.get("reason", "已确认")})

        ctx.log(
            f"维度 '{dimension}' 复审确认真实问题 {len(confirmed)} 项 (排除误报 {len(findings) - len(confirmed)} 项)"
        )
        return {"dimension": dimension, "confirmed": confirmed}

    # 执行流式 pipeline：每个维度独立完成 audit -> verify，无需强等其他维度初审全部结束
    results = await ctx.pipeline(DIMENSIONS, audit, verify)

    # 阶段 3：汇总报告
    ctx.phase("Summary")
    all_confirmed = []
    for r in results:
        if isinstance(r, dict):
            all_confirmed.extend(r.get("confirmed", []))

    ctx.log(f"代码审查流水线全部完成，共计确认 {len(all_confirmed)} 项关键问题！")
    return {
        "status": "success",
        "total_confirmed": len(all_confirmed),
        "confirmed_findings": all_confirmed,
        "summary": f"针对代码改动的 {len(DIMENSIONS)} 大维度并行审查完毕，共确认 {len(all_confirmed)} 项真实问题。",
    }


# ==========================================
# 2. 工作流集中注册表管理器 (WorkflowRegistry)
# ==========================================
class WorkflowRegistry:
    """集中式管理所有已注册可信工作流的元数据与异步编排脚本。"""

    def __init__(self) -> None:
        self._workflows: Dict[str, Tuple[Dict[str, Any], Callable[..., Any]]] = {}
        # 默认内置注册多维度代码审查流水线
        self.register(REVIEW_CHANGES_META, workflow_review_changes)

    def register(self, meta: Dict[str, Any], script_fn: Callable[..., Any]) -> None:
        """校验元数据并注册工作流；同名注册覆盖既有条目。"""
        validated = validate_meta(meta)
        name = validated["name"]
        self._workflows[name] = (validated, script_fn)

    def get(self, name: str) -> Tuple[Dict[str, Any], Callable[..., Any]]:
        """按名称获取工作流 `(meta, script_fn)`；未知名称时抛出带可用列表提示的 `WorkflowInputError`。"""
        if name not in self._workflows:
            available = ", ".join(self._workflows.keys())
            raise WorkflowInputError(f"未知工作流 '{name}'。当前支持的工作流包括: {available}")
        return self._workflows[name]

    def list_workflows(self) -> List[Dict[str, Any]]:
        """列出当前所有已注册工作流的元数据列表。"""
        return [meta for meta, _ in self._workflows.values()]
