"""
runner.py - 工作流 Agent 执行代理与测试模拟器 (Workflow Agent Runner)

在架构中的角色：
    充当 `ExecutionState.agent()` 与大模型接口（或确定性模拟器）之间的适配器：
    把单步结构化提示词、JSON Schema 约束翻译为无工具单轮调用，并做容错 JSON 提取。

解决的核心痛点：
    1. 大模型即便在“仅返回 JSON”约束下仍常包裹 Markdown 代码块（```json ...```）或在正文前后
       附带解释文本；`_parse_runner_json` 先剥离围栏再定位首段完整 JSON 对象，大幅减少无谓重试；
    2. 当模型确实返回不可解析文本时，把原始字符串交由上层 `SimpleJsonSchema` 触发一次纠偏重试，
       而不是在提取阶段直接崩溃中断整条并行流水线；
    3. `MockAgentRunner` 基于 SHA-256 确定性输出审查结果，支撑零 API 费用单测、Demo 与续跑缓存验证。

暴露的核心类：
    - `RunnerOutput`: 单次执行结果与 Token 估算封装
    - `WorkflowAgentRunner`: 真实大模型单步结构化执行器
    - `MockAgentRunner`: 确定性模拟执行器
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from coding_agent.llm import call_llm
from coding_agent.workflow.primitives import WorkflowInputError, _stable_hash


@dataclass(frozen=True)
class RunnerOutput:
    """工作流子 `agent()` 执行输出与 Token 消耗估算封装。"""

    value: Any
    tokens: int


def _parse_runner_json(text: str) -> Any:
    """
    健壮地从大模型回复中提取并反序列化 JSON 对象。

    支持：
        - 剥离首尾 ``` / ```json Markdown 代码围栏；
        - 当整体解析失败时，从首个 `{` 起用 `raw_decode` 截取合法 JSON 对象。
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        lines = lines[1:] if lines else lines
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for pos, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                val, _ = decoder.raw_decode(stripped[pos:])
                return val
            except json.JSONDecodeError:
                continue
        raise WorkflowInputError("大模型未返回合法的 JSON 格式内容")


class WorkflowAgentRunner:
    """真实大模型工作流 `agent()` 执行器（支持传入自定义 `llm_caller` 以便离线单测）。"""

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        llm_caller: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.system_prompt = system_prompt or (
            "你是一个专注执行特定编排子任务的工作流 Agent。"
            "只完成分配给你的单步指令。如果要求输出结构化 JSON，请严格仅返回 JSON 对象，禁止输出任何多余闲聊！"
        )
        self._llm_caller = llm_caller

    def run(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        label: Optional[str] = None,
    ) -> RunnerOutput:
        """
        执行单个工作流子任务。

        参数:
            prompt: 子步骤指令正文。
            schema: 可选 JSON Schema 约束；传入时在提示末尾附加结构化输出声明并尝试解析 JSON。
            label: 可选步骤标签（兼容统一 Runner 接口）。

        返回值:
            `RunnerOutput(value=..., tokens=...)`；若 JSON 解析失败则返回原始字符串交由上层自愈重试。
        """
        _ = label
        request_text = prompt
        if schema is not None:
            schema_json = json.dumps(schema, ensure_ascii=False, indent=2)
            request_text += (
                f"\n\n【结构化输出强制规范】：\n"
                f"请务必输出严格匹配以下 JSON Schema 的单个 JSON 对象：\n"
                f"{schema_json}"
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": request_text},
        ]

        caller = self._llm_caller if self._llm_caller is not None else call_llm
        resp = caller(messages=messages, tools=None)
        raw_text = (resp.content if hasattr(resp, "content") else resp.get("content")) or ""

        if schema is None:
            value: Any = raw_text
        else:
            try:
                value = _parse_runner_json(raw_text)
            except WorkflowInputError:
                # Why: 解析失败不在此处直接抛异常，而是原样交给上层 ExecutionState.agent()
                # 触发 SimpleJsonSchema 校验失败并附带报错详情进行一次自动重试自愈。
                value = raw_text

        estimated_tokens = len(request_text) // 3 + len(raw_text) // 3
        return RunnerOutput(value=value, tokens=estimated_tokens)


class MockAgentRunner:
    """高保真确定性模拟执行器（基于 `_stable_hash`，供单元测试与无网络 Demo 使用）。"""

    def run(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        label: Optional[str] = None,
    ) -> RunnerOutput:
        """按 Schema 特征确定性生成合规响应，确保跨次/跨进程运行行为可复现。"""
        if schema is None:
            value = f"[mock] {label or prompt[:40]}"
            tokens = len(prompt) // 4 + len(value) // 4
            return RunnerOutput(value, tokens)

        props = schema.get("properties", {})
        if "findings" in props:
            n = 1 + (_stable_hash(prompt) % 2)
            severities = ["high", "medium", "low"]
            value = {
                "findings": [
                    {
                        "title": f"[{label or 'audit'}] 潜在安全隐患 #{i + 1}",
                        "severity": severities[_stable_hash(prompt + str(i)) % 3],
                    }
                    for i in range(n)
                ]
            }
        elif "isReal" in props:
            is_real = _stable_hash(prompt) % 4 != 0
            value = {
                "isReal": is_real,
                "reason": "代码复现确认真实存在" if is_real else "经推演属于偶发误报，未能复现",
            }
        else:
            value = {"result": f"mock_completed for {label or 'agent'}"}

        tokens = len(prompt) // 4 + len(json.dumps(value)) // 4
        return RunnerOutput(value, tokens)
