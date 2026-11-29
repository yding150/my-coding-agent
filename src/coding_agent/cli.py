"""
cli.py - Coding Agent 命令行主程序入口（完整运行时 + Goal 目标自驱动闭环收敛版）

架构角色：
    对外暴露终端入口 `main()`（挂载于 `pyproject.toml` 中的 `cagent` 与 `coding-agent` 命令），
    支持三种使用模式：
    1. `cagent demo`：无需 API Key 的离线双阶段演示（One Loop 文件闭环 + Goal Stop Hook 拦截续轮达成闭环）；
    2. `cagent "<指令>"`：单次执行自然语言或 `/goal <验收条件>` 指令后退出；
    3. `cagent`（无参数）：进入交互式多轮 REPL（支持 `/goal`、`/goal <条件>`、`/goal clear` 与后台并发调度）。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import coding_agent.runtime as runtime_mod
from coding_agent.config import WORKDIR, configure_utf8_console, read_repl_line
from coding_agent.goal import GoalController, GoalEvaluation, MockGoalEvaluator
from coding_agent.runtime import (
    agent_lock,
    create_default_tools,
    create_session_messages,
    default_bg_manager,
    default_skill_loader,
    default_team_manager,
    default_tools,
    run_agent_turn,
    session_messages,
    start_runtime_threads,
    stop_runtime_threads,
)


def _make_mock_message(content: Optional[str] = None, tool_calls: Optional[List[Dict[str, Any]]] = None):
    """构造用于离线 Demo 的模拟 ChatCompletionMessage 对象。"""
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


def run_demo_mode() -> int:
    """
    运行无需真实 API Key 的离线双阶段闭环演示模式：
        - 第一阶段（M1.3 离线 Demo 模式）：3 轮工具闭环（列目录 -> 写入 `hello_agent.txt` -> 读取验证 -> 总结）；
        - 第二阶段（Goal Loop 目标闭环）：`/goal` 设立验收条件 -> 第 1 轮口头宣称完成被 `GoalController`
          拦截（`block`）并注回缺失证据反馈 -> 模型执行命令行验证捕获 `exit_code=0` -> 独立评估器放行（`achieved`）。
    """
    configure_utf8_console()
    print("=" * 65)
    print("【M1.3 离线 Demo 模式】: 演示单 Agent 工具闭环 (One Loop)")
    print("=" * 65)

    with tempfile.TemporaryDirectory() as tmp:
        demo_workdir = Path(tmp).resolve()
        demo_tools = create_default_tools(workdir=demo_workdir)
        demo_messages = create_session_messages(workdir=demo_workdir)

        (demo_workdir / "README.txt").write_text("M1 Demo Workspace\n", encoding="utf-8")

        step_index = 0

        def scripted_llm(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]):
            nonlocal step_index
            step_index += 1
            print(f"\n--- [循环第 {step_index} 轮] 模型收到 {len(messages)} 条消息、{len(tools)} 个工具 ---")

            if step_index == 1:
                return _make_mock_message(
                    content="我先列出当前目录文件，再创建测试文件。",
                    tool_calls=[
                        {"id": "call_demo_1", "name": "glob_files", "arguments": {"pattern": "**/*"}}
                    ],
                )
            if step_index == 2:
                return _make_mock_message(
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_demo_2",
                            "name": "write_file",
                            "arguments": {"path": "hello_agent.txt", "content": "Created by M1.3 Agent Loop!\n"},
                        },
                        {
                            "id": "call_demo_3",
                            "name": "read_file",
                            "arguments": {"path": "hello_agent.txt"},
                        },
                    ],
                )
            return _make_mock_message(
                content=(
                    "已完成操作：\n"
                    "1. 列出工作区已有文件 `README.txt`；\n"
                    "2. 创建测试文件 `hello_agent.txt`，并已回读确认内容为 `Created by M1.3 Agent Loop!`。"
                ),
                tool_calls=None,
            )

        user_prompt = "列出当前目录文件并创建一个测试文件 hello_agent.txt"
        print(f"用户指令: {user_prompt}")
        print(f"演示沙箱: {demo_workdir} (退出后自动清理)")
        try:
            run_agent_turn(
                user_prompt,
                tools=demo_tools,
                messages=demo_messages,
                llm_caller=scripted_llm,
                workdir=demo_workdir,
                verbose=True,
            )

            print("\n" + "=" * 65)
            print("【Goal Loop 离线闭环演示】: 演示独立评估器拦截过早退出并自动续轮达成目标")
            print("=" * 65)

            mock_eval = MockGoalEvaluator(
                [
                    GoalEvaluation(
                        ok=False,
                        reason="对话中仅口头声称修好了代码，未见验证命令真实执行输出与 exit_code=0",
                    ),
                    GoalEvaluation(
                        ok=True,
                        reason="已在工具输出中观测到验证脚本输出 '2 passed' 且 exit_code=0",
                    ),
                ]
            )
            demo_goal_ctrl = GoalController(evaluator=mock_eval, block_cap=4)
            demo_goal_tools = create_default_tools(workdir=demo_workdir, goal_controller=demo_goal_ctrl)
            demo_goal_messages = create_session_messages(workdir=demo_workdir)

            goal_step = 0

            def scripted_goal_llm(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]):
                nonlocal goal_step
                _ = (messages, tools)
                goal_step += 1
                if goal_step == 1:
                    return _make_mock_message(
                        content="我已经查看过代码并完成修改，现在任务做完了。",
                        tool_calls=None,
                    )
                if goal_step == 2:
                    return _make_mock_message(
                        content="收到独立评估器拦截反馈，我立即运行验证命令获取退出码证据。",
                        tool_calls=[
                            {
                                "id": "call_goal_verify",
                                "name": "run_shell",
                                "arguments": {
                                    "command": "python -c \"print('2 passed'); print('exit_code=0')\""
                                },
                            }
                        ],
                    )
                return _make_mock_message(
                    content="已运行验证命令，输出为 `2 passed`，确认 `exit_code=0`。",
                    tool_calls=None,
                )

            goal_res = run_agent_turn(
                "/goal 运行验证脚本直到输出 2 passed 且 exit_code=0",
                tools=demo_goal_tools,
                messages=demo_goal_messages,
                llm_caller=scripted_goal_llm,
                workdir=demo_workdir,
                goal_controller=demo_goal_ctrl,
                verbose=True,
                return_result=True,
            )
            print(f"\n[Goal Demo 结果] status={goal_res.status}, reason={goal_res.reason}")
        finally:
            demo_team = getattr(demo_tools, "_team_manager", None)
            if demo_team is not None:
                demo_team.shutdown_all()
            demo_bg = getattr(demo_tools, "_bg_manager", None)
            if demo_bg is not None:
                demo_bg.cleanup_all()

    print("\n" + "=" * 65)
    print("Demo 演示结束：已完成工具闭环与 Goal 自驱动拦截续轮闭环演示。")
    print("=" * 65)
    return 0


def run_interactive_repl() -> int:
    """启动交互式多轮命令行 REPL（支持 `/goal` 命令管理、后台定时/团队唤醒）。"""
    configure_utf8_console()
    print("=" * 65)
    print("Coding Agent 交互式命令行已启动")
    print(f"当前工作区: {WORKDIR}")
    print(f"已挂载工具: {', '.join(default_tools.list_tools())}")
    print(f"可用技能  : {', '.join(default_skill_loader.list_skills()) or '(无)'}")
    print("目标闭环  : /goal <验收条件> | /goal (查看状态) | /goal clear (清除)")
    print("快捷命令  : 输入 'q' / 'exit' / 'quit' 退出，或运行 `cagent demo` 查看离线演示")
    print("=" * 65)

    start_runtime_threads()
    try:
        while True:
            # Why: 若后台 Cron/Team 线程刚抢到锁正在输出响应，先等它释放 agent_lock 再打印提示符，
            # 防止异步日志与提示符混杂，也确保后续 REPL 与后台交互输入状态一致。
            with agent_lock:
                pass

            try:
                forwarded, raw_input = read_repl_line("\n用户输入>> ")
            except (KeyboardInterrupt, EOFError):
                print("\n会话已终止。")
                break

            if forwarded:
                continue
            user_input = raw_input.strip()

            if not user_input:
                continue
            if user_input.lower() in {"q", "exit", "quit"}:
                print("再见！")
                break

            snapshot_len = len(session_messages)
            try:
                # Why: 仅在实际执行本轮交互时持有 agent_lock；等待 input() 期间释放锁，
                # 以便 queue_processor_loop 在会话空闲时能顺畅唤醒执行到期 Cron 或团队事件。
                with agent_lock:
                    run_agent_turn(user_input)
            except Exception as exc:
                # Why: 本轮如果因 API Key 未配置或网络超时失败，将 session_messages 截断回本轮开始前，
                # 避免留下孤立的 user 或未闭合的 assistant(tool_calls) 污染后续交互。
                with agent_lock:
                    del session_messages[snapshot_len:]
                print(f"\n[执行失败]: {exc}", file=sys.stderr)
    finally:
        stop_runtime_threads()
        default_team_manager.shutdown_all()
        default_bg_manager.cleanup_all()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Coding Agent 命令行主入口（挂载至 `cagent` 与 `coding-agent` 脚本命令）。

    :param argv: 命令行参数列表；默认读取 `sys.argv[1:]`。
    :return: 进程退出码（0 表示正常，非 0 表示执行异常）。
    """
    configure_utf8_console()
    parser = argparse.ArgumentParser(
        prog="cagent",
        description="Coding Agent 命令行工具（全功能运行时 + Goal 目标自驱动闭环版）",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="单次执行指令（支持 '/goal <条件>'）；传入 `demo` 运行离线双阶段演示；留空进入交互式 REPL。",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.prompt:
        return run_interactive_repl()

    if len(args.prompt) == 1 and args.prompt[0].lower() == "demo":
        return run_demo_mode()

    single_prompt = " ".join(args.prompt).strip()
    label = "单次目标命令" if single_prompt.startswith("/goal") else "单次指令"
    print("=" * 60)
    print(f"工作区: {WORKDIR}")
    print(f"正在执行{label}: {single_prompt}")
    print("=" * 60)
    try:
        with agent_lock:
            runtime_mod.last_session_result = None
            run_agent_turn(single_prompt)
            last_res = getattr(runtime_mod, "last_session_result", None)
            if (
                last_res is not None
                and getattr(last_res, "status", None) in ("achieved", "failed", "limit", "defer", "error")
                and getattr(last_res, "reason", "")
            ):
                print(f"\n[goal] {last_res.status}: {last_res.reason}")
    except Exception as exc:
        print(f"\n[执行失败]: {exc}", file=sys.stderr)
        return 1
    finally:
        default_team_manager.shutdown_all()
        default_bg_manager.cleanup_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
