#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单题 demo：给一个（或多个）本地文件 + 一句问题，直接跑一遍模型 + 工具（code/shell）
的多轮推理，并把整个过程漂亮地打印出来。不依赖 bench 文件。

用法：
  export DEEPSEEK_API_KEY=sk-...
  python try_one.py \
      --file report.xlsx \
      --question "帮我汇总 Q3 收入并画出趋势" \
      --model deepseek-reasoner

常用开关：
  --file path [--file path2 ...]   传给沙盒的文件（任意格式；放到工作目录）
  --no_tools                       关闭工具调用，纯文本推理
  --no_thinking                    关闭 thinking 模式
  --max_iterations N               模型最多跑多少轮（默认 15）
  --save-trace out.json            把整条轨迹存成 json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer import (  # noqa: E402
    SANDBOX_MODE_PERSISTENT_TASK,
    batch_infer,
    load_api_config,
)

# ---------------- 终端美化 ----------------
_USE_COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR", "") == ""


def _c(text: str, code: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _bold(text: str) -> str: return _c(text, "1")
def _dim(text: str) -> str: return _c(text, "2")
def _cyan(text: str) -> str: return _c(text, "36")
def _green(text: str) -> str: return _c(text, "32")
def _yellow(text: str) -> str: return _c(text, "33")
def _red(text: str) -> str: return _c(text, "31")
def _magenta(text: str) -> str: return _c(text, "35")


def _rule(title: str = "", color=_cyan) -> None:
    bar = "─" * 72
    if title:
        print(color(f"─── {title} {bar[len(title) + 5:]}"))
    else:
        print(color(bar))


def _truncate(text: str, n: int = 2000) -> str:
    if text is None:
        return ""
    if len(text) <= n:
        return text
    return text[:n] + _dim(f"  …(truncated, total {len(text)} chars)")


# ---------------- 打印推理过程 ----------------
def print_trajectory(result: Dict[str, Any]) -> None:
    """把 batch_infer 返回的单个 result pretty-print 成人类可读的多轮轨迹。"""
    history = result.get("conversation_history") or []
    if not history:
        _rule("空轨迹", _yellow)
        return

    round_idx = 0
    for msg in history:
        role = msg.get("role", "?")
        if role == "user":
            _rule(f"USER", _magenta)
            content = msg.get("content") or ""
            if isinstance(content, list):
                # multimodal / structured content
                for seg in content:
                    if isinstance(seg, dict) and seg.get("type") == "text":
                        print(_truncate(seg.get("text", "")))
                    else:
                        print(_dim(f"[non-text content: {seg.get('type', type(seg).__name__)}]"))
            else:
                print(_truncate(str(content)))
        elif role == "assistant":
            round_idx += 1
            _rule(f"ASSISTANT · round {round_idx}", _cyan)
            reasoning = msg.get("reasoning_content") or ""
            if reasoning:
                print(_dim("── reasoning ──"))
                print(_truncate(reasoning, 1200))
            content = msg.get("content") or ""
            if content:
                print(_bold("── content ──"))
                print(_truncate(str(content)))
            tool_calls = msg.get("tool_calls") or []
            for tc in tool_calls:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                name = fn.get("name", "?")
                args_raw = fn.get("arguments", "")
                try:
                    args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                except Exception:
                    args = args_raw
                print(_yellow(f"── tool call → {name} ──"))
                if isinstance(args, dict):
                    for k, v in args.items():
                        label = _dim(f"{k}:")
                        print(f"{label} {_truncate(str(v), 1200)}")
                else:
                    print(_truncate(str(args), 1200))
        elif role == "tool":
            name = msg.get("name") or "tool"
            content = msg.get("content") or ""
            try:
                parsed = json.loads(content) if isinstance(content, str) else content
            except Exception:
                parsed = None
            _rule(f"TOOL RESULT ← {name}", _green)
            if isinstance(parsed, dict) and {"code", "stdout", "stderr"} & set(parsed):
                rc = parsed.get("code", "?")
                color = _green if rc == 0 else _red
                print(color(f"exit={rc}"))
                if parsed.get("stdout"):
                    print(_bold("stdout:"))
                    print(_truncate(parsed["stdout"], 2000))
                if parsed.get("stderr"):
                    print(_bold("stderr:"))
                    print(_truncate(parsed["stderr"], 1200))
            else:
                print(_truncate(str(content), 2000))
        elif role == "system":
            _rule("SYSTEM", _dim)
            print(_dim(_truncate(str(msg.get("content", "")), 600)))
        else:
            _rule(f"{role.upper()}", _dim)
            print(_truncate(json.dumps(msg, ensure_ascii=False), 600))

    # 最终答案
    final = result.get("last_iteration_output") or result.get("final_model_output")
    _rule("FINAL ANSWER", _green)
    print(_truncate(final or "(空)", 4000))

    # 小结
    _rule("STATS", _dim)
    print(_dim(
        f"rounds={result.get('iteration_count', '?')}  "
        f"success={result.get('success', '?')}  "
        f"model={result.get('model_name', '?')}  "
        f"sandbox={result.get('sandbox_mode', '?')}"
    ))


# ---------------- 主流程 ----------------
def build_item(question: str, files: List[str]) -> Dict[str, Any]:
    prewrites: List[Dict[str, Any]] = []
    for fp in files:
        p = Path(fp).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到文件: {p}")
        prewrites.append({
            "filename": p.name,
            "fpath": str(p),
            "binary": True,
        })

    # 把文件名拼到问题末尾，模型就知道工作目录下有哪些文件
    if prewrites:
        filenames = "\n".join(it["filename"] for it in prewrites)
        formatted_question = (
            f"{question.strip()}\n\n"
            f"Here {'is' if len(prewrites) == 1 else 'are'} the "
            f"{'file' if len(prewrites) == 1 else 'files'}:\n{filenames}"
        )
    else:
        formatted_question = question.strip()

    return {
        "task_id": "demo",
        "level": "demo",
        "formatted_question": formatted_question,
        "prewrites": prewrites,
        "final_answer": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="单题 demo：本地文件 + 一句问题 → 多轮 tool-call 推理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="api_config.yaml 中的模型键")
    parser.add_argument("-q", "--question", required=True, help="要问的问题")
    parser.add_argument(
        "-f", "--file",
        action="append",
        default=[],
        help="本地文件路径；可多次指定。文件会被写入沙盒工作目录供模型读取",
    )
    parser.add_argument("--no_tools", action="store_true", help="关闭工具调用")
    parser.add_argument("--no_thinking", action="store_true", help="关闭 thinking 模式")
    parser.add_argument("--max_iterations", type=int, default=15)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None, help="推理 seed")
    parser.add_argument("--save-trace", type=str, default=None, help="把完整结果 JSON 写到该路径")

    args = parser.parse_args()

    item = build_item(args.question, args.file)

    mc = load_api_config(args.model)
    if not mc:
        print(_red(f"❌ 模型 {args.model} 在 api_config.yaml 中未配置"))
        return 2
    base_url = mc.get("azure_endpoint", "")
    api_key = mc.get("api_key", "")
    api_version = mc.get("api_version", "2024-03-01-preview")
    if not api_key:
        print(_red(
            f"❌ 模型 {args.model} 缺少 api_key。"
            f" 请在 api_config.yaml 里填写，或设置对应的环境变量（api_key_env）。"
        ))
        return 2

    _rule("QUESTION", _magenta)
    print(item["formatted_question"])
    if item["prewrites"]:
        _rule("FILES", _magenta)
        for it in item["prewrites"]:
            size = Path(it["fpath"]).stat().st_size
            print(f"  {it['filename']}  ({size} bytes)  ← {it['fpath']}")
    _rule("RUN", _cyan)
    print(_dim(
        f"model={args.model}  tools={'off' if args.no_tools else 'on'}  "
        f"thinking={'off' if args.no_thinking else 'on'}  "
        f"max_iterations={args.max_iterations}"
    ))

    results, _ = batch_infer(
        infer_data=[item],
        model_name=args.model,
        base_url=base_url,
        api_version=api_version,
        api_key=api_key,
        max_retries=args.max_retries,
        max_workers=1,
        delay_between_requests=0.0,
        thinking_mode=not args.no_thinking,
        tool_mode=not args.no_tools,
        save_results=False,
        output_dir="",
        max_iterations=args.max_iterations,
        avg_of_n=1,
        base_seed=args.seed,
        output_jsonl=None,
        no_files=False,
        sandbox_mode=SANDBOX_MODE_PERSISTENT_TASK,
    )

    if not results:
        print(_red("❌ 没有返回结果"))
        return 1

    result = results[0]
    print_trajectory(result)

    if args.save_trace:
        Path(args.save_trace).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(_dim(f"\n📄 完整结果已保存: {args.save_trace}"))

    return 0 if result.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
