#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理 + LLM 评判 一条龙入口。

工作流：
  1) infer.batch_infer_from_file: 逐题驱动模型，带工具调用（code/shell），
     每题独立 local_sandbox 会话，自动把附件写入沙盒工作目录。
  2) run_judge.py: 调 LLMJudge 对推理输出做判题。

用法示例：
  # DeepSeek 官方（推荐，首选公开可用）
  export DEEPSEEK_API_KEY=sk-...
  python infer_and_judge.py -i bench.jsonl -o ./out \\
      --model deepseek-reasoner --judge_model deepseek-chat

  # 关闭工具 / 不给文件（对照实验）
  python infer_and_judge.py -i bench.jsonl -o ./out --model deepseek-reasoner --no_tools
  python infer_and_judge.py -i bench.jsonl -o ./out --model deepseek-reasoner --no_files

  # 跳过推理仅评判已有结果
  python infer_and_judge.py --skip_infer --inference_jsonl ./out/inference_xxx.jsonl \\
      --judge_model deepseek-chat -o ./out --model deepseek-reasoner

工具使用说明：
  - 默认开启工具调用（code=Python，terminal=Shell），在本地 subprocess 中执行
  - 工具的工作目录由 local_sandbox.py 管理（每题一个 tmp 目录）
  - 请在可信环境下运行；如需强隔离可在外层套 docker/firejail

推理与评判文件命名（同一时间戳 ts）：
  avg_of_n=1 : inference_{model}_{ts}.jsonl → judgment_{model}_{ts}.json
  avg_of_n>1 : inference_{model}_avg{n}_{ts}_run{k}.jsonl → judgment_{model}_{ts}_run{k}.json
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# 保证 infer / api / llm_judge 等模块可被导入
SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer import (  # noqa: E402
    SANDBOX_MODE_PERSISTENT_TASK,
    VALID_SANDBOX_MODES,
    batch_infer_from_file,
    load_api_config,
)

# 默认输入/输出路径，可在命令行用 -i / -o 覆盖
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "infer_outputs"
DEFAULT_INPUT = str(SCRIPT_DIR / "bench.jsonl")



def main() -> None:
    parser = argparse.ArgumentParser(description="推理 + LLM 评判一条龙")
    parser.add_argument(
        "-i", "--input",
        default=str(DEFAULT_INPUT),
        help=f"题目 JSON / JSONL（默认: {DEFAULT_INPUT}）",
    )
    parser.add_argument(
        "-o", "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"推理与评判输出目录（默认: {DEFAULT_OUTPUT_DIR}）",
    )
    parser.add_argument("--model", required=True, help="推理模型名（与 api_config.yaml 中键一致）")
    parser.add_argument("--no_thinking", action="store_true", help="关闭 thinking 模式")
    parser.add_argument(
        "--no_tools",
        action="store_true",
        help="关闭工具调用（不传则默认开启工具）",
    )
    parser.add_argument(
        "--tools",
        dest="force_tools",
        action="store_true",
        help="显式开启工具调用（与默认相同；若曾传 --no_tools，本项优先开启）",
    )
    parser.add_argument(
        "--no_files",
        action="store_true",
        help="不向 sandbox 提供文件，并从题目中去掉文件提示块；该模式同时强制关闭工具",
    )
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--max_retries", type=int, default=10)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--max_iterations", type=int, default=30)
    parser.add_argument("--avg_of_n", type=int, default=1)
    parser.add_argument("--base_seed", type=int, default=None)
    parser.add_argument(
        "--sandbox_mode",
        choices=sorted(VALID_SANDBOX_MODES),
        default=SANDBOX_MODE_PERSISTENT_TASK,
        help="sandbox 生命周期：persistent_task=整题持久化，fresh_per_round=每轮工具调用前重建",
    )

    parser.add_argument("--judge_model", default="deepseek-chat", help="评判模型名（见 api.py 中 config 字典）")
    parser.add_argument("--judge_workers", type=int, default=64, help="评判并发线程数")

    parser.add_argument(
        "--skip_infer",
        action="store_true",
        help="跳过推理，仅对已有 jsonl 评判（需同时传 --inference_jsonl）",
    )
    parser.add_argument(
        "--inference_jsonl",
        type=str,
        default=None,
        help="与 --skip_infer 联用：已有推理结果路径",
    )
    parser.add_argument(
        "--skip_judge",
        action="store_true",
        help="只跑推理，不跑评判",
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_infer:
        inp = Path(args.input)
        if not inp.is_file():
            print(f"错误: 输入文件不存在: {inp}")
            print(f"请将题目放到默认路径或传 -i 覆盖（默认: {DEFAULT_INPUT}）")
            sys.exit(1)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = args.model
    variant_parts = []
    if args.no_files:
        variant_parts.append("nofiles_notools")
    if args.sandbox_mode != SANDBOX_MODE_PERSISTENT_TASK:
        variant_parts.append(args.sandbox_mode)
    variant_tag = f"_{'_'.join(variant_parts)}" if variant_parts else ""

    inference_paths: list[str] = []

    if args.skip_infer:
        if not args.inference_jsonl or not Path(args.inference_jsonl).is_file():
            print("错误: --skip_infer 时需要有效的 --inference_jsonl")
            sys.exit(1)
        inference_paths = [str(Path(args.inference_jsonl).resolve())]
    else:
        if args.avg_of_n > 1:
            stem_jsonl = output_dir / f"inference_{model_name}{variant_tag}_avg{args.avg_of_n}_{ts}.jsonl"
        else:
            stem_jsonl = output_dir / f"inference_{model_name}{variant_tag}_{ts}.jsonl"

        mc = load_api_config(model_name)
        base_url = mc.get("azure_endpoint", "")  # str 或 List[str] 均可
        api_key = mc.get("api_key", "")
        api_version = mc.get("api_version", "2024-03-01-preview")

        if args.no_files:
            tool_mode = False
        elif args.force_tools:
            tool_mode = True
        elif args.no_tools:
            tool_mode = False
        else:
            tool_mode = True

        print("=" * 60)
        print("阶段 1/2: 推理")
        print(f"工具调用: {'开启' if tool_mode else '关闭'}")
        print(f"文件提供: {'关闭' if args.no_files else '开启'}")
        print(f"sandbox 模式: {args.sandbox_mode}")
        print("=" * 60)
        _, inference_paths = batch_infer_from_file(
            input_path=args.input,
            model_name=model_name,
            base_url=base_url,
            api_version=api_version,
            api_key=api_key,
            max_retries=args.max_retries,
            max_workers=args.max_workers,
            delay_between_requests=args.delay,
            thinking_mode=not args.no_thinking,
            tool_mode=tool_mode,
            save_results=True,
            output_dir=str(output_dir),
            max_iterations=args.max_iterations,
            avg_of_n=args.avg_of_n,
            base_seed=args.base_seed,
            output_jsonl=str(stem_jsonl),
            no_files=args.no_files,
            sandbox_mode=args.sandbox_mode,
        )
        print("推理完成，输出文件:")
        for p in inference_paths:
            print(f"  {p}")

    if args.skip_judge:
        print("已跳过评判 (--skip_judge)")
        return

    print("=" * 60)
    print("阶段 2/2: LLM 评判")
    print("=" * 60)

    run_judge_py = SCRIPT_DIR / "run_judge.py"
    multi = len(inference_paths) > 1
    for k, inf_path in enumerate(inference_paths):
        if multi:
            judge_json = output_dir / f"judgment_{model_name}{variant_tag}_{ts}_run{k}.json"
            print(f"--- 评测 run{k} ---")
        else:
            judge_json = output_dir / f"judgment_{model_name}{variant_tag}_{ts}.json"
        cmd = [
            sys.executable,
            str(run_judge_py),
            "-i",
            inf_path,
            "-o",
            str(judge_json),
            "-m",
            args.judge_model,
            "-w",
            str(args.judge_workers),
            "-n",
            "-1",
        ]
        print("执行:", " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(SCRIPT_DIR))
        if r.returncode != 0:
            print(f"评判进程退出码: {r.returncode}", file=sys.stderr)
            sys.exit(r.returncode)

    print("=" * 60)
    print("全部完成")
    for p in inference_paths:
        print(f"  推理 jsonl: {p}")
    if multi:
        for k in range(len(inference_paths)):
            print(f"  评判 JSON:  {output_dir / f'judgment_{model_name}{variant_tag}_{ts}_run{k}.json'}")
    else:
        print(f"  评判 JSON:  {output_dir / f'judgment_{model_name}{variant_tag}_{ts}.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
