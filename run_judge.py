#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM评判者命令行工具
用于运行LLM评判任务
"""

import argparse
import sys
import os
from llm_judge import LLMJudge


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="LLM评判者命令行工具")

    parser.add_argument(
        "-i", "--input",
        required=True,
        help="输入JSON或JSONL文件路径"
    )

    parser.add_argument(
        "-o", "--output",
        default="judgment_results.json",
        help="输出JSON文件路径 (默认: judgment_results.json)"
    )

    parser.add_argument(
        "-m", "--model",
        default="gpt5-nano",
        help="评判模型名称 (默认: gpt4o)"
    )

    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=64,
        help="并行工作线程数 (默认: 4)"
    )

    parser.add_argument(
        "-n", "--num-samples",
        type=int,
        default=-1,
        help="处理的样本数量，-1表示处理全部 (默认: -1)"
    )

    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="只显示摘要，不保存详细结果"
    )

    args = parser.parse_args()

    # 检查输入文件是否存在
    if not os.path.exists(args.input):
        print(f"错误：输入文件 {args.input} 不存在")
        sys.exit(1)

    try:
        # 创建评判者
        print(f"初始化评判者，使用模型: {args.model}")
        judge = LLMJudge(judge_model=args.model, max_workers=args.workers)

        # 加载数据
        print(f"加载数据从: {args.input}")
        data = judge.load_data_from_json(args.input)

        if not data:
            print("错误：没有加载到数据")
            sys.exit(1)

        # 限制样本数量
        if args.num_samples > 0 and args.num_samples < len(data):
            data = data[:args.num_samples]
            print(f"限制处理样本数量为: {args.num_samples}")

        print(f"开始评判，共 {len(data)} 条数据")

        # 批量评判
        results = judge.judge_batch(data)

        if not args.summary_only:
            # 保存结果
            print(f"保存结果到: {args.output}")
            judge.save_results(results, args.output)

        # 生成并显示摘要
        summary = judge.generate_summary(results)
        judge.print_summary(summary)

        print("评判任务完成！")

    except KeyboardInterrupt:
        print("\n用户中断执行")
        sys.exit(1)
    except Exception as e:
        print(f"执行出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()