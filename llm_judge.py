#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM作为评判者的实现
用于判断模型回答与标准答案的一致性
"""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import sys
import os

# 添加父目录到路径以导入api模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api import LLMClient


class LLMJudge:
    """LLM评判者类"""

    def __init__(self, judge_model="gpt4o", max_workers=32):
        """
        初始化LLM评判者

        Args:
            judge_model: 用作评判者的模型名称
            max_workers: 并行处理的工作线程数
        """
        self.judge_model = judge_model
        self.max_workers = max_workers
        self.client = LLMClient(model=judge_model)

        # 评判提示词模板
        self.judge_prompt_template = """You are a judge who needs to determine whether the given answer is correct.

Question: {question}

Standard Answer: {standard_answer}

Model Response: {model_response}

Please carefully analyze whether the model response is consistent with the standard answer. Consider the following factors:
1. Accuracy of the answer - whether the model response is factually correct
2. Completeness of the answer - whether the model response contains all key information from the standard answer
3. Precision of the answer - for numerical answers, whether they match exactly; for text answers, whether they express the same meaning
4. Due to the possibility of carry-over issues, even if the last digit after the decimal point does not match, the calculation can still be correct.

Please only answer "Correct" or "Incorrect", do not provide any other explanation.

Your judgment:"""

    def judge_single_item(self, item):
        """
        评判单个数据项

        Args:
            item: 包含问题、标准答案和模型回答的字典

        Returns:
            dict: 包含评判结果的字典
        """
        try:
            # 提取数据
            question = item.get("formatted_question", "")
            standard_answer = item.get("final_answer", "")
            # 如果有"gold_answer"就取"gold_answer"，否则取"final_answer"
            if "gold_answer" in item and item["gold_answer"] is not None:
                standard_answer = item["gold_answer"]
            else:
                standard_answer = item.get("answer", "")
            model_response = item.get("last_iteration_output", "")

            task_id = item.get("task_id", "")
            level = item.get("level", "")

            # 构建评判提示词
            judge_prompt = self.judge_prompt_template.format(
                question=question,
                standard_answer=standard_answer,
                model_response=model_response
            )

            # 调用LLM进行评判
            judge_raw = self.client.chat("", judge_prompt)
            if isinstance(judge_raw, dict):
                judge_response = (judge_raw.get("content") or judge_raw.get("reasoning_content") or "").strip()
            else:
                judge_response = (judge_raw or "").strip()

            # 解析评判结果
            is_correct = "Correct" in judge_response

            out = {
                "task_id": task_id,
                "level": level,
                "question": question,
                "standard_answer": standard_answer,
                "model_response": model_response,
                "judge_response": judge_response,
                "is_correct": is_correct,
                "judge_model": self.judge_model,
            }
            if "sample_index" in item:
                out["sample_index"] = item["sample_index"]
            return out

        except Exception as e:
            print(f"评判失败 (task_id: {item.get('task_id', 'unknown')}): {e}")
            err = {
                "task_id": item.get("task_id", ""),
                "level": item.get("level", ""),
                "question": item.get("formatted_question", ""),
                "standard_answer": item.get("final_answer", ""),
                "model_response": item.get("model_response", ""),
                "judge_response": f"评判失败: {e}",
                "is_correct": False,
                "judge_model": self.judge_model,
                "error": str(e),
            }
            if "sample_index" in item:
                err["sample_index"] = item["sample_index"]
            return err

    def judge_batch(self, data, max_workers=None):
        """
        批量评判数据

        Args:
            data: 要评判的数据列表
            max_workers: 并行工作线程数，如果为None则使用初始化时的设置

        Returns:
            list: 评判结果列表
        """
        if max_workers is None:
            max_workers = self.max_workers

        tqdm.write(
            f"开始批量评判，共 {len(data)} 条数据，使用 {max_workers} 个并行线程",
            file=sys.stderr,
        )

        results = []
        futures = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for item in data:
                futures.append(executor.submit(self.judge_single_item, item))

            pbar = tqdm(
                as_completed(futures),
                total=len(futures),
                desc="评判进度",
                unit="条",
                file=sys.stderr,
                mininterval=0.3,
                dynamic_ncols=True,
            )
            for future in pbar:
                result = future.result()
                if result:
                    results.append(result)
                    correct_count = sum(1 for r in results if r.get("is_correct", False))
                    accuracy = correct_count / len(results) * 100 if results else 0.0
                    pbar.set_postfix_str(f"准确率 {accuracy:.1f}%")

        return results

    def load_data_from_json(self, json_file_path):
        """
        从JSON或JSONL文件加载数据

        Args:
            json_file_path: JSON或JSONL文件路径

        Returns:
            list: 数据列表
        """
        try:
            # 尝试作为JSON文件加载
            try:
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print(f"成功加载 {len(data)} 条数据从JSON文件: {json_file_path}")
                return data
            except json.JSONDecodeError:
                # 如果JSON解析失败，尝试作为JSONL文件加载
                data = []
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if line:  # 跳过空行
                            try:
                                item = json.loads(line)
                                data.append(item)
                            except json.JSONDecodeError as e:
                                print(f"警告：第 {line_num} 行JSON解析失败: {e}")
                                continue

                if data:
                    print(f"成功加载 {len(data)} 条数据从JSONL文件: {json_file_path}")
                    return data
                else:
                    print(f"错误：JSONL文件中没有有效数据")
                    return []

        except Exception as e:
            print(f"加载文件失败: {e}")
            return []

    def save_results(self, results, output_file):
        """
        保存评判结果

        Args:
            results: 评判结果列表
            output_file: 输出文件路径
        """
        try:
            # 保存为JSON格式
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")

        except Exception as e:
            print(f"保存结果失败: {e}")

    def generate_summary(self, results):
        """
        生成评判结果摘要

        Args:
            results: 评判结果列表

        Returns:
            dict: 摘要统计信息
        """
        if not results:
            return {}

        total_count = len(results)
        correct_count = sum(1 for r in results if r.get("is_correct", False))
        accuracy = correct_count / total_count * 100

        # 按难度级别统计
        level_stats = {}
        for result in results:
            level = result.get("level", "unknown")
            if level not in level_stats:
                level_stats[level] = {"total": 0, "correct": 0}
            level_stats[level]["total"] += 1
            if result.get("is_correct", False):
                level_stats[level]["correct"] += 1

        # 计算各级别准确率
        for level in level_stats:
            total = level_stats[level]["total"]
            correct = level_stats[level]["correct"]
            level_stats[level]["accuracy"] = correct / total * 100 if total > 0 else 0

        summary = {
            "total_count": total_count,
            "correct_count": correct_count,
            "overall_accuracy": accuracy,
            "level_statistics": level_stats,
            "judge_model": self.judge_model
        }

        return summary

    def print_summary(self, summary):
        """
        打印评判结果摘要

        Args:
            summary: 摘要统计信息
        """
        if not summary:
            print("没有可用的摘要信息")
            return

        print("\n" + "="*60)
        print("评判结果摘要")
        print("="*60)
        print(f"评判模型: {summary['judge_model']}")
        print(f"总题目数: {summary['total_count']}")
        print(f"正确题目数: {summary['correct_count']}")
        print(f"总体准确率: {summary['overall_accuracy']:.2f}%")
        print()

        print("按难度级别统计:")
        for level, stats in summary['level_statistics'].items():
            print(f"  难度 {level}: {stats['correct']}/{stats['total']} = {stats['accuracy']:.2f}%")
        print("="*60)


def main():
    """主函数"""
    # 配置参数
    input_json_file = "./outputs/inference.json"
    output_json_file = "./outputs/judgments.json"
    judge_model = "deepseek-chat"  # 可以用其他模型作为评判者
    max_workers = 64

    # 创建评判者
    judge = LLMJudge(judge_model=judge_model, max_workers=max_workers)

    # 加载数据
    data = judge.load_data_from_json(input_json_file)
    if not data:
        print("没有加载到数据，程序退出")
        return

    # 批量评判
    results = judge.judge_batch(data)

    # 保存结果
    judge.save_results(results, output_json_file)

    # 生成并打印摘要
    summary = judge.generate_summary(results)
    judge.print_summary(summary)


if __name__ == "__main__":
    main()
