#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON → Hard Multi-hop QA Generator (integrated with user's LLMClient)
--------------------------------------------------------------------
- Input: a folder with many .json files (arbitrary schemas)
- Output: questions.jsonl (or .parquet) with verified hard English Q&A + solver

Meets requirements:
1) English-only questions
2) Unique, concise answers (number / short string / bool / short list)
3) Multi-hop (>=3 logical steps across fields/records)
4) High difficulty (audited by a judge LLM)

This script uses YOUR provided LLMClient(model) if available; otherwise it
falls back to the official openai client (optional).

Usage (with your LLMClient):
  python json_qa_generator_integrated.py \
      --in-dir data_json \
      --out out/questions.jsonl \
      --model gpt4o \
      --judge-model gpt4o \
      --per-file 2 \
      --max-tries 5

Optionally output parquet:
  python json_qa_generator_integrated.py --in-dir data_json --out out/questions.parquet --out-format parquet

Output schema (each line JSON when jsonl):
{
  "id": str,
  "src": str,
  "question_en": str,
  "expected_answer": str,
  "solution_approach": str,
  "skills": [str],
  "hops": int,
  "difficulty": "hard",
  "judge_report": {...},
  "schema_summary": {...},
  "is_sampled": bool,
  "original_size": int
}
"""

from __future__ import annotations
import argparse, json, re, uuid
from pathlib import Path
from typing import Any, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading


# ===================== Try to import the USER'S LLMClient =================== #
UserLLMClient: Optional[type] = None
# try:
    # If you run this in the same process where your LLMClient is defined, this works
from api import LLMClient as _UserLLMClient  # type: ignore
UserLLMClient = _UserLLMClient
# except Exception:
#     try:
#         # Or place your pasted code in llm_client.py next to this file
#         from llm_client import LLMClient as _UserLLMClient  # type: ignore
#         UserLLMClient = _UserLLMClient
#     except Exception:
#         UserLLMClient = None


# ======================== Fallback OpenAI (optional) ======================== #
try:
    from openai import OpenAI as _OpenAI
except Exception:
    _OpenAI = None

class FallbackOpenAI:
    def __init__(self, model: str):
        if _OpenAI is None:
            raise RuntimeError("User LLMClient not found and openai not installed.")
        self.cli = _OpenAI()
        self.model = model
    def chat(self, system_prompt: str, prompt: str) -> str:
        resp = self.cli.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1600,
        )
        return resp.choices[0].message.content.strip()

# =============================== Chat Adapter =============================== #
class ChatAdapter:
    """Uniform adapter over user's LLMClient or fallback OpenAI."""
    def __init__(self, model: str):
        if UserLLMClient is not None:
            self.inner = UserLLMClient(model=model)
            self.kind = 'user'
        else:
            self.inner = FallbackOpenAI(model=model)
            self.kind = 'openai'
        self.model = model
    def chat(self, system_prompt: str, prompt: str) -> str:
        if self.kind == 'user':
            out = self.inner.chat(system_prompt, prompt)
            # Some of your models (e.g., reasoning_models=["r1"]) return dict
            if isinstance(out, dict):
                content = (out.get('content') or '').strip()
                if not content:
                    content = (out.get('reasoning_content') or '').strip()
                return content
            return (out or '').strip()
        else:
            return self.inner.chat(system_prompt, prompt)

# ============================ Schema summarization ========================== #

def _type_name(x: Any) -> str:
    if x is None: return "null"
    if isinstance(x, bool): return "bool"
    if isinstance(x, (int, float)): return "number"
    if isinstance(x, str): return "string"
    if isinstance(x, list): return "array"
    if isinstance(x, dict): return "object"
    return type(x).__name__

def summarize_schema(obj: Any, depth: int = 0, max_depth: int = 3, max_list: int = 3) -> Any:
    if depth >= max_depth:
        return {"type": _type_name(obj)}
    if isinstance(obj, dict):
        out = {"type": "object", "keys": {}}
        for k, v in list(obj.items())[:50]:
            out["keys"][k] = summarize_schema(v, depth+1, max_depth, max_list)
        out["num_keys"] = len(obj)
        return out
    if isinstance(obj, list):
        out = {"type": "array", "length": len(obj), "sample": []}
        for item in obj[:max_list]:
            out["sample"].append(summarize_schema(item, depth+1, max_depth, max_list))
        return out
    if isinstance(obj, str):
        s = obj
        if len(s) > 80:
            s = s[:77] + "..."
        return {"type": "string", "example": s}
    if isinstance(obj, (int, float, bool)) or obj is None:
        return {"type": _type_name(obj), "example": obj}
    return {"type": _type_name(obj)}

# ============================= Prompt templates ============================ #

GEN_SYSTEM_FULL = (
    "You are a senior assessment designer for AI that reads arbitrary JSON and\n"
    "writes very hard, unambiguous, multi-hop questions with concise answers.\n"
    "Constraints you MUST follow: \n"
    "- Use ONLY the JSON content; NO external knowledge.\n"
    "- Question MUST be in English.\n"
    "- Answer MUST be unique and very concise (a single number, short string,\n"
    "  boolean, or a short comma-separated list of <= 5 items).\n"
    "- Require at least 2 logical steps across different fields/records.\n"
    "- Handle units consistently and resolve ties deterministically.\n"
    "- CRITICAL: The question MUST be answerable using ONLY the provided JSON data.\n"
    "  Every piece of information needed to solve the question must be present in the JSON.\n"
    "- You can ask questions about maximums, minimums, averages, trends, and comparisons\n"
    "  since you have access to the complete dataset.\n"
    "- Provide a clear step-by-step solution approach that explains how to solve the question.\n"
    "You will output STRICT JSON with the following fields ONLY: \n"
    "{\n  'question_en': str,\n  'expected_answer': str,\n  'solution_approach': str,\n  'skills': [str],\n  'hops': int\n}"
)

GEN_SYSTEM_SAMPLED = (
    "You are a senior assessment designer for AI that reads a SAMPLE of JSON data and\n"
    "writes very hard, unambiguous, multi-hop questions with concise answers.\n"
    "CRITICAL CONTEXT: You only see a SAMPLE of the data when creating the question, while\n"
    "the answerer will have access to the COMPLETE dataset.\n"
    "\n"
    "IMPORTANT UNDERSTANDING: Every record shown in the sample is a real record from the\n"
    "dataset, but there may be additional records or extra values you cannot see. Your\n"
    "question must stay CORRECT even if more data exists beyond the sample. Never rely on\n"
    "the absence of data in the sample or on aggregate counts that could change with more\n"
    "records.\n"
    "\n"
    "Key principles:\n"
    "- Anchor your question on specific, explicitly referenced records and values visible to you.\n"
    "- Ensure the reasoning would still hold if additional entities or years were present.\n"
    "- Use the sample only to discover concrete facts; avoid statements about coverage or totals.\n"
    "- Do NOT mention or allude to the word 'sample' or describe the selection process in the question or solution.\n"
    "\n"
    "Constraints you MUST follow: \n"
    "- Use ONLY the provided JSON content; NO external knowledge.\n"
    "- Question MUST be in English.\n"
    "- Answer MUST be unique and very concise (a single number, short string,\n"
    "  boolean, or a short comma-separated list of <= 5 items).\n"
    "- Require at least 3 logical steps across different fields/records.\n"
    "- Handle units consistently and resolve ties deterministically.\n"
    "- CRITICAL: You must be able to compute the correct answer using only what you can see,\n"
    "  AND the answer must remain correct even if more records exist elsewhere in the dataset.\n"
    "- ALLOWED question types (based on your visible data):\n"
    "  * Calculations involving specific values you can point to directly\n"
    "  * Comparisons between named entities, years, or categories appearing in the sample\n"
    "  * Relationships and patterns that reference explicit values rather than counts of what's missing\n"
    "  * Multi-step reasoning that traces through concrete records\n"
    "- FORBIDDEN question types:\n"
    "  * Questions that depend on how many rows/entities appear in the sample (e.g., 'number of crop types present here')\n"
    "  * Questions assuming complete data coverage (e.g., 'all states', 'only these crops exist')\n"
    "  * Questions requiring evidence that additional data does NOT exist\n"
    "  * Questions that assume a maximum/minimum across entities you cannot fully observe\n"
    "- GOOD question patterns:\n"
    "  * 'What was the difference between [specific value A] and [specific value B]...'\n"
    "  * 'Calculate the [metric] for [specific entity with known values]...'\n"
    "  * 'In [specific year], [specific entity] had [specific value]. What was...'\n"
    "  * 'What percentage of [explicitly listed subset] had [specific condition]...'\n"
    "- CRITICAL: The question MUST explicitly mention the specific year(s) or time period\n"
    "  that the data refers to. Do not ask general questions without specifying the year.\n"
    "- Provide a clear step-by-step solution approach that explains how to solve the question.\n"
    "You will output STRICT JSON with the following fields ONLY: \n"
    "{\n  'question_en': str,\n  'expected_answer': str,\n  'solution_approach': str,\n  'skills': [str],\n  'hops': int\n}"
)

GEN_USER_TMPL_FULL = (
    "Here is the complete JSON data:\n\n"
    "JSON:\n```json\n{json_data}\n```\n\n"
    "Your task: propose ONE very hard, multi-hop question whose answer can be\n"
    "computed deterministically from the complete JSON data. Provide the exact answer\n"
    "and a clear step-by-step solution approach.\n\n"
    "Rules for the answer: \n"
    "- Use ONLY the provided JSON content; NO external knowledge.\n"
    "- CRITICAL: The question MUST be answerable using ONLY the provided JSON data.\n"
    "  Every piece of information needed to solve the question must be present in the JSON.\n"
    "- NEVER guess. If ambiguity exists, resolve deterministically (e.g., tie\n"
    "  by lexicographic order).\n"
    "- Ensure uniqueness: if multiple candidates arise, reduce to exactly one.\n"
    "- Answer must be a primitive (number/string/bool) or a short comma-separated list.\n"
    "- Require at least 2 logical steps across different fields/records.\n"
    "- You can ask about maximums, minimums, averages, trends, and comparisons.\n\n"
    "Rules for the solution approach:\n"
    "- Provide a clear, step-by-step explanation of how to solve the question\n"
    "- Explain what data to look for and how to process it\n"
    "- Show the logical reasoning chain from data to answer\n"
    "- Be specific about which fields/records are used in each step\n"
    "- Keep it concise but comprehensive (2-5 sentences)\n\n"
    "Output STRICT JSON as specified — no commentary."
)

GEN_USER_TMPL_SAMPLED = (
    "Here is a SAMPLE of JSON data for you to design questions:\n\n"
    "JSON:\n```json\n{json_data}\n```\n\n"
    "Sample info: This is {sample_size} records randomly selected from {original_size} total records.\n"
    "The AI answering your question will see all {original_size} records.\n\n"
    "IMPORTANT: The data points in your sample represent the ACTUAL data that exists for\n"
    "those entities. The complete dataset may have more records, but the entities and\n"
    "values you see in your sample are real data points. Design questions that work with\n"
    "the specific data relationships and calculations you can observe.\n\n"
    "Your task: propose ONE very hard, multi-hop question that can be answered using\n"
    "the data relationships and values you can see in this sample. You must be able to\n"
    "determine the correct answer from what you observe. Provide the exact answer and a\n"
    "clear step-by-step solution approach.\n\n"
    "Rules for the question: \n"
    "- Use ONLY the data relationships and values you can observe in this {sample_size}-record sample.\n"
    "- You must be able to determine the correct answer from your sample data.\n"
    "- If ambiguity exists, resolve deterministically (e.g., tie by lexicographic order).\n"
    "- Ensure uniqueness: if multiple candidates arise, reduce to exactly one.\n"
    "- Answer must be a primitive (number/string/bool) or a short comma-separated list.\n"
    "- Require at least 2 logical steps across different fields/records.\n"
    "- GOOD question patterns (work with actual data points you see):\n"
    "  * 'What was the difference between [specific value A] and [specific value B]...'\n"
    "  * 'Calculate the ratio of [specific values from your sample]...'\n"
    "  * 'In [specific year], [specific entity] had [specific value]. What was...'\n"
    "  * 'What percentage of [specific subset] had [specific condition]...'\n"
    "  * 'Based on the data for [specific entities], what was the...'\n"
    "- FORBIDDEN question patterns:\n"
    "  * 'Which state had the highest...' (assumes complete coverage)\n"
    "  * 'What is the maximum across all records...' (assumes you know all records)\n"
    "  * Questions requiring knowledge of entities/values not in your sample\n"
    "  * Questions assuming complete data coverage for any entity\n"
    "- MANDATORY: The question MUST explicitly state the specific year(s) or time period\n"
    "  that the data covers. Example: 'In 2020, what was the difference between...'\n\n"
    "Rules for the solution approach:\n"
    "- Provide a clear, step-by-step explanation of how to solve the question\n"
    "- Explain what data to look for and how to process it\n"
    "- Show the logical reasoning chain from data to answer\n"
    "- Be specific about which fields/records are used in each step\n"
    "- Keep it concise but comprehensive (2-5 sentences)\n"
    "- Base your expected answer ONLY on the data relationships you can see in this sample.\n\nMake sure that even if others see all the remaining information in the table, your answer will still be correct."
    "Output STRICT JSON as specified — no commentary."
)

JUDGE_SYSTEM = (
    "You are a meticulous QA auditor. Decide if a question-answer-solution_approach triplet meets\n"
    "these acceptance criteria: (1) English; (2) Answer is unique and concise;\n"
    "(3) Multi-hop (>=2 steps across distinct fields/records); (4) Hard; (5) Solution approach is clear and logical;\n"
    "(6) Year specification: For SAMPLED data, question MUST mention year/time period; for FULL data, year_specified can be 'NO';\n"
    "(7) Answer correctness: The provided answer must be mathematically/logically correct based on the data;\n"
    "(8) Data completeness: The question MUST be answerable using ONLY the provided JSON data - no external knowledge required.\n"
    "You must verify the answer by following the solution approach step by step using the provided data.\n"
    "Respond in STRICT JSON with fields: {\n"
    "  'unique': 'YES'|'NO',\n  'concise': 'YES'|'NO',\n  'multi_hop': 'YES'|'NO',\n  'steps_estimate': int,\n  'hardness': 1|2|3|4|5,\n  'solution_clear': 'YES'|'NO',\n  'year_specified': 'YES'|'NO',\n  'answer_correct': 'YES'|'NO',\n  'data_complete': 'YES'|'NO',\n  'verification_steps': str,\n  'verdict': 'ACCEPT'|'REJECT',\n  'reasons': str,\n  'suggest_minimal_fix': str\n}"
)

JUDGE_USER_TMPL = ('''
    "SCHEMA (summary only):\n```json\n{schema}\n```\n\n"
    "ORIGINAL DATA:\n```json\n{original_data}\n```\n\n"
    "QUESTION (English):\n"""{q}"""\n\n"
    "ANSWER:\n"""{a}"""\n\n"
    "SOLUTION APPROACH:\n"""{s}"""\n\n"
    "DATA TYPE: {data_type}\n\n"
    "Evaluate strictly against the criteria. Check that the solution approach is clear,\n"
    "logical, correct, and explains how to derive the answer from the data. For year_specified:\n"
    "- If this is SAMPLED data, the question MUST explicitly mention the year or time period\n"
    "- If this is FULL data, year_specified can be 'NO' and still be acceptable\n"
    "CRITICAL: For answer_correct, you must verify the answer by following the solution approach\n"
    "step by step using the original data. Show your verification steps in verification_steps.\n"
    "CRITICAL: For data_complete, verify that the question can be answered using ONLY the provided JSON data.\n"
    "No external knowledge, assumptions, or additional data should be required to solve the question.\n"
    "If any other criterion fails, REJECT and explain. If all pass, ACCEPT. Only output JSON."
''')

# ============================== Answer validation =========================== #

# ================================ Utilities ================================ #

_WRITE_LOCK = threading.Lock()

def write_question_to_file(question_data: Dict[str, Any], output_path: Path, output_format: str = 'jsonl'):
    """实时写入单个问题到输出文件。"""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with _WRITE_LOCK:
            if output_format == 'jsonl':
                with output_path.open('a', encoding='utf-8') as fout:
                    fout.write(json.dumps(question_data, ensure_ascii=False) + "\n")
                    fout.flush()
            else:
                import pandas as pd
                if output_path.exists():
                    df = pd.read_parquet(output_path)
                    new_df = pd.DataFrame([question_data])
                    df = pd.concat([df, new_df], ignore_index=True)
                else:
                    df = pd.DataFrame([question_data])
                df.to_parquet(output_path, index=False)
        print(f"[INFO] 实时写入问题: {question_data.get('id', 'unknown')}")
    except Exception as e:
        print(f"[ERR] 写入问题失败: {e}")

def extract_json_block(text: str) -> Dict[str, Any]:
    """从文本中提取JSON块，支持多种格式"""
    text = text.strip()

    # 如果文本为空，抛出异常
    if not text:
        raise ValueError("Empty response from judge model")

    # 尝试直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试查找代码块中的JSON
    code_blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    for block in code_blocks:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue

    # 尝试查找JSON块（非贪婪匹配）
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    # 尝试查找多个JSON块，取第一个
    matches = re.findall(r"\{[\s\S]*?\}", text)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    # 如果都失败了，抛出异常
    raise ValueError(f"Could not extract valid JSON from: {text[:200]}...")

def is_concise(answer: Any, max_len: int = 80) -> bool:
    return len(str(answer).strip()) <= max_len

def normalize_answer(ans: Any) -> str:
    if isinstance(ans, (int, float)):
        if isinstance(ans, float):
            return f"{ans:.12g}"
        return str(ans)
    if isinstance(ans, bool):
        return "true" if ans else "false"
    if ans is None:
        return "null"
    if isinstance(ans, list):
        return ", ".join(map(str, ans))
    return str(ans).strip()

# ================================== Core ================================== #

BASE_ATTEMPT_STAT_KEYS = [
    'attempts',
    'gen_parse_fail',
    'gen_missing_qa',
    'answer_not_concise',
    'judge_parse_fail',
    'judge_missing_fields',
    'judge_reject_answer',
    'judge_reject_data',
    'judge_reject_verdict',
    'accepted',
]


def _stats_key(prefix: str, key: str) -> str:
    return f"{prefix}{key}" if prefix else key


def empty_attempt_stats() -> Dict[str, int]:
    """单次 generate_for_doc 调用内的尝试统计，同时记录首轮尝试。"""
    stats: Dict[str, int] = {}
    for prefix in ('', 'first_'):
        for key in BASE_ATTEMPT_STAT_KEYS:
            stats[_stats_key(prefix, key)] = 0
    return stats


def merge_attempt_stats(total: Dict[str, int], part: Dict[str, int]) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + v


def bump_stat(stats: Dict[str, int], key: str, attempt: int) -> None:
    stats[key] += 1
    if attempt == 1:
        stats[f'first_{key}'] += 1


def format_checkpoint_line(
    milestone_attempts: int,
    window: Dict[str, int],
    jsum: Dict[str, Any],
) -> str:
    """人类可读的一行首轮检查点日志。"""
    rej = jsum.get('judge_reject_total', 0)
    ev = jsum.get('judge_structured_ok_evaluated', 0)
    ratio = jsum.get('judge_reject_ratio_of_evaluated')
    return (
        f"[CHECKPOINT] 首轮尝试累计>={milestone_attempts} 次 | "
        f"本窗口 first_attempts={window.get('first_attempts', 0)}, "
        f"进入judge有效判定={ev}, 通过={window.get('first_accepted', 0)}, "
        f"judge过滤={rej} "
        f"(answer:{window.get('first_judge_reject_answer', 0)} "
        f"data:{window.get('first_judge_reject_data', 0)} "
        f"verdict:{window.get('first_judge_reject_verdict', 0)}), "
        f"filter率=judge过滤/(judge过滤+通过)={ratio!r}"
    )


def summarize_judge_stats(s: Dict[str, int], prefix: str = '') -> Dict[str, Any]:
    """Judge 判错占比：分母为「结构化字段齐全后」的每一次完整判定。

    evaluated = judge_reject_* 之和 + accepted，即「判错次数 + 通过次数」。
    不是先把判错的去掉再算 accept 比例；judge 解析失败 / 缺字段的轮次不计入本比例（另见 raw 计数）。
    """
    rej = (
        s.get(_stats_key(prefix, 'judge_reject_answer'), 0)
        + s.get(_stats_key(prefix, 'judge_reject_data'), 0)
        + s.get(_stats_key(prefix, 'judge_reject_verdict'), 0)
    )
    acc = s.get(_stats_key(prefix, 'accepted'), 0)
    evaluated = rej + acc
    ratio = (rej / evaluated) if evaluated else None
    return {
        'judge_structured_ok_evaluated': evaluated,
        'judge_reject_total': rej,
        'judge_reject_answer': s.get(_stats_key(prefix, 'judge_reject_answer'), 0),
        'judge_reject_data': s.get(_stats_key(prefix, 'judge_reject_data'), 0),
        'judge_reject_verdict': s.get(_stats_key(prefix, 'judge_reject_verdict'), 0),
        'accepted': acc,
        'judge_reject_ratio_of_evaluated': ratio,
    }


def generate_for_doc(doc: Any, gen: ChatAdapter, judge: ChatAdapter, max_tries: int, fallback_judge: ChatAdapter = None, is_sampled: bool = False, original_size: int = 0, output_path: Path = None, output_format: str = 'jsonl', src_file: str = None):
    schema = summarize_schema(doc, max_depth=3, max_list=3)
    schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
    json_str = json.dumps(doc, ensure_ascii=False, indent=2)

    # 根据数据是否采样选择不同的提示
    if is_sampled:
        system_prompt = GEN_SYSTEM_SAMPLED
        user_prompt = GEN_USER_TMPL_SAMPLED.format(
            json_data=json_str,
            sample_size=len(doc),
            original_size=original_size
        )
        print(f"[INFO] 使用采样数据提示 (样本: {len(doc)}, 原始: {original_size})")
    else:
        system_prompt = GEN_SYSTEM_FULL
        user_prompt = GEN_USER_TMPL_FULL.format(json_data=json_str)
        print(f"[INFO] 使用完整数据提示 (记录数: {len(doc)})")

    last_reason = None
    stats = empty_attempt_stats()
    for attempt in range(1, max_tries + 1):
        bump_stat(stats, 'attempts', attempt)
        gen_text = gen.chat(system_prompt, user_prompt)
        try:
            gen_obj = extract_json_block(gen_text)
        except Exception as e:
            last_reason = f"Gen JSON parse error: {e}"
            bump_stat(stats, 'gen_parse_fail', attempt)
            continue
        q = (gen_obj.get('question_en') or '').strip()
        ans = gen_obj.get('expected_answer')
        solution_approach = (gen_obj.get('solution_approach') or '').strip()
        skills = gen_obj.get('skills') or []
        hops = int(gen_obj.get('hops') or 0)
        if not q or ans is None or not solution_approach:
            last_reason = "Missing question, expected_answer, or solution_approach"
            bump_stat(stats, 'gen_missing_qa', attempt)
            continue
        if not is_concise(ans, max_len=80):
            last_reason = "Answer not concise enough"
            bump_stat(stats, 'answer_not_concise', attempt)
            continue
        ans_str = normalize_answer(ans)
        data_type = "SAMPLED" if is_sampled else "FULL"
        judge_user = JUDGE_USER_TMPL.format(
            schema=schema_str,
            original_data=json_str,
            q=q,
            a=ans_str,
            s=solution_approach,
            data_type=data_type
        )

        # 尝试主法官模型
        judge_obj = None
        try:
            judge_text = judge.chat(JUDGE_SYSTEM, judge_user)
            print(f"[DEBUG] Judge response length: {len(judge_text)}")
            print(f"[DEBUG] Judge response preview: {judge_text[:200]}...")

            judge_obj = extract_json_block(judge_text)
        except Exception as e:
            print(f"[WARN] 主法官模型失败: {e}")
            print(f"[DEBUG] Judge response: {judge_text if 'judge_text' in locals() else 'No response'}")

            # 尝试备用法官模型
            if fallback_judge is not None:
                try:
                    print("[INFO] 尝试备用法官模型...")
                    judge_text = fallback_judge.chat(JUDGE_SYSTEM, judge_user)
                    print(f"[DEBUG] Fallback judge response: {judge_text[:200]}...")
                    judge_obj = extract_json_block(judge_text)
                except Exception as e2:
                    last_reason = f"Both judges failed. Main: {e}, Fallback: {e2}"
                    bump_stat(stats, 'judge_parse_fail', attempt)
                    continue
            else:
                last_reason = f"Judge JSON parse error: {e}. Response: {judge_text[:500] if 'judge_text' in locals() else 'No response'}"
                bump_stat(stats, 'judge_parse_fail', attempt)
                continue
        # 检查所有必需字段
        required_fields = ['unique', 'concise', 'multi_hop', 'solution_clear', 'year_specified', 'answer_correct', 'data_complete', 'verdict']
        if not all(field in judge_obj for field in required_fields):
            last_reason = f"Judge response missing required fields: {required_fields}"
            bump_stat(stats, 'judge_missing_fields', attempt)
            continue

        # 检查答案正确性
        if judge_obj.get('answer_correct') != 'YES':
            last_reason = f"Answer verification failed: {judge_obj.get('reasons')}"
            bump_stat(stats, 'judge_reject_answer', attempt)
            continue

        # 检查数据完整性
        if judge_obj.get('data_complete') != 'YES':
            last_reason = f"Data completeness check failed: {judge_obj.get('reasons')}"
            bump_stat(stats, 'judge_reject_data', attempt)
            continue

        if judge_obj.get('verdict') != 'ACCEPT':
            last_reason = f"Judge rejected: {judge_obj.get('reasons')}"
            bump_stat(stats, 'judge_reject_verdict', attempt)
            continue

        # 创建问题记录
        question_record = {
            'id': str(uuid.uuid4()),
            'src': src_file or 'unknown',
            'question_en': q,
            'expected_answer': ans_str,
            'solution_approach': solution_approach,
            'skills': skills,
            'hops': hops,
            'difficulty': 'hard',
            'judge_report': judge_obj,
            'schema_summary': schema,
            'is_sampled': is_sampled,
            'original_size': original_size,
        }

        # 如果提供了输出路径，实时写入
        if output_path is not None:
            write_question_to_file(question_record, output_path, output_format)

        bump_stat(stats, 'accepted', attempt)
        return question_record, stats
    print(f"[WARN] Failed after {max_tries} tries. Last reason: {last_reason}")
    return None, stats

# ================================== Main ================================== #

def load_json_file(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as f:
        return json.loads(f.read())


def prepare_doc_for_generation(doc: Any, sample_size: int, seed: int = 43):
    if isinstance(doc, list) and len(doc) > sample_size:
        import random

        random.seed(seed)
        sampled_doc = random.sample(doc, sample_size)
        is_sampled = True
        original_size = len(doc)
        print(f"[INFO] 随机采样: {len(sampled_doc)}/{len(doc)} 条记录")
    else:
        sampled_doc = doc
        is_sampled = False
        original_size = len(doc) if hasattr(doc, '__len__') else 0
        print(f"[INFO] 数据量较小，使用全部数据: {len(sampled_doc)} 条记录")
    return sampled_doc, is_sampled, original_size


def process_single_file(args_tuple):
    file_path, model_name, judge_model_name, per_file, max_tries, sample_size, output_path, output_format = args_tuple
    file_stats = empty_attempt_stats()
    try:
        gen = ChatAdapter(model=model_name)
        judge = ChatAdapter(model=judge_model_name)

        fallback_judge = None
        if judge_model_name != model_name:
            try:
                fallback_judge = ChatAdapter(model=model_name)
            except Exception:
                pass

        doc = load_json_file(Path(file_path))
        print(f"[INFO] 加载文件: {Path(file_path).name} ({len(doc)} 条记录)")
        sampled_doc, is_sampled, original_size = prepare_doc_for_generation(doc, sample_size)

        made = 0
        for _ in range(per_file):
            rec, st = generate_for_doc(
                sampled_doc,
                gen,
                judge,
                max_tries,
                fallback_judge,
                is_sampled,
                original_size,
                output_path,
                output_format,
                str(file_path),
            )
            merge_attempt_stats(file_stats, st)
            if rec is None:
                continue
            made += 1

        print(f"[INFO] {Path(file_path).name}: generated {made}/{per_file}")
        return file_path, made, file_stats
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"[ERR] 处理文件 {file_path} 时出错: {e}")
        return file_path, 0, file_stats


def main():
    ap = argparse.ArgumentParser(description="Generate hard QA from JSON using user's LLMClient")
    ap.add_argument('--in-dir', default='./data/tables_json', help='Folder containing .json files')
    ap.add_argument('--out', default='./outputs/questions_tables.jsonl', help='Output JSONL/Parquet file path')
    ap.add_argument('--sample-size', type=int, default=50, help='Random sample size for each JSON file (default: 100)')
    ap.add_argument('--model', default='gpt5')
    ap.add_argument('--judge-model', default='gpt4o')
    ap.add_argument('--per-file', type=int, default=10)
    ap.add_argument('--max-tries', type=int, default=4)
    ap.add_argument('--out-format', choices=['jsonl','parquet'], default='jsonl')
    ap.add_argument('--parallel', action='store_true', help='按文件启用线程并行处理')
    ap.add_argument('--max-workers', type=int, default=8, help='并行时的最大线程数')
    ap.add_argument('--use-threads', action='store_true', help='兼容旧参数；当前并行模式固定使用线程')
    ap.add_argument('--judge-stats-json', default=None, help='可选：将 judge 通过/拒绝统计写入该 JSON 文件')
    ap.add_argument(
        '--stats-every-first-attempt',
        type=int,
        default=100,
        help='每累计首轮生成该数量的题目，打印一段首轮 judge filter 统计；0 表示关闭',
    )
    ap.add_argument(
        '--stats-every-accepted',
        type=int,
        default=0,
        help='兼容旧参数；当前版本忽略，请改用 --stats-every-first-attempt',
    )
    ap.add_argument(
        '--stats-checkpoint-jsonl',
        default=None,
        help='可选：将每次首轮检查点追加写入一行 JSON（与终端同步）',
    )
    args = ap.parse_args()

    judge_model = args.judge_model or args.model
    parallel_enabled = args.parallel or args.use_threads

    # 获取文件列表
    in_dir = Path(args.in_dir)
    files = sorted([p for p in in_dir.glob('**/*.json') if p.is_file()])
    if not files:
        raise SystemExit(f"No JSON files found under {in_dir}")

    total_ok = 0
    total_stats = empty_attempt_stats()
    interrupted = False
    ck_last_bucket = 0
    ck_window = empty_attempt_stats()

    def merge_with_first_attempt_checkpoint(st: Dict[str, int]) -> None:
        nonlocal ck_last_bucket, ck_window
        merge_attempt_stats(total_stats, st)
        merge_attempt_stats(ck_window, st)
        every = args.stats_every_first_attempt
        if not every or every <= 0:
            return
        cur_bucket = total_stats['first_attempts'] // every
        if cur_bucket <= ck_last_bucket:
            return
        milestone = cur_bucket * every
        jsum = summarize_judge_stats(ck_window, prefix='first_')
        line = format_checkpoint_line(milestone, ck_window, jsum)
        print(line, flush=True)
        if args.stats_checkpoint_jsonl:
            cp = Path(args.stats_checkpoint_jsonl)
            cp.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                'milestone_first_attempts_at_least': milestone,
                'window_raw': dict(ck_window),
                'window_judge_summary': jsum,
            }
            with cp.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        ck_last_bucket = cur_bucket
        ck_window = empty_attempt_stats()

    # 准备输出路径
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 如果输出文件已存在，清空它（确保重新开始）
    if out_path.exists():
        out_path.unlink()

    try:
        if parallel_enabled:
            max_workers = max(1, args.max_workers)
            print(f"[INFO] 使用线程并行模式，max_workers={max_workers}")
            task_args = [
                (str(fp), args.model, judge_model, args.per_file, args.max_tries, args.sample_size, out_path, args.out_format)
                for fp in files
            ]
            executor = ThreadPoolExecutor(max_workers=max_workers)
            try:
                future_to_file = {
                    executor.submit(process_single_file, task_arg): task_arg[0]
                    for task_arg in task_args
                }
                for future in as_completed(future_to_file):
                    file_path, made, file_stats = future.result()
                    merge_with_first_attempt_checkpoint(file_stats)
                    total_ok += made
                    print(f"[INFO] 完成文件: {Path(file_path).name} ({made} 个问题)")
            except KeyboardInterrupt:
                interrupted = True
                print("\n[WARN] 收到 Ctrl+C，正在停止提交中的任务。已写入的结果会保留。", flush=True)
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)
        else:
            print("[INFO] 使用串行处理模式")

            gen = ChatAdapter(model=args.model)
            judge = ChatAdapter(model=judge_model)

            fallback_judge = None
            if judge_model != args.model:
                try:
                    fallback_judge = ChatAdapter(model=args.model)
                    print(f"[INFO] 备用法官模型: {args.model}")
                except Exception as e:
                    print(f"[WARN] 无法创建备用法官模型: {e}")

            for fp in files:
                try:
                    doc = load_json_file(fp)
                    print(f"[INFO] 加载文件: {fp.name} ({len(doc)} 条记录)")
                    sampled_doc, is_sampled, original_size = prepare_doc_for_generation(doc, args.sample_size)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    print(f"[ERR] Failed to load {fp}: {e}")
                    continue

                made = 0
                for _ in range(args.per_file):
                    rec, st = generate_for_doc(
                        sampled_doc, gen, judge, args.max_tries,
                        fallback_judge, is_sampled, original_size, out_path, args.out_format, str(fp)
                    )
                    merge_with_first_attempt_checkpoint(st)
                    if rec is None:
                        continue
                    total_ok += 1
                    made += 1
                print(f"[INFO] {fp.name}: generated {made}/{args.per_file}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n[WARN] 收到 Ctrl+C，停止继续处理。已写入的结果会保留。", flush=True)

    print(f"[DONE] Accepted questions: {total_ok}")
    print(f"[DONE] 所有问题已实时写入到: {out_path}")
    first_jsum = summarize_judge_stats(total_stats, prefix='first_')
    jsum = summarize_judge_stats(total_stats)
    print(
        "[STATS] 首轮题目 filter: 首轮总尝试="
        f"{total_stats.get('first_attempts', 0)}, "
        f"首轮生成阶段失败={total_stats.get('first_gen_parse_fail', 0) + total_stats.get('first_gen_missing_qa', 0) + total_stats.get('first_answer_not_concise', 0)}, "
        f"首轮judge有效判定={first_jsum['judge_structured_ok_evaluated']}, "
        f"首轮通过={first_jsum['accepted']}, "
        f"首轮judge过滤={first_jsum['judge_reject_total']}, "
        f"首轮filter率={first_jsum['judge_reject_ratio_of_evaluated']!r}"
    )
    print(
        "[STATS] 首轮judge过滤细分: answer_correct!=YES: "
        f"{total_stats.get('first_judge_reject_answer', 0)}, "
        f"data_complete!=YES: {total_stats.get('first_judge_reject_data', 0)}, "
        f"verdict!=ACCEPT: {total_stats.get('first_judge_reject_verdict', 0)}"
    )
    print(
        "[STATS] Judge: 有效判定次数(=判错+通过)="
        f"{jsum['judge_structured_ok_evaluated']}, "
        f"其中判错={jsum['judge_reject_total']}, 通过={jsum['accepted']}, "
        f"判错率=判错/(判错+通过)={jsum['judge_reject_ratio_of_evaluated']!r}"
    )
    print(
        "[STATS] 拒绝细分: answer_correct!=YES: "
        f"{total_stats.get('judge_reject_answer', 0)}, "
        f"data_complete!=YES: {total_stats.get('judge_reject_data', 0)}, "
        f"verdict!=ACCEPT: {total_stats.get('judge_reject_verdict', 0)}"
    )
    print(
        "[STATS] 生成阶段(非 judge): attempts="
        f"{total_stats.get('attempts', 0)}, gen_parse_fail={total_stats.get('gen_parse_fail', 0)}, "
        f"gen_missing_qa={total_stats.get('gen_missing_qa', 0)}, answer_not_concise={total_stats.get('answer_not_concise', 0)}, "
        f"judge_parse_fail={total_stats.get('judge_parse_fail', 0)}, judge_missing_fields={total_stats.get('judge_missing_fields', 0)}"
    )
    if args.judge_stats_json:
        out_js = Path(args.judge_stats_json)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'raw_counts': total_stats,
            'judge_summary': jsum,
            'first_attempt_judge_summary': first_jsum,
        }
        out_js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"[DONE] Judge 统计已写入: {out_js}")
    if interrupted:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
