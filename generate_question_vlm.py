#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON → Hard Multi-hop QA Generator (CSV/JSON/PDF-JSON 支持)
---------------------------------------------------------
- 输入: 目录下的 .json 文件（可以是纯列表数据，也可以是 PDF 解析出的 {modality:pdf, blocks:[...]}）
- 自动将 PDF-JSON 归一化为 paragraphs + tables（矩阵）
- 输出: questions.jsonl 或 .parquet，包含英文多跳高难度问答及法官审核报告

用法（结合你的 LLMClient）:
  python json_qa_generator_integrated_pdf.py \
      --in-dir /path/to/json_dir \
      --out /path/to/out/questions.jsonl \
      --model gpt5 \
      --judge-model gpt4o \
      --per-file 2 \
      --max-tries 5

可选开关：
  --out-format parquet
  --parallel --max-workers 4
  --sample-size 2000                # 仅对顶层 list 的数据采样
  --pdf-paragraph-cap 800           # 对归一化 PDF 的段落数量上限（0 表示不限）
  --pdf-table-cap 8                 # 对归一化 PDF 的表格数量上限（0 表示不限）
"""

from __future__ import annotations
import argparse, json, os, re, uuid, sys
import base64, mimetypes
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp
import queue as queue_module
import threading
from collections import defaultdict

# ===================== 用户的 LLMClient（优先） ===================== #
UserLLMClient: Optional[type] = None
try:
    from api import LLMClient as _UserLLMClient  # 你的客户端
    UserLLMClient = _UserLLMClient
except Exception:
    UserLLMClient = None

# ======================== （可选）OpenAI 兜底 ======================== #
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
    def chat_vlm(self, system_prompt: str, prompt: str, image_paths: List[str]) -> str:
        contents = [{"type": "text", "text": prompt}]
        for p in image_paths or []:
            try:
                mime, _ = mimetypes.guess_type(p)
                if not mime:
                    mime = "image/png"
                with open(p, 'rb') as f:
                    b64 = base64.b64encode(f.read()).decode('ascii')
                contents.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"}
                })
            except Exception:
                continue
        resp = self.cli.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": contents},
            ],
            max_tokens=1600,
        )
        return resp.choices[0].message.content.strip()

# =============================== 统一聊天适配器 =============================== #
class ChatAdapter:
    """封装你的 LLMClient 或 OpenAI 兜底，接口统一为 .chat(system, user) -> str"""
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
            if isinstance(out, dict):
                content = (out.get('content') or '').strip()
                if not content:
                    content = (out.get('reasoning_content') or '').strip()
                return content
            return (out or '').strip()
        else:
            return self.inner.chat(system_prompt, prompt)
    def chat_vlm(self, system_prompt: str, prompt: str, image_paths: List[str]) -> str:
        # 如果用户客户端支持多模态接口，则直接调用
        if self.kind == 'user' and hasattr(self.inner, 'chat_vlm'):
            out = self.inner.chat_vlm(system_prompt, prompt, image_paths)
            if isinstance(out, dict):
                content = (out.get('content') or '').strip()
                if not content:
                    content = (out.get('reasoning_content') or '').strip()
                return content
            return (out or '').strip()
        # 用户客户端不支持时，降级为在文本中列出图片文件名，仍可运行
        if self.kind == 'user' and not hasattr(self.inner, 'chat_vlm'):
            img_list_text = "\n\n[Images available (filenames only):\n" + "\n".join(os.path.basename(p) for p in (image_paths or [])[:10]) + "\n]"
            return self.chat(system_prompt, prompt + img_list_text)
        # OpenAI 兜底，构造 data URL 调用多模态
        return self.inner.chat_vlm(system_prompt, prompt, image_paths)

# ============================ Schema summarization ============================ #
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
        if len(s) > 80: s = s[:77] + "..."
        return {"type": "string", "example": s}
    if isinstance(obj, (int, float, bool)) or obj is None:
        return {"type": _type_name(obj), "example": obj}
    return {"type": _type_name(obj)}



# ========================== PDF Prompt templates =========================== #
GEN_SYSTEM_PDF = (
    "You are a senior assessment designer for AI that reads one or more PDF files "
    "and writes extremely hard, unambiguous, multi-hop questions with concise answers.\n"
    "Constraints you MUST follow:\n"
    "- Use ONLY the provided PDF(s); NO external knowledge.\n"
    "- Question MUST be in English.\n"
    "- Answer MUST be unique and very concise (number / short string / bool / short list).\n"
    "- Require at least 4 logical steps across different parts of the content.\n"
    "- Handle units rigorously; specify rounding and conversions explicitly.\n"
    "- Break ties deterministically; normalize dates and disambiguate similar names.\n"
    "- Use subtle constraints from captions, footnotes, parenthetical notes, and header qualifiers.\n"
    "- Distinguish totals vs subtotals; ignore headers/notes/'N/A' unless required.\n"
    "- IMPORTANT: Do NOT ask questions that require page number references or positioning; "
    "  focus on content-based questions instead.\n"
    "- IMPORTANT: Do NOT ask questions that require reading content from any content marked with 'Figure' identifiers.\n"
    "- CRITICAL: Do NOT ask questions that involve or reference images, figures, charts, diagrams, or any visual content. "
    "The testing model cannot recognize images, so questions must be answerable using only text content from the PDF.\n"
    "- FONT FORMATTING: You MAY design questions that require attention to font color, background color, "
    "text highlighting, bold/italic formatting, or other visual text formatting cues that are embedded "
    "in the PDF text content. These formatting elements are part of the text data and can be used "
    "to create sophisticated questions about content categorization, emphasis, or conditional logic.\n"
    "Design at least one trap-like micro-detail (if overlooked, leads to a wrong answer).\n"
    "Output STRICT JSON with fields ONLY: "
    "{'question_en': str, 'expected_answer': str, 'solution_approach': str, 'skills': [str], 'hops': int}"
)

GEN_USER_TMPL_PDF = (
    "You are given one or more PDF files as attachments.\n"
    "Propose ONE extremely hard, multi-hop question answerable deterministically from the PDF content.\n"
    "Provide the exact answer and a clear step-by-step solution approach.\n"
    "Rules:\n"
    "- ONLY use the provided PDFs; NEVER guess.\n"
    "- Ensure the answer is unique and concise.\n"
    "- Require ≥4 logical steps across different parts.\n"
    "- Be explicit about rounding (e.g., round half up to 2 dp), units and tie-breaking; normalize dates and disambiguate similar names.\n"
    "- Use subtle constraints from captions/footnotes/parentheticals/headers; distinguish totals vs subtotals; ignore headers/notes/'N/A' unless required.\n"
    "- Do NOT ask questions that require page number references or positioning.\n"
    "- Do NOT ask questions that require reading content from any content marked with 'Figure' identifiers.\n"
    "- CRITICAL: Do NOT ask questions that involve or reference images, figures, charts, diagrams, or any visual content. "
    "The testing model cannot recognize images, so questions must be answerable using only text content from the PDF.\n"
    "- FONT FORMATTING: You MAY create questions that require attention to font color, background color, "
    "text highlighting, bold/italic formatting, or other visual text formatting cues embedded in the PDF. "
    "These formatting elements can be used to test understanding of content emphasis, categorization, or conditional logic.\n"
    "Design at least one micro-detail that would mislead a careless reader.\n"
    "Output STRICT JSON as specified — no commentary."
)

JUDGE_SYSTEM_PDF = (
    "You are a meticulous QA auditor. Your task is to verify if a question-answer-solution_approach "
    "triplet is correct and meets quality standards using the attached PDF(s).\n"
    "You must verify: (1) English; (2) Unique & concise answer; (3) Multi-hop (>=4 steps); (4) Hard; (5) Solution clear;\n"
    "(6) Most important: Answer correctness; (7) No visual content dependency.\n"
    "IMPORTANT: Reject questions that require reading images, figures, charts, diagrams, or any visual content, "
    "as the testing model cannot recognize images.\n"
    "FONT FORMATTING: Accept questions that require attention to font color, background color, text highlighting, "
    "bold/italic formatting, or other visual text formatting cues embedded in the PDF text content, as these "
    "are part of the textual data and can be used for sophisticated content analysis.\n"
    "Respond in STRICT JSON format:\n"
    "{'unique':'YES'|'NO','concise':'YES'|'NO','multi_hop':'YES'|'NO','steps_estimate':int,"
    "'hardness':1|2|3|4|5,'solution_clear':'YES'|'NO','year_specified':'YES'|'NO',"
    "'answer_correct':'YES'|'NO','verdict':'ACCEPT'|'REJECT','reasons':str,'suggest_minimal_fix':str}"
)

JUDGE_USER_TMPL_PDF = ('''\n"QUESTION (English):\n"""{q}"""\n\n"
"ANSWER:\n"""{a}"""\n\n"
"SOLUTION APPROACH:\n"""{s}"""\n\n"
"Your task: Verify using ONLY the attached PDF(s).\n\n"
"1. Check answer can be determined from PDF(s).\n"
"2. Verify the claimed answer is actually correct.\n"
"3. Ensure solution approach logically leads to the answer.\n"
"4. CRITICAL: Verify the question does NOT require reading images, figures, charts, diagrams, or any visual content.\n"
"5. FONT FORMATTING: Accept questions that rely on font color, background color, text highlighting, "
"bold/italic formatting, or other visual text formatting cues that are embedded in the PDF text content.\n"
"6. Evaluate all other quality criteria.\n"''')

JUDGE_SYSTEM = (
    "You are a meticulous QA auditor. Your task is to verify if a question-answer-solution_approach triplet is correct and meets quality standards.\n"
    "You will be given:\n"
    "1. The original JSON data used to generate the question\n"
    "2. The generated question\n"
    "3. The claimed answer\n"
    "4. The solution approach\n\n"
    "You must verify:\n"
    "(1) English language; (2) Unique & concise answer; (3) Multi-hop (>=4 steps); (4) Hard difficulty; (5) Solution approach clear;\n"
    "(6) Year specified when SAMPLE data involves time; (7) **MOST IMPORTANT: Answer correctness**\n\n"
    "For answer correctness, you must:\n"
    "- Use the provided JSON data to verify if the answer is actually correct\n"
    "- Check if the solution approach can logically lead to the claimed answer\n"
    "- Ensure the question can be answered deterministically from the given data\n"
    "- Verify that the answer is unique and unambiguous\n\n"
    "Respond in STRICT JSON format:\n"
    "{'unique':'YES'|'NO','concise':'YES'|'NO','multi_hop':'YES'|'NO','steps_estimate':int,"
    "'hardness':1|2|3|4|5,'solution_clear':'YES'|'NO','year_specified':'YES'|'NO',"
    "'answer_correct':'YES'|'NO','verdict':'ACCEPT'|'REJECT','reasons':str,'suggest_minimal_fix':str}"
)

JUDGE_USER_TMPL = ('''
"ORIGINAL JSON DATA:\n```json\n{json_data}\n```\n\n"
"SCHEMA (summary only):\n```json\n{schema}\n```\n\n"
"QUESTION (English):\n"""{q}"""\n\n"
"ANSWER:\n"""{a}"""\n\n"
"SOLUTION APPROACH:\n"""{s}"""\n\n"
"DATA TYPE: {data_type}\n\n"
"Your task: Verify if the answer is correct by using the original JSON data.\n"
"1. Check if the question can be answered from the provided data\n"
"2. Verify if the claimed answer is actually correct by completing it by yourself\n"
"3. Ensure the solution approach logically leads to the answer\n"
"4. Check all other quality criteria (English, unique, concise, multi-hop, hard, clear, year-specified)\n\n"
"Evaluate strictly and provide detailed reasoning."
''')

# ================================ JSON 提取工具 ================================ #
def extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("Empty model response")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    code_blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    for block in code_blocks:
        try: return json.loads(block)
        except json.JSONDecodeError: continue
    m = re.search(r"\{[\s\S]*?\}", text)
    if m:
        try: return json.loads(m.group(0))
        except json.JSONDecodeError: pass
    matches = re.findall(r"\{[\s\S]*?\}", text)
    for match in matches:
        try: return json.loads(match)
        except json.JSONDecodeError: continue
    raise ValueError(f"Could not extract valid JSON from: {text[:200]}...")

def is_concise(answer: Any, max_len: int = 80) -> bool:
    return len(str(answer).strip()) <= max_len

def normalize_answer(ans: Any) -> str:
    if isinstance(ans, (int, float)):
        if isinstance(ans, float): return f"{ans:.12g}"
        return str(ans)
    if isinstance(ans, bool): return "true" if ans else "false"
    if ans is None: return "null"
    if isinstance(ans, list): return ", ".join(map(str, ans))
    return str(ans).strip()

# ========================= PDF-JSON 归一化（关键新增） ========================= #
def normalize_pdf_doc(pdf_doc: Dict[str, Any],
                      paragraph_cap: int = 0,
                      table_cap: int = 0) -> Dict[str, Any]:
    """
    将 {modality:'pdf', blocks:[...]} 归一化为:
    {
      'kind': 'pdf_normalized',
      'meta': {...},
      'paragraphs': [{'page': int, 'text': str}, ...],
      'tables': [{
         'table_id': str, 'page': int|None, 'caption': str|None,
         'n_rows': int, 'n_cols': int, 'rows': [[str, ...], ...]
      }, ...]
    }
    paragraph_cap/table_cap > 0 时做上限截断。
    """
    blocks = pdf_doc.get("blocks", [])
    paragraphs: List[Dict[str, Any]] = []
    captions_by_tid: Dict[str, str] = {}
    tbl_cells: Dict[str, List[Tuple[int,int,str,Optional[int]]]] = defaultdict(list)
    tbl_meta: Dict[str, Dict[str, Any]] = {}

    for b in blocks:
        btype = b.get("type")
        if btype == "paragraph":
            txt = (b.get("text") or "").strip()
            if txt:
                paragraphs.append({"page": b.get("page"), "text": txt})
        elif btype == "table_caption":
            tid = b.get("table_id")
            if tid:
                captions_by_tid.setdefault(tid, (b.get("text") or "").strip())
        elif btype == "table_cell":
            tid = b.get("table_id")
            if not tid:
                bid = b.get("block_id", "") or ""
                m = re.match(r"(tbl\d+)_", bid)
                if m: tid = m.group(1)
            if not tid:
                continue
            r = int(b.get("row") or 0)
            c = int(b.get("col") or 0)
            txt = (b.get("text") or "").strip()
            pg = b.get("page")
            tbl_cells[tid].append((r, c, txt, pg))
        elif btype == "table_meta":
            tid = b.get("table_id")
            if tid:
                meta = {
                    "n_rows": int(b.get("n_rows") or 0),
                    "n_cols": int(b.get("n_cols") or 0),
                    "page": b.get("page")
                }
                tbl_meta[tid] = meta

    # 组表
    tables: List[Dict[str, Any]] = []
    for tid, cells in tbl_cells.items():
        if not cells: continue
        max_r = max(r for r, _, _, _ in cells)
        max_c = max(c for _, c, _, _ in cells)
        mr = max(tbl_meta.get(tid, {}).get("n_rows") or 0, max_r)
        mc = max(tbl_meta.get(tid, {}).get("n_cols") or 0, max_c)
        grid = [["" for _ in range(mc)] for __ in range(mr)]
        pages_seen: List[int] = []
        for r, c, txt, pg in cells:
            if 1 <= r <= mr and 1 <= c <= mc:
                grid[r-1][c-1] = txt
            if isinstance(pg, int): pages_seen.append(pg)
        page = sorted(pages_seen)[0] if pages_seen else tbl_meta.get(tid, {}).get("page")
        tables.append({
            "table_id": tid,
            "page": page,
            "caption": captions_by_tid.get(tid) or None,
            "n_rows": mr,
            "n_cols": mc,
            "rows": grid
        })

    # 稳定排序
    def _tbl_key(t):
        pg = t.get("page") or 10**9
        return (pg, t.get("table_id", ""))

    tables.sort(key=_tbl_key)

    # 上限截断（可选）
    if paragraph_cap and paragraph_cap > 0:
        paragraphs = paragraphs[:paragraph_cap]
    if table_cap and table_cap > 0:
        tables = tables[:table_cap]

    return {
        "kind": "pdf_normalized",
        "meta": {k: pdf_doc.get(k) for k in ["file_id", "modality", "doc_path"]},
        "paragraphs": paragraphs,
        "tables": tables
    }

# =========================== 加载 JSON（自动识别 PDF） =========================== #
def load_json_file(path: Path,
                   pdf_paragraph_cap: int = 0,
                   pdf_table_cap: int = 0) -> Any:
    with path.open('r', encoding='utf-8') as f:
        data = json.loads(f.read())
    if isinstance(data, dict) and data.get("modality") == "pdf" and isinstance(data.get("blocks"), list):
        data = normalize_pdf_doc(data, paragraph_cap=pdf_paragraph_cap, table_cap=pdf_table_cap)
    return data

# ================================ 计数/显示工具 ================================= #
def size_hint_of(doc: Any) -> int:
    if isinstance(doc, list):
        return len(doc)
    if isinstance(doc, dict) and doc.get("kind") == "pdf_normalized":
        return len(doc.get("paragraphs", [])) + len(doc.get("tables", []))
    if isinstance(doc, dict):
        return len(doc)
    return 1

def records_hint(doc: Any) -> int:
    return size_hint_of(doc)

# ============================== 过滤率统计（可选） ============================== #
FILTER_STAT_KEYS = [
    'total_attempts',
    'accepted',
    'gen_json_parse_fail',
    'missing_fields',
    'answer_not_concise',
    'judge_exception',
    'judge_both_failed',
    'judge_reject',
    'answer_incorrect',
]


def _filter_key(prefix: str, key: str) -> str:
    return f'{prefix}{key}' if prefix else key


def new_filter_stats() -> Dict[str, int]:
    stats: Dict[str, int] = {}
    for prefix in ('', 'first_'):
        for key in FILTER_STAT_KEYS:
            stats[_filter_key(prefix, key)] = 0
    return stats


def merge_filter_stats(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def apply_filter_stat_bump(stats: Dict[str, int], key: str, attempt: int) -> None:
    stats[key] += 1
    if attempt == 1:
        stats[f'first_{key}'] += 1


def bump_filter_stat(
    stats: Optional[Dict[str, int]],
    key: str,
    attempt: int,
    progress_queue: Optional[Any] = None,
) -> None:
    if stats is None:
        if progress_queue is not None:
            progress_queue.put((key, attempt))
        return
    apply_filter_stat_bump(stats, key, attempt)
    if progress_queue is not None:
        progress_queue.put((key, attempt))


def new_live_state() -> Dict[str, int]:
    return {'last_bucket': 0}


def write_filter_stats_json(path: Path, stats: Dict[str, int]) -> None:
    ta = stats.get('total_attempts', 0)
    acc = stats.get('accepted', 0)
    fta = stats.get('first_total_attempts', 0)
    facc = stats.get('first_accepted', 0)
    payload = {
        **stats,
        'accept_rate_per_attempt': (acc / ta) if ta else None,
        'filter_rate_per_attempt': (1.0 - acc / ta) if ta else None,
        'first_accept_rate_per_attempt': (facc / fta) if fta else None,
        'first_filter_rate_per_attempt': (1.0 - facc / fta) if fta else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write('\n')


def print_filter_stats_summary(stats: Dict[str, int]) -> None:
    ta = stats.get('total_attempts', 0)
    acc = stats.get('accepted', 0)
    fta = stats.get('first_total_attempts', 0)
    facc = stats.get('first_accepted', 0)
    if ta == 0 and fta == 0:
        print('[STATS] 无生成尝试')
        return
    if fta:
        ffr = 1.0 - facc / fta
        print(
            f'[STATS] 首轮尝试次数={fta}, 首轮通过数={facc}, '
            f'首轮接受率={facc/fta:.2%}, 首轮过滤率={ffr:.2%}'
        )
    if ta:
        fr = 1.0 - acc / ta
        print(
            f'[STATS] 总尝试次数={ta}, 写入题目数={acc}, '
            f'按次接受率={acc/ta:.2%}, 按次过滤率={fr:.2%}'
        )
    parts = []
    for key, label in (
        ('gen_json_parse_fail', '生成JSON解析失败'),
        ('missing_fields', '缺字段'),
        ('answer_not_concise', '答案过长'),
        ('judge_exception', '法官异常/解析失败'),
        ('judge_both_failed', '主备法官均失败'),
        ('judge_reject', '法官拒收'),
        ('answer_incorrect', '答案判错'),
    ):
        c = stats.get(key, 0)
        if c:
            parts.append(f'{label}:{c}')
    if parts:
        print('[STATS] 未通过原因: ' + ', '.join(parts))


def maybe_print_live_filter_stats(
    stats: Dict[str, int],
    every: int,
    flush_path: Optional[Path] = None,
    live_state: Optional[Dict[str, int]] = None,
) -> None:
    """每累计 every 次首轮生成尝试打印一行运行中统计；可选把当前计数刷入 JSON。"""
    if every <= 0 or not stats:
        return
    ta = stats.get('first_total_attempts', 0)
    if ta < 1:
        return
    cur_bucket = ta // every
    if cur_bucket <= 0:
        return
    last_bucket = live_state.get('last_bucket', 0) if live_state is not None else 0
    if cur_bucket <= last_bucket:
        return
    acc = stats.get('first_accepted', 0)
    fr = 1.0 - acc / ta
    print(
        f'[STATS live] first_attempts={ta} first_accepted={acc} '
        f'filter_rate={fr:.2%} accept_rate={acc/ta:.2%}'
    )
    if live_state is not None:
        live_state['last_bucket'] = cur_bucket
    if flush_path is not None:
        try:
            write_filter_stats_json(flush_path, stats)
        except Exception as e:
            print(f'[WARN] live stats flush failed: {e}')


# ================================== 生成核心 ================================== #
def generate_for_doc(doc: Any,
                     gen: ChatAdapter,
                     judge: ChatAdapter,
                     max_tries: int,
                     fallback_judge: Optional[ChatAdapter] = None,
                     is_sampled: bool = False,
                     original_size: int = 0,
                     image_paths: Optional[List[str]] = None,
                     pdf_paths: Optional[List[str]] = None,
                     filter_stats: Optional[Dict[str, int]] = None,
                     live_stats_every: int = 0,
                     live_stats_flush_path: Optional[Path] = None,
                     live_state: Optional[Dict[str, int]] = None,
                     progress_queue: Optional[Any] = None) -> Optional[Dict[str, Any]]:
    is_pdf_mode = bool(pdf_paths)

    schema = None
    schema_str = "{}"
    json_str = "{}"
    system_prompt = GEN_SYSTEM_PDF
    user_prompt = GEN_USER_TMPL_PDF
    print("[INFO] 使用 PDF 提示")

    def _live_tick() -> None:
        if filter_stats is None or progress_queue is not None:
            return
        maybe_print_live_filter_stats(filter_stats, live_stats_every, live_stats_flush_path, live_state)

    last_reason = None
    for attempt in range(1, max_tries + 1):
        bump_filter_stat(filter_stats, 'total_attempts', attempt, progress_queue)
        # 使用多模态接口（若可用），否则退化为文本
        try:
            attach_paths = (pdf_paths or []) + (image_paths or [])
            gen_text = gen.chat_vlm(system_prompt, user_prompt, attach_paths)
        except Exception:
            gen_text = gen.chat(system_prompt, user_prompt)
        try:
            gen_obj = extract_json_block(gen_text)
        except Exception as e:
            last_reason = f"Gen JSON parse error: {e}"
            bump_filter_stat(filter_stats, 'gen_json_parse_fail', attempt, progress_queue)
            _live_tick()
            continue

        q = (gen_obj.get('question_en') or '').strip()
        ans = gen_obj.get('expected_answer')
        solution_approach = (gen_obj.get('solution_approach') or '').strip()
        skills = gen_obj.get('skills') or []
        hops = int(gen_obj.get('hops') or 0)

        if not q or ans is None or not solution_approach:
            last_reason = "Missing question/expected_answer/solution_approach"
            bump_filter_stat(filter_stats, 'missing_fields', attempt, progress_queue)
            _live_tick()
            continue
        if not is_concise(ans, max_len=80):
            last_reason = "Answer not concise"
            bump_filter_stat(filter_stats, 'answer_not_concise', attempt, progress_queue)
            _live_tick()
            continue

        ans_str = normalize_answer(ans)
        if not is_pdf_mode:
            data_type = "SAMPLED" if is_sampled else "FULL"
            judge_user = JUDGE_USER_TMPL.format(
                json_data=json_str,
                schema=schema_str,
                q=q,
                a=ans_str,
                s=solution_approach,
                data_type=data_type
            )
            judge_system = JUDGE_SYSTEM
        else:
            judge_user = JUDGE_USER_TMPL_PDF.format(q=q, a=ans_str, s=solution_approach)
            judge_system = JUDGE_SYSTEM_PDF

        # 主法官
        judge_obj = None
        try:
            if is_pdf_mode:
                judge_text = judge.chat_vlm(judge_system, judge_user, (pdf_paths or []) + (image_paths or []))
            else:
                judge_text = judge.chat(judge_system, judge_user)
            judge_obj = extract_json_block(judge_text)
        except Exception as e:
            # 备用法官
            if fallback_judge is not None:
                try:
                    if is_pdf_mode:
                        judge_text = fallback_judge.chat_vlm(judge_system, judge_user, (pdf_paths or []) + (image_paths or []))
                    else:
                        judge_text = fallback_judge.chat(judge_system, judge_user)
                    judge_obj = extract_json_block(judge_text)
                except Exception as e2:
                    last_reason = f"Both judges failed: main={e}, fallback={e2}"
                    bump_filter_stat(filter_stats, 'judge_both_failed', attempt, progress_queue)
                    _live_tick()
                    continue
            else:
                last_reason = f"Judge parse error: {e}"
                bump_filter_stat(filter_stats, 'judge_exception', attempt, progress_queue)
                _live_tick()
                continue

        # 检查法官的判决结果
        if judge_obj.get('verdict') != 'ACCEPT':
            last_reason = f"Judge rejected: {judge_obj.get('reasons')}"
            bump_filter_stat(filter_stats, 'judge_reject', attempt, progress_queue)
            _live_tick()
            continue

        # 特别检查答案正确性
        if judge_obj.get('answer_correct') != 'YES':
            last_reason = f"Answer incorrect: {judge_obj.get('reasons')}"
            bump_filter_stat(filter_stats, 'answer_incorrect', attempt, progress_queue)
            _live_tick()
            continue

        bump_filter_stat(filter_stats, 'accepted', attempt, progress_queue)
        _live_tick()

        result = {
            'id': str(uuid.uuid4()),
            'question_en': q,
            'expected_answer': ans_str,
            'solution_approach': solution_approach,
            'skills': skills,
            'hops': hops,
            'difficulty': 'hard',
            'judge_report': judge_obj,
            'schema_summary': schema,
        }
        if is_pdf_mode:
            result['src_pdf'] = (pdf_paths or [])
        return result

    print(f"[WARN] Generation failed after {max_tries} tries. Last reason: {last_reason}")
    return None


def consume_progress_events(
    progress_queue: Any,
    aggregate_stats: Dict[str, int],
    every: int,
    flush_path: Optional[Path],
    stop_event: threading.Event,
) -> None:
    live_state = new_live_state()
    while True:
        try:
            key, attempt = progress_queue.get(timeout=0.5)
            apply_filter_stat_bump(aggregate_stats, key, attempt)
            maybe_print_live_filter_stats(aggregate_stats, every, flush_path, live_state)
            continue
        except queue_module.Empty:
            pass
        except (EOFError, BrokenPipeError, OSError):
            if stop_event.is_set():
                break
            continue

        if not stop_event.is_set():
            continue

        while True:
            try:
                key, attempt = progress_queue.get_nowait()
                apply_filter_stat_bump(aggregate_stats, key, attempt)
                maybe_print_live_filter_stats(aggregate_stats, every, flush_path, live_state)
            except queue_module.Empty:
                return
            except (EOFError, BrokenPipeError, OSError):
                return


# ================================== Worker ================================== #
def process_single_file(args_tuple):
    (file_path, model_name, judge_model_name, per_file, max_tries, output_file,
     live_stats_every, live_stats_flush_path_str, progress_queue) = args_tuple
    live_flush_path = Path(live_stats_flush_path_str) if live_stats_flush_path_str else None
    try:
        gen = ChatAdapter(model=model_name)
        judge = ChatAdapter(model=judge_model_name)
        fallback_judge = None
        if judge_model_name != model_name:
            try:
                fallback_judge = ChatAdapter(model=model_name)
            except Exception:
                pass

        fp = Path(file_path)
        print(f"[INFO] 处理 PDF: {fp.name}")

        # 收集与 JSON 同名目录下的图片
        pdf_paths = [str(fp)]

        # 仅对 list 采样
        is_sampled = False
        original_size = 0
        sampled_doc = None

        results = []
        made = 0
        filter_stats = new_filter_stats()
        live_state = None if progress_queue is not None else new_live_state()
        for _ in range(per_file):
            rec = generate_for_doc(
                sampled_doc, gen, judge, max_tries,
                fallback_judge, is_sampled, original_size,
                image_paths=None, pdf_paths=pdf_paths,
                filter_stats=filter_stats,
                live_stats_every=live_stats_every,
                live_stats_flush_path=live_flush_path,
                live_state=live_state,
                progress_queue=progress_queue,
            )
            if rec is None:
                continue
            rec['src'] = str(file_path)
            rec['is_sampled'] = is_sampled
            rec['original_size'] = original_size
            results.append(rec)
            made += 1

            # 立即写入JSONL文件
            try:
                with open(output_file, 'a', encoding='utf-8') as fout:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[INFO] 已写入题目到文件: {rec['id']}")
            except Exception as e:
                print(f"[WARN] 写入题目失败: {e}")

        print(f"[INFO] {Path(file_path).name}: 生成 {made}/{per_file}")
        return results, file_path, made, filter_stats

    except Exception as e:
        print(f"[ERR] 处理 {file_path} 出错: {e}")
        return [], file_path, 0, new_filter_stats()

# ================================== Main ================================== #
def main():
    ap = argparse.ArgumentParser(description="Generate hard QA from PDF using user's LLMClient (multimodal)")
    ap.add_argument('--in-dir', default='./data/pdfs', help='Folder containing .pdf files')
    ap.add_argument('--out', default='./outputs/questions_pdf.jsonl', help='Output JSONL/Parquet file path')
    ap.add_argument('--model', default='gemini-2.5-pro')
    ap.add_argument('--judge-model', default='gemini-2.5-pro')
    ap.add_argument('--per-file', type=int, default=5)
    ap.add_argument('--max-tries', type=int, default=4)
    ap.add_argument('--out-format', choices=['jsonl','parquet'], default='jsonl')
    ap.add_argument('--parallel', action='store_true')
    ap.add_argument('--max-workers', type=int, default=4)
    ap.add_argument('--use-threads', action='store_true')
    ap.add_argument('--sample-files', type=int, default=0, help='随机抽取处理的PDF文件数量（0表示全部）')
    ap.add_argument('--sample-seed', type=int, default=None, help='抽样随机种子（可选，用于复现）')
    ap.add_argument('--stats-out', default=None, help='过滤统计 JSON 路径（默认: <out>.filter_stats.json）')
    ap.add_argument('--no-filter-stats', action='store_true', help='不写入过滤统计、不打印 [STATS] 摘要')
    ap.add_argument('--live-stats-every', type=int, default=20,
                    help='每 N 次首轮生成尝试打印一行 [STATS live]（0=关闭实时行）')
    ap.add_argument('--live-stats-flush', action='store_true',
                    help='每次 live 里程碑时覆盖写入统计 JSON')
    # JSON/图片相关参数已移除，脚本仅处理 PDF
    args = ap.parse_args()

    judge_model = args.judge_model or args.model

    live_flush_path: Optional[Path] = None
    if getattr(args, 'live_stats_flush', False) and not args.no_filter_stats:
        live_flush_path = Path(
            args.stats_out or (str(Path(args.out)) + '.filter_stats.json')
        )

    in_dir = Path(args.in_dir if hasattr(args, 'in_dir') else args.in_dir)  # 兼容某些解析器
    if not in_dir.exists():
        raise SystemExit(f"in-dir not found: {in_dir}")

    files = sorted([p for p in in_dir.glob('**/*.pdf') if p.is_file()])
    if not files:
        raise SystemExit(f"No PDF files found under {in_dir}")
    # 随机抽样指定数量的文件（仅当样本数>0且小于总数时）
    if isinstance(args.sample_files, int) and args.sample_files > 0 and len(files) > args.sample_files:
        if args.sample_seed is not None:
            random.seed(args.sample_seed)
        files = random.sample(files, args.sample_files)
        print(f"[INFO] 随机抽取 {len(files)} 个文件用于生成（seed={args.sample_seed}）")

    results: List[Dict[str, Any]] = []
    total_ok = 0
    filter_stats = new_filter_stats()
    global_live_stats = new_filter_stats()

    lf_str = str(live_flush_path) if live_flush_path else ''

    if args.live_stats_every > 0:
        print(
            f'[INFO] 每 {args.live_stats_every} 次首轮生成尝试打印一行 [STATS live] '
            f'（filter_rate = 1 - first_accepted/first_attempts）'
        )
        if live_flush_path is not None:
            print(f'[INFO] 同时覆盖写入: {live_flush_path}')

    if args.parallel:
        print(f"[INFO] 并行模式: {'线程' if args.use_threads else '进程'} 池, max_workers={args.max_workers}")
        progress_queue = None
        manager = None
        if args.use_threads:
            progress_queue = queue_module.Queue()
        else:
            manager = mp.Manager()
            progress_queue = manager.Queue()
        progress_stop_event = threading.Event()
        progress_consumer = threading.Thread(
            target=consume_progress_events,
            args=(progress_queue, global_live_stats, args.live_stats_every, live_flush_path, progress_stop_event),
            daemon=True,
        )
        progress_consumer.start()
        task_args = [
            (str(fp), args.model, judge_model, args.per_file, args.max_tries, args.out,
             args.live_stats_every, lf_str, progress_queue)
            for fp in files
        ]
        executor_class = ThreadPoolExecutor if args.use_threads else ProcessPoolExecutor
        try:
            with executor_class(max_workers=args.max_workers or mp.cpu_count()) as executor:
                future_to_file = {executor.submit(process_single_file, t): t[0] for t in task_args}
                for fut in as_completed(future_to_file):
                    file_path = future_to_file[fut]
                    try:
                        file_results, processed_file, made, fstats = fut.result()
                        results.extend(file_results)
                        total_ok += made
                        merge_filter_stats(filter_stats, fstats)
                        print(f"[INFO] 完成: {Path(processed_file).name} ({made})")
                    except Exception as e:
                        print(f"[ERR] 处理 {file_path} 出错: {e}")
        finally:
            progress_stop_event.set()
            progress_consumer.join(timeout=5)
            if manager is not None:
                manager.shutdown()
    else:
        print("[INFO] 串行模式")
        gen = ChatAdapter(model=args.model)
        judge = ChatAdapter(model=judge_model)
        fallback_judge = None
        if judge_model != args.model:
            try:
                fallback_judge = ChatAdapter(model=args.model)
                print(f"[INFO] 备用法官: {args.model}")
            except Exception as e:
                print(f"[WARN] 无法创建备用法官: {e}")

        live_state = new_live_state()
        for fp in files:
            try:
                print(f"[INFO] 加载 PDF: {fp.name}")
                image_paths = []
                pdf_paths = [str(fp)]
            except Exception as e:
                print(f"[ERR] 加载 {fp} 失败: {e}")
                continue

            made = 0
            for _ in range(args.per_file):
                rec = generate_for_doc(
                    None, gen, judge, args.max_tries,
                    fallback_judge, False, 0,
                    image_paths=[], pdf_paths=pdf_paths,
                    filter_stats=filter_stats,
                    live_stats_every=args.live_stats_every,
                    live_stats_flush_path=live_flush_path,
                    live_state=live_state,
                )
                if rec is None:
                    continue
                rec['src'] = str(fp)
                rec['is_sampled'] = False
                rec['original_size'] = 0
                results.append(rec)
                made += 1
                total_ok += 1

                # 立即写入JSONL文件
                try:
                    with open(args.out, 'a', encoding='utf-8') as fout:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[INFO] 已写入题目到文件: {rec['id']}")
                except Exception as e:
                    print(f"[WARN] 写入题目失败: {e}")

            print(f"[INFO] {fp.name}: 生成 {made}/{args.per_file}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 由于题目已经立即写入JSONL文件，这里只需要处理parquet格式
    if args.out_format == 'parquet':
        import pandas as pd
        pd.DataFrame(results).to_parquet(out_path)
        print(f"[INFO] 已生成Parquet文件: {out_path}")
    else:
        print(f"[INFO] 题目已实时写入JSONL文件: {out_path}")

    print(f"[DONE] Accepted questions: {total_ok}")

    if not args.no_filter_stats:
        print_filter_stats_summary(filter_stats)
        stats_path = args.stats_out or (str(out_path) + '.filter_stats.json')
        try:
            write_filter_stats_json(Path(stats_path), filter_stats)
            print(f"[INFO] 过滤统计已写入: {stats_path}")
        except Exception as e:
            print(f"[WARN] 写入过滤统计失败: {e}")

if __name__ == '__main__':
    main()
