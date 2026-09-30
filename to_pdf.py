#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一的 Office 文档 → PDF 转换器（基于 LibreOffice，支持 doc/docx/ppt/pptx）。

特性：
- 并行转换，每个进程独立 LibreOffice 用户目录，避免冲突
- 失败自动重试
- 可选英文过滤（非英文丢弃）
- 可选页数过滤（超过阈值丢弃）
- 保留/扁平目录结构可选
"""

import argparse
import atexit
import logging
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

try:
    from pypdf import PdfReader  # type: ignore
except ImportError:
    try:
        from PyPDF2 import PdfReader  # type: ignore
    except ImportError:
        PdfReader = None  # type: ignore


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# -------------------------
# 英文过滤相关常量 / 阈值
# -------------------------
ENGLISH_STOPWORDS = {
    "the","be","to","of","and","a","in","that","have","it","for","not","on","with","as","you","do","at",
    "this","but","his","by","from","they","we","say","her","she","or","an","will","my","one","all","would",
    "there","their","what","so","up","out","if","about","who","get","which","go","me","when","make","can",
    "like","time","no","just","him","know","take","people","into","year","your","good","some","could","them",
    "see","other","than","then","now","look","only","come","its","over","think","also","back","after","use",
    "two","how","our","work","first","well","way","even","new","want","because","any","these","give","day",
    "most","us",
}
NON_EN_LANG_HINTS = ["zh","ja","ko","ar","ru","uk","el","he","th","hi","bn","vi","fa","ur"]

SUPPORTED_EXTS = {".doc", ".docx", ".ppt", ".pptx"}

VOWEL_RE = re.compile(r"[aeiouyAEIOUY]")
WORD_RE = re.compile(r"[A-Za-z']+")


@dataclass
class EnglishThresholds:
    min_alpha_chars: int = 600
    min_words: int = 180
    min_stopwords: int = 20
    stopword_ratio_min: float = 0.18
    stopword_ratio_max: float = 0.65
    ascii_letter_ratio_min: float = 0.92
    vowel_word_coverage_min: float = 0.85
    cjk_char_ratio_max: float = 0.003
    nonlatin_char_ratio_max: float = 0.01
    max_digit_ratio: float = 0.25
    min_unique_word_ratio: float = 0.25
    require_docx_lang_en_if_declared: bool = True


# -------------------------
# LibreOffice 检查
# -------------------------
def find_soffice() -> Optional[str]:
    for name in ("libreoffice", "soffice"):
        p = shutil.which(name)
        if p:
            return p
    return None


# -------------------------
# 文件收集
# -------------------------
def find_office_files(input_path: Path, types: set) -> List[Path]:
    if input_path.is_file() and input_path.suffix.lower() in types:
        return [input_path]
    if not input_path.is_dir():
        return []
    files: List[Path] = []
    for ext in types:
        files.extend(p for p in input_path.rglob(f"*{ext}") if p.is_file() and not p.name.startswith("~$"))
    files.sort()
    return files


# -------------------------
# PDF / Office 文本抽取
# -------------------------
def get_pdf_page_count(pdf_path: Path) -> int:
    if not pdf_path.exists():
        return 0
    if PdfReader is not None:
        try:
            return len(PdfReader(str(pdf_path)).pages)
        except Exception:
            pass
    try:
        with pdf_path.open("rb") as f:
            data = f.read()
        return len(re.findall(rb"/Type\s*/Page\b", data))
    except Exception:
        return 0


def extract_pdf_text(pdf_path: Path, char_limit: int = 20000) -> str:
    if not pdf_path.exists() or PdfReader is None:
        return ""
    try:
        reader = PdfReader(str(pdf_path))
        pieces, total = [], 0
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                continue
            pieces.append(text)
            total += len(text)
            if total >= char_limit:
                break
        return " ".join(pieces)
    except Exception:
        return ""


def extract_office_text(path: Path) -> str:
    """从 docx / pptx（ZIP 结构）里尽力抽取文本；doc/ppt 老格式返回空字符串。"""
    suf = path.suffix.lower()
    if suf not in (".docx", ".pptx"):
        return ""
    try:
        with ZipFile(path) as z:
            names = z.namelist()
            targets: List[str] = []
            if suf == ".docx":
                if "word/document.xml" in names:
                    targets = ["word/document.xml"]
            else:
                targets = sorted([n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")])
            pieces: List[str] = []
            for name in targets:
                with z.open(name) as f:
                    xml = f.read().decode("utf-8", errors="ignore")
                pieces.append(re.sub(r"<[^>]+>", " ", xml))
            return " ".join(pieces)
    except Exception:
        return ""


def parse_lang_hints(path: Path) -> Tuple[bool, bool]:
    """返回 (declares_en, declares_non_en)；仅对 docx/pptx 有效。"""
    suf = path.suffix.lower()
    if suf not in (".docx", ".pptx"):
        return False, False
    declares_en = declares_non_en = False
    try:
        with ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith(".xml"):
                    continue
                try:
                    with z.open(name) as f:
                        xml = f.read().decode("utf-8", errors="ignore")
                except Exception:
                    continue
                for pat in (r'w:lang[^>]*?w:val="([^"]+)"', r'xml:lang="([^"]+)"', r'lang="([^"]+)"'):
                    for m in re.finditer(pat, xml):
                        val = m.group(1).lower()
                        if "en" in val:
                            declares_en = True
                        if any(h in val for h in NON_EN_LANG_HINTS):
                            declares_non_en = True
    except Exception:
        pass
    return declares_en, declares_non_en


def strict_english_score(text: str, th: EnglishThresholds) -> Tuple[bool, str]:
    if not text:
        return False, "empty-text"
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False, "no-letters"

    total_chars = len(text)
    alpha_chars = len(letters)
    ascii_letters = sum(1 for ch in letters if ch.isascii())
    digits = sum(1 for ch in text if ch.isdigit())
    cjk = sum(
        1 for ch in text
        if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af"
    )
    nonlatin_letters = sum(1 for ch in letters if not re.match(r"[A-Za-z]", ch))

    if alpha_chars < th.min_alpha_chars:
        return False, "alpha-chars-low"
    if ascii_letters / max(alpha_chars, 1) < th.ascii_letter_ratio_min:
        return False, "ascii-letter-ratio-low"
    if cjk / max(total_chars, 1) > th.cjk_char_ratio_max:
        return False, "cjk-ratio-high"
    if nonlatin_letters / max(alpha_chars, 1) > th.nonlatin_char_ratio_max:
        return False, "nonlatin-ratio-high"
    if digits / max(total_chars, 1) > th.max_digit_ratio:
        return False, "digit-ratio-high"

    words = WORD_RE.findall(text)
    if len(words) < th.min_words:
        return False, "words-low"

    lw = [w.lower() for w in words]
    stop_hits = sum(1 for w in lw if w in ENGLISH_STOPWORDS)
    stop_ratio = stop_hits / max(len(words), 1)
    if stop_hits < th.min_stopwords:
        return False, "stopwords-low"
    if not (th.stopword_ratio_min <= stop_ratio <= th.stopword_ratio_max):
        return False, "stopword-ratio-out"

    words_ge2 = [w for w in words if len(w) >= 2]
    if not words_ge2:
        return False, "no-words-ge2"
    if sum(1 for w in words_ge2 if VOWEL_RE.search(w)) / len(words_ge2) < th.vowel_word_coverage_min:
        return False, "vowel-coverage-low"

    if len(set(lw)) / len(lw) < th.min_unique_word_ratio:
        return False, "unique-word-ratio-low"

    return True, "ok"


# -------------------------
# 每个进程独立的 LibreOffice 配置
# -------------------------
_LO_PROFILE_DIR: Optional[Path] = None
_SOFFICE_BIN: Optional[str] = None


def _init_worker(soffice_bin: str) -> None:
    global _LO_PROFILE_DIR, _SOFFICE_BIN
    _LO_PROFILE_DIR = Path(tempfile.mkdtemp(prefix="lo_profile_")).absolute()
    _SOFFICE_BIN = soffice_bin

    def _cleanup():
        try:
            shutil.rmtree(_LO_PROFILE_DIR, ignore_errors=True)
        except Exception:
            pass

    atexit.register(_cleanup)


def convert_one(input_file: Path, output_dir: Path, timeout_sec: int, retry: int) -> Tuple[bool, str, Optional[Path]]:
    """在工作进程中调用。返回 (ok, msg, output_pdf_path)。"""
    global _LO_PROFILE_DIR, _SOFFICE_BIN
    assert _LO_PROFILE_DIR is not None and _SOFFICE_BIN is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_pdf = output_dir / (input_file.stem + ".pdf")

    env = os.environ.copy()
    env.setdefault("HOME", str(Path.home()))
    env_arg = f"-env:UserInstallation={_LO_PROFILE_DIR.as_uri()}"
    cmd = [
        _SOFFICE_BIN, env_arg,
        "--headless", "--nologo", "--nofirststartwizard",
        "--convert-to", "pdf",
        "--outdir", str(output_dir),
        str(input_file),
    ]

    last_error = ""
    for attempt in range(max(1, retry)):
        try:
            proc = subprocess.run(cmd, capture_output=True, env=env, timeout=timeout_sec)
            if proc.returncode == 0 and output_pdf.exists():
                return True, f"ok (attempt {attempt + 1})" if attempt else "ok", output_pdf
            last_error = f"rc={proc.returncode}, no-output={not output_pdf.exists()}"
        except subprocess.TimeoutExpired:
            last_error = f"timeout>{timeout_sec}s"
        except Exception as e:
            last_error = f"exception: {e}"
    return False, last_error, output_pdf


# -------------------------
# worker 主体：单个文件的端到端处理
# -------------------------
def worker_process_one(task: Dict[str, Any]) -> Dict[str, Any]:
    th: EnglishThresholds = task["thresholds"]
    input_root = Path(task["input_root"])
    output_root = Path(task["output_root"])
    preserve: bool = task["preserve"]
    filter_english: bool = task["filter_english"]
    max_pages: int = task["max_pages"]
    timeout: int = task["timeout"]
    retry: int = task["retry"]
    skip_existing: bool = task["skip_existing"]
    src = Path(task["src"])

    if preserve and input_root.is_dir():
        rel = src.relative_to(input_root)
        out_dir = output_root / rel.parent
    else:
        out_dir = output_root

    output_pdf = out_dir / (src.stem + ".pdf")

    if skip_existing and output_pdf.exists() and output_pdf.stat().st_mtime >= src.stat().st_mtime:
        return {"ok": True, "reason": "skip", "src": str(src), "pdf": str(output_pdf)}

    if filter_english:
        declares_en, declares_non_en = parse_lang_hints(src)
        if th.require_docx_lang_en_if_declared and declares_non_en and not declares_en:
            return {"ok": False, "reason": "declared-non-en", "src": str(src), "pdf": None}

    ok, msg, output_pdf = convert_one(src, out_dir, timeout_sec=timeout, retry=retry)
    if not ok or output_pdf is None or not output_pdf.exists():
        return {"ok": False, "reason": "convert-failed", "detail": msg, "src": str(src), "pdf": None}

    if max_pages > 0:
        pages = get_pdf_page_count(output_pdf)
        if pages > max_pages:
            output_pdf.unlink(missing_ok=True)
            return {"ok": False, "reason": "pages", "detail": pages, "src": str(src), "pdf": None}

    if filter_english:
        text = extract_pdf_text(output_pdf) or extract_office_text(src)
        is_en, reason = strict_english_score(text, th)
        if not is_en:
            output_pdf.unlink(missing_ok=True)
            return {"ok": False, "reason": "language", "detail": reason, "src": str(src), "pdf": None}

    return {"ok": True, "reason": None, "src": str(src), "pdf": str(output_pdf)}


# -------------------------
# 主流程
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="批量 Office 文档 → PDF（基于 LibreOffice，支持 doc/docx/ppt/pptx）")
    ap.add_argument("--input_path", required=True, help="输入路径（文件或目录）")
    ap.add_argument("--output_path", required=True, help="输出目录")
    ap.add_argument("--types", default="doc,docx,ppt,pptx",
                    help="要处理的类型，逗号分隔（默认：doc,docx,ppt,pptx）")
    ap.add_argument("--workers", type=int, default=max(1, min(8, multiprocessing.cpu_count())),
                    help="并行进程数（默认 min(8, CPU核数)）")
    ap.add_argument("--timeout", type=int, default=300, help="单文件转换超时秒数（默认 300）")
    ap.add_argument("--retry", type=int, default=2, help="失败重试次数（默认 2）")
    ap.add_argument("--preserve-structure", action="store_true", help="保持原有目录结构")
    ap.add_argument("--skip-existing", action="store_true", help="若目标 PDF 已存在且较新则跳过")
    ap.add_argument("--filter-english", action="store_true", help="启用严格英文过滤（非英文丢弃）")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="最大页数，超过则丢弃（0 = 不限制；常用值：19）")
    ap.add_argument("--dry-run", action="store_true", help="预览模式，不实际转换")
    args = ap.parse_args()

    types = {("." + t.strip().lower().lstrip(".")) for t in args.types.split(",") if t.strip()}
    types = types & SUPPORTED_EXTS
    if not types:
        logger.error(f"--types 解析为空或不支持，可选：{sorted(SUPPORTED_EXTS)}")
        sys.exit(1)

    input_path = Path(args.input_path).resolve()
    if not input_path.exists():
        logger.error(f"输入路径不存在：{input_path}")
        sys.exit(1)

    output_path = Path(args.output_path).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    files = find_office_files(input_path, types)
    if not files:
        logger.warning(f"未找到任何 {sorted(types)} 文件")
        return
    logger.info(f"找到 {len(files)} 个待转换文件，类型：{sorted(types)}")
    logger.info(f"英文过滤：{'启用' if args.filter_english else '禁用'}；最大页数：{args.max_pages or '不限'}")

    if args.dry_run:
        for i, f in enumerate(files, 1):
            rel = f.relative_to(input_path) if args.preserve_structure and input_path.is_dir() else Path(f.name)
            print(f"{i:4d}. {f} -> {output_path / rel.with_suffix('.pdf')}")
        return

    soffice = find_soffice()
    if not soffice:
        logger.error("未找到 libreoffice/soffice，请先安装：sudo apt-get install -y libreoffice")
        sys.exit(1)
    logger.info(f"使用：{soffice}")

    th = EnglishThresholds()
    tasks: List[Dict[str, Any]] = [
        {
            "thresholds": th,
            "input_root": str(input_path),
            "output_root": str(output_path),
            "preserve": args.preserve_structure,
            "filter_english": args.filter_english,
            "max_pages": args.max_pages,
            "timeout": args.timeout,
            "retry": args.retry,
            "skip_existing": args.skip_existing,
            "src": str(f),
        }
        for f in files
    ]

    stats = {"ok": 0, "skip": 0, "fail": 0, "dropped_lang": 0, "dropped_pages": 0, "dropped_declared": 0}
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=_init_worker, initargs=(soffice,)) as exe:
        futures = [exe.submit(worker_process_one, t) for t in tasks]
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as e:
                stats["fail"] += 1
                logger.error(f"任务异常：{e}")
                continue

            name = Path(res["src"]).name
            if res["ok"]:
                if res.get("reason") == "skip":
                    stats["skip"] += 1
                    logger.info(f"[SKIP] {name}")
                else:
                    stats["ok"] += 1
                    logger.info(f"[ OK ] {name}")
            else:
                reason = res.get("reason")
                if reason == "language":
                    stats["dropped_lang"] += 1
                    logger.info(f"[DROP:非英文] {name}")
                elif reason == "pages":
                    stats["dropped_pages"] += 1
                    logger.info(f"[DROP:页数>{args.max_pages}] {name}")
                elif reason in ("declared-non-en", "docx-lang-non-en"):
                    stats["dropped_declared"] += 1
                    logger.info(f"[DROP:声明非英文] {name}")
                else:
                    stats["fail"] += 1
                    logger.info(f"[FAIL:{reason}] {name} ({res.get('detail','')})")

    logger.info("\n========== 汇总 ==========")
    logger.info(f"成功: {stats['ok']}  跳过: {stats['skip']}  失败: {stats['fail']}")
    if args.filter_english:
        logger.info(f"过滤(声明非英文): {stats['dropped_declared']}  过滤(非英文内容): {stats['dropped_lang']}")
    if args.max_pages > 0:
        logger.info(f"过滤(页数>{args.max_pages}): {stats['dropped_pages']}")
    logger.info(f"输出目录：{output_path}")


if __name__ == "__main__":
    main()
