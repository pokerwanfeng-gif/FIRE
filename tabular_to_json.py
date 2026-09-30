#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSV / XLSX → JSON 批量转换（扁平化输出）。

- 递归扫描输入目录下的 .csv / .xlsx
- 每个表格转成一个 JSON 文件（行列表）
- 自动数字推断（int / float / str）
- 输出默认扁平化，保证无重名冲突
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _infer(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float, bool)):
        return value
    s = str(value).strip()
    if s == "":
        return None
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        sample = f.read(2048)
        f.seek(0)
        try:
            delim = csv.Sniffer().sniff(sample).delimiter
        except csv.Error:
            delim = ","
        reader = csv.DictReader(f, delimiter=delim)
        return [{k: _infer(v) for k, v in row.items()} for row in reader]


def read_xlsx(path: Path) -> List[Dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError:
        raise RuntimeError("读取 xlsx 需要 pandas，请先 pip install pandas openpyxl")
    df = pd.read_excel(path, sheet_name=0, dtype=object)
    return [{col: _infer(row[col]) for col in df.columns} for _, row in df.iterrows()]


def flatten_name(rel: Path) -> str:
    return str(rel).replace(os.sep, "_")


def convert_one(src: Path, dst: Path) -> bool:
    try:
        if src.suffix.lower() == ".csv":
            rows = read_csv(src)
        elif src.suffix.lower() in (".xlsx", ".xls"):
            rows = read_xlsx(src)
        else:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"[OK]  {src} -> {dst}  ({len(rows)} rows)")
        return True
    except Exception as e:
        print(f"[FAIL] {src}  ({e})")
        return False


def main():
    ap = argparse.ArgumentParser(description="CSV/XLSX → JSON 批量转换（扁平化）")
    ap.add_argument("--input_path", required=True, help="输入目录")
    ap.add_argument("--output_path", required=True, help="输出 JSON 目录")
    ap.add_argument("--types", default="csv,xlsx",
                    help="要处理的后缀，逗号分隔（默认：csv,xlsx）")
    ap.add_argument("--preserve-structure", action="store_true",
                    help="保留子目录结构；默认扁平化（路径分隔符转下划线）")
    args = ap.parse_args()

    input_root = Path(args.input_path).resolve()
    output_root = Path(args.output_path).resolve()
    if not input_root.exists():
        print(f"输入路径不存在：{input_root}", file=sys.stderr)
        sys.exit(1)

    types = {("." + t.strip().lower().lstrip(".")) for t in args.types.split(",") if t.strip()}
    files: List[Path] = []
    for ext in types:
        files.extend(p for p in input_root.rglob(f"*{ext}") if p.is_file())
    files.sort()
    if not files:
        print(f"未找到任何 {sorted(types)} 文件")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    used_names: set = set()
    ok = fail = 0
    for src in files:
        rel = src.relative_to(input_root).with_suffix(".json")
        if args.preserve_structure:
            dst = output_root / rel
        else:
            name = flatten_name(rel)
            base, _ = os.path.splitext(name)
            final = name
            i = 1
            while final in used_names:
                final = f"{base}_{i}.json"
                i += 1
            used_names.add(final)
            dst = output_root / final

        if convert_one(src, dst):
            ok += 1
        else:
            fail += 1

    print(f"\n完成：成功 {ok}  失败 {fail}  输出：{output_root}")


if __name__ == "__main__":
    main()
