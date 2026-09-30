#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import gzip
import json
import random
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional, Tuple, List, Set
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm
from warcio.archiveiterator import ArchiveIterator

BASE = "https://data.commoncrawl.org"

# 魔数 / 结构快速判定
OLE_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"  # .doc (OLE2 Compound)
ZIP_MAGIC = b"PK\x03\x04"                         # .docx/zip
PDF_MAGIC = b"%PDF-"
HTML_PREFIXES = (b"<!doctype html", b"<html")

# MIME & 后缀（仅作为弱信号；核心仍是内容签名）
DOC_MIMES = {"application/msword", "application/x-msword", "application/octet-stream"}
DOCX_MIMES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/zip",
}
PPTX_MIMES = {
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/zip",
}
PDF_MIMES = {"application/pdf"}


def sha10(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]


def build_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "cc-warc-extractor/2.0 (+https://commoncrawl.org)"})
    retries = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def get_warc_paths(sess: requests.Session, crawl: str) -> List[str]:
    url = f"{BASE}/crawl-data/{crawl}/warc.paths.gz"
    r = sess.get(url, timeout=(10, 60))
    r.raise_for_status()
    return gzip.decompress(r.content).decode("utf-8").strip().splitlines()


def stream_warc_records(sess: requests.Session, warc_rel_path: str) -> Iterable[Tuple[str, Optional[str], bytes, object]]:
    """
    逐条产出 (url, content_type, payload_bytes, http_headers)
    仅对 response 记录产出 payload
    """
    url = f"{BASE}/{warc_rel_path}"
    with sess.get(url, stream=True, timeout=(10, 900)) as r:
        r.raise_for_status()
        gz = gzip.GzipFile(fileobj=r.raw)
        for rec in ArchiveIterator(gz):
            if rec.rec_type != "response":
                continue
            http_headers = rec.http_headers
            u = rec.rec_headers.get_header("WARC-Target-URI") or ""
            ctype = http_headers.get_header("Content-Type") if http_headers else None
            try:
                payload = rec.content_stream().read()
            except Exception:
                continue
            yield (u, ctype, payload, http_headers)


def maybe_decode_content(payload: bytes, http_headers) -> bytes:
    """若有 Content-Encoding:gzip 则解压实体"""
    enc = None
    if http_headers:
        enc = (http_headers.get_header("Content-Encoding") or "").lower().strip()
    if enc in ("gzip", "x-gzip"):
        try:
            return zlib.decompress(payload, zlib.MAX_WBITS | 16)
        except Exception:
            return payload
    return payload


def looks_like_doc(bin_: bytes) -> bool:
    return len(bin_) >= 512 and bin_.startswith(OLE_MAGIC)


def looks_like_docx(bin_: bytes) -> bool:
    return len(bin_) >= 4 and bin_.startswith(ZIP_MAGIC)


def looks_like_pptx(bin_: bytes) -> bool:
    """PPTX文件也是ZIP格式，通过内容检测"""
    if len(bin_) < 4 or not bin_.startswith(ZIP_MAGIC):
        return False
    try:
        content = bin_[:8192]  # 简单的ZIP结构检查：查找ppt目录标识
        return b"ppt/" in content or b"presentation" in content
    except Exception:
        return False


def looks_like_pdf(bin_: bytes) -> bool:
    head = bin_[:8].lstrip()
    if not head.startswith(PDF_MAGIC):
        return False
    tail = bin_[-4096:] if len(bin_) >= 4096 else bin_
    return b"%%EOF" in tail


def safe_filename(url: str, suffix: str) -> str:
    p = urlparse(url)
    host = (p.netloc or "unknown").replace(":", "_")
    return f"{host}_{sha10(url)}.{suffix}"


def load_manifest(path: Path) -> Set[str]:
    seen = set()
    if path.exists():
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "url" in obj:
                        seen.add(obj["url"])
                except Exception:
                    continue
    return seen


def append_manifest(path: Path, url: str, kind: str, warc_path: str, size: int):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"url": url, "kind": kind, "warc": warc_path, "size": size}) + "\n")


def detect_kind(want_types: Set[str], payload: bytes, url: str, ctype: Optional[str]) -> Optional[str]:
    """根据内容签名 + MIME/后缀判定文件类型"""
    kind = None
    if "doc" in want_types and looks_like_doc(payload):
        kind = "doc"
    elif "docx" in want_types and looks_like_docx(payload):
        kind = "docx"
    elif "pptx" in want_types and looks_like_pptx(payload):
        kind = "pptx"
    elif "pdf" in want_types and looks_like_pdf(payload):
        kind = "pdf"

    if kind:
        return kind

    url_l = (url or "").lower()
    ctype_l = (ctype or "").split(";")[0].strip().lower() if ctype else ""

    if "doc" in want_types and (url_l.endswith(".doc") or ctype_l in DOC_MIMES):
        if looks_like_doc(payload) or (ctype_l in DOC_MIMES and not url_l.endswith(".docx")):
            return "doc"

    if "docx" in want_types and (url_l.endswith(".docx") or ctype_l in DOCX_MIMES):
        if ctype_l == "application/zip" and not payload.startswith(ZIP_MAGIC):
            pass
        elif looks_like_docx(payload) or url_l.endswith(".docx"):
            return "docx"

    if "pptx" in want_types and (url_l.endswith(".pptx") or ctype_l in PPTX_MIMES):
        if ctype_l == "application/zip" and not payload.startswith(ZIP_MAGIC):
            pass
        elif looks_like_pptx(payload) or url_l.endswith(".pptx"):
            return "pptx"

    if "pdf" in want_types and (url_l.endswith(".pdf") or ctype_l in PDF_MIMES):
        if looks_like_pdf(payload) or ctype_l == "application/pdf":
            return "pdf"

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl", default="CC-MAIN-2025-18", help="批次，如 CC-MAIN-2025-33")
    ap.add_argument("--types", default="pptx", help="目标类型，逗号分隔：doc,docx,pptx,pdf 任意组合")
    ap.add_argument("--target", type=int, default=2000, help="目标新提取数量")
    ap.add_argument("--warc-count", type=int, default=10000, help="随机扫描多少个 WARC（越大命中越高）")
    ap.add_argument("--min-bytes", type=int, default=1024, help="最小体积（字节），过小常为错误页")
    ap.add_argument("--out", default="cc_pptx_18", help="输出目录")
    ap.add_argument("--sleep", type=float, default=0.05, help="每保存一个后的停顿秒数（温和抓取）")
    ap.add_argument("--workers", type=int, default=20, help="并行抓取线程数（I/O 密集建议 4-8）")
    args = ap.parse_args()

    want_types = {t.strip().lower() for t in args.types.split(",") if t.strip()}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "_manifest.jsonl"

    sess = build_session()

    downloaded_urls = load_manifest(manifest_path)
    print(f"[init] 已有 {len(downloaded_urls)} 条记录在 manifest，将跳过这些 URL。")

    print(f"[1/3] 获取 {args.crawl} 的 warc.paths.gz ...")
    warc_paths_all = get_warc_paths(sess, args.crawl)
    sess.close()
    if not warc_paths_all:
        print("没有获得 WARC 路径，请检查 crawl 名称。")
        return

    random.shuffle(warc_paths_all)
    warc_paths = warc_paths_all[: max(1, args.warc_count)]
    print(f"[1/3] 随机选中 {len(warc_paths)} 个 WARC。")

    print(f"[2/3] 开始解析并严格提取 {sorted(want_types)} ...")
    pbar = tqdm(total=args.target, desc="extract", unit="file")

    state_lock = threading.Lock()
    stop_event = threading.Event()
    in_progress: Set[str] = set()
    saved_count = 0

    def process_warc(warc_rel: str) -> int:
        nonlocal saved_count
        local_saved = 0
        local_sess = build_session()
        try:
            for url, ctype, payload_raw, http_headers in stream_warc_records(local_sess, warc_rel):
                if stop_event.is_set():
                    break
                if not payload_raw or len(payload_raw) < args.min_bytes:
                    continue

                payload = maybe_decode_content(payload_raw, http_headers)
                if len(payload) < args.min_bytes:
                    continue

                if payload[:64].lower().startswith(HTML_PREFIXES):
                    continue

                kind = detect_kind(want_types, payload, url, ctype)
                if not kind:
                    continue

                with state_lock:
                    if (
                        stop_event.is_set()
                        or saved_count >= args.target
                        or url in downloaded_urls
                        or url in in_progress
                    ):
                        continue
                    in_progress.add(url)

                fname = out_dir / safe_filename(url, kind)
                success = False
                size = 0

                try:
                    if fname.exists():
                        try:
                            size = fname.stat().st_size
                        except OSError:
                            size = 0
                        if size >= args.min_bytes:
                            success = True
                        else:
                            size = 0
                    if not success:
                        with open(fname, "wb") as f:
                            f.write(payload)
                        try:
                            size = fname.stat().st_size
                        except OSError:
                            size = 0
                        if size < args.min_bytes:
                            fname.unlink(missing_ok=True)
                            size = 0
                        else:
                            success = True
                except Exception:
                    fname.unlink(missing_ok=True)
                    success = False

                finally:
                    with state_lock:
                        in_progress.discard(url)
                        if success:
                            downloaded_urls.add(url)
                            append_manifest(manifest_path, url, kind, warc_rel, size)
                            saved_count += 1
                            local_saved += 1
                            current = saved_count
                            if saved_count >= args.target:
                                stop_event.set()
                        else:
                            current = saved_count

                if success:
                    pbar.update(1)
                    time.sleep(args.sleep)
                    if current >= args.target:
                        break

                if stop_event.is_set():
                    break
        finally:
            local_sess.close()
        return local_saved

    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_warc = {executor.submit(process_warc, warc_rel): warc_rel for warc_rel in warc_paths}
        try:
            for future in as_completed(future_to_warc):
                warc_rel = future_to_warc[future]
                try:
                    future.result()
                except Exception as exc:
                    print(f"[warn] 处理 {warc_rel} 时出现异常: {exc}")
                if stop_event.is_set():
                    break
        finally:
            stop_event.set()

    pbar.close()

    print(f"[3/3] 完成：本次新提取 {saved_count} 个文件。目录：{out_dir.resolve()}")
    print(f"清单：{manifest_path}（下次运行会自动跳过这些 URL）")
    if saved_count < args.target:
        print("提示：若数量不足，请增大 --warc-count，或改用更早批次（历史期文档更多）。")


if __name__ == "__main__":
    main()
