#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import shutil
import io
import multiprocessing
from typing import List, Tuple
from tqdm import tqdm
from pathlib import Path

import numpy as np
from PIL import Image
import fitz  # PyMuPDF
from rapidocr_onnxruntime import RapidOCR

from langchain.schema.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from model_and_embedding import get_embedding_function, EMBEDDING_NAME

# ---------------- 默认路径 ----------------
DEFAULT_SOURCES = [
    "/home/siton02/md0/crf/cg/data/pdfs",
    "/home/siton02/md0/crf/cg/data/docs",
]
DEFAULT_FAISS_INDEX_PATH_PREFIX = "faiss_index"

# ---------------- OCR/解析参数 ----------------
OCR_DPI = 200
PAGE_TEXT_MIN_CHARS = 40   # 单页少于该字符数 -> 触发该页 OCR
SUPPORT_TXT = {".txt", ".md"}
SUPPORT_PDF = {".pdf"}
SUPPORT_DOCX = {".docx"}


def get_faiss_path(output_dir: str) -> str:
    return os.path.join(output_dir, f"{DEFAULT_FAISS_INDEX_PATH_PREFIX}_{EMBEDDING_NAME}")


# =============== 文本/文档读取 ===============

def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_docx(path: Path) -> str:
    from docx import Document as DocxDoc
    d = DocxDoc(str(path))
    return "\n".join(p.text for p in d.paragraphs)


def pdf_page_to_text_or_ocr(doc: fitz.Document, page_index: int, ocr: RapidOCR) -> str:
    """优先取文字层，太少则对该页 OCR。"""
    try:
        page = doc[page_index]
        t = page.get_text("text") or ""
    except Exception:
        t = ""

    if len(t.strip()) >= PAGE_TEXT_MIN_CHARS:
        return t

    # OCR 回退
    try:
        pix = page.get_pixmap(dpi=OCR_DPI, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        np_img = np.array(img)[:, :, ::-1].copy()  # PIL RGB -> BGR
        result, _ = ocr(np_img)
        if result:
            return "\n".join([line[1] for line in result if isinstance(line, (list, tuple)) and len(line) >= 2])
    except Exception:
        pass
    return ""


def load_single_file_worker(file_path: str) -> List[Document]:
    """
    多进程 worker：读取单个文件并产出 Document 列表（PDF 按页产出）。
    元数据字段尽量与 PyPDFLoader 风格一致：source, page。
    """
    path = Path(file_path)
    suf = path.suffix.lower()
    docs: List[Document] = []

    try:
        if suf in SUPPORT_PDF:
            # PyMuPDF 打开 & 加密处理
            doc = fitz.open(str(path))
            if doc.is_encrypted:
                try:
                    ok = doc.authenticate("")  # 空密码尝试
                except Exception:
                    ok = False
                if not ok:
                    # 跳过加密 PDF
                    return []

            # 每个页面 -> 一个 Document
            ocr = RapidOCR()  # 进程内单例
            for i in range(doc.page_count):
                text = pdf_page_to_text_or_ocr(doc, i, ocr).strip()
                if text:
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": str(path), "page": i}
                    ))
            doc.close()
            return docs

        elif suf in SUPPORT_TXT:
            text = read_txt(path).strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": str(path), "page": 0}))
            return docs

        elif suf in SUPPORT_DOCX:
            text = read_docx(path).strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": str(path), "page": 0}))
            return docs

        else:
            return []

    except KeyboardInterrupt:
        raise
    except Exception as e:
        # 保持静默/轻量报错，避免打断整体流程
        print(f"\nProcess {os.getpid()}: Error loading {path.name}: {e}")
        return []


def collect_files_from_sources(sources: List[str]) -> List[str]:
    files: List[str] = []
    for s in sources:
        p = Path(s)
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if not f.is_file():
                continue
            suf = f.suffix.lower()
            if suf in SUPPORT_PDF or suf in SUPPORT_TXT or suf in SUPPORT_DOCX:
                files.append(str(f))
    return files


# =============== 文档分块/ID ===============

def split_documents(documents: List[Document]) -> List[Document]:
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True,
        separators=["\n\n", "\n", " ", ".", ",", "\u200b", "\uff0c", "\u3001", "\uff0e", "\u3002", ""],
    )
    return splitter.split_documents(tqdm(documents, desc="分割文档 (Splitting documents)"))


def calculate_chunk_ids(chunks: List[Document]) -> List[Document]:
    for chunk in tqdm(chunks, desc="计算块 ID (Calculating chunk IDs)"):
        source = os.path.basename(chunk.metadata.get("source", "unknown_source"))
        page = chunk.metadata.get("page", "unknown_page")
        start_index = chunk.metadata.get("start_index", "unknown_start")
        try:
            page_display = int(page) + 1
        except (ValueError, TypeError):
            page_display = page
        chunk.metadata["id"] = f"{source}:page_{page_display}:start_index_{start_index}"
    return chunks


# =============== FAISS 维护 ===============

def add_to_faiss(chunks: List[Document], faiss_path: str):
    if not chunks:
        print("没有块可以添加到 FAISS 索引。")
        return

    embedding_function = get_embedding_function()

    if os.path.exists(faiss_path):
        print(f"正在从 {faiss_path} 加载现有 FAISS 索引...")
        try:
            db = FAISS.load_local(
                faiss_path,
                embedding_function,
                allow_dangerous_deserialization=True
            )
            print("现有索引已加载。")
            existing_ids = set()
            if hasattr(db, 'docstore') and hasattr(db.docstore, '_dict'):
                for _, doc_obj in db.docstore._dict.items():
                    if doc_obj and hasattr(doc_obj, 'metadata') and doc_obj.metadata.get("id"):
                        existing_ids.add(doc_obj.metadata["id"])
                print(f"现有文档 ID 数: {len(existing_ids)}")

            new_chunks = [c for c in chunks if c.metadata.get("id") not in existing_ids]
            if new_chunks:
                print(f"👉 向索引添加 {len(new_chunks)} 个新块...")
                db.add_documents(tqdm(new_chunks, desc="向 FAISS 添加 (Adding to FAISS)"), batch_size=32)
                print("保存索引...")
                db.save_local(faiss_path)
                print("✅ 索引已更新。")
            else:
                print("✅ 无新增，索引已是最新。")

        except Exception as e:
            print(f"加载/更新索引出错：{e}")
            print("建议使用 --reset 后重建。")
    else:
        print(f"未找到索引，创建新索引：{faiss_path}")
        db = FAISS.from_documents(
            tqdm(chunks, desc="创建 FAISS 索引 (Creating FAISS)"),
            embedding_function
        )
        os.makedirs(os.path.dirname(faiss_path), exist_ok=True)
        db.save_local(faiss_path)
        print(f"✅ 新索引创建完成：{faiss_path}")


def clear_index(faiss_path: str):
    if os.path.exists(faiss_path) and os.path.isdir(faiss_path):
        print(f"移除旧索引：{faiss_path}")
        shutil.rmtree(faiss_path)
        print("✨ 索引已清除。")
    else:
        print(f"索引目录不存在或不是目录：{faiss_path}")


# =============== 主流程 ===============

def load_documents_multiproc(sources: List[str]) -> List[Document]:
    files = collect_files_from_sources(sources)
    if not files:
        print("未找到可处理文件。")
        return []

    num_proc = os.cpu_count() or 4
    print(f"找到 {len(files)} 个文件；使用 {num_proc} 个进程加载。")

    all_docs: List[Document] = []
    with multiprocessing.Pool(processes=num_proc) as pool:
        for docs_from_file in tqdm(
            pool.imap_unordered(load_single_file_worker, files),
            total=len(files),
            desc="加载文件 (Loading files)"
        ):
            if docs_from_file:
                all_docs.extend(docs_from_file)

    print(f"已加载 {len(all_docs)} 个文档页面（Document 单元）。")
    return all_docs


def main():
    parser = argparse.ArgumentParser(
        description="并行加载（带 OCR 回退）-> 分块 -> 写入/更新 FAISS（vLLM Qwen3-Embedding-8B）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        nargs="+",
        default=DEFAULT_SOURCES,
        help="一个或多个源目录（支持递归）；默认即为你的 pdfs 与 docs 目录。"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/siton02/md0/crf/cg/index",
        help="存放 FAISS 索引的目录。"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="处理前清空现有索引目录。"
    )
    args = parser.parse_args()

    faiss_output_path = get_faiss_path(args.output_dir)
    if args.reset:
        clear_index(faiss_output_path)

    # 1) 读取
    documents = load_documents_multiproc(args.source_dir)
    if not documents:
        print("未加载任何文档，退出。")
        return

    # 2) 分块
    chunks = split_documents(documents)
    if not chunks:
        print("未产生任何块，退出。")
        return

    # 3) ID
    chunks = calculate_chunk_ids(chunks)

    # 4) 写入/更新 FAISS
    add_to_faiss(chunks, faiss_output_path)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
