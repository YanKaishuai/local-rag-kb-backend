"""Knowledge-base service: incremental ingestion, persistence, index rebuild.

Replaces the old Gradio-bound ``rag_demo.process_multiple_files`` flow which
cleared the whole store on every upload and kept state only in memory.

Flow: bytes -> sha256 -> (dedupe?) -> extract_text -> split_text -> embeddings
      -> one SQLite transaction -> rebuild FAISS + BM25 from persisted chunks.
"""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config import CHUNK_OVERLAP, CHUNK_SIZE
from core.bm25_index import bm25_manager
from core.document_loader import extract_text
from core.embeddings import EMBED_MODEL_NAME, encode_texts
from core.kb_store import KBStore
from core.text_splitter import split_text
from core.vector_store import vector_store

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".xlsx", ".xls", ".pptx"}


class IngestError(ValueError):
    """User-fixable input problem (empty/unsupported/unparseable file)."""


class KBConfigMismatchError(RuntimeError):
    """Persisted embeddings were produced by a different model/dimension."""


@dataclass
class IngestResult:
    doc_id: str
    filename: str
    chunk_count: int
    deduplicated: bool = False


def _clean_filename(filename: str) -> str:
    name = (filename or "upload").replace("\\", "/")
    return os.path.basename(name) or "upload"


class KnowledgeBaseService:
    """Single-process KB service backed by SQLite + in-memory FAISS/BM25."""

    def __init__(self, store: KBStore | None = None, embedding_model: str | None = None):
        self.store = store or KBStore()
        self.embedding_model = embedding_model or EMBED_MODEL_NAME
        self._lock = threading.RLock()

    # ---- startup / derived indexes --------------------------------------
    def load(self) -> int:
        """Validate embedding config against the DB and rebuild in-memory indexes."""
        with self._lock:
            meta = self.store.get_meta()
            stored_model = meta.get("embedding_model")
            if stored_model and stored_model != self.embedding_model:
                raise KBConfigMismatchError(
                    "Embedding model mismatch: indexed with "
                    f"'{stored_model}', current config is '{self.embedding_model}'. "
                    "Delete/re-ingest data/kb.sqlite3 or set EMBED_MODEL_NAME back."
                )
            stored_dim = meta.get("embedding_dim")
            if stored_dim is not None:
                stored_dim = int(stored_dim)
            return self._rebuild_indexes(stored_dim=stored_dim)

    def _rebuild_indexes(self, stored_dim: int | None = None) -> int:
        chunks = self.store.load_chunks()
        vector_store.clear()
        bm25_manager.clear()
        if not chunks:
            return 0
        dims = {len(c["embedding"]) for c in chunks}
        if len(dims) != 1:
            raise KBConfigMismatchError(f"Mixed embedding dimensions in SQLite: {sorted(dims)}")
        if stored_dim is not None and dims != {stored_dim}:
            raise KBConfigMismatchError(
                f"Embedding dimension mismatch: kb_meta says {stored_dim}, chunks have {sorted(dims)}"
            )
        texts = [c["content"] for c in chunks]
        ids = [c["chunk_id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        embeddings = np.stack([c["embedding"] for c in chunks]).astype(np.float32, copy=False)
        vector_store.build_index(texts, ids, metadatas, embeddings)
        bm25_manager.build_index(texts, ids)
        logger.info("知识库已从 SQLite 恢复：%d 个 chunk", len(chunks))
        return len(chunks)

    # ---- ingestion -------------------------------------------------------
    def ingest_file(self, file_path: str | os.PathLike, filename: str | None = None) -> IngestResult:
        path = Path(file_path)
        return self.ingest_bytes(path.read_bytes(), filename or path.name)

    def ingest_bytes(self, data: bytes, filename: str) -> IngestResult:
        filename = _clean_filename(filename)
        ext = Path(filename).suffix.lower()
        if not data:
            raise IngestError("文件为空")
        if ext not in SUPPORTED_EXTENSIONS:
            raise IngestError(
                f"不支持的文件类型 {ext or '(无扩展名)'}，支持: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        with self._lock:
            sha256 = hashlib.sha256(data).hexdigest()
            existing = self.store.get_document_by_sha(sha256)
            if existing:
                return IngestResult(
                    doc_id=existing["doc_id"],
                    filename=existing["filename"],
                    chunk_count=existing["chunk_count"],
                    deduplicated=True,
                )

            # extract on a real path because extract_text() dispatches on suffix
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(data)
                    tmp_path = tmp.name
                text = extract_text(tmp_path) or ""
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        logger.warning("无法删除临时文件 %s", tmp_path)

            if not text.strip():
                raise IngestError(
                    f"无法从 {filename} 提取文本（可能是扫描版 PDF、空文档或不支持的内部格式）"
                )

            chunks = split_text(text)
            if not chunks:
                raise IngestError(f"{filename} 切分后没有文本块")

            embeddings = np.asarray(encode_texts(chunks), dtype=np.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
                raise IngestError("Embedding 输出形状异常（应与文本块数量一致）")
            dim = int(embeddings.shape[1])

            meta = self.store.get_meta()
            stored_model = meta.get("embedding_model")
            if stored_model and stored_model != self.embedding_model:
                raise KBConfigMismatchError(
                    "Embedding model mismatch: indexed with "
                    f"'{stored_model}', current config is '{self.embedding_model}'. "
                    "Delete/re-ingest data/kb.sqlite3 or set EMBED_MODEL_NAME back."
                )
            stored_dim = meta.get("embedding_dim")
            if stored_dim is not None and int(stored_dim) != dim:
                raise KBConfigMismatchError(
                    f"Embedding dimension mismatch: indexed with {stored_dim}, current model gives {dim}."
                )

            doc_id = f"doc_{sha256[:16]}"
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            chunk_rows: list[dict[str, Any]] = []
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                chunk_rows.append(
                    {
                        "chunk_id": f"{doc_id}_{i}",
                        "chunk_index": i,
                        "content": chunk,
                        "embedding": np.asarray(emb, dtype=np.float32).tobytes(),
                        "metadata": {
                            "source": filename,
                            "doc_id": doc_id,
                            "chunk_index": i,
                        },
                    }
                )

            meta_updates = {
                "embedding_model": self.embedding_model,
                "embedding_dim": str(dim),
                "chunk_size": str(CHUNK_SIZE),
                "chunk_overlap": str(CHUNK_OVERLAP),
            }
            try:
                self.store.insert_document(
                    doc_id=doc_id,
                    filename=filename,
                    sha256=sha256,
                    size_bytes=len(data),
                    created_at=created_at,
                    chunks=chunk_rows,
                    meta_updates=meta_updates,
                )
            except Exception:
                # A concurrent identical upload may have won the race.
                existing = self.store.get_document_by_sha(sha256)
                if existing:
                    return IngestResult(
                        doc_id=existing["doc_id"],
                        filename=existing["filename"],
                        chunk_count=existing["chunk_count"],
                        deduplicated=True,
                    )
                raise

            self._rebuild_indexes(stored_dim=dim)
            logger.info("文档入库成功: %s -> %s (%d chunks)", filename, doc_id, len(chunks))
            return IngestResult(
                doc_id=doc_id, filename=filename, chunk_count=len(chunks), deduplicated=False
            )

    # ---- document management --------------------------------------------
    def list_documents(self) -> list[dict[str, Any]]:
        return self.store.list_documents()

    def count_documents(self) -> int:
        return self.store.count_documents()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            deleted = self.store.delete_document(doc_id)
            if not deleted:
                return False
            self._rebuild_indexes()
            logger.info("文档已删除: %s", doc_id)
            return True


# Process-wide singleton used by the FastAPI app and Gradio entry point.
# Tests / eval can construct their own KnowledgeBaseService with a temp KBStore.
kb_service = KnowledgeBaseService()
