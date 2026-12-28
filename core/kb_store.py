"""SQLite persistence for the knowledge base (documents, chunks, embeddings).

SQLite is the single source of truth; FAISS and BM25 are derived in-memory
indexes rebuilt from these rows on startup by ``core.ingest.KnowledgeBaseService``.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_db_path() -> Path:
    """Resolve KB_DB_PATH (relative paths are relative to the repo root)."""
    raw = os.getenv("KB_DB_PATH")
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else REPO_ROOT / path
    return REPO_ROOT / "data" / "kb.sqlite3"


class KBStore:
    """Thin SQLite repository. No model/index logic lives here."""

    def __init__(self, db_path: str | os.PathLike | None = None):
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    metadata_json TEXT NOT NULL,
                    UNIQUE(doc_id, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS kb_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    # ---- kb_meta ---------------------------------------------------------
    def get_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM kb_meta").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_meta(self, values: dict[str, str]) -> None:
        if not values:
            return
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO kb_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(str(k), str(v)) for k, v in values.items()],
            )

    # ---- documents -------------------------------------------------------
    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def get_document_by_sha(self, sha256: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, sha256, size_bytes, chunk_count, created_at "
                "FROM documents ORDER BY created_at, doc_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def count_documents(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def count_chunks(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def insert_document(
        self,
        *,
        doc_id: str,
        filename: str,
        sha256: str,
        size_bytes: int,
        created_at: str,
        chunks: list[dict[str, Any]],
        meta_updates: dict[str, str] | None = None,
    ) -> None:
        """Insert a document + its chunks (+ optional meta) in one transaction."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents(doc_id, filename, sha256, size_bytes, chunk_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, filename, sha256, int(size_bytes), len(chunks), created_at),
            )
            conn.executemany(
                "INSERT INTO chunks(chunk_id, doc_id, chunk_index, content, embedding, metadata_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        c["chunk_id"],
                        doc_id,
                        int(c["chunk_index"]),
                        c["content"],
                        c["embedding"],
                        json.dumps(c["metadata"], ensure_ascii=False),
                    )
                    for c in chunks
                ],
            )
            if meta_updates:
                conn.executemany(
                    "INSERT INTO kb_meta(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [(str(k), str(v)) for k, v in meta_updates.items()],
                )

    def delete_document(self, doc_id: str) -> bool:
        """Delete the document; chunks are removed by ON DELETE CASCADE."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    # ---- chunks ----------------------------------------------------------
    def load_chunks(self) -> list[dict[str, Any]]:
        """Return chunks in a stable order, with embeddings decoded to float32."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, chunk_index, content, embedding, metadata_json "
                "FROM chunks ORDER BY doc_id, chunk_index"
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "embedding": np.frombuffer(row["embedding"], dtype=np.float32).copy(),
                    "metadata": json.loads(row["metadata_json"]),
                }
            )
        return result
