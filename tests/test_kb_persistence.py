"""Tests for the local fork's incremental KB / SQLite persistence (M1/M2).

Uses fake embeddings so no model download or network/LLM key is required.
"""
import numpy as np
import pytest

import core.ingest as ingest_mod
from core.bm25_index import bm25_manager
from core.generator import _build_structured_sources
from core.ingest import IngestError, KBConfigMismatchError, KnowledgeBaseService
from core.kb_store import KBStore
from core.vector_store import vector_store


def fake_encode(texts, show_progress=False):
    """Deterministic 4-dim embeddings, no model download."""
    rows = []
    for t in texts:
        rows.append([len(t) % 11 + 1.0, t.count("的") + 1.0, t.count("制度") + 1.0, 1.0])
    return np.asarray(rows, dtype="float32")


@pytest.fixture(autouse=True)
def clean_global_indexes():
    vector_store.clear()
    bm25_manager.clear()
    yield
    vector_store.clear()
    bm25_manager.clear()


@pytest.fixture
def fake_embed(monkeypatch):
    monkeypatch.setattr(ingest_mod, "encode_texts", fake_encode)


def _service(tmp_path, **kwargs):
    return KnowledgeBaseService(KBStore(tmp_path / "kb.sqlite3"), **kwargs)


def test_ingest_persists_and_reloads_after_restart(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    source = tmp_path / "出差制度.md"
    source.write_text("星舟科技差旅与报销制度。员工出差前需要在系统提交申请。" * 30, encoding="utf-8")

    result = svc.ingest_file(source)

    assert result.deduplicated is False
    assert result.chunk_count >= 1
    assert vector_store.total_chunks == result.chunk_count
    assert svc.count_documents() == 1

    # simulate a process restart: same SQLite DB, brand-new service, indexes rebuilt
    svc2 = _service(tmp_path)
    loaded_chunks = svc2.load()

    assert loaded_chunks == result.chunk_count
    assert vector_store.total_chunks == result.chunk_count
    assert bm25_manager.bm25_index is not None
    docs = svc2.list_documents()
    assert len(docs) == 1
    assert docs[0]["filename"] == "出差制度.md"
    assert docs[0]["doc_id"] == result.doc_id


def test_same_content_is_idempotent_even_with_different_filename(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    data = "重复上传测试：同一内容只应该入库一次。".encode("utf-8")

    first = svc.ingest_bytes(data, "a.md")
    second = svc.ingest_bytes(data, "renamed.md")

    assert first.deduplicated is False
    assert second.deduplicated is True
    assert second.doc_id == first.doc_id
    assert second.filename == "a.md"
    assert svc.count_documents() == 1
    assert vector_store.total_chunks == first.chunk_count


def test_delete_removes_chunks_and_rebuilds_index(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    r1 = svc.ingest_bytes("第一份文档：请假需要提前申请。".encode("utf-8"), "leave.md")
    r2 = svc.ingest_bytes("第二份文档：报销需要发票。".encode("utf-8"), "expense.md")
    assert svc.count_documents() == 2

    assert svc.delete_document(r1.doc_id) is True

    assert svc.count_documents() == 1
    assert vector_store.total_chunks == r2.chunk_count
    assert all(m.get("doc_id") != r1.doc_id for m in vector_store.metadatas_map.values())
    assert all(not chunk_id.startswith(r1.doc_id) for chunk_id in vector_store.id_order)
    assert svc.delete_document(r1.doc_id) is False

    assert svc.delete_document(r2.doc_id) is True
    assert svc.count_documents() == 0
    assert vector_store.is_ready is False


def test_rejects_empty_unsupported_and_unparseable_input(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    with pytest.raises(IngestError):
        svc.ingest_bytes(b"", "empty.md")
    with pytest.raises(IngestError):
        svc.ingest_bytes(b"hello", "notes.exe")
    with pytest.raises(IngestError):
        svc.ingest_bytes(b"   \n\t", "blank.md")
    assert svc.count_documents() == 0
    assert vector_store.is_ready is False


def test_embedding_model_mismatch_is_rejected_on_load(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    svc.ingest_bytes("制度内容".encode("utf-8"), "a.md")

    other = KnowledgeBaseService(KBStore(tmp_path / "kb.sqlite3"), embedding_model="some-other-model")
    with pytest.raises(KBConfigMismatchError):
        other.load()


def test_embedding_dim_mismatch_is_rejected_on_load(tmp_path, fake_embed):
    svc = _service(tmp_path)
    svc.load()
    svc.ingest_bytes("制度内容".encode("utf-8"), "a.md")
    svc.store.set_meta({"embedding_dim": "999"})

    with pytest.raises(KBConfigMismatchError):
        _service(tmp_path).load()


def test_structured_sources_have_doc_and_chunk_ids_and_are_deduped():
    long_text = "这是一段用于验证引用摘要的文本。" * 40
    sources = _build_structured_sources(
        [long_text, long_text, "网络摘要"],
        ["doc_abc_0", "doc_abc_0", "web:https://example.test/x"],
        [
            {"source": "a.md", "doc_id": "doc_abc", "chunk_index": 0},
            {"source": "a.md", "doc_id": "doc_abc", "chunk_index": 0},
            {"source": "web", "title": "Example", "url": "https://example.test/x"},
        ],
    )

    assert [s["chunk_id"] for s in sources] == ["doc_abc_0", "web:https://example.test/x"]
    local = sources[0]
    assert local["type"] == "local"
    assert local["doc_id"] == "doc_abc"
    assert local["chunk_index"] == 0
    assert local["source"] == "a.md"
    assert local["snippet"].endswith("...")
    assert len(local["snippet"]) <= 503
    assert sources[1]["type"] == "web"
    assert sources[1]["url"] == "https://example.test/x"


def test_query_answer_with_sources_returns_retrieval_citations(monkeypatch):
    """End-to-end generator path with a fake LLM: sources must not be parsed from answer text."""
    from core import generator

    monkeypatch.setattr(type(vector_store), "is_ready", property(lambda self: True))
    monkeypatch.setattr(generator, "detect_conflicts", lambda sources: False)
    monkeypatch.setattr(
        generator,
        "recursive_retrieval",
        lambda **kwargs: (
            ["办公网络密码每月 1 日轮换一次。"],
            ["doc_abc_0"],
            [{"source": "01-入职与IT指南.md", "doc_id": "doc_abc", "chunk_index": 0}],
        ),
    )
    monkeypatch.setattr(generator, "call_cloud_api", lambda *args, **kwargs: "每月 1 日轮换一次。")

    answer, sources = generator.query_answer_with_sources("Wi-Fi 密码多久轮换？", model_choice="siliconflow")

    assert answer == "每月 1 日轮换一次。"
    assert sources == [
        {
            "type": "local",
            "doc_id": "doc_abc",
            "chunk_id": "doc_abc_0",
            "source": "01-入职与IT指南.md",
            "snippet": "办公网络密码每月 1 日轮换一次。",
            "chunk_index": 0,
        }
    ]


def test_rerank_none_fallback_respects_top_k():
    """RERANK_METHOD=none should still return only top_k chunks (not all candidates)."""
    from core.reranker import rerank_results

    docs = ["d1", "d2", "d3", "d4"]
    ids = ["c1", "c2", "c3", "c4"]
    metas = [{"source": "a.md"} for _ in docs]

    ranked = rerank_results("q", docs, ids, metas, method="none", top_k=2)

    assert [item[0] for item in ranked] == ["c1", "c2"]
