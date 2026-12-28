#!/usr/bin/env python
"""Offline retrieval evaluation for the local RAG knowledge base.

No LLM calls: for each golden question, run one local retrieval pass
(dense / BM25 / hybrid) and check whether the top-5 chunks contain the
annotated evidence span. Also reports MRR@5 (first hit rank reciprocal).

Usage (from repo root, project venv active):
    python eval/run_eval.py
Outputs:
    eval/results/retrieval_eval.md
    eval/results/retrieval_eval.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import HYBRID_ALPHA  # noqa: E402
from core.ingest import KnowledgeBaseService  # noqa: E402
from core.kb_store import KBStore  # noqa: E402
from core.retriever import retrieve_once  # noqa: E402
from core.vector_store import vector_store  # noqa: E402


def normalize(text: str) -> str:
    """Ignore markdown emphasis/backticks/hash markers and all whitespace."""
    return re.sub(r"[*`#\s]+", "", text or "")


def first_evidence_rank(contexts: list[str], evidence: list[str]) -> int | None:
    for rank, context in enumerate(contexts, start=1):
        normalized_context = normalize(context)
        for span in evidence:
            if span and normalize(span) in normalized_context:
                return rank
    return None


def load_golden(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno} invalid JSON: {exc}") from exc
            if "question" not in item:
                raise SystemExit(f"{path}:{lineno} missing 'question'")
            item.setdefault("id", f"q{lineno:02d}")
            item.setdefault("evidence", [])
            item.setdefault("should_refuse", not bool(item["evidence"]))
            items.append(item)
    return items


def build_eval_kb(docs_dir: Path, db_path: Path, force_rebuild: bool) -> KnowledgeBaseService:
    if force_rebuild:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(db_path) + suffix)
            if candidate.exists():
                candidate.unlink()
    store = KBStore(db_path)
    service = KnowledgeBaseService(store)
    service.load()
    docs = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not docs:
        raise SystemExit(f"no documents found in {docs_dir}")
    for doc in docs:
        result = service.ingest_file(doc)
        print(
            f"  ingest {result.filename}: chunks={result.chunk_count} "
            f"deduplicated={result.deduplicated} doc_id={result.doc_id}",
            flush=True,
        )
    return service


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval-only evaluation (Hit@K / MRR@K)")
    parser.add_argument("--docs-dir", default=str(ROOT / "data" / "demo_docs"))
    parser.add_argument("--golden", default=str(ROOT / "eval" / "golden_qa.jsonl"))
    parser.add_argument("--db", default=str(ROOT / "data" / "eval_kb.sqlite3"))
    parser.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--force-rebuild", action="store_true", default=True)
    args = parser.parse_args()

    docs_dir = Path(args.docs_dir)
    golden_path = Path(args.golden)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building evaluation KB from", docs_dir, flush=True)
    t0 = time.perf_counter()
    service = build_eval_kb(docs_dir, Path(args.db), force_rebuild=args.force_rebuild)
    build_seconds = time.perf_counter() - t0
    print(f"KB built: docs={service.count_documents()} chunks={vector_store.total_chunks} in {build_seconds:.1f}s", flush=True)

    golden = load_golden(golden_path)
    answerable = [g for g in golden if g["evidence"]]
    unanswerable = [g for g in golden if not g["evidence"]]
    print(f"golden: total={len(golden)} answerable={len(answerable)} unanswerable={len(unanswerable)}", flush=True)

    # Verify every evidence span exists in at least one indexed chunk.
    all_contents = [normalize(c) for c in vector_store.contents_map.values()]
    for g in answerable:
        missing = [e for e in g["evidence"] if normalize(e) not in all_contents and not any(normalize(e) in c for c in all_contents)]
        if missing:
            print(f"  WARNING evidence not found in corpus for {g['id']}: {missing}", flush=True)

    modes = [
        ("dense", 1.0),
        ("bm25", 0.0),
        ("hybrid", HYBRID_ALPHA),
    ]

    rows: list[dict] = []
    summary: list[dict] = []
    for mode_name, alpha in modes:
        t1 = time.perf_counter()
        ranks: list[int | None] = []
        for g in answerable:
            contexts, chunk_ids, _metas = retrieve_once(
                g["question"], alpha=alpha, use_rerank=False, limit=args.top_k
            )
            rank = first_evidence_rank(contexts, g["evidence"])
            ranks.append(rank)
            rows.append(
                {
                    "mode": mode_name,
                    "alpha": alpha,
                    "qid": g["id"],
                    "question": g["question"],
                    "rank": rank if rank is not None else "",
                    "hit_at_k": 1 if rank is not None else 0,
                    "reciprocal_rank": round(1.0 / rank, 4) if rank else 0.0,
                    "top1_chunk_id": chunk_ids[0] if chunk_ids else "",
                }
            )
        hits = sum(1 for r in ranks if r is not None)
        hit_rate = hits / len(answerable) if answerable else 0.0
        mrr = sum((1.0 / r) if r else 0.0 for r in ranks) / len(answerable) if answerable else 0.0
        elapsed = time.perf_counter() - t1
        summary.append(
            {
                "mode": mode_name,
                "alpha": alpha,
                "hit_at_k": hit_rate,
                "mrr_at_k": mrr,
                "hits": hits,
                "total": len(answerable),
                "elapsed_s": elapsed,
            }
        )
        print(
            f"{mode_name:6s} alpha={alpha:<4} Hit@{args.top_k}={hit_rate:.4f} "
            f"MRR@{args.top_k}={mrr:.4f} ({hits}/{len(answerable)}) in {elapsed:.1f}s",
            flush=True,
        )

    # CSV: per-question rows
    csv_path = out_dir / "retrieval_eval.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["mode"])
        writer.writeheader()
        writer.writerows(rows)

    # Markdown summary
    lines: list[str] = []
    lines.append("# 检索评测结果（Retrieval-only）")
    lines.append("")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 语料：{docs_dir.name}（{service.count_documents()} 篇，{vector_store.total_chunks} 个 chunk；演示用虚构制度文档）")
    lines.append(f"- golden：{len(golden)} 题 = {len(answerable)} 道可回答 + {len(unanswerable)} 道库外题（库外题不自动计分）")
    lines.append(f"- 检索：FAISS top-10 + jieba/BM25 top-10 → hybrid_merge；不开重排；取 top-{args.top_k}")
    lines.append(f"- 指标：Hit@{args.top_k}=top-{args.top_k} 任一块含 evidence 片段的比例；MRR@{args.top_k}=首个命中名次倒数的均值（未命中记 0）")
    lines.append(f"- 构建 eval KB 耗时：{build_seconds:.1f}s；**只评检索，不评 LLM 生成质量/忠实度**")
    lines.append("")
    lines.append(f"| 模式 | α（语义权重） | Hit@{args.top_k} | MRR@{args.top_k} | 命中题数 | 耗时(s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for item in summary:
        lines.append(
            f"| {item['mode']} | {item['alpha']:.2f} | {item['hit_at_k']:.4f} | "
            f"{item['mrr_at_k']:.4f} | {item['hits']}/{item['total']} | {item['elapsed_s']:.2f} |"
        )
    lines.append("")
    lines.append("## 未命中/低名次明细（按模式）")
    lines.append("")
    for item in summary:
        mode_rows = [r for r in rows if r["mode"] == item["mode"]]
        misses = [r for r in mode_rows if r["hit_at_k"] == 0]
        low = [r for r in mode_rows if r["hit_at_k"] == 1 and isinstance(r["rank"], (int, float)) and r["rank"] > 1]
        lines.append(f"### {item['mode']}（未命中 {len(misses)} 题；非 top-1 命中 {len(low)} 题）")
        for r in misses:
            lines.append(f"- MISS {r['qid']}: {r['question']}（top1: `{r['top1_chunk_id']}`）")
        for r in low[:10]:
            lines.append(f"- rank={r['rank']} {r['qid']}: {r['question']}")
        if not misses and not low:
            lines.append("- 全部 top-1 命中")
        lines.append("")
    lines.append("## 库外题（人工检查用，未自动计分）")
    for g in unanswerable:
        lines.append(f"- {g['id']}: {g['question']}")
    lines.append("")
    lines.append("## 怎么读这个结果")
    lines.append("- 小样本、自写语料、同一 embedding；只说明本语料上的检索排序，不构成泛化结论或生产效果。")
    lines.append("- `dense` 为 α=1.0（按语义排名，BM25 仅作零分填充）；`bm25` 为 α=0.0；`hybrid` 为上游默认 α=0.7，未调参。")
    lines.append("- 上游 `hybrid_merge` 是排名归一化加权，不是概率分数；该表不比较回答正确率或生成幻觉。")
    lines.append("- 若 hybrid 未超过某个单路，照实保留结果并在 README 分析（小语料/词面匹配弱/α 未调），不做选择性汇报。")
    md_path = out_dir / "retrieval_eval.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Wrote", md_path, flush=True)
    print("Wrote", csv_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
