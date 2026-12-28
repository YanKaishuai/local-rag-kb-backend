# 本地改造版说明（main）

> 基于上游 [Local_Pdf_Chat_RAG](https://github.com/weiwill88/Local_Pdf_Chat_RAG) commit `38b39f6`（MIT）。
> 本文件只说明**本地新增/修改**；上游的完整介绍见 [README.md](README.md) / [README.zh-CN.md](README.zh-CN.md)。
> 运行日志、简历与面试材料在仓库外：`../../reports/run-log.md`、`../../reports/interview-pack/`。
> 已推送到 GitHub 公开仓库：<https://github.com/YanKaishuai/local-rag-kb-backend>（默认分支 `main`）。

## 1. 这次改了什么

| 模块 | 改动 | 对应上游问题 |
| --- | --- | --- |
| `core/kb_store.py`（新） | SQLite 仓储：`documents` / `chunks`（embedding 以 float32 BLOB 存储）/ `kb_meta` | 上游知识库只在内存，进程退出即丢 |
| `core/ingest.py`（新） | `KnowledgeBaseService`：解析→400/40 切片→encoding→SQLite 单事务→重建 FAISS+BM25；文档级增量；内容哈希幂等；删除后重建；embedding 维度/模型校验 | `rag_demo.process_multiple_files` 每次上传先 `clear()` 全库；时间戳 doc_id 不幂等 |
| `api_router.py` | 不再 import `rag_demo`；`POST /api/upload` 返回 `doc_id/filename/chunks/deduplicated`；新增 `GET /api/documents`、`DELETE /api/documents/{doc_id}`；`/api/ask` 直接返回结构化 `sources`；启动时 `kb_service.load()`；`/api/status` 增加 `doc_count/embedding_model/persisted/default_model_choice` | 上传依赖 Gradio 且用临时文件名；sources 靠正则解析回答文本 |
| `core/generator.py` | 新增 `query_answer_with_sources()` 与 `_build_structured_sources()`；`query_answer()` 保持兼容 | 结构化 sources 来自检索阶段的 `chunk_id` + metadata |
| `core/retriever.py` | 抽出 `retrieve_once(query, alpha, use_rerank, limit)`，生成路径与评测共用 | 之前无法在不调 LLM 的情况下做可复现的 dense/BM25/hybrid 对比 |
| `core/reranker.py` | `RERANK_METHOD=none` 的 fallback 现在遵守 `top_k`（原来会返回全部 10 个候选） | 关重排后上下文/`sources` 数量应为 5，而不是 10 |
| `config.py` / `core/embeddings.py` | 默认 embedding 改为 `BAAI/bge-small-zh-v1.5`（可 `EMBED_MODEL_NAME` 覆盖）；`MAX_RETRIEVAL_ITERATIONS` 默认 1（env 可配）；`CHUNK_SIZE/CHUNK_OVERLAP/HYBRID_ALPHA` 可 env；`HF_ENDPOINT` 用 `setdefault` 不强制覆盖 | 默认英文 embedding；3 轮递归检索 + 默认 cross-encoder 重排在 CPU 上慢 |
| `rag_demo.py` | `process_multiple_files` 改为逐篇增量入库；启动时 `kb_service.load()`；模型信息不再硬编码 | Gradio 路径与 API 共享服务层 |
| `tests/test_kb_persistence.py`（新） | 9 个无网络/无模型下载的测试：持久化重载、同内容幂等（改文件名）、删除重建、空/不支持/空白输入、embedding 模型不匹配、维度不匹配、结构化 sources 去重/字段、`query_answer_with_sources` 用 mock LLM 验证引用来自检索阶段、rerank none fallback top_k | 上游无状态存储/去重/引用测试 |
| `tests/test_api_status.py` | 改为 monkeypatch 掉两个 key 后断言，不再依赖本地 `.env` 是否配置了真实凭据 | 原测试在填入真实 key 后会失败（测试隔离问题） |
| `eval/`（新） | `golden_qa.jsonl`（15 可回答 + 3 库外）、`run_eval.py`、`results/retrieval_eval.md/.csv` | 上游无检索评估 |
| `data/demo_docs/`（新） | 4 篇自写中文虚构制度文档（14 chunks）作为演示/评测语料 | — |

上游没有被改动的部分：`core/vector_store.py`、`core/bm25_index.py`、`core/document_loader.py`、`core/text_splitter.py`、`core/generator.py` 的 prompt 模板与 LLM 适配（除新增结构化 sources 出口外）、`features/*`。

## 2. 架构与数据流

```text
POST /api/upload (multipart)                    POST /api/ask
        │                                               │
        ▼                                               ▼
core.ingest.KnowledgeBaseService            core.generator.query_answer_with_sources
  ├─ sha256(bytes) → 已有 docs? 幂等返回        ├─ recursive_retrieval → retrieve_once
  ├─ extract_text → split_text(400/40)         │     ├─ encode_query(bge-small-zh)
  ├─ encode_texts → float32 (n, 512)           │     ├─ vector_store.search (FAISS top-10)
  ├─ SQLite 事务：documents+chunks+kb_meta     │     ├─ bm25_manager.search (top-10)
  └─ _rebuild_indexes() ← SQLite 取全部 chunks  │     ├─ hybrid_merge(α=0.7)
        ├─ vector_store.build_index            │     └─ rerank_results (RERANK_METHOD=none → 跳过)
        └─ bm25_manager.build_index            ├─ _build_context/_build_prompt → LLM
                                                └─ answer + _build_structured_sources(sources)
GET /api/documents / DELETE /api/documents/{id} → SQLite → 重建内存索引
GET /api/status → doc_count / total_chunks / embedding_model / persisted / ...
```

- **SQLite 是唯一事实源**；FAISS 与 BM25 是派生内存索引：`kb_service.load()` 在 FastAPI lifespan 启动时把它们从 SQLite 重建出来。重启后不丢知识库，不直接持久化 `faiss.index` 以避免两份状态。
- **写路径**：单进程 `threading.RLock` + 一个 SQLite 事务（documents/chunks/kb_meta 一起成功或失败）→ 提交后重建索引；空文件/不支持类型/解析为空 → `IngestError` → HTTP 400；embedding 模型或维度与库不一致 → `KBConfigMismatchError` → HTTP 409。
- **文档身份**：`doc_id = "doc_" + sha256(file bytes)[:16]`；`chunk_id = f"{doc_id}_{chunk_index}"`。同内容重复上传（即使改名）→ `deduplicated: true`，不新增 chunk；同名不同内容 → 新 doc（一个 doc_id 对应一个内容版本）。
- **sources 结构**（来自检索层，非回答文本解析）：
  - 本地：`{type: "local", doc_id, chunk_id, chunk_index, source, snippet}`（snippet 截断到 500 字 + "..."；chunk 上限 400 字，通常不截断）
  - web：`{type: "web", chunk_id, title, url, snippet, [timestamp]}`
- **默认 LLM**：`config.DEFAULT_MODEL_CHOICE` 在导入时探测（SiliconFlow key → Magick key → localhost:11434 Ollama → 默认 siliconflow）；`QuestionRequest.model_choice` 现在用它作默认值。启动服务前先把 Ollama/云端 key 准备好；也可在 `/api/ask` 显式传 `model_choice`。

## 3. Windows 快速开始（本项目实际跑法）

前置：Python 3.11；**不需要 Docker**。可选 LLM：Ollama 本地（本机实测用 qwen2.5:3b 兜底）或 SiliconFlow/DeepSeek 的 OpenAI 兼容 API。

```powershell
cd D:\dsh-workspace\jianli\projects\Local_Pdf_Chat_RAG
# 本机已经用 uv 装好 .venv；普通机器:
#   py -3.11 -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; python -m pip install -r requirements-dev.txt
.\.venv\Scripts\Activate.ps1
# 1) 准备 .env（已 gitignore；不要提交 key）
#    - LLM：SILICONFLOW_API_KEY / MAGICK_API_KEY（可选，任一）
#    - 或 Ollama: OLLAMA_MODEL_NAME=qwen2.5:3b（并确保 http://127.0.0.1:11434 在跑）
#    - RERANK_METHOD=none
#    - 可选 HF_HOME=<可写缓存目录>（避免写系统 ~/.cache）
# 2) 启动 API（默认端口 17995；文档：http://127.0.0.1:17995/docs）
python api_router.py
# 3) 另一个终端：入库演示语料（或直接用 /docs 页面上传）
#    POST /api/upload  form field: file=@data/demo_docs/01-入职与IT指南.md
# 4) 提问（model_choice 可显式填 ollama / siliconflow / magick）
#    POST /api/ask  {"question":"办公 Wi-Fi 的密码多久轮换一次？","model_choice":"ollama"}
```

> 本机如果用 Ollama：解压 ollama-windows-amd64.zip 到工具目录，启动 `ollama serve` 并拉取 `qwen2.5:3b`；本次沙箱出现了 `ollama pull` 因 198.18.0.20 重定向被拒的坑，用 `tools/ollama_direct_pull.py` 直下 blob 绕过（见 `reports/run-log.md`）。普通网络直接 `ollama pull qwen2.5:3b` 即可。

### API 速查

| 方法/路径 | 请求 | 返回 |
| --- | --- | --- |
| `POST /api/upload` | multipart `file` | `{status, message, doc_id, filename, chunks, deduplicated, file_info}` |
| `GET /api/documents` | — | `{items:[{doc_id, filename, chunk_count, created_at}], total}` |
| `DELETE /api/documents/{doc_id}` | — | `{status:"deleted", doc_id, remaining_documents}`；不存在 404 |
| `POST /api/ask` | `{question, enable_web_search?, model_choice?}` | `{answer, sources:[...], metadata:{...,source_count}}` |
| `GET /api/status` | — | `{status, vector_store_ready, total_chunks, doc_count, embedding_model, default_model_choice, persisted, ...}` |

### 代码入口

- HTTP：[api_router.py](api_router.py)（`lifespan` 调 `kb_service.load()`；`check_status` 读 `doc_count`）。
- 入库/持久化：[core/ingest.py](core/ingest.py)、[core/kb_store.py](core/kb_store.py)。
- 检索：[core/retriever.py](core/retriever.py) 的 `retrieve_once()` / `recursive_retrieval()`。
- 结构化引用：[core/generator.py](core/generator.py) 的 `_build_structured_sources()` / `query_answer_with_sources()`。
- Gradio：[rag_demo.py](rag_demo.py)（同样走 `kb_service`；启动时加载 SQLite；不拿它当 API 依赖）。

## 4. 真实实测结果（2026-12-28，本机）

环境：Windows 10.0.26300；16 逻辑核 / 8 物理核；RAM 27.8 GB（可用 ~11.9 GB）；无 GPU；Python 3.11.18；torch 2.16.0 CPU；`fastapi 0.115.0`；不装 Docker。

- `pytest -q`：**21 passed**（上游 12 + 本地新增 9），`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。
- 首次用 bge 上传：需下载模型 + 加载，438s；模型已缓存后单篇上传（4 篇/14 chunks）约 0.1s/篇；整库重建从 SQLite 起来 <1s。首次 embed 下载时间不应写进「系统性能」。
- 上游 baseline（未改造前）：上传自带样例 PDF 用时 21.9s、7 chunks；无 LLM key 时 `/api/ask` 返回 **HTTP 200** + `{"answer":"错误：未配置 SiliconFlow API Key。","sources":[]}`（这是上游错误语义问题之一，见下）。
- 改造后：4 篇 14 chunks 入库后**重启 API** → status 仍为 `doc_count=4, total_chunks=14`；删除 1 篇 → `doc_count=3,total_chunks=10`；返回 404 当重复删除；重传 → 恢复 4/14。同内容改名重传 `deduplicated:true`，chunk 数不变。
- **真实 LLM 问答（DeepSeek，经上游 MAGICK_* OpenAI 兼容通道，模型 `deepseek-chat`）**：`/api/ask` 200；可回答题「办公 Wi-Fi 的密码多久轮换一次？」答对（「每月 1 日轮换一次」）13.4s，「忘记打卡每月最多补卡几次？」答对（每月 2 次）0.9s；每题 `sources` 5 条结构化 local（`doc_id/chunk_id/source/chunk_index/snippet`，`snippet` 可含完整证据）。3 道库外题（年会奖品 / 股票代码 / 食堂菜单）**全部明确拒答**（1.5s / 1.4s / 1.9s，未编造）。耗时是这一次网络/API 观测，不是性能基准。完整 JSON：`../../reports/evidence/ask_results.json`。**注意：top-1 source 不一定是证据所在 chunk（q02 的证据在 source[1]/source[2] 的可读片段中）；sources 是 top-5 检索上下文，不是重排后的「最佳引用」。**
- 检索评测（[eval/results/retrieval_eval.md](eval/results/retrieval_eval.md)；15 道可回答题，top-5，不调 LLM、无重排）：

| 模式 | α | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| dense | 1.00 | 1.0000 | 0.8167 |
| bm25 | 0.00 | 1.0000 | 1.0000 |
| hybrid | 0.70 | 1.0000 | 0.9556 |

**如实解读**：这是 4 篇自写中文制度文档、15 道题的小样本内部评测；问题措辞与文档词面重叠较多，BM25 top-1 全中，hybrid 在这组题上**没有超过 BM25**（MRR 0.9556 < 1.0），dense 有 5 题首条不是 evidence 所在块。因此不能宣称「hybrid 提升效果」；它说明这种短问题/术语密集语料里词面检索很有竞争力，下一步应做 chunk 消融、改写查询/更多语料、RRF/重排与生成忠实度评测。`Hit@5` 饱和（全部 1.0），在简历里要同时给出 MRR 或只写工程产出。

## 5. 已知限制与没做的事

- **不评生成忠实度**：检索表只测 top-5 召回/排序，不用 LLM-as-judge/RAGAS 评回答质量；3 道库外题已人工用 `/api/ask` 观察 3/3 明确拒答（单次观测，不代表稳定保证）；2 道可回答题人工看答对。`sources` 是 top-5 检索上下文，top-1 不保证是证据块；snippet 已放宽到 500 字以包含完整 chunk（通常 400 字内不截断）。
- **无重排、无 OCR**：`RERANK_METHOD=none`；扫描版 PDF 无法抽文本（继承上游 pdfminer 限制）；表格/版式保真未处理。
- **单进程、单用户**：`threading.RLock` 只在单 uvicorn worker 内有效；无鉴权/多租户；多 worker 需 DB 唯一约束 + 外部锁/队列，向量检索可换 pgvector/Milvus/ES。
- **SQLite 事实源 vs 重建**：当前小语料从 SQLite 全量重建 FAISS+BM25，规模大时耗时/内存上升；没有迁移工具；换 embedding 模型/维度会 fail fast（409），需要清库重灌（`data/kb.sqlite3` 可删；demo 语料可重灌）。
- **错误语义仍未完全处理**：云 API 缺 key 时 `core/generator` 仍可能把错误字符串作为 answer（HTTP 200）；Ollama 连接失败走 `系统错误: ...` 字符串。结构化 sources 已修；建议后续把这类错误映射为 4xx/5xx（面试可主动说「我知道这里还欠一个错误码」）。
- **`data/kb.sqlite3` 不进 git**；`eval/results/` 与 `data/demo_docs/` 是本地产物，提交前按需要决定是否纳入版本管理。
- **上游的 `features/*`**（web_search / conflict_detector / thinking_chain）没删，但这次 demo 不开联网搜索（无 SERPAPI key）；不要把它们当自己工作。

## 6. 更新日志（本地）

- 2026-12-28：从上游 commit `38b39f6` 快照切出工作分支并完成 M1/M2/M3；21 tests passed；DeepSeek 真实问答 2 题答对 + 3 道库外题拒答已实测；修正 reranker none fallback 的 top_k 与 snippet 长度（500 字）。已 commit 并推送到 `YanKaishuai/local-rag-kb-backend` 的 `main` 分支（功能提交 `69a79cc`，随后因 OAuth token 无 `workflow` scope，把上游 CI 配置从 `.github/workflows/ci.yml` 移到 `docs/ci.upstream.yml` 再提交 `fa6a6d4`，所以该仓库当前不启用 GitHub Actions）；仓库随后按用户决定转为 public。`.env` 的 DeepSeek key 只走 `MAGICK_*`（原先误放在 `SERPAPI_KEY`，已移走并清空），`.env` 不在仓库中。
