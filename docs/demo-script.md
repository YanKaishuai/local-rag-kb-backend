# 2–3 分钟演示脚本（本地后端，Swagger 为主）

> 状态（2026-12-28 晚）：上传/幂等/重启/删除/检索评测/**DeepSeek 真实问答**均已实测；2 道可回答题答对、3 道库外题全部明确拒答。**只剩录屏/截图与脱稿排练**。真实返回见 `../../reports/evidence/ask_results.json`；本文数字以该文件为准。

## 0. 演示前 1 分钟检查

```powershell
cd D:\dsh-workspace\jianli\projects\Local_Pdf_Chat_RAG
# 当前 .env 已配好 DeepSeek（走上游 MAGICK_* OpenAI 兼容通道；SERPAPI_KEY 保持空）
#   MAGICK_API_KEY=sk-...（只在本机 .env，别放进 PPT/录屏画面！）
#   MAGICK_API_URL=https://api.deepseek.com/v1/chat/completions
#   MAGICK_MODEL_NAME=deepseek-chat
.\.venv\Scripts\python.exe api_router.py   # 看到 Uvicorn running on ...:17995
```

- 打开 <http://127.0.0.1:17995/docs>（Swagger UI）。录屏时把 Swagger 的 Authorize/环境变量遮住，不要露 `.env` 或 key。
- 知识库：`data/kb.sqlite3` 保持 4 篇演示文档 / 14 chunks。
- 若 17995 被占，`is_port_available` 会选 17996–17999，以终端日志为准并替换 URL。
- 离线评测另开终端：`.\.venv\Scripts\python.exe eval\run_eval.py`（重建 `data/eval_kb.sqlite3`，不动主 KB）。

## 1. 演示顺序与时间分配（3 分钟）

### 0:00–0:30｜定位与边界（口播）
「这是基于开源 Local PDF Chat RAG 做二次开发的中文 RAG 知识库后端。上游用 FastAPI + FAISS + BM25 把 RAG 链路搭通了，但是每次上传清空全库、索引只在内存、API 依赖 Gradio、引用是正则从回答里抠的。我做了入库服务化+SQLite 持久化+哈希去重、结构化引用，以及 18 题中文检索评测。本地 CPU + DeepSeek API，不依赖 GPU/Docker。」

### 0:30–1:00｜`GET /api/status` + `GET /api/documents`
- Swagger → `GET /api/status` → Try it out。真实关键字段：
  `doc_count:4, total_chunks:14, vector_store_ready:true, embedding_model:"BAAI/bge-small-zh-v1.5", persisted:true, default_model_choice:"magick", magick_configured:true`。
- `GET /api/documents` → 4 条：`doc_0d707fffe450c6f8`（考勤）、`doc_55c7200f5700dc60`（入职 IT）、`doc_75308193cdd35206`（信息安全）、`doc_7a80db604677ec14`（差旅报销）；字段 `doc_id / filename / chunk_count / created_at`。
- 口播：「doc_id 是文件内容 sha256 的前 16 位；同内容再上传是幂等的；重启后索引从 SQLite 重建。」

### 1:00–1:45｜`POST /api/ask`（核心）
- 请求体（Swagger）：
  ```json
  {"question": "办公 Wi-Fi 的密码多久轮换一次？", "enable_web_search": false, "model_choice": "magick"}
  ```
- 真实结果（第 1 次约 11.9s，capture 那次 13.4s；网络波动，别当性能基准）：
  - `answer`：「根据《星舟科技 新员工入职与 IT 指南》，办公 Wi-Fi（`Xingzhou-Staff`）的无线网络密码由 IT 部门**每月 1 日轮换一次**，可在部门群置顶消息或向部门 IT 助理查询。…」
  - `sources`：**5 条** local；每条含 `type, doc_id, chunk_id, chunk_index, source, snippet`。
  - 注意：`sources[0]` 是 `doc_55c7200f5700dc60_2`（账号与密码），**不是证据块**；证据在 `sources[1]` 的 `doc_75308193cdd35206_1` 与 `sources[2]` 的 `doc_55c7200f5700dc60_0`（入职第一天，含 Wi-Fi 轮换，`chunk_index:0`）的 snippet 里。实际返回顺序见 evidence JSON。
  - 口播：「sources 来自检索层 `(chunk_id, metadata)`，不是从回答文本反解析；旧实现是 `re.findall` 从 answer 里抠。sources 是 top-5 召回上下文，不是 rerank 后的『最佳引用』——top-1 不保证是证据块，这是已知限制。」
- 第二题（可选，真实 0.9s）：`{"question":"忘记打卡每月最多可以补卡几次？"}` → 答对「每人每月最多补卡 2 次」，并补充 24h 内申请。
- 库外题（真实，全部明确拒答、未编造）：
  - `{"question":"星舟科技年会抽奖的一等奖奖品是什么？"}` → 1.5s，回答「根据提供的参考内容，我无法回答…参考文档…没有任何一处提及年会抽奖或奖品设置…」；
  - 股票代码问题 1.4s 拒答；食堂菜单问题 1.9s 拒答（详见 ask_results.json）。
  - 口播：「3/3 拒答只是单次观测，不等于稳定安全保证；也没做 LLM judge/RAGAS 生成忠实度评测。」

### 1:45–2:15｜去重 / 删除 / 重启
- `POST /api/upload` 上传 `data/demo_docs/01-入职与IT指南.md` → 真实返回 `deduplicated:true`、同 doc_id、`chunks:4`；status 仍 4/14。
- 新建 `data/demo_docs/05-临时演示.md`（可选，演示时写一小段）上传 → docs=5、chunks 增加；再 `DELETE /api/documents/{doc_id}` → docs 回 4、chunks 回 14；再删同 id → 404。（删除/重传/重启已实测，见 run-log §5.4）
- 重启进程 → `/api/status` 仍 4/14（SQLite 启动重建）。
- 口播：「SQLite 是唯一事实源；FAISS 和 BM25 是启动时从库重建的派生索引；单进程 RLock + 单事务；多 worker 是已知限制。」

### 2:15–2:45｜评测表（真实数字）
打开 `eval/results/retrieval_eval.md` 或口播：

| 模式 | α | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| dense | 1.0 | 1.0000 | 0.8167 |
| bm25 | 0.0 | 1.0000 | 1.0000 |
| hybrid | 0.7 | 1.0000 | 0.9556 |

- 口播：「18 题 = 15 道可回答（带 evidence 片段）+ 3 道库外；只测检索、无重排、top-5。Hit@5 饱和，所以看 MRR：BM25 1.0 > hybrid 0.9556 > dense 0.8167——**这组词面重叠多的小语料上 hybrid 没有超过 BM25**，我如实写；这是内部小样本，不代表生产。下一步 chunk 消融、RRF/重排、更多语料、生成忠实度。」
- 被问「那你的贡献？」：持久化/增量/去重/结构化引用/可复现评测 + 真实发现；以及端到端用 DeepSeek 实测答对 + 拒答。

### 2:45–3:00｜收尾
- 「范围限制：无 OCR、无重排、单进程单用户、只评检索不评生成忠实度、top-1 source 不保证是证据块；上游 Prompt/模型适配不是我写的。下一步：阈值拒答、异步建库、pgvector/Milvus、真 rerank。」

## 2. 可直接复制的 `curl`（可选）

```powershell
# 状态 / 文档列表
curl.exe -s http://127.0.0.1:17995/api/status
curl.exe -s http://127.0.0.1:17995/api/documents

# 提问（把 JSON 写入文件避免 PowerShell 引号转义；文件放临时目录）
'{"question":"办公 Wi-Fi 的密码多久轮换一次？","model_choice":"magick"}' | Set-Content -Encoding UTF8 $env:TEMP\ask.json
curl.exe -s -X POST http://127.0.0.1:17995/api/ask -H "Content-Type: application/json" --data-binary "@$env:TEMP\ask.json"

# 上传（multipart 字段名 file）
curl.exe -s -X POST http://127.0.0.1:17995/api/upload -F "file=@data/demo_docs/01-入职与IT指南.md"
```

> 沙箱环境里 `curl.exe` 的 HTTPS 曾因 Windows 凭据问题失败，但本地 HTTP 到 127.0.0.1 可用；若不行就用 Swagger UI 或 `tools/smoke_api_v2_*.py`（requests，已在 venv 中）。
> 不要录到 `.env`/API key；不要把首次下载 bge 的 437.9s 当系统性能（首次含模型下载+加载；缓存后 4 篇/14 chunks 上传约 0.1s/篇）。

## 3. 录制素材清单（待补：录屏/截图）

1. `/api/status` JSON（含 doc_count、embedding_model、persisted、default_model_choice=magick）。
2. `/api/ask` 响应（answer + sources；高亮 `sources[2]` 的 chunk_0 snippet 含「轮换」/或 `sources[1]`；提醒 top-1 不是证据块）。
3. 一个库外题回答（例如年会奖品）。
4. `eval/results/retrieval_eval.md` 表格。
5. （可选）重启后 status 仍 4/14 + DELETE 404。

本轮实测记录：`../../reports/run-log.md` §5/§5.8；真实 JSON：`../../reports/evidence/ask_results.json`；图片/录屏尚未生成（Gate G3 唯一缺口）。
