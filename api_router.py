"""
REST API 模块（使用FastAPI实现）

本地改造版：文档入库直接走 core.ingest.KnowledgeBaseService（不再 import Gradio 入口），
支持增量入库、SQLite 持久化、文档列表/删除，以及来自检索阶段的结构化引用。
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from typing import Dict, Any, List, Optional
import logging
import asyncio
from contextlib import asynccontextmanager
from version import __version__

# 从重构后的模块导入
from config import SILICONFLOW_API_KEY, MAGICK_API_KEY, DEFAULT_MODEL_CHOICE, is_configured_api_key
from core.generator import query_answer_with_sources
from core.ingest import IngestError, KBConfigMismatchError, kb_service
from core.embeddings import EMBED_MODEL_NAME
from core.vector_store import vector_store
from features.web_search import check_serpapi_key
from utils.network import is_port_available

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("rag-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时从 SQLite 恢复知识库并重建 FAISS / BM25
    kb_service.load()
    logger.info(
        "API 服务启动: documents=%d chunks=%d embedding_model=%s",
        kb_service.count_documents(), vector_store.total_chunks, EMBED_MODEL_NAME,
    )
    yield
    logger.info("API 服务已关闭")


app = FastAPI(
    title="本地RAG API服务",
    description="提供基于本地大模型、云端模型服务和SERPAPI的文档问答API接口",
    version=__version__,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    enable_web_search: bool = False
    model_choice: str = DEFAULT_MODEL_CHOICE


class AnswerResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class FileProcessResult(BaseModel):
    status: str
    message: str
    doc_id: Optional[str] = None
    filename: Optional[str] = None
    chunks: Optional[int] = None
    deduplicated: bool = False
    file_info: Optional[Dict[str, Any]] = None


@app.post("/api/upload", response_model=FileProcessResult)
async def upload_file(file: UploadFile = File(...)):
    """处理文档并写入持久化知识库（同内容重复上传幂等跳过）。"""
    filename = os.path.basename((file.filename or "upload").replace("\\", "/"))
    try:
        content = await file.read()
        result = await asyncio.to_thread(kb_service.ingest_bytes, content, filename)
    except IngestError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except KBConfigMismatchError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error("文件处理失败: %s", e)
        raise HTTPException(status_code=500, detail=f"文档处理失败: {e}") from e

    if result.deduplicated:
        message = f"{result.filename} 已存在相同内容文档，跳过重复入库（doc_id={result.doc_id}）"
    else:
        message = f"✅ {result.filename}: 成功入库 {result.chunk_count} 个文本块"
    return FileProcessResult(
        status="success",
        message=message,
        doc_id=result.doc_id,
        filename=result.filename,
        chunks=result.chunk_count,
        deduplicated=result.deduplicated,
        file_info={"filename": result.filename, "chunks": result.chunk_count},
    )


@app.get("/api/documents")
async def list_documents():
    """列出当前知识库中的文档。"""
    docs = kb_service.list_documents()
    items = [
        {
            "doc_id": d["doc_id"],
            "filename": d["filename"],
            "chunk_count": d["chunk_count"],
            "created_at": d["created_at"],
        }
        for d in docs
    ]
    return {"items": items, "total": len(items)}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """按 doc_id 删除文档并重建内存索引。"""
    try:
        deleted = await asyncio.to_thread(kb_service.delete_document, doc_id)
    except KBConfigMismatchError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:
        logger.error("删除文档失败: %s", e)
        raise HTTPException(status_code=500, detail=f"删除文档失败: {e}") from e
    if not deleted:
        raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
    return {
        "status": "deleted",
        "doc_id": doc_id,
        "remaining_documents": kb_service.count_documents(),
    }


@app.post("/api/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    """问答接口：sources 来自检索阶段，而不是从回答文本正则解析。"""
    if not req.question or not req.question.strip():
        raise HTTPException(400, "问题不能为空")
    try:
        answer, sources = await asyncio.to_thread(
            query_answer_with_sources, req.question, req.enable_web_search, req.model_choice
        )
        return {
            "answer": answer,
            "sources": sources,
            "metadata": {
                "enable_web_search": req.enable_web_search,
                "model": req.model_choice,
                "source_count": len(sources),
            },
        }
    except Exception as e:
        logger.error("问答失败: %s", e)
        raise HTTPException(500, detail=f"问答处理失败: {e}") from e


@app.get("/api/status")
async def check_status():
    return {
        "status": "healthy",
        "siliconflow_configured": is_configured_api_key(SILICONFLOW_API_KEY),
        "magick_configured": is_configured_api_key(MAGICK_API_KEY),
        "serpapi_configured": check_serpapi_key(),
        "vector_store_ready": vector_store.is_ready,
        "total_chunks": vector_store.total_chunks,
        "doc_count": kb_service.count_documents(),
        "embedding_model": EMBED_MODEL_NAME,
        "default_model_choice": DEFAULT_MODEL_CHOICE,
        "persisted": True,
        "version": __version__,
    }


if __name__ == "__main__":
    import uvicorn
    port = next((p for p in [17995, 17996, 17997, 17998, 17999] if is_port_available(p)), 17995)
    logger.info("启动API服务，端口: %s", port)
    uvicorn.run(app, host="0.0.0.0", port=port)
