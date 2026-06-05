"""
AI Second Brain - Backend API
RAG-powered knowledge assistant with multi-format document ingestion
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import json
import asyncio

from rag_pipeline import RAGPipeline
from document_processor import DocumentProcessor

app = FastAPI(
    title="AI Second Brain API",
    description="RAG-powered personal knowledge assistant",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()
processor = DocumentProcessor()


# ── Models ────────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []
    session_id: Optional[str] = "default"

class URLIngestRequest(BaseModel):
    url: str
    source_type: str = "web"  # "web" | "youtube"


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "documents_indexed": rag.get_document_count()}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """Upload PDF, TXT, DOCX, or MD files"""
    content = await file.read()
    try:
        chunks, metadata = processor.process_file(content, file.filename)
        doc_id = rag.add_documents(chunks, metadata)
        return {
            "success": True,
            "doc_id": doc_id,
            "chunks": len(chunks),
            "filename": file.filename,
            "message": f"Indexed {len(chunks)} chunks from {file.filename}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/url")
async def ingest_url(req: URLIngestRequest):
    """Ingest content from web URL or YouTube video"""
    try:
        chunks, metadata = await processor.process_url(req.url, req.source_type)
        doc_id = rag.add_documents(chunks, metadata)
        return {
            "success": True,
            "doc_id": doc_id,
            "chunks": len(chunks),
            "url": req.url,
            "title": metadata.get("title", req.url),
            "message": f"Indexed {len(chunks)} chunks from {metadata.get('title', req.url)}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming chat with RAG retrieval and source attribution"""
    async def generate():
        try:
            # Retrieve relevant context
            context_docs = rag.retrieve(req.message, k=5)

            if not context_docs:
                # No documents indexed yet
                yield f"data: {json.dumps({'type': 'info', 'content': 'No documents in your knowledge base yet. Upload some files or URLs first!'})}\n\n"
                return

            # Stream sources first
            sources = [
                {
                    "title": doc["metadata"].get("title", "Unknown"),
                    "source": doc["metadata"].get("source", ""),
                    "page": doc["metadata"].get("page"),
                    "score": round(doc["score"], 3)
                }
                for doc in context_docs
            ]
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

            # Build prompt with context
            context_text = "\n\n---\n\n".join([
                f"[Source: {doc['metadata'].get('title', 'Unknown')}]\n{doc['content']}"
                for doc in context_docs
            ])

            history_text = "\n".join([
                f"{msg.role.upper()}: {msg.content}"
                for msg in req.history[-6:]  # Last 3 exchanges
            ])

            # Stream LLM response
            async for token in rag.stream_answer(req.message, context_text, history_text):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/documents")
async def list_documents():
    """List all indexed documents"""
    return {"documents": rag.list_documents()}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document from the knowledge base"""
    success = rag.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"success": True, "message": f"Document {doc_id} removed"}


@app.get("/stats")
async def get_stats():
    """Knowledge base statistics"""
    return rag.get_stats()


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
