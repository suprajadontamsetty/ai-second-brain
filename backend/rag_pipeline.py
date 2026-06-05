"""
RAG Pipeline — Core AI engine
Handles: embeddings → vector storage → retrieval → LLM streaming
"""

import os
import uuid
import json
import asyncio
import numpy as np
from typing import List, Dict, Any, AsyncGenerator, Optional
from datetime import datetime


# ─── Embedding Model ──────────────────────────────────────────────────────────

class EmbeddingModel:
    """
    Uses sentence-transformers for local, free embeddings.
    Swap embed() to use OpenAI/Cohere embeddings for production.
    """
    def __init__(self):
        self._model = None
        self.model_name = "all-MiniLM-L6-v2"  # 384-dim, fast & accurate
        self.dim = 384

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "Run: pip install sentence-transformers"
                )
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        model = self._load()
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embeddings.astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


# ─── Vector Store (FAISS) ─────────────────────────────────────────────────────

class VectorStore:
    """
    In-memory FAISS index with metadata store.
    Swap for Pinecone/Weaviate/Qdrant in production.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.index = None
        self.metadata: List[Dict] = []   # parallel list to FAISS vectors
        self._init_index()

    def _init_index(self):
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.dim)  # Inner product (cosine on normalized vecs)
        except ImportError:
            # Fallback: pure numpy cosine search
            self.index = None
            self._vectors: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)

    def add(self, embeddings: np.ndarray, metadata: List[Dict]):
        if self.index is not None:
            self.index.add(embeddings)
        else:
            self._vectors = np.vstack([self._vectors, embeddings]) if len(self._vectors) else embeddings
        self.metadata.extend(metadata)

    def search(self, query_vec: np.ndarray, k: int = 5) -> List[Dict]:
        if len(self.metadata) == 0:
            return []

        k = min(k, len(self.metadata))

        if self.index is not None:
            scores, indices = self.index.search(query_vec.reshape(1, -1), k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    results.append({**self.metadata[idx], "score": float(score)})
            return results
        else:
            # Numpy fallback
            sims = self._vectors @ query_vec
            top_k = np.argsort(sims)[::-1][:k]
            return [{**self.metadata[i], "score": float(sims[i])} for i in top_k]

    def delete_by_doc_id(self, doc_id: str) -> int:
        before = len(self.metadata)
        keep = [i for i, m in enumerate(self.metadata) if m.get("doc_id") != doc_id]

        if self.index is not None:
            # Rebuild index without deleted vectors
            import faiss
            old_vecs = []
            # Re-extract: FAISS flat index allows reconstruct
            for i in keep:
                vec = np.zeros(self.dim, dtype=np.float32)
                self.index.reconstruct(i, vec)
                old_vecs.append(vec)
            self.index = faiss.IndexFlatIP(self.dim)
            if old_vecs:
                self.index.add(np.array(old_vecs))
        else:
            self._vectors = self._vectors[keep] if len(keep) else np.zeros((0, self.dim), dtype=np.float32)

        self.metadata = [self.metadata[i] for i in keep]
        return before - len(self.metadata)

    def count(self) -> int:
        return len(self.metadata)


# ─── LLM Client ───────────────────────────────────────────────────────────────

class LLMClient:
    """
    Streaming LLM via Anthropic Claude API.
    Swap provider by changing _stream_anthropic → _stream_openai.
    """
    SYSTEM_PROMPT = """You are an intelligent personal knowledge assistant — a "Second Brain".
You have access to the user's personal knowledge base containing documents, notes, and articles they've added.

Rules:
- Answer ONLY from the provided context. If the context doesn't contain the answer, say so clearly.
- Be concise but thorough. Use bullet points when listing multiple items.
- When quoting or citing specific facts, mention the source document.
- If the user asks something outside the knowledge base, gently remind them to upload relevant documents.
- Maintain a helpful, knowledgeable tone — like a brilliant research assistant.

Format responses in Markdown when it improves readability."""

    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.model = "claude-3-5-haiku-20241022"

    async def stream(self, message: str, context: str, history: str) -> AsyncGenerator[str, None]:
        prompt = f"""Here is relevant context from the knowledge base:

{context}

---

Previous conversation:
{history if history else "None"}

---

User question: {message}

Please answer based on the context above."""

        async for token in self._stream_anthropic(prompt):
            yield token

    async def _stream_anthropic(self, prompt: str) -> AsyncGenerator[str, None]:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)

        with client.messages.stream(
            model=self.model,
            max_tokens=1024,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        ) as stream:
            for text in stream.text_stream:
                yield text
                await asyncio.sleep(0)  # Yield control to event loop

    async def _stream_openai(self, prompt: str) -> AsyncGenerator[str, None]:
        """Alternative: swap to OpenAI"""
        import openai
        client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        stream = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            stream=True
        )
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# ─── Main RAG Pipeline ────────────────────────────────────────────────────────

class RAGPipeline:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.store = VectorStore(dim=384)
        self.llm = LLMClient()
        self.documents: Dict[str, Dict] = {}  # doc_id → metadata

    def add_documents(self, chunks: List[str], metadata: Dict) -> str:
        """Embed chunks and add to vector store"""
        doc_id = str(uuid.uuid4())[:8]

        embeddings = self.embedder.embed(chunks)

        chunk_metadata = [
            {
                "doc_id": doc_id,
                "content": chunk,
                "chunk_idx": i,
                "title": metadata.get("title", "Unknown"),
                "source": metadata.get("source", ""),
                "source_type": metadata.get("source_type", "file"),
                "page": metadata.get("pages", {}).get(i),
                "added_at": datetime.now().isoformat(),
            }
            for i, chunk in enumerate(chunks)
        ]

        self.store.add(embeddings, chunk_metadata)

        self.documents[doc_id] = {
            "doc_id": doc_id,
            "title": metadata.get("title", "Unknown"),
            "source": metadata.get("source", ""),
            "source_type": metadata.get("source_type", "file"),
            "chunks": len(chunks),
            "added_at": datetime.now().isoformat(),
        }

        return doc_id

    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """Semantic retrieval with MMR-style deduplication"""
        if self.store.count() == 0:
            return []

        query_vec = self.embedder.embed_one(query)
        results = self.store.search(query_vec, k=k * 2)  # over-fetch for dedup

        # Deduplicate: keep only one chunk per doc unless score is very high
        seen_docs = {}
        deduped = []
        for r in results:
            doc_id = r["doc_id"]
            if doc_id not in seen_docs or r["score"] > 0.85:
                deduped.append(r)
                seen_docs[doc_id] = True
            if len(deduped) >= k:
                break

        return deduped

    async def stream_answer(self, question: str, context: str, history: str) -> AsyncGenerator[str, None]:
        async for token in self.llm.stream(question, context, history):
            yield token

    def list_documents(self) -> List[Dict]:
        return list(self.documents.values())

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        deleted = self.store.delete_by_doc_id(doc_id)
        del self.documents[doc_id]
        return deleted > 0

    def get_document_count(self) -> int:
        return len(self.documents)

    def get_stats(self) -> Dict:
        return {
            "total_documents": len(self.documents),
            "total_chunks": self.store.count(),
            "embedding_model": self.embedder.model_name,
            "llm_model": self.llm.model,
        }
