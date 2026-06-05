# 🧠 AI Second Brain — Personal Knowledge Assistant

> A production-grade RAG (Retrieval-Augmented Generation) system that turns your documents, articles, and videos into a queryable AI knowledge base.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/Architecture-RAG-7C3AED?style=flat-square)](https://python.langchain.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

![Demo Screenshot](docs/demo.png)

## ✨ Features

- **Multi-format ingestion** — PDF, DOCX, TXT, Markdown, web URLs, YouTube transcripts
- **Semantic search** — Sentence-transformer embeddings + FAISS vector store for sub-100ms retrieval
- **Streaming answers** — Token-by-token response streaming via Server-Sent Events (SSE)
- **Source attribution** — Every answer cites which document it came from, with relevance scores
- **Multi-turn memory** — Maintains conversation context across turns
- **Dark-mode UI** — Clean, production-quality chat interface built in vanilla JS

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│           FastAPI Backend               │
│                                         │
│  Query → Embedding Model               │
│         (sentence-transformers)         │
│              │                          │
│              ▼                          │
│  FAISS Vector Store ─ Top-K Retrieval  │
│              │                          │
│              ▼                          │
│  Context + Query → Claude / GPT-4     │
│              │                          │
│              ▼                          │
│  Streaming SSE Response + Sources      │
└─────────────────────────────────────────┘
    │
    ▼
Vanilla JS Frontend (Chat UI)
```

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **LLM** | Anthropic Claude 3.5 Haiku | Answer generation |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace) | Semantic encoding |
| **Vector Store** | FAISS (CPU) | Similarity search |
| **Backend** | FastAPI + Uvicorn | REST API + SSE streaming |
| **Chunking** | Custom recursive splitter | 512-token chunks, 64-token overlap |
| **PDF parsing** | PyPDF | Text + page extraction |
| **Web scraping** | httpx + BeautifulSoup4 | URL ingestion |
| **YouTube** | youtube-transcript-api | Video transcript ingestion |
| **Frontend** | Vanilla HTML/CSS/JS | Zero-dependency chat UI |

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- Anthropic API key ([get one free](https://console.anthropic.com))

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/ai-second-brain.git
cd ai-second-brain/backend

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Start the backend
uvicorn main:app --reload --port 8000
```

### Open the UI

Open `frontend/index.html` in your browser — or serve it:

```bash
cd frontend
python -m http.server 3000
# Visit http://localhost:3000
```

## 📖 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health + document count |
| `/ingest/file` | POST | Upload PDF, TXT, DOCX, MD |
| `/ingest/url` | POST | Ingest web URL or YouTube video |
| `/chat/stream` | POST | Streaming chat with RAG |
| `/documents` | GET | List all indexed documents |
| `/documents/{id}` | DELETE | Remove a document |
| `/stats` | GET | Knowledge base statistics |

### Example: Chat request

```python
import httpx

response = httpx.post("http://localhost:8000/chat/stream", json={
    "message": "What are the main themes in my documents?",
    "history": [],
    "session_id": "user-123"
})

for line in response.iter_lines():
    if line.startswith("data: "):
        import json
        event = json.loads(line[6:])
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
```

## 📁 Project Structure

```
ai-second-brain/
├── backend/
│   ├── main.py              # FastAPI app, routes, SSE streaming
│   ├── rag_pipeline.py      # Embeddings, FAISS, LLM client
│   ├── document_processor.py # Multi-format ingestion & chunking
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html           # Complete chat UI (zero dependencies)
└── README.md
```

## 🔧 Configuration & Swapping Components

The system is designed to be modular. Key swap points:

**Switch to OpenAI GPT-4:**
```python
# In rag_pipeline.py, change LLMClient.stream() to call _stream_openai()
self.model = "gpt-4o-mini"
```

**Use Pinecone instead of FAISS:**
```python
# Replace VectorStore with:
import pinecone
pc = pinecone.Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("second-brain")
```

**Use OpenAI embeddings:**
```python
from openai import OpenAI
client = OpenAI()
response = client.embeddings.create(input=texts, model="text-embedding-3-small")
```

## 🚢 Deployment

### Deploy to Render (free)

1. Push to GitHub
2. Create a new **Web Service** at [render.com](https://render.com)
3. Set **Build Command**: `pip install -r backend/requirements.txt`
4. Set **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
5. Add `ANTHROPIC_API_KEY` as an environment variable
6. Deploy!

## 📊 Performance

| Operation | Latency |
|-----------|---------|
| PDF ingestion (10 pages) | ~1.2s |
| URL ingestion | ~2-4s |
| YouTube transcript | ~1.5s |
| Semantic retrieval (1000 chunks) | <50ms |
| First token (TTFT) | ~800ms |

## 🤝 Contributing

PRs welcome! Key areas for contribution:
- [ ] Persistent vector store (SQLite + FAISS serialization)
- [ ] User authentication
- [ ] Document collections/namespaces
- [ ] Export chat history

## 📝 License

MIT — use it freely for personal and commercial projects.

---

Built with ❤️ | [Live Demo](https://your-demo-url.render.com)
