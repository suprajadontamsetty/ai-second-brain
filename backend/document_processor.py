"""
Document Processor — Multi-format ingestion pipeline
Supports: PDF, TXT, DOCX, Markdown, Web URLs, YouTube transcripts
"""

import re
import io
import asyncio
import hashlib
from typing import List, Dict, Tuple, Optional


# ─── Text Chunker ─────────────────────────────────────────────────────────────

class RecursiveChunker:
    """
    Recursive character text splitter with overlap.
    Tries to split on paragraphs → sentences → words.
    """
    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def split(self, text: str) -> List[str]:
        text = self._clean(text)
        chunks = self._split_recursive(text, self.separators)
        return [c for c in chunks if len(c.strip()) > 50]  # min length filter

    def _clean(self, text: str) -> str:
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        sep = separators[0] if separators else ""
        splits = text.split(sep) if sep else list(text)

        chunks = []
        current = ""

        for part in splits:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                    # Overlap: keep tail of previous chunk
                    overlap_text = current[-self.overlap:] if len(current) > self.overlap else current
                    current = overlap_text + (sep if overlap_text else "") + part
                else:
                    # Part itself too long → recurse with next separator
                    if len(separators) > 1:
                        sub = self._split_recursive(part, separators[1:])
                        chunks.extend(sub[:-1])
                        current = sub[-1] if sub else ""
                    else:
                        chunks.append(part[:self.chunk_size])
                        current = part[self.chunk_size:]

        if current:
            chunks.append(current)

        return chunks


# ─── Document Processor ───────────────────────────────────────────────────────

class DocumentProcessor:
    def __init__(self):
        self.chunker = RecursiveChunker(chunk_size=512, overlap=64)

    # ── File Processing ──────────────────────────────────────────────────────

    def process_file(self, content: bytes, filename: str) -> Tuple[List[str], Dict]:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"
        source_id = hashlib.md5(content).hexdigest()[:8]

        if ext == "pdf":
            text, pages = self._extract_pdf(content)
        elif ext in ("txt", "md"):
            text = content.decode("utf-8", errors="ignore")
            pages = {}
        elif ext == "docx":
            text = self._extract_docx(content)
            pages = {}
        else:
            text = content.decode("utf-8", errors="ignore")
            pages = {}

        chunks = self.chunker.split(text)
        metadata = {
            "title": filename,
            "source": f"file://{filename}",
            "source_type": "file",
            "pages": pages,
            "source_id": source_id,
        }
        return chunks, metadata

    def _extract_pdf(self, content: bytes) -> Tuple[str, Dict]:
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content))
            pages = {}
            texts = []
            for i, page in enumerate(reader.pages):
                t = page.extract_text() or ""
                texts.append(t)
                pages[i] = i + 1
            return "\n\n".join(texts), pages
        except ImportError:
            raise ImportError("Run: pip install pypdf")

    def _extract_docx(self, content: bytes) -> str:
        try:
            import docx
            doc = docx.Document(io.BytesIO(content))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise ImportError("Run: pip install python-docx")

    # ── URL Processing ───────────────────────────────────────────────────────

    async def process_url(self, url: str, source_type: str) -> Tuple[List[str], Dict]:
        if source_type == "youtube" or "youtube.com" in url or "youtu.be" in url:
            return await self._process_youtube(url)
        else:
            return await self._process_webpage(url)

    async def _process_webpage(self, url: str) -> Tuple[List[str], Dict]:
        try:
            import httpx
            from bs4 import BeautifulSoup

            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
                html = resp.text

            soup = BeautifulSoup(html, "html.parser")

            # Remove noise
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
                tag.decompose()

            # Try to find main content
            main = (
                soup.find("article") or
                soup.find("main") or
                soup.find(class_=re.compile(r"content|article|post|body", re.I)) or
                soup.find("body")
            )

            text = main.get_text(separator="\n", strip=True) if main else soup.get_text(separator="\n", strip=True)
            title = soup.title.string.strip() if soup.title else url

            chunks = self.chunker.split(text)
            metadata = {
                "title": title,
                "source": url,
                "source_type": "web",
            }
            return chunks, metadata

        except ImportError:
            raise ImportError("Run: pip install httpx beautifulsoup4")

    async def _process_youtube(self, url: str) -> Tuple[List[str], Dict]:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            import re

            video_id_match = re.search(
                r"(?:v=|youtu\.be/|embed/)([A-Za-z0-9_-]{11})", url
            )
            if not video_id_match:
                raise ValueError("Could not extract YouTube video ID from URL")

            video_id = video_id_match.group(1)

            # Run sync API in thread pool
            loop = asyncio.get_event_loop()
            transcript_list = await loop.run_in_executor(
                None,
                lambda: YouTubeTranscriptApi.get_transcript(video_id)
            )

            # Merge transcript segments into readable text
            full_text = " ".join(entry["text"] for entry in transcript_list)
            full_text = re.sub(r'\[.*?\]', '', full_text)  # Remove [Music] etc.

            title = f"YouTube: {video_id}"
            try:
                import httpx
                async with httpx.AsyncClient(timeout=10) as client:
                    resp = await client.get(
                        f"https://www.youtube.com/oembed?url={url}&format=json"
                    )
                    if resp.status_code == 200:
                        title = resp.json().get("title", title)
            except Exception:
                pass

            chunks = self.chunker.split(full_text)
            metadata = {
                "title": title,
                "source": url,
                "source_type": "youtube",
            }
            return chunks, metadata

        except ImportError:
            raise ImportError("Run: pip install youtube-transcript-api")
