import hashlib
import io
import re
from typing import List, Dict, Any, Tuple
import pymupdf  # PyMuPDF
import docx

class DocumentChunkDTO:
    def __init__(self, content: str, page_number: int, chunk_index: int, token_count: int):
        self.content = content
        self.page_number = page_number
        self.chunk_index = chunk_index
        self.token_count = token_count

def compute_content_hash(data: bytes) -> str:
    """Computes SHA-256 hash of document bytes for deduplication."""
    return hashlib.sha256(data).hexdigest()

def chunk_text(text: str, max_chars: int = 800, overlap: int = 150) -> List[str]:
    """Sliding-window chunking respecting sentence boundaries."""
    sentences = re.split(r"(?<=[.?!])\s+", text)
    chunks = []
    current_chunk = []
    current_len = 0

    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        if current_len + len(s_clean) > max_chars and current_chunk:
            chunks.append(" ".join(current_chunk))
            # Keep overlap sentences
            overlap_chunk = []
            overlap_len = 0
            for prev_s in reversed(current_chunk):
                if overlap_len + len(prev_s) <= overlap:
                    overlap_chunk.insert(0, prev_s)
                    overlap_len += len(prev_s)
                else:
                    break
            current_chunk = overlap_chunk
            current_len = overlap_len

        current_chunk.append(s_clean)
        current_len += len(s_clean)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

class DocumentParserRegistry:
    @staticmethod
    def parse_pdf(file_bytes: bytes) -> List[DocumentChunkDTO]:
        """Extracts text from PDF page by page using PyMuPDF and produces chunk DTOs."""
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        all_chunks = []
        chunk_idx = 0
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            if not text.strip():
                continue
            chunks = chunk_text(text)
            for c in chunks:
                all_chunks.append(DocumentChunkDTO(
                    content=c,
                    page_number=page_num + 1,
                    chunk_index=chunk_idx,
                    token_count=len(c.split())
                ))
                chunk_idx += 1
        doc.close()
        return all_chunks

    @staticmethod
    def parse_docx(file_bytes: bytes) -> List[DocumentChunkDTO]:
        """Extracts text from DOCX paragraphs."""
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = "\n\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
        chunks = chunk_text(full_text)
        return [
            DocumentChunkDTO(
                content=c,
                page_number=1,
                chunk_index=i,
                token_count=len(c.split())
            )
            for i, c in enumerate(chunks)
        ]

    @staticmethod
    def parse_text(file_bytes: bytes) -> List[DocumentChunkDTO]:
        """Extracts text from plain text or Markdown files."""
        text = file_bytes.decode("utf-8", errors="replace")
        chunks = chunk_text(text)
        return [
            DocumentChunkDTO(
                content=c,
                page_number=1,
                chunk_index=i,
                token_count=len(c.split())
            )
            for i, c in enumerate(chunks)
        ]
