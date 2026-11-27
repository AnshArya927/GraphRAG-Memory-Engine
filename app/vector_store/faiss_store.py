import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import faiss
import numpy as np
from sqlalchemy.orm import Session
from app.config import settings
from app.embeddings.service import embedding_service
from app.database.models import Fact, DocumentChunk
from app.core.logging import logger

class FaissVectorStore:
    """
    FAISS-based persistent vector store with cosine similarity (via IndexFlatIP).
    Maintains per-user index isolation and metadata mapping.
    Can be completely rebuilt from SQLite at any time.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.dim = settings.EMBEDDING_DIM
        self.index_dir = settings.VECTOR_INDEX_DIR
        self.index_file = self.index_dir / f"{user_id}.index"
        self.meta_file = self.index_dir / f"{user_id}_meta.json"

        self.index = faiss.IndexFlatIP(self.dim)
        self.records: List[Dict[str, Any]] = []  # Index position -> Metadata

        self.load()

    def save(self):
        """Persists FAISS index binary and metadata JSON to disk."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
        logger.debug(f"Saved FAISS index for {self.user_id} ({self.index.ntotal} vectors)")

    def load(self):
        """Loads index and metadata from disk if present."""
        if self.index_file.exists() and self.meta_file.exists():
            try:
                self.index = faiss.read_index(str(self.index_file))
                with open(self.meta_file, "r", encoding="utf-8") as f:
                    self.records = json.load(f)
                logger.info(f"Loaded existing vector index for {self.user_id}: {self.index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Failed to load existing index for {self.user_id}: {e}. Reinitializing.")
                self.index = faiss.IndexFlatIP(self.dim)
                self.records = []
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self.records = []

    def add_record(
        self,
        record_id: str,
        record_type: str,  # 'fact' or 'chunk'
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Embeds text and adds it to the FAISS index with metadata."""
        vec = embedding_service.embed_text(text).reshape(1, -1)
        self.index.add(vec)

        meta = {
            "record_id": record_id,
            "record_type": record_type,
            "text": text,
            "user_id": self.user_id,
            "is_active": True,
            **(metadata or {})
        }
        self.records.append(meta)
        self.save()

    def add_records_batch(
        self,
        record_ids: List[str],
        record_type: str,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ):
        """Batch embeds texts and adds to index."""
        if not texts:
            return
        vecs = embedding_service.embed_batch(texts)
        self.index.add(vecs)

        for i, text in enumerate(texts):
            meta = {
                "record_id": record_ids[i],
                "record_type": record_type,
                "text": text,
                "user_id": self.user_id,
                "is_active": True,
                **((metadatas[i] if metadatas else {}))
            }
            self.records.append(meta)
        self.save()

    def search(
        self,
        query: str,
        top_k: int = 5,
        record_type: Optional[str] = None,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Performs semantic similarity search with optional filtering.
        Returns top matches sorted by cosine similarity score.
        """
        if self.index.ntotal == 0 or not self.records:
            return []

        query_vec = embedding_service.embed_text(query).reshape(1, -1)
        # Fetch up to 4x top_k to account for deactivated or filtered records
        fetch_k = min(self.index.ntotal, max(top_k * 4, 10))
        scores, indices = self.index.search(query_vec, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.records):
                continue
            rec = self.records[idx]
            if not rec.get("is_active", True):
                continue
            if record_type and rec.get("record_type") != record_type:
                continue
            if score < min_similarity:
                continue

            results.append({
                "record_id": rec["record_id"],
                "record_type": rec["record_type"],
                "text": rec["text"],
                "score": float(score),
                "metadata": rec
            })
            if len(results) >= top_k:
                break

        return results

    def deactivate_record(self, record_id: str):
        """Soft-deletes a record in metadata (FAISS doesn't support fast single-vector removal in flat index)."""
        modified = False
        for rec in self.records:
            if rec.get("record_id") == record_id and rec.get("is_active", True):
                rec["is_active"] = False
                modified = True
        if modified:
            self.save()

    def rebuild_from_db(self, session: Session):
        """Rebuilds the entire index from SQLite facts and document chunks for this user."""
        logger.info(f"Rebuilding vector index from SQLite for user {self.user_id}...")
        self.index = faiss.IndexFlatIP(self.dim)
        self.records = []

        # 1. Index all current facts
        facts = session.query(Fact).filter(
            Fact.user_id == self.user_id,
            Fact.is_current == True
        ).all()
        if facts:
            fact_ids = [f.id for f in facts]
            fact_texts = [f.statement for f in facts]
            fact_metas = [{"source_type": f.source_type, "source_ref": f.source_ref} for f in facts]
            self.add_records_batch(fact_ids, "fact", fact_texts, fact_metas)

        # 2. Index all document chunks
        chunks = session.query(DocumentChunk).filter(
            DocumentChunk.user_id == self.user_id
        ).all()
        if chunks:
            chunk_ids = [c.id for c in chunks]
            chunk_texts = [c.content for c in chunks]
            chunk_metas = [{"document_id": c.document_id, "page_number": c.page_number} for c in chunks]
            self.add_records_batch(chunk_ids, "chunk", chunk_texts, chunk_metas)

        logger.info(f"Rebuilt index for {self.user_id}: {self.index.ntotal} records.")
