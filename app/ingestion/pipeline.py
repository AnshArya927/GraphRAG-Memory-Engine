import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from app.database.connection import get_db_session
from app.database.models import Document, DocumentChunk, Fact, MemorySource, MemoryOperation
from app.graph.engine import KnowledgeGraphEngine
from app.vector_store.faiss_store import FaissVectorStore
from app.llm.factory import get_llm_provider
from app.ingestion.parsers import DocumentParserRegistry, compute_content_hash
from app.core.logging import logger

class IngestionPipeline:
    """
    Ingestion pipeline for unstructured chat texts and documents (PDF, DOCX, TXT, MD).
    Handles deduplication, knowledge extraction, graph synchronization,
    vector indexing, and full provenance tracking.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.graph_engine = KnowledgeGraphEngine(user_id=user_id)
        self.vector_store = FaissVectorStore(user_id=user_id)
        self.llm = get_llm_provider()

    def ingest_chat(self, text: str, source_ref: Optional[str] = None) -> Dict[str, Any]:
        """Ingests chat conversation text, extracting entities, relations, and facts."""
        logger.info(f"Ingesting chat for user {self.user_id}: '{text[:60]}...'")
        extraction = self.llm.extract_knowledge(text)

        with get_db_session() as session:
            self.graph_engine.sync_from_db(session)

            # 1. Process & Resolve Entities
            created_entities = []
            entity_name_to_id = {}
            for e in extraction.entities:
                ent = self.graph_engine.get_or_create_entity(
                    name=e.name,
                    entity_type=e.entity_type,
                    description=e.description,
                    session=session,
                    aliases=e.aliases
                )
                entity_name_to_id[e.name.lower()] = ent.id
                created_entities.append({"id": ent.id, "name": ent.canonical_name, "type": ent.entity_type})

            # 2. Process Relationships
            created_relationships = []
            for r in extraction.relationships:
                src_id = entity_name_to_id.get(r.source.lower())
                tgt_id = entity_name_to_id.get(r.target.lower())
                if src_id and tgt_id and src_id != tgt_id:
                    rel = self.graph_engine.add_relationship(
                        source_id=src_id,
                        target_id=tgt_id,
                        relation_type=r.relation_type,
                        session=session,
                        confidence=r.confidence,
                        source_ref=source_ref or "chat"
                    )
                    created_relationships.append({
                        "id": rel.id,
                        "source": r.source,
                        "target": r.target,
                        "relation": r.relation_type
                    })

            # 3. Process Facts & Vector Indexing
            created_facts = []
            for f in extraction.facts:
                subj_id = entity_name_to_id.get(f.subject.lower()) if f.subject else None
                obj_id = entity_name_to_id.get(f.object.lower()) if f.object else None

                fact = Fact(
                    statement=f.statement,
                    subject_id=subj_id,
                    predicate=f.predicate,
                    object_id=obj_id,
                    is_current=f.is_current,
                    confidence=f.confidence,
                    source_type="chat",
                    source_ref=source_ref or "chat",
                    user_id=self.user_id
                )
                session.add(fact)
                session.flush()

                # Add to vector store
                self.vector_store.add_record(
                    record_id=fact.id,
                    record_type="fact",
                    text=fact.statement,
                    metadata={"source_ref": source_ref or "chat", "is_current": True}
                )
                created_facts.append({"id": fact.id, "statement": fact.statement})

            # Log memory operation
            op = MemoryOperation(
                operation_type="INGEST_CHAT",
                details_json=json.dumps({
                    "entities_count": len(created_entities),
                    "relationships_count": len(created_relationships),
                    "facts_count": len(created_facts)
                }),
                user_id=self.user_id
            )
            session.add(op)

        return {
            "status": "success",
            "entities": created_entities,
            "relationships": created_relationships,
            "facts": created_facts
        }

    def ingest_document(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Ingests file bytes with deduplication, chunking, graph extraction, and vector indexing."""
        content_hash = compute_content_hash(file_bytes)
        ext = Path(filename).suffix.lower()

        with get_db_session() as session:
            # Check deduplication
            existing_doc = session.query(Document).filter(
                Document.user_id == self.user_id,
                Document.content_hash == content_hash
            ).first()
            if existing_doc:
                logger.info(f"Document '{filename}' already ingested (ID: {existing_doc.id}). Skipping re-ingestion.")
                return {
                    "status": "duplicate",
                    "document_id": existing_doc.id,
                    "filename": existing_doc.filename,
                    "chunks_count": len(existing_doc.chunks)
                }

            # Parse based on file type
            if ext == ".pdf":
                chunks_dto = DocumentParserRegistry.parse_pdf(file_bytes)
                file_type = "pdf"
            elif ext == ".docx":
                chunks_dto = DocumentParserRegistry.parse_docx(file_bytes)
                file_type = "docx"
            elif ext in [".txt", ".md", ".markdown"]:
                chunks_dto = DocumentParserRegistry.parse_text(file_bytes)
                file_type = "text"
            else:
                raise ValueError(f"Unsupported file format: {ext}")

            # Save Document record
            doc = Document(
                filename=filename,
                content_hash=content_hash,
                file_type=file_type,
                user_id=self.user_id,
                metadata_json=json.dumps({"size_bytes": len(file_bytes), "chunks_count": len(chunks_dto)})
            )
            session.add(doc)
            session.flush()

            self.graph_engine.sync_from_db(session)

            total_entities = 0
            total_relationships = 0

            # Process chunks
            for dto in chunks_dto:
                chunk = DocumentChunk(
                    document_id=doc.id,
                    chunk_index=dto.chunk_index,
                    content=dto.content,
                    page_number=dto.page_number,
                    token_count=dto.token_count,
                    user_id=self.user_id
                )
                session.add(chunk)
                session.flush()

                # Add chunk to vector store
                self.vector_store.add_record(
                    record_id=chunk.id,
                    record_type="chunk",
                    text=chunk.content,
                    metadata={"document_id": doc.id, "page_number": dto.page_number}
                )

                # Extract knowledge from chunk
                extraction = self.llm.extract_knowledge(dto.content)

                # Map entities
                ent_name_to_id = {}
                for e in extraction.entities:
                    ent = self.graph_engine.get_or_create_entity(
                        name=e.name,
                        entity_type=e.entity_type,
                        description=e.description,
                        session=session,
                        aliases=e.aliases
                    )
                    ent_name_to_id[e.name.lower()] = ent.id
                    total_entities += 1

                # Add relationships
                for r in extraction.relationships:
                    src_id = ent_name_to_id.get(r.source.lower())
                    tgt_id = ent_name_to_id.get(r.target.lower())
                    if src_id and tgt_id and src_id != tgt_id:
                        self.graph_engine.add_relationship(
                            source_id=src_id,
                            target_id=tgt_id,
                            relation_type=r.relation_type,
                            session=session,
                            confidence=r.confidence,
                            source_ref=f"{doc.filename}:p{dto.page_number}"
                        )
                        total_relationships += 1

                # Add facts
                for f in extraction.facts:
                    fact = Fact(
                        statement=f.statement,
                        subject_id=ent_name_to_id.get(f.subject.lower()) if f.subject else None,
                        predicate=f.predicate,
                        object_id=ent_name_to_id.get(f.object.lower()) if f.object else None,
                        is_current=True,
                        confidence=f.confidence,
                        source_type="document",
                        source_ref=f"{doc.filename}:p{dto.page_number}",
                        user_id=self.user_id
                    )
                    session.add(fact)
                    session.flush()

                    # Add memory source linking fact to document chunk
                    ms = MemorySource(
                        fact_id=fact.id,
                        document_chunk_id=chunk.id,
                        source_type="document",
                        confidence=f.confidence
                    )
                    session.add(ms)

                    # Add fact to vector store
                    self.vector_store.add_record(
                        record_id=fact.id,
                        record_type="fact",
                        text=fact.statement,
                        metadata={"document_id": doc.id, "page": dto.page_number}
                    )

            op = MemoryOperation(
                operation_type="INGEST_DOCUMENT",
                details_json=json.dumps({
                    "document_id": doc.id,
                    "filename": filename,
                    "chunks": len(chunks_dto),
                    "entities": total_entities,
                    "relationships": total_relationships
                }),
                user_id=self.user_id
            )
            session.add(op)

            doc_id = doc.id
            doc_filename = doc.filename

        return {
            "status": "success",
            "document_id": doc_id,
            "filename": doc_filename,
            "chunks_count": len(chunks_dto),
            "entities_extracted": total_entities,
            "relationships_extracted": total_relationships
        }
