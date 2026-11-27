import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Text, Integer, Float, Boolean, DateTime, ForeignKey, Index
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

def generate_uuid() -> str:
    return str(uuid.uuid4())

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    username = Column(String(100), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)


class Entity(Base):
    __tablename__ = "entities"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    canonical_name = Column(String(200), nullable=False, index=True)
    entity_type = Column(String(50), nullable=False, index=True)  # PERSON, ORGANIZATION, CONCEPT, TOOL, etc.
    description = Column(Text, nullable=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    aliases = relationship("EntityAlias", back_populates="entity", cascade="all, delete-orphan")
    outgoing_relationships = relationship("Relationship", foreign_keys="Relationship.source_id", back_populates="source_entity", cascade="all, delete-orphan")
    incoming_relationships = relationship("Relationship", foreign_keys="Relationship.target_id", back_populates="target_entity", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_entity_user_name", "user_id", "canonical_name"),
    )


class EntityAlias(Base):
    __tablename__ = "entity_aliases"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    entity_id = Column(String(36), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False, index=True)
    alias = Column(String(200), nullable=False, index=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    entity = relationship("Entity", back_populates="aliases")

    __table_args__ = (
        Index("idx_alias_user_name", "user_id", "alias"),
    )


class Relationship(Base):
    __tablename__ = "relationships"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    source_id = Column(String(36), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False, index=True)
    target_id = Column(String(36), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False, index=True)
    relation_type = Column(String(100), nullable=False, index=True)  # WORKS_AT, COLLABORATES_WITH, USES, DEVELOPED, etc.
    confidence = Column(Float, default=1.0, nullable=False)
    source_ref = Column(String(255), nullable=True)  # document_chunk_id or chat_id
    user_id = Column(String(36), nullable=False, index=True)
    is_active = Column(Boolean, default=True, nullable=False)  # For temporal/contradiction tracking
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    source_entity = relationship("Entity", foreign_keys=[source_id], back_populates="outgoing_relationships")
    target_entity = relationship("Entity", foreign_keys=[target_id], back_populates="incoming_relationships")

    __table_args__ = (
        Index("idx_rel_src_tgt_type", "user_id", "source_id", "target_id", "relation_type"),
    )


class Fact(Base):
    __tablename__ = "facts"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    statement = Column(Text, nullable=False)
    subject_id = Column(String(36), ForeignKey("entities.id", ondelete="SET NULL"), nullable=True, index=True)
    predicate = Column(String(100), nullable=True)
    object_id = Column(String(36), ForeignKey("entities.id", ondelete="SET NULL"), nullable=True, index=True)
    is_current = Column(Boolean, default=True, nullable=False, index=True)
    confidence = Column(Float, default=1.0, nullable=False)
    source_type = Column(String(50), default="chat", nullable=False)  # chat, document, tool
    source_ref = Column(String(255), nullable=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    subject = relationship("Entity", foreign_keys=[subject_id])
    object = relationship("Entity", foreign_keys=[object_id])
    sources = relationship("MemorySource", back_populates="fact", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    filename = Column(String(255), nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)
    file_type = Column(String(20), nullable=False)  # pdf, docx, txt, md
    metadata_json = Column(Text, nullable=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_doc_user_hash", "user_id", "content_hash", unique=True),
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)
    token_count = Column(Integer, nullable=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    document = relationship("Document", back_populates="chunks")


class MemorySource(Base):
    __tablename__ = "memory_sources"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    fact_id = Column(String(36), ForeignKey("facts.id", ondelete="CASCADE"), nullable=False, index=True)
    document_chunk_id = Column(String(36), ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True)
    source_type = Column(String(50), nullable=False)  # chat, pdf, docx, txt, agent
    confidence = Column(Float, default=1.0, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    fact = relationship("Fact", back_populates="sources")


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    user_id = Column(String(36), nullable=False, index=True)
    title = Column(String(255), default="New Conversation", nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    messages = relationship("ConversationMessage", back_populates="conversation", cascade="all, delete-orphan")


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    conversation_id = Column(String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # user, assistant, system, tool
    content = Column(Text, nullable=False)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)

    conversation = relationship("Conversation", back_populates="messages")


class MemoryOperation(Base):
    __tablename__ = "memory_operations"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    operation_type = Column(String(50), nullable=False, index=True)  # ADD, UPDATE, DELETE, MERGE, CONTRADICTION
    entity_id = Column(String(36), nullable=True)
    fact_id = Column(String(36), nullable=True)
    details_json = Column(Text, nullable=True)
    user_id = Column(String(36), nullable=False, index=True)
    created_at = Column(DateTime, default=utc_now, nullable=False)
