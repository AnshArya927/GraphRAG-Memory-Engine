from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, status
from sqlalchemy.orm import Session
from app.config import settings
from app.database.connection import get_db
from app.database.models import Document, DocumentChunk, Entity, Fact, Relationship
from app.graph.engine import KnowledgeGraphEngine
from app.retrieval.hybrid import HybridGraphRAGRetriever
from app.ingestion.pipeline import IngestionPipeline
from app.agent.memory_agent import MemoryAgent
from app.tools.registry import ToolRegistry
from app.api.schemas import (
    AddMemoryRequest, SearchMemoryRequest, UpdateMemoryRequest,
    TraverseGraphRequest, AgentQueryRequest, GenericResponse
)

router = APIRouter()

def resolve_user_id(provided_id: Optional[str]) -> str:
    return provided_id or settings.DEFAULT_USER_ID

# --- Health ---
@router.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "embedding_model": settings.EMBEDDING_MODEL_NAME
    }

# --- Memory Endpoints ---
@router.post("/memory/add", response_model=GenericResponse, tags=["Memory"])
def add_memory(req: AddMemoryRequest):
    user_id = resolve_user_id(req.user_id)
    pipeline = IngestionPipeline(user_id=user_id)
    res = pipeline.ingest_chat(req.statement)
    return GenericResponse(status="success", data=res)

@router.post("/memory/search", response_model=GenericResponse, tags=["Memory"])
def search_memory(req: SearchMemoryRequest):
    user_id = resolve_user_id(req.user_id)
    retriever = HybridGraphRAGRetriever(user_id=user_id)
    res = retriever.retrieve(query=req.query, top_k=req.top_k, max_hops=req.max_hops)
    return GenericResponse(status="success", data=res)

@router.post("/memory/update", response_model=GenericResponse, tags=["Memory"])
def update_memory(req: UpdateMemoryRequest):
    user_id = resolve_user_id(req.user_id)
    tools = ToolRegistry(user_id=user_id)
    res = tools.execute("update_memory", {"memory_id": req.memory_id, "new_statement": req.new_statement})
    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("message"))
    return GenericResponse(status="success", data=res)

@router.delete("/memory/{memory_id}", response_model=GenericResponse, tags=["Memory"])
def delete_memory(memory_id: str, user_id: Optional[str] = None):
    uid = resolve_user_id(user_id)
    tools = ToolRegistry(user_id=uid)
    res = tools.execute("delete_memory", {"memory_id": memory_id})
    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("message"))
    return GenericResponse(status="success", data=res)

# --- Document Endpoints ---
@router.post("/documents/upload", response_model=GenericResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    user_id: Optional[str] = None
):
    uid = resolve_user_id(user_id)
    pipeline = IngestionPipeline(user_id=uid)
    content = await file.read()
    res = pipeline.ingest_document(file_bytes=content, filename=file.filename)
    return GenericResponse(status="success", data=res)

@router.get("/documents", response_model=GenericResponse, tags=["Documents"])
def list_documents(user_id: Optional[str] = None, db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id)
    docs = db.query(Document).filter(Document.user_id == uid).all()
    results = [
        {
            "id": d.id,
            "filename": d.filename,
            "file_type": d.file_type,
            "created_at": d.created_at.isoformat(),
            "chunks_count": len(d.chunks)
        }
        for d in docs
    ]
    return GenericResponse(status="success", data=results)

@router.get("/documents/{document_id}", response_model=GenericResponse, tags=["Documents"])
def get_document(document_id: str, user_id: Optional[str] = None, db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id)
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == uid).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    chunks = [
        {"chunk_index": c.chunk_index, "page_number": c.page_number, "content": c.content}
        for c in doc.chunks
    ]
    return GenericResponse(status="success", data={
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "chunks": chunks
    })

@router.delete("/documents/{document_id}", response_model=GenericResponse, tags=["Documents"])
def delete_document(document_id: str, user_id: Optional[str] = None, db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id)
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == uid).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(doc)
    db.commit()
    return GenericResponse(status="success", message=f"Document {document_id} deleted.")

# --- Knowledge Graph & Entity Endpoints ---
@router.get("/entities/search", response_model=GenericResponse, tags=["Graph"])
def search_entities(name: str = Query(...), user_id: Optional[str] = None, db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id)
    graph_engine = KnowledgeGraphEngine(user_id=uid)
    res = graph_engine.find_entity_by_name(name, db)
    return GenericResponse(status="success", data=res)

@router.get("/entities/{entity_id}", response_model=GenericResponse, tags=["Graph"])
def get_entity_by_id(entity_id: str, user_id: Optional[str] = None, db: Session = Depends(get_db)):
    uid = resolve_user_id(user_id)
    graph_engine = KnowledgeGraphEngine(user_id=uid)
    res = graph_engine.get_entity_by_id(entity_id, db)
    if not res:
        raise HTTPException(status_code=404, detail="Entity not found")
    return GenericResponse(status="success", data=res)

@router.get("/entities/{entity_id}/relationships", response_model=GenericResponse, tags=["Graph"])
def get_entity_relationships(
    entity_id: str,
    hops: int = Query(default=1, ge=1, le=3),
    user_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    uid = resolve_user_id(user_id)
    graph_engine = KnowledgeGraphEngine(user_id=uid)
    graph_engine.sync_from_db(db)
    res = graph_engine.get_neighbors(entity_id, db, hops=hops)
    return GenericResponse(status="success", data=res)

@router.post("/graph/traverse", response_model=GenericResponse, tags=["Graph"])
def traverse_graph(req: TraverseGraphRequest, db: Session = Depends(get_db)):
    uid = resolve_user_id(req.user_id)
    tools = ToolRegistry(user_id=uid)
    res = tools.execute("traverse_graph", {"start_entities": req.start_entities, "max_depth": req.max_depth})
    return GenericResponse(status="success", data=res)

@router.get("/graph/visualize", response_model=GenericResponse, tags=["Graph"])
def visualize_graph(user_id: Optional[str] = None, db: Session = Depends(get_db)):
    """Returns all graph nodes and edges for the UI visualizer."""
    uid = resolve_user_id(user_id)
    entities = db.query(Entity).filter(Entity.user_id == uid).all()
    relationships = db.query(Relationship).filter(
        Relationship.user_id == uid,
        Relationship.is_active == True
    ).all()

    nodes = [
        {
            "id": e.id,
            "label": e.canonical_name,
            "type": e.entity_type,
            "description": e.description or "",
            "aliases": [a.alias for a in e.aliases]
        }
        for e in entities
    ]

    edges = [
        {
            "id": r.id,
            "source": r.source_id,
            "target": r.target_id,
            "label": r.relation_type,
            "confidence": r.confidence
        }
        for r in relationships
    ]

    return GenericResponse(status="success", data={"nodes": nodes, "edges": edges})

# --- Autonomous Agent Query ---
@router.post("/query", response_model=GenericResponse, tags=["Agent"])
def query_agent(req: AgentQueryRequest):
    uid = resolve_user_id(req.user_id)
    agent = MemoryAgent(user_id=uid, conversation_id=req.conversation_id)
    res = agent.chat(req.message)
    return GenericResponse(status="success", data=res)
