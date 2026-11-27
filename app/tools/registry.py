import json
from typing import Dict, Any, List, Callable, Optional
from sqlalchemy.orm import Session
from app.database.connection import get_db_session
from app.database.models import Fact, Document, DocumentChunk, Entity, MemoryOperation, ConversationMessage
from app.graph.engine import KnowledgeGraphEngine
from app.vector_store.faiss_store import FaissVectorStore
from app.retrieval.hybrid import HybridGraphRAGRetriever
from app.ingestion.pipeline import IngestionPipeline
from app.core.logging import logger

class ToolDefinition:
    def __init__(self, name: str, description: str, parameters: Dict[str, Any], handler: Callable):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def to_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters
        }

class ToolRegistry:
    """
    Registry of memory and retrieval tools accessible by the autonomous Agent and MCP server.
    Ensures single source of truth for tool execution logic.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.tools: Dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def register(self, tool: ToolDefinition):
        self.tools[tool.name] = tool

    def get_schemas(self) -> List[Dict[str, Any]]:
        return [t.to_schema() for t in self.tools.values()]

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self.tools:
            return {"status": "error", "message": f"Tool '{name}' not found."}
        try:
            logger.info(f"Executing tool '{name}' with args {args} for user {self.user_id}")
            return self.tools[name].handler(**args)
        except Exception as e:
            logger.error(f"Error executing tool '{name}': {e}")
            return {"status": "error", "message": str(e)}

    def _register_default_tools(self):
        # 1. add_memory
        self.register(ToolDefinition(
            name="add_memory",
            description="Adds a new factual memory statement, extracting entities and relationships into the knowledge graph.",
            parameters={
                "type": "object",
                "properties": {
                    "statement": {"type": "string", "description": "The factual statement to remember"},
                    "confidence": {"type": "number", "description": "Confidence score between 0.0 and 1.0", "default": 1.0}
                },
                "required": ["statement"]
            },
            handler=self._tool_add_memory
        ))

        # 2. search_memory
        self.register(ToolDefinition(
            name="search_memory",
            description="Searches memory using hybrid GraphRAG (semantic vector search combined with graph traversal).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query or question"},
                    "top_k": {"type": "integer", "description": "Maximum facts to return", "default": 5}
                },
                "required": ["query"]
            },
            handler=self._tool_search_memory
        ))

        # 3. search_documents
        self.register(ToolDefinition(
            name="search_documents",
            description="Searches raw uploaded document chunks using semantic vector similarity.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query for document chunks"},
                    "top_k": {"type": "integer", "description": "Number of chunks to retrieve", "default": 3}
                },
                "required": ["query"]
            },
            handler=self._tool_search_documents
        ))

        # 4. get_entity
        self.register(ToolDefinition(
            name="get_entity",
            description="Retrieves entity details and metadata by canonical name or alias.",
            parameters={
                "type": "object",
                "properties": {
                    "entity_name": {"type": "string", "description": "Canonical name or alias of the entity"}
                },
                "required": ["entity_name"]
            },
            handler=self._tool_get_entity
        ))

        # 5. get_related_entities
        self.register(ToolDefinition(
            name="get_related_entities",
            description="Retrieves entities directly or multi-hop connected to a specific entity.",
            parameters={
                "type": "object",
                "properties": {
                    "entity_name": {"type": "string", "description": "Name of the entity to inspect"},
                    "hops": {"type": "integer", "description": "Number of hops (1 or 2)", "default": 1}
                },
                "required": ["entity_name"]
            },
            handler=self._tool_get_related_entities
        ))

        # 6. traverse_graph
        self.register(ToolDefinition(
            name="traverse_graph",
            description="Performs multi-hop graph traversal starting from specified entity names.",
            parameters={
                "type": "object",
                "properties": {
                    "start_entities": {"type": "array", "items": {"type": "string"}, "description": "Starting entity names"},
                    "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 2)", "default": 2}
                },
                "required": ["start_entities"]
            },
            handler=self._tool_traverse_graph
        ))

        # 7. update_memory
        self.register(ToolDefinition(
            name="update_memory",
            description="Updates an existing memory fact with new information, preserving history and handling contradictions.",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "The unique ID of the memory fact to update"},
                    "new_statement": {"type": "string", "description": "The revised statement"}
                },
                "required": ["memory_id", "new_statement"]
            },
            handler=self._tool_update_memory
        ))

        # 8. delete_memory
        self.register(ToolDefinition(
            name="delete_memory",
            description="Soft-deletes or removes a memory fact from active retrieval.",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "The ID of the fact to remove"}
                },
                "required": ["memory_id"]
            },
            handler=self._tool_delete_memory
        ))

    # --- Tool Implementations ---

    def _tool_add_memory(self, statement: str, confidence: float = 1.0) -> Dict[str, Any]:
        pipeline = IngestionPipeline(user_id=self.user_id)
        return pipeline.ingest_chat(statement)

    def _tool_search_memory(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        retriever = HybridGraphRAGRetriever(user_id=self.user_id)
        res = retriever.retrieve(query=query, top_k=top_k)
        return {
            "query": res["query"],
            "candidate_entities": res["candidate_entities"],
            "facts": [f["statement"] for f in res["retrieved_facts"]],
            "grounded_context": res["grounded_context"]
        }

    def _tool_search_documents(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        vstore = FaissVectorStore(user_id=self.user_id)
        results = vstore.search(query=query, top_k=top_k, record_type="chunk")
        return {
            "query": query,
            "chunks": [{"text": r["text"], "score": r["score"], "doc_id": r["metadata"].get("document_id")} for r in results]
        }

    def _tool_get_entity(self, entity_name: str) -> Dict[str, Any]:
        graph_engine = KnowledgeGraphEngine(user_id=self.user_id)
        with get_db_session() as session:
            graph_engine.sync_from_db(session)
            res = graph_engine.find_entity_by_name(entity_name, session)
            return res or {"message": f"Entity '{entity_name}' not found."}

    def _tool_get_related_entities(self, entity_name: str, hops: int = 1) -> Dict[str, Any]:
        graph_engine = KnowledgeGraphEngine(user_id=self.user_id)
        with get_db_session() as session:
            graph_engine.sync_from_db(session)
            ent = graph_engine.resolver.resolve(entity_name, None, self.user_id, session)
            if not ent:
                return {"message": f"Entity '{entity_name}' not found."}
            nbrs = graph_engine.get_neighbors(ent.id, session=session, hops=hops)
            return {"entity": ent.canonical_name, "neighbors": nbrs}

    def _tool_traverse_graph(self, start_entities: List[str], max_depth: int = 2) -> Dict[str, Any]:
        graph_engine = KnowledgeGraphEngine(user_id=self.user_id)
        with get_db_session() as session:
            graph_engine.sync_from_db(session)
            start_ids = []
            for name in start_entities:
                ent = graph_engine.resolver.resolve(name, None, self.user_id, session)
                if ent:
                    start_ids.append(ent.id)
            if not start_ids:
                return {"message": "No matching start entities found."}
            return graph_engine.traverse(start_entity_ids=start_ids, session=session, max_depth=max_depth)

    def _tool_update_memory(self, memory_id: str, new_statement: str) -> Dict[str, Any]:
        with get_db_session() as session:
            fact = session.query(Fact).filter(Fact.id == memory_id, Fact.user_id == self.user_id).first()
            if not fact:
                return {"status": "error", "message": f"Memory {memory_id} not found."}
            
            # Archive old statement and update
            old_statement = fact.statement
            fact.statement = new_statement
            session.flush()

            # Update vector store
            vstore = FaissVectorStore(user_id=self.user_id)
            vstore.deactivate_record(memory_id)
            vstore.add_record(memory_id, "fact", new_statement)

            op = MemoryOperation(
                operation_type="UPDATE_FACT",
                fact_id=memory_id,
                details_json=json.dumps({"old": old_statement, "new": new_statement}),
                user_id=self.user_id
            )
            session.add(op)
            return {"status": "success", "memory_id": memory_id, "statement": new_statement}

    def _tool_delete_memory(self, memory_id: str) -> Dict[str, Any]:
        with get_db_session() as session:
            fact = session.query(Fact).filter(Fact.id == memory_id, Fact.user_id == self.user_id).first()
            if not fact:
                return {"status": "error", "message": f"Memory {memory_id} not found."}
            fact.is_current = False
            session.flush()

            vstore = FaissVectorStore(user_id=self.user_id)
            vstore.deactivate_record(memory_id)

            op = MemoryOperation(
                operation_type="DELETE_FACT",
                fact_id=memory_id,
                user_id=self.user_id
            )
            session.add(op)
            return {"status": "success", "deleted_id": memory_id}
