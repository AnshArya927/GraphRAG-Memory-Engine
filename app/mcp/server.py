import json
from typing import List, Optional
from mcp.server.mcpserver import MCPServer
from app.config import settings
from app.tools.registry import ToolRegistry
from app.database.connection import init_db
from app.core.logging import logger

# Initialize Database schema
init_db()

# Create MCP server instance
mcp_server = MCPServer(settings.APP_NAME)

@mcp_server.tool()
def add_memory(statement: str, confidence: float = 1.0, user_id: str = "default_user") -> str:
    """
    Ingests and stores a factual statement into the GraphRAG memory system.
    Extracts entities, relationships, and facts into the knowledge graph and vector memory.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("add_memory", {"statement": statement, "confidence": confidence})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def search_memory(query: str, top_k: int = 5, user_id: str = "default_user") -> str:
    """
    Performs hybrid GraphRAG search combining vector search and multi-hop graph traversal.
    Returns grounded facts and context with attribution.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("search_memory", {"query": query, "top_k": top_k})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def search_documents(query: str, top_k: int = 3, user_id: str = "default_user") -> str:
    """
    Searches uploaded document chunks for semantic similarity.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("search_documents", {"query": query, "top_k": top_k})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def get_entity(entity_name: str, user_id: str = "default_user") -> str:
    """
    Retrieves canonical entity details and metadata by entity name or alias.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("get_entity", {"entity_name": entity_name})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def get_related_entities(entity_name: str, hops: int = 1, user_id: str = "default_user") -> str:
    """
    Retrieves 1-hop or 2-hop connected neighbors of an entity in the knowledge graph.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("get_related_entities", {"entity_name": entity_name, "hops": hops})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def traverse_graph(start_entities: List[str], max_depth: int = 2, user_id: str = "default_user") -> str:
    """
    Performs bounded multi-hop graph traversal starting from specified entity names.
    Returns discovered paths and supporting facts.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("traverse_graph", {"start_entities": start_entities, "max_depth": max_depth})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def update_memory(memory_id: str, new_statement: str, user_id: str = "default_user") -> str:
    """
    Updates an existing memory statement, archiving old fact state and updating vector index.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("update_memory", {"memory_id": memory_id, "new_statement": new_statement})
    return json.dumps(res, indent=2, ensure_ascii=False)

@mcp_server.tool()
def delete_memory(memory_id: str, user_id: str = "default_user") -> str:
    """
    Soft-deletes a memory fact from active retrieval.
    """
    registry = ToolRegistry(user_id=user_id)
    res = registry.execute("delete_memory", {"memory_id": memory_id})
    return json.dumps(res, indent=2, ensure_ascii=False)

def run_stdio():
    """Runs the MCP server over standard I/O for Claude Desktop, Cursor, and MCP clients."""
    logger.info("Starting GraphRAG MCP Server over stdio...")
    mcp_server.run(transport="stdio")

if __name__ == "__main__":
    run_stdio()
