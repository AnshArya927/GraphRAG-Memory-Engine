from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class AddMemoryRequest(BaseModel):
    statement: str = Field(..., description="The factual statement or chat message to remember")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    user_id: Optional[str] = None

class SearchMemoryRequest(BaseModel):
    query: str = Field(..., description="The query to search in memory")
    top_k: int = Field(default=5, ge=1, le=50)
    max_hops: int = Field(default=2, ge=1, le=4)
    user_id: Optional[str] = None

class UpdateMemoryRequest(BaseModel):
    memory_id: str = Field(..., description="ID of the memory fact to update")
    new_statement: str = Field(..., description="Updated statement")
    user_id: Optional[str] = None

class TraverseGraphRequest(BaseModel):
    start_entities: List[str] = Field(..., description="Entity names to start graph traversal from")
    max_depth: int = Field(default=2, ge=1, le=4)
    user_id: Optional[str] = None

class AgentQueryRequest(BaseModel):
    message: str = Field(..., description="User query or instruction for the autonomous agent")
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None

class GenericResponse(BaseModel):
    status: str
    data: Optional[Any] = None
    message: Optional[str] = None
