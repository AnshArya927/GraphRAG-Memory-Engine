from typing import List, Optional
from pydantic import BaseModel, Field

class ExtractedEntity(BaseModel):
    name: str = Field(..., description="Canonical name of the entity, e.g. 'Rahul', 'Google'")
    entity_type: str = Field(..., description="Type of entity: PERSON, ORGANIZATION, CONCEPT, TECHNOLOGY, LOCATION, etc.")
    aliases: List[str] = Field(default_factory=list, description="Alternative names or abbreviations")
    description: Optional[str] = Field(None, description="Brief description or role")

class ExtractedRelationship(BaseModel):
    source: str = Field(..., description="Source entity name")
    target: str = Field(..., description="Target entity name")
    relation_type: str = Field(..., description="Action or relationship, e.g. WORKS_AT, COLLABORATES_WITH, USES")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence score")

class ExtractedFact(BaseModel):
    statement: str = Field(..., description="Independent factual sentence, e.g. 'Rahul works at Google as an ML engineer'")
    subject: Optional[str] = Field(None, description="Subject entity name")
    predicate: Optional[str] = Field(None, description="Predicate/Relation")
    object: Optional[str] = Field(None, description="Object entity name")
    is_current: bool = Field(default=True, description="Whether this represents a current state or historical fact")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

class KnowledgeExtractionResult(BaseModel):
    entities: List[ExtractedEntity] = Field(default_factory=list)
    relationships: List[ExtractedRelationship] = Field(default_factory=list)
    facts: List[ExtractedFact] = Field(default_factory=list)
