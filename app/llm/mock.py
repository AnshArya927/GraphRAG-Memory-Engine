import re
import json
from typing import List, Dict, Any, Optional
from app.llm.base import BaseLLMProvider
from app.extraction.schema import KnowledgeExtractionResult, ExtractedEntity, ExtractedRelationship, ExtractedFact
from app.core.logging import logger

class MockLLMProvider(BaseLLMProvider):
    """
    Intelligent heuristic & pattern-based LLM provider fallback.
    Enables 100% offline testing, deterministic benchmarks, and instant local execution
    without requiring external API keys.
    """

    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        return f"Based on the knowledge base: {prompt[:100]}..."

    def extract_knowledge(self, text: str) -> KnowledgeExtractionResult:
        """Heuristic rule-based extractor for entities, relations, and facts."""
        entities_dict: Dict[str, ExtractedEntity] = {}
        relationships: List[ExtractedRelationship] = []
        facts: List[ExtractedFact] = []

        sentences = [s.strip() for s in re.split(r"[.\n;]+", text) if s.strip()]

        known_types = {
            "google": "ORGANIZATION",
            "microsoft": "ORGANIZATION",
            "meta": "ORGANIZATION",
            "apple": "ORGANIZATION",
            "amazon": "ORGANIZATION",
            "python": "TECHNOLOGY",
            "gemini": "TECHNOLOGY",
            "azure": "TECHNOLOGY",
            "pytorch": "TECHNOLOGY",
            "machine learning": "CONCEPT"
        }

        for sent in sentences:
            subj_val = None
            obj_val = None
            pred_val = None

            # Pattern: X works at Y [as Z]
            m = re.search(r"([A-Z][a-z]+)\s+works\s+at\s+([A-Z][a-z]+)(?:\s+as\s+(?:an?\s+)?([\w\s]+))?", sent, re.IGNORECASE)
            if m:
                subj, obj, role = m.group(1).title(), m.group(2).title(), m.group(3)
                subj_val, obj_val, pred_val = subj, obj, "WORKS_AT"
                entities_dict[subj] = ExtractedEntity(name=subj, entity_type="PERSON", description=f"{role or 'Employee'} at {obj}")
                entities_dict[obj] = ExtractedEntity(name=obj, entity_type=known_types.get(obj.lower(), "ORGANIZATION"))
                relationships.append(ExtractedRelationship(source=subj, target=obj, relation_type="WORKS_AT", confidence=0.95))

            # Pattern: X previously worked at Y
            m = re.search(r"([A-Z][a-z]+)\s+previously\s+worked\s+at\s+([A-Z][a-z]+)", sent, re.IGNORECASE)
            if m:
                subj, obj = m.group(1).title(), m.group(2).title()
                subj_val, obj_val, pred_val = subj, obj, "PREVIOUSLY_WORKED_AT"
                entities_dict[subj] = ExtractedEntity(name=subj, entity_type="PERSON")
                entities_dict[obj] = ExtractedEntity(name=obj, entity_type=known_types.get(obj.lower(), "ORGANIZATION"))
                relationships.append(ExtractedRelationship(source=subj, target=obj, relation_type="PREVIOUSLY_WORKED_AT", confidence=0.95))

            # Pattern: X collaborates with Y / works with Y / develops Z with Y
            m = re.search(r"([A-Z][a-z]+)\s+(?:collaborates\s+with|works\s+with|is\s+developing\s+\w+\s+with)\s+([A-Z][a-z]+)", sent, re.IGNORECASE)
            if m:
                subj, obj = m.group(1).title(), m.group(2).title()
                subj_val, obj_val, pred_val = subj, obj, "COLLABORATES_WITH"
                entities_dict[subj] = ExtractedEntity(name=subj, entity_type="PERSON")
                entities_dict[obj] = ExtractedEntity(name=obj, entity_type="PERSON")
                relationships.append(ExtractedRelationship(source=subj, target=obj, relation_type="COLLABORATES_WITH", confidence=0.95))

            # Pattern: X is developing Y / develops Y
            m = re.search(r"([A-Z][a-z]+)\s+(?:is\s+developing|develops|developed)\s+([A-Z][a-z]+)", sent, re.IGNORECASE)
            if m:
                subj, obj = m.group(1).title(), m.group(2).title()
                subj_val, obj_val, pred_val = subj, obj, "DEVELOPED"
                entities_dict[subj] = ExtractedEntity(name=subj, entity_type="PERSON")
                entities_dict[obj] = ExtractedEntity(name=obj, entity_type=known_types.get(obj.lower(), "TECHNOLOGY"))
                relationships.append(ExtractedRelationship(source=subj, target=obj, relation_type="DEVELOPED", confidence=0.90))

            # Pattern: X uses Y
            m = re.search(r"([A-Z][a-z]+)\s+uses\s+([A-Z][a-z]+)", sent, re.IGNORECASE)
            if m:
                subj, obj = m.group(1).title(), m.group(2).title()
                subj_val, obj_val, pred_val = subj, obj, "USES"
                entities_dict[subj] = ExtractedEntity(name=subj, entity_type="PERSON")
                entities_dict[obj] = ExtractedEntity(name=obj, entity_type=known_types.get(obj.lower(), "TECHNOLOGY"))
                relationships.append(ExtractedRelationship(source=subj, target=obj, relation_type="USES", confidence=0.95))

            # Fallback capitalized words extraction
            capitalized = re.findall(r"\b[A-Z][a-z]{2,}\b", sent)
            for word in capitalized:
                if word not in entities_dict and word.lower() not in {"the", "and", "works", "with", "from"}:
                    ent_type = known_types.get(word.lower(), "CONCEPT")
                    entities_dict[word] = ExtractedEntity(name=word, entity_type=ent_type)

            facts.append(ExtractedFact(statement=sent, subject=subj_val, predicate=pred_val, object=obj_val))

        return KnowledgeExtractionResult(
            entities=list(entities_dict.values()),
            relationships=relationships,
            facts=facts
        )

    def chat_step(
        self,
        messages: List[Dict[str, Any]],
        tools_schema: Optional[List[Dict[str, Any]]] = None,
        system_instruction: Optional[str] = None
    ) -> Dict[str, Any]:
        """Simulates intelligent agent reasoning and tool selection."""
        # Find last user query and tool results
        user_query = ""
        tool_results = []
        for m in messages:
            if m["role"] == "user":
                user_query = m["content"]
            elif m["role"] == "tool":
                tool_results.append(m.get("content", ""))

        # If we have tool results, synthesize grounded answer
        if tool_results:
            combined_evidence = " ".join([str(tr) for tr in tool_results])
            return {
                "type": "final_answer",
                "content": f"Based on the retrieved memory:\n{combined_evidence}"
            }

        # Otherwise, dynamically select appropriate retrieval tool based on user query
        query_lower = user_query.lower()
        if "collaborator" in query_lower or "where" in query_lower or "who" in query_lower or "which" in query_lower:
            # Extract potential entity name
            entities = re.findall(r"\b[A-Z][a-z]+\b", user_query)
            query_entity = entities[0] if entities else "Rahul"
            return {
                "type": "tool_call",
                "name": "search_memory",
                "args": {"query": user_query}
            }

        return {
            "type": "final_answer",
            "content": f"I processed your query: '{user_query}'."
        }
