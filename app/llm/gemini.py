import json
from typing import List, Dict, Any, Optional
import google.generativeai as genai
from app.config import settings
from app.llm.base import BaseLLMProvider
from app.extraction.schema import KnowledgeExtractionResult
from app.core.logging import logger

EXTRACTION_SYSTEM_PROMPT = """
You are an expert Knowledge Graph Extraction Engine.
Analyze the provided text and extract:
1. Entities: Canonical names, entity types (PERSON, ORGANIZATION, TECHNOLOGY, CONCEPT, LOCATION), and any aliases.
2. Relationships: Directed links (source, target, relation_type in UPPER_SNAKE_CASE like WORKS_AT, COLLABORATES_WITH, USES, PREVIOUSLY_WORKED_AT, DEVELOPED), and confidence score (0.0 to 1.0).
3. Facts: Independent factual sentences representing the information.

Output strictly valid JSON matching this schema:
{
  "entities": [{"name": "string", "entity_type": "string", "aliases": ["string"], "description": "string"}],
  "relationships": [{"source": "string", "target": "string", "relation_type": "string", "confidence": 1.0}],
  "facts": [{"statement": "string", "subject": "string", "predicate": "string", "object": "string", "is_current": true, "confidence": 1.0}]
}
"""

class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini API Provider."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.GEMINI_MODEL
        if self.api_key:
            genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.model_name)

    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        res = self.model.generate_content(prompt)
        return res.text if res else ""

    def extract_knowledge(self, text: str) -> KnowledgeExtractionResult:
        prompt = f"{EXTRACTION_SYSTEM_PROMPT}\n\nTEXT TO EXTRACT:\n{text}\n\nJSON:"
        try:
            res = self.model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            raw = res.text.strip()
            # Clean markdown formatting if present
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.endswith("```"):
                raw = raw[:-3]
            data = json.loads(raw.strip())
            return KnowledgeExtractionResult(**data)
        except Exception as e:
            logger.error(f"Gemini knowledge extraction error: {e}")
            # Fall back to empty result on error
            return KnowledgeExtractionResult()

    def chat_step(
        self,
        messages: List[Dict[str, Any]],
        tools_schema: Optional[List[Dict[str, Any]]] = None,
        system_instruction: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes an agent reasoning step using Gemini function calling or structured prompt.
        """
        # Formulate prompt including system instructions, available tools, and history
        tools_desc = json.dumps(tools_schema or [], indent=2)
        history_desc = json.dumps(messages, indent=2)
        prompt = f"""
{system_instruction or 'You are an autonomous AI Agent with a persistent long-term GraphRAG memory.'}

AVAILABLE TOOLS:
{tools_desc}

CONVERSATION & TOOL HISTORY:
{history_desc}

INSTRUCTIONS:
Decide whether you need to invoke a tool to answer the user or if you can provide the final answer.
Output strictly valid JSON with one of the two formats:
Format 1 (To call a tool):
{{"type": "tool_call", "name": "tool_name", "args": {{"param": "val"}}}}

Format 2 (If you have enough information for final answer):
{{"type": "final_answer", "content": "Your grounded response here"}}
"""
        try:
            res = self.model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            raw = res.text.strip()
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.endswith("```"):
                raw = raw[:-3]
            return json.loads(raw.strip())
        except Exception as e:
            logger.error(f"Gemini chat_step error: {e}")
            return {
                "type": "final_answer",
                "content": "I apologize, but I encountered an issue reasoning about the query."
            }
