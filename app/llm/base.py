from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from app.extraction.schema import KnowledgeExtractionResult

class BaseLLMProvider(ABC):
    """Abstract Base Class for LLM Providers."""

    @abstractmethod
    def generate(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Generates plain text response given a prompt."""
        pass

    @abstractmethod
    def extract_knowledge(self, text: str) -> KnowledgeExtractionResult:
        """Extracts structured entities, relationships, and facts from unstructured text."""
        pass

    @abstractmethod
    def chat_step(
        self,
        messages: List[Dict[str, Any]],
        tools_schema: Optional[List[Dict[str, Any]]] = None,
        system_instruction: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes one step in the agent loop.
        Returns either:
        {"type": "tool_call", "name": "tool_name", "args": {...}}
        or
        {"type": "final_answer", "content": "..."}
        """
        pass
