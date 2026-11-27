from typing import Optional
from app.config import settings
from app.llm.base import BaseLLMProvider
from app.llm.mock import MockLLMProvider
from app.llm.gemini import GeminiLLMProvider
from app.core.logging import logger

def get_llm_provider(force_mock: bool = False) -> BaseLLMProvider:
    """Returns configured LLM provider or Mock fallback."""
    if force_mock or settings.LLM_PROVIDER == "mock" or not settings.GEMINI_API_KEY:
        if not settings.GEMINI_API_KEY and settings.LLM_PROVIDER == "gemini":
            logger.info("GEMINI_API_KEY not set. Using intelligent MockLLMProvider for offline execution.")
        return MockLLMProvider()

    try:
        return GeminiLLMProvider()
    except Exception as e:
        logger.warning(f"Failed to initialize GeminiLLMProvider: {e}. Falling back to MockLLMProvider.")
        return MockLLMProvider()
