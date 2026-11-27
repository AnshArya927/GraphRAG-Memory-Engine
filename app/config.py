from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "GraphRAG Memory Engine"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Directories
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'data' / 'graphrag_memory.db'}"
    VECTOR_INDEX_DIR: Path = BASE_DIR / "data" / "vector_index"

    # Embedding model: all-MiniLM-L6-v2 produces high-speed 384-d normalized embeddings
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # LLM Settings
    LLM_PROVIDER: str = "gemini"  # gemini or mock
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-1.5-flash"

    # Agent Settings
    MAX_TOOL_ITERATIONS: int = 6
    DEFAULT_USER_ID: str = "default_user"

    # Retrieval Defaults
    DEFAULT_TOP_K_VECTOR: int = 5
    DEFAULT_GRAPH_MAX_DEPTH: int = 2
    DEFAULT_RRF_K: int = 60

    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000


settings = Settings()
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.VECTOR_INDEX_DIR.mkdir(parents=True, exist_ok=True)
