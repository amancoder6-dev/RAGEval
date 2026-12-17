from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    openai_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_location: str = ":memory:"
    qdrant_mode: str = "local"
    trace_dir: str = "logs"
    rag_use_llm: bool = False
    groq_request_interval_seconds: float = 9.0


def get_settings() -> Settings:
    return Settings()
