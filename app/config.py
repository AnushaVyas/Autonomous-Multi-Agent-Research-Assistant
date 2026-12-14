"""Central configuration, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    # --- LLM (Claude) ---
    anthropic_api_key: str | None = None
    planner_model: str = "claude-opus-5-5"
    researcher_model: str = "claude-opus-5-5"
    synthesizer_model: str = "claude-opus-5-5"
    # Effort per role: low keeps the planning / tool-calling hops fast.
    planner_effort: str = "low"
    researcher_effort: str = "low"
    synthesizer_effort: str = "medium"
    # Server-side refusal fallback (beta). Set false on Bedrock/Vertex/Foundry proxies.
    enable_fallbacks: bool = True
    # Offline mode: a scripted fake LLM replaces Claude (for tests / plumbing demos).
    mock_llm: bool = False
    # Seconds each simulated LLM call takes (and total duration of a simulated stream).
    mock_llm_latency: float = 0.05

    # --- Web search (Tavily) ---
    tavily_api_key: str | None = None
    tavily_max_results: int = 5

    # --- Vector store ---
    pinecone_api_key: str | None = None
    # Only for Pinecone Local (docker emulator), e.g. http://localhost:5080. Leave unset for Pinecone cloud.
    pinecone_host: str | None = None
    pinecone_index: str = "research-assistant"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    docs_namespace: str = "docs"
    cache_namespace: str = "semantic-cache"
    local_index_dir: Path = ROOT_DIR / "storage" / "index"

    # --- Embeddings (local, via FastEmbed / ONNX) ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384

    # --- Agent behaviour ---
    max_subquestions: int = 4
    max_tool_turns: int = 3
    kb_top_k: int = 5
    # 1 = plan -> research -> synthesize. >1 lets the reviewer agent request follow-up research.
    max_research_rounds: int = 1

    # --- Semantic cache ---
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.93
    cache_ttl_seconds: int = 24 * 3600

    # --- Server ---
    max_concurrent_runs: int = 64

    @property
    def use_pinecone(self) -> bool:
        return bool(self.pinecone_api_key)

    @property
    def use_tavily(self) -> bool:
        return bool(self.tavily_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
