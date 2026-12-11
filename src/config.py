"""12-factor environment configuration for PulseOps AI."""

from dataclasses import dataclass
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings loaded from environment variables."""

    app_name: str = os.getenv("APP_NAME", "PulseOps AI")
    app_env: str = os.getenv("APP_ENV", "local")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8080"))
    db_path: str = os.getenv("DB_PATH", str(BASE_DIR / "data" / "pulseops.db"))
    sample_incidents_path: str = str(BASE_DIR / "data" / "sample_incidents.json")
    sample_runbooks_path: str = str(BASE_DIR / "data" / "sample_runbooks.json")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "5"))
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "3"))
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
