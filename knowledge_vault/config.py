"""Settings, read from environment variables (or a .env file) with sensible local defaults."""

import os
from dataclasses import dataclass
from pathlib import Path

from .llm import PROVIDERS, ModelConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Minimal .env support so users don't need another package. Existing env vars win."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# Provider-specific key variables people already have set, checked after KV_LLM_API_KEY.
_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY",
}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model: ModelConfig
    top_k: int
    min_relevance: float
    demo_mode: bool


def api_key_from_env(provider: str) -> str:
    """The key for this provider only. KV_LLM_API_KEY belongs to KV_LLM_PROVIDER and is never sent anywhere else,
    so switching provider (or typing a custom URL) can't leak one provider's key to another."""
    if provider == os.getenv("KV_LLM_PROVIDER", "ollama").lower() and os.getenv("KV_LLM_API_KEY"):
        return os.environ["KV_LLM_API_KEY"]
    variable = _KEY_ENV.get(provider)
    return os.getenv(variable, "") if variable else ""


def load_settings() -> Settings:
    provider = os.getenv("KV_LLM_PROVIDER", "ollama").lower()
    spec = PROVIDERS.get(provider, PROVIDERS["custom"])

    return Settings(
        data_dir=Path(os.getenv("KV_DATA_DIR", PROJECT_ROOT / "data")).expanduser().resolve(),
        model=ModelConfig(
            provider=provider,
            model=os.getenv("KV_LLM_MODEL", spec.default_model),
            base_url=os.getenv("KV_LLM_BASE_URL", ""),
            api_key=api_key_from_env(provider),
        ),
        top_k=int(os.getenv("KV_TOP_K", "5")),
        min_relevance=float(os.getenv("KV_MIN_RELEVANCE", "0.30")),
        demo_mode=os.getenv("KV_DEMO_MODE", "").lower() in {"1", "true", "yes"},
    )
