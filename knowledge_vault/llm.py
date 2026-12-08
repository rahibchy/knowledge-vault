"""Pluggable language models.

Any provider in PROVIDERS works, and so does any other OpenAI-compatible endpoint ("custom").
Claude goes through Anthropic's own SDK; everything else through the OpenAI-compatible chat API,
which Ollama, LM Studio, OpenAI, Gemini, Groq and OpenRouter all speak.
"""

from collections.abc import Iterator
from dataclasses import dataclass

SYSTEM_PROMPT = "You are a careful assistant that answers strictly from the provided passages and cites them."
LOCAL_MAX_TOKENS = 400  # answers are 1 to 3 sentences, summaries up to 6 bullet points
SOLVE_MAX_TOKENS = 700  # working through one test question, step by step
KEEP_ALIVE = "30m"


@dataclass(frozen=True)
class Provider:
    label: str
    kind: str                # "openai" (OpenAI-compatible chat API) or "anthropic"
    base_url: str
    default_model: str       # a starting suggestion; the app lists the provider's live models
    needs_key: bool
    local: bool = False
    key_url: str = ""


PROVIDERS: dict[str, Provider] = {
    "ollama": Provider("Ollama (local)", "openai", "http://localhost:11434/v1", "gemma3:4b", False, local=True),
    "lmstudio": Provider("LM Studio (local)", "openai", "http://localhost:1234/v1", "", False, local=True),
    "anthropic": Provider("Anthropic (Claude)", "anthropic", "https://api.anthropic.com", "claude-opus-5-5", True,
                          key_url="https://console.anthropic.com"),
    "openai": Provider("OpenAI", "openai", "https://api.openai.com/v1", "gpt-4.1-mini", True,
                       key_url="https://platform.openai.com/api-keys"),
    "gemini": Provider("Google Gemini", "openai", "https://generativelanguage.googleapis.com/v1beta/openai",
                       "gemini-2.5-flash", True, key_url="https://aistudio.google.com/apikey"),
    "groq": Provider("Groq", "openai", "https://api.groq.com/openai/v1", "llama-3.1-8b-instant", True,
                     key_url="https://console.groq.com/keys"),
    "openrouter": Provider("OpenRouter", "openai", "https://openrouter.ai/api/v1", "meta-llama/llama-3.1-8b-instruct",
                           True, key_url="https://openrouter.ai/keys"),
    "custom": Provider("Other OpenAI-compatible API", "openai", "", "", False),
}

# Claude models that support Anthropic's server-side fallback when a request is declined.
_CLAUDE_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


def _probe(url: str, timeout: float = 0.5) -> None:
    """Raise quickly if nothing listens at a local URL. (On Windows a refused connection otherwise waits for the full timeout.)"""
    import socket
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    host = "127.0.0.1" if parts.hostname in (None, "localhost") else parts.hostname
    port = parts.port or (443 if parts.scheme == "https" else 80)
    socket.create_connection((host, port), timeout=timeout).close()


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str
    base_url: str = ""
    api_key: str = ""

    @property
    def spec(self) -> Provider:
        return PROVIDERS.get(self.provider, PROVIDERS["custom"])

    @property
    def url(self) -> str:
        return (self.base_url or self.spec.base_url).rstrip("/")


@dataclass
class Status:
    ready: bool
    message: str


class LLM:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._client = None

    # --- description and health -----------------------------------------------------------------

    @property
    def label(self) -> str:
        return f"{self.config.model or '(no model chosen)'} via {self.config.spec.label}"

    def status(self) -> Status:
        """Is the model usable right now? The message says how to fix it if not."""
        c, spec = self.config, self.config.spec
        if c.provider not in PROVIDERS:
            return Status(False, f"Unknown provider '{c.provider}'. Choose one of: {', '.join(PROVIDERS)}.")
        if not c.url:
            return Status(False, "Enter the base URL of your OpenAI-compatible API.")
        if spec.needs_key and not c.api_key:
            return Status(False, f"{spec.label} needs an API key" + (f" ({spec.key_url})." if spec.key_url else "."))
        if spec.local:
            try:
                models = self.list_models()
            except Exception:
                hint = ("Install it from https://ollama.com and start it" if c.provider == "ollama"
                        else "Start its local server")
                return Status(False, f"{spec.label} is not reachable at {c.url}. {hint}, or pick another provider.")
            if not c.model:
                return Status(False, "Choose a model.")
            if c.model not in models and f"{c.model}:latest" not in models:  # Ollama reads "llama3.2" as "llama3.2:latest"
                fix = f"Run: ollama pull {c.model}" if c.provider == "ollama" else "Load it in LM Studio"
                return Status(False, f"Model '{c.model}' is not installed. {fix}")
            return Status(True, f"Using {self.label}")
        if not c.model:
            return Status(False, "Choose a model.")
        return Status(True, f"Using {self.label}")

    def list_models(self) -> list[str]:
        """Model ids the provider offers (raises if it can't be reached). Fails fast: no retries, short timeout."""
        if self.config.spec.kind == "anthropic":
            return sorted((m.id for m in self._anthropic(quick=True).models.list()), reverse=True)
        if self.config.spec.local:
            _probe(self.config.url)
        return sorted(m.id for m in self._openai(quick=True).models.list())

    # --- clients --------------------------------------------------------------------------------

    def _openai(self, quick: bool = False):
        from openai import OpenAI

        key = self.config.api_key or "not-needed"
        if quick:  # health checks and model lists: answer in seconds, don't retry
            return OpenAI(base_url=self.config.url, api_key=key, timeout=5 if self.config.spec.local else 10, max_retries=0)
        if self._client is None:
            self._client = OpenAI(base_url=self.config.url, api_key=key, timeout=120)
        return self._client

    def _anthropic(self, quick: bool = False):
        import anthropic

        if quick:
            return anthropic.Anthropic(api_key=self.config.api_key, timeout=10, max_retries=0)
        if self._client is None:
            self._client = anthropic.Anthropic(api_key=self.config.api_key, timeout=120)
        return self._client

    # --- generation -----------------------------------------------------------------------------

    def complete(self, prompt: str) -> str:
        return "".join(self.stream(prompt))

    def stream(self, prompt: str, system: str = SYSTEM_PROMPT, max_tokens: int = LOCAL_MAX_TOKENS) -> Iterator[str]:
        if self.config.spec.kind == "anthropic":
            yield from self._stream_claude(prompt, system)
            return
        local = {}
        if self.config.spec.local:
            # Local models answer more accurately and consistently without sampling randomness, and a cap stops a
            # rare runaway answer from holding the CPU for a minute. (Hosted providers keep their defaults: some
            # of their models accept no other temperature.)
            local = {"temperature": 0, "max_tokens": max_tokens}
        if self.config.provider == "ollama":
            # Each request sets how long Ollama keeps the model loaded (5 minutes unless told otherwise).
            # Reloading it costs about 7 seconds on a laptop, so keep it for half an hour of quiet.
            local["extra_body"] = {"keep_alive": KEEP_ALIVE}
        response = self._openai().chat.completions.create(
            model=self.config.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            stream=True,
            **local,
        )
        for event in response:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content

    def _stream_claude(self, prompt: str, system: str = SYSTEM_PROMPT) -> Iterator[str]:
        client = self._anthropic()
        request = dict(
            model=self.config.model,
            max_tokens=64000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if self.config.model in _CLAUDE_FALLBACK_MODELS:
            # If the model declines, Anthropic re-runs the request on its recommended fallback model.
            stream = client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request)
        else:
            stream = client.messages.stream(**request)
        with stream as events:
            yield from events.text_stream
            if events.get_final_message().stop_reason == "refusal":
                yield "\n\n(The model declined to answer this question.)"
