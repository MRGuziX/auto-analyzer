"""MaaS settings, loaded from one explicit dotenv file and the shell environment."""

import math
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr


class ConfigurationError(ValueError):
    pass


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    url: str
    model: str
    api_key: SecretStr
    timeout: float = 120
    max_tokens: int = 1200
    ragas_max_tokens: int = 2000
    ragas_retries: int = 3
    max_prompt_chars: int = 32000
    ca_file: str | None = None
    enable_thinking: bool | None = None
    stream: bool = True


def completion_url(base: str) -> str:
    try:
        parts = urlsplit(base.strip())
        parts.port
    except ValueError:
        raise ConfigurationError("MAAS_BASE_URL contains an invalid host or port") from None
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username or parts.password or parts.query or parts.fragment):
        raise ConfigurationError("MAAS_BASE_URL must be an HTTP(S) URL without credentials, query, or fragment")
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def load_settings(env_file: Path) -> Settings:
    if env_file.exists() and not env_file.is_file():
        raise ConfigurationError("--env-file must name a dotenv file")
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ)
    return settings_from_values(values)


def settings_from_values(values) -> Settings:
    def get(name, default=""):
        return (values.get(name) or default).strip()

    base = get("MAAS_BASE_URL")
    if not base:
        raise ConfigurationError("Set MAAS_BASE_URL in .env or the shell; see .env.example")
    model = get("ANALYZER_MODEL")
    if not model:
        models = [value.strip() for value in get("AUTORAG_GENERATION_MODELS").split(",") if value.strip()]
        if len(models) != 1:
            raise ConfigurationError("Set one AUTORAG_GENERATION_MODELS value, or choose ANALYZER_MODEL explicitly")
        model = models[0]
    try:
        timeout = float(get("ANALYZER_TIMEOUT_SECONDS", "120"))
        max_tokens = int(get("ANALYZER_MAX_TOKENS", "1200"))
        ragas_max_tokens = int(get("RAGAS_MAX_TOKENS", "2000"))
        ragas_retries = int(get("RAGAS_RETRIES", "3"))
        max_chars = int(get("ANALYZER_MAX_PROMPT_CHARS", "32000"))
        if (not math.isfinite(timeout) or timeout <= 0 or max_tokens <= 0
                or ragas_max_tokens <= 0 or not 0 <= ragas_retries <= 5
                or max_chars < 4000):
            raise ValueError
    except ValueError as exc:
        raise ConfigurationError("Request limits must be positive; prompt budget must be at least 4000 characters") from exc
    thinking = get("ANALYZER_ENABLE_THINKING").lower()
    if thinking not in ("", "true", "false"):
        raise ConfigurationError("ANALYZER_ENABLE_THINKING must be true or false when set")
    stream = get("ANALYZER_STREAM", "true").lower()
    if stream not in ("true", "false"):
        raise ConfigurationError("ANALYZER_STREAM must be true or false")
    return Settings(
        url=completion_url(base), model=model, api_key=SecretStr(get("MAAS_API_KEY")),
        timeout=timeout, max_tokens=max_tokens, ragas_max_tokens=ragas_max_tokens,
        ragas_retries=ragas_retries, max_prompt_chars=max_chars,
        ca_file=get("SSL_CERT_FILE") or None,
        # Qwen3 otherwise uses its server's thinking default, which can delay a short report.
        enable_thinking=(False if model.rsplit("/", 1)[-1].lower().startswith("qwen3") else None)
                        if not thinking else thinking == "true",
        stream=stream == "true",
    )


def load_paths(env_file: Path) -> tuple[Path | None, Path | None]:
    """Load optional artifact/output path defaults without requiring MaaS settings."""
    if env_file.exists() and not env_file.is_file():
        raise ConfigurationError("--env-file must name a dotenv file")
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ)

    def path(name):
        value = (values.get(name) or "").strip()
        return Path(value).expanduser() if value else None

    return path("ANALYZER_ARTIFACTS"), path("ANALYZER_OUTPUT")


def load_comparison_options(env_file: Path) -> tuple[bool, Path | None, Path | None, Path | None]:
    """Load comparison mode and its dedicated input/output path defaults."""
    if env_file.exists() and not env_file.is_file():
        raise ConfigurationError("--env-file must name a dotenv file")
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ)

    def get(name, default=""):
        return (values.get(name) or default).strip()

    mode = get("ANALYZER_COMPARE_RUNS", "false").lower()
    if mode not in ("true", "false"):
        raise ConfigurationError("ANALYZER_COMPARE_RUNS must be true or false when set")

    def path(name):
        value = get(name)
        return Path(value).expanduser() if value else None

    return (
        mode == "true",
        path("ANALYZER_BASELINE_ARTIFACTS"),
        path("ANALYZER_COMPARISON_ARTIFACTS"),
        path("ANALYZER_COMPARISON_OUTPUT"),
    )




def load_analysis_options(env_file: Path) -> tuple[bool, bool, int]:
    """Load facts-only/Ragas mode and Ragas sample limit from dotenv or shell."""
    if env_file.exists() and not env_file.is_file():
        raise ConfigurationError("--env-file must name a dotenv file")
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ)

    def get(name, default=""):
        return (values.get(name) or default).strip()

    def boolean(name, default):
        value = get(name, default).lower()
        if value not in ("true", "false"):
            raise ConfigurationError(f"{name} must be true or false when set")
        return value == "true"

    facts_only = boolean("ANALYZER_FACTS_ONLY", "false")
    ragas = boolean("ANALYZER_RAGAS", "false")
    try:
        ragas_limit = int(get("ANALYZER_RAGAS_LIMIT", "6"))
    except ValueError as exc:
        raise ConfigurationError("ANALYZER_RAGAS_LIMIT must be an integer from 1 to 6") from exc
    if not 1 <= ragas_limit <= 6:
        raise ConfigurationError("ANALYZER_RAGAS_LIMIT must be an integer from 1 to 6")
    return facts_only, ragas, ragas_limit


