"""Application configuration and secret/environment resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from typing import Any, Mapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for KP Personal Assistant."""

    api_key: str = field(default="", repr=False)
    github_token: str | None = field(default=None, repr=False)
    chat_model: str = "gemini-4-hydrogen"
    fallback_chat_model: str = "gemini-3.5-flash-lite"
    summarise_model: str = "gemini-3.5-flash-lite"
    cache_ttl_seconds: int = 86400
    request_timeout_ms: int = 30000
    http_timeout_seconds: int = 10
    min_request_interval_seconds: float = 2.0
    max_session_turns: int = 25
    max_history_turns: int = 6
    max_prompt_chars: int = 300
    global_rate_limit_requests: int = 30
    global_rate_limit_window_seconds: int = 60
    self_repo_slug: str = "kKhantPaing/KP-Personal-Assistant"
    user_agent: str = "KP-Personal-Assistant/2.0"


def _get_setting(
    key: str,
    secrets: Mapping[str, Any] | None,
    environ: Mapping[str, str],
) -> str | None:
    """Safely read a setting from Streamlit secrets first, then environment variables."""
    if secrets is not None:
        try:
            if key in secrets:
                val = secrets[key]
                if val is not None:
                    text = str(val).strip()
                    if text:
                        return text
        except Exception as exc:
            # Streamlit raises StreamlitSecretNotFoundError / FileNotFoundError
            # when no secrets.toml exists locally; fall back cleanly to env vars.
            logger.debug("Skipping secrets lookup for %s: %s", key, exc)

    env_val = environ.get(key)
    if env_val is not None:
        text = str(env_val).strip()
        if text:
            return text
    return None


def _parse_positive_int(raw: str | None, default: int, name: str) -> int:
    """Parse a positive integer setting or fall back to default with a warning."""
    if raw is None:
        return default
    try:
        parsed = int(raw)
        if parsed > 0:
            return parsed
        logger.warning("Ignoring non-positive %s=%r; using default %d", name, raw, default)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
    return default


def load_config(
    secrets: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load AppConfig from Streamlit secrets and environment variables."""
    env = os.environ if environ is None else environ

    api_key = (
        _get_setting("GEMINI_API_KEY", secrets, env)
        or _get_setting("GOOGLE_API_KEY", secrets, env)
        or _get_setting("API_KEY", secrets, env)
        or ""
    )
    github_token = _get_setting("GITHUB_TOKEN", secrets, env)

    defaults = AppConfig()
    chat_model = _get_setting("CHAT_MODEL", secrets, env) or defaults.chat_model
    fallback_chat_model = (
        _get_setting("FALLBACK_CHAT_MODEL", secrets, env) or defaults.fallback_chat_model
    )
    summarise_model = (
        _get_setting("SUMMARISE_MODEL", secrets, env) or defaults.summarise_model
    )
    cache_ttl_seconds = _parse_positive_int(
        _get_setting("CACHE_TTL_SECONDS", secrets, env),
        defaults.cache_ttl_seconds,
        "CACHE_TTL_SECONDS",
    )
    global_rate_limit_requests = _parse_positive_int(
        _get_setting("GLOBAL_RATE_LIMIT_REQUESTS", secrets, env),
        defaults.global_rate_limit_requests,
        "GLOBAL_RATE_LIMIT_REQUESTS",
    )
    global_rate_limit_window_seconds = _parse_positive_int(
        _get_setting("GLOBAL_RATE_LIMIT_WINDOW_SECONDS", secrets, env),
        defaults.global_rate_limit_window_seconds,
        "GLOBAL_RATE_LIMIT_WINDOW_SECONDS",
    )

    return AppConfig(
        api_key=api_key,
        github_token=github_token,
        chat_model=chat_model,
        fallback_chat_model=fallback_chat_model,
        summarise_model=summarise_model,
        cache_ttl_seconds=cache_ttl_seconds,
        global_rate_limit_requests=global_rate_limit_requests,
        global_rate_limit_window_seconds=global_rate_limit_window_seconds,
    )
