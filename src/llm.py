"""Gemini client creation, history formatting, retries, and streaming fallback."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import chain
import logging
import random
import time
from typing import Any

from google import genai
from google.genai import errors, types

from src.prompts import build_summarize_prompt, build_user_question_prompt

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 503, 504})


def create_gemini_client(api_key: str, timeout_ms: int = 30000) -> genai.Client:
    """Create a Gemini API client configured with explicit HTTP timeout."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def build_gemini_history(history: list[dict[str, str]], max_turns: int = 6) -> list[types.Content]:
    """Convert stored chat messages into Gemini Content turns with strict user/model alternation."""
    role_map = {"user": "user", "assistant": "model"}
    max_messages = max_turns * 2 if max_turns > 0 else 0
    recent = history[-max_messages:] if max_messages > 0 else history

    contents: list[types.Content] = []
    for message in recent:
        role = role_map.get(message.get("role", "user"), "user")
        text = str(message.get("content", "")).strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part(text=text)]))

    while contents and contents[0].role == "model":
        contents.pop(0)

    alternating: list[types.Content] = []
    for item in contents:
        if not alternating or alternating[-1].role != item.role:
            alternating.append(item)
        else:
            alternating[-1].parts.extend(item.parts)

    # Ensure appending the new user turn never creates two trailing user turns.
    while alternating and alternating[-1].role == "user":
        alternating.pop()

    return alternating


def _is_retryable_api_error(exc: errors.APIError) -> bool:
    return getattr(exc, "code", None) in RETRYABLE_STATUS_CODES


def _backoff_sleep(
    attempt: int,
    base_delay: float,
    sleep_fn: Callable[[float], None],
) -> None:
    jitter = random.uniform(0.0, 0.35 * base_delay)
    sleep_fn(base_delay * (2**attempt) + jitter)


def summarize_readme(
    client: Any,
    text: str,
    *,
    model: str,
    target_words: int = 250,
    max_retries: int = 2,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, bool]:
    """Summarise README text with retries; returns (summary, succeeded)."""
    prompt = build_summarize_prompt(text, target_words=target_words)
    config = types.GenerateContentConfig(
        max_output_tokens=500,
        temperature=0.1,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            cleaned = (response.text or "").strip()
            if cleaned:
                return cleaned, True
            logger.warning("Empty summary returned by %s", model)
            break
        except errors.APIError as exc:
            if _is_retryable_api_error(exc) and attempt < max_retries:
                logger.warning(
                    "Retryable Gemini API error (%s) during summarisation on %s (attempt %d/%d)",
                    exc.code,
                    model,
                    attempt + 1,
                    max_retries + 1,
                )
                _backoff_sleep(attempt, base_delay, sleep_fn)
                continue
            logger.error("Gemini summarisation API error (%s): %s", exc.code, exc)
            break
        except Exception as exc:
            logger.error("Unexpected summarisation error on %s: %s", model, exc)
            break

    return text[:800].strip(), False


def _open_and_peek_stream(
    client: Any,
    *,
    model_name: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    max_retries: int,
    base_delay: float,
    sleep_fn: Callable[[float], None],
) -> Iterator[str]:
    """Open a Gemini stream and peek the first text chunk so pre-stream failures switch cleanly."""
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            raw_stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=config,
            )
            text_iter = (chunk.text for chunk in raw_stream if getattr(chunk, "text", None))
            first_chunk = next(text_iter, None)
            if first_chunk is None:
                return iter(())
            return chain([first_chunk], text_iter)
        except errors.APIError as exc:
            last_exc = exc
            if _is_retryable_api_error(exc) and attempt < max_retries:
                logger.warning(
                    "Retryable Gemini error (%s) on %s (attempt %d/%d); backing off",
                    exc.code,
                    model_name,
                    attempt + 1,
                    max_retries + 1,
                )
                _backoff_sleep(attempt, base_delay, sleep_fn)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def stream_chat_response(
    client: Any,
    *,
    primary_model: str,
    fallback_model: str,
    system_instruction: str,
    history: list[dict[str, str]],
    user_prompt: str,
    max_history_turns: int = 6,
    max_retries: int = 2,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Iterator[str], str, bool]:
    """Stream grounded chat text with retry + clean pre-stream fallback on 429/5xx."""
    contents = [
        *build_gemini_history(history, max_turns=max_history_turns),
        types.Content(
            role="user",
            parts=[types.Part(text=build_user_question_prompt(user_prompt))],
        ),
    ]
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        max_output_tokens=2048,
        temperature=0.1,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    try:
        stream_iter = _open_and_peek_stream(
            client,
            model_name=primary_model,
            contents=contents,
            config=config,
            max_retries=max_retries,
            base_delay=base_delay,
            sleep_fn=sleep_fn,
        )
        return stream_iter, primary_model, False
    except errors.APIError as exc:
        if not _is_retryable_api_error(exc) or not fallback_model or fallback_model == primary_model:
            raise
        logger.warning(
            "Primary model %s failed with HTTP %s; switching to fallback %s",
            primary_model,
            exc.code,
            fallback_model,
        )
        stream_iter = _open_and_peek_stream(
            client,
            model_name=fallback_model,
            contents=contents,
            config=config,
            max_retries=max_retries,
            base_delay=base_delay,
            sleep_fn=sleep_fn,
        )
        return stream_iter, fallback_model, True
