"""Streamlit entrypoint for KP Personal Assistant."""

from __future__ import annotations

import logging
import os
import time

from google.genai import errors
import streamlit as st

from src.cache import ContextBundle, load_all_context
from src.config import AppConfig, load_config
from src.llm import create_gemini_client, stream_chat_response, summarize_readme
from src.prompts import build_system_instruction
from src.rate_limit import SlidingWindowRateLimiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.realpath(__file__))
STARTER_PROMPTS = (
    "Tell me about KP's education",
    "Summarize KP's work experience",
)

# --- 1. Page Configuration ---
st.set_page_config(page_title="KP Personal Assistant", page_icon="🤖")

# --- 2. Configuration & Client Initialization ---
config: AppConfig = load_config(secrets=st.secrets)

if not config.api_key:
    st.error(
        "Missing **GEMINI_API_KEY** (or **GOOGLE_API_KEY**) in Streamlit Secrets or environment.\n\n"
        "Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add:\n"
        "```toml\nGEMINI_API_KEY = \"your_api_key_here\"\n```"
    )
    st.stop()


@st.cache_resource
def get_gemini_client(api_key: str, timeout_ms: int):
    return create_gemini_client(api_key=api_key, timeout_ms=timeout_ms)


client = get_gemini_client(config.api_key, config.request_timeout_ms)


@st.cache_resource
def get_global_rate_limiter(max_requests: int, window_seconds: int) -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=window_seconds)


global_limiter = get_global_rate_limiter(
    config.global_rate_limit_requests,
    config.global_rate_limit_window_seconds,
)


@st.cache_data(ttl=config.cache_ttl_seconds, show_spinner=False)
def get_context_bundle() -> ContextBundle:
    return load_all_context(
        base_dir=BASE_DIR,
        summarizer=lambda raw_text: summarize_readme(
            client,
            raw_text,
            model=config.summarise_model,
        ),
        config=config,
    )


# --- 3. Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_request_ts" not in st.session_state:
    st.session_state.last_request_ts = 0.0
if "session_turns" not in st.session_state:
    st.session_state.session_turns = 0
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- 4. Load Grounded Knowledge Base ---
with st.spinner("Preparing knowledge base…"):
    bundle: ContextBundle = get_context_bundle()

system_instruction = build_system_instruction(
    bundle.context,
    degraded_sources=list(bundle.degraded_repos),
    profile_missing=not bundle.profile_loaded,
)

# --- 5. Main Chat Interface ---
st.title("🤖 KP Personal Assistant")
st.caption(
    "Ask about Kaung Khant Paing's background, engineering experience, MSc CS studies, "
    "and pinned GitHub projects."
)

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(len(STARTER_PROMPTS))
    for idx, starter in enumerate(STARTER_PROMPTS):
        if cols[idx].button(starter, key=f"starter_{idx}", use_container_width=True):
            st.session_state.pending_prompt = starter
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed_prompt = st.chat_input(
    "Ask a question about KP's profile or projects…",
    max_chars=config.max_prompt_chars,
)
prompt = typed_prompt or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if prompt:
    now = time.monotonic()
    if len(prompt) > config.max_prompt_chars:
        st.warning(
            f"Question exceeds the {config.max_prompt_chars}-character limit. "
            "Please shorten your question and try again."
        )
    elif st.session_state.session_turns >= config.max_session_turns:
        st.warning(
            f"Session turn limit ({config.max_session_turns}) reached. "
            "Refresh the page to start a new session."
        )
    elif (now - st.session_state.last_request_ts) < config.min_request_interval_seconds:
        st.warning("Please wait a moment before sending another message.")
    elif not global_limiter.allow():
        st.warning("The assistant is receiving a lot of requests right now. Please wait a moment and try again.")
    else:
        st.session_state.last_request_ts = now
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            with st.chat_message("assistant"):
                stream_iter, _, _ = stream_chat_response(
                    client,
                    primary_model=config.chat_model,
                    fallback_model=config.fallback_chat_model,
                    system_instruction=system_instruction,
                    history=st.session_state.messages,
                    user_prompt=prompt,
                    max_history_turns=config.max_history_turns,
                )
                answer = st.write_stream(stream_iter)

            if isinstance(answer, str) and answer.strip():
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.session_turns += 1
            else:
                st.warning("No response was generated. Please try rephrasing your question.")

        except errors.APIError as exc:
            logger.error("Gemini API error (%s): %s", exc.code, exc)
            if exc.code == 429:
                st.error(
                    "⏳ **Gemini rate limit reached.**\n\n"
                    "Please wait a moment and try again, or shorten your question."
                )
            elif exc.code == 503:
                st.error(
                    "⚠️ **Gemini service is temporarily experiencing high demand.**\n\n"
                    "Please wait a moment and try again."
                )
            elif exc.code in {401, 403}:
                st.error(
                    "🔐 **Gemini API authentication failed.**\n\n"
                    "The assistant is temporarily misconfigured. Please contact the site owner."
                )
            else:
                st.error("⚠️ The assistant encountered a temporary API error. Please try again later.")

        except Exception:
            logger.exception("Unexpected error during chat completion")
            st.error("⚠️ Something went wrong while generating a response. Please try again.")
