# KP Personal Assistant

A grounded, streaming AI portfolio assistant built with **Streamlit** and **Google Gemini** (`google-genai`) that answers questions about **Kaung Khant Paing (KP)** using his verified profile (`data.md`) and live-summarized pinned GitHub repositories (`github_repo_links.txt`).

**Live Demo:** https://kp-personal-assistant.streamlit.app/

---

## Architecture

```mermaid
flowchart LR
    U["User / Hiring Manager"] --> UI["Streamlit UI (app.py)"]
    UI -->|"Read profile"| DATA["data.md (KP Profile)"]
    UI -->|"Resolve knowledge base"| CACHE["Persistent Cache (src/cache.py + cached_summaries.json)"]
    CACHE -->|"TTL / ETag check"| GH["GitHub Fetcher (src/github_fetcher.py)"]
    GH -->|"Self-repo fast path"| LOCAL["Local README.md"]
    GH -->|"REST API + raw fallback"| GITHUB["GitHub API / raw.githubusercontent.com"]
    CACHE -->|"Summarise changed READMEs"| LITE["Gemini Flash-Lite (gemini-3.5-flash-lite)"]
    UI -->|"Grounded system prompt + history"| LLM["Gemini Streamer (src/llm.py)"]
    LLM -->|"Primary stream + backoff"| CHAT["Gemini Chat (gemini-4-hydrogen)"]
    LLM -->|"Pre-stream fallback on 429/5xx"| LITE
    CHAT -->|"Streamed cited answer"| UI
    LITE -->|"Fallback streamed answer"| UI
```

---

## Key Engineering Decisions

1. **Full-Context Grounding + Implicit Prefix Caching over Vector RAG**
   - A personal portfolio corpus (`data.md` + 4 summarized repositories) is small enough (~2–4K tokens) to fit cleanly inside Gemini's context window.
   - Placing the static `<knowledge_base>` inside `system_instruction` rather than per-turn vector retrieval eliminates chunking boundary loss and retrieval recall errors while leveraging Gemini's implicit prompt prefix caching.

2. **Persistent TTL + ETag Caching with Failure Isolation**
   - Repository summaries are stored in `cached_summaries.json` (schema v2) with per-entry `fetched_at` timestamps, HTTP `ETag` validators, `content_hash` digests, and atomic writes (`tempfile` + `os.replace`).
   - Transient network/API errors (`404`, timeouts, or summarizer fallback truncations) are **never** persisted as healthy `"ok"` cache entries; if a prior valid summary exists, it is served stale while preserving retry eligibility.
   - The self-repository entry reads local `README.md` directly and invalidates automatically when its SHA-256 digest changes, preventing stale self-descriptions.

3. **Two-Tier Model Routing, Retry Backoff & Pre-Stream Fallback**
   - Lightweight summarization (`gemini-3.5-flash-lite`) compresses verbose GitHub READMEs once per change, keeping interactive chat fast and token-efficient on `gemini-4-hydrogen`.
   - Before yielding tokens to `st.write_stream`, `src/llm.py` retries transient `429`/`500`/`503`/`504` errors with exponential backoff + jitter and cleanly switches to `fallback_chat_model` on first-chunk failure—preventing partial-bubble text interleaving.

4. **Hallucination & Prompt-Injection Guardrails**
   - System instructions enforce XML boundary isolation (`<knowledge_base>`, `<user_question>`, `<readme_content>`), inline provenance citations (`[Source: KP Profile]`, `[Source: <Repo>]`), degraded-source awareness when a repository is unreachable, and explicit refusal when information is absent.
   - Client-side request cooldowns and session turn limits protect demo API quota.

---

## Project Structure

```text
KP-Personal-Assistant/
├── app.py                          # Thin Streamlit UI entrypoint
├── src/
│   ├── config.py                   # Secrets/env resolution & immutable AppConfig
│   ├── github_fetcher.py           # URL parser, GitHub API (ETag) + raw fallback fetcher
│   ├── cache.py                    # Schema v2 atomic cache, TTL, failure isolation
│   ├── prompts.py                  # Grounded system prompt & summarisation templates
│   └── llm.py                      # Gemini client, history sanitization, retries & fallback
├── tests/                          # Offline pytest unit test suite
├── data.md                         # Verified profile, experience, education & skills
├── github_repo_links.txt           # Pinned repositories included in context
├── cached_summaries.json           # Persistent repository summary cache
├── .streamlit/secrets.toml.example # Secret & model override template
├── requirements.txt                # Runtime dependencies
└── requirements-dev.txt            # Runtime + test dependencies
```

---

## Local Setup

### 1. Clone and create a virtual environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/kKhantPaing/KP-Personal-Assistant.git
cd KP-Personal-Assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux (bash/zsh):**
```bash
git clone https://github.com/kKhantPaing/KP-Personal-Assistant.git
cd KP-Personal-Assistant
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For development and running tests:
```bash
pip install -r requirements-dev.txt
```

### 3. Configure secrets

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set your key:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
# Optional: raises GitHub API rate limits during cache rebuilds
# GITHUB_TOKEN = "your_github_token_here"
```

Environment variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GITHUB_TOKEN`, `CHAT_MODEL`, `FALLBACK_CHAT_MODEL`, `SUMMARISE_MODEL`, `CACHE_TTL_SECONDS`) are also supported.

### 4. Run the app

```bash
streamlit run app.py
```

### 5. Run unit tests

```bash
pytest -v
```
