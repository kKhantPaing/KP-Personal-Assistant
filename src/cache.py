"""Persistent JSON cache with TTL, ETag validation, and failure isolation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
import tempfile
import time
from typing import Any, Callable

from src.config import AppConfig
from src.github_fetcher import FetchResult, RepoEntry, fetch_github_readme, parse_repo_links_file

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ContextBundle:
    """Loaded knowledge-base bundle plus cache/health telemetry."""

    context: str
    status_message: str
    profile_loaded: bool
    loaded_repos: int
    degraded_repos: tuple[tuple[str, str], ...]
    cache_hits: int
    refreshed_count: int
    last_updated_ts: float | None


def compute_file_hash(filepath: str) -> str:
    """Return SHA-256 hex digest of a file, or empty string if missing."""
    if not os.path.exists(filepath):
        return ""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_text_hash(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache_file(cache_path: str) -> dict[str, Any]:
    """Load cache JSON safely and migrate legacy v1 caches into schema v2."""
    empty: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "local_readme_hash": "",
        "repos_list_hash": "",
        "repos": {},
    }
    if not os.path.exists(cache_path):
        return empty

    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except Exception as exc:
        logger.warning("Failed to load cache file %s: %s", cache_path, exc)
        return empty

    if not isinstance(raw, dict):
        return empty

    if raw.get("schema_version") == CACHE_SCHEMA_VERSION and isinstance(raw.get("repos"), dict):
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "local_readme_hash": str(raw.get("local_readme_hash", "")),
            "repos_list_hash": str(raw.get("repos_list_hash", "")),
            "repos": dict(raw.get("repos", {})),
        }

    # Legacy v1 migration: drop permanent "README not found." entries and force TTL revalidation.
    migrated_repos: dict[str, dict[str, Any]] = {}
    legacy_repos = raw.get("repos", {})
    if isinstance(legacy_repos, dict):
        for url, entry in legacy_repos.items():
            if not isinstance(entry, dict):
                continue
            summary = str(entry.get("summary", "")).strip()
            if not summary or summary == "README not found.":
                continue
            migrated_repos[url] = {
                "name": str(entry.get("name", url)),
                "summary": summary,
                "fetched_at": 0.0,
                "etag": None,
                "content_hash": compute_text_hash(summary),
                "status": "ok",
            }

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "local_readme_hash": str(raw.get("readme_hash", "")),
        "repos_list_hash": "",
        "repos": migrated_repos,
    }


def save_cache_file_atomic(cache_path: str, data: dict[str, Any]) -> bool:
    """Persist cache JSON atomically via temp file + os.replace."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    temp_path: str | None = None
    try:
        os.makedirs(parent, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=".cache_", suffix=".tmp", dir=parent)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
        os.replace(temp_path, cache_path)
        return True
    except OSError as exc:
        logger.warning("Failed to persist cache file %s: %s", cache_path, exc)
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        return False


def is_entry_fresh(entry: dict[str, Any] | None, *, now: float, ttl_seconds: int) -> bool:
    """Return True if a cached entry is healthy, non-empty, and within its TTL."""
    if not isinstance(entry, dict):
        return False
    if entry.get("status") != "ok":
        return False
    summary = str(entry.get("summary", "")).strip()
    if not summary or summary == "README not found.":
        return False
    try:
        fetched_at = float(entry.get("fetched_at", 0.0))
    except (TypeError, ValueError):
        return False
    return fetched_at > 0.0 and (now - fetched_at) < ttl_seconds


def _is_self_repo(entry: RepoEntry, self_repo_slug: str) -> bool:
    return f"{entry.owner}/{entry.repo}".lower() == self_repo_slug.lower()


def load_all_context(
    *,
    base_dir: str,
    summarizer: Callable[[str], tuple[str, bool]],
    config: AppConfig,
    force_refresh: bool = False,
    fetcher: Callable[..., FetchResult] = fetch_github_readme,
    now_fn: Callable[[], float] = time.time,
) -> ContextBundle:
    """Load data.md and GitHub README summaries using TTL + ETag persistent caching."""
    now = float(now_fn())
    data_path = os.path.join(base_dir, "data.md")
    readme_path = os.path.join(base_dir, "README.md")
    cache_path = os.path.join(base_dir, "cached_summaries.json")
    github_path = os.path.join(base_dir, "github_repo_links.txt")

    sections: list[str] = []
    profile_loaded = False
    if os.path.exists(data_path):
        try:
            with open(data_path, "r", encoding="utf-8") as handle:
                profile_text = handle.read().strip()
            if profile_text:
                sections.append(f"## KP CORE PROFILE\n{profile_text}")
                profile_loaded = True
        except OSError as exc:
            logger.error("Unable to read profile file %s: %s", data_path, exc)

    local_readme_hash = compute_file_hash(readme_path)
    repos_list_hash = compute_file_hash(github_path)
    cache_data = load_cache_file(cache_path)
    cached_local_readme_hash = cache_data.get("local_readme_hash", "")
    cached_repos: dict[str, dict[str, Any]] = cache_data.get("repos", {})
    self_readme_changed = bool(local_readme_hash) and (local_readme_hash != cached_local_readme_hash)

    entries = parse_repo_links_file(github_path)
    new_repos_cache: dict[str, dict[str, Any]] = {}
    degraded_repos: list[tuple[str, str]] = []
    loaded_repos = 0
    cache_hits = 0
    refreshed_count = 0

    for entry in entries:
        prev = cached_repos.get(entry.url)
        has_valid_prev = (
            isinstance(prev, dict)
            and prev.get("status") == "ok"
            and bool(str(prev.get("summary", "")).strip())
        )
        invalidate_self = _is_self_repo(entry, config.self_repo_slug) and self_readme_changed

        if (
            not force_refresh
            and not invalidate_self
            and is_entry_fresh(prev, now=now, ttl_seconds=config.cache_ttl_seconds)
        ):
            summary = str(prev["summary"]).strip()
            new_repos_cache[entry.url] = dict(prev)
            new_repos_cache[entry.url]["name"] = entry.name
            sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{summary}")
            loaded_repos += 1
            cache_hits += 1
            continue

        etag = None if (force_refresh or invalidate_self) else (prev.get("etag") if prev else None)
        fetch_res = fetcher(
            entry,
            etag=etag,
            github_token=config.github_token,
            local_readme_path=readme_path,
            self_repo_slug=config.self_repo_slug,
            timeout=config.http_timeout_seconds,
            user_agent=config.user_agent,
        )

        if fetch_res.status == "not_modified" and has_valid_prev:
            summary = str(prev["summary"]).strip()
            updated = dict(prev)
            updated["name"] = entry.name
            updated["fetched_at"] = now
            if fetch_res.etag:
                updated["etag"] = fetch_res.etag
            new_repos_cache[entry.url] = updated
            sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{summary}")
            loaded_repos += 1
            refreshed_count += 1
            continue

        if fetch_res.status == "ok" and fetch_res.content.strip():
            content_hash = compute_text_hash(fetch_res.content)
            if (
                not force_refresh
                and not invalidate_self
                and has_valid_prev
                and prev.get("content_hash") == content_hash
            ):
                summary = str(prev["summary"]).strip()
                updated = dict(prev)
                updated["name"] = entry.name
                updated["fetched_at"] = now
                if fetch_res.etag:
                    updated["etag"] = fetch_res.etag
                new_repos_cache[entry.url] = updated
                sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{summary}")
                loaded_repos += 1
                refreshed_count += 1
                continue

            summary_text, ok = summarizer(fetch_res.content)
            if ok and summary_text.strip():
                clean_summary = summary_text.strip()
                new_repos_cache[entry.url] = {
                    "name": entry.name,
                    "summary": clean_summary,
                    "fetched_at": now,
                    "etag": fetch_res.etag,
                    "content_hash": content_hash,
                    "status": "ok",
                }
                sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{clean_summary}")
                loaded_repos += 1
                refreshed_count += 1
                continue

            # Summarizer degraded: keep prior healthy summary in cache if available,
            # otherwise use fallback text for the active session without caching as "ok".
            logger.warning("Summarisation degraded for %s; avoiding permanent cache poisoning", entry.url)
            if has_valid_prev:
                prev_summary = str(prev["summary"]).strip()
                new_repos_cache[entry.url] = dict(prev)
                sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{prev_summary}")
                loaded_repos += 1
            elif summary_text.strip():
                sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{summary_text.strip()}")
                degraded_repos.append((entry.name, entry.url))
            else:
                degraded_repos.append((entry.name, entry.url))
            continue

        # Fetch returned not_found or error: never overwrite a good cache entry with failure text.
        logger.warning(
            "Repository fetch unavailable for %s (%s): %s",
            entry.url,
            fetch_res.status,
            fetch_res.error,
        )
        if has_valid_prev:
            prev_summary = str(prev["summary"]).strip()
            new_repos_cache[entry.url] = dict(prev)
            sections.append(f"[SOURCE: {entry.name} ({entry.url})]\n{prev_summary}")
            loaded_repos += 1
        else:
            degraded_repos.append((entry.name, entry.url))

    cache_to_save = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "local_readme_hash": local_readme_hash,
        "repos_list_hash": repos_list_hash,
        "repos": new_repos_cache,
    }
    save_cache_file_atomic(cache_path, cache_to_save)

    timestamps = [
        float(item["fetched_at"])
        for item in new_repos_cache.values()
        if item.get("status") == "ok" and item.get("fetched_at")
    ]
    last_updated_ts = max(timestamps) if timestamps else None

    if force_refresh:
        status_message = f"Cache rebuilt ({refreshed_count} refreshed, {loaded_repos} active)"
    elif refreshed_count > 0 and cache_hits > 0:
        status_message = f"Partial refresh ({cache_hits} cached, {refreshed_count} updated)"
    elif refreshed_count > 0:
        status_message = f"Refreshed {refreshed_count} repositories"
    elif cache_hits > 0:
        status_message = f"Loaded {cache_hits} repositories from persistent cache"
    else:
        status_message = "Loaded local profile only"

    if degraded_repos:
        status_message += f" ({len(degraded_repos)} degraded)"

    combined_context = "\n\n---\n\n".join(sections)
    return ContextBundle(
        context=combined_context,
        status_message=status_message,
        profile_loaded=profile_loaded,
        loaded_repos=loaded_repos,
        degraded_repos=tuple(degraded_repos),
        cache_hits=cache_hits,
        refreshed_count=refreshed_count,
        last_updated_ts=last_updated_ts,
    )
