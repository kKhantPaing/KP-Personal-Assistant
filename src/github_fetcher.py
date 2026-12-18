"""GitHub repository link parsing and resilient README fetching."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import logging
import os
import re
from typing import Literal
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

_ALLOWED_GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
_MISSING_COMMA_PATTERN = re.compile(r'^"([^"]+)"\s+(https?://\S+)$')
_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class RepoEntry:
    """Validated repository metadata parsed from github_repo_links.txt."""

    name: str
    url: str
    owner: str
    repo: str


@dataclass(frozen=True)
class FetchResult:
    """Structured outcome of a README fetch operation."""

    status: Literal["ok", "not_modified", "not_found", "error"]
    content: str = ""
    etag: str | None = None
    source: str = ""
    error: str | None = None


def parse_github_url(url: str) -> tuple[str, str] | None:
    """Extract (owner, repo) from a GitHub repository URL or return None if invalid."""
    if not url:
        return None
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc.lower() not in _ALLOWED_GITHUB_HOSTS:
        return None

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) < 2:
        return None

    owner = segments[0].strip()
    repo = segments[1].strip()
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        return None
    if owner in {".", ".."} or repo in {".", ".."}:
        return None
    if not _GITHUB_SEGMENT_RE.fullmatch(owner) or not _GITHUB_SEGMENT_RE.fullmatch(repo):
        return None
    return owner, repo


def parse_repo_links_file(filepath: str) -> list[RepoEntry]:
    """Parse repository entries from CSV lines, tolerating missing commas and comments."""
    if not os.path.exists(filepath):
        return []

    entries: list[RepoEntry] = []
    seen_slugs: set[tuple[str, str]] = set()

    with open(filepath, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            name: str | None = None
            raw_url: str | None = None

            row = next(csv.reader([stripped]))
            if len(row) >= 2:
                name = row[0].strip().strip("\"'")
                raw_url = row[1].strip()
            elif len(row) == 1:
                match = _MISSING_COMMA_PATTERN.match(stripped)
                if match:
                    name = match.group(1).strip()
                    raw_url = match.group(2).strip()
                    logger.warning(
                        "Missing comma in %s line %d; parsed repository %r via fallback",
                        filepath,
                        line_no,
                        name,
                    )

            if not name or not raw_url:
                logger.warning("Skipping malformed line %d in %s: %r", line_no, filepath, stripped)
                continue

            parsed = parse_github_url(raw_url)
            if parsed is None:
                logger.warning(
                    "Skipping invalid GitHub URL on line %d in %s: %r",
                    line_no,
                    filepath,
                    raw_url,
                )
                continue

            owner, repo = parsed
            slug_key = (owner.lower(), repo.lower())
            if slug_key in seen_slugs:
                continue
            seen_slugs.add(slug_key)

            normalized_url = f"https://github.com/{owner}/{repo}"
            entries.append(RepoEntry(name=name, url=normalized_url, owner=owner, repo=repo))

    return entries


def _fetch_raw_readme(
    entry: RepoEntry,
    *,
    http: requests.Session | object,
    etag: str | None,
    timeout: int,
    user_agent: str,
) -> FetchResult:
    """Fallback fetcher against raw.githubusercontent.com main/master branches."""
    headers: dict[str, str] = {"User-Agent": user_agent}
    if etag:
        headers["If-None-Match"] = etag

    saw_404 = False
    last_error: str | None = None

    for branch in ("main", "master"):
        raw_url = f"https://raw.githubusercontent.com/{entry.owner}/{entry.repo}/{branch}/README.md"
        try:
            resp = http.get(raw_url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_error = str(exc)
            logger.warning("Raw fetch failed for %s (%s): %s", entry.name, branch, exc)
            continue

        if resp.status_code == 304:
            return FetchResult(
                status="not_modified",
                etag=resp.headers.get("ETag") or etag,
                source=f"raw:{branch}",
            )
        if resp.status_code == 200:
            return FetchResult(
                status="ok",
                content=resp.text,
                etag=resp.headers.get("ETag"),
                source=f"raw:{branch}",
            )
        if resp.status_code == 404:
            saw_404 = True
            continue

        last_error = f"HTTP {resp.status_code} from raw.githubusercontent.com ({branch})"
        logger.warning("Raw fetch returned %s for %s (%s)", resp.status_code, entry.name, branch)

    if last_error:
        return FetchResult(status="error", source="raw", error=last_error)
    if saw_404:
        return FetchResult(status="not_found", source="raw", error="README.md not found on main or master")
    return FetchResult(status="error", source="raw", error="Unable to fetch README")


def fetch_github_readme(
    entry: RepoEntry,
    *,
    etag: str | None = None,
    github_token: str | None = None,
    local_readme_path: str | None = None,
    self_repo_slug: str = "kKhantPaing/KP-Personal-Assistant",
    timeout: int = 10,
    user_agent: str = "KP-Personal-Assistant/2.0",
    session: requests.Session | None = None,
) -> FetchResult:
    """Fetch a repository's README via local fast-path, GitHub REST API, or raw fallback."""
    slug = f"{entry.owner}/{entry.repo}".lower()
    if local_readme_path and slug == self_repo_slug.lower() and os.path.exists(local_readme_path):
        try:
            with open(local_readme_path, "r", encoding="utf-8") as handle:
                return FetchResult(
                    status="ok",
                    content=handle.read(),
                    source="local_readme",
                )
        except OSError as exc:
            logger.warning("Failed reading local README at %s: %s", local_readme_path, exc)

    http = session if session is not None else requests
    api_url = f"https://api.github.com/repos/{entry.owner}/{entry.repo}/readme"
    headers: dict[str, str] = {
        "Accept": "application/vnd.github.raw+json",
        "User-Agent": user_agent,
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    if etag:
        headers["If-None-Match"] = etag

    try:
        resp = http.get(api_url, headers=headers, timeout=timeout)
        if resp.status_code == 304:
            return FetchResult(
                status="not_modified",
                etag=resp.headers.get("ETag") or etag,
                source="github_api",
            )
        if resp.status_code == 200:
            return FetchResult(
                status="ok",
                content=resp.text,
                etag=resp.headers.get("ETag"),
                source="github_api",
            )
        if resp.status_code == 404:
            return FetchResult(
                status="not_found",
                source="github_api",
                error="GitHub API returned 404",
            )
        logger.warning(
            "GitHub API returned HTTP %s for %s; trying raw fallback",
            resp.status_code,
            entry.url,
        )
    except requests.RequestException as exc:
        logger.warning("GitHub API request error for %s: %s; trying raw fallback", entry.url, exc)

    return _fetch_raw_readme(
        entry,
        http=http,
        etag=etag,
        timeout=timeout,
        user_agent=user_agent,
    )
