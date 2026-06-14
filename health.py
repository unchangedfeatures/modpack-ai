"""
health.py — Mod health scoring using GitHub signals.

Fetches GitHub metrics for mods with source_url and computes a health score.
Metrics: open issues, forks, last commit date, stars, contributor count.

Usage:
    python health.py  # enriches mods.db with health data
"""

import asyncio
import json
import re
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
from tqdm.asyncio import tqdm as atqdm

from config import DB_PATH, MAX_CONCURRENT_REQUESTS, REQUEST_SLEEP
from db import get_connection, init_db


HEADERS = {
    "Accept": "application/vnd.github.v3+json",
    "User-Agent": "modpack-ai/1.0",
}

# GitHub token for higher rate limits (optional)
import os
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"token {GITHUB_TOKEN}"


def parse_github_url(url: str) -> Optional[tuple[str, str]]:
    """Extract (owner, repo) from a GitHub URL."""
    if not url:
        return None
    match = re.match(r"https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?$", url.rstrip("/"))
    if match:
        return match.group(1), match.group(2)
    return None


async def fetch_github_repo(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    owner: str,
    repo: str,
) -> Optional[dict]:
    """Fetch GitHub repo metadata."""
    async with sem:
        try:
            resp = await client.get(f"https://api.github.com/repos/{owner}/{repo}")
            await asyncio.sleep(REQUEST_SLEEP)
            if resp.status_code == 200:
                return resp.json()
            return None
        except Exception:
            return None


async def fetch_github_issues_count(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    owner: str,
    repo: str,
) -> int:
    """Fetch open issues count (already in repo metadata, but can be separate)."""
    async with sem:
        try:
            resp = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}",
                params={"per_page": 1}
            )
            await asyncio.sleep(REQUEST_SLEEP)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("open_issues_count", 0)
            return 0
        except Exception:
            return 0


def compute_health_score(repo_data: dict) -> float:
    """
    Compute health score [0, 1] from GitHub repo data.

    Signals:
      - Stars (log-normalized)
      - Forks (log-normalized)
      - Open issues (penalty if high relative to stars)
      - Days since last update (penalty)
      - Has description (bonus)
    """
    if not repo_data:
        return 0.5  # default for mods without GitHub

    stars = repo_data.get("stargazers_count", 0)
    forks = repo_data.get("forks_count", 0)
    open_issues = repo_data.get("open_issues_count", 0)
    pushed_at = repo_data.get("pushed_at", "")
    has_description = bool(repo_data.get("description"))

    # Stars score (log scale, capped at 10k)
    import numpy as np
    stars_score = min(1.0, np.log1p(stars) / np.log1p(10000))

    # Forks score
    forks_score = min(1.0, np.log1p(forks) / np.log1p(1000))

    # Issue health: low issues/stars ratio is good
    if stars > 0:
        issue_ratio = open_issues / stars
        issue_score = max(0.0, 1.0 - issue_ratio)
    else:
        issue_score = 0.5

    # Freshness: days since last push
    freshness_score = 0.5
    if pushed_at:
        try:
            pushed = datetime.fromisoformat(pushed_at.replace("Z", "+00:00"))
            days_old = (datetime.now(timezone.utc) - pushed).days
            freshness_score = max(0.0, 1.0 - days_old / 365)
        except Exception:
            pass

    # Weighted combination
    score = (
        0.30 * stars_score +
        0.20 * forks_score +
        0.25 * issue_score +
        0.20 * freshness_score +
        0.05 * (1.0 if has_description else 0.0)
    )

    return round(min(1.0, max(0.0, score)), 4)


async def enrich_health_data():
    """Fetch GitHub data for all mods with source_url and compute health scores."""
    conn = init_db()
    mods = conn.execute("SELECT id, slug, name, source_url FROM mods WHERE source_url IS NOT NULL AND source_url != ''").fetchall()
    print(f"Found {len(mods)} mods with source URLs")

    # Create health_data table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS health_data (
            mod_id TEXT PRIMARY KEY,
            github_owner TEXT,
            github_repo TEXT,
            stars INTEGER DEFAULT 0,
            forks INTEGER DEFAULT 0,
            open_issues INTEGER DEFAULT 0,
            last_push TEXT,
            health_score REAL DEFAULT 0.5,
            fetched_at TEXT
        )
    """)
    conn.commit()

    sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    results = []

    async with httpx.AsyncClient(headers=HEADERS, timeout=30.0) as client:
        tasks = []
        mod_info = {}

        for mod in mods:
            parsed = parse_github_url(mod["source_url"])
            if parsed:
                owner, repo = parsed
                mod_info[(owner, repo)] = mod["id"]
                tasks.append(fetch_github_repo(client, sem, owner, repo))

        print(f"Fetching GitHub data for {len(tasks)} repos...")
        github_results = await atqdm.gather(*tasks, desc="  GitHub API")

        now = datetime.now(timezone.utc).isoformat()
        for (owner, repo), repo_data in zip(mod_info.keys(), github_results):
            mod_id = mod_info[(owner, repo)]
            if repo_data:
                health = compute_health_score(repo_data)
                conn.execute("""
                    INSERT OR REPLACE INTO health_data
                    (mod_id, github_owner, github_repo, stars, forks, open_issues, last_push, health_score, fetched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    mod_id, owner, repo,
                    repo_data.get("stargazers_count", 0),
                    repo_data.get("forks_count", 0),
                    repo_data.get("open_issues_count", 0),
                    repo_data.get("pushed_at"),
                    health, now,
                ))
                results.append((mod_id, health))

        conn.commit()
    conn.close()

    print(f"\nEnriched {len(results)} mods with health data")
    if results:
        avg_health = sum(h for _, h in results) / len(results)
        print(f"Average health score: {avg_health:.3f}")

    return results


def get_health_scores(conn) -> dict[str, float]:
    """Load health scores from DB into a dict."""
    try:
        rows = conn.execute("SELECT mod_id, health_score FROM health_data").fetchall()
        return {r["mod_id"]: r["health_score"] for r in rows}
    except Exception:
        return {}


if __name__ == "__main__":
    asyncio.run(enrich_health_data())
