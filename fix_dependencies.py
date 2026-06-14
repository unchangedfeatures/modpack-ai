"""
fix_dependencies.py — Re-fetch dependencies for all mods already in mods.db.

Use this when you have a complete mods.db but the dependencies table is sparse
(e.g. it was collected with versions[:10] limit, or the table was mostly empty).

Does NOT re-download mod metadata, modpacks, or .mrpack files.
Only hits /project/{id}/version for each mod and updates the dependencies table.

Usage:
    python fix_dependencies.py                  # all mods
    python fix_dependencies.py --only-empty     # only mods with 0 deps currently
    python fix_dependencies.py --limit 5000     # first N mods (by downloads desc)

Rate limit: same as collect.py — 300 req/min, semaphore + sleep.
Expected time: ~20-40 min for 20k mods with --only-empty.
"""

import argparse
import asyncio
import time
from typing import Optional

import httpx
from tqdm.asyncio import tqdm as atqdm

from config import (
    MODRINTH_BASE, USER_AGENT,
    MAX_CONCURRENT_REQUESTS, REQUEST_SLEEP,
    RETRY_ATTEMPTS, RETRY_SLEEP,
    ENRICH_TIMEOUT, DB_PATH,
)
from db import get_connection, insert_dependency

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json",
}

# /project/{id}/version is heavier than search — use gentler limits
# 300 req/min total budget; with 3 concurrent and 0.65s sleep we stay ~170 req/min
DEPS_CONCURRENCY = 3
DEPS_SLEEP       = 0.65   # seconds between requests inside the semaphore

# Shared 429 backoff state: if one request hits rate limit, slow everyone down
_backoff_until: float = 0.0


async def fetch_json(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    retries: int = RETRY_ATTEMPTS,
) -> Optional[dict | list]:
    global _backoff_until
    for attempt in range(retries):
        # Honour global backoff before acquiring semaphore
        wait_global = _backoff_until - time.monotonic()
        if wait_global > 0:
            await asyncio.sleep(wait_global)

        async with sem:
            try:
                resp = await client.get(url)
                await asyncio.sleep(DEPS_SLEEP)

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code == 429:
                    try:
                        reset_wait = float(resp.headers.get("X-Ratelimit-Reset", "10"))
                    except (ValueError, TypeError):
                        reset_wait = 10.0
                    # Exponential backoff + set global pause so all coroutines slow down
                    wait = max(reset_wait, RETRY_SLEEP) * (attempt + 1)
                    _backoff_until = time.monotonic() + wait
                    print(f"\n  ⚠ Rate limited (429), pausing all requests for {wait:.1f}s...")
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code == 404:
                    return None

                if resp.status_code >= 500:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                    continue

                return None

            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError):
                if attempt < retries - 1:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                else:
                    return None

    return None


async def fetch_mod_dependencies(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    mod_id: str,
) -> list[dict]:
    """
    Fetch all dependencies for a mod by scanning ALL versions.

    Unlike the original collect.py which only scanned versions[:10],
    this scans every version to catch deps that only appear in older releases.
    Skips 'incompatible' — those are conflicts, not dependencies.
    """
    versions = await fetch_json(client, sem, f"{MODRINTH_BASE}/project/{mod_id}/version")
    if not versions:
        return []

    seen: dict[tuple, bool] = {}
    for ver in versions:
        for dep in ver.get("dependencies", []):
            to_id = dep.get("project_id")
            dep_type = dep.get("dependency_type", "required")
            if to_id and dep_type != "incompatible":
                key = (to_id, dep_type)
                if key not in seen:
                    seen[key] = True

    return [{"to_id": to_id, "dep_type": dep_type} for (to_id, dep_type) in seen]


def load_mod_ids(only_empty: bool, limit: Optional[int]) -> list[str]:
    """Load mod IDs from DB, optionally filtering to those with no existing deps."""
    conn = get_connection(DB_PATH)

    if only_empty:
        # Mods that have no rows in dependencies at all
        query = """
            SELECT m.id
            FROM mods m
            LEFT JOIN dependencies d ON d.from_mod_id = m.id
            WHERE d.from_mod_id IS NULL
            ORDER BY m.downloads DESC
        """
    else:
        query = "SELECT id FROM mods ORDER BY downloads DESC"

    if limit:
        query += f" LIMIT {limit}"

    rows = conn.execute(query).fetchall()
    conn.close()
    return [r["id"] for r in rows]


async def main():
    parser = argparse.ArgumentParser(description="Re-fetch mod dependencies into existing mods.db")
    parser.add_argument("--only-empty", action="store_true",
                        help="Only process mods that currently have 0 dependencies")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of mods to process (sorted by downloads desc)")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Concurrent requests per batch (default: 10)")
    args = parser.parse_args()

    t_start = time.time()

    print("Loading mod IDs from DB...")
    mod_ids = load_mod_ids(args.only_empty, args.limit)
    print(f"  Mods to process: {len(mod_ids)}")

    if not mod_ids:
        print("Nothing to do.")
        return

    # Show current state
    conn = get_connection(DB_PATH)
    before_count = conn.execute("SELECT COUNT(*) FROM dependencies").fetchone()[0]
    total_mods = conn.execute("SELECT COUNT(*) FROM mods").fetchone()[0]
    print(f"  Current dependencies table: {before_count} rows")
    print(f"  Total mods in DB: {total_mods}")
    conn.close()

    sem = asyncio.Semaphore(DEPS_CONCURRENCY)
    processed = 0
    new_deps = 0
    errors = 0

    async with httpx.AsyncClient(
        headers=HEADERS,
        timeout=ENRICH_TIMEOUT,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=DEPS_CONCURRENCY + 2),
    ) as client:

        conn = get_connection(DB_PATH)

        async def process_mod(mod_id: str, pbar) -> int:
            nonlocal processed, new_deps, errors
            deps = await fetch_mod_dependencies(client, sem, mod_id)

            if deps:
                # Clear old deps for this mod first (re-fetch = replace)
                conn.execute("DELETE FROM dependencies WHERE from_mod_id = ?", (mod_id,))
                for dep in deps:
                    insert_dependency(conn, mod_id, dep["to_id"], dep["dep_type"])

            processed += 1
            new_deps += len(deps)
            pbar.update(1)
            pbar.set_postfix(deps=new_deps, errors=errors)
            return len(deps)

        with atqdm(total=len(mod_ids), desc="Fetching dependencies", unit="mod") as pbar:
            for i in range(0, len(mod_ids), args.batch_size):
                batch = mod_ids[i:i + args.batch_size]
                await asyncio.gather(*[process_mod(mid, pbar) for mid in batch])

                conn.commit()

                # Small yield between batches to avoid bursting
                if i + args.batch_size < len(mod_ids):
                    await asyncio.sleep(0.05)

        conn.close()

    elapsed = time.time() - t_start

    # Final stats
    conn = get_connection(DB_PATH)
    after_count = conn.execute("SELECT COUNT(*) FROM dependencies").fetchone()[0]
    mods_with_deps = conn.execute(
        "SELECT COUNT(DISTINCT from_mod_id) FROM dependencies"
    ).fetchone()[0]
    conn.close()

    print(f"\n{'='*50}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Processed: {processed} mods")
    print(f"  Dependencies before: {before_count}")
    print(f"  Dependencies after:  {after_count}  (+{after_count - before_count})")
    print(f"  Mods with deps:      {mods_with_deps} / {total_mods}")
    print(f"{'='*50}")

    if after_count < 500:
        print("\n⚠  Still very few dependencies.")
        print("   Most Modrinth mods don't declare deps in version metadata —")
        print("   they rely on users installing Fabric API / Forge manually.")
        print("   This is expected and won't break recommendations.")


if __name__ == "__main__":
    asyncio.run(main())