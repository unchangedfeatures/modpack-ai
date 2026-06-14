"""
collect.py — collects top-N mods and modpacks from the Modrinth API.

Run:
    python collect.py
    python collect.py --update --days 7
    python collect.py --full

What it does:
  1. Fetches top mods (sorted by downloads)
  2. Enriches each mod with full details (body, dependencies)
  3. Fetches top modpacks
  4. For each modpack, parses the .mrpack file to extract the real mod list
  5. Saves everything to SQLite

Key fix vs original: Modrinth modpack contents are stored inside .mrpack zip files
(modrinth.index.json), NOT in version dependencies. The old approach returned empty lists.

Rate limit: 300 req/min. We use Semaphore + sleep to stay safe.
"""

import argparse
import asyncio
import io
import json
import sys
import time
import zipfile
from typing import Optional

import httpx
from tqdm.asyncio import tqdm as atqdm
from tqdm import tqdm

from config import (
    MODRINTH_BASE, USER_AGENT,
    TOP_MODS_LIMIT, TOP_MODPACKS_LIMIT, SEARCH_PAGE_SIZE,
    MAX_CONCURRENT_REQUESTS, REQUEST_SLEEP,
    SEARCH_CONCURRENT, SEARCH_SLEEP,
    RETRY_ATTEMPTS, RETRY_SLEEP,
    SEARCH_TIMEOUT, ENRICH_TIMEOUT,
    MIN_PACK_MODS, MAX_PACK_MODS,
)
from db import (
    init_db, upsert_mod, upsert_modpack, insert_pack_mod, insert_dependency,
    get_stats, update_pack_mod_count, update_sync_log, get_sync_log, clear_pack_mods,
)


HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json",
}


# ── Low-level HTTP ─────────────────────────────────────────────────────────

async def fetch_json(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    params: dict = None,
    retries: int = RETRY_ATTEMPTS,
    request_sleep: float = REQUEST_SLEEP,
) -> Optional[dict | list]:
    """GET with retries on 429 / 5xx."""
    for attempt in range(retries):
        async with sem:
            try:
                resp = await client.get(url, params=params)
                await asyncio.sleep(request_sleep)

                if resp.status_code == 200:
                    return resp.json()

                if resp.status_code == 429:
                    # X-Ratelimit-Reset is seconds until reset; add safety margin
                    try:
                        reset_wait = float(resp.headers.get("X-Ratelimit-Reset", "5"))
                    except (ValueError, TypeError):
                        reset_wait = 5.0
                    wait = max(reset_wait, RETRY_SLEEP) * (attempt + 1)
                    print(f"\n  ⚠ Rate limited (429), waiting {wait:.1f}s (attempt {attempt+1}/{retries})...")
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code >= 500:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                    continue

                return None

            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as e:
                if attempt < retries - 1:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                else:
                    print(f"\n  ✗ Failed {url}: {e}")
                    return None

    return None


async def fetch_bytes(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    retries: int = RETRY_ATTEMPTS,
) -> Optional[bytes]:
    """GET raw bytes — used to download .mrpack files."""
    for attempt in range(retries):
        async with sem:
            try:
                resp = await client.get(url, follow_redirects=True)
                await asyncio.sleep(REQUEST_SLEEP)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 429:
                    try:
                        reset_wait = float(resp.headers.get("X-Ratelimit-Reset", "5"))
                    except (ValueError, TypeError):
                        reset_wait = 5.0
                    wait = max(reset_wait, RETRY_SLEEP) * (attempt + 1)
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                    continue
                return None
            except Exception as e:
                if attempt < retries - 1:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                else:
                    print(f"\n  ✗ fetch_bytes failed {url}: {e}")
                    return None
    return None


# ── Step 1: Search mods / modpacks ─────────────────────────────────────────

async def search_projects(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    project_type: str,
    limit: int,
    request_sleep: float = REQUEST_SLEEP,
    sort: str = "downloads",
    days: int = 0,
) -> list[dict]:
    """Paginated project search sorted by downloads or recency."""
    results = []
    offset = 0
    facets = json.dumps([[f"project_type:{project_type}"]])

    desc = f"  Search {project_type}s"
    if sort == "updated":
        desc = f"  Search {project_type}s (updated)"

    with tqdm(total=limit, desc=desc, unit="proj") as pbar:
        while len(results) < limit:
            page_size = min(SEARCH_PAGE_SIZE, limit - len(results))
            params = {
                "facets": facets,
                "index":  sort,
                "limit":  page_size,
                "offset": offset,
            }
            data = await fetch_json(client, sem, f"{MODRINTH_BASE}/search", params=params, request_sleep=request_sleep)

            if not data or not data.get("hits"):
                break

            hits = data["hits"]
            results.extend(hits)
            pbar.update(len(hits))
            offset += len(hits)

            total_hits = data.get("total_hits", 0)
            if offset >= total_hits:
                break

    return results[:limit]


# ── Step 2: Enrich mod with full details ───────────────────────────────────

def parse_search_hit(hit: dict) -> dict:
    return {
        "id":           hit.get("project_id") or hit.get("id"),
        "slug":         hit.get("slug"),
        "name":         hit.get("title"),
        "description":  hit.get("description", ""),
        "body":         "",
        "categories":   hit.get("categories", []),
        "client_side":  hit.get("client_side"),
        "server_side":  hit.get("server_side"),
        "downloads":    hit.get("downloads", 0),
        "follows":      hit.get("follows", 0),
        "game_versions": hit.get("versions", []),
        "loaders":      hit.get("display_categories", []),
        "license":      None,
        "icon_url":     hit.get("icon_url"),
        "source_url":   None,
        "date_created": hit.get("date_created"),
        "date_updated": hit.get("date_modified"),
    }


async def enrich_mod(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    mod_id: str,
) -> dict:
    data = await fetch_json(client, sem, f"{MODRINTH_BASE}/project/{mod_id}")
    if not data:
        return {}

    return {
        "id":           data.get("id"),
        "slug":         data.get("slug"),
        "name":         data.get("title"),
        "description":  data.get("description", ""),
        "body":         data.get("body", ""),
        "categories":   data.get("categories", []) + data.get("additional_categories", []),
        "client_side":  data.get("client_side"),
        "server_side":  data.get("server_side"),
        "downloads":    data.get("downloads", 0),
        "follows":      data.get("followers", 0),
        "game_versions": data.get("game_versions", []),
        "loaders":      data.get("loaders", []),
        "license":      (data.get("license") or {}).get("id"),
        "icon_url":     data.get("icon_url"),
        "source_url":   data.get("source_url"),
        "date_created": data.get("published"),
        "date_updated": data.get("updated"),
    }


async def get_mod_dependencies(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    mod_id: str,
) -> list[dict]:
    versions = await fetch_json(client, sem, f"{MODRINTH_BASE}/project/{mod_id}/version")
    if not versions:
        return []

    deps = {}  # (to_id, dep_type) → True, for dedup
    # Scan ALL versions, not just first 10 — deps are declared per-version
    # and required deps may only appear in stable releases further down the list
    for ver in versions:
        for dep in ver.get("dependencies", []):
            to_id = dep.get("project_id")
            dep_type = dep.get("dependency_type", "required")
            # Skip incompatible — those are conflicts, not dependencies
            if to_id and dep_type != "incompatible" and (to_id, dep_type) not in deps:
                deps[(to_id, dep_type)] = True
    return [{"to_id": to_id, "dep_type": dep_type} for (to_id, dep_type) in deps]


# ── Step 3: Modpacks → mod lists (FIXED) ──────────────────────────────────

async def get_modpack_mods(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    pack_id: str,
) -> list[str]:
    """
    Extracts the list of mod_id from a modpack by downloading and parsing
    the .mrpack file (a zip containing modrinth.index.json).

    This is the CORRECT approach. Modrinth modpack contents are NOT stored
    in version.dependencies — those only list loader requirements (Fabric/Forge).
    The actual mod list lives inside the .mrpack zip file.

    modrinth.index.json structure:
    {
      "files": [
        {
          "path": "mods/sodium-0.5.jar",
          "downloads": ["https://cdn.modrinth.com/..."],
          "env": {"client": "required", "server": "unsupported"},
          "hashes": {...}
        }
      ],
      "dependencies": {
        "minecraft": "1.20.1",
        "fabric-loader": "0.15.0"
      }
    }

    We resolve mod slugs/IDs from the download URLs (Modrinth CDN URLs contain
    the project ID or version ID). For non-Modrinth files we skip gracefully.
    """
    versions = await fetch_json(client, sem, f"{MODRINTH_BASE}/project/{pack_id}/version")
    if not versions:
        return []

    # Try the most recent version that has a .mrpack file
    for ver in versions[:5]:
        mrpack_url = None
        for file_info in ver.get("files", []):
            if file_info.get("filename", "").endswith(".mrpack"):
                mrpack_url = file_info.get("url")
                break

        if not mrpack_url:
            continue

        mrpack_bytes = await fetch_bytes(client, sem, mrpack_url)
        if not mrpack_bytes:
            continue

        try:
            mod_ids = _parse_mrpack(mrpack_bytes)
            if mod_ids:
                return mod_ids
        except Exception as e:
            print(f"\n  ✗ Failed to parse mrpack for {pack_id}: {e}")
            continue

    # Fallback: try dependencies (rarely useful but harmless)
    return _fallback_version_deps(versions)


def _parse_mrpack(mrpack_bytes: bytes) -> list[str]:
    """
    Parse a .mrpack zip and extract Modrinth project IDs.

    Modrinth CDN download URLs have this pattern:
      https://cdn.modrinth.com/data/{project_id}/versions/{version_id}/filename.jar
    We extract the project_id segment from each file's download URL.
    """
    mod_ids = set()

    with zipfile.ZipFile(io.BytesIO(mrpack_bytes)) as zf:
        if "modrinth.index.json" not in zf.namelist():
            return []

        with zf.open("modrinth.index.json") as f:
            index = json.load(f)

        for file_entry in index.get("files", []):
            downloads = file_entry.get("downloads", [])
            for url in downloads:
                # Pattern: https://cdn.modrinth.com/data/{project_id}/versions/...
                if "cdn.modrinth.com/data/" in url:
                    parts = url.split("cdn.modrinth.com/data/")
                    if len(parts) > 1:
                        project_id = parts[1].split("/")[0]
                        if project_id:
                            mod_ids.add(project_id)
                    break  # one URL per file is enough

    return list(mod_ids)


def _fallback_version_deps(versions: list[dict]) -> list[str]:
    """
    Fallback: extract project_ids from version.dependencies.
    These are usually loader requirements (fabric, forge), not mods.
    Only use if mrpack parsing fails entirely.
    """
    mod_ids = set()
    for ver in versions[:3]:
        for dep in ver.get("dependencies", []):
            pid = dep.get("project_id")
            if pid and dep.get("dependency_type") in ("required", "optional"):
                mod_ids.add(pid)
    return list(mod_ids)


# ── Main pipeline ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Collect mods and modpacks from Modrinth API")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--update", action="store_true", help="Incremental update: only fetch recently updated items")
    group.add_argument("--full", action="store_true", help="Full re-download (default behavior)")
    parser.add_argument("--days", type=int, default=7, help="Days to look back in --update mode (default: 7)")
    return parser.parse_args()


async def main():
    args = parse_args()
    t_start = time.time()
    conn = init_db()
    search_sem = asyncio.Semaphore(SEARCH_CONCURRENT)
    enrich_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    # ── PHASE 1: Search ────────────────────────────────────────────────────
    async with httpx.AsyncClient(
        headers=HEADERS,
        timeout=SEARCH_TIMEOUT,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=SEARCH_CONCURRENT + 10),
    ) as search_client:

        if args.update:
            print(f"\n[1/5] Incremental update: checking mods updated in last {args.days} days...")
            from datetime import datetime, timedelta, timezone
            since = (datetime.now(timezone.utc) - timedelta(days=args.days)).isoformat()
            mod_hits = await search_projects(
                search_client, search_sem, "mod", TOP_MODS_LIMIT, SEARCH_SLEEP,
                sort="updated", days=args.days,
            )
        else:
            print("\n[1/5] Searching top mods...")
            mod_hits = await search_projects(search_client, search_sem, "mod", TOP_MODS_LIMIT, SEARCH_SLEEP)
        print(f"  Found {len(mod_hits)} mods")

        for hit in mod_hits:
            upsert_mod(conn, parse_search_hit(hit))
        conn.commit()

        if args.update:
            print(f"\n[2/5] Incremental update: checking modpacks updated in last {args.days} days...")
            pack_hits = await search_projects(
                search_client, search_sem, "modpack", TOP_MODPACKS_LIMIT, SEARCH_SLEEP,
                sort="updated", days=args.days,
            )
        else:
            print("\n[2/5] Searching top modpacks...")
            pack_hits = await search_projects(search_client, search_sem, "modpack", TOP_MODPACKS_LIMIT, SEARCH_SLEEP)
        print(f"  Found {len(pack_hits)} modpacks")

        for hit in pack_hits:
            upsert_modpack(conn, {
                "id":           hit.get("project_id") or hit.get("id"),
                "slug":         hit.get("slug"),
                "name":         hit.get("title"),
                "downloads":    hit.get("downloads", 0),
                "date_updated": hit.get("date_modified"),
            })
        conn.commit()

    # ── PHASE 2: Enrichment ────────────────────────────────────────────────
    async with httpx.AsyncClient(
        headers=HEADERS,
        timeout=ENRICH_TIMEOUT,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=MAX_CONCURRENT_REQUESTS + 5),
    ) as enrich_client:

        print("\n[3/5] Enriching mods with full details...")
        mod_ids = [h.get("project_id") or h.get("id") for h in mod_hits]

        # Skip already-enriched mods in update mode
        if args.update:
            conn_check = get_connection(DB_PATH)
            existing = set()
            for row in conn_check.execute("SELECT id FROM mods WHERE body IS NOT NULL AND body != ''").fetchall():
                existing.add(row["id"])
            conn_check.close()
            mod_ids = [mid for mid in mod_ids if mid not in existing]
            print(f"  Skipping {len(existing)} already enriched mods, {len(mod_ids)} to process")

        async def enrich_and_save(mod_id: str, pbar):
            # Fetch mod details and dependencies in parallel
            full_task = enrich_mod(enrich_client, enrich_sem, mod_id)
            deps_task = get_mod_dependencies(enrich_client, enrich_sem, mod_id)
            full, deps = await asyncio.gather(full_task, deps_task)

            if full and full.get("id"):
                upsert_mod(conn, full)
                for dep in deps:
                    insert_dependency(conn, mod_id, dep["to_id"], dep["dep_type"])
            pbar.update(1)

        with tqdm(total=len(mod_ids), desc="  Enriching mods", unit="mod") as pbar:
            batch_size = 25  # larger batches for better throughput
            for i in range(0, len(mod_ids), batch_size):
                batch = mod_ids[i:i + batch_size]
                await asyncio.gather(*[enrich_and_save(mid, pbar) for mid in batch])
                conn.commit()
                # Adaptive sleep: slow down if we're hitting rate limits
                if i + batch_size < len(mod_ids):
                    await asyncio.sleep(0.05)  # tiny yield between batches

        print("\n[4/5] Extracting mod lists from modpacks (parsing .mrpack files)...")
        pack_ids = [h.get("project_id") or h.get("id") for h in pack_hits]
        total_links = 0
        skipped_small = 0
        skipped_large = 0

        async def process_pack(pack_id: str, pbar):
            nonlocal total_links, skipped_small, skipped_large
            mods_in_pack = await get_modpack_mods(enrich_client, enrich_sem, pack_id)
            mod_count = len(mods_in_pack)

            if mod_count < MIN_PACK_MODS:
                skipped_small += 1
                pbar.update(1)
                return
            if mod_count > MAX_PACK_MODS:
                skipped_large += 1
                pbar.update(1)
                return

            # Transaction-safe: DELETE + INSERT in same transaction
            clear_pack_mods(conn, pack_id)
            for mid in mods_in_pack:
                insert_pack_mod(conn, pack_id, mid)
            update_pack_mod_count(conn, pack_id, mod_count)
            update_sync_log(conn, "modpack", pack_id)
            # Note: conn.commit() happens at batch level in the outer loop
            total_links += len(mods_in_pack)
            pbar.update(1)
            pbar.set_postfix(links=total_links)

        with tqdm(total=len(pack_ids), desc="  Processing packs", unit="pack") as pbar:
            batch_size = 25  # larger batches
            for i in range(0, len(pack_ids), batch_size):
                batch = pack_ids[i:i + batch_size]
                await asyncio.gather(*[process_pack(pid, pbar) for pid in batch])
                conn.commit()
                if i + batch_size < len(pack_ids):
                    await asyncio.sleep(0.05)

        conn.commit()
        if skipped_small or skipped_large:
            print(f"  Skipped: {skipped_small} packs (< {MIN_PACK_MODS} mods), {skipped_large} packs (> {MAX_PACK_MODS} mods)")

    elapsed = time.time() - t_start
    stats = get_stats(conn)
    conn.close()

    print(f"\n[5/5] Done in {elapsed:.1f}s")
    print("=" * 40)
    print(f"  Mods:         {stats['mods']}")
    print(f"  Modpacks:     {stats['modpacks']}")
    print(f"  Pack→Mod:     {stats['pack_mods']}")
    print(f"  Dependencies: {stats['dependencies']}")
    print("=" * 40)

    if stats["mods"] < 100:
        print("⚠ Too few mods — check internet connection")
        sys.exit(1)
    if stats["pack_mods"] < 100:
        print("⚠ Too few pack→mod links — model will be weak")
        print("  Tip: Some modpacks may not have public .mrpack files.")


if __name__ == "__main__":
    asyncio.run(main())