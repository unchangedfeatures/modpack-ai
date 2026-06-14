"""
enrich_with_llm.py — Offline LLM enrichment of mods via Ollama.

Читает mods.db, гонит каждый мод через локальную LLM (Ollama),
сохраняет структурированный результат в таблицу mod_llm_tags.

Что извлекает LLM:
  - primary_function   — одно предложение "что делает мод"
  - fine_tags          — до 10 точных тегов (тип: "jei-addon", "minimap", "backpack")
  - mechanics          — какие игровые механики затрагивает
  - replaces_vanilla   — что заменяет из ванилла
  - conflicts_with     — типы модов с которыми конфликтует
  - pairs_well_with    — типы модов с которыми хорошо работает
  - complexity         — simple / medium / complex
  - player_facing      — true/false (клиентский мод или нет)
  - role               — точная роль: minimap | backpack | storage-network | shader | ...

Это всё потом подхватывает train.py для:
  1. Построения более точных embedding текстов
  2. Нового scoring signal "fine_tag overlap"
  3. Conflict detection через replaces_vanilla / conflicts_with
  4. Точного role assignment вместо грубых тегов Modrinth

Usage:
    # Сначала запусти Ollama:
    ollama serve
    ollama pull qwen2.5:7b   # 4.7GB, лучший выбор для 8GB ОЗУ

    # Потом:
    python enrich_with_llm.py                        # все моды
    python enrich_with_llm.py --limit 5000           # первые 5000 по скачиваниям
    python enrich_with_llm.py --only-empty           # только ещё не обработанные
    python enrich_with_llm.py --model gemma2:2b      # если совсем мало памяти
    python enrich_with_llm.py --concurrency 2        # параллельность (осторожно с RAM)
    python enrich_with_llm.py --verify               # проверить качество случайной выборки

Рекомендуемые модели по RAM:
    qwen2.5:7b     — 4.7GB, оптимальный баланс качества и скорости  ← РЕКОМЕНДУЮ
    qwen2.5:3b     — 2.2GB, если 7b не влезает
    gemma2:2b      — 1.6GB, минимум, качество ниже
    llama3.1:8b    — 4.9GB, альтернатива qwen

Скорость: ~2-4 сек/мод на CPU, ~0.5-1 сек на GPU.
20 000 модов × 3 сек = ~16 часов на CPU. Используй --limit 5000 для начала.

Рекомендуемая стратегия:
    1. python enrich_with_llm.py --limit 3000   # топ модов по скачиваниям, ~2.5 часа
    2. python train.py --skip-embeddings        # пересчитать только то что изменилось  
    3. Оценить качество рекомендаций
    4. python enrich_with_llm.py --only-empty  # добить остальные
"""

import argparse
import asyncio
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Optional

import httpx
from tqdm import tqdm

from config import DB_PATH

# ── Ollama settings ────────────────────────────────────────────────────────

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"

# Ollama generation params — консервативные для стабильного JSON
OLLAMA_OPTIONS = {
    "temperature": 0.1,      # почти детерминированный — нам нужен JSON, не творчество
    "top_p": 0.9,
    "num_predict": 400,      # максимум токенов в ответе
    "stop": ["\n\n\n"],      # стоп если пошли пустые строки
}

# Concurrency — 1 почти всегда, ollama однопоточная по умолчанию
# Если есть GPU и несколько слотов (OLLAMA_NUM_PARALLEL=2), можно поднять до 2
DEFAULT_CONCURRENCY = 1

# Retry
MAX_RETRIES = 3
RETRY_SLEEP = 2.0

# ── Промпт ────────────────────────────────────────────────────────────────

# Список допустимых fine_tags — даём LLM "словарь" чтобы она не выдумывала
# Это ключевая часть: без словаря модель будет делать разные теги для одного и того же
KNOWN_FINE_TAGS = [
    # Storage
    "storage-network", "storage-simple", "storage-sorting", "storage-backpack",
    "storage-barrel", "storage-drawer", "storage-chest", "storage-portable",
    # Tech
    "tech-create", "tech-pipes", "tech-power", "tech-factory", "tech-automation",
    "tech-early-game", "tech-mid-game", "tech-late-game", "tech-computers",
    # Magic
    "magic-botania", "magic-thaumcraft-like", "magic-blood", "magic-ars-nouveau-like",
    "magic-spells", "magic-ritual", "magic-alchemy", "magic-enchanting",
    # World
    "world-biomes", "world-structures", "world-dungeons", "world-caves",
    "world-ore-gen", "world-terrain",
    # Combat
    "combat-weapons", "combat-armor", "combat-bosses", "combat-mobs",
    "combat-rpg", "combat-skills",
    # UI / QoL
    "minimap", "waystones", "jei-addon", "rei-addon", "emi-addon",
    "inventory-hud", "auto-sort", "tooltip-info", "crafting-helper",
    "chat-mod", "coordinates-hud", "item-search",
    # Performance
    "performance-fps", "performance-memory", "performance-server",
    "shader-support", "shader-pack",
    # Addon / dependency
    "library-required", "fabric-api-addon", "geckolib-addon",
    "create-addon", "botania-addon", "ae2-addon",
    # Food / Farming
    "food-crops", "food-cooking", "food-animals", "farming-automation",
    # Building / Decoration
    "building-blocks", "building-furniture", "building-landscaping",
    "building-vertical-slabs",
    # Misc
    "dimension", "exploration-tools", "map-related", "quest-system",
    "economy", "multiplayer-social", "cosmetic", "emotes",
    # Vanilla tweaks
    "vanilla-tweak", "vanilla-fix", "vanilla-expand",
]

SYSTEM_PROMPT = """You are a Minecraft mod analyzer. Your job is to extract structured metadata from mod descriptions.
Always respond with valid JSON only. No markdown, no explanation, no text before or after the JSON."""

def build_prompt(name: str, description: str, categories: list[str], body_snippet: str) -> str:
    # Берём лучший доступный текст
    best_text = body_snippet or description
    # Обрезаем чтобы не переполнить контекст
    best_text = best_text[:800]

    cats_str = ", ".join(categories) if categories else "none"
    tags_sample = ", ".join(KNOWN_FINE_TAGS[:40])  # показываем примеры, не все

    return f"""Analyze this Minecraft mod and return JSON only.

Mod name: {name}
Modrinth categories: {cats_str}
Description: {best_text}

Return this exact JSON structure:
{{
  "primary_function": "one sentence describing exactly what this mod does",
  "fine_tags": ["2-8 tags from or similar to: {tags_sample}"],
  "mechanics": ["list of vanilla game mechanics this mod touches or modifies"],
  "replaces_vanilla": ["list of vanilla systems this mod replaces, e.g. lighting, inventory, chat"],
  "conflicts_with_types": ["types of mods it will conflict with, e.g. other-minimaps, other-shaders"],
  "pairs_well_with": ["types of mods it works well with, e.g. create-addon, storage-network"],
  "complexity": "simple",
  "player_facing": true,
  "role": "exact role like: minimap, backpack, jei-addon, storage-network, performance-fps, create-addon, etc"
}}

Rules:
- fine_tags: use existing tags from the list or create similar snake_case tags
- complexity: only "simple", "medium", or "complex"
- player_facing: true if it affects client-side gameplay, false if server-only or library
- role: single most important role, snake_case
- Keep all lists short (2-6 items max)
- If unsure about something, use empty list []"""


# ── DB helpers ─────────────────────────────────────────────────────────────

SCHEMA_LLM = """
CREATE TABLE IF NOT EXISTS mod_llm_tags (
    mod_id              TEXT PRIMARY KEY,
    model_name          TEXT NOT NULL,
    primary_function    TEXT,
    fine_tags           TEXT,    -- JSON array
    mechanics           TEXT,    -- JSON array
    replaces_vanilla    TEXT,    -- JSON array
    conflicts_with_types TEXT,   -- JSON array
    pairs_well_with     TEXT,    -- JSON array
    complexity          TEXT,
    player_facing       INTEGER, -- 0/1
    role                TEXT,
    raw_response        TEXT,    -- сырой ответ LLM для отладки
    processed_at        TEXT,
    processing_ms       INTEGER
);

CREATE INDEX IF NOT EXISTS idx_llm_role ON mod_llm_tags(role);
CREATE INDEX IF NOT EXISTS idx_llm_complexity ON mod_llm_tags(complexity);
"""


def init_llm_table(conn: sqlite3.Connection):
    conn.executescript(SCHEMA_LLM)
    conn.commit()


def get_processed_ids(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT mod_id FROM mod_llm_tags").fetchall()
    return {r[0] for r in rows}


def get_mods_to_process(
    conn: sqlite3.Connection,
    only_empty: bool,
    limit: Optional[int],
    min_downloads: int = 0,
) -> list[dict]:
    """Загружаем моды которые надо обработать."""
    query = """
        SELECT m.id, m.slug, m.name, m.description, m.body, m.categories, m.downloads
        FROM mods m
    """
    if only_empty:
        query += """
        LEFT JOIN mod_llm_tags t ON t.mod_id = m.id
        WHERE t.mod_id IS NULL
        """
    else:
        query += f" WHERE m.downloads >= {min_downloads}"

    query += " ORDER BY m.downloads DESC"

    if limit:
        query += f" LIMIT {limit}"

    rows = conn.execute(query).fetchall()
    result = []
    for r in rows:
        cats = []
        try:
            cats = json.loads(r[5] or "[]")
        except Exception:
            pass
        result.append({
            "id": r[0],
            "slug": r[1],
            "name": r[2] or "",
            "description": r[3] or "",
            "body": (r[4] or "")[:600],  # body может быть очень длинным
            "categories": cats,
            "downloads": r[6] or 0,
        })
    return result


def save_result(conn: sqlite3.Connection, mod_id: str, model_name: str, parsed: dict, raw: str, ms: int):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        INSERT OR REPLACE INTO mod_llm_tags
        (mod_id, model_name, primary_function, fine_tags, mechanics,
         replaces_vanilla, conflicts_with_types, pairs_well_with,
         complexity, player_facing, role, raw_response, processed_at, processing_ms)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        mod_id,
        model_name,
        parsed.get("primary_function", ""),
        json.dumps(parsed.get("fine_tags", [])),
        json.dumps(parsed.get("mechanics", [])),
        json.dumps(parsed.get("replaces_vanilla", [])),
        json.dumps(parsed.get("conflicts_with_types", [])),
        json.dumps(parsed.get("pairs_well_with", [])),
        parsed.get("complexity", "medium"),
        1 if parsed.get("player_facing", True) else 0,
        parsed.get("role", ""),
        raw,
        now,
        ms,
    ))


# ── Ollama client ──────────────────────────────────────────────────────────

async def check_ollama(model: str) -> bool:
    """Проверяем что ollama запущена и модель доступна."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{OLLAMA_BASE}/api/tags")
            if resp.status_code != 200:
                return False
            data = resp.json()
            available = [m["name"] for m in data.get("models", [])]
            if not any(model in m for m in available):
                print(f"\n⚠ Model '{model}' not found in Ollama.")
                print(f"  Available: {available}")
                print(f"  Run: ollama pull {model}")
                return False
            return True
    except Exception as e:
        print(f"\n✗ Cannot connect to Ollama at {OLLAMA_BASE}: {e}")
        print("  Make sure Ollama is running: ollama serve")
        return False


def parse_llm_response(raw: str) -> Optional[dict]:
    """
    Парсим ответ LLM — он должен быть JSON, но иногда с мусором вокруг.
    Пробуем несколько стратегий.
    """
    if not raw or not raw.strip():
        return None

    # Стратегия 1: прямой парсинг
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Стратегия 2: вытащить JSON из markdown блока
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Стратегия 3: найти первый { ... } блок
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Стратегия 4: починить частые ошибки — trailing comma, одинарные кавычки
    cleaned = raw.strip()
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)  # trailing commas
    cleaned = cleaned.replace("'", '"')               # single → double quotes
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def validate_and_fix(parsed: dict, mod_name: str) -> dict:
    """Чистим и валидируем распарсенный JSON."""
    result = {}

    # primary_function — строка
    pf = parsed.get("primary_function", "")
    result["primary_function"] = str(pf)[:200] if pf else f"A Minecraft mod: {mod_name}"

    # fine_tags — список строк, snake_case
    tags = parsed.get("fine_tags", [])
    if isinstance(tags, list):
        result["fine_tags"] = [str(t).lower().replace(" ", "-")[:40] for t in tags[:10] if t]
    else:
        result["fine_tags"] = []

    # mechanics — список строк
    for field in ("mechanics", "replaces_vanilla", "conflicts_with_types", "pairs_well_with"):
        val = parsed.get(field, [])
        if isinstance(val, list):
            result[field] = [str(v)[:60] for v in val[:8] if v]
        else:
            result[field] = []

    # complexity
    complexity = str(parsed.get("complexity", "medium")).lower()
    result["complexity"] = complexity if complexity in ("simple", "medium", "complex") else "medium"

    # player_facing
    pf_val = parsed.get("player_facing", True)
    result["player_facing"] = bool(pf_val) if isinstance(pf_val, bool) else str(pf_val).lower() != "false"

    # role
    role = str(parsed.get("role", "")).lower().strip().replace(" ", "-")[:50]
    result["role"] = role if role else "unknown"

    return result


async def call_ollama(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    model: str,
    prompt: str,
    retries: int = MAX_RETRIES,
) -> tuple[Optional[str], int]:
    """
    Вызываем Ollama /api/generate.
    Возвращает (raw_response, elapsed_ms).
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": OLLAMA_OPTIONS,
    }

    for attempt in range(retries):
        t0 = time.monotonic()
        async with sem:
            try:
                resp = await client.post(
                    f"{OLLAMA_BASE}/api/generate",
                    json=payload,
                    timeout=httpx.Timeout(120.0, connect=10.0),
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)

                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("response", ""), elapsed_ms

                if resp.status_code == 503:
                    # Ollama занята — подождём
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                    continue

                return None, 0

            except (httpx.ReadTimeout, httpx.ConnectError) as e:
                if attempt < retries - 1:
                    await asyncio.sleep(RETRY_SLEEP * (attempt + 1))
                else:
                    return None, 0

    return None, 0


# ── Main pipeline ──────────────────────────────────────────────────────────

async def enrich_mods(
    model: str = DEFAULT_MODEL,
    only_empty: bool = True,
    limit: Optional[int] = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    min_downloads: int = 0,
    dry_run: bool = False,
):
    print(f"\n{'='*60}")
    print(f"  LLM Enrichment via Ollama")
    print(f"  Model: {model}")
    print(f"  Concurrency: {concurrency}")
    print(f"  DB: {DB_PATH}")
    print(f"{'='*60}\n")

    # Проверяем ollama
    if not await check_ollama(model):
        return

    # Открываем DB
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    init_llm_table(conn)

    # Загружаем что обрабатывать
    mods = get_mods_to_process(conn, only_empty=only_empty, limit=limit, min_downloads=min_downloads)

    if not mods:
        print("✅ Nothing to process — all mods already enriched.")
        conn.close()
        return

    print(f"  Mods to process: {len(mods)}")
    if mods:
        print(f"  Downloads range: {mods[-1]['downloads']:,} — {mods[0]['downloads']:,}")

    if dry_run:
        print(f"\nDry run — showing first prompt:\n")
        m = mods[0]
        print(build_prompt(m["name"], m["description"], m["categories"], m["body"]))
        conn.close()
        return

    # Оцениваем время
    est_sec_per_mod = 3.0  # консервативная оценка для CPU
    est_total = len(mods) * est_sec_per_mod / concurrency
    print(f"  Estimated time: {est_total/3600:.1f}h (assuming {est_sec_per_mod}s/mod on CPU)")
    print(f"  Tip: Run with --limit 1000 first to test speed on your hardware\n")

    sem = asyncio.Semaphore(concurrency)
    processed = 0
    errors = 0
    total_ms = 0
    batch_size = 50  # коммитим каждые 50 модов

    async with httpx.AsyncClient() as client:
        with tqdm(total=len(mods), desc="Enriching", unit="mod") as pbar:

            async def process_one(mod: dict) -> bool:
                nonlocal processed, errors, total_ms

                prompt = build_prompt(
                    mod["name"],
                    mod["description"],
                    mod["categories"],
                    mod["body"],
                )

                raw, elapsed_ms = await call_ollama(client, sem, model, prompt)

                if raw is None:
                    errors += 1
                    pbar.update(1)
                    pbar.set_postfix(ok=processed, err=errors, ms=0)
                    return False

                parsed_raw = parse_llm_response(raw)
                if parsed_raw is None:
                    # Ответ пришёл, но JSON не парсится — сохраняем с дефолтами
                    parsed_raw = {}

                parsed = validate_and_fix(parsed_raw, mod["name"])
                save_result(conn, mod["id"], model, parsed, raw[:1000], elapsed_ms)

                processed += 1
                total_ms += elapsed_ms
                avg_ms = total_ms // max(processed, 1)
                pbar.update(1)
                pbar.set_postfix(ok=processed, err=errors, avg_ms=avg_ms)
                return True

            # Обрабатываем батчами и коммитим
            for i in range(0, len(mods), batch_size):
                batch = mods[i:i + batch_size]
                # concurrency=1 → sequential, concurrency>1 → parallel
                await asyncio.gather(*[process_one(m) for m in batch])
                conn.commit()

    conn.close()

    # Финальная статистика
    avg_ms = total_ms // max(processed, 1)
    print(f"\n{'='*60}")
    print(f"  Done!")
    print(f"  Processed: {processed} mods")
    print(f"  Errors: {errors}")
    print(f"  Avg time/mod: {avg_ms}ms")
    if processed > 0:
        print(f"  Total time: {total_ms/1000:.0f}s")
    print(f"{'='*60}")

    if errors > errors * 0.2 and processed > 10:
        print(f"\n⚠ High error rate ({errors}/{processed+errors}).")
        print("  Run with --dry-run to check the prompt/model.")


# ── Verify / inspect ───────────────────────────────────────────────────────

def verify_results(n: int = 10):
    """Показываем n случайных результатов для ручной проверки качества."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    total = conn.execute("SELECT COUNT(*) FROM mod_llm_tags").fetchone()[0]
    total_mods = conn.execute("SELECT COUNT(*) FROM mods").fetchone()[0]
    print(f"\n{'='*60}")
    print(f"  LLM Tags: {total}/{total_mods} mods enriched ({100*total/max(total_mods,1):.1f}%)")
    print(f"{'='*60}")

    # Распределение по ролям
    role_dist = conn.execute("""
        SELECT role, COUNT(*) as cnt
        FROM mod_llm_tags
        WHERE role != '' AND role != 'unknown'
        GROUP BY role
        ORDER BY cnt DESC
        LIMIT 20
    """).fetchall()

    print("\n  Top roles:")
    for r in role_dist:
        print(f"    {r['role']:<30} {r['cnt']:>5}")

    # Распределение сложности
    complexity_dist = conn.execute("""
        SELECT complexity, COUNT(*) as cnt FROM mod_llm_tags GROUP BY complexity
    """).fetchall()
    print("\n  Complexity distribution:")
    for r in complexity_dist:
        print(f"    {r['complexity']:<10} {r['cnt']:>5}")

    # Случайные примеры
    print(f"\n  Random sample ({n} mods):")
    samples = conn.execute(f"""
        SELECT t.mod_id, m.name, t.primary_function, t.fine_tags, t.role, t.processing_ms
        FROM mod_llm_tags t
        JOIN mods m ON m.id = t.mod_id
        ORDER BY RANDOM()
        LIMIT {n}
    """).fetchall()

    for s in samples:
        tags = json.loads(s["fine_tags"] or "[]")
        print(f"\n  [{s['name']}]")
        print(f"    Role: {s['role']}")
        print(f"    Function: {s['primary_function'][:100]}")
        print(f"    Tags: {', '.join(tags[:5])}")
        print(f"    Time: {s['processing_ms']}ms")

    conn.close()


def export_stats():
    """Экспортируем статистику в JSON для анализа."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    stats = {
        "total_enriched": conn.execute("SELECT COUNT(*) FROM mod_llm_tags").fetchone()[0],
        "total_mods": conn.execute("SELECT COUNT(*) FROM mods").fetchone()[0],
        "roles": {},
        "mechanics": {},
        "fine_tags": {},
    }

    # Топ roles
    for r in conn.execute("SELECT role, COUNT(*) as c FROM mod_llm_tags GROUP BY role ORDER BY c DESC").fetchall():
        stats["roles"][r["role"]] = r["c"]

    # Топ fine_tags (нужно распарсить JSON массивы)
    tag_counts = {}
    for r in conn.execute("SELECT fine_tags FROM mod_llm_tags WHERE fine_tags IS NOT NULL").fetchall():
        try:
            for tag in json.loads(r["fine_tags"]):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        except Exception:
            pass

    stats["fine_tags"] = dict(sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:50])

    out_path = Path("models/llm_enrichment_stats.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Stats exported → {out_path}")
    conn.close()


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Enrich mod database with LLM-extracted tags via Ollama",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check what model you have and test one mod
  python enrich_with_llm.py --dry-run

  # Process top 1000 mods (test run, ~1 hour on CPU)
  python enrich_with_llm.py --limit 1000

  # Process all unprocessed mods
  python enrich_with_llm.py --only-empty

  # Use different model
  python enrich_with_llm.py --model qwen2.5:3b --limit 500

  # Check quality after enrichment
  python enrich_with_llm.py --verify
        """
    )
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Ollama model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max mods to process (sorted by downloads)")
    parser.add_argument("--only-empty", action="store_true",
                        help="Only process mods not yet enriched")
    parser.add_argument("--min-downloads", type=int, default=0,
                        help="Skip mods with fewer downloads (e.g. 1000)")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help="Parallel requests to Ollama (1 = safe, 2 = if you have GPU)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print example prompt and exit")
    parser.add_argument("--verify", action="store_true",
                        help="Show quality stats and random samples, then exit")
    parser.add_argument("--export-stats", action="store_true",
                        help="Export tag statistics to JSON")

    args = parser.parse_args()

    if args.verify:
        verify_results(n=15)
        return

    if args.export_stats:
        export_stats()
        return

    asyncio.run(enrich_mods(
        model=args.model,
        only_empty=args.only_empty,
        limit=args.limit,
        concurrency=args.concurrency,
        min_downloads=args.min_downloads,
        dry_run=args.dry_run,
    ))


if __name__ == "__main__":
    main()