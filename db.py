"""SQLite schema and database helpers."""
import sqlite3
import json
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS mods (
    id              TEXT PRIMARY KEY,
    slug            TEXT,
    name            TEXT NOT NULL,
    description     TEXT,
    body            TEXT,
    categories      TEXT,
    client_side     TEXT,
    server_side     TEXT,
    downloads       INTEGER DEFAULT 0,
    follows         INTEGER DEFAULT 0,
    game_versions   TEXT,
    loaders         TEXT,
    license         TEXT,
    icon_url        TEXT,
    source_url      TEXT,
    date_created    TEXT,
    date_updated    TEXT
);

CREATE TABLE IF NOT EXISTS modpacks (
    id          TEXT PRIMARY KEY,
    slug        TEXT,
    name        TEXT NOT NULL,
    downloads   INTEGER DEFAULT 0,
    mod_count   INTEGER DEFAULT 0,
    date_updated TEXT
);

CREATE TABLE IF NOT EXISTS pack_mods (
    pack_id TEXT NOT NULL,
    mod_id  TEXT NOT NULL,
    PRIMARY KEY (pack_id, mod_id)
);

CREATE TABLE IF NOT EXISTS dependencies (
    from_mod_id TEXT NOT NULL,
    to_mod_id   TEXT NOT NULL,
    dep_type    TEXT NOT NULL,
    PRIMARY KEY (from_mod_id, to_mod_id, dep_type)
);

CREATE TABLE IF NOT EXISTS sync_log (
    entity_type TEXT NOT NULL,
    entity_id   TEXT NOT NULL,
    last_checked TEXT,
    etag        TEXT,
    PRIMARY KEY (entity_type, entity_id)
);

CREATE TABLE IF NOT EXISTS user_feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    mod_id      TEXT NOT NULL,
    action      TEXT NOT NULL,
    pack_context TEXT,
    timestamp   TEXT NOT NULL,
    vibe        TEXT
);

CREATE INDEX IF NOT EXISTS idx_feedback_mod ON user_feedback(mod_id);
CREATE INDEX IF NOT EXISTS idx_feedback_session ON user_feedback(session_id);
CREATE INDEX IF NOT EXISTS idx_pack_mods_mod ON pack_mods(mod_id);
CREATE INDEX IF NOT EXISTS idx_pack_mods_pack ON pack_mods(pack_id);
CREATE INDEX IF NOT EXISTS idx_deps_from ON dependencies(from_mod_id);
CREATE INDEX IF NOT EXISTS idx_deps_to ON dependencies(to_mod_id);
CREATE INDEX IF NOT EXISTS idx_mods_downloads ON mods(downloads DESC);
"""


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Get a database connection with optimized settings."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def get_db_context(db_path: Path = DB_PATH):
    """Context manager for database connections."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initialize database schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def upsert_mod(conn: sqlite3.Connection, mod: dict):
    """Insert or update a mod."""
    conn.execute("""
        INSERT INTO mods (
            id, slug, name, description, body,
            categories, client_side, server_side,
            downloads, follows, game_versions, loaders,
            license, icon_url, source_url, date_created, date_updated
        ) VALUES (
            :id, :slug, :name, :description, :body,
            :categories, :client_side, :server_side,
            :downloads, :follows, :game_versions, :loaders,
            :license, :icon_url, :source_url, :date_created, :date_updated
        )
        ON CONFLICT(id) DO UPDATE SET
            slug = excluded.slug,
            name = excluded.name,
            description = excluded.description,
            body = excluded.body,
            categories = excluded.categories,
            client_side = excluded.client_side,
            server_side = excluded.server_side,
            downloads = excluded.downloads,
            follows = excluded.follows,
            game_versions = excluded.game_versions,
            loaders = excluded.loaders,
            license = excluded.license,
            icon_url = excluded.icon_url,
            source_url = excluded.source_url,
            date_created = excluded.date_created,
            date_updated = excluded.date_updated
    """, {
        "id": mod["id"],
        "slug": mod.get("slug"),
        "name": mod.get("name", ""),
        "description": mod.get("description", ""),
        "body": mod.get("body", ""),
        "categories": json.dumps(mod.get("categories", [])),
        "client_side": mod.get("client_side"),
        "server_side": mod.get("server_side"),
        "downloads": mod.get("downloads", 0),
        "follows": mod.get("follows", 0),
        "game_versions": json.dumps(mod.get("game_versions", [])),
        "loaders": json.dumps(mod.get("loaders", [])),
        "license": mod.get("license"),
        "icon_url": mod.get("icon_url"),
        "source_url": mod.get("source_url"),
        "date_created": mod.get("date_created"),
        "date_updated": mod.get("date_updated"),
    })


def upsert_modpack(conn: sqlite3.Connection, pack: dict):
    """Insert or update a modpack."""
    conn.execute("""
        INSERT INTO modpacks (id, slug, name, downloads, mod_count, date_updated)
        VALUES (:id, :slug, :name, :downloads, :mod_count, :date_updated)
        ON CONFLICT(id) DO UPDATE SET
            slug = excluded.slug,
            name = excluded.name,
            downloads = excluded.downloads,
            mod_count = excluded.mod_count,
            date_updated = excluded.date_updated
    """, {
        "id": pack["id"],
        "slug": pack.get("slug"),
        "name": pack.get("name", ""),
        "downloads": pack.get("downloads", 0),
        "mod_count": pack.get("mod_count", 0),
        "date_updated": pack.get("date_updated"),
    })


def clear_pack_mods(conn: sqlite3.Connection, pack_id: str):
    """Remove all mod links for a pack."""
    conn.execute("DELETE FROM pack_mods WHERE pack_id = ?", (pack_id,))


def insert_pack_mod(conn: sqlite3.Connection, pack_id: str, mod_id: str):
    """Insert a pack-mod association."""
    conn.execute(
        "INSERT OR IGNORE INTO pack_mods (pack_id, mod_id) VALUES (?, ?)",
        (pack_id, mod_id)
    )


def insert_dependency(conn: sqlite3.Connection, from_id: str, to_id: str, dep_type: str):
    """Insert a dependency link."""
    conn.execute(
        "INSERT OR IGNORE INTO dependencies (from_mod_id, to_mod_id, dep_type) VALUES (?, ?, ?)",
        (from_id, to_id, dep_type)
    )


def get_mod_dependencies_recursive(conn: sqlite3.Connection, mod_id: str, dep_type: str = "required") -> set[str]:
    """Get all required dependencies for a mod, including transitive ones."""
    visited = set()
    queue = [mod_id]

    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)

        rows = conn.execute(
            "SELECT to_mod_id FROM dependencies WHERE from_mod_id = ? AND dep_type = ?",
            (current, dep_type)
        ).fetchall()
        for row in rows:
            dep_id = row["to_mod_id"]
            if dep_id not in visited:
                queue.append(dep_id)

    visited.discard(mod_id)
    return visited


def insert_feedback(conn: sqlite3.Connection, session_id: str, mod_id: str, action: str, pack_context: str = None, vibe: str = None):
    """Insert user feedback."""
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("""
        INSERT INTO user_feedback (session_id, mod_id, action, pack_context, timestamp, vibe)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, mod_id, action, pack_context, now, vibe))


def get_feedback_stats(conn: sqlite3.Connection) -> dict:
    """Get feedback statistics by action."""
    rows = conn.execute("""
        SELECT action, COUNT(*) as cnt
        FROM user_feedback
        GROUP BY action
    """).fetchall()
    return {r["action"]: r["cnt"] for r in rows}


def get_mod_feedback_scores(conn: sqlite3.Connection) -> dict[str, float]:
    """Compute mod scores from user feedback. Range: [-1.0, 1.0]"""
    rows = conn.execute("""
        SELECT mod_id,
               SUM(CASE WHEN action = 'accept' THEN 1 ELSE 0 END) as accepts,
               SUM(CASE WHEN action = 'reject' THEN 1 ELSE 0 END) as rejects
        FROM user_feedback
        GROUP BY mod_id
    """).fetchall()

    scores = {}
    for r in rows:
        total = r["accepts"] + r["rejects"]
        scores[r["mod_id"]] = (r["accepts"] - r["rejects"]) / (total + 1)
    return scores


def get_mod(conn: sqlite3.Connection, mod_id: str) -> dict | None:
    """Get a mod by ID."""
    row = conn.execute("SELECT * FROM mods WHERE id = ?", (mod_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    for field in ("categories", "game_versions", "loaders"):
        try:
            d[field] = json.loads(d[field] or "[]")
        except Exception:
            d[field] = []
    return d


def get_all_mods(conn: sqlite3.Connection) -> list[dict]:
    """Get all mods."""
    rows = conn.execute("SELECT * FROM mods").fetchall()
    result = []
    for row in rows:
        d = dict(row)
        for field in ("categories", "game_versions", "loaders"):
            try:
                d[field] = json.loads(d[field] or "[]")
            except Exception:
                d[field] = []
        result.append(d)
    return result


def get_pack_mods_matrix(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Get pack-mod associations."""
    rows = conn.execute("SELECT pack_id, mod_id FROM pack_mods").fetchall()
    return [(r["pack_id"], r["mod_id"]) for r in rows]


def get_stats(conn: sqlite3.Connection) -> dict:
    """Get database statistics."""
    return {
        "mods": conn.execute("SELECT COUNT(*) FROM mods").fetchone()[0],
        "modpacks": conn.execute("SELECT COUNT(*) FROM modpacks").fetchone()[0],
        "pack_mods": conn.execute("SELECT COUNT(*) FROM pack_mods").fetchone()[0],
        "dependencies": conn.execute("SELECT COUNT(*) FROM dependencies").fetchone()[0],
    }


def get_pack_mod_count(conn: sqlite3.Connection, pack_id: str) -> int:
    """Get the number of mods in a pack."""
    row = conn.execute("SELECT COUNT(*) FROM pack_mods WHERE pack_id = ?", (pack_id,)).fetchone()
    return row[0]


def update_pack_mod_count(conn: sqlite3.Connection, pack_id: str, count: int):
    """Update mod count for a pack."""
    conn.execute("UPDATE modpacks SET mod_count = ? WHERE id = ?", (count, pack_id))


def get_mods_updated_since(conn: sqlite3.Connection, since: str) -> list[dict]:
    """Get mods updated since a given timestamp."""
    rows = conn.execute("SELECT * FROM mods WHERE date_updated >= ?", (since,)).fetchall()
    result = []
    for row in rows:
        d = dict(row)
        for field in ("categories", "game_versions", "loaders"):
            try:
                d[field] = json.loads(d[field] or "[]")
            except Exception:
                d[field] = []
        result.append(d)
    return result


def update_sync_log(conn: sqlite3.Connection, entity_type: str, entity_id: str):
    """Update sync log for an entity."""
    now = datetime.now(timezone.utc).isoformat()
    conn.execute("""
        INSERT INTO sync_log (entity_type, entity_id, last_checked)
        VALUES (?, ?, ?)
        ON CONFLICT(entity_type, entity_id) DO UPDATE SET last_checked = excluded.last_checked
    """, (entity_type, entity_id, now))


def get_sync_log(conn: sqlite3.Connection, entity_type: str) -> dict:
    """Get sync log for an entity type."""
    rows = conn.execute(
        "SELECT entity_id, last_checked FROM sync_log WHERE entity_type = ?",
        (entity_type,)
    ).fetchall()
    return {r["entity_id"]: r["last_checked"] for r in rows}


if __name__ == "__main__":
    conn = init_db()
    stats = get_stats(conn)
    print(f"Database initialized: {DB_PATH}")
    print(f"Stats: {stats}")
    conn.close()
