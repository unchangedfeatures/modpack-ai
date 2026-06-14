from db import get_connection
from config import DB_PATH

conn = get_connection(DB_PATH)

enriched = conn.execute("SELECT COUNT(*) FROM mods WHERE body IS NOT NULL AND body != ''").fetchone()[0]
total = conn.execute("SELECT COUNT(*) FROM mods").fetchone()[0]
pack_mods = conn.execute("SELECT COUNT(*) FROM pack_mods").fetchone()[0]
deps = conn.execute("SELECT COUNT(*) FROM dependencies").fetchone()[0]

print(f"Enriched mods: {enriched}/{total}")
print(f"Pack-mod links: {pack_mods}")
print(f"Dependencies: {deps}")

sample = conn.execute("SELECT name, length(body) as blen FROM mods LIMIT 3").fetchall()
for s in sample:
    print(f"  Sample: {s[0]} (body len: {s[1]})")

conn.close()
