"""
api.py — FastAPI server for the modpack recommender.

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health
    POST /recommend
    POST /recommend/mrpack
    POST /recommend/diff
    POST /recommend/diverse
    POST /alternatives/{mod_id}
    GET  /mod/{mod_id}
    GET  /search?q=...
    GET  /archetypes
"""

import hashlib
import json
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Directory where api.py lives — used to locate index.html
BASE_DIR = Path(__file__).parent

from config import API_HOST, API_PORT, DEFAULT_TOP_N, MAX_TOP_N, DB_PATH
from recommend import ModpackRecommender, UserPreferences, ModpackResult
from db import get_connection, insert_feedback, get_feedback_stats, get_mod_feedback_scores


class RecommendationCache:
    """LRU cache for recommendation results. Max 500 entries, 10min TTL."""

    def __init__(self, max_size: int = 500, ttl_seconds: int = 600):
        self.cache: OrderedDict[str, tuple[float, any]] = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl_seconds

    def _key(self, prefs: UserPreferences) -> str:
        raw = json.dumps({
            "vibes": sorted(prefs.vibes),
            "version": prefs.version_pref,
            "loader": prefs.loader_pref,
            "perf": prefs.performance,
            "size": prefs.pack_size,
            "seeds": sorted(prefs.seed_mods),
            "avoid": sorted(prefs.avoid_tags),
        }, sort_keys=True)
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, prefs: UserPreferences):
        key = self._key(prefs)
        if key in self.cache:
            ts, result = self.cache[key]
            if time.time() - ts < self.ttl:
                self.cache.move_to_end(key)
                return result
            else:
                del self.cache[key]
        return None

    def set(self, prefs: UserPreferences, result):
        key = self._key(prefs)
        self.cache[key] = (time.time(), result)
        self.cache.move_to_end(key)
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()

    def stats(self) -> dict:
        return {"size": len(self.cache), "max_size": self.max_size, "ttl": self.ttl}


rec_cache = RecommendationCache()


# ── App lifecycle ──────────────────────────────────────────────────────────

recommender: ModpackRecommender = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global recommender
    from config import MODELS_DIR
    try:
        recommender = ModpackRecommender.load(MODELS_DIR)
        print("✅ Recommender loaded successfully")
    except FileNotFoundError as e:
        print(f"⚠ Model files not found: {e}")
        print("  Run train.py first to generate model files.")
        recommender = None
    yield


app = FastAPI(
    title="Modpack AI",
    description="AI-assisted Minecraft modpack builder",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



# ── Serve the UI ───────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def serve_ui():
    html_path = BASE_DIR / "index.html"
    if not html_path.exists():
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="index.html not found next to api.py")
    from fastapi.responses import FileResponse
    return FileResponse(html_path, media_type="text/html")

# ── Request / response models ──────────────────────────────────────────────

class RecommendRequest(BaseModel):
    vibes:        list[str] = Field(default=[], description="e.g. ['tech', 'magic']")
    version_pref: str       = Field(default="any", description="'newer'|'older'|'any'|'1.20.1'")
    loader_pref:  str       = Field(default="fabric", description="'fabric'|'forge'|'any'")
    performance:  str       = Field(default="normal", description="'low_end'|'normal'|'strong'")
    pack_size:    str       = Field(default="small", description="'tiny'|'small'|'medium'|'large'")
    seed_mods:    list[str] = Field(default=[], description="Mod slugs or IDs to seed from")
    avoid_tags:   list[str] = Field(default=[], description="Vibes/categories to exclude")
    sub_prefs:    dict      = Field(default={})


class FeedbackRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier")
    mod_id: str = Field(..., description="Mod ID being rated")
    action: str = Field(..., description="'accept' | 'reject' | 'skip'")
    pack_context: list[str] = Field(default=[], description="Other mod IDs in the pack")
    vibe: str = Field(default="", description="User vibe when giving feedback")


class PackDiffRequest(BaseModel):
    vibes:        list[str] = Field(default=[])
    version_pref: str       = Field(default="any")
    loader_pref:  str       = Field(default="any")
    performance:  str       = Field(default="normal")
    pack_size:    str       = Field(default="small")
    remove_mods:  list[str] = Field(default=[], description="Mod IDs to remove from the pack")
    keep_mods:    list[str] = Field(default=[], description="Mod IDs to always keep")
    sub_prefs:    dict      = Field(default={})


class ModResponse(BaseModel):
    mod_id:       str
    name:         str
    slug:         str
    description:  str
    categories:   list[str]
    loaders:      list[str]
    game_versions: list[str]
    downloads:    int
    icon_url:     str | None
    source_url:   str | None
    role:         str
    reason:       str
    score:        float
    warnings:     list[str]


class RecommendResponse(BaseModel):
    title:       str
    subtitle:    str
    mods:        list[ModResponse]
    groups:      dict[str, list[ModResponse]]
    warnings:    list[dict]
    suggestions: list[dict]


# ── Endpoints ──────────────────────────────────────────────────────────────

def _check_model():
    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py first, then restart the server."
        )


def _mod_to_response(mod) -> ModResponse:
    return ModResponse(
        mod_id=mod.mod_id, name=mod.name, slug=mod.slug,
        description=mod.description, categories=mod.categories,
        loaders=mod.loaders, game_versions=mod.game_versions,
        downloads=mod.downloads, icon_url=mod.icon_url,
        source_url=mod.source_url, role=mod.role, reason=mod.reason,
        score=round(mod.score, 4), warnings=mod.warnings,
    )


def _result_to_response(result: ModpackResult) -> RecommendResponse:
    mods_resp = [_mod_to_response(m) for m in result.mods]
    groups_resp = {
        role: [_mod_to_response(m) for m in mods]
        for role, mods in result.groups.items()
    }
    return RecommendResponse(
        title=result.title, subtitle=result.subtitle,
        mods=mods_resp, groups=groups_resp,
        warnings=result.warnings, suggestions=result.suggestions,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": recommender is not None,
        "mod_count": len(recommender.mod_ids) if recommender else 0,
        "cache": rec_cache.stats(),
    }


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    """
    Submit user feedback for a mod recommendation.
    Used to improve future recommendations via online learning.
    """
    if req.action not in ("accept", "reject", "skip"):
        raise HTTPException(status_code=400, detail="action must be 'accept', 'reject', or 'skip'")

    conn = get_connection(DB_PATH)
    insert_feedback(
        conn,
        session_id=req.session_id,
        mod_id=req.mod_id,
        action=req.action,
        pack_context=json.dumps(req.pack_context) if req.pack_context else None,
        vibe=req.vibe if req.vibe else None,
    )
    conn.commit()
    conn.close()

    return {"status": "recorded", "action": req.action, "mod_id": req.mod_id}


@app.get("/feedback/stats")
def feedback_stats():
    """Get feedback statistics."""
    conn = get_connection(DB_PATH)
    stats = get_feedback_stats(conn)
    conn.close()
    return stats


@app.post("/cache/clear")
def clear_cache():
    rec_cache.clear()
    return {"status": "cleared"}


@app.get("/packs/{pack_id}/similar")
def get_similar_packs(pack_id: str, n: int = Query(default=5, le=20)):
    """Find packs similar to a given pack by embedding similarity."""
    _check_model()
    pack_embeddings = recommender.mappings.get("pack_embeddings", {})

    if pack_id not in pack_embeddings:
        raise HTTPException(status_code=404, detail="Pack not found in embeddings")

    target_emb = np.array(pack_embeddings[pack_id])
    similarities = []

    for pid, emb in pack_embeddings.items():
        if pid != pack_id:
            sim = float(np.dot(target_emb, np.array(emb)))
            similarities.append((pid, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)

    # Get pack info from DB
    conn = get_connection(DB_PATH)
    results = []
    for pid, sim in similarities[:n]:
        row = conn.execute("SELECT id, slug, name, downloads, mod_count FROM modpacks WHERE id = ?", (pid,)).fetchone()
        if row:
            results.append({
                "pack_id": row["id"],
                "slug": row["slug"],
                "name": row["name"],
                "downloads": row["downloads"],
                "mod_count": row["mod_count"],
                "similarity": round(sim, 4),
            })
    conn.close()

    return results


@app.get("/archetypes")
def get_archetypes():
    """Return discovered pack archetypes."""
    _check_model()
    archetypes = recommender.mappings.get("archetypes", [])
    # Clean up for response (remove centroid arrays)
    clean = []
    for a in archetypes:
        clean.append({
            "id": a["id"],
            "name": a["name"],
            "size": a["size"],
            "top_mods": a["top_mods"][:10],
        })
    return {"archetypes": clean}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    _check_model()
    loader = req.loader_pref
    if loader not in ("fabric", "forge", "quilt", "neoforge"):
        loader = "fabric"
    prefs = UserPreferences(
        vibes=req.vibes,
        version_pref=req.version_pref,
        loader_pref=req.loader_pref,
        performance=req.performance,
        pack_size=req.pack_size,
        seed_mods=req.seed_mods,
        avoid_tags=req.avoid_tags,
        sub_prefs=req.sub_prefs,
    )

    # Check cache
    cached = rec_cache.get(prefs)
    if cached is not None:
        return _result_to_response(cached)

    result = recommender.recommend(prefs)
    rec_cache.set(prefs, result)
    return _result_to_response(result)


@app.post("/recommend/diff", response_model=RecommendResponse)
def recommend_diff(req: PackDiffRequest):
    """
    Modify an existing pack: remove some mods, keep others, re-fill.
    Returns a new recommendation with removed mods excluded and replacements suggested.
    """
    _check_model()
    prefs = UserPreferences(
        vibes=req.vibes,
        version_pref=req.version_pref,
        loader_pref=req.loader_pref,
        performance=req.performance,
        pack_size=req.pack_size,
        seed_mods=req.keep_mods,
        avoid_tags=req.remove_mods,
        sub_prefs=req.sub_prefs,
    )
    result = recommender.recommend(prefs)
    return _result_to_response(result)


@app.post("/recommend/diverse")
def recommend_diverse(req: RecommendRequest, n: int = Query(default=3, le=5)):
    """
    Generate N diverse modpacks with the same theme but different core mods.
    """
    _check_model()
    prefs = UserPreferences(
        vibes=req.vibes,
        version_pref=req.version_pref,
        loader_pref=req.loader_pref,
        performance=req.performance,
        pack_size=req.pack_size,
        seed_mods=req.seed_mods,
        avoid_tags=req.avoid_tags,
        sub_prefs=req.sub_prefs,
    )
    results = recommender.recommend_diverse(prefs, n=n)
    return [_result_to_response(r) for r in results]


@app.post("/recommend/mrpack")
def recommend_mrpack(req: RecommendRequest):
    """
    Generate a .mrpack file from a recommendation request.
    Returns a downloadable zip file containing modrinth.index.json.
    """
    _check_model()
    prefs = UserPreferences(
        vibes=req.vibes,
        version_pref=req.version_pref,
        loader_pref=req.loader_pref,
        performance=req.performance,
        pack_size=req.pack_size,
        seed_mods=req.seed_mods,
        avoid_tags=req.avoid_tags,
        sub_prefs=req.sub_prefs,
    )
    result = recommender.recommend(prefs)

    # Build modrinth.index.json
    files = []
    for mod in result.mods:
        slug = mod.slug
        mod_id = mod.mod_id
        # Modrinth CDN URL pattern
        download_url = f"https://cdn.modrinth.com/data/{mod_id}/versions/latest/{slug}.jar"
        files.append({
            "path": f"mods/{slug}.jar",
            "hashes": {},
            "downloads": [download_url],
            "fileSize": 0,
            "env": {
                "client": "required",
                "server": "required",
            },
        })

    # Determine loader and version from preferences
    loader = req.loader_pref if req.loader_pref != "any" else "fabric"
    version = "1.20.1" if req.version_pref in ("any", "newer", "older") else req.version_pref

    modrinth_index = {
        "formatVersion": 1,
        "game": "minecraft",
        "versionId": f"modpack-ai-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "name": result.title,
        "summary": result.subtitle,
        "files": files,
        "dependencies": {
            "minecraft": version,
            f"{loader}-loader": "*",
        },
    }

    # Create zip in memory
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("modrinth.index.json", json.dumps(modrinth_index, indent=2))
    buf.seek(0)

    filename = f"{result.title.replace(' ', '_').lower()}.mrpack"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/alternatives/{mod_id}", response_model=list[ModResponse])
def get_alternatives(mod_id: str, n: int = Query(default=5, le=20)):
    _check_model()
    alts = recommender.find_alternatives(mod_id, n=n)
    return [_mod_to_response(m) for m in alts]


@app.get("/mod/{mod_id}")
def get_mod(mod_id: str):
    _check_model()
    explanation = recommender.explain_mod(mod_id)
    if not explanation.get("name"):
        raise HTTPException(status_code=404, detail="Mod not found")
    return explanation


@app.get("/cold-start/{mod_id}")
def cold_start_similar(mod_id: str, n: int = Query(default=10, le=30)):
    """
    Find similar mods to a new mod not in the trained model.
    Uses cold start embedding from description.
    """
    _check_model()
    emb = recommender.get_cold_start_embedding(mod_id)
    if emb is None:
        raise HTTPException(status_code=404, detail="Mod not found or no description available")

    similar = recommender.find_similar_to_embedding(emb, n=n)

    results = []
    for mid, score in similar:
        results.append({
            "mod_id": mid,
            "name": recommender.mappings["mod_names"].get(mid, mid),
            "slug": recommender.mappings["mod_slugs"].get(mid, ""),
            "description": recommender.mappings["mod_descriptions"].get(mid, "")[:120],
            "similarity": round(score, 4),
        })

    return results


@app.get("/search")
def search_mods(q: str = Query(..., min_length=1), limit: int = Query(default=10, le=50)):
    """Simple substring search over mod names and slugs."""
    _check_model()
    q_lower = q.lower()
    results = []
    names   = recommender.mappings["mod_names"]
    slugs   = recommender.mappings["mod_slugs"]
    descs   = recommender.mappings["mod_descriptions"]

    for mid in recommender.mod_ids:
        name = names.get(mid, "")
        slug = slugs.get(mid, "")
        if q_lower in name.lower() or q_lower in slug.lower():
            results.append({
                "mod_id": mid,
                "name": name,
                "slug": slug,
                "description": descs.get(mid, "")[:120],
                "categories": recommender.mappings["mod_categories"].get(mid, []),
                "loaders": recommender.mappings["mod_loaders"].get(mid, []),
                "downloads": recommender.mappings["mod_downloads"].get(mid, 0),
                "icon_url": recommender.mappings.get("mod_icon_url", {}).get(mid),
            })
        if len(results) >= limit:
            break

    results.sort(key=lambda x: x["downloads"], reverse=True)
    return results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=True)