"""
train.py — trains the recommendation model and generates embeddings.
LLM-enriched version using data from enrich_with_llm.py.
"""

import argparse
import json
import pickle
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm

from config import (
    DB_PATH, MODELS_DIR, SENTENCE_MODEL, MAX_DESC_CHARS,
    MIN_PACK_MODS, MAX_PACK_MODS,
    ADDON_ASYMMETRY_THRESHOLD, PMI_COMPETITOR_THRESHOLD,
    NUM_ARCHETYPES,
)
from db import get_connection, get_all_mods, get_pack_mods_matrix, get_stats
from health import get_health_scores

ALS_MODEL_PATH      = MODELS_DIR / "als_model.npz"
ALS_CHECKPOINT_PATH = MODELS_DIR / "als_checkpoint.npz"
EMBEDDINGS_PATH     = MODELS_DIR / "embeddings.npy"
DEDUP_IDS_PATH      = MODELS_DIR / "dedup_mod_ids.json"
MAPPINGS_PATH       = MODELS_DIR / "mappings.pkl"
COOCCURRENCE_PATH   = MODELS_DIR / "cooccurrence.npy"
TRAINING_INFO_PATH  = MODELS_DIR / "training_info.json"
CHECKPOINT_PATH     = MODELS_DIR / "train_checkpoint.json"

STAGE_ORDER = [
    "loaded",
    "deduplicated",
    "matrix",
    "als",
    "cooccurrence",
    "graph",
    "final",
]


def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()[:8]
    except Exception:
        return "unknown"


def compute_embedding_quality(embeddings: np.ndarray) -> dict:
    n = embeddings.shape[0]
    if n > 1:
        sample_size = min(n, 1000)
        idx = np.random.choice(n, sample_size, replace=False)
        sample = embeddings[idx]
        sim = sample @ sample.T
        np.fill_diagonal(sim, 0)
        mask = sim != 0
        mean_sim = float(np.mean(sim[mask])) if mask.any() else 0.0
        max_sim  = float(np.max(sim))
    else:
        mean_sim = max_sim = 0.0
    norms = np.linalg.norm(embeddings, axis=1)
    return {
        "mean_similarity": mean_sim,
        "max_similarity":  max_sim,
        "embedding_dim":   embeddings.shape[1],
        "num_embeddings":  n,
        "mean_norm":       float(np.mean(norms)),
        "has_nan":         bool(np.isnan(embeddings).any()),
        "has_inf":         bool(np.isinf(embeddings).any()),
    }


def stage_rank(stage: str) -> int:
    try:
        return STAGE_ORDER.index(stage)
    except ValueError:
        return -1


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {"stage": "loaded"}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(path: Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_dedup_ids() -> list[str]:
    if not DEDUP_IDS_PATH.exists():
        return []
    with open(DEDUP_IDS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dedup_ids(mod_ids: list[str]):
    with open(DEDUP_IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(mod_ids, f, indent=2)


def filter_mods_by_ids(mods: list[dict], ids: list[str]) -> list[dict]:
    id_map = {m["id"]: m for m in mods}
    return [id_map[mid] for mid in ids if mid in id_map]


def get_device(use_gpu: bool) -> str:
    if not use_gpu:
        return "cpu"
    try:
        import torch
    except ImportError:
        print("  GPU requested but torch is unavailable; falling back to CPU.")
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    print("  GPU requested but no CUDA device found; falling back to CPU.")
    return "cpu"


def implicit_gpu_available() -> bool:
    try:
        import implicit
    except ImportError:
        return False
    try:
        import implicit.cuda
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
def load_data():
    print("[1/7] Loading data from DB...")
    conn = get_connection(DB_PATH)
    stats = get_stats(conn)
    print(f"  Mods: {stats['mods']}, Modpacks: {stats['modpacks']}, Links: {stats['pack_mods']}")
    if stats["mods"] == 0:
        raise RuntimeError("DB is empty — run collect.py first")
    if stats["pack_mods"] < 50:
        print("  ⚠ Very few pack→mod links. ALS will have weak signal.")
    mods = get_all_mods(conn)
    links = get_pack_mods_matrix(conn)
    conn.close()
    return mods, links


# ----------------------------------------------------------------------
# 1b. Load LLM enrichment
# ----------------------------------------------------------------------
def load_llm_enrichment() -> dict[str, dict]:
    """Load LLM tags from mod_llm_tags table."""
    try:
        conn = get_connection(DB_PATH)
        rows = conn.execute("""
            SELECT mod_id, primary_function, fine_tags, mechanics,
                   replaces_vanilla, conflicts_with_types, pairs_well_with,
                   complexity, player_facing, role
            FROM mod_llm_tags
        """).fetchall()
        conn.close()

        import json as _json
        result = {}
        for r in rows:
            def safe_json(s):
                try:
                    return _json.loads(s or "[]")
                except Exception:
                    return []

            result[r["mod_id"]] = {
                "primary_function":     r["primary_function"] or "",
                "fine_tags":            safe_json(r["fine_tags"]),
                "mechanics":            safe_json(r["mechanics"]),
                "replaces_vanilla":     safe_json(r["replaces_vanilla"]),
                "conflicts_with_types": safe_json(r["conflicts_with_types"]),
                "pairs_well_with":      safe_json(r["pairs_well_with"]),
                "complexity":           r["complexity"] or "medium",
                "player_facing":        bool(r["player_facing"]),
                "role":                 r["role"] or "",
            }
        if result:
            print(f"  LLM enrichment loaded: {len(result)} mods")
        else:
            print("  LLM enrichment: table empty or not found — skipping")
        return result
    except Exception as e:
        print(f"  LLM enrichment: not available ({e}) — skipping")
        return {}


# ----------------------------------------------------------------------
# 2. Embeddings (with LLM)
# ----------------------------------------------------------------------
def build_mod_embedding_text(mod: dict, llm: dict) -> str:
    name = mod.get("name", "")
    body = (mod.get("body") or "").strip()
    description = (mod.get("description") or "").strip()
    if len(body) > 100:
        desc_text = body[:MAX_DESC_CHARS]
    else:
        desc_text = description[:MAX_DESC_CHARS] or body[:MAX_DESC_CHARS]

    cats = mod.get("categories", [])
    if isinstance(cats, str):
        cats = [cats]
    loaders = mod.get("loaders", [])
    versions = mod.get("game_versions", [])
    versions_major = sorted({".".join(v.split(".")[:2]) for v in versions[:5]})

    primary_fn = llm.get("primary_function", "")
    fine_tags = llm.get("fine_tags", [])
    mechanics = llm.get("mechanics", [])
    llm_role = llm.get("role", "")
    replaces = llm.get("replaces_vanilla", [])

    parts = []
    if primary_fn:
        parts.append(f"Function: {primary_fn}")
    parts.append(f"Mod: {name}")
    if desc_text:
        parts.append(f"Description: {desc_text}")
    if fine_tags:
        parts.append(f"Specific features: {', '.join(fine_tags)}")
    if mechanics:
        parts.append(f"Game mechanics: {', '.join(mechanics)}")
    if llm_role:
        parts.append(f"Role: {llm_role}")
    if replaces:
        parts.append(f"Replaces vanilla: {', '.join(replaces)}")
    if cats:
        parts.append(f"Categories: {', '.join(cats)}")
    if loaders:
        parts.append(f"Loaders: {', '.join(loaders)}")
    if versions_major:
        parts.append(f"Versions: {', '.join(versions_major)}")
    return " | ".join(parts)


def generate_embeddings(mods: list[dict], llm_enrichment: dict = None) -> tuple[np.ndarray, object]:
    print("[2/7] Generating semantic embeddings...")
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(str(SENTENCE_MODEL))

    llm = llm_enrichment or {}
    llm_count = sum(1 for m in mods if m["id"] in llm)
    print(f"  LLM enrichment available for {llm_count}/{len(mods)} mods ({100*llm_count/max(len(mods),1):.0f}%)")

    texts = [build_mod_embedding_text(m, llm.get(m["id"], {})) for m in mods]
    embeddings = st_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    print(f"  Shape: {embeddings.shape}")
    return embeddings, st_model


def generate_category_embeddings(mappings: dict, st_model) -> dict:
    print("  Generating category embeddings...")
    all_cats = set()
    for cats in mappings["mod_categories"].values():
        all_cats.update(cats)
    if not all_cats:
        return {}
    sorted_cats = sorted(all_cats)
    texts = [f"Minecraft mod category: {c}" for c in sorted_cats]
    embs = st_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return dict(zip(sorted_cats, embs))


# ----------------------------------------------------------------------
# 3. Deduplication (slug/name based)
# ----------------------------------------------------------------------
def deduplicate_mods(mods: list[dict]) -> list[dict]:
    print("[3/6] Deduplicating mods (slug/name based)...")
    n = len(mods)
    downloads = {m["id"]: m.get("downloads", 0) for m in mods}
    slug_groups: dict[str, list[str]] = {}
    name_groups: dict[str, list[str]] = {}
    for m in mods:
        slug = (m.get("slug") or "").lower().strip()
        name = (m.get("name") or "").lower().strip()
        if slug:
            slug_groups.setdefault(slug, []).append(m["id"])
        if name:
            name_groups.setdefault(name, []).append(m["id"])
    to_remove = set()
    for slug, ids in slug_groups.items():
        if len(ids) > 1:
            keep = max(ids, key=lambda mid: downloads.get(mid, 0))
            for mid in ids:
                if mid != keep:
                    to_remove.add(mid)
    for name, ids in name_groups.items():
        if len(ids) > 1:
            keep = max(ids, key=lambda mid: downloads.get(mid, 0))
            for mid in ids:
                if mid != keep and mid not in to_remove:
                    to_remove.add(mid)
    kept = [m for m in mods if m["id"] not in to_remove]
    print(f"  Removed {len(to_remove)} duplicates. {n} → {len(kept)} mods")
    return kept


# ----------------------------------------------------------------------
# 4. Interaction matrix (with LLM mappings)
# ----------------------------------------------------------------------
def compute_popularity_score(downloads: int, follows: int) -> float:
    if downloads == 0 and follows == 0:
        return 0.5
    raw = np.log1p(downloads) + 0.5 * np.log1p(follows)
    return float(min(1.0, raw / 20.0))


def build_interaction_matrix(mods: list[dict], links: list[tuple], llm_enrichment: dict = None) -> tuple:
    print("[4/7] Building interaction matrix (IDF-weighted)...")
    mod_ids = [m["id"] for m in mods]
    mod_to_idx = {mid: i for i, mid in enumerate(mod_ids)}
    pack_ids_ordered = list(dict.fromkeys(p for p, _ in links))
    pack_to_idx = {pid: i for i, pid in enumerate(pack_ids_ordered)}
    total_packs = len(pack_ids_ordered)

    mod_popularity = {m["id"]: compute_popularity_score(m.get("downloads", 0), m.get("follows", 0)) for m in mods}

    packs_per_mod: dict[str, int] = {}
    pack_mod_lists: dict[str, set] = {}
    for pack_id, mod_id in links:
        if mod_id in mod_to_idx:
            packs_per_mod[mod_id] = packs_per_mod.get(mod_id, 0) + 1
            pack_mod_lists.setdefault(pack_id, set()).add(mod_id)

    mod_idf: dict[str, float] = {}
    for mid, count in packs_per_mod.items():
        if count > 0:
            mod_idf[mid] = np.log(total_packs / count)
        else:
            mod_idf[mid] = 0.0
    if mod_idf:
        idf_values = list(mod_idf.values())
        idf_min = np.percentile(idf_values, 5)
        idf_max = np.percentile(idf_values, 95)
        idf_range = idf_max - idf_min if idf_max > idf_min else 1.0
        for mid in mod_idf:
            mod_idf[mid] = max(0.0, min(1.0, (mod_idf[mid] - idf_min) / idf_range))

    rows, cols, data = [], [], []
    skipped = 0
    for pack_id, mod_id in links:
        if mod_id not in mod_to_idx:
            skipped += 1
            continue
        rows.append(mod_to_idx[mod_id])
        cols.append(pack_to_idx[pack_id])
        idf_weight = mod_idf.get(mod_id, 0.5)
        confidence = 10.0 * (0.3 + 0.7 * idf_weight)
        data.append(confidence)

    if not data:
        raise RuntimeError("Interaction matrix is empty — no pack→mod links found.")

    matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(mod_ids), len(pack_ids_ordered)),
        dtype=np.float32,
    )

    print("  Computing co-occurrence counts...")
    pack_mod_counts: dict[tuple, int] = {}
    for pack_mods_set in tqdm(pack_mod_lists.values(), desc="  Co-occurrence", unit="pack", leave=False):
        mods_list = list(pack_mods_set)
        for i, m1 in enumerate(mods_list):
            for m2 in mods_list[i + 1:]:
                key = (min(m1, m2), max(m1, m2))
                pack_mod_counts[key] = pack_mod_counts.get(key, 0) + 1
    pack_mod_counts = {k: v for k, v in pack_mod_counts.items() if v >= 2}
    print(f"  Co-occurrence pairs (2+ packs): {len(pack_mod_counts):,}")

    mod_categories_set = {m["id"]: set(m.get("categories", [])) for m in mods}
    category_compatibility: dict[tuple, int] = {}
    all_cats = sorted({c for cats in mod_categories_set.values() for c in cats})
    if all_cats:
        cat_to_idx_local = {c: i for i, c in enumerate(all_cats)}
        cat_rows, cat_cols = [], []
        for mod_idx, mid in enumerate(mod_ids):
            for cat in mod_categories_set.get(mid, set()):
                if cat in cat_to_idx_local:
                    cat_rows.append(mod_idx)
                    cat_cols.append(cat_to_idx_local[cat])
        if cat_rows:
            cat_mat = sp.csr_matrix(
                (np.ones(len(cat_rows), dtype=np.float32), (cat_rows, cat_cols)),
                shape=(len(mod_ids), len(all_cats)),
            )
            cat_cooc = (cat_mat.T @ cat_mat).tocoo()
            for i, j, v in zip(cat_cooc.row, cat_cooc.col, cat_cooc.data):
                if i <= j:
                    category_compatibility[(all_cats[i], all_cats[j])] = int(v)

    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    print(f"  Matrix: {matrix.shape}, nnz={matrix.nnz}, density={density:.4%}, skipped={skipped}")

    # Base mappings
    mappings = {
        "mod_ids":               mod_ids,
        "mod_to_idx":            mod_to_idx,
        "pack_ids":              pack_ids_ordered,
        "pack_to_idx":           pack_to_idx,
        "mod_names":             {m["id"]: m.get("name", "") for m in mods},
        "mod_slugs":             {m["id"]: m.get("slug", "") for m in mods},
        "mod_categories":        {m["id"]: m.get("categories", []) for m in mods},
        "mod_loaders":           {m["id"]: m.get("loaders", []) for m in mods},
        "mod_game_versions":     {m["id"]: m.get("game_versions", []) for m in mods},
        "mod_downloads":         {m["id"]: m.get("downloads", 0) for m in mods},
        "mod_follows":           {m["id"]: m.get("follows", 0) for m in mods},
        "mod_descriptions":      {m["id"]: (m.get("description") or m.get("body", ""))[:MAX_DESC_CHARS] for m in mods},
        "mod_client_side":       {m["id"]: m.get("client_side") for m in mods},
        "mod_server_side":       {m["id"]: m.get("server_side") for m in mods},
        "mod_icon_url":          {m["id"]: m.get("icon_url") for m in mods},
        "mod_source_url":        {m["id"]: m.get("source_url") for m in mods},
        "mod_date_updated":      {m["id"]: m.get("date_updated") for m in mods},
        "mod_popularity":        mod_popularity,
        "mod_idf":               mod_idf,
        "packs_per_mod":         packs_per_mod,
        "total_packs":           total_packs,
        "slug_to_idx":           {m.get("slug", ""): i for i, m in enumerate(mods) if m.get("slug")},
        "pack_mod_counts":       pack_mod_counts,
        "category_compatibility": category_compatibility,
    }

    # Health scores
    try:
        conn = get_connection(DB_PATH)
        mappings["mod_health"] = get_health_scores(conn)
        conn.close()
        print(f"  Health scores loaded: {len(mappings['mod_health'])} mods")
    except Exception:
        mappings["mod_health"] = {}

    # LLM enrichment mappings
    llm = llm_enrichment or {}
    if llm:
        mappings["mod_fine_tags"]       = {mid: llm[mid]["fine_tags"]       for mid in mod_ids if mid in llm}
        mappings["mod_mechanics"]       = {mid: llm[mid]["mechanics"]        for mid in mod_ids if mid in llm}
        mappings["mod_llm_role"]        = {mid: llm[mid]["role"]             for mid in mod_ids if mid in llm}
        mappings["mod_primary_fn"]      = {mid: llm[mid]["primary_function"] for mid in mod_ids if mid in llm}
        mappings["mod_replaces_vanilla"]= {mid: llm[mid]["replaces_vanilla"] for mid in mod_ids if mid in llm}
        mappings["mod_conflicts_types"] = {mid: llm[mid]["conflicts_with_types"] for mid in mod_ids if mid in llm}
        mappings["mod_pairs_with"]      = {mid: llm[mid]["pairs_well_with"]  for mid in mod_ids if mid in llm}
        mappings["mod_complexity"]      = {mid: llm[mid]["complexity"]       for mid in mod_ids if mid in llm}
        mappings["mod_player_facing"]   = {mid: llm[mid]["player_facing"]    for mid in mod_ids if mid in llm}

        # Inverted indices
        tag_to_mods: dict[str, list[str]] = {}
        for mid, tags in mappings["mod_fine_tags"].items():
            for tag in tags:
                tag_to_mods.setdefault(tag, []).append(mid)
        mappings["fine_tag_to_mods"] = tag_to_mods

        role_to_mods: dict[str, list[str]] = {}
        for mid, role in mappings["mod_llm_role"].items():
            if role:
                role_to_mods.setdefault(role, []).append(mid)
        mappings["llm_role_to_mods"] = role_to_mods

        print(f"  LLM mappings added: {len(llm)} mods, {len(tag_to_mods)} unique fine_tags")
    else:
        for key in ("mod_fine_tags", "mod_mechanics", "mod_llm_role", "mod_primary_fn",
                    "mod_replaces_vanilla", "mod_conflicts_types", "mod_pairs_with",
                    "mod_complexity", "mod_player_facing", "fine_tag_to_mods", "llm_role_to_mods"):
            mappings[key] = {}

    return matrix, mappings


# ----------------------------------------------------------------------
# 5. ALS training
# ----------------------------------------------------------------------
def apply_temporal_weights(matrix: sp.csr_matrix, mappings: dict, pack_ids: list[str]) -> sp.csr_matrix:
    print("  Applying temporal weights...")
    conn = get_connection(DB_PATH)
    try:
        rows = conn.execute("SELECT id, date_updated FROM modpacks").fetchall()
        date_map = {r["id"]: r["date_updated"] for r in rows if r["date_updated"]}
    except Exception:
        date_map = {}
    finally:
        conn.close()
    if not date_map:
        return matrix
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    pack_weights = np.ones(len(pack_ids), dtype=np.float32)
    for i, pid in enumerate(pack_ids):
        updated_str = date_map.get(pid)
        if updated_str:
            try:
                updated = datetime.fromisoformat(updated_str.replace("Z", "+00:00"))
                days_old = (now - updated).days
                pack_weights[i] = 0.5 + 0.5 * max(0.0, 1.0 - days_old / 730)
            except Exception:
                pass
    matrix = matrix.copy()
    matrix = matrix.multiply(pack_weights[np.newaxis, :])
    print(f"  Temporal weights applied: {np.mean(pack_weights):.3f} mean")
    return matrix


def add_hard_negatives(matrix: sp.csr_matrix, mappings: dict, negative_ratio: float = 0.1) -> sp.csr_matrix:
    print(f"  Adding hard negatives (ratio={negative_ratio})...")
    mod_ids = mappings["mod_ids"]
    mod_categories = mappings["mod_categories"]
    mod_downloads = mappings.get("mod_downloads", {})
    n_mods, n_packs = matrix.shape
    cooc_set = set()
    pack_mod_lists_local = {}
    for pack_id, mod_id in zip(
        [mappings["pack_ids"][c] for c in matrix.nonzero()[1]],
        [mod_ids[r] for r in matrix.nonzero()[0]]
    ):
        pack_mod_lists_local.setdefault(pack_id, set()).add(mod_id)
    for mod_set in pack_mod_lists_local.values():
        mods_list = list(mod_set)
        for i, m1 in enumerate(mods_list):
            for m2 in mods_list[i+1:]:
                cooc_set.add((min(m1, m2), max(m1, m2)))
    cat_to_mods: dict[str, list[tuple[int, int]]] = {}
    for i, mid in enumerate(mod_ids):
        dl = mod_downloads.get(mid, 0)
        for cat in mod_categories.get(mid, []):
            cat_to_mods.setdefault(cat, []).append((i, dl))
    rows, cols, data = [], [], []
    n_negatives = 0
    target_negatives = int(n_mods * n_packs * negative_ratio)
    rng = np.random.RandomState(42)
    for cat, mod_list in cat_to_mods.items():
        if len(mod_list) < 2:
            continue
        mod_list_sorted = sorted(mod_list, key=lambda x: x[1], reverse=True)
        for idx_a in range(min(20, len(mod_list_sorted))):
            if n_negatives >= target_negatives:
                break
            i, dl_a = mod_list_sorted[idx_a]
            for idx_b in range(idx_a+1, min(20, len(mod_list_sorted))):
                if n_negatives >= target_negatives:
                    break
                j, dl_b = mod_list_sorted[idx_b]
                m1_id, m2_id = mod_ids[i], mod_ids[j]
                pair = (min(m1_id, m2_id), max(m1_id, m2_id))
                if pair not in cooc_set:
                    pack_idx = rng.randint(0, n_packs)
                    rows.append(i)
                    cols.append(pack_idx)
                    weight = 0.05 + 0.1 * min(1.0, max(dl_a, dl_b) / 1_000_000)
                    data.append(weight)
                    n_negatives += 1
    if n_negatives > 0:
        neg_matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_mods, n_packs), dtype=np.float32)
        matrix = matrix + neg_matrix
        print(f"  Added {n_negatives} hard negatives ({len(rows)} total entries)")
    return matrix


def train_als(matrix: sp.csr_matrix, use_gpu: bool = False) -> tuple:
    print("[5/7] Training ALS model...")
    import implicit
    n_mods, n_packs = matrix.shape
    density = matrix.nnz / (n_mods * n_packs)
    if density < 0.001:
        factors, iterations, reg = 64, 40, 0.05
        print(f"  Very sparse (density={density:.5f}) → more iterations")
    elif density < 0.01:
        factors, iterations, reg = 64, 35, 0.08
    else:
        factors, iterations, reg = 48, 30, 0.10
    device = get_device(use_gpu)
    gpu_available = implicit_gpu_available() and device == "cuda"
    print(f"  use_gpu={use_gpu}, device={device}, implicit_gpu_available={gpu_available}")
    model = implicit.als.AlternatingLeastSquares(
        factors=factors,
        regularization=reg,
        iterations=iterations,
        use_gpu=gpu_available,
        calculate_training_loss=True,
        random_state=42,
    )
    print(f"  factors={factors}, iterations={iterations}, reg={reg}")
    model.fit(matrix, show_progress=True)
    diagnostics = {
        "factors": factors, "iterations": iterations, "regularization": reg,
        "matrix_shape": [n_mods, n_packs], "matrix_nnz": matrix.nnz, "density": density,
        "device": device, "gpu_enabled": gpu_available,
    }
    if hasattr(model, "training_loss"):
        diagnostics["training_loss_final"] = float(model.training_loss)
        print(f"  Training loss: {model.training_loss:.4f}")
    return model, diagnostics


def save_als(model, path: Path):
    np.savez(path, item_factors=model.item_factors, user_factors=model.user_factors)
    print(f"  ALS saved → {path}")


# ----------------------------------------------------------------------
# 6. Co‑occurrence matrix (vectorized)
# ----------------------------------------------------------------------
def compute_cooccurrence_matrix(item_factors: np.ndarray, mappings: dict) -> np.ndarray:
    print("[6/7] Computing co-occurrence matrix (vectorized)...")
    mod_ids = mappings["mod_ids"]
    n_full = len(mod_ids)
    n_als = item_factors.shape[0]
    if n_als < n_full:
        print(f"  Padding item_factors: {n_als} → {n_full} (adding zero rows for mods not in any pack)")
        pad = np.zeros((n_full - n_als, item_factors.shape[1]), dtype=item_factors.dtype)
        item_factors = np.vstack([item_factors, pad])
    n = n_full
    norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normalized = item_factors / norms
    cooc = (normalized @ normalized.T + 1.0) / 2.0
    np.fill_diagonal(cooc, 0)
    mod_categories = mappings.get("mod_categories", {})
    cat_lists = []
    for mid in mod_ids:
        cats = mod_categories.get(mid, [])
        if cats is None:
            cats = []
        elif isinstance(cats, str):
            cats = [cats]
        elif isinstance(cats, set):
            cats = sorted(cats)
        elif not isinstance(cats, list):
            try:
                cats = list(cats)
            except Exception:
                cats = [cats]
        cat_lists.append([str(c) for c in cats if c is not None])
    if any(cat_lists):
        mlb = MultiLabelBinarizer()
        cat_matrix = mlb.fit_transform(cat_lists).astype(np.float32)
        if cat_matrix.shape[0] == cooc.shape[0]:
            intersection = cat_matrix @ cat_matrix.T
            row_sums = cat_matrix.sum(axis=1, keepdims=True)
            union = row_sums + row_sums.T - intersection
            union = np.maximum(union, 1e-8)
            jaccard = intersection / union
            cat_bonus = (0.15 * jaccard).astype(np.float32)
            cooc = np.clip(cooc + cat_bonus, 0.0, 1.0)
    cooc = cooc.astype(np.float32)
    np.fill_diagonal(cooc, 0)
    if (cooc > 0).any():
        print(f"  Shape: {cooc.shape}, mean={cooc[cooc > 0].mean():.4f}")
    else:
        print(f"  Shape: {cooc.shape}")
    return cooc


# ----------------------------------------------------------------------
# 6b. Loader-aware co-occurrence
# ----------------------------------------------------------------------
def _infer_pack_loaders(mappings: dict, pack_mod_lists: dict) -> dict:
    mod_loaders = mappings.get("mod_loaders", {})
    pack_loaders = {}
    for pack_id, mod_ids in pack_mod_lists.items():
        loader_votes: dict[str, int] = {}
        for mid in mod_ids:
            for loader in mod_loaders.get(mid, []):
                loader = loader.lower()
                if loader in ("fabric", "quilt"):
                    loader_votes["fabric"] = loader_votes.get("fabric", 0) + 1
                elif loader in ("forge", "neoforge"):
                    loader_votes["forge"] = loader_votes.get("forge", 0) + 1
        if not loader_votes:
            pack_loaders[pack_id] = "mixed"
        else:
            pack_loaders[pack_id] = max(loader_votes, key=loader_votes.get)
    return pack_loaders


def _compute_loader_cooccurrence(mappings: dict, pack_mod_lists: dict, pack_loaders: dict) -> dict:
    mod_ids = mappings["mod_ids"]
    mod_to_idx = mappings["mod_to_idx"]
    n = len(mod_ids)
    loader_cooc = {"fabric": {}, "forge": {}, "mixed": {}}
    for pack_id, mod_ids_set in pack_mod_lists.items():
        loader = pack_loaders.get(pack_id, "mixed")
        mods_list = list(mod_ids_set)
        target = loader_cooc.get(loader, loader_cooc["mixed"])
        for i, m1 in enumerate(mods_list):
            for m2 in mods_list[i+1:]:
                key = (min(m1, m2), max(m1, m2))
                target[key] = target.get(key, 0) + 1
    loader_matrices = {}
    for loader, counts in loader_cooc.items():
        mat = np.zeros((n, n), dtype=np.float32)
        for (m1, m2), count in counts.items():
            i1 = mod_to_idx.get(m1)
            i2 = mod_to_idx.get(m2)
            if i1 is not None and i2 is not None:
                mat[i1, i2] = count
                mat[i2, i1] = count
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        mat = mat / row_sums
        loader_matrices[loader] = mat
        print(f"  Loader co-occurrence [{loader}]: {len(counts)} pairs, non-zero: {np.count_nonzero(mat)}")
    return loader_matrices


# ----------------------------------------------------------------------
# 7. Graph analysis
# ----------------------------------------------------------------------
def compute_centrality(mappings: dict) -> dict:
    print("[7/7] Computing centrality, addons, competitors...")
    n_filtered_packs = len(mappings["pack_ids"])
    packs_per_mod = mappings["packs_per_mod"]
    centrality = {}
    for mid in mappings["mod_ids"]:
        centrality[mid] = packs_per_mod.get(mid, 0) / max(n_filtered_packs, 1)
    top = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    names = mappings.get("mod_names", {})
    print("  Top-10 by centrality:")
    for mid, c in top:
        print(f"    {names.get(mid, mid)[:40]:<40} {c:.4f}")
    return centrality


def detect_anchor_mods_by_category(mappings: dict) -> dict[str, set]:
    centrality = mappings["centrality"]
    mod_categories = mappings["mod_categories"]
    all_cats = set()
    for cats in mod_categories.values():
        all_cats.update(cats)
    anchor_by_cat = {}
    for cat in all_cats:
        cat_centralities = []
        for mid, cent in centrality.items():
            if cat in mod_categories.get(mid, []):
                cat_centralities.append(cent)
        if len(cat_centralities) < 3:
            continue
        threshold = float(np.percentile(cat_centralities, 90))
        threshold = max(threshold, 0.02)
        anchors = {
            mid for mid, cent in centrality.items()
            if cat in mod_categories.get(mid, []) and cent >= threshold
        }
        if anchors:
            anchor_by_cat[cat] = anchors
            print(f"  Category '{cat}': threshold={threshold:.4f}, anchors={len(anchors)}")
    return anchor_by_cat


def detect_addon_of(mappings: dict, precomputed_cooc: dict) -> dict:
    print("  Detecting addon relationships...")
    addon_of = {}
    mod_pack_counts = mappings["packs_per_mod"]
    for (m1, m2), cooc_count in precomputed_cooc.items():
        packs_m1 = mod_pack_counts.get(m1, 1)
        packs_m2 = mod_pack_counts.get(m2, 1)
        p_m1_given_m2 = cooc_count / max(packs_m1, 1)
        p_m2_given_m1 = cooc_count / max(packs_m2, 1)
        if p_m1_given_m2 > ADDON_ASYMMETRY_THRESHOLD and p_m2_given_m1 < (1 - ADDON_ASYMMETRY_THRESHOLD):
            addon_of[m1] = m2
        elif p_m2_given_m1 > ADDON_ASYMMETRY_THRESHOLD and p_m1_given_m2 < (1 - ADDON_ASYMMETRY_THRESHOLD):
            addon_of[m2] = m1
    print(f"  Found {len(addon_of)} addon relationships")
    return addon_of


def detect_competitors(mappings: dict, precomputed_cooc: dict, centrality: dict) -> dict:
    print("  Detecting competitors...")
    competitor_of: dict[str, list[str]] = {}
    total_packs = mappings["total_packs"]
    packs_per_mod = mappings["packs_per_mod"]
    for (m1, m2), cooc_count in precomputed_cooc.items():
        packs_m1 = packs_per_mod.get(m1, 1)
        packs_m2 = packs_per_mod.get(m2, 1)
        p_m1 = packs_m1 / max(total_packs, 1)
        p_m2 = packs_m2 / max(total_packs, 1)
        p_both = cooc_count / max(total_packs, 1)
        if p_m1 == 0 or p_m2 == 0 or p_both == 0:
            continue
        pmi = np.log(p_both / (p_m1 * p_m2))
        if pmi < PMI_COMPETITOR_THRESHOLD:
            c1 = centrality.get(m1, 0)
            c2 = centrality.get(m2, 0)
            if c1 > 0.05 and c2 > 0.05:
                competitor_of.setdefault(m1, []).append(m2)
                competitor_of.setdefault(m2, []).append(m1)
    print(f"  Found {len(competitor_of)} mods with competitors")
    return competitor_of


def compute_pack_embeddings(mappings: dict, pack_mod_lists: dict, embeddings: np.ndarray = None) -> dict:
    print("  Computing pack embeddings...")
    mod_ids = mappings["mod_ids"]
    mod_to_idx = mappings["mod_to_idx"]
    mod_idf = mappings.get("mod_idf", {})
    pack_ids = mappings["pack_ids"]
    if embeddings is None:
        embeddings = np.load(EMBEDDINGS_PATH)
    embed_dim = embeddings.shape[1]
    idf_weights = np.zeros(len(mod_ids), dtype=np.float32)
    for i, mid in enumerate(mod_ids):
        idf_weights[i] = mod_idf.get(mid, 0.5)
    pack_embeddings = {}
    for pack_id in pack_ids:
        mod_set = pack_mod_lists.get(pack_id, set())
        if not mod_set:
            continue
        indices = []
        weights = []
        for mid in mod_set:
            idx = mod_to_idx.get(mid)
            if idx is not None:
                indices.append(idx)
                weights.append(idf_weights[idx])
        if not indices:
            continue
        weights = np.array(weights, dtype=np.float32)
        weights = weights / (weights.sum() + 1e-8)
        pack_emb = np.zeros(embed_dim, dtype=np.float32)
        for idx, w in zip(indices, weights):
            pack_emb += w * embeddings[idx]
        norm = np.linalg.norm(pack_emb)
        if norm > 0:
            pack_emb = pack_emb / norm
        pack_embeddings[pack_id] = pack_emb
    print(f"  Computed embeddings for {len(pack_embeddings)} packs (dim={embed_dim})")
    return pack_embeddings


def discover_pack_archetypes(mappings: dict, pack_mod_lists: dict, pack_loaders: dict = None) -> dict:
    from sklearn.cluster import MiniBatchKMeans
    print("[8/8] Discovering pack archetypes...")
    mod_ids = mappings["mod_ids"]
    mod_to_idx = mappings["mod_to_idx"]
    n_mods = len(mod_ids)
    if pack_loaders:
        loader_groups: dict[str, list[str]] = {}
        for pack_id in pack_mod_lists:
            loader = pack_loaders.get(pack_id, "mixed")
            loader_groups.setdefault(loader, []).append(pack_id)
    else:
        loader_groups = {"all": list(pack_mod_lists.keys())}
    all_archetypes = []
    all_pack_to_archetype = {}
    archetype_id_counter = 0
    for loader, loader_pack_ids in loader_groups.items():
        n_packs = len(loader_pack_ids)
        if n_packs < 4:
            continue
        rows, cols = [], []
        for i, pack_id in enumerate(loader_pack_ids):
            for mod_id in pack_mod_lists.get(pack_id, set()):
                j = mod_to_idx.get(mod_id)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        if not rows:
            continue
        data = np.ones(len(rows), dtype=np.float32)
        pack_mod_matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_packs, n_mods), dtype=np.float32)
        row_sums = np.array(pack_mod_matrix.sum(axis=1)).flatten()
        row_sums = np.maximum(row_sums, 1)
        pack_mod_matrix = sp.diags(1.0 / row_sums) @ pack_mod_matrix
        pack_mod_matrix = pack_mod_matrix.tocsr()
        n_clusters = min(NUM_ARCHETYPES, n_packs // 2)
        if n_clusters < 2:
            continue
        kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=256)
        labels = kmeans.fit_predict(pack_mod_matrix)
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            cluster_pack_ids = [loader_pack_ids[i] for i in range(n_packs) if mask[i]]
            if not cluster_pack_ids:
                continue
            row_indices = np.where(mask)[0]
            cluster_matrix = pack_mod_matrix[row_indices]
            mod_freq = np.array(cluster_matrix.mean(axis=0)).flatten()
            doc_freq = np.array((pack_mod_matrix > 0).sum(axis=0)).flatten()
            idf = np.log(n_packs / np.maximum(doc_freq, 1))
            tfidf = mod_freq * idf
            top_mod_indices = np.argsort(tfidf)[::-1][:20]
            top_mods = [
                {"mod_id": mod_ids[j], "name": mappings["mod_names"].get(mod_ids[j], ""), "score": float(tfidf[j])}
                for j in top_mod_indices if tfidf[j] > 0
            ]
            centroid = kmeans.cluster_centers_[cluster_id]
            cluster_vecs = pack_mod_matrix[row_indices]
            dists = np.linalg.norm(cluster_vecs.toarray() - centroid, axis=1)
            rep_idx = np.argmin(dists)
            rep_pack = cluster_pack_ids[rep_idx]
            top_cat_counts: dict[str, int] = {}
            for mod_info in top_mods[:10]:
                mid = mod_info["mod_id"]
                for cat in mappings["mod_categories"].get(mid, []):
                    top_cat_counts[cat] = top_cat_counts.get(cat, 0) + 1
            primary_cat = max(top_cat_counts, key=top_cat_counts.get) if top_cat_counts else "mixed"
            all_archetypes.append({
                "id": archetype_id_counter,
                "loader": loader,
                "name": primary_cat,
                "size": int(mask.sum()),
                "top_mods": top_mods,
                "representative_pack": rep_pack,
            })
            for pack_id in cluster_pack_ids:
                all_pack_to_archetype[pack_id] = archetype_id_counter
            archetype_id_counter += 1
    print(f"  Discovered {len(all_archetypes)} archetypes from {len(pack_mod_lists)} packs")
    for a in all_archetypes:
        print(f"    Archetype {a['id']} ({a['loader']}/{a['name']}): {a['size']} packs")
    return {"archetypes": all_archetypes, "pack_to_archetype": all_pack_to_archetype}


MECHANIC_KEYWORDS = {
    "lighting":    ["lighting", "shader", "shaders", "render", "dynamic lights", "lambdynlights"],
    "inventory":   ["inventory", "sorting", "stash", "backpack", "bundle"],
    "hud":         ["hud", "minimap", "journeymap", "xaero", "replay mod", "overlay"],
    "chat":        ["chat", "message", "communication", "emote"],
    "audio":       ["sound", "audio", "music", "ambient"],
    "crafting":    ["crafting", "recipe", "jei", "rei", "emi", "jeed"],
    "movement":    ["movement", "sprint", "climb", "swim", "elytra"],
    "world_edit":  ["world edit", "structure", "building", "placement"],
    "rendering":   ["render", "fps", "culling", "entity culling", "occlusion"],
    "storage":     ["storage", "crate", "barrel", "drawer", "silo"],
    "mining":      ["mining", "pickaxe", "drill", "excavation", "vein miner"],
}


def detect_mechanic_conflicts(mappings: dict) -> dict:
    print("  Detecting vanilla mechanic conflicts...")
    mod_ids = mappings["mod_ids"]
    mod_descriptions = mappings.get("mod_descriptions", {})
    mod_categories = mappings.get("mod_categories", {})
    mod_mechanics: dict[str, set[str]] = {}
    for mid in mod_ids:
        desc = (mod_descriptions.get(mid, "") or "").lower()
        cats = [c.lower() for c in mod_categories.get(mid, [])]
        text = desc + " " + " ".join(cats)
        mechanics = set()
        for mechanic, keywords in MECHANIC_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                mechanics.add(mechanic)
        mod_mechanics[mid] = mechanics
    mechanic_to_mods: dict[str, list[str]] = {}
    for mid, mechanics in mod_mechanics.items():
        for mechanic in mechanics:
            mechanic_to_mods.setdefault(mechanic, []).append(mid)
    conflict_of: dict[str, list[str]] = {}
    for mechanic, mods_in_mechanic in mechanic_to_mods.items():
        if len(mods_in_mechanic) > 1:
            for i, m1 in enumerate(mods_in_mechanic):
                for m2 in mods_in_mechanic[i+1:]:
                    conflict_of.setdefault(m1, []).append(m2)
                    conflict_of.setdefault(m2, []).append(m1)
    for mid in conflict_of:
        conflict_of[mid] = list(set(conflict_of[mid]))
    print(f"  Found {len(conflict_of)} mods with mechanic conflicts")
    return conflict_of


def derive_roles_from_clusters(mappings: dict) -> dict:
    print("  Deriving roles from co-occurrence clusters...")
    mod_ids = mappings["mod_ids"]
    mod_categories = mappings["mod_categories"]
    ROLE_CATEGORY_MAP = {
        "performance":  {"optimization"},
        "storage":      {"storage"},
        "food_farming": {"food", "farming"},
        "world":        {"world-generation", "biomes", "structures"},
        "combat":       {"combat"},
        "tech":         {"technology", "automation"},
        "magic":        {"magic"},
        "qol":          {"utility", "library"},
        "decoration":   {"decoration", "building"},
        "adventure":    {"adventure", "rpg", "exploration"},
    }
    mod_roles = {}
    for mid in mod_ids:
        cats = set(mod_categories.get(mid, []))
        assigned = False
        for role, role_cats in ROLE_CATEGORY_MAP.items():
            if cats & role_cats:
                mod_roles[mid] = role
                assigned = True
                break
        if not assigned:
            mod_roles[mid] = "core"
    return mod_roles


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train Modrinth recommendation model")
    parser.add_argument("--gpu", action="store_true", help="Use GPU when available for ALS training")
    parser.add_argument("--resume", action="store_true", help="Resume from the last saved checkpoint")
    parser.add_argument("--rebuild", action="store_true", help="Ignore checkpoints and rebuild from scratch")
    parser.add_argument("--skip-embeddings", action="store_true", dest="skip_embeddings",
                        help="Skip embedding generation and load existing embeddings.npy")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM enrichment (use only categories)")
    args = parser.parse_args()

    t_start = time.time()
    MODELS_DIR.mkdir(exist_ok=True)

    checkpoint = load_checkpoint(CHECKPOINT_PATH)
    if args.rebuild:
        checkpoint = {"stage": "loaded"}

    # Load data
    mods, links = load_data()

    # Load LLM enrichment (if not disabled)
    llm_enrichment = {}
    if not args.no_llm:
        llm_enrichment = load_llm_enrichment()
    else:
        print("  --no-llm: skipping LLM enrichment")

    # Deduplication
    if args.resume and checkpoint.get("stage") == "deduplicated":
        print("[2/7] Resuming: loading deduplicated mod list...")
        dedup_ids = load_dedup_ids()
        mods = filter_mods_by_ids(mods, dedup_ids)
        print(f"  {len(mods)} mods after dedup (loaded from checkpoint)")
    else:
        mods = deduplicate_mods(mods)
        save_dedup_ids([m["id"] for m in mods])
        save_checkpoint(CHECKPOINT_PATH, {"stage": "deduplicated", "timestamp": datetime.now().isoformat()})

    # Embeddings
    if args.skip_embeddings and EMBEDDINGS_PATH.exists():
        print(f"  --skip-embeddings: loading existing {EMBEDDINGS_PATH}", flush=True)
        embeddings = np.load(EMBEDDINGS_PATH)
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(str(SENTENCE_MODEL))
    else:
        embeddings, st_model = generate_embeddings(mods, llm_enrichment)
        np.save(EMBEDDINGS_PATH, embeddings)
        print(f"  Embeddings saved → {EMBEDDINGS_PATH}", flush=True)
        save_checkpoint(CHECKPOINT_PATH, {"stage": "embeddings", "timestamp": datetime.now().isoformat()})

    print("  Computing embedding quality...", flush=True)
    embedding_quality = compute_embedding_quality(embeddings)
    print(f"  Quality: mean_sim={embedding_quality['mean_similarity']:.4f}, norm={embedding_quality['mean_norm']:.4f}", flush=True)

    # Filter links
    print("[4/7] Filtering links...", flush=True)
    mod_id_set = {mod["id"] for mod in mods}
    links_filtered = [(p, m) for p, m in links if m in mod_id_set]
    print(f"  Links after mod filter: {len(links_filtered):,}", flush=True)

    conn = get_connection(DB_PATH)
    pack_mod_counts_db = {}
    for row in conn.execute("SELECT id, mod_count FROM modpacks").fetchall():
        pack_mod_counts_db[row["id"]] = row["mod_count"]
    conn.close()

    links_filtered = [
        (p, m) for p, m in links_filtered
        if pack_mod_counts_db.get(p, 999) >= MIN_PACK_MODS
        and pack_mod_counts_db.get(p, 0) <= MAX_PACK_MODS
    ]
    print(f"  Links after pack quality filter: {len(links_filtered):,}", flush=True)

    # Build interaction matrix (with LLM)
    print("[5/7] Building interaction matrix...", flush=True)
    matrix, mappings = build_interaction_matrix(mods, links_filtered, llm_enrichment=llm_enrichment)
    save_checkpoint(CHECKPOINT_PATH, {"stage": "matrix", "timestamp": datetime.now().isoformat()})
    print("  Matrix built.", flush=True)

    print("[5b/7] Applying temporal weights...", flush=True)
    matrix = apply_temporal_weights(matrix, mappings, mappings["pack_ids"])

    print("[5c/7] Generating category embeddings...", flush=True)
    mappings["category_embeddings"] = generate_category_embeddings(mappings, st_model)

    print("[6/7] Training ALS model...", flush=True)
    als_model, als_diagnostics = train_als(matrix, use_gpu=args.gpu)
    save_als(als_model, ALS_MODEL_PATH)
    save_checkpoint(CHECKPOINT_PATH, {"stage": "als", "timestamp": datetime.now().isoformat()})

    print("[7/7] Computing co-occurrence matrix...", flush=True)
    cooc = compute_cooccurrence_matrix(als_model.item_factors, mappings)
    np.save(COOCCURRENCE_PATH, cooc)
    print(f"  Co-occurrence saved → {COOCCURRENCE_PATH}")
    save_checkpoint(CHECKPOINT_PATH, {"stage": "cooccurrence", "timestamp": datetime.now().isoformat()})

    # ─────────────────────────────────────────────────────────────────────
    # Graph analysis
    # ─────────────────────────────────────────────────────────────────────
    centrality = compute_centrality(mappings)
    mappings["centrality"] = centrality                     # сохраняем РАНЬШЕ, чем вызываем detect_anchor...
    anchor_mods_by_category = detect_anchor_mods_by_category(mappings)

    pack_mod_lists = {}
    for pack_id, mod_id in links_filtered:
        pack_mod_lists.setdefault(pack_id, set()).add(mod_id)

    addon_of = detect_addon_of(mappings, mappings.get("pack_mod_counts", {}))
    competitor_of = detect_competitors(mappings, mappings.get("pack_mod_counts", {}), centrality)
    mod_roles = derive_roles_from_clusters(mappings)

    pack_loaders = _infer_pack_loaders(mappings, pack_mod_lists)
    loader_cooc = _compute_loader_cooccurrence(mappings, pack_mod_lists, pack_loaders)

    archetype_info = discover_pack_archetypes(mappings, pack_mod_lists, pack_loaders)
    mechanic_conflicts = detect_mechanic_conflicts(mappings)
    pack_embeddings = compute_pack_embeddings(mappings, pack_mod_lists, embeddings)
    pack_embeddings_serializable = {pid: emb.tolist() for pid, emb in pack_embeddings.items()}

    # Собираем все якоря в глобальное множество (для обратной совместимости)
    global_anchors = set().union(*anchor_mods_by_category.values())

    # Сохраняем всё в mappings
    mappings["anchor_mods"] = global_anchors
    mappings["anchor_mods_by_category"] = anchor_mods_by_category
    mappings["addon_of"] = addon_of
    mappings["competitor_of"] = competitor_of
    mappings["mod_roles"] = mod_roles
    mappings["pack_loaders"] = pack_loaders
    mappings["loader_cooccurrence"] = loader_cooc
    mappings["archetypes"] = archetype_info["archetypes"]
    mappings["pack_to_archetype"] = archetype_info["pack_to_archetype"]
    mappings["mechanic_conflicts"] = mechanic_conflicts
    mappings["pack_embeddings"] = pack_embeddings_serializable

    with open(MAPPINGS_PATH, "wb") as f:
        pickle.dump(mappings, f)
    print(f"  Mappings saved → {MAPPINGS_PATH}")

    elapsed = time.time() - t_start
    training_info = {
        "timestamp": datetime.now().isoformat(),
        "git_hash": get_git_hash(),
        "duration_seconds": elapsed,
        "data": {
            "final_mods": len(mappings["mod_ids"]),
            "modpacks": len(mappings["pack_ids"]),
            "pack_mod_links": len(links_filtered),
            "unique_mod_pairs": len(mappings["pack_mod_counts"]),
        },
        "matrix": {"shape": list(matrix.shape), "nnz": matrix.nnz},
        "embeddings": embedding_quality,
        "als": als_diagnostics,
        "graph": {
            "anchor_mods": len(global_anchors),
            "addon_relationships": len(addon_of),
            "modsWith_competitors": len(competitor_of),
        },
        "llm_enabled": bool(llm_enrichment),
    }

    with open(TRAINING_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(training_info, f, indent=2)

    save_checkpoint(CHECKPOINT_PATH, {"stage": "final", "timestamp": datetime.now().isoformat()})

    print(f"\n✅ Done in {elapsed:.1f}s")
    print(f"  Mods: {len(mappings['mod_ids'])}, Packs: {len(mappings['pack_ids'])}")
    print(f"  Pack→Mod links: {len(links_filtered)}")
    print(f"  ALS factors: {als_model.item_factors.shape}")
    print(f"  Global anchor mods: {len(global_anchors)}, Addons: {len(addon_of)}, Competitor pairs: {len(competitor_of)}")
    print(f"  Embedding quality: mean_sim={embedding_quality['mean_similarity']:.4f}")
    if llm_enrichment:
        print(f"  LLM enrichment used for {len(llm_enrichment)} mods")


if __name__ == "__main__":
    main()