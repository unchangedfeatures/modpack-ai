"""
recommend.py — Modpack recommendation engine.

This is the inference layer that sits between the trained model and the API/UI.
It converts user preferences (vibes, version, loader, performance budget) into
a ranked, grouped list of mods with human-readable reasons.

Usage:
    from recommend import ModpackRecommender
    rec = ModpackRecommender.load()
    result = rec.recommend(UserPreferences(
        vibes=["tech", "magic"],
        version_pref="newer",
        loader_pref="fabric",
        performance="low_end",
        pack_size="small",
        seed_mods=["sodium"],
        avoid=["hardcore"],
    ))
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from config import MODELS_DIR, EMBEDDINGS_PATH, MAPPINGS_PATH, DEFAULT_TOP_N, MAX_TOP_N, DB_PATH, MAX_DESC_CHARS
from db import get_connection, get_mod_dependencies_recursive

ALS_MODEL_PATH    = MODELS_DIR / "als_model.npz"
COOCCURRENCE_PATH = MODELS_DIR / "cooccurrence.npy"

# Dependency scoring thresholds
DEPENDENCY_SCORE_THRESHOLD = 0.5
CROSS_PORT_SIMILARITY_THRESHOLD = 0.92

# ── Domain knowledge ───────────────────────────────────────────────────────

# Map user-facing vibes to Modrinth category slugs
VIBE_TO_CATEGORIES = {
    "magic":      ["magic", "adventure", "rpg", "library"],
    "tech":       ["technology", "automation", "equipment", "utility"],
    "adventure":  ["adventure", "rpg", "exploration", "structures", "world-generation"],
    "vanilla+":   ["utility", "optimization", "decoration", "food", "storage"],
    "hardcore":   ["combat", "adventure", "challenging"],
    "cozy":       ["food", "decoration", "farming", "utility", "social"],
    "skyblock":   ["skyblock", "adventure", "automation", "technology"],
    "building":   ["decoration", "building", "utility"],
    "exploration":["world-generation", "structures", "adventure", "biomes"],
}

# Loader normalization
LOADER_ALIASES = {
    "fabric": ["fabric", "quilt"],
    "forge":  ["forge", "neoforge"],
    "quilt":  ["quilt", "fabric"],
    "neoforge":["neoforge", "forge"],
}

# Known library mods (should be hidden from recommendations, shown as dependencies)
LIBRARY_MODS = {
    "fabric-api", "fabricloader", "quilt-loader",
    "geckolib", "cloth-config", "cloth-api", "architectury",
    "mixinextras", "yet-another-config-lib-v3", "yet-another-config-lib-v2",
    "yacl", "forge-config-api-port", "neoforge", "forgeloader",
    "forgeconfigapiport", "commons", "commons-internal",
}

# Minecraft version groups (recent = 1.18+, older = <1.18)
NEWER_VERSIONS = {"1.21", "1.20", "1.19", "1.18"}
OLDER_VERSIONS = {"1.12", "1.16", "1.17", "1.7"}

# Known optimization/performance mods (client-side FPS boosters) - fallback
PERFORMANCE_MODS = {
    "sodium", "lithium", "phosphor", "iris", "starlight",
    "feather", "canary", "rubidium", "embeddium", "optifine",
    "ferritecore", "entityculling", "memoryleakfix",
    "immediatelyfast", "dynamiclights",
}

# Role categories for grouping the result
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

ROLE_LABELS = {
    "performance":  "Performance",
    "storage":      "Storage",
    "food_farming": "Food & Farming",
    "world":        "World & Exploration",
    "combat":       "Combat",
    "tech":         "Technology",
    "magic":        "Magic",
    "qol":          "Quality of Life",
    "decoration":   "Decoration",
    "adventure":    "Adventure",
    "core":         "Core",
}

# Pack size → target mod count
PACK_SIZE_TARGETS = {
    "tiny":   15,
    "small":  30,
    "medium": 60,
    "large":  100,
}

# Scoring weights (normalized to sum to 1.0)
SCORING_WEIGHTS = {
    "vibe":         0.30,   # category overlap with user vibes
    "semantic":     0.20,   # embedding similarity to vibe keywords
    "collaborative": 0.25,  # ALS co-occurrence with seed mods
    "popularity":   0.05,   # mild log-normalized boost
    "health":       0.05,   # GitHub health signals
    "feedback":     0.08,   # user accept/reject signals
    "freshness":    0.07,   # recently updated mods
}
# Verify: sum should be 1.0
assert abs(sum(SCORING_WEIGHTS.values()) - 1.0) < 1e-6, f"Weights sum to {sum(SCORING_WEIGHTS.values())}"


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class UserPreferences:
    vibes:        list[str] = field(default_factory=list)   # ["tech", "magic"]
    version_pref: str = "any"                               # "newer" | "older" | "any" | "1.20.1"
    loader_pref:  str = "fabric"                            # "fabric" | "forge" | "any"
    performance:  str = "normal"                            # "low_end" | "normal" | "strong"
    pack_size:    str = "small"                             # "tiny" | "small" | "medium" | "large"
    seed_mods:    list[str] = field(default_factory=list)   # mod slugs or IDs the user likes
    avoid_tags:   list[str] = field(default_factory=list)   # ["hardcore", "magic", ...]
    sub_prefs:    dict = field(default_factory=dict)        # {"tech": "create_style"} etc.


@dataclass
class RecommendedMod:
    mod_id:      str
    name:        str
    slug:        str
    description: str
    categories:  list[str]
    loaders:     list[str]
    game_versions: list[str]
    downloads:   int
    icon_url:    Optional[str]
    source_url:  Optional[str]
    role:        str           # role bucket name
    reason:      str           # human-readable explanation
    score:       float         # internal ranking score (not shown to user)
    warnings:    list[str] = field(default_factory=list)


@dataclass
class ModpackResult:
    title:        str
    subtitle:     str
    mods:         list[RecommendedMod]
    groups:       dict[str, list[RecommendedMod]]   # role → mods
    warnings:     list[dict]    # {type, message, mod_ids}
    suggestions:  list[dict]    # missing role suggestions
    preferences:  UserPreferences


# ── Recommender ────────────────────────────────────────────────────────────

class ModpackRecommender:

    def __init__(
        self,
        item_factors:   np.ndarray,
        embeddings:     np.ndarray,
        cooccurrence:   np.ndarray,
        mappings:       dict,
    ):
        self.item_factors  = item_factors    # (n_mods, factors)
        self.embeddings    = embeddings      # (n_mods, 384) L2-normalized
        self.cooccurrence  = cooccurrence    # (n_mods, n_mods)
        self.mappings      = mappings
        self.mod_ids       = mappings["mod_ids"]
        self.mod_to_idx    = mappings["mod_to_idx"]
        self._n            = len(self.mod_ids)

        # Поддержка категориальных якорей
        self.anchor_mods_global = self.mappings.get("anchor_mods", set())
        self.anchor_mods_by_cat = self.mappings.get("anchor_mods_by_category", {})

        # Dependency scores: mod_id → [0.0, 1.0]
        self._dependency_scores = mappings.get("dependency_scores", {})

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "ModpackRecommender":
        als_path  = models_dir / "als_model.npz"
        cooc_path = models_dir / "cooccurrence.npy"

        als_data = np.load(als_path)
        item_factors = als_data["item_factors"]

        embeddings   = np.load(EMBEDDINGS_PATH)
        cooccurrence = np.load(cooc_path)

        with open(MAPPINGS_PATH, "rb") as f:
            mappings = pickle.load(f)

        # Load dependency graph and compute scores
        try:
            conn = get_connection(DB_PATH)
            from db import get_mod_feedback_scores
            mappings["mod_feedback_scores"] = get_mod_feedback_scores(conn)

            # Compute dependency scores from graph
            dependency_scores = cls._compute_dependency_scores_from_db(
                conn,
                mappings["mod_ids"],
                mappings["mod_categories"],
                mappings.get("pack_to_archetype", {}),
            )
            mappings["dependency_scores"] = dependency_scores

            conn.close()
            if mappings["mod_feedback_scores"]:
                print(f"  Loaded {len(mappings['mod_feedback_scores'])} feedback scores")
            if dependency_scores:
                print(f"  Computed dependency scores for {len(dependency_scores)} mods")
        except Exception as e:
            print(f"  Warning: Could not load dependency graph: {e}")
            mappings["mod_feedback_scores"] = {}
            mappings["dependency_scores"] = {}

        print(f"Model loaded: {len(mappings['mod_ids'])} mods, factors={item_factors.shape[1]}")
        return cls(item_factors, embeddings, cooccurrence, mappings)

    @staticmethod
    def _compute_dependency_scores_from_db(
        conn,
        mod_ids: list[str],
        mod_categories: dict[str, list[str]],
        pack_to_archetype: dict[str, str],
    ) -> dict[str, float]:
        """
        Compute dependency scores [0.0, 1.0] for all mods using three signals:
        - Signal 1: Modrinth "library" category (weight 0.5)
        - Signal 2: Dependency graph ratio (weight 0.35)
        - Signal 3: Vibe variance across archetypes (weight 0.15)
        """
        scores = {}

        # Load incoming/outgoing dependency counts
        incoming = {}
        outgoing = {}

        rows = conn.execute("""
            SELECT to_mod_id, COUNT(*) as cnt
            FROM dependencies WHERE dep_type = 'required'
            GROUP BY to_mod_id
        """).fetchall()
        for row in rows:
            incoming[row["to_mod_id"]] = row["cnt"]

        rows = conn.execute("""
            SELECT from_mod_id, COUNT(*) as cnt
            FROM dependencies WHERE dep_type = 'required'
            GROUP BY from_mod_id
        """).fetchall()
        for row in rows:
            outgoing[row["from_mod_id"]] = row["cnt"]

        # Compute 95th percentile of ratio for normalization
        ratios = []
        for mod_id in mod_ids:
            inc = incoming.get(mod_id, 0)
            out = outgoing.get(mod_id, 0)
            ratio = inc / max(out + 1, 1)
            ratios.append(ratio)

        if ratios:
            percentile_95 = np.percentile(ratios, 95)
            if percentile_95 == 0:
                percentile_95 = 1.0
        else:
            percentile_95 = 1.0

        # Build archetype presence for vibe variance signal
        archetype_presence = {}
        if pack_to_archetype:
            # mod_id → set of archetypes it appears in
            mod_archetypes = {}
            for pack_id, arch in pack_to_archetype.items():
                rows = conn.execute(
                    "SELECT mod_id FROM pack_mods WHERE pack_id = ?",
                    (pack_id,)
                ).fetchall()
                for row in rows:
                    mid = row["mod_id"]
                    if mid not in mod_archetypes:
                        mod_archetypes[mid] = set()
                    mod_archetypes[mid].add(arch)

            # Normalize to probability distribution
            unique_archetypes = set(pack_to_archetype.values())
            n_arch = len(unique_archetypes) if unique_archetypes else 1

            for mid in mod_ids:
                archs = mod_archetypes.get(mid, set())
                if archs and n_arch > 1:
                    dist = np.zeros(n_arch, dtype=np.float32)
                    arch_list = sorted(unique_archetypes)
                    for i, arch in enumerate(arch_list):
                        dist[i] = 1.0 if arch in archs else 0.0
                    dist /= max(dist.sum(), 1)
                    variance = float(np.std(dist))
                else:
                    variance = 1.0
                archetype_presence[mid] = variance

        # Compute scores for each mod
        for mod_id in mod_ids:
            # Signal 1: Library category (0.5 weight)
            cats = mod_categories.get(mod_id, [])
            lib_signal = 0.5 if "library" in cats else 0.0

            # Signal 2: Dependency graph ratio (0.35 weight)
            inc = incoming.get(mod_id, 0)
            out = outgoing.get(mod_id, 0)
            ratio = inc / max(out + 1, 1)
            normalized_ratio = min(ratio / percentile_95, 1.0)
            graph_signal = 0.35 * normalized_ratio

            # Signal 3: Vibe variance (0.15 weight)
            variance = archetype_presence.get(mod_id, 1.0)
            vibe_signal = 0.15 * max(0.0, 1.0 - min(variance * 4, 1.0))

            final_score = lib_signal + graph_signal + vibe_signal
            scores[mod_id] = float(np.clip(final_score, 0.0, 1.0))

        return scores

    # ── Helper: get relevant anchors for user vibes ────────────────────────
    def _get_relevant_anchors(self, prefs: UserPreferences) -> set[str]:
        """
        Returns set of mod IDs that are anchor mods in categories matching user's vibes.
        Falls back to global anchor set if category-specific anchors not available.
        """
        if not self.anchor_mods_by_cat:
            return self.anchor_mods_global

        target_cats = set()
        for vibe in prefs.vibes:
            target_cats.update(VIBE_TO_CATEGORIES.get(vibe.lower(), []))

        relevant = set()
        for cat in target_cats:
            relevant.update(self.anchor_mods_by_cat.get(cat, set()))
        return relevant

    # ── Public API ─────────────────────────────────────────────────────────

    def recommend(self, prefs: UserPreferences) -> ModpackResult:
        target = PACK_SIZE_TARGETS.get(prefs.pack_size, 30)

        # 1. Score every mod
        scores = self._compute_scores(prefs)

        # 2. Apply hard filters (loader, version, avoid)
        mask = self._build_filter_mask(prefs)
        scores = scores * mask

        # 3. Apply performance filter for low-end
        if prefs.performance == "low_end":
            scores = self._apply_lowend_filter(scores)

        # 4. Pick top candidates (oversample then trim)
        candidates = self._select_candidates(scores, target * 3)

        # 5. Remove duplicate roles and trim to target
        final_mods = self._deduplicate_roles(candidates, target, prefs)

        # 6. Resolve competitor conflicts
        final_mods = self._resolve_competitors(final_mods)

        # 6b. Deduplicate cross-loader ports (e.g., create vs create-fabric)
        final_mods = self._dedup_cross_loader_ports(final_mods, prefs.loader_pref)

        # 7. Pull addons for selected anchor mods
        final_mods = self._pull_addons(final_mods, prefs)

        # 7b. Pull required dependencies from db (respects loader preference)
        final_mods = self._pull_dependencies(final_mods, prefs.loader_pref)

        # 8. Always inject performance mods for low-end builds
        if prefs.performance == "low_end":
            final_mods = self._inject_performance_mods(final_mods, prefs)

        # 9. Build RecommendedMod objects with reasons
        result_mods = [self._build_mod_object(mid, score, prefs) for mid, score in final_mods]

        # 10. Detect warnings and suggestions
        warnings    = self._detect_warnings(result_mods)
        suggestions = self._detect_missing_roles(result_mods, prefs)

        # 11. Group by role
        groups = self._group_by_role(result_mods)

        title, subtitle = self._generate_title(prefs, result_mods)

        return ModpackResult(
            title=title,
            subtitle=subtitle,
            mods=result_mods,
            groups=groups,
            warnings=warnings,
            suggestions=suggestions,
            preferences=prefs,
        )

    def find_alternatives(self, mod_id: str, n: int = 5) -> list[RecommendedMod]:
        """Find mods similar to a given mod_id (for the Replace flow)."""
        idx = self.mod_to_idx.get(mod_id)
        if idx is None:
            return []

        scores = self.cooccurrence[idx].copy()
        scores[idx] = 0  # exclude self

        top_idxs = np.argsort(scores)[::-1][:n * 2]
        results = []
        for i in top_idxs:
            if len(results) >= n:
                break
            mid = self.mod_ids[i]
            results.append(self._build_mod_object(mid, float(scores[i]), UserPreferences()))

        return results

    def explain_mod(self, mod_id: str) -> dict:
        """Return a short structured explanation of what a mod does."""
        cats   = self.mappings["mod_categories"].get(mod_id, [])
        name   = self.mappings["mod_names"].get(mod_id, mod_id)
        desc   = self.mappings["mod_descriptions"].get(mod_id, "")
        dl     = self.mappings["mod_downloads"].get(mod_id, 0)
        role   = self._assign_role(cats)
        return {
            "name": name, "role": role, "categories": cats,
            "description": desc, "downloads": dl,
            "role_label": ROLE_LABELS.get(role, role.title()),
        }

    # ── Scoring ────────────────────────────────────────────────────────────

    def _compute_scores(self, prefs: UserPreferences) -> np.ndarray:
        """
        Multi-signal scoring with normalized weights (sum = 1.0).
        Weights defined in SCORING_WEIGHTS constant.
        """
        n = self._n
        scores = np.zeros(n, dtype=np.float32)
        W = SCORING_WEIGHTS

        # ── Vibe score ─────────────────────────────────────────────────────
        if prefs.vibes:
            target_cats = set()
            for vibe in prefs.vibes:
                target_cats.update(VIBE_TO_CATEGORIES.get(vibe.lower(), []))

            for i, mid in enumerate(self.mod_ids):
                mod_cats = set(self.mappings["mod_categories"].get(mid, []))
                if mod_cats and target_cats:
                    overlap = len(mod_cats & target_cats) / max(len(mod_cats | target_cats), 1)
                    scores[i] += W["vibe"] * overlap

        # ── Semantic score via category embeddings ─────────────────────────
        cat_embeddings = self.mappings.get("category_embeddings", {})
        if cat_embeddings and prefs.vibes:
            vibe_embs = []
            for vibe in prefs.vibes:
                cats = VIBE_TO_CATEGORIES.get(vibe.lower(), [])
                for cat in cats:
                    if cat in cat_embeddings:
                        vibe_embs.append(cat_embeddings[cat])

            if vibe_embs:
                target_emb = np.mean(vibe_embs, axis=0)
                target_emb /= (np.linalg.norm(target_emb) + 1e-8)
                sem_scores = self.embeddings @ target_emb
                scores += W["semantic"] * np.clip(sem_scores, 0, 1)

        # ── Collaborative: ALS similarity to seed mods ────────────────────
        seed_indices = []
        for slug_or_id in prefs.seed_mods:
            idx = self._find_mod_idx(slug_or_id)
            if idx is not None:
                seed_indices.append(idx)

        if seed_indices:
            loader_matrices = self.mappings.get("loader_cooccurrence", {})
            preferred_loader = prefs.loader_pref if prefs.loader_pref != "any" else None

            if preferred_loader and preferred_loader in loader_matrices:
                cooc_loader = loader_matrices[preferred_loader]
                cooc_scores = cooc_loader[seed_indices].mean(axis=0)
                scores += W["collaborative"] * cooc_scores
            else:
                cooc_scores = self.cooccurrence[seed_indices].mean(axis=0)
                scores += W["collaborative"] * cooc_scores

        # ── Popularity mild boost ──────────────────────────────────────────
        pop = np.array([self.mappings["mod_popularity"].get(mid, 0.5) for mid in self.mod_ids], dtype=np.float32)
        scores += W["popularity"] * pop

        # ── Health score (GitHub signals) ────────────────────────────────
        health_map = self.mappings.get("mod_health", {})
        if health_map:
            health = np.array([health_map.get(mid, 0.5) for mid in self.mod_ids], dtype=np.float32)
            scores += W["health"] * health

        # ── User feedback score ────────────────────────────────────────
        feedback_scores = self.mappings.get("mod_feedback_scores", {})
        if feedback_scores:
            fb = np.array([feedback_scores.get(mid, 0.0) for mid in self.mod_ids], dtype=np.float32)
            scores += W["feedback"] * np.clip(fb, -1.0, 1.0)

        # ── Freshness score ───────────────────────────────────────────────
        date_updated_map = self.mappings.get("mod_date_updated", {})
        freshness = self._compute_freshness(date_updated_map)
        scores += W["freshness"] * freshness

        return scores

    def _compute_freshness(self, date_updated_map: dict) -> np.ndarray:
        """Precompute freshness scores for all mods (cached per call)."""
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        n = self._n
        freshness = np.zeros(n, dtype=np.float32)

        for i, mid in enumerate(self.mod_ids):
            updated_str = date_updated_map.get(mid)
            if updated_str:
                try:
                    updated = datetime.fromisoformat(updated_str.replace("Z", "+00:00"))
                    days_old = (now - updated).days
                    freshness[i] = max(0.0, 1.0 - days_old / 730)
                except Exception:
                    freshness[i] = 0.3
            else:
                freshness[i] = 0.3

        return freshness

    # ── Filtering ──────────────────────────────────────────────────────────

    def _build_filter_mask(self, prefs: UserPreferences) -> np.ndarray:
        """Build filter mask for hard constraints (loader, version, avoid tags, library mods)."""
        mask = np.ones(self._n, dtype=np.float32)

        # Loader filter: force fabric if "any" is selected (never mix fabric + forge)
        loader_pref = prefs.loader_pref if prefs.loader_pref != "any" else "fabric"
        if loader_pref:
            accepted_set = set(LOADER_ALIASES.get(loader_pref, [loader_pref]))
            for i, mid in enumerate(self.mod_ids):
                mod_loaders = self.mappings["mod_loaders"].get(mid, [])
                if mod_loaders and not accepted_set.intersection(mod_loaders):
                    mask[i] = 0.0

        # Version filter
        if prefs.version_pref not in ("any", "idc"):
            if prefs.version_pref == "newer":
                target_versions = NEWER_VERSIONS
                penalty = 0.2
            elif prefs.version_pref == "older":
                target_versions = OLDER_VERSIONS
                penalty = 0.2
            else:
                target_versions = {".".join(prefs.version_pref.split(".")[:2])}
                penalty = 0.1

            for i, mid in enumerate(self.mod_ids):
                mod_versions = self.mappings["mod_game_versions"].get(mid, [])
                if mod_versions:
                    major_versions = {".".join(v.split(".")[:2]) for v in mod_versions}
                    if not (major_versions & target_versions):
                        mask[i] *= penalty

        # Avoid-tag filter
        if prefs.avoid_tags:
            avoid_cats = set()
            for avoid in prefs.avoid_tags:
                avoid_cats.update(VIBE_TO_CATEGORIES.get(avoid.lower(), [avoid.lower()]))
            for i, mid in enumerate(self.mod_ids):
                mod_cats = set(self.mappings["mod_categories"].get(mid, []))
                if mod_cats & avoid_cats:
                    mask[i] = 0.0

        # Library mod filter: hide library mods from main recommendations
        for i, mid in enumerate(self.mod_ids):
            if mid in LIBRARY_MODS or mid.replace("-", "_") in LIBRARY_MODS:
                mask[i] = 0.0

        return mask

    def _apply_lowend_filter(self, scores: np.ndarray) -> np.ndarray:
        """Penalize heavy mods for low-end PC builds."""
        heavy_cats = {"world-generation", "biomes", "structures"}
        for i, mid in enumerate(self.mod_ids):
            cats = set(self.mappings["mod_categories"].get(mid, []))
            if cats & heavy_cats:
                scores[i] *= 0.5
        return scores

    # ── Selection & grouping ───────────────────────────────────────────────

    def _select_candidates(self, scores: np.ndarray, n: int) -> list[tuple[str, float]]:
        top_idxs = np.argsort(scores)[::-1][:n]
        return [(self.mod_ids[i], float(scores[i])) for i in top_idxs if scores[i] > 0]

    def _deduplicate_roles(
        self,
        candidates: list[tuple[str, float]],
        target: int,
        prefs: UserPreferences,
    ) -> list[tuple[str, float]]:
        """
        Ensure role diversity: don't pick 10 magic mods and 0 QoL.
        Applies a diminishing return when too many mods fill the same role.
        Skip pure dependency mods (score >= threshold) — they'll be added via _pull_dependencies.
        """
        role_counts: dict[str, int] = {}
        MAX_PER_ROLE = max(3, target // 5)
        result = []

        for mid, score in candidates:
            if len(result) >= target:
                break
            # Skip pure dependencies — they'll be pulled automatically
            dep_score = self._dependency_scores.get(mid, 0.0)
            if dep_score >= DEPENDENCY_SCORE_THRESHOLD:
                continue
            cats = self.mappings["mod_categories"].get(mid, [])
            role = self._assign_role(cats)
            count = role_counts.get(role, 0)
            if count < MAX_PER_ROLE:
                result.append((mid, score))
                role_counts[role] = count + 1

        return result

    def _inject_performance_mods(
        self,
        selected: list[tuple[str, float]],
        prefs: UserPreferences,
    ) -> list[tuple[str, float]]:
        """
        Inject performance mods using centrality from mappings.
        Uses relevant anchors (by category) to find performance mods dynamically.
        """
        selected_ids = {mid for mid, _ in selected}
        # Получаем релевантные якорные моды (включая performance)
        relevant_anchors = self._get_relevant_anchors(prefs)
        mod_roles = self.mappings.get("mod_roles", {})
        mod_centralities = self.mappings.get("centrality", {})

        # Находим performance-моды среди релевантных якорей
        perf_candidates = []
        for mid in self.mod_ids:
            role = mod_roles.get(mid, "")
            if role == "performance" and mid in relevant_anchors:
                perf_candidates.append((mid, mod_centralities.get(mid, 0)))

        # Sort by centrality (most universal performance mods first)
        perf_candidates.sort(key=lambda x: x[1], reverse=True)

        # Inject top performance mods that aren't already selected
        for perf_id, _ in perf_candidates[:5]:
            if perf_id not in selected_ids:
                mod_loaders = self.mappings["mod_loaders"].get(perf_id, [])
                accepted = LOADER_ALIASES.get(prefs.loader_pref, [])
                if not prefs.loader_pref or prefs.loader_pref == "any" or not mod_loaders or any(l in accepted for l in mod_loaders):
                    selected.append((perf_id, 0.8))
                    selected_ids.add(perf_id)

        return selected

    def _resolve_competitors(
        self,
        selected: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """
        Resolve competitor conflicts: if two mods are competitors,
        keep only the higher-scored one.
        """
        competitor_of = self.mappings.get("competitor_of", {})
        if not competitor_of:
            return selected

        # Build O(1) score lookup
        score_map = {mid: score for mid, score in selected}
        selected_ids = set(score_map.keys())
        to_remove = set()

        for mid, score in selected:
            competitors = competitor_of.get(mid, [])
            for comp_id in competitors:
                if comp_id in selected_ids and comp_id != mid:
                    comp_score = score_map.get(comp_id, 0)
                    if score >= comp_score:
                        to_remove.add(comp_id)
                    else:
                        to_remove.add(mid)

        return [(mid, score) for mid, score in selected if mid not in to_remove]

    def _dedup_cross_loader_ports(
        self,
        selected: list[tuple[str, float]],
        loader_pref: str,
    ) -> list[tuple[str, float]]:
        """
        Remove cross-loader port duplicates: if two mods are semantically identical
        (similarity > THRESHOLD) and support different loaders, keep only the one
        that best matches loader_pref. Optimization: only compare pairs where at
        least one mod has a loader mismatch.
        """
        if not selected or len(selected) < 2:
            return selected

        # Build lookup for fast access
        score_map = {mid: score for mid, score in selected}
        selected_ids = set(score_map.keys())

        # Precompute loader support for each mod
        mod_loaders = {}
        accepted_set = set(LOADER_ALIASES.get(loader_pref, [loader_pref])) if loader_pref != "any" else set()

        for mid in selected_ids:
            loaders = self.mappings["mod_loaders"].get(mid, [])
            mod_loaders[mid] = loaders
            if loaders:
                matches = any(l in accepted_set for l in loaders) if accepted_set else True
                mod_loaders[f"{mid}_matches"] = matches

        to_remove = set()

        # Only compare pairs where at least one has mismatched loader
        for i, (mid1, _) in enumerate(selected):
            if mid1 in to_remove:
                continue

            loaders1 = mod_loaders.get(mid1, [])
            matches1 = mod_loaders.get(f"{mid1}_matches", True) if loaders1 else True

            # Only check if this mod has a loader mismatch
            if accepted_set and loaders1 and not matches1:
                for j in range(i + 1, len(selected)):
                    mid2, _ = selected[j]
                    if mid2 in to_remove:
                        continue

                    loaders2 = mod_loaders.get(mid2, [])
                    matches2 = mod_loaders.get(f"{mid2}_matches", True) if loaders2 else True

                    # Check if loaders differ AND both support different loaders
                    if loaders1 and loaders2 and loaders1 != loaders2:
                        # Compute embedding similarity
                        idx1 = self.mod_to_idx.get(mid1)
                        idx2 = self.mod_to_idx.get(mid2)
                        if idx1 is not None and idx2 is not None:
                            similarity = float(self.embeddings[idx1] @ self.embeddings[idx2])

                            if similarity > CROSS_PORT_SIMILARITY_THRESHOLD:
                                # Keep the one that matches loader_pref better
                                score1 = score_map[mid1]
                                score2 = score_map[mid2]

                                if matches1 and not matches2:
                                    to_remove.add(mid2)
                                elif matches2 and not matches1:
                                    to_remove.add(mid1)
                                elif score1 >= score2:
                                    to_remove.add(mid2)
                                else:
                                    to_remove.add(mid1)

        return [(mid, score) for mid, score in selected if mid not in to_remove]

    def _pull_addons(
        self,
        selected: list[tuple[str, float]],
        prefs: UserPreferences,
    ) -> list[tuple[str, float]]:
        """
        Automatically include addons for selected anchor mods that are relevant to user vibes.
        Only pulls addons whose parent is already in the list and is a relevant anchor.
        Respects loader preference: only adds addons that support the preferred loader.
        """
        addon_of = self.mappings.get("addon_of", {})
        if not addon_of:
            return selected

        selected_ids = {mid for mid, _ in selected}
        relevant_anchors = self._get_relevant_anchors(prefs)

        # Build accepted loader set
        accepted_loaders = set()
        if prefs.loader_pref and prefs.loader_pref != "any":
            accepted_loaders = set(LOADER_ALIASES.get(prefs.loader_pref, [prefs.loader_pref]))

        new_addons = []

        # For each addon, check if its parent is selected and parent is relevant anchor
        for child_id, parent_id in addon_of.items():
            if parent_id in selected_ids and parent_id in relevant_anchors and child_id not in selected_ids:
                # Filter by loader if preference is set
                if accepted_loaders:
                    addon_loaders = self.mappings["mod_loaders"].get(child_id, [])
                    if addon_loaders and not accepted_loaders.intersection(addon_loaders):
                        continue  # Skip if doesn't support preferred loader

                new_addons.append((child_id, 0.6))

        # Add addons after the main selection
        selected.extend(new_addons)
        return selected

    def _pull_dependencies(
        self,
        selected: list[tuple[str, float]],
        loader_pref: str = "any",
    ) -> list[tuple[str, float]]:
        """
        Pull required dependencies for all selected mods from db.dependencies.
        Includes transitive dependencies (A requires B requires C).
        Limited to max 20 deps total to prevent pack bloat.
        Respects loader preference: only adds deps that support the preferred loader.
        """
        MAX_DEPS = 20
        try:
            conn = get_connection(DB_PATH)
            selected_ids = {mid for mid, _ in selected}
            all_deps = set()

            for mid in selected_ids:
                deps = get_mod_dependencies_recursive(conn, mid, dep_type="required")
                all_deps.update(deps)
                if len(all_deps) >= MAX_DEPS:
                    break

            conn.close()

            # Build accepted loader set
            accepted_loaders = set()
            if loader_pref and loader_pref != "any":
                accepted_loaders = set(LOADER_ALIASES.get(loader_pref, [loader_pref]))

            # Only add deps that exist in our model, respect loader filter, limit to MAX_DEPS
            new_deps = []
            for dep_id in all_deps:
                if dep_id in self.mod_to_idx and dep_id not in selected_ids:
                    # Filter by loader if preference is set
                    if accepted_loaders:
                        mod_loaders = self.mappings["mod_loaders"].get(dep_id, [])
                        if mod_loaders and not accepted_loaders.intersection(mod_loaders):
                            continue  # Skip if doesn't support preferred loader

                    new_deps.append((dep_id, 0.5))
                    if len(new_deps) >= MAX_DEPS:
                        break

            if new_deps:
                selected.extend(new_deps)

            return selected
        except Exception:
            return selected

    def _build_mod_object(
        self,
        mod_id: str,
        score: float,
        prefs: UserPreferences,
    ) -> RecommendedMod:
        m = self.mappings
        cats     = m["mod_categories"].get(mod_id, [])
        loaders  = m["mod_loaders"].get(mod_id, [])
        versions = m["mod_game_versions"].get(mod_id, [])
        dl       = m["mod_downloads"].get(mod_id, 0)

        # Override role for pure dependencies
        dep_score = self._dependency_scores.get(mod_id, 0.0)
        if dep_score >= DEPENDENCY_SCORE_THRESHOLD:
            role = "core"
        else:
            role = self._assign_role(cats)

        reason   = self._generate_reason(mod_id, role, cats, dl, prefs)

        warnings = []
        if prefs.performance == "low_end" and any(c in {"world-generation", "biomes"} for c in cats):
            warnings.append("May be heavy for low-end PCs")

        return RecommendedMod(
            mod_id=mod_id,
            name=m["mod_names"].get(mod_id, mod_id),
            slug=m["mod_slugs"].get(mod_id, ""),
            description=m["mod_descriptions"].get(mod_id, ""),
            categories=cats,
            loaders=loaders,
            game_versions=versions,
            downloads=dl,
            icon_url=m.get("mod_icon_url", {}).get(mod_id),
            source_url=m.get("mod_source_url", {}).get(mod_id),
            role=role,
            reason=reason,
            score=score,
            warnings=warnings,
        )

    # ── Role assignment ────────────────────────────────────────────────────

    def _assign_role(self, categories: list[str]) -> str:
        cat_set = set(categories)
        for role, role_cats in ROLE_CATEGORY_MAP.items():
            if cat_set & role_cats:
                return role
        return "core"

    # ── Reason generation ──────────────────────────────────────────────────

    def _generate_reason(
        self,
        mod_id: str,
        role: str,
        cats: list[str],
        downloads: int,
        prefs: UserPreferences,
    ) -> str:
        name = self.mappings["mod_names"].get(mod_id, "")
        desc = self.mappings["mod_descriptions"].get(mod_id, "")[:100]

        role_reasons = {
            "performance": "Improves FPS and reduces memory usage — important for smooth gameplay.",
            "storage":     "Adds organized storage so your items don't end up all over the place.",
            "magic":       "Provides the main magic system for this pack.",
            "tech":        "Adds the core tech and automation features for this pack.",
            "world":       "Expands world generation with new biomes, structures, or terrain.",
            "combat":      "Improves or expands the combat system.",
            "food_farming":"Adds farming and food variety to keep survival interesting.",
            "qol":         "Improves the interface and quality of life without changing core gameplay.",
            "decoration":  "Adds decorative blocks and building options.",
            "adventure":   "Adds content for exploration and adventure.",
            "core":        "Supports other mods in this pack or adds essential features.",
        }

        base = role_reasons.get(role, "A good fit for this pack's theme.")

        # Add context from user vibes
        if prefs.vibes:
            vibe_str = " and ".join(prefs.vibes[:2])
            if role in ("magic", "tech", "adventure") and role in prefs.vibes:
                base = f"Core {role} mod for this {vibe_str} pack. {base}"

        if prefs.performance == "low_end" and role == "performance":
            base = "Essential for low-end PCs. " + base

        return base

    # ── Warnings and suggestions ───────────────────────────────────────────

    def _detect_warnings(self, mods: list[RecommendedMod]) -> list[dict]:
        warnings = []
        competitor_of = self.mappings.get("competitor_of", {})
        mechanic_conflicts = self.mappings.get("mechanic_conflicts", {})

        mod_ids_in_pack = {m.mod_id for m in mods}
        seen_pairs = set()

        # Competitor conflict warning
        for mod in mods:
            competitors = competitor_of.get(mod.mod_id, [])
            for comp_id in competitors:
                if comp_id in mod_ids_in_pack:
                    pair = tuple(sorted([mod.mod_id, comp_id]))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        comp_name = self.mappings["mod_names"].get(comp_id, comp_id)
                        warnings.append({
                            "type": "competitor_conflict",
                            "message": f"{mod.name} and {comp_name} are competing mods. You probably only need one.",
                            "mod_names": [mod.name, comp_name],
                            "mod_ids": [mod.mod_id, comp_id],
                        })

        # Vanilla mechanic conflict warning (disabled by default: too aggressive, many false positives)
        # Uncomment to enable mechanic conflict detection
        # for mod in mods:
        #     conflicts = mechanic_conflicts.get(mod.mod_id, [])
        #     for conflict_id in conflicts:
        #         if conflict_id in mod_ids_in_pack:
        #             pair = tuple(sorted([mod.mod_id, conflict_id]))
        #             if pair not in seen_pairs:
        #                 seen_pairs.add(pair)
        #                 conflict_name = self.mappings["mod_names"].get(conflict_id, conflict_id)
        #                 warnings.append({
        #                     "type": "mechanic_conflict",
        #                     "message": f"{mod.name} and {conflict_name} both modify the same game mechanic. They may conflict.",
        #                     "mod_names": [mod.name, conflict_name],
        #                     "mod_ids": [mod.mod_id, conflict_id],
        #                 })

        # Heavy worldgen warning for low-end
        heavy_worldgen = [m for m in mods if "world-generation" in m.categories and m.warnings]
        if len(heavy_worldgen) > 2:
            warnings.append({
                "type": "performance",
                "message": f"This pack has {len(heavy_worldgen)} world-generation mods. This may be heavy for low-end PCs.",
                "mod_ids": [m.mod_id for m in heavy_worldgen],
            })

        # Loader mismatch warning
        fabric_mods = [m for m in mods if m.loaders and all(l in {"fabric", "quilt"} for l in m.loaders) and not any(l in {"forge", "neoforge"} for l in m.loaders)]
        forge_mods = [m for m in mods if m.loaders and all(l in {"forge", "neoforge"} for l in m.loaders) and not any(l in {"fabric", "quilt"} for l in m.loaders)]

        if fabric_mods and forge_mods:
            warnings.append({
                "type": "loader_mismatch",
                "message": "This pack contains mods for different loaders. They will not work together.",
                "mod_ids": [m.mod_id for m in fabric_mods] + [m.mod_id for m in forge_mods],
            })

        return warnings

    def _detect_missing_roles(self, mods: list[RecommendedMod], prefs: UserPreferences) -> list[dict]:
        suggestions = []
        present_roles = {m.role for m in mods}
        pack_size = PACK_SIZE_TARGETS.get(prefs.pack_size, 30)

        if pack_size >= 20:
            if "storage" not in present_roles:
                suggestions.append({
                    "role": "storage",
                    "message": "This pack has no storage mod. Without one, managing items gets messy fast.",
                    "action": "Add storage",
                })
            if "qol" not in present_roles:
                suggestions.append({
                    "role": "qol",
                    "message": "No quality-of-life mod detected. A minimap or inventory sorter makes a big difference.",
                    "action": "Add QoL",
                })

        if "tech" in prefs.vibes and "storage" not in present_roles:
            suggestions.append({
                "role": "storage",
                "message": "Tech packs almost always need a proper storage system for automation to work well.",
                "action": "Add storage",
            })

        if "adventure" in prefs.vibes and "world" not in present_roles:
            suggestions.append({
                "role": "world",
                "message": "Exploration packs feel better with new biomes or structures to discover.",
                "action": "Add world generation",
            })

        return suggestions

    # ── Grouping ───────────────────────────────────────────────────────────

    def _group_by_role(self, mods: list[RecommendedMod]) -> dict[str, list[RecommendedMod]]:
        # Preferred display order
        order = ["performance", "core", "tech", "magic", "adventure", "world",
                 "combat", "storage", "food_farming", "qol", "decoration"]
        groups: dict[str, list] = {}
        for mod in mods:
            groups.setdefault(mod.role, []).append(mod)

        # Sort roles by preferred order
        ordered = {}
        for role in order:
            if role in groups:
                ordered[role] = groups[role]
        for role in groups:
            if role not in ordered:
                ordered[role] = groups[role]
        return ordered

    # ── Title generation ───────────────────────────────────────────────────

    def recommend_diverse(self, prefs: UserPreferences, n: int = 3) -> list[ModpackResult]:
        """
        Generate N diverse modpacks with the same theme but different core mods.
        Each pack uses a different subset of anchor mods as seeds.
        """
        archetypes = self.mappings.get("archetypes", [])
        anchor_mods = self._get_relevant_anchors(prefs)  # используем релевантные якоря
        mod_roles = self.mappings.get("mod_roles", {})
        centrality = self.mappings.get("centrality", {})
        mod_categories = self.mappings.get("mod_categories", {})

        # Find anchor mods matching user vibes (already filtered by _get_relevant_anchors)
        target_cats = set()
        for vibe in prefs.vibes:
            target_cats.update(VIBE_TO_CATEGORIES.get(vibe.lower(), []))

        theme_anchors = []
        for mid in anchor_mods:
            mod_cats = set(mod_categories.get(mid, []))
            if mod_cats & target_cats or not target_cats:
                centrality_val = centrality.get(mid, 0)
                theme_anchors.append((mid, centrality_val))

        # Sort by centrality, take top candidates
        theme_anchors.sort(key=lambda x: x[1], reverse=True)
        theme_anchors = theme_anchors[:min(30, len(theme_anchors))]

        if not theme_anchors:
            # Fallback: use all relevant anchors
            theme_anchors = [(mid, centrality.get(mid, 0)) for mid in anchor_mods][:30]

        results = []
        rng = np.random.RandomState(42)

        for i in range(min(n, len(theme_anchors))):
            # Pick a different seed mod for each variation
            seed_idx = int(rng.choice(len(theme_anchors)))
            seed_mod = theme_anchors[seed_idx][0]

            # Create a variation with this seed + some random variation
            variant_prefs = UserPreferences(
                vibes=prefs.vibes,
                version_pref=prefs.version_pref,
                loader_pref=prefs.loader_pref,
                performance=prefs.performance,
                pack_size=prefs.pack_size,
                seed_mods=[seed_mod] + prefs.seed_mods[:3],
                avoid_tags=prefs.avoid_tags,
                sub_prefs=prefs.sub_prefs,
            )

            result = self.recommend(variant_prefs)
            results.append(result)

        return results

    def suggest_archetype(self, prefs: UserPreferences) -> dict | None:
        """
        Suggest a pack archetype based on user vibes.
        Returns the closest archetype with its top mods.
        """
        archetypes = self.mappings.get("archetypes", [])
        if not archetypes:
            return None

        # Build a target category set from vibes
        target_cats = set()
        for vibe in prefs.vibes:
            target_cats.update(VIBE_TO_CATEGORIES.get(vibe.lower(), []))

        if not target_cats:
            # Return largest archetype
            return max(archetypes, key=lambda a: a["size"])

        # Score each archetype by category overlap with top mods
        best = None
        best_score = -1

        for archetype in archetypes:
            score = 0
            for mod_info in archetype["top_mods"][:10]:
                mid = mod_info["mod_id"]
                mod_cats = set(self.mappings["mod_categories"].get(mid, []))
                if mod_cats & target_cats:
                    score += 1

            if score > best_score:
                best_score = score
                best = archetype

        return best

    def _generate_title(self, prefs: UserPreferences, mods: list[RecommendedMod]) -> tuple[str, str]:
        vibe_words = {
            "magic": "Magical", "tech": "Technical", "adventure": "Adventure",
            "vanilla+": "Vanilla+", "hardcore": "Hardcore", "cozy": "Cozy",
            "skyblock": "Skyblock", "building": "Builder's", "exploration": "Explorer's",
        }
        vibe_parts = [vibe_words.get(v, v.title()) for v in prefs.vibes[:2]]

        if vibe_parts:
            title = " & ".join(vibe_parts) + " Pack"
        else:
            title = "Custom Modpack"

        loader = prefs.loader_pref.title() if prefs.loader_pref != "any" else ""
        version = prefs.version_pref if prefs.version_pref not in ("any", "newer", "older", "idc") else ""

        parts = []
        if len(mods) > 0:
            parts.append(f"{len(mods)} mods")
        if loader:
            parts.append(loader)
        if version:
            parts.append(version)
        if prefs.performance == "low_end":
            parts.append("low-end friendly")

        subtitle = "A " + ", ".join(parts) + " modpack" if parts else "Your custom modpack"
        if prefs.vibes:
            subtitle += f" focused on {' and '.join(prefs.vibes[:2])}"
        subtitle += "."

        return title, subtitle

    # ── Helpers ────────────────────────────────────────────────────────────

    def _find_mod_idx(self, slug_or_id: str) -> Optional[int]:
        """Find mod index by slug or ID. O(1) lookup via precomputed mappings."""
        # Try direct ID lookup first
        if slug_or_id in self.mod_to_idx:
            return self.mod_to_idx[slug_or_id]

        # Try slug lookup via reverse mapping
        slug_to_idx = self.mappings.get("slug_to_idx", {})
        if slug_to_idx:
            return slug_to_idx.get(slug_or_id)

        # Fallback: build on first miss (shouldn't happen after retrain)
        slug_to_idx = {}
        for mid, slug in self.mappings["mod_slugs"].items():
            if slug:
                slug_to_idx[slug] = self.mod_to_idx[mid]
        self.mappings["slug_to_idx"] = slug_to_idx
        return slug_to_idx.get(slug_or_id)

    def get_cold_start_embedding(self, mod_id: str) -> Optional[np.ndarray]:
        """
        Compute embedding for a new mod not in the trained model.
        Uses the fine-tuned sentence-transformer on the mod's description.
        Returns embedding in the same space as existing mods.
        """
        # Check if mod is already in model
        if mod_id in self.mod_to_idx:
            return self.embeddings[self.mod_to_idx[mod_id]]

        # Get mod info from mappings (may have been added to DB but not retrained)
        name = self.mappings.get("mod_names", {}).get(mod_id, "")
        desc = self.mappings.get("mod_descriptions", {}).get(mod_id, "")
        cats = self.mappings.get("mod_categories", {}).get(mod_id, [])

        if not name and not desc:
            return None

        # Build text
        cats_str = ", ".join(cats) if cats else "uncategorized"
        text = f"Mod: {name}. Categories: {cats_str}. {desc[:MAX_DESC_CHARS]}"

        # Use the same model that generated training embeddings
        try:
            from sentence_transformers import SentenceTransformer
            from config import FINETUNED_MODEL, SENTENCE_MODEL

            # Try fine-tuned model first, fall back to base
            model_path = str(FINETUNED_MODEL) if FINETUNED_MODEL.exists() else SENTENCE_MODEL
            model = SentenceTransformer(model_path)

            embedding = model.encode(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )[0]

            return embedding
        except Exception as e:
            print(f"  Warning: Could not compute cold start embedding for {mod_id}: {e}")
            return None

    def find_similar_to_embedding(self, query_emb: np.ndarray, n: int = 10) -> list[tuple[str, float]]:
        """Find N most similar mods to a query embedding."""
        # Compute cosine similarity with all mod embeddings
        sims = self.embeddings @ query_emb

        # Get top N
        top_indices = np.argsort(sims)[::-1][:n]

        results = []
        for idx in top_indices:
            mid = self.mod_ids[idx]
            results.append((mid, float(sims[idx])))

        return results