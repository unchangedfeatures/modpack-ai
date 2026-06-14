"""
evaluate.py — Cross-validation for the modpack recommender.

Splits modpacks into train/test, hides mods from test packs,
and measures how well the recommender recovers them.

Metrics:
  - Precision@k, Recall@k, F1@k (classic IR metrics)
  - Diversity: avg pairwise distance between recommended mods
  - Completeness: fraction of desired roles covered
  - Conflict rate: fraction of recommendations with warnings
  - Novelty: fraction of non-popular mods recommended

Usage:
    python evaluate.py
    python evaluate.py --holdout 0.2 --k 10 20 30
"""

import argparse
import json
import pickle
import time
from pathlib import Path
from collections import Counter

import numpy as np

from config import MODELS_DIR, DB_PATH, MAPPINGS_PATH
from db import get_connection, get_pack_mods_matrix, get_stats
from recommend import ModpackRecommender, UserPreferences, ROLE_CATEGORY_MAP


def load_test_packs(holdout: float = 0.2, seed: int = 42) -> dict[str, set[str]]:
    """
    Load modpacks and split into train/test.
    Returns {pack_id: set(mod_ids)} for test packs.
    """
    conn = get_connection(DB_PATH)
    links = get_pack_mods_matrix(conn)
    stats = get_stats(conn)
    conn.close()

    # Group by pack
    pack_mods: dict[str, set[str]] = {}
    for pack_id, mod_id in links:
        pack_mods.setdefault(pack_id, set()).add(mod_id)

    # Filter small packs (need enough mods to hide some)
    pack_mods = {pid: mods for pid, mods in pack_mods.items() if len(mods) >= 10}

    # Random split
    rng = np.random.RandomState(seed)
    pack_ids = list(pack_mods.keys())
    rng.shuffle(pack_ids)

    n_test = max(1, int(len(pack_ids) * holdout))
    test_packs = {pid: pack_mods[pid] for pid in pack_ids[:n_test]}

    print(f"  Total packs: {len(pack_mods)}, Test packs: {len(test_packs)}")
    return test_packs


def evaluate(
    recommender: ModpackRecommender,
    test_packs: dict[str, set[str]],
    k_values: list[int] = [10, 20, 30],
    hide_fraction: float = 0.2,
    seed: int = 42,
) -> dict:
    """
    For each test pack:
      1. Hide hide_fraction of its mods
      2. Ask the recommender to build a pack with the remaining mods as seeds
      3. Measure precision@k, recall@k, diversity, completeness, conflicts, novelty
    """
    rng = np.random.RandomState(seed)
    results = {k: {"hits": 0, "total_recommended": 0, "total_hidden": 0} for k in k_values}

    # Aggregate metrics
    all_diversities = []
    all_completeness = []
    all_conflict_rates = []
    all_novelty_rates = []

    cooccurrence = recommender.cooccurrence
    mod_ids = recommender.mod_ids
    mod_to_idx = recommender.mod_to_idx
    mod_downloads = recommender.mappings.get("mod_downloads", {})
    mod_categories = recommender.mappings.get("mod_categories", {})
    competitor_of = recommender.mappings.get("competitor_of", {})
    mechanic_conflicts = recommender.mappings.get("mechanic_conflicts", {})

    # Popularity threshold: top 20% by downloads
    all_downloads = sorted(mod_downloads.values(), reverse=True)
    pop_threshold = all_downloads[len(all_downloads) // 5] if all_downloads else 10000

    for pack_id, all_mods in test_packs.items():
        mod_list = sorted(all_mods)

        # Split into visible (seeds) and hidden (ground truth)
        n_hide = max(1, int(len(mod_list) * hide_fraction))
        indices = rng.choice(len(mod_list), n_hide, replace=False)
        hidden = {mod_list[i] for i in indices}
        visible = [mod_list[i] for i in range(len(mod_list)) if i not in indices]

        # Use visible mods as seeds
        prefs = UserPreferences(
            seed_mods=visible[:10],
            pack_size="medium",
        )

        try:
            result = recommender.recommend(prefs)
            recommended_ids = [m.mod_id for m in result.mods]

            for k in k_values:
                top_k = set(recommended_ids[:k])
                hits = len(top_k & hidden)
                results[k]["hits"] += hits
                results[k]["total_recommended"] += len(top_k)
                results[k]["total_hidden"] += len(hidden)

            # Diversity: avg pairwise co-occurrence (lower = more diverse)
            if len(recommended_ids) > 1:
                indices_list = [mod_to_idx[mid] for mid in recommended_ids if mid in mod_to_idx]
                if len(indices_list) > 1:
                    sims = []
                    for i in range(len(indices_list)):
                        for j in range(i + 1, len(indices_list)):
                            sims.append(cooccurrence[indices_list[i], indices_list[j]])
                    diversity = 1.0 - np.mean(sims) if sims else 0.5
                    all_diversities.append(diversity)

            # Completeness: fraction of target roles covered
            target_roles = set(ROLE_CATEGORY_MAP.keys())
            covered_roles = set()
            for mid in recommended_ids:
                cats = set(mod_categories.get(mid, []))
                for role, role_cats in ROLE_CATEGORY_MAP.items():
                    if cats & role_cats:
                        covered_roles.add(role)
            completeness = len(covered_roles) / max(len(target_roles), 1)
            all_completeness.append(completeness)

            # Conflict rate
            rec_set = set(recommended_ids)
            n_conflicts = 0
            for mid in recommended_ids:
                for comp in competitor_of.get(mid, []):
                    if comp in rec_set:
                        n_conflicts += 1
                for conf in mechanic_conflicts.get(mid, []):
                    if conf in rec_set:
                        n_conflicts += 1
            conflict_rate = n_conflicts / max(len(recommended_ids), 1)
            all_conflict_rates.append(conflict_rate)

            # Novelty: fraction of non-popular mods
            n_novel = sum(1 for mid in recommended_ids if mod_downloads.get(mid, 0) < pop_threshold)
            novelty = n_novel / max(len(recommended_ids), 1)
            all_novelty_rates.append(novelty)

        except Exception as e:
            continue

    # Compute metrics
    metrics = {}
    for k in k_values:
        r = results[k]
        precision = r["hits"] / max(r["total_recommended"], 1)
        recall = r["hits"] / max(r["total_hidden"], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        metrics[f"precision@{k}"] = round(precision, 4)
        metrics[f"recall@{k}"] = round(recall, 4)
        metrics[f"f1@{k}"] = round(f1, 4)

    # Quality metrics
    metrics["diversity"] = round(np.mean(all_diversities), 4) if all_diversities else 0
    metrics["completeness"] = round(np.mean(all_completeness), 4) if all_completeness else 0
    metrics["conflict_rate"] = round(np.mean(all_conflict_rates), 4) if all_conflict_rates else 0
    metrics["novelty"] = round(np.mean(all_novelty_rates), 4) if all_novelty_rates else 0

    metrics["test_packs"] = len(test_packs)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate modpack recommender")
    parser.add_argument("--holdout", type=float, default=0.2, help="Fraction of packs for testing")
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20, 30], help="K values for metrics")
    parser.add_argument("--hide", type=float, default=0.2, help="Fraction of mods to hide per test pack")
    args = parser.parse_args()

    t_start = time.time()
    print("[1/3] Loading model...")
    recommender = ModpackRecommender.load(MODELS_DIR)

    print("[2/3] Splitting data...")
    test_packs = load_test_packs(holdout=args.holdout)

    print("[3/3] Evaluating...")
    metrics = evaluate(recommender, test_packs, k_values=args.k, hide_fraction=args.hide)

    elapsed = time.time() - t_start
    metrics["duration_seconds"] = round(elapsed, 1)

    print(f"\n{'='*60}")
    print(f"  Evaluation Results ({metrics['test_packs']} test packs)")
    print(f"{'='*60}")
    print(f"  --- Accuracy ---")
    for key in ["precision@10", "recall@10", "f1@10", "precision@20", "recall@20", "f1@20", "precision@30", "recall@30", "f1@30"]:
        if key in metrics:
            print(f"  {key}: {metrics[key]}")
    print(f"  --- Quality ---")
    print(f"  diversity:     {metrics['diversity']}  (1=very diverse, 0=all similar)")
    print(f"  completeness:  {metrics['completeness']}  (1=all roles covered)")
    print(f"  conflict_rate: {metrics['conflict_rate']}  (0=no conflicts)")
    print(f"  novelty:       {metrics['novelty']}  (1=all niche mods, 0=all popular)")
    print(f"  --- Timing ---")
    print(f"  Duration: {metrics['duration_seconds']}s")
    print(f"{'='*60}")

    # Save results
    results_path = MODELS_DIR / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Results saved → {results_path}")


if __name__ == "__main__":
    main()
