"""
finetune_embeddings.py — Fine-tune sentence-transformers на данных Minecraft.
Оптимизированная версия для GPU с небольшим датасетом.
"""

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import CosineSimilarityLoss
from tqdm import tqdm

from config import MODELS_DIR, MAPPINGS_PATH, SENTENCE_MODEL, MAX_DESC_CHARS


class ModPairDataset(Dataset):
    """Компактный датасет для контрастного обучения."""
    def __init__(
        self,
        positive_pairs: list[tuple[str, str]],
        all_mod_ids: list[str],
        mod_texts: dict[str, str],
        mod_categories: dict[str, list[str]],
        negative_ratio: float = 0.3,
        hard_negative_ratio: float = 0.3,
    ):
        self.examples = []

        # Позитивные пары
        for m1, m2 in positive_pairs:
            if m1 in mod_texts and m2 in mod_texts:
                self.examples.append(InputExample(
                    texts=[mod_texts[m1], mod_texts[m2]],
                    label=1.0,
                ))

        # Негативы
        n_negatives = int(len(positive_pairs) * negative_ratio)
        mod_to_cats = mod_categories

        cat_to_mods: dict[str, list[str]] = {}
        for mid, cats in mod_to_cats.items():
            for cat in cats:
                cat_to_mods.setdefault(cat, []).append(mid)

        positive_set = set((min(m1, m2), max(m1, m2)) for m1, m2 in positive_pairs)
        n_hard = int(n_negatives * hard_negative_ratio)
        hard_count = 0

        # Жёсткие негативы
        for cat, mods_in_cat in cat_to_mods.items():
            if len(mods_in_cat) < 2 or hard_count >= n_hard:
                continue
            for _ in range(min(5, len(mods_in_cat))):
                if hard_count >= n_hard:
                    break
                m1, m2 = random.sample(mods_in_cat, 2)
                pair = (min(m1, m2), max(m1, m2))
                if pair not in positive_set and m1 in mod_texts and m2 in mod_texts:
                    self.examples.append(InputExample(
                        texts=[mod_texts[m1], mod_texts[m2]],
                        label=0.0,
                    ))
                    hard_count += 1

        # Случайные негативы
        n_random = n_negatives - hard_count
        all_ids_list = list(mod_texts.keys())
        for _ in range(n_random):
            m1, m2 = random.sample(all_ids_list, 2)
            self.examples.append(InputExample(
                texts=[mod_texts[m1], mod_texts[m2]],
                label=0.0,
            ))

        random.shuffle(self.examples)
        print(f"  Dataset: {len(self.examples)} pairs "
              f"(+{len(positive_pairs)} pos, -{hard_count} hard neg, -{n_random} random neg)")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def build_mod_texts(mappings: dict) -> dict[str, str]:
    """Текстовое представление мода."""
    mod_texts = {}
    for mid in mappings["mod_ids"]:
        name = mappings["mod_names"].get(mid, "")
        desc = mappings["mod_descriptions"].get(mid, "")[:MAX_DESC_CHARS]
        cats = mappings["mod_categories"].get(mid, [])
        if isinstance(cats, str):
            cats = [cats]
        cats_str = ", ".join(cats) if cats else "uncategorized"

        text = f"Mod: {name}. Categories: {cats_str}. {desc}"
        mod_texts[mid] = text
    return mod_texts


def finetune_embeddings(
    base_model: str = SENTENCE_MODEL,
    output_dir: Path = MODELS_DIR / "finetuned_embeddings",
    epochs: int = 2,
    batch_size: int = 128,               # уменьшено с 256
    learning_rate: float = 3e-5,
    warmup_ratio: float = 0.1,
    max_pairs: int = 30000,              # уменьшено с 50000
    use_amp: bool = True,
    num_workers: int = 0,                # для Windows оставляем 0
):
    """
    Fine‑tuning с ограниченным датасетом и GPU.
    """
    print("[1/4] Loading mappings and building dataset...")
    with open(MAPPINGS_PATH, "rb") as f:
        mappings = pickle.load(f)

    mod_texts = build_mod_texts(mappings)

    pack_mod_counts = mappings.get("pack_mod_counts", {})
    positive_pairs_raw = [(m1, m2) for (m1, m2), count in pack_mod_counts.items() if count >= 2]

    if not positive_pairs_raw:
        print("  No co-occurrence pairs found, falling back to count >= 1")
        positive_pairs_raw = [(m1, m2) for (m1, m2), count in pack_mod_counts.items() if count >= 1]

    if max_pairs and len(positive_pairs_raw) > max_pairs:
        positive_pairs_raw.sort(key=lambda x: pack_mod_counts.get((x[0], x[1]), 0), reverse=True)
        positive_pairs_raw = positive_pairs_raw[:max_pairs]
        print(f"  Limited to {len(positive_pairs_raw)} most frequent positive pairs")

    print(f"  Positive pairs used: {len(positive_pairs_raw)}")

    print("[2/4] Building dataset...")
    dataset = ModPairDataset(
        positive_pairs=positive_pairs_raw,
        all_mod_ids=mappings["mod_ids"],
        mod_texts=mod_texts,
        mod_categories=mappings.get("mod_categories", {}),
        negative_ratio=0.3,
        hard_negative_ratio=0.3,
    )

    # Определяем устройство
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True   # оптимизация cuDNN
    print(f"[3/4] Loading base model on {device}...")
    model = SentenceTransformer(base_model, device=device)

    # DataLoader с pin_memory для ускорения передачи данных на GPU
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),   # важно для GPU
    )

    train_loss = CosineSimilarityLoss(model)
    warmup_steps = int(len(dataloader) * epochs * warmup_ratio)

    print(f"[4/4] Fine-tuning for {epochs} epoch(s) ({len(dataloader)} batches/epoch)...")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Опции fit: убираем checkpoint_save_steps, чтобы не тратить время на сохранение
    model.fit(
        train_objectives=[(dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": learning_rate},
        output_path=str(output_dir),
        show_progress_bar=True,
        use_amp=use_amp,
        # checkpoint_save_steps удалён – не нужен при коротком обучении
    )

    info = {
        "base_model": base_model,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "positive_pairs": len(positive_pairs_raw),
        "dataset_size": len(dataset),
        "output_dir": str(output_dir),
        "device": device,
        "amp": use_amp,
    }
    with open(output_dir / "training_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n✅ Fine-tuned model saved → {output_dir}")
    return str(output_dir)


def verify_finetuned(model_path: str, sample_mods: list[str] = None):
    """Проверка модели."""
    print(f"\nVerifying fine-tuned model: {model_path}")
    model = SentenceTransformer(model_path)

    with open(MAPPINGS_PATH, "rb") as f:
        mappings = pickle.load(f)

    if sample_mods is None:
        known = ["sodium", "create", "jei", "iris", "lithium"]
        sample_mods = []
        for slug in known:
            for mid, s in mappings.get("mod_slugs", {}).items():
                if s == slug:
                    sample_mods.append(mid)
                    break
        sample_mods = sample_mods[:5]

    mod_texts = build_mod_texts(mappings)
    texts = [mod_texts.get(mid, f"Mod {mid}") for mid in sample_mods]
    names = [mappings["mod_names"].get(mid, mid) for mid in sample_mods]

    embeddings = model.encode(texts, normalize_embeddings=True)

    print("\n  Sample embeddings:")
    for i, name in enumerate(names):
        print(f"    {name}: dim={embeddings.shape[1]}, norm={np.linalg.norm(embeddings[i]):.4f}")

    sim = embeddings @ embeddings.T
    print("\n  Pairwise similarities:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            print(f"    {names[i]} ↔ {names[j]}: {sim[i, j]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune embeddings (fast GPU version)")
    parser.add_argument("--base_model", default=SENTENCE_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=128)      # изменено
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_pairs", type=int, default=30000)     # изменено
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--workers", type=int, default=0, help="Number of DataLoader workers (0 for Windows)")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    output_dir = finetune_embeddings(
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_pairs=args.max_pairs,
        use_amp=not args.no_amp,
        num_workers=args.workers,
    )
    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed:.1f}s")

    if args.verify:
        verify_finetuned(output_dir)


if __name__ == "__main__":
    main()