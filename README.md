# 🧠 Modpack AI

**AI-powered Minecraft modpack recommender** — builds personalized mod lists from your vibe, Minecraft version, mod loader, and performance budget using collaborative filtering, semantic embeddings, graph analysis, and LLM enrichment.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-teal.svg)](https://fastapi.tiangolo.com/)
[![Modrinth API](https://img.shields.io/badge/Data-Modrinth-orange.svg)](https://modrinth.com)

---

## ✨ Key Features

- **🎨 Vibe-based recommendations** – Choose from `magic`, `tech`, `adventure`, `cozy`, `hardcore`, `exploration`, `building`, `vanilla+`, `skyblock`
- **📦 Version & loader filtering** – Minecraft versions (1.20.1, 1.19.2, etc.) and loaders (Fabric, Forge, NeoForge)
- **🔗 Automatic dependency resolution** – Recursively pulls required dependencies from the database
- **⚠️ Conflict detection** – Identifies competitor mods (JEI vs REI, Create vs Immersive Engineering)
- **🔍 Semantic search** – Fine-tuned sentence-transformer embeddings for similarity matching
- **🤖 LLM enrichment** – Ollama extracts mod function, mechanics, role, and complexity
- **📊 Graph analysis** – Computes centrality, anchor mods, addon relationships, pack archetypes
- **🌐 Interactive web UI** – Real-time vibe-based pack building with instant feedback

---

## 📈 Dataset & Model Performance

| Metric | Value |
|--------|-------|
| **Mods collected** | 20,000+ from Modrinth |
| **Modpacks** | 16,982 with 1.47M pack–mod associations |
| **Anchor mods** | 665 global + category-specific |
| **Pack archetypes** | 16 clusters discovered |
| **Addon relationships** | 13,506 detected |
| **LLM-enriched mods** | 3,000 (extensible to all 20k) |
| **Model type** | ALS (implicit) + semantic embeddings |

---

## 🏗️ Architecture

```
Data Collection → Training → LLM Enrichment → Inference
     ↓              ↓              ↓               ↓
Modrinth API  Co-occurrence   Ollama qwen    FastAPI + UI
Dependencies  ALS model       primary_func   Pack ranking
.mrpack       Embeddings      mechanics      Conflicts
Health score  Graph analysis  role           Dependencies
```

**Full pipeline:**
- **Collect**: 20k mods, 16.9k packs, dependencies, health scores
- **Train**: ALS collaborative filtering + semantic embeddings + graph analysis
- **Enrich**: LLM extracts mod attributes (function, mechanics, role, complexity)
- **Serve**: FastAPI returns ranked mods filtered by user preferences

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Ollama (optional but recommended for LLM enrichment)
- SQLite3 (built-in)

### Installation (5 minutes)

```bash
# 1. Clone
git clone https://github.com/unchangedfeatures/modpack-ai.git
cd modpack-ai

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
.venv\Scripts\activate          # Windows

# 3. Install
pip install -r requirements.txt

# 4. Get database (20k mods, 16.9k packs)
mkdir -p data
# Download from: https://drive.google.com/file/d/1eG1mINtOlHvjTCi-NvwdugjFUGgYCtha/view?usp=sharing
# Place in: data/mods.db

# 5. Run
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** → select your vibe → get a modpack! 🎮

---

## 📡 Advanced: Full Pipeline Training

Build everything from scratch (takes 4-6 hours):

```bash
# 1. Collect mods & packs from Modrinth
python collect.py --limit 20000

# 2. Resolve all dependencies
python fix_dependencies.py

# 3. Train ALS model + embeddings
python train.py --gpu              # or --cpu

# 4. Enrich with LLM (extract mod metadata)
python enrich_with_llm.py --limit 20000

# 5. (Optional) Fine-tune embeddings
python finetune_embeddings.py --batch-size 32

# 6. Start API
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## 🐛 Known Issues & Workarounds

| Issue | Details | Workaround |
|-------|---------|-----------|
| **Mechanic conflicts false positives** | Too aggressive (Create vs Dynamic Lights) | Disabled by default |
| **Library mods in recommendations** | Fabric API, GeckoLib appear as main mods | Added filtering; improvements welcome |
| **Loader mixing** | "any" loader may mix Fabric+Forge | Forces Fabric by default now |
| **LLM coverage** | Only 3,000/20,000 mods enriched | Run `enrich_with_llm.py --only-empty` |
| **Windows multiprocessing** | Fine-tuning fails with multiple workers | Fixed: `num_workers=0` in code |
| **ALS on CPU** | No CUDA binding for implicit | Install `implicit[cuda]` if you have GPU |
| **Role assignment errors** | Some libraries marked as "core" | Better ML-based detector needed |

---

## 🤝 Contributing

**Help wanted!** Priority areas:

1. **🔧 Fix false mechanic conflicts** – Better keyword-based or LLM detection
2. **📦 Improve library filtering** – Hide dependencies from recommendations
3. **🌐 Add CurseForge support** – Extend data source
4. **⚡ Optimize training** – GPU ALS, faster co-occurrence
5. **🧪 Add tests** – Unit + integration tests
6. **🎨 Enhance UI** – Better visuals, mod cards, dark mode
7. **📊 Build metrics** – Precision/recall/diversity evaluation

**Get started:**
```bash
git checkout -b feature/your-idea
# Make changes
git commit -am "Add feature"
git push origin feature/your-idea
# Open PR on GitHub
```

---

## 📚 Documentation

- **[Full API Reference](docs/API.md)** (coming soon)
- **[Model Training Guide](docs/TRAINING.md)** (coming soon)
- **[Contributing Guide](CONTRIBUTING.md)** (coming soon)

---

## 📄 License

MIT License © 2026 Modpack AI Contributors. See [LICENSE](LICENSE).

---

## 🙏 Thanks

Built with:
- [Modrinth API](https://docs.modrinth.com) – mod & pack data
- [sentence-transformers](https://www.sbert.net) – embeddings
- [implicit](https://github.com/benfred/implicit) – ALS
- [Ollama](https://ollama.ai) – local LLM
- [FastAPI](https://fastapi.tiangolo.com) – web framework

---

## 📬 Support

Found a bug? Have an idea? Want to contribute?

→ [Open an issue](https://github.com/unchangedfeatures/modpack-ai/issues)

**Let's make the best open-source modpack generator together!** 🚀
