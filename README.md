# 🧠 Modpack AI

**AI-powered Minecraft modpack recommender** — builds personalized mod lists from your vibe, Minecraft version, mod loader, and performance budget.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-teal.svg)](https://fastapi.tiangolo.com/)

---

## ✨ Features

- **Vibe-based recommendations** – choose themes like `magic`, `tech`, `adventure`, `cozy`, `hardcore`, `exploration`, `building`, `vanilla+`, `skyblock`.
- **Version & loader filtering** – Minecraft version (1.20.1, 1.19.2, etc.) and loader (Fabric, Forge, NeoForge).
- **Automatic dependency resolution** – recursively pulls required dependencies from the database.
- **Conflict detection** – identifies known competitor mods (e.g., JEI vs REI).
- **Semantic search** – fine-tuned sentence-transformer embeddings for similarity and cold-start recommendations.
- **LLM enrichment** – Ollama extracts `primary_function`, `fine_tags`, `mechanics`, `role`, and `complexity` for each mod.
- **Graph analysis** – computes centrality, anchor mods (per category), addon relationships, and pack archetypes.
- **Web UI** – interactive interface (HTML + FastAPI) for real-time vibe-based pack building.

---

## 📊 Current Achievements

- **20,000+ mods** collected from Modrinth API
- **16,982 modpacks** with **1.47M** pack–mod associations
- **ALS model** (implicit) with IDF weighting, temporal decay, and hard negatives
- **LLM enrichment** for **3,000 most-downloaded mods** (easily extensible to all 20k)
- **665 global anchor mods** + category-specific anchors (e.g., `technology`, `magic`, `optimization`)
- **16 pack archetypes** discovered via clustering and pack embeddings
- **13,506 addon relationships** and **4,410 mechanic conflicts** detected

---

## 🏗️ Architecture

```
Modpack AI Pipeline
├── Data Collection (Modrinth API)
│   ├── Top mods & modpacks
│   ├── Dependencies
│   ├── .mrpack parsing
│   └── GitHub health scores
├── Training (ML + Graph Analysis)
│   ├── Co-occurrence matrix
│   ├── ALS collaborative filtering
│   ├── Semantic embeddings (sentence-transformers)
│   ├── Centrality & anchor mods
│   ├── Addon relationships
│   ├── Mechanic conflicts
│   └── Pack archetypes
├── LLM Enrichment (Ollama)
│   ├── primary_function, fine_tags, mechanics, role
│   ├── complexity, player-facing attributes
│   └── Conflict types
└── Inference (FastAPI + Web UI)
    ├── Pack embedding lookup
    ├── Mod ranking (ALS + semantic + filters)
    ├── Dependency resolution & conflict detection
    └── Interactive web interface
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **Ollama** (for LLM enrichment – optional but recommended)
- SQLite3 (included with Python)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/modpack-ai.git
cd modpack-ai
```

### 2. Set up virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the pre-built database

The project includes a ready-to-use SQLite database with **20,000 mods and 16,982 modpacks**.

- **Download**: [mods.db from Google Drive](https://drive.google.com/file/d/1eG1mINtOlHvjTCi-NvwdugjFUGgYCtha/view?usp=sharing)
- **Place it** in the `data/` folder:

```bash
mkdir -p data
# Copy the downloaded mods.db to data/mods.db
```

> 💡 **Tip**: If you prefer to collect fresh data, run `python collect.py --limit 20000` (takes several hours).

### 5. (Optional) Start Ollama for LLM enrichment

```bash
ollama serve                     # Keep this terminal open
ollama pull qwen2.5:3b           # In another terminal
```

### 6. Run the web server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000** in your browser and start building modpacks! 🎮

---

## 🧪 Full Pipeline (Rebuild from Scratch)

If you want to train everything from the ground up:

```bash
# 1. Collect raw data (use --limit 1000 for testing)
python collect.py --limit 20000

# 2. Fix missing dependencies
python fix_dependencies.py

# 3. Train the model (use --cpu if you don't have CUDA)
python train.py --gpu

# 4. Enrich with LLM (covers most-downloaded mods)
python enrich_with_llm.py --limit 20000

# 5. (Optional) Fine-tune embeddings for better similarity
python finetune_embeddings.py --batch-size 32

# 6. Start the web API
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## 🐛 Known Limitations & Bugs

| Issue | Description | Workaround / Status |
|-------|-------------|---------------------|
| **Mechanic conflicts** | Too many false positives (e.g., `Create: Totem Factory` vs `Dynamic Lights`). | Disabled by default – needs better keyword filtering. |
| **Library filtering** | Library mods (`Fabric API`, `GeckoLib`, `Cloth Config`) sometimes appear as recommendations. | Partial fix in place – community help needed. |
| **Loader mixing** | `loader_pref="any"` may combine Fabric and Forge mods. | Workaround: defaults to `fabric`. |
| **LLM coverage** | Only 3,000 mods enriched; ~17,000 remaining need processing. | Easy fix: `python enrich_with_llm.py --only-empty`. |
| **Fine-tuning on Windows** | Multiprocessing fails with multiple workers. | Already fixed: `num_workers=0` in code. |
| **ALS on CPU** | `implicit` CUDA binding not included – ALS runs on CPU (slower). | Install `implicit[cuda]` if you have a GPU. |
| **Role assignment** | Some library mods classified as `core` instead of `library`. | Needs better ML-based role detector. |

---

## 🤝 Contributing

**We welcome contributions!** Here are the top areas where your help would make a real difference:

- 🔧 **Fix mechanic conflicts detection** – improve keyword matching or implement LLM-based conflict validation.
- 📦 **Improve library filtering** – hide pure library/dependency mods from user-facing recommendations.
- 🌐 **Add CurseForge support** – extend data collection beyond Modrinth.
- ⚡ **Optimize training** – GPU acceleration for ALS, faster co-occurrence computation, checkpointing.
- 🧪 **Write tests** – unit and integration tests for the entire pipeline.
- 🎨 **Enhance UI/UX** – better visualization, mod cards, drag-and-drop management, dark mode.
- 📊 **Build metrics dashboard** – evaluate recommendation quality (precision, recall, diversity, user satisfaction).
- 📝 **Improve documentation** – add tutorials, architecture deep-dives, troubleshooting guides.

**To get started:**
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -am 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Modrinth API](https://docs.modrinth.com/) – data source for mods and modpacks
- [sentence-transformers](https://www.sbert.net/) – semantic embeddings
- [implicit](https://github.com/benfred/implicit) – collaborative filtering (ALS)
- [Ollama](https://ollama.ai/) – local LLM inference
- [FastAPI](https://fastapi.tiangolo.com/) – modern web framework
- [NumPy](https://numpy.org/) & [Scikit-learn](https://scikit-learn.org/) – numerical computing

---

## 📬 Questions?

Found a bug? Have a suggestion? Want to collaborate?

→ **[Open an issue](https://github.com/YOUR_USERNAME/modpack-ai/issues)** on GitHub.

Let's build the best open-source modpack recommender together! 🚀
