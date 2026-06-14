# Modpack AI: AI-Powered Minecraft Modpack Recommender

An intelligent recommendation system for Minecraft modpacks powered by collaborative filtering, semantic embeddings, graph analysis, and LLM enrichment.

## Features

- **Vibe-based Recommendations**: Select modpack vibes (e.g., "exploration", "magic", "tech") to get personalized recommendations
- **Version & Loader Filtering**: Filter by Minecraft version and mod loader (Fabric, Forge, NeoForge)
- **Dependency Resolution**: Automatically includes required dependencies for recommended mods
- **Conflict Detection**: Identifies incompatible mod combinations and mechanic conflicts
- **Graph Analysis**: Computes anchor mods, addon relationships, and competitor pairs per category
- **Semantic Search**: Fine-tuned embeddings for mod similarity and archetype discovery
- **LLM Enrichment**: Uses Ollama to extract mod function, mechanics, role, and complexity
- **Web UI**: Interactive FastAPI interface for real-time recommendations

## Current Achievements

- **20,000+ mods** collected from Modrinth API
- **16,982 modpacks** with 1.47M pack–mod associations
- **Trained ALS model** with IDF weighting and temporal factors
- **LLM enrichment** for 3,000 most-downloaded mods (extensible to all 20k)
- **665 global anchor mods** + category-specific anchors
- **16 pack archetypes** via clustering and embeddings
- **13,506 addon relationships** and **4,410 mechanic conflicts** detected

## Architecture

```
Modpack AI Pipeline
├── Data Collection (Modrinth API)
│   ├── Fetch top mods & modpacks
│   ├── Resolve dependencies
│   ├── Parse .mrpack files
│   └── Health scoring (GitHub API)
├── Training (Graph + ML)
│   ├── Build co-occurrence matrix
│   ├── ALS collaborative filtering
│   ├── Semantic embeddings (sentence-transformers)
│   ├── Graph analysis (centrality, clusters, conflicts)
│   └── Pack archetypes
├── LLM Enrichment (Ollama)
│   ├── Extract primary_function, mechanics, role
│   ├── Classify complexity & fine_tags
│   └── Cache results in database
└── Inference (FastAPI)
    ├── Pack embedding lookup
    ├── Mod ranking (ALS + embeddings + filters)
    ├── Dependency resolution & conflict detection
    └── Web UI (index.html)
```

## Setup

### Prerequisites

- Python 3.10+
- Ollama (for LLM enrichment): [ollama.ai](https://ollama.ai)
- SQLite3 (included with Python)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/modpack-ai.git
   cd modpack-ai
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the pre-built database:**
   - Download `mods.db` from [Google Drive](https://drive.google.com/file/d/1eG1mINtOlHvjTCi-NvwdugjFUGgYCtha/view?usp=sharing)
   - Place it in the `data/` folder:
     ```bash
     mkdir -p data
     # Copy mods.db to data/mods.db
     ```

### Quick Start

1. **Start Ollama** (required for LLM enrichment):
   ```bash
   ollama serve
   # In another terminal: ollama pull qwen2.5:3b
   ```

2. **Run the web server:**
   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000
   ```

3. **Open your browser:**
   Navigate to `http://localhost:8000`

### Full Pipeline (Optional)

If you want to rebuild from scratch:

```bash
# Collect data (limit=1000 for testing, up to 20000 for full)
python collect.py --limit 1000

# Fix missing dependencies
python fix_dependencies.py

# Train models
python train.py --gpu  # or --cpu for CPU-only

# Enrich with LLM (covers most-downloaded mods)
python enrich_with_llm.py --limit 1000

# Fine-tune embeddings (optional)
python finetune_embeddings.py --batch-size 32

# Run recommendations
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Known Limitations & Bugs

1. **Mechanic Conflicts Detection**: Too aggressive – produces false positives (e.g., Create: Totem Factory vs Dynamic Lights). Disabled by default in recommendations.
2. **Library Filtering**: Library mods (Fabric API, GeckoLib, Cloth Config) sometimes appear in recommendations instead of being hidden as dependencies.
3. **Loader Mixing**: When `loader_pref="any"`, the system may mix Fabric and Forge mods. Currently defaults to Fabric to avoid this.
4. **LLM Coverage**: Only 3,000 mods enriched; needs processing for all 20,000.
5. **Embeddings on Windows**: Fine-tuning fails with multiprocessing; requires `num_workers=0`.
6. **ALS on CPU**: Implicit library CUDA binding not installed; ALS runs on CPU (slower).
7. **Role Assignment**: Some library mods misclassified as "core" instead of "library".

## Contributing

We welcome contributions! Here are areas where help is needed:

- **Fix mechanic conflicts detection** – reduce false positives
- **Improve library filtering** – hide library mods better
- **Add CurseForge support** – extend data collection
- **Optimize training** – GPU acceleration, faster ALS
- **Write tests** – unit + integration test suite
- **Improve UI/UX** – better visualizations, pack cards
- **Add metrics dashboard** – recommendation quality evaluation

## License

MIT License. See [LICENSE](LICENSE) for details.

## Related Projects

- [Modrinth API](https://docs.modrinth.com) – Minecraft mod repository
- [sentence-transformers](https://www.sbert.net) – Semantic embeddings
- [implicit](https://github.com/benfred/implicit) – Collaborative filtering
- [Ollama](https://ollama.ai) – Local LLM inference
- [FastAPI](https://fastapi.tiangolo.com) – Web framework

## Troubleshooting

### Database not found
Download from [Google Drive](https://drive.google.com/file/d/1eG1mINtOlHvjTCi-NvwdugjFUGgYCtha/view?usp=sharing) and place in `data/`

### Ollama connection refused
Ensure Ollama is running: `ollama serve` in another terminal

### GPU/CUDA errors
Run with `--cpu` flag or install `implicit[cuda]` (if available)

### Slow embeddings on Windows
Use `num_workers=0` in `finetune_embeddings.py` (already configured)

## Contact

For questions or issues, open an [issue](https://github.com/your-username/modpack-ai/issues) on GitHub.
