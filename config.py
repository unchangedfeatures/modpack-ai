"""Central configuration for Modpack AI pipeline."""
from pathlib import Path
import httpx

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = DATA_DIR / "mods.db"
EMBEDDINGS_PATH = MODELS_DIR / "embeddings.npy"
MAPPINGS_PATH = MODELS_DIR / "mappings.pkl"
COOCCURRENCE_PATH = MODELS_DIR / "cooccurrence.npy"
ALS_MODEL_PATH = MODELS_DIR / "als_model.npz"
DEDUP_MOD_IDS_PATH = MODELS_DIR / "dedup_mod_ids.json"
TRAIN_CHECKPOINT_PATH = MODELS_DIR / "train_checkpoint.json"
TRAINING_INFO_PATH = MODELS_DIR / "training_info.json"

# Modrinth API
MODRINTH_BASE = "https://api.modrinth.com/v2"
USER_AGENT = "modpack-ai/1.0 (github.com/anthropic/modpack-ai)"
DEFAULT_LOADER = "fabric"

# Collection targets
TOP_MODS_LIMIT = 20000
TOP_MODPACKS_LIMIT = 20000
SEARCH_PAGE_SIZE = 100

# Rate limiting (Modrinth: 300 req/min = 5 req/s)
MAX_CONCURRENT_REQUESTS = 6
REQUEST_SLEEP = 0.35
SEARCH_CONCURRENT = 30
SEARCH_SLEEP = 0.15
RETRY_ATTEMPTS = 4
RETRY_SLEEP = 5.0

# HTTP Timeouts
SEARCH_TIMEOUT = httpx.Timeout(90.0, connect=20.0)
ENRICH_TIMEOUT = httpx.Timeout(60.0, connect=20.0)

# Sentence Transformers
SENTENCE_MODEL = MODELS_DIR / "finetuned_embeddings"
FINETUNED_MODEL = MODELS_DIR / "finetuned_embeddings"
MAX_DESC_CHARS = 800

# Pack quality filtering
MIN_PACK_MODS = 5
MAX_PACK_MODS = 300

# Graph analysis thresholds
ANCHOR_THRESHOLD = 0.05
ADDON_ASYMMETRY_THRESHOLD = 0.8
PMI_COMPETITOR_THRESHOLD = -2.0

# Pack archetypes
NUM_ARCHETYPES = 8

# API server
API_HOST = "0.0.0.0"
API_PORT = 8000
DEFAULT_TOP_N = 10
MAX_TOP_N = 50

# Enrichment
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"
ENRICHMENT_BATCH_SIZE = 1
ENRICHMENT_TIMEOUT = 120


def ensure_dirs():
    """Create necessary directories if they don't exist."""
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print("Config initialized successfully")
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Models directory: {MODELS_DIR}")
