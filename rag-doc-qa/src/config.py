from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_db"
COLLECTION = "docs"

EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800          # characters (~150-200 words)
CHUNK_OVERLAP = 120       # keeps sentences that straddle a boundary
TOP_K = 4                 # chunks given to the LLM
MIN_SCORE = 0.25          # cosine similarity below this = "not in documents"

LLM_MODEL = "llama3.2:3b"  # or "mistral"
TEMPERATURE = 0.1          # low = fewer made-up details
