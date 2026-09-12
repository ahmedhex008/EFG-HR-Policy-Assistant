from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data" / "policies"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "8"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "8"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "4"))
RRF_K = int(os.getenv("RRF_K", "60"))
MIN_DENSE_SIMILARITY = float(os.getenv("MIN_DENSE_SIMILARITY", "0.35"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "hr_policies")
