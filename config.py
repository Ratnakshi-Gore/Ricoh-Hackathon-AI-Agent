import os
from dotenv import load_dotenv

load_dotenv()

# LLM — swap PROVIDER to switch between Groq and Gemini
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = "llama-3.3-70b-versatile"  # Groq — change to "gemini-1.5-flash" + update tools.py for Gemini

# Embedding model (runs locally)
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"  # fast; swap to "all-MiniLM-L6-v2" for better quality but slower performance

# Paths
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
BM25_INDEX_PATH = os.path.join(os.path.dirname(__file__), "bm25_index.pkl")

# Chunking
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# Retrieval
TOP_K_SEMANTIC = 5
TOP_K_BM25 = 5
TOP_K_FINAL = 5
