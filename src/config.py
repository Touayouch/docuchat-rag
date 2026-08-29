import os

from dotenv import load_dotenv

load_dotenv()

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
MIN_CHUNK_LENGTH = 50

# Embedding
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto")
EMBEDDING_BATCH_SIZE = 32

# Vectorstore
VECTORSTORE_BACKEND = os.getenv("VECTORSTORE_BACKEND", "faiss")
VECTORSTORE_SAVE_PATH = "data/index"

# Retrieval
K_RETRIEVE = 10
K_FINAL = 3

# Reranker
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
USE_RERANKER = True

# Generator
LLM_MODEL = os.getenv("LLM_MODEL", "mistral")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_TEMPERATURE = 0.1
LLM_TIMEOUT = 60

# Upload
UPLOAD_DIR = "data/uploads"
