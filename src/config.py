import os

RANDOM_SEED = 42

OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "gemma3:4b"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_TEMPERATURE = 0.0

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "manuales_incidencias"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ML_PATH = os.path.join(BASE_DIR, "data", "incidencias_ml.csv")
DOCS_RAG_DIR = os.path.join(BASE_DIR, "data", "docs_rag")
MODEL_PATH = os.path.join(BASE_DIR, "models", "modelo_prioridad.joblib")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
