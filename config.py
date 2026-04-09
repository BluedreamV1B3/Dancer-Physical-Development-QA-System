import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency in offline mode
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _resolve_path(path_value: str) -> str:
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((BASE_DIR / path).resolve())

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Runtime backends
GRAPH_BACKEND = os.getenv("GRAPH_BACKEND", "local").lower()
GRAPH_STORE_PATH = os.getenv(
    "GRAPH_STORE_PATH",
    str(BASE_DIR / "data" / "graph_store.json"),
)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto").lower()
GENERATOR_BACKEND = os.getenv("GENERATOR_BACKEND", "auto").lower()

# Local embedding fallback
LOCAL_EMBEDDING_DIMENSIONS = int(os.getenv("LOCAL_EMBEDDING_DIMENSIONS", "256"))

# Neo4j legacy support
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")


def resolve_embedding_backend() -> str:
    if EMBEDDING_BACKEND == "openai":
        return "openai"
    if EMBEDDING_BACKEND == "local":
        return "local"
    return "openai" if OPENAI_API_KEY else "local"


def resolve_generator_backend() -> str:
    if GENERATOR_BACKEND == "openai":
        return "openai"
    if GENERATOR_BACKEND == "template":
        return "template"
    return "openai" if OPENAI_API_KEY else "template"


RESOLVED_EMBEDDING_BACKEND = resolve_embedding_backend()
RESOLVED_GENERATOR_BACKEND = resolve_generator_backend()
EMBEDDING_DIMENSIONS = (
    1536 if RESOLVED_EMBEDDING_BACKEND == "openai" else LOCAL_EMBEDDING_DIMENSIONS
)
GRAPH_STORE_PATH = _resolve_path(GRAPH_STORE_PATH)
