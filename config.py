"""Shared settings and lazy provider clients; importing this file makes no API calls."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
NVIDIA_EMBEDDING_MODEL = os.getenv("NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "knowledgepilot-ai")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "consoleflare-knowledge")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "2048"))
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4


def require_key(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Set {name} in .env before using this provider.")
    return value


@lru_cache(maxsize=1)
def get_llm():
    from langchain_groq import ChatGroq

    require_key("GROQ_API_KEY")
    return ChatGroq(model=GROQ_MODEL, temperature=0, max_retries=2, timeout=30)


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

    require_key("NVIDIA_API_KEY")
    return NVIDIAEmbeddings(model=NVIDIA_EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_pinecone():
    from pinecone import Pinecone

    return Pinecone(api_key=require_key("PINECONE_API_KEY"))
