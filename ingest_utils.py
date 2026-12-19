"""Small pure functions kept separate for offline testing."""
import hashlib
import json


def chunk_id(source: str, page: int | None, position: int, text: str) -> str:
    """Stable ID for an unchanged source, page, position and chunk text."""
    payload = json.dumps([source, page, position, text], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_metadata(source: str, title: str, source_type: str, page=None) -> dict:
    if source_type not in {"blog", "local"}:
        raise ValueError("source_type must be blog or local")
    metadata = {
        "source": source,
        "title": title,
        "source_type": source_type,
        "visibility": "public" if source_type == "blog" else "internal",
        "synthetic": source_type == "local",
    }
    if isinstance(page, int) and not isinstance(page, bool) and page > 0:
        metadata["page"] = page
    return metadata


def validate_dimensions(actual: int, expected: int) -> None:
    if actual != expected:
        raise ValueError(f"Embedding/index dimension mismatch: {actual} != {expected}. "
                         "Use a matching index and re-embed when changing models.")
