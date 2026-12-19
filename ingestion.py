"""Part 1: load -> split -> embed -> upsert. Run explicitly; never on import."""
import argparse
from collections import defaultdict
from functools import lru_cache

from config import (
    ROOT, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, EMBEDDING_DIMENSION,
    PINECONE_INDEX_NAME, PINECONE_NAMESPACE, get_embeddings, get_pinecone,
)
from ingest_utils import chunk_id, source_metadata, validate_dimensions
from sources import BLOGS, LOCAL_FILES


def load_documents(selection: str = "all") -> list:
    from langchain_core.documents import Document
    from langchain_unstructured import UnstructuredLoader

    if selection not in {"all", "local", "blogs"}:
        raise ValueError("Invalid source selection")
    documents = []
    entries = []
    if selection in {"all", "blogs"}:
        entries.extend((url, title, "blog") for url, title in BLOGS.items())
    if selection in {"all", "local"}:
        entries.extend((name, title, "local") for name, title in LOCAL_FILES.items())

    for source, title, kind in entries:
        if kind == "blog":
            loader = UnstructuredLoader(web_url=source, partition_via_api=False)
        else:
            path = ROOT / "data" / source
            if not path.is_file():
                raise FileNotFoundError(path)
            options = {"strategy": "fast"} if path.suffix == ".pdf" else {}
            loader = UnstructuredLoader(file_path=str(path), partition_via_api=False, **options)

        # Unstructured returns individual elements. Reassemble by page before
        # splitting, so chunks preserve neighboring sentences and page metadata.
        grouped = defaultdict(list)
        for element in loader.load():
            text = element.page_content.strip()
            category = element.metadata.get("category")
            if not text or category in {"Header", "Footer", "PageBreak"}:
                continue
            page = element.metadata.get("page_number") if source.endswith(".pdf") else None
            if not isinstance(page, int) or isinstance(page, bool) or page < 1:
                page = None
            grouped[page].append(text)
        if not grouped:
            raise ValueError(f"No usable text extracted from {source}")
        for page, texts in grouped.items():
            documents.append(Document(
                page_content="\n\n".join(texts),
                metadata=source_metadata(source, title, kind, page),
            ))
        print(f"Loaded: {title} ({len(grouped)} document group(s))")
    return documents


def split_documents(documents: list) -> list:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # cl100k_base is an approximate token counter, not NVIDIA's tokenizer.
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    counts = defaultdict(int)
    for chunk in chunks:
        source, page = chunk.metadata["source"], chunk.metadata.get("page")
        key = (source, page)
        position = counts[key]
        counts[key] += 1
        chunk.metadata["chunk_id"] = chunk_id(source, page, position, chunk.page_content)
    return chunks


def validate_index():
    """Read index configuration; never create or delete indexes automatically."""
    pc = get_pinecone()
    if not pc.has_index(PINECONE_INDEX_NAME):
        raise RuntimeError(f"Create Pinecone index '{PINECONE_INDEX_NAME}' first (see README).")
    description = pc.describe_index(PINECONE_INDEX_NAME)
    validate_dimensions(description.dimension, EMBEDDING_DIMENSION)
    if description.metric != "cosine":
        raise ValueError("This project expects a cosine Pinecone index.")
    if not description.status["ready"]:
        raise RuntimeError("Pinecone index is not ready yet.")
    return pc.Index(host=description.host)


@lru_cache(maxsize=1)
def get_vectorstore():
    from langchain_pinecone import PineconeVectorStore

    return PineconeVectorStore(index=validate_index(), embedding=get_embeddings(),
                               namespace=PINECONE_NAMESPACE)


def get_retriever(scope: str = "public"):
    if scope not in {"public", "internal"}:
        raise ValueError("Scope must be public or internal.")
    # Teaching boundary, NOT user authorization. Internal scope searches only
    # the synthetic offline corpus; public scope searches only public articles.
    return get_vectorstore().as_retriever(search_kwargs={
        "k": TOP_K, "filter": {"visibility": {"$eq": scope}},
    })


def index_documents(chunks: list) -> int:
    if not chunks:
        raise ValueError("Nothing to index.")
    # Test both embedding modes before any writes.
    embeddings = get_embeddings()
    validate_dimensions(len(embeddings.embed_query("dimension check")), EMBEDDING_DIMENSION)
    passage = embeddings.embed_documents(["dimension check"])
    validate_dimensions(len(passage[0]), EMBEDDING_DIMENSION)
    store = get_vectorstore()
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    stored_ids = store.add_documents(documents=chunks, ids=ids)
    return len(stored_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["all", "local", "blogs"], default="all")
    parser.add_argument("--write", action="store_true", help="Explicitly upsert to Pinecone")
    args = parser.parse_args()
    documents = load_documents(args.source)
    chunks = split_documents(documents)
    print(f"Prepared {len(documents)} document groups and {len(chunks)} chunks.")
    if not chunks:
        raise ValueError("No chunks generated.")
    print("First chunk preview:", chunks[0].page_content[:500])
    print("Metadata:", chunks[0].metadata)
    if args.write:
        print(f"Upsert acknowledged for {index_documents(chunks)} chunk IDs.")
        print("Pinecone query visibility may lag briefly; run retrieval afterwards.")
    else:
        print("Dry run only: no embedding or Pinecone calls. Use --write to index.")


if __name__ == "__main__":
    main()
