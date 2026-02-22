"""
index.py — Builds and persists the ChromaDB vector index and BM25 index.
Run this once (or whenever docs change) before using the agent.

Usage:
    python -m indexing.index
"""
import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from config import (
    DOCS_DIR, CHROMA_DIR, BM25_INDEX_PATH,
    EMBEDDING_MODEL, TOP_K_SEMANTIC
)
from indexing.parse_docs import parse_all_docs
from indexing.chunk import chunk_pages
from logging_config import get_logger

logger = get_logger("index")


def build_index(force_rebuild: bool = True) -> dict:
    """
    Parse docs, embed chunks, store in ChromaDB, save BM25 index.
    Always deletes existing index before rebuilding.
    Returns a stats dict with indexed document details.
    """
    logger.info("=== Index build started ===")

    # --- ChromaDB client ---
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Always delete existing collection
    existing = [c.name for c in chroma_client.list_collections()]
    if "ricoh_docs" in existing:
        chroma_client.delete_collection("ricoh_docs")
        logger.info("Deleted existing ChromaDB collection 'ricoh_docs'")

    collection = chroma_client.create_collection(
        name="ricoh_docs",
        metadata={"hnsw:space": "cosine"}
    )
    logger.info("Created new ChromaDB collection 'ricoh_docs'")

    # --- Parse & chunk ---
    logger.info("Parsing documents from: %s", DOCS_DIR)
    print("Parsing documents...")
    pages = parse_all_docs(DOCS_DIR)
    logger.info("Pages extracted: %d", len(pages))

    print("Chunking...")
    chunks = chunk_pages(pages)
    logger.info("Chunks created: %d", len(chunks))

    # --- Detect skipped documents ---
    # Compare all files in DOCS_DIR to what actually made it into chunks
    all_files = set(
        f for f in os.listdir(DOCS_DIR)
        if f.lower().endswith((".pdf", ".docx"))
    )
    indexed_names = set(c["doc_name"] for c in chunks)
    skipped_docs = sorted(all_files - indexed_names)
    if skipped_docs:
        logger.warning(
            "%d document(s) skipped (no extractable content or all chunks < 30 chars): %s",
            len(skipped_docs), skipped_docs
        )
    else:
        logger.info("All %d documents produced at least one chunk", len(all_files))

    # Collect per-document stats
    doc_stats: dict[str, dict] = {}
    for c in chunks:
        name = c["doc_name"]
        if name not in doc_stats:
            doc_stats[name] = {"chunks": 0, "pages": set(), "file_type": c.get("file_type", "")}
        doc_stats[name]["chunks"] += 1
        doc_stats[name]["pages"].add(c["page"])

    # --- Embed ---
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [c["text"] for c in chunks]
    logger.info("Embedding %d chunks...", len(texts))
    print(f"Embedding {len(texts)} chunks (this may take a few minutes)...")

    BATCH_SIZE = 256
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        embs = embed_model.encode(batch, show_progress_bar=False).tolist()
        all_embeddings.extend(embs)
        print(f"  Embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)}", end="\r")
    print()
    logger.info("Embedding complete")

    # --- Store in ChromaDB ---
    logger.info("Storing chunks in ChromaDB...")
    print("Adding to ChromaDB...")
    CHROMA_BATCH = 500
    for i in range(0, len(chunks), CHROMA_BATCH):
        batch_chunks = chunks[i : i + CHROMA_BATCH]
        batch_embs = all_embeddings[i : i + CHROMA_BATCH]
        collection.add(
            ids=[c["id"] for c in batch_chunks],
            documents=[c["text"] for c in batch_chunks],
            embeddings=batch_embs,
            metadatas=[
                {
                    "doc_name": c["doc_name"],
                    "page": c["page"],
                    "file_type": c["file_type"],
                    "breadcrumb": c.get("breadcrumb", ""),
                    "title": c.get("title", ""),
                }
                for c in batch_chunks
            ],
        )
        print(f"  Stored {min(i + CHROMA_BATCH, len(chunks))}/{len(chunks)}", end="\r")
    print()
    logger.info("ChromaDB storage complete")

    # --- BM25 index ---
    logger.info("Building BM25 index...")
    print("Building BM25 index...")
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)

    bm25_data = {
        "bm25": bm25,
        "chunk_ids": [c["id"] for c in chunks],
        "chunks": {c["id"]: c for c in chunks},
    }
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25_data, f)
    logger.info("BM25 index saved to: %s", BM25_INDEX_PATH)

    logger.info(
        "=== Build complete: %d chunks from %d documents (%d skipped) ===",
        len(chunks), len(doc_stats), len(skipped_docs)
    )
    print(f"\nDone! Indexed {len(chunks)} chunks from {len(doc_stats)} documents.")

    return {
        "total_chunks": len(chunks),
        "total_docs": len(doc_stats),
        "skipped_docs": skipped_docs,
        "documents": [
            {
                "name": name,
                "chunks": info["chunks"],
                "pages": len(info["pages"]),
                "file_type": info["file_type"],
            }
            for name, info in sorted(doc_stats.items())
        ],
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force rebuild even if index exists")
    args = parser.parse_args()
    build_index(force_rebuild=args.force)
