"""
semantic.py — ChromaDB vector search using sentence-transformers embeddings.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_DIR, EMBEDDING_MODEL, TOP_K_SEMANTIC

_chroma_client = None
_collection = None
_embed_model = None


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _chroma_client.get_collection("ricoh_docs")
    return _collection


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


def semantic_search(query: str, top_k: int = TOP_K_SEMANTIC) -> list[dict]:
    """
    Returns top_k chunks most semantically similar to query.
    Each result: { id, text, doc_name, page, score }
    """
    model = _get_embed_model()
    collection = _get_collection()

    query_emb = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_emb, n_results=top_k)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "doc_name": results["metadatas"][0][i].get("doc_name", ""),
            "page": results["metadatas"][0][i].get("page", 0),
            "score": 1 - results["distances"][0][i],  # cosine similarity
            "source": "semantic",
        })
    return chunks
