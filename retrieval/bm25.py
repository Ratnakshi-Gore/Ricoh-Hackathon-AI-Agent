"""
bm25.py — BM25 keyword search using rank_bm25.
Critical for exact matches: error codes, model numbers, config property names.
"""
import os
import sys
import pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import BM25_INDEX_PATH, TOP_K_BM25

_bm25_data = None


def _load_bm25():
    global _bm25_data
    if _bm25_data is None:
        if not os.path.exists(BM25_INDEX_PATH):
            raise FileNotFoundError(
                f"BM25 index not found at {BM25_INDEX_PATH}. "
                "Run `python -m indexing.index` first."
            )
        with open(BM25_INDEX_PATH, "rb") as f:
            _bm25_data = pickle.load(f)
    return _bm25_data


def bm25_search(query: str, top_k: int = TOP_K_BM25) -> list[dict]:
    """
    Returns top_k chunks by BM25 keyword relevance.
    Each result: { id, text, doc_name, page, score }
    """
    data = _load_bm25()
    bm25 = data["bm25"]
    chunk_ids = data["chunk_ids"]
    chunks_map = data["chunks"]

    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)

    # Get top_k indices sorted by score descending
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        cid = chunk_ids[idx]
        chunk = chunks_map[cid]
        results.append({
            "id": cid,
            "text": chunk["text"],
            "doc_name": chunk["doc_name"],
            "page": chunk["page"],
            "score": float(scores[idx]),
            "source": "bm25",
        })
    return results
