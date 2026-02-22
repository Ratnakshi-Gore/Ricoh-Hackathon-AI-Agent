"""
hybrid.py — Reciprocal Rank Fusion (RRF) to combine semantic + BM25 results.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from retrieval.semantic import semantic_search
from retrieval.bm25 import bm25_search
from config import TOP_K_SEMANTIC, TOP_K_BM25, TOP_K_FINAL


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """
    Fuse multiple ranked result lists using RRF.
    result_lists: list of lists, each containing chunk dicts with an 'id' field.
    Returns: merged list of chunk dicts sorted by fused score, deduplicated.
    """
    fused_scores: dict[str, float] = {}
    chunk_data: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, chunk in enumerate(result_list):
            cid = chunk["id"]
            if cid not in fused_scores:
                fused_scores[cid] = 0.0
                chunk_data[cid] = chunk
            fused_scores[cid] += 1.0 / (k + rank + 1)

    sorted_ids = sorted(fused_scores, key=lambda x: fused_scores[x], reverse=True)

    results = []
    for cid in sorted_ids:
        entry = dict(chunk_data[cid])
        entry["rrf_score"] = fused_scores[cid]
        results.append(entry)
    return results


def hybrid_search(query: str, top_k: int = TOP_K_FINAL) -> list[dict]:
    """
    Run semantic + BM25 search, fuse with RRF, return top_k results.
    Each result: { id, text, doc_name, page, rrf_score, source }
    """
    semantic_results = semantic_search(query, top_k=TOP_K_SEMANTIC)
    bm25_results = bm25_search(query, top_k=TOP_K_BM25)

    fused = reciprocal_rank_fusion([semantic_results, bm25_results])
    return fused[:top_k]
