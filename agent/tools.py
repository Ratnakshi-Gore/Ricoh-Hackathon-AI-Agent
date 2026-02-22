"""
tools.py — Four distinct tools used by the agent:
  1. retriever_tool    — hybrid search (BM25 + semantic + RRF)
  2. query_rewriter_tool — rewrites queries based on evidence gaps
  3. summarizer_tool   — condenses evidence chunks before synthesis
  4. verifier_tool     — checks answer claims against evidence (not used in graph)
"""
import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from groq import Groq
from config import GROQ_API_KEY, LLM_MODEL
from retrieval.hybrid import hybrid_search
from agent.prompts import (
    QUERY_REWRITER_PROMPT,
    SUMMARIZE_PROMPT,
    VERIFY_PROMPT,
)
from logging_config import get_logger

logger = get_logger("agent.tools")

_groq_client = None


def get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def call_llm(prompt: str, temperature: float = 0.1) -> str:
    """Call the Groq LLM and return the response text."""
    logger.debug("LLM call | model=%s | prompt_len=%d", LLM_MODEL, len(prompt))
    client = get_groq_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=2048,
    )
    result = response.choices[0].message.content.strip()
    logger.debug("LLM response | len=%d | preview=%r", len(result), result[:120])
    return result


def call_llm_json(prompt: str) -> list | dict:
    """Call LLM and parse JSON response. Falls back gracefully on failure."""
    raw = call_llm(prompt)
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed on primary attempt, trying fallback extraction")
        for char in ["[", "{"]:
            idx = raw.find(char)
            if idx != -1:
                try:
                    return json.loads(raw[idx:])
                except Exception:
                    pass
        logger.error("JSON parse failed entirely, returning empty list")
        return []


# ---------------------------------------------------------------------------
# Tool 1: Retriever
# ---------------------------------------------------------------------------

def retriever_tool(query: str, top_k: int = 5) -> list[dict]:
    """
    Hybrid search tool — combines BM25 keyword search and semantic vector
    search, then fuses results with Reciprocal Rank Fusion (RRF).
    Returns top_k ranked evidence chunks.
    """
    logger.debug("Retrieval | query=%r | top_k=%d", query[:80], top_k)
    results = hybrid_search(query, top_k=top_k)
    logger.info(
        "Retrieval | query=%r | results=%d | top_score=%.4f",
        query[:80],
        len(results),
        results[0].get("rrf_score", 0) if results else 0,
    )
    return results


# ---------------------------------------------------------------------------
# Tool 2: Query Rewriter
# ---------------------------------------------------------------------------

def query_rewriter_tool(question: str, previous_queries: list[str], gaps: list[str], entities: list[str] | None = None) -> list[str]:
    """
    Rewrites search queries based on identified evidence gaps.
    Uses extracted entities to generate more targeted queries.
    Returns a list of new, targeted search queries.
    """
    logger.debug("Query rewriter | gaps=%s | entities=%s", gaps, entities)
    prompt = QUERY_REWRITER_PROMPT.format(
        question=question,
        entities=json.dumps(entities or []),
        previous_queries=json.dumps(previous_queries),
        gaps=json.dumps(gaps),
    )
    result = call_llm_json(prompt)
    if isinstance(result, list) and result:
        new_queries = [str(q) for q in result if q]
        logger.info("Query rewriter | new queries: %s", new_queries)
        return new_queries
    logger.warning("Query rewriter returned no usable queries, falling back to original question")
    return [question]


# ---------------------------------------------------------------------------
# Tool 3: Summarizer
# ---------------------------------------------------------------------------

def summarizer_tool(chunks: list[dict]) -> str:
    """
    Condenses multiple evidence chunks into a structured summary.
    Preserves technical details while reducing token load for synthesis.
    """
    if not chunks:
        return ""

    logger.debug("Summarizer | condensing %d chunks", len(chunks))

    def _chunk_header(c: dict) -> str:
        parts = [c["doc_name"]]
        if c.get("breadcrumb"):
            parts.append(c["breadcrumb"])
        parts.append(f"Page {c['page']}")
        return ", ".join(parts)

    chunk_text = "\n\n---\n\n".join(
        f"[{_chunk_header(c)}]\n{c['text']}"
        for c in chunks
    )
    prompt = SUMMARIZE_PROMPT.format(chunks=chunk_text)
    summary = call_llm(prompt)
    logger.debug("Summarizer | summary_len=%d", len(summary))
    return summary


# ---------------------------------------------------------------------------
# Tool 4: Verifier (kept for reference; removed from graph to save tokens)
# ---------------------------------------------------------------------------

def verifier_tool(answer: str, chunks: list[dict]) -> str:
    """
    Checks every claim in the answer against retrieved evidence.
    Flags unsupported claims with [UNVERIFIED].
    """
    logger.debug("Verifier | answer_len=%d | evidence_chunks=%d", len(answer), len(chunks))
    evidence_text = format_evidence(chunks)
    prompt = VERIFY_PROMPT.format(answer=answer, evidence=evidence_text)
    verified = call_llm(prompt)
    logger.debug("Verifier | verified_len=%d", len(verified))
    return verified


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_evidence(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable evidence block for the LLM.
    Includes document name, section/breadcrumb, page, and chunk ID for full traceability.
    """
    parts = []
    for c in chunks:
        header_parts = [c["doc_name"]]
        if c.get("breadcrumb"):
            header_parts.append(f"Section: {c['breadcrumb']}")
        header_parts.append(f"Page {c['page']}")
        header_parts.append(f"Chunk: {c['id']}")
        header = " | ".join(header_parts)
        parts.append(f"[{header}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)
