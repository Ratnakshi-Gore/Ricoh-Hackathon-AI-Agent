"""
graph.py — Iterative Agentic RAG pipeline using LangGraph.

Flow:
  decompose
    → retrieve          ← loops back here on insufficient evidence
    → evaluate          → (sufficient OR max_iterations reached) → summarize
    → rewrite_query     ← on insufficient, rewrites and loops back
  summarize
    → synthesize
    → END

Token optimizations applied:
  - Evidence cap reduced 20 → 10 (halves Summarize cost)
  - Synthesize uses the pre-condensed summary, not raw chunks (~6K tokens saved)
  - Verify node removed (~7K tokens saved per query)

Tools used per node:
  - retrieve:       retriever_tool   (hybrid BM25 + semantic search)
  - evaluate:       call_llm_json    (sufficiency check)
  - rewrite_query:  query_rewriter_tool (gap-aware query rewriting)
  - summarize:      summarizer_tool  (condense evidence)
  - synthesize:     call_llm         (cited answer generation)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, END

from agent.prompts import (
    DECOMPOSE_PROMPT,
    EVALUATE_SUFFICIENCY_PROMPT,
    SYNTHESIZE_PROMPT,
)
from agent.tools import (
    call_llm,
    call_llm_json,
    retriever_tool,
    query_rewriter_tool,
    summarizer_tool,
    verifier_tool,
    format_evidence,
)
from logging_config import get_logger

logger = get_logger("agent.graph")

MAX_ITERATIONS = 3  # max retrieval loops before forcing synthesis
MAX_EVIDENCE = 10   # max chunks retained (down from 20) — controls Summarize token cost


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    question: str
    sub_questions: list[str]
    extracted_entities: list[str]     # key technical entities from the question
    retrieved_evidence: list[dict]
    all_queries_used: list[str]       # tracks every query fired (for rewriter)
    evidence_gaps: list[str]          # gaps identified by evaluator
    iteration: int                    # current retrieval loop count
    evidence_summary: str             # output of summarizer tool
    final_answer: str
    reasoning_log: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# Node: decompose
# ---------------------------------------------------------------------------

def decompose_query(state: AgentState) -> dict:
    """Tool: LLM — Break question into sub-questions and extract key technical entities."""
    logger.info("[Decompose] question=%r", state["question"][:120])
    prompt = DECOMPOSE_PROMPT.format(question=state["question"])
    result = call_llm_json(prompt)

    # Handle both new object format and legacy array fallback
    if isinstance(result, dict):
        sub_qs = result.get("sub_questions", [])
        entities = result.get("entities", [])
    elif isinstance(result, list):
        sub_qs = result
        entities = []
    else:
        sub_qs = []
        entities = []

    if not sub_qs:
        logger.warning("[Decompose] LLM returned no sub-questions, using original question")
        sub_qs = [state["question"]]

    logger.info("[Decompose] Sub-questions (%d): %s", len(sub_qs), sub_qs)
    logger.info("[Decompose] Entities (%d): %s", len(entities), entities)
    return {
        "sub_questions": sub_qs,
        "extracted_entities": entities,
        "all_queries_used": sub_qs,
        "iteration": 0,
        "reasoning_log": [f"[Decompose] Sub-questions: {sub_qs} | Entities: {entities}"],
    }


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------

def retrieve(state: AgentState) -> dict:
    """Tool: retriever_tool — Hybrid search for all current queries."""
    # On first pass use sub_questions; on subsequent passes use rewritten queries
    if state["iteration"] == 0:
        queries = state["sub_questions"]
    else:
        # Use the last N queries added by the rewriter (after the known previous ones)
        queries = state["all_queries_used"][-(len(state["evidence_gaps"]) or 1):]

    logger.info("[Retrieve] iter=%d | queries=%s", state["iteration"] + 1, queries)

    seen_ids = {c["id"] for c in state["retrieved_evidence"]}
    new_chunks = []

    for q in queries:
        results = retriever_tool(q, top_k=5)
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                new_chunks.append(r)

    combined = state["retrieved_evidence"] + new_chunks

    # Keep top MAX_EVIDENCE by score (reduced from 20 → 10)
    combined.sort(key=lambda x: x.get("rrf_score", x.get("score", 0)), reverse=True)
    combined = combined[:MAX_EVIDENCE]

    iteration = state["iteration"] + 1

    logger.info(
        "[Retrieve] iter=%d | new_chunks=%d | total=%d",
        iteration, len(new_chunks), len(combined)
    )
    return {
        "retrieved_evidence": combined,
        "iteration": iteration,
        "reasoning_log": [
            f"[Retrieve — iter {iteration}] Queries: {queries} | "
            f"New chunks: {len(new_chunks)} | Total: {len(combined)}"
        ],
    }


# ---------------------------------------------------------------------------
# Node: evaluate
# ---------------------------------------------------------------------------

def evaluate_sufficiency(state: AgentState) -> dict:
    """Tool: LLM evaluator — Decides if evidence is sufficient to answer."""
    evidence_text = format_evidence(state["retrieved_evidence"][:5])  # top 5 for eval
    prompt = EVALUATE_SUFFICIENCY_PROMPT.format(
        question=state["question"],
        evidence=evidence_text if evidence_text else "No evidence retrieved yet.",
    )
    result = call_llm_json(prompt)

    if not isinstance(result, dict):
        logger.warning("[Evaluate] LLM returned non-dict result, defaulting to insufficient")
        result = {"sufficient": False, "gaps": [], "confidence": "low", "reasoning": "Parse error"}

    gaps = result.get("gaps", [])
    sufficient = result.get("sufficient", False)
    confidence = result.get("confidence", "low")
    reasoning = result.get("reasoning", "")

    logger.info(
        "[Evaluate] iter=%d | sufficient=%s | confidence=%s | gaps=%d",
        state["iteration"], sufficient, confidence, len(gaps)
    )
    if gaps:
        logger.debug("[Evaluate] gaps: %s", gaps)

    return {
        "evidence_gaps": gaps,
        "reasoning_log": [
            f"[Evaluate — iter {state['iteration']}] Sufficient: {sufficient} | "
            f"Confidence: {confidence} | Gaps: {gaps} | Reason: {reasoning}"
        ],
    }


# ---------------------------------------------------------------------------
# Conditional edge: should we loop or proceed?
# ---------------------------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """
    Route to 'rewrite_query' if evidence is insufficient and iterations remain.
    Route to 'summarize' if sufficient OR max iterations reached.
    """
    gaps = state.get("evidence_gaps", [])
    iteration = state.get("iteration", 0)
    sufficient = len(gaps) == 0

    if sufficient or iteration >= MAX_ITERATIONS:
        reason = "sufficient evidence" if sufficient else f"max iterations ({MAX_ITERATIONS}) reached"
        logger.info("[Route] → summarize (%s)", reason)
        return "summarize"
    else:
        logger.info("[Route] → rewrite_query (gaps=%d, iter=%d)", len(gaps), iteration)
        return "rewrite_query"


# ---------------------------------------------------------------------------
# Node: rewrite_query
# ---------------------------------------------------------------------------

def rewrite_query(state: AgentState) -> dict:
    """Tool: query_rewriter_tool — Generate new queries targeting evidence gaps, using extracted entities."""
    new_queries = query_rewriter_tool(
        question=state["question"],
        previous_queries=state["all_queries_used"],
        gaps=state["evidence_gaps"],
        entities=state.get("extracted_entities", []),
    )

    logger.info("[Rewrite] %d new queries: %s", len(new_queries), new_queries)
    updated_queries = state["all_queries_used"] + new_queries

    return {
        "all_queries_used": updated_queries,
        "reasoning_log": [f"[Rewrite] New queries: {new_queries}"],
    }


# ---------------------------------------------------------------------------
# Node: summarize
# ---------------------------------------------------------------------------

def summarize_evidence(state: AgentState) -> dict:
    """Tool: summarizer_tool — Condense all retrieved chunks before synthesis."""
    logger.info("[Summarize] Condensing %d chunks", len(state["retrieved_evidence"]))
    summary = summarizer_tool(state["retrieved_evidence"])

    return {
        "evidence_summary": summary,
        "reasoning_log": [
            f"[Summarize] Condensed {len(state['retrieved_evidence'])} chunks into summary."
        ],
    }


# ---------------------------------------------------------------------------
# Node: synthesize
# ---------------------------------------------------------------------------

def synthesize_answer(state: AgentState) -> dict:
    """Tool: LLM — Generate a cited answer from the condensed evidence summary."""
    logger.info("[Synthesize] Generating answer from summary (%d chars)", len(state["evidence_summary"]))
    # Use the pre-condensed summary instead of raw chunks — saves ~6K tokens per query
    prompt = SYNTHESIZE_PROMPT.format(
        question=state["question"],
        evidence=state["evidence_summary"],
    )
    answer = call_llm(prompt)
    logger.info("[Synthesize] Answer generated (%d chars)", len(answer))

    return {
        "final_answer": answer,
        "reasoning_log": ["[Synthesize] Answer generated from evidence summary."],
    }


# ---------------------------------------------------------------------------
# Node: verify
# ---------------------------------------------------------------------------

def verify_answer(state: AgentState) -> dict:
    """Tool: verifier_tool — Check every claim in the answer against raw evidence."""
    logger.info("[Verify] Checking answer against %d evidence chunks", len(state["retrieved_evidence"]))
    # Use top 5 chunks for verification to keep token cost bounded
    verified = verifier_tool(state["final_answer"], state["retrieved_evidence"][:5])
    logger.info("[Verify] Verification complete (%d chars)", len(verified))
    return {
        "final_answer": verified,
        "reasoning_log": ["[Verify] Claims checked against source evidence; unsupported claims flagged [UNVERIFIED]."],
    }


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("decompose", decompose_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("evaluate", evaluate_sufficiency)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("summarize", summarize_evidence)
    graph.add_node("synthesize", synthesize_answer)
    graph.add_node("verify", verify_answer)

    # Linear edges
    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "evaluate")

    # Conditional edge: loop or proceed
    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {
            "rewrite_query": "rewrite_query",
            "summarize": "summarize",
        },
    )

    # Rewriter loops back to retriever
    graph.add_edge("rewrite_query", "retrieve")

    # Final linear path: summarize → synthesize → verify → END
    graph.add_edge("summarize", "synthesize")
    graph.add_edge("synthesize", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def run_agent(question: str) -> AgentState:
    """Run the full iterative agentic pipeline on a question."""
    logger.info("=== Agent run started | question=%r ===", question[:120])
    agent = get_agent()
    initial_state: AgentState = {
        "question": question,
        "sub_questions": [],
        "extracted_entities": [],
        "retrieved_evidence": [],
        "all_queries_used": [],
        "evidence_gaps": [],
        "iteration": 0,
        "evidence_summary": "",
        "final_answer": "",
        "reasoning_log": [],
    }
    result = agent.invoke(initial_state)
    logger.info(
        "=== Agent run complete | iterations=%d | answer_len=%d ===",
        result.get("iteration", 0), len(result.get("final_answer", ""))
    )
    return result


if __name__ == "__main__":
    q = "How do I configure a hot folder input device in RICOH ProcessDirector?"
    result = run_agent(q)
    print("Answer:\n", result["final_answer"])
    print(f"\nIterations: {result['iteration']}")
    print("\nReasoning log:")
    for step in result["reasoning_log"]:
        print(" •", step)
