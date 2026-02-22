"""
app.py — Streamlit UI for the Ricoh Agentic RAG system.

Run with:
    streamlit run app.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

# ---- Page config ----
st.set_page_config(
    page_title="Ricoh AI Technical Support",
    page_icon="🖨",
    layout="wide",
)

# ---- Ricoh brand theme (minimal — base colours set in .streamlit/config.toml) ----
st.markdown("""
<style>
    /* Sidebar red left border */
    [data-testid="stSidebar"] { border-right: 3px solid #CC0000; }

    /* Active tab underline */
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 3px solid #CC0000 !important;
        color: #CC0000 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---- Header ----
st.markdown("""
<div style="padding:8px 0 4px 0;">
    <h1 style="margin:0; color:#CC0000;">Ricoh AI Technical Support</h1>
    <p style="margin:0; color:#666; font-size:0.85rem;">
        Agentic RAG &nbsp;·&nbsp; Llama 3.3 70B via Groq &nbsp;·&nbsp;
        Hybrid Search (BM25 + Semantic) &nbsp;·&nbsp; LangGraph
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---- Sidebar ----
with st.sidebar:
    st.header("Index Documents")
    st.caption("Run this once before asking questions.")

    if st.button("Build / Rebuild Index", type="primary"):
        with st.spinner("Deleting old index and rebuilding from scratch..."):
            try:
                from indexing.index import build_index
                stats = build_index()
                st.success(
                    f"Index built — {stats['total_docs']} documents, "
                    f"{stats['total_chunks']} chunks"
                )
                if stats.get("skipped_docs"):
                    st.warning(
                        f"{len(stats['skipped_docs'])} document(s) skipped "
                        f"(no extractable content):"
                    )
                    for d in stats["skipped_docs"]:
                        st.caption(f"• {d}")
            except Exception as e:
                st.error(f"Indexing failed: {e}")


# ---- Check index ----
from config import CHROMA_DIR, BM25_INDEX_PATH, DOCS_DIR
index_exists = os.path.exists(CHROMA_DIR) and os.path.exists(BM25_INDEX_PATH)

if not index_exists:
    st.warning(
        "No index found. Click **Build / Rebuild Index** in the sidebar to index your documents first."
    )

# ---- PDF bytes helper (cached so each PDF is read from disk only once) ----
@st.cache_data(show_spinner=False)
def get_pdf_bytes(doc_name: str) -> bytes | None:
    pdf_path = os.path.join(DOCS_DIR, doc_name)
    if not os.path.exists(pdf_path):
        return None
    with open(pdf_path, "rb") as f:
        return f.read()

# ---- Main Q&A ----
st.subheader("Ask a Technical Question")

question = st.text_area(
    "Question",
    placeholder="e.g. How do I configure a hot folder input device? What does error code E-0034 mean?",
    height=80,
)

ask_button = st.button("Ask", type="primary", disabled=not index_exists)

if ask_button and question.strip():
    with st.spinner("Agent is reasoning over your documents..."):
        try:
            from agent.graph import run_agent
            st.session_state["result"] = run_agent(question.strip())
        except Exception as e:
            st.error(f"Agent error: {e}")
            st.stop()

if "result" in st.session_state:
    result = st.session_state["result"]

    st.markdown("---")

    # ---- Two-column layout: Answer (left) | Details tabs (right) ----
    answer_col, detail_col = st.columns([6, 4])

    evidence = result.get("retrieved_evidence", [])
    sub_qs = result.get("sub_questions", [])
    reasoning_log = result.get("reasoning_log", [])
    iterations = result.get("iteration", 0)

    # ---- Left: Answer ----
    with answer_col:
        st.markdown("### Answer")
        st.markdown(result.get("final_answer", "No answer generated."))

    # ---- Right: Tabs ----
    with detail_col:
        entities = result.get("extracted_entities", [])
        tab_sources, tab_reasoning, tab_queries = st.tabs([
            f"Sources (top {min(len(evidence), 10)})",
            f"Agent Reasoning ({iterations} iter)",
            f"Sub-questions & Entities ({len(sub_qs)})",
        ])

        # Tab 1: Sources with download buttons (top 10)
        with tab_sources:
            if not evidence:
                st.info("No sources retrieved.")
            else:
                top_chunks = evidence[:10]
                raw_scores = [c.get("rrf_score", c.get("score", 0)) for c in top_chunks]
                max_s, min_s = max(raw_scores), min(raw_scores)
                score_range = max_s - min_s

                for i, chunk in enumerate(top_chunks, 1):
                    raw = chunk.get("rrf_score", chunk.get("score", 0))
                    relevance = round((raw - min_s) / score_range * 100) if score_range > 0 else 100

                    info_col, btn_col = st.columns([4, 1])
                    with info_col:
                        st.markdown(
                            f"**[{i}]** {chunk['doc_name']} — Page {chunk['page']}  \n"
                            f"Relevance: `{relevance}/100`"
                        )
                    with btn_col:
                        pdf_bytes = get_pdf_bytes(chunk["doc_name"])
                        if pdf_bytes:
                            st.download_button(
                                label="PDF",
                                data=pdf_bytes,
                                file_name=chunk["doc_name"],
                                mime="application/pdf",
                                key=f"dl_{i}_{chunk['id']}",
                            )

                    st.caption(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))
                    st.divider()

        # Tab 2: Agent reasoning trace
        with tab_reasoning:
            if not reasoning_log:
                st.info("No reasoning log.")
            for step in reasoning_log:
                st.write(f"• {step}")
            if result.get("evidence_summary"):
                st.divider()
                st.markdown("**Evidence Summary (pre-synthesis):**")
                st.caption(result["evidence_summary"])

        # Tab 3: Sub-questions, entities, and rewritten queries
        with tab_queries:
            if entities:
                st.markdown("**Extracted Entities:**")
                st.write(", ".join(f"`{e}`" for e in entities))
                st.divider()
            if not sub_qs:
                st.info("No sub-questions generated.")
            else:
                st.markdown("**Sub-questions:**")
            for sq in sub_qs:
                st.write(f"• {sq}")
            all_queries = result.get("all_queries_used", [])
            if len(all_queries) > len(sub_qs):
                st.markdown("**Rewritten queries:**")
                for q in all_queries[len(sub_qs):]:
                    st.write(f"• {q}")

# ---- Footer ----
st.markdown("---")
st.caption("DASSA · Hackathon RICOH")
