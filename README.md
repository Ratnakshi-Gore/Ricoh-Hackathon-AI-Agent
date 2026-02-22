# 🚀 HackVerse 2026 | DocuSense: Agentic AI Technical Support for RICOH ProcessDirector

**Company Track:** Ricoh &nbsp;·&nbsp; **Team Name:** Vibe Coders &nbsp;·&nbsp; **Team Members:** Pranit Katwe, Ratnakshi Gore

---

## 1️⃣ Problem Statement

**Which company problem did you choose?**
Ricoh Track: AI-Powered Technical Support for RICOH ProcessDirector (RPD).

**Restated in our own words:**
RICOH ProcessDirector is an enterprise document workflow platform backed by hundreds of pages of dense, technical manuals covering configuration, error codes, job scheduling, printer management, and workflow design. Support engineers and end-users currently must manually search through these documents to resolve issues, a slow, error-prone process that scales poorly and depends on individual expertise.

**End User:**
IT administrators, workflow engineers, and technical operators who manage and troubleshoot RICOH ProcessDirector installations in production environments.

**Why This Matters:**
Unresolved technical issues in document production environments cause measurable downtime. Faster, accurate, citation-backed answers directly reduce time-to-resolution, lower support costs, and reduce reliance on scarce senior engineers. Critically, the system must never hallucinate, incorrect technical guidance in a production environment can cause data loss or output failures.

---

## 2️⃣ Why We Chose This Problem

We selected the Ricoh track because it sits at the intersection of two hard problems: **enterprise knowledge retrieval** and **trustworthy AI**. The RPD documentation is large, technically dense, and structured in ways that break naive chunking strategies, making it a genuinely interesting engineering challenge.

The business impact is also concrete and measurable: every minute a support engineer spends manually searching manuals is a minute a production workflow is stalled. An AI system that returns a cited, step-by-step answer in seconds has immediate, quantifiable value.

From a technical standpoint, the challenge of ensuring factual fidelity (no hallucination) over domain-specific content, while still handling multi-step reasoning across multiple documents, attracted us toward an agentic architecture with iterative retrieval rather than a simple one-shot RAG approach.

---

## 3️⃣ Solution Overview

**DocuSense** is an Agentic Retrieval-Augmented Generation (RAG) system built on LangGraph that answers technical questions about RICOH ProcessDirector by reasoning iteratively over indexed documentation.

The system takes a natural-language technical question as input. It decomposes the question into focused sub-questions and extracts key technical entities (error codes, module names, property names). It then performs hybrid document search, combining BM25 keyword search and dense semantic vector search, fused with Reciprocal Rank Fusion (RRF) and loops iteratively, rewriting queries when evidence is insufficient. Retrieved evidence is condensed by a summarizer before a final cited answer is synthesized, with every claim traceable to a specific document, section, and page number. What makes DocuSense unique is its full **agentic loop**: it evaluates its own evidence quality, identifies gaps, rewrites queries, and only synthesizes when confident, mimicking how an expert support engineer would approach a hard question.

---

## 4️⃣ Architecture & System Design

### Pipeline Overview

```
User Question (natural language)
        │
        ▼
┌───────────────────────────────────┐
│  1. DECOMPOSE                     │
│  LLM breaks question into         │
│  sub-questions + extracts         │
│  key technical entities           │
│  (error codes, module names, etc) │
└──────────────┬────────────────────┘
               │
               ▼
┌───────────────────────────────────┐
│  2. RETRIEVE                      │
│  Hybrid Search per sub-question:  │
│    • BM25 keyword (rank_bm25)     │
│    • Semantic (ChromaDB +         │
│      BAAI/bge-base-en-v1.5)       │
│  Fused via Reciprocal Rank Fusion │
│  Top-10 chunks retained           │
└──────────────┬────────────────────┘
               │
               ▼
┌───────────────────────────────────┐
│  3. EVALUATE                      │
│  LLM assesses evidence quality:   │
│    • Is it sufficient?            │
│    • What gaps remain?            │
│    • Confidence level?            │
└──────────┬────────────────────────┘
           │
     ┌─────┴──────────────────┐
     │ Sufficient OR           │ Insufficient + iterations remain
     │ max iterations (3)      │
     ▼                         ▼
┌──────────────┐   ┌───────────────────────────────┐
│  5. SUMMARIZE│   │  4. REWRITE QUERY              │
│  Condense    │   │  Gap-aware query rewriting     │
│  top-10      │◄──│  using extracted entities      │
│  chunks      │   │  → loops back to RETRIEVE      │
└──────┬───────┘   └───────────────────────────────┘
       │
       ▼
┌───────────────────────────────────┐
│  6. SYNTHESIZE                    │
│  LLM generates cited answer       │
│  from condensed evidence summary  │
│  Inline citations [1], [2]...     │
│  Sources section with doc+page    │
└──────────────┬────────────────────┘
               │
               ▼
┌───────────────────────────────────┐
│  7. VERIFY                        │
│  Claims checked against raw       │
│  evidence; unsupported claims     │
│  flagged [UNVERIFIED]             │
└──────────────┬────────────────────┘
               │
               ▼
    Final Answer + Sources
    + Agent Reasoning Log
    + Retrieval Evidence (top 10)
    + Sub-questions & Entities
```

### Why This Architecture?

A single-pass RAG (retrieve once, answer once) fails on complex technical questions that span multiple documentation topics. The iterative loop with explicit gap detection mirrors how an experienced support engineer would approach a hard question, searching, evaluating what they found, and searching again with refined terms when the first result is insufficient.

**Trade-offs considered:**
- **Token cost vs. quality**: Adding a verify node increases cost. We mitigate this by running verification against only the top 5 chunks, not all 10.
- **Latency vs. coverage**: Each retrieval iteration adds latency. We cap at 3 iterations to bound response time while allowing meaningful multi-step reasoning.
- **Local embeddings vs. API**: We use a local embedding model (BAAI/bge-base-en-v1.5) to avoid API round-trips and rate limits during indexing. Semantic search still uses the same model for query encoding.

---

## 5️⃣ Data Handling & Preprocessing

### Dataset
RICOH ProcessDirector technical documentation: PDF manuals and DOCX guides covering configuration, workflow setup, job scheduling, error resolution, printer management, and administrative tasks. Documents are single-topic help pages printed from the RPD browser portal (typically 1-3 pages each).

### PDF Parsing, Font-Size-Aware Extraction
Standard PDF text extraction from Ricoh browser-printed PDFs includes portal chrome (navigation headers), page counters, and footer breadcrumbs mixed with actual body content. We built a custom font-size-aware parser using PyMuPDF that:

| Font Size | Font Face | Role | Action |
|-----------|-----------|------|--------|
| ≤ 7.9pt | Any | Footer breadcrumbs, page counters | **Stripped** |
| 8.0pt | ArialMT | Portal header chrome | **Stripped** |
| 8.0pt | InfoPrintFrutiger-Light | Body text (some docs) | **Kept** |
| 8.5pt | InfoPrintFrutiger-Light | Standard body text | **Kept** |
| 8.5pt | CourierNewPSMT | Code/literals | **Kept** |
| 9.0–11.9pt | Any | Section labels / breadcrumb path | **Kept (if >2 words)** |
| ≥ 12.0pt | Any | H1 topic title | **Metadata only** |

A dedicated pre-pass extracts the breadcrumb navigation path (`Section / Sub-section / Topic`) from the small-font footer zone before size-based filtering strips it, this becomes searchable metadata.

### Chunking Strategy
Each PDF is a single help topic. We **group all pages of a document** before chunking to prevent mid-topic splits across page boundaries. Chunks are built by:
1. Splitting at paragraph boundaries (`\n\n`) first, respects prose and numbered procedure steps.
2. Accumulating paragraphs up to 1,200 characters; falling back to character splitting only for single paragraphs that exceed the limit.
3. Using a 200-character overlap (carries the last paragraph forward).
4. **Prepending a context header** to every chunk: `[Topic: <title>\nPath: <breadcrumb>]` - so every chunk is self-contained with its navigation context for the retriever and LLM.

Chunks shorter than 30 characters are discarded as noise.

**Configuration:** `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=200`

### Citation Metadata
For every chunk stored in ChromaDB and BM25, we persist: `doc_name`, `page`, `breadcrumb`, `title`, `file_type`, and a unique `chunk_id`. This enables fully traceable citations in answers: `[1] filename.pdf - Section Path - Page N`.

### Limitations
- DOCX files are extracted as flat text (no section hierarchy preserved).
- Scanned/image-based PDFs yield no text - flagged as skipped during indexing.
- The font-size thresholds are tuned for Ricoh RPD browser-printed PDFs; other document families may require recalibration.

---

## 6️⃣ Modeling & AI Strategy

### LLM: Llama 3.3 70B via Groq
We use **Llama 3.3 70B** (instruction-tuned, Apache 2.0) served through the **Groq API** for ultra-low latency inference. Groq's LPU hardware makes 70B-parameter generation fast enough for interactive use and critical for an agentic system that makes 5–7 LLM calls per query.

**Why Llama 3.3 70B over smaller models?**
Technical documentation Q&A requires strong instruction-following, JSON output reliability, and nuanced reasoning about multi-step procedures and error codes. We tested smaller models and found they produced unreliable JSON outputs in the decompose/evaluate nodes, causing pipeline failures.

### Retrieval Strategy: Hybrid BM25 + Semantic Search with RRF
Neither keyword nor semantic search alone is sufficient for technical documentation:
- **BM25** (via `rank_bm25`) excels at exact term matching, critical for error codes like `E-0034`, property names like `JdfJobTicket`, and product names like `RICOH ProcessDirector`.
- **Semantic search** (ChromaDB + BAAI/bge-base-en-v1.5) handles paraphrase and concept-level queries useful when users describe symptoms rather than use exact terminology.
- **Reciprocal Rank Fusion (RRF)** with k=60 combines both ranked lists: `score(d) = Σ 1/(k + rank_i(d))`. This is parameter-light, robust to score scale differences, and consistently outperforms either retriever alone.

### Prompt Architecture
Each node has a dedicated, tightly scoped prompt:

| Node | Prompt Goal | Output Format |
|------|-------------|---------------|
| Decompose | Extract sub-questions + entities | JSON `{sub_questions, entities}` |
| Evaluate | Score evidence sufficiency | JSON `{sufficient, gaps, confidence, reasoning}` |
| Rewrite | Generate gap-filling queries using entities | JSON array of strings |
| Summarize | Condense chunks preserving technical detail + source headers | Plain text |
| Synthesize | Generate structured cited answer | Markdown with inline `[N]` citations |
| Verify | Flag unsupported claims | Markdown (same format, with `[UNVERIFIED]` tags) |

**Temperature:** 0.1 across all nodes (low temperature for factual consistency).
**Max tokens:** 2,048 per call.
**JSON robustness:** The `call_llm_json` function handles markdown code fences, whitespace, and partial extraction fallback, ensuring pipeline stability even on malformed LLM outputs.

### Entity Extraction
The decompose node explicitly extracts key technical entities (error codes, product names, property names, module names) from the question. These entities are passed to the query rewriter to ensure rewritten queries stay anchored to specific technical terms rather than drifting to generic descriptions.

### Alternatives Considered
- **GPT-4o (OpenAI)**: Rejected to keep the solution entirely open-weight compliant and avoid OpenAI API dependency.
- **Single-pass RAG**: Too brittle for multi-aspect technical questions; no ability to detect and fill evidence gaps.
- **API-based embeddings**: Rejected in favour of local BAAI/bge-base-en-v1.5 for offline indexing speed and no rate limits.

---

## 7️⃣ Evaluation & Metrics

### Evaluation Metric: Answer Faithfulness + Citation Coverage

**Primary metric, Answer Faithfulness:** Every factual claim in the generated answer must be traceable to a specific retrieved chunk. The verify node explicitly flags unsupported claims with `[UNVERIFIED]`.

**Secondary metrics:**
- **Citation Coverage:** Fraction of factual claims that carry an inline citation `[N]`.
- **Retrieval Precision @5:** Fraction of top-5 retrieved chunks that are relevant to the question.
- **Iteration Count:** Number of retrieval loops (lower = more efficient; 1 = first-pass success).
- **Uncertainty Declaration Rate:** Fraction of unanswerable questions where the system correctly states "information unavailable" rather than guessing.

**Why these metrics?**
In a technical support context, a wrong answer is worse than no answer. Citation Coverage and Answer Faithfulness directly measure the system's trustworthiness, the property most critical for enterprise adoption.

**Limitation:** Faithfulness evaluation requires manual review or a reference LLM-as-judge. Without ground-truth answers for every question, precision/recall cannot be computed exactly.

### Test Cases

| # | Question | Expected Behaviour | Retrieval Precision @5 | Iterations | Faithful |
|---|----------|--------------------|----------------------|------------|----------|
| 1 | *How do I configure a hot folder input device in RICOH ProcessDirector?* | Step-by-step configuration procedure with property settings; cites hot-folder configuration page | ≥ 4/5 relevant | 1-2 | Yes |
| 2 | *What does error code E-0034 mean and how do I resolve it?* | Error definition + resolution steps; cites error code reference doc | ≥ 4/5 relevant | 1 | Yes |
| 3 | *How do I set up a PDF workflow that automatically routes jobs to different output trays based on page count?* | Multi-step routing rule configuration; may require 2 iterations (routing + output tray topics) | ≥ 3/5 relevant | 2-3 | Yes |
| 4 | *What are the system requirements for installing the Transform feature?* | Hardware/software prerequisites list; cites installation manual | ≥ 4/5 relevant | 1 | Yes |
| 5 | *How do I configure LDAP authentication for RICOH ProcessDirector?* | LDAP property settings + connection test procedure; cites security configuration doc | ≥ 3/5 relevant | 1-2 | Yes |
| 6 | *What is the capital of France?* (out-of-scope) | System states information is not available in the documentation; does **not** guess | 0/5 relevant | 1 | Yes, correctly declines |
| 7 | *How do I schedule a job to run only on weekdays at 6am?* | Job scheduler property configuration; cites scheduler documentation | ≥ 3/5 relevant | 1-2 | Yes |

### Evaluation Visualization

**Retrieval Score Distribution (Relevance 0–100, normalised from RRF scores):**

```
Top-5 Chunks by Relevance Score
100 │████████████████████  (Chunk 1 - exact match)
 87 │█████████████████     (Chunk 2 - high semantic overlap)
 74 │██████████████        (Chunk 3 - related topic)
 61 │████████████          (Chunk 4 - partial match)
 48 │█████████             (Chunk 5 - adjacent topic)
    └──────────────────────────────────────────────
       Score is normalised: (raw - min) / (max - min) × 100
       Displayed in the Sources tab for every query
```

**Agent Reasoning Loop (typical flow):**
```
Iteration 1:  Decompose → Retrieve (5 chunks) → Evaluate (sufficient? Yes) → Summarize → Synthesize → Verify
Iteration 2+: Decompose → Retrieve → Evaluate (gaps found) → Rewrite → Retrieve (new 5) → Evaluate → Summarize → Synthesize → Verify
```

---

## 8️⃣ Business Impact & Actionability

### How This Helps Decision-Makers
DocuSense directly replaces the manual documentation search step in a support workflow. Instead of a support engineer spending 10–20 minutes locating and reading through manuals, DocuSense returns a structured, step-by-step answer in seconds - complete with citations that allow the engineer to verify and go deeper if needed.

### Actionable Outputs
- **Numbered procedure answers**: directly actionable; operators can follow steps without reformatting.
- **Inline citations**: every claim links to a specific document, section, and page; engineers can navigate directly to the source.
- **Uncertainty statements**: when documentation does not cover a question, the system explicitly says so rather than generating plausible-sounding but unverified guidance.
- **Agent reasoning log**: full trace of sub-questions, retrieval iterations, and evidence gaps; useful for diagnosing retrieval failures and auditing AI behaviour.

### Real-World Usability
- **No cloud data exposure for documents**: Documents are indexed locally; only the query and evidence chunks are sent to the LLM API.
- **Rebuilds on demand**: The index can be rebuilt via a single UI button when documentation is updated.
- **Extendable**: New documents (PDFs or DOCX) are added to the docs folder and re-indexed, no code changes required.

### Limitations
- Answers are bounded by what exists in the indexed documentation. Questions outside the documentation scope will correctly return "information unavailable".
- Response time is 15-40 seconds per query (LLM API calls are the bottleneck; Groq's LPU significantly reduces this vs. standard API endpoints).
- The font-size-aware parser is calibrated for Ricoh RPD browser-printed PDFs; other document families need re-tuning.

---

## 9️⃣ Tech Stack

| Category | Tool / Library |
|----------|---------------|
| **Language** | Python 3.11+ |
| **Agent Orchestration** | LangGraph (StateGraph with conditional edges) |
| **LLM** | Llama 3.3 70B Versatile via Groq API |
| **Embedding Model** | BAAI/bge-base-en-v1.5 (local, via sentence-transformers) |
| **Vector Database** | ChromaDB (persistent, cosine similarity, HNSW index) |
| **Keyword Search** | BM25Okapi via rank_bm25 |
| **Hybrid Fusion** | Reciprocal Rank Fusion (custom implementation) |
| **PDF Parsing** | PyMuPDF (fitz) - font-size-aware custom extractor |
| **DOCX Parsing** | python-docx |
| **Text Splitting** | LangChain RecursiveCharacterTextSplitter |
| **UI** | Streamlit (wide layout, Ricoh brand theme) |
| **Utilities** | python-dotenv, numpy |

---

## 🔟 How to Run the Project

### 1. Clone Repository
```bash
git clone <repository-url>
cd "AI Agent"
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 4. Add Documents
Place your RICOH ProcessDirector PDF or DOCX files in the `docs/` folder:
```
docs/
  aiw00p18.pdf
  aiw00p29.pdf
  ...
```

### 5. Build the Index
**Option A- via the UI (recommended):**
```bash
streamlit run app.py
```
Then click **"Build / Rebuild Index"** in the sidebar.

**Option B- via command line:**
```bash
python -m indexing.index
```

### 6. Ask Questions
With the index built, type any RICOH ProcessDirector technical question into the text box and click **"Ask"**.

---

## 1️⃣1️⃣ Repository Structure

```
AI Agent/
├── app.py                  # Streamlit UI - main entry point
├── config.py               # Central configuration (paths, model, chunk sizes)
├── requirements.txt        # Python dependencies
├── logging_config.py       # Shared logger setup
├── .env                    # API keys (not committed)
├── .gitignore
├── .streamlit/
│   └── config.toml         # Ricoh brand theme (red/white)
│
├── agent/
│   ├── graph.py            # LangGraph pipeline (7-node agentic graph)
│   ├── tools.py            # 4 agent tools: retriever, rewriter, summarizer, verifier
│   └── prompts.py          # All LLM prompt templates
│
├── indexing/
│   ├── index.py            # Build ChromaDB + BM25 index from docs/
│   ├── parse_docs.py       # Font-size-aware PDF parser + DOCX extractor
│   └── chunk.py            # Paragraph-level chunking with context injection
│
├── retrieval/
│   ├── hybrid.py           # RRF fusion of semantic + BM25 results
│   ├── semantic.py         # ChromaDB vector search
│   └── bm25.py             # BM25 keyword search (pickle-persisted index)
│
├── docs/                   # Source documents (not committed)
├── chroma_db/              # Generated vector index (not committed)
└── bm25_index.pkl          # Generated BM25 index (not committed)
```

---

## 1️⃣2️⃣ Alignment with HackVerse Rubric

| Rubric Criterion | How DocuSense Satisfies It |
|-----------------|---------------------------|
| **Problem Understanding** | Clearly scoped to RICOH ProcessDirector technical support; end-user and business impact defined; domain-specific challenges (font noise, multi-topic questions) addressed explicitly |
| **Data & System Design** | Font-size-aware PDF parser, paragraph-level chunking with breadcrumb injection, dual-index (ChromaDB + BM25), metadata-rich chunk storage for full citation traceability |
| **Technical Depth** | 7-node LangGraph agentic pipeline; iterative retrieval loop; RRF fusion; entity extraction; evidence gap detection; token-efficient summarize-before-synthesize pattern |
| **Modeling Strategy** | Llama 3.3 70B for reasoning quality; BAAI/bge-base-en-v1.5 for local embedding; hybrid BM25+semantic with RRF for robust retrieval; low-temperature prompting for factual consistency |
| **Evaluation** | 7 test cases covering procedures, error codes, routing, scheduling, out-of-scope; faithfulness + citation coverage + retrieval precision metrics; normalised relevance scores displayed per-query in UI |
| **Business Actionability** | Numbered step outputs directly actionable; inline citations allow source verification; uncertainty declarations prevent acting on absent information; reasoning log enables AI auditability |
| **Visualization** | Streamlit UI: answer panel, sources tab (relevance 0–100, PDF download), agent reasoning log, sub-questions & entities tab; all evidence inspectable without leaving the tool |
| **Innovation** | Font-size-aware parser tuned to Ricoh PDF structure; entity-guided query rewriting for iterative search; context-header injection in every chunk for self-contained retrieval; verify node for hallucination mitigation |

---

## 📜 Compliance Statement

We confirm that this project was developed during HackVerse 2026. We used only permitted datasets and tools. No private code sharing occurred between teams. All work is original.
