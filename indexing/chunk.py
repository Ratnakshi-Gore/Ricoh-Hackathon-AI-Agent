"""
chunk.py — Document-aware chunking with breadcrumb context injection.

Strategy (informed by actual document structure analysis):

  Each PDF is a single atomic help topic (1–3 pages). There are NO internal
  section headings distinguishable from body text — only the H1 title (already
  in metadata) and occasional "In this section:" labels. Splitting at fake
  "headings" would produce worse chunks than paragraph-level splitting.

  Instead:
    1. Group all pages of a PDF into one document unit.
    2. Build a context header: "[Topic: <title>\\nPath: <breadcrumb>]"
    3. Split at paragraph boundaries (double newlines) first — respects prose
       and numbered-step groupings naturally produced by font-size-aware parsing.
    4. Accumulate paragraphs into chunks up to CHUNK_SIZE; only fall back to
       character splitting for single paragraphs that exceed the limit.
    5. Prepend the context header to every chunk.

  Result: every chunk carries its topic navigation context, paragraphs are
  never split mid-thought, and numbered procedure steps stay together.
"""
import re
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP
from logging_config import get_logger

logger = get_logger("chunk")

_PAGE_MARKER_RE = re.compile(r"\[Page (\d+)\]")


def _paragraph_chunks(text: str, chunk_size: int, overlap: int, splitter) -> list[str]:
    """
    Split text into chunks that respect paragraph boundaries.

    - Paragraphs (separated by \\n\\n) are grouped until chunk_size is reached.
    - The last paragraph of a completed chunk is carried into the next one
      as overlap (capped at overlap characters).
    - A single paragraph that exceeds chunk_size is handled by the fallback
      character splitter.

    Returns a list of non-empty chunk strings.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len: int = 0

    for para in paragraphs:
        para_len = len(para)

        # Single oversized paragraph → flush current, split the paragraph itself
        if para_len > chunk_size:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            for sub in splitter.split_text(para):
                if sub.strip():
                    chunks.append(sub.strip())
            continue

        # Adding this paragraph would overflow → flush, start new with overlap
        if current and current_len + len("\n\n") + para_len > chunk_size:
            chunks.append("\n\n".join(current))
            # Overlap: carry the last paragraph forward (if within overlap budget)
            last = current[-1]
            if len(last) <= overlap:
                current = [last, para]
                current_len = len(last) + len("\n\n") + para_len
            else:
                current = [para]
                current_len = para_len
        else:
            current.append(para)
            current_len += (len("\n\n") if len(current) > 1 else 0) + para_len

    if current:
        chunks.append("\n\n".join(current))

    return [c for c in chunks if c.strip()]


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Takes page-level dicts (from parse_docs) and returns chunk-level dicts.

    Groups pages by document, prepends breadcrumb context to each chunk,
    and splits at paragraph boundaries before falling back to character splitting.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    # Group pages by document, preserving order
    doc_groups: dict[str, list[dict]] = defaultdict(list)
    for page in pages:
        doc_groups[page["doc_name"]].append(page)

    logger.info("Chunking %d pages across %d documents", len(pages), len(doc_groups))

    all_chunks: list[dict] = []
    tiny_skipped = 0

    for doc_name, doc_pages in doc_groups.items():
        doc_pages.sort(key=lambda p: p["page"])

        breadcrumb = doc_pages[0].get("breadcrumb", "")
        title = doc_pages[0].get("title", "")
        file_type = doc_pages[0].get("file_type", "")
        doc_stem = os.path.splitext(doc_name)[0]

        # Context header prepended to every chunk from this document
        if breadcrumb and title:
            context = f"[Topic: {title}\nPath: {breadcrumb}]"
        elif title:
            context = f"[Topic: {title}]"
        elif breadcrumb:
            context = f"[Path: {breadcrumb}]"
        else:
            context = ""

        # Concatenate pages; tag multi-page docs with [Page N] markers
        # so chunk attribution can be mapped back to source page
        if len(doc_pages) > 1:
            page_parts = [f"[Page {p['page']}]\n{p['text']}" for p in doc_pages]
        else:
            page_parts = [doc_pages[0]["text"]]
        full_text = "\n\n".join(page_parts)

        # Split at paragraph boundaries
        raw_chunks = _paragraph_chunks(full_text, CHUNK_SIZE, CHUNK_OVERLAP, splitter)

        doc_chunk_count = 0
        for chunk_idx, raw in enumerate(raw_chunks):
            if len(raw) < 30:
                logger.debug(
                    "Skipped tiny chunk in %s (chunk %d, %d chars)",
                    doc_name, chunk_idx, len(raw)
                )
                tiny_skipped += 1
                continue

            # Determine source page from [Page N] marker nearest the chunk start
            page_match = _PAGE_MARKER_RE.search(raw)
            page_num = int(page_match.group(1)) if page_match else doc_pages[0]["page"]

            chunk_text = f"{context}\n\n{raw}" if context else raw

            all_chunks.append({
                "id": f"{doc_stem}_c{chunk_idx}",
                "text": chunk_text,
                "doc_name": doc_name,
                "page": page_num,
                "breadcrumb": breadcrumb,
                "title": title,
                "file_type": file_type,
            })
            doc_chunk_count += 1

        logger.debug(
            "%s: %d raw chunk(s) → %d kept", doc_name, len(raw_chunks), doc_chunk_count
        )

    if tiny_skipped:
        logger.info("Skipped %d tiny chunks (< 30 chars) across all documents", tiny_skipped)

    logger.info("Total chunks created: %d", len(all_chunks))
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    from indexing.parse_docs import parse_all_docs
    from config import DOCS_DIR
    pages = parse_all_docs(DOCS_DIR)
    chunks = chunk_pages(pages)
    if chunks:
        c = chunks[0]
        print(f"\nSample chunk — {c['doc_name']}  id={c['id']}")
        print(f"Breadcrumb : {c['breadcrumb']}")
        print(f"Title      : {c['title']}")
        print(f"Text ({len(c['text'])} chars):\n{c['text'][:700]}")
