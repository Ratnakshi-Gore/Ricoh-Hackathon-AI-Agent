"""
parse_docs.py — Font-size-aware extraction for Ricoh RPD browser-printed PDFs.

Font hierarchy in every doc (InfoPrint Frutiger / Arial family):
  12.7pt InfoPrintFrutiger-Roman  → H1 topic title      → metadata: title
   9.6pt InfoPrintFrutiger-Light  → breadcrumb path      → metadata: breadcrumb
  10.6pt InfoPrintFrutiger-Light  → section labels       → kept in body
   8.5pt InfoPrintFrutiger-Light  → body text            → kept in body
   8.5pt CourierNewPSMT           → code / literals      → kept in body
   8.0pt ArialMT                  → portal header noise  → STRIPPED (font-aware)
   8.0pt InfoPrintFrutiger-Light  → body text (some docs)→ kept in body
   6.4pt InfoPrintFrutiger-Roman  → footer breadcrumb    → STRIPPED (≤ 7.9pt)

Returns one dict per page with: text, page, doc_name, file_path, file_type,
breadcrumb, title.
"""
import re
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import fitz  # PyMuPDF
from docx import Document

from logging_config import get_logger

logger = get_logger("parse_docs")

_TIMESTAMP_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}")

# Font-size thresholds
_TINY_MAX_SIZE = 7.9       # ≤ 7.9pt: always noise (6.4pt breadcrumb footer, 7.5pt page counter)
_ARIAL_NOISE_MAX = 8.1     # 8.0pt ArialMT portal header → noise (font-specific check)
_TITLE_MIN_SIZE = 12.0     # ≥ 12.0pt: H1 topic title → metadata
_SUBHEAD_MIN_SIZE = 9.0    # 9.0–11.9pt: breadcrumb / section labels
# Note: body text is normally 8.5pt but some docs use 8.0pt InfoPrintFrutiger-Light.
# We distinguish 8.0pt body from 8.0pt ArialMT noise by checking the dominant font.


def _get_block_text(block: dict) -> tuple[str, float, str]:
    """Return (joined_text, max_font_size, dominant_font) for a text block."""
    lines: list[str] = []
    max_size: float = 0.0
    dominant_font: str = ""
    for line in block.get("lines", []):
        line_text = ""
        for span in line["spans"]:
            if span["size"] > max_size:
                max_size = span["size"]
                dominant_font = span.get("font", "")
            line_text += span["text"]
        stripped = line_text.strip()
        if stripped:
            lines.append(stripped)
    return "\n".join(lines).strip(), max_size, dominant_font


def _parse_page(page, known_breadcrumb: str = "", known_title: str = "") -> tuple[str, str, str]:
    """
    Parse one PDF page using font-size-aware filtering.

    Returns (body_text, breadcrumb, title).
    If known_breadcrumb/title are provided (from page 1), skips re-detection.

    Note: in Ricoh RPD browser-printed PDFs the breadcrumb path sits in the
    footer zone at 6.4pt — BELOW the noise threshold. We do a dedicated
    pre-pass for it before the main size-based filtering.
    """
    data = page.get_text("dict")
    body_parts: list[str] = []
    breadcrumb = known_breadcrumb
    title = known_title

    # ── Pre-pass: extract breadcrumb from the small-font footer zone ──
    # The breadcrumb "Section / Sub / Topic" appears at ~6.4pt.
    # We detect it before size filtering strips it out.
    if not breadcrumb:
        for block in data["blocks"]:
            if "lines" not in block:
                continue
            block_text, _, _ = _get_block_text(block)
            if (block_text
                    and " / " in block_text
                    and not _TIMESTAMP_RE.match(block_text)):
                breadcrumb = block_text.replace("\n", " ").strip()
                break

    # ── Main pass: font-size-aware content extraction ──
    for block in data["blocks"]:
        if "lines" not in block:
            continue

        block_text, block_max_size, block_font = _get_block_text(block)
        if not block_text:
            continue

        # Always noise: ≤ 7.9pt (6.4pt breadcrumb footer, 7.5pt page counters)
        if block_max_size <= _TINY_MAX_SIZE:
            continue

        # Font-specific noise: 8.0pt ArialMT = portal header chrome
        # BUT 8.0pt InfoPrintFrutiger-Light = body text in some docs → keep
        if block_max_size <= _ARIAL_NOISE_MAX and "Arial" in block_font:
            continue

        # H1 title: ≥ 12.0pt → metadata only
        if block_max_size >= _TITLE_MIN_SIZE:
            if not title:
                title = block_text.split("\n")[0]
            continue

        # Subheadings / navigation zone: 9.0–11.9pt
        if block_max_size >= _SUBHEAD_MIN_SIZE:
            # Skip single/two-word category labels ("Configuring", "Overview")
            words = block_text.replace("\n", " ").split()
            if len(words) <= 2:
                continue
            # Multi-word section label (e.g. "In this section:") → keep
            body_parts.append(block_text)
            continue

        # Body text: 8.5pt prose + CourierNewPSMT code
        body_parts.append(block_text)

    body_text = "\n\n".join(body_parts).strip()
    return body_text, breadcrumb, title


def extract_pdf(pdf_path: str) -> list[dict]:
    """
    Extract cleaned pages from a Ricoh RPD PDF.
    Uses font-size-aware filtering; adds breadcrumb and title metadata.
    """
    doc_name = os.path.basename(pdf_path)
    pages: list[dict] = []
    breadcrumb = ""
    title = ""

    logger.debug("Parsing PDF: %s", doc_name)
    try:
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc):
            if page_num == 0:
                body_text, breadcrumb, title = _parse_page(page)
            else:
                # Pass known breadcrumb/title so duplicate blocks are skipped
                body_text, _, _ = _parse_page(page, breadcrumb, title)

            if not body_text:
                logger.debug("%s p%d: no body text after filtering", doc_name, page_num + 1)
                continue

            pages.append({
                "text": body_text,
                "page": page_num + 1,
                "doc_name": doc_name,
                "file_path": pdf_path,
                "file_type": "pdf",
                "breadcrumb": breadcrumb,
                "title": title,
            })
        doc.close()
    except Exception as e:
        logger.error("Failed to parse %s: %s", doc_name, e, exc_info=True)
        return pages

    if not pages:
        logger.warning("SKIPPED (no extractable content): %s", doc_name)
    else:
        logger.debug(
            "%s: %d page(s) extracted | title=%r | breadcrumb=%r",
            doc_name, len(pages), title[:60] if title else "", breadcrumb[:60] if breadcrumb else ""
        )
    return pages


def extract_docx(docx_path: str) -> list[dict]:
    """Extract paragraphs from a DOCX file as a single page."""
    doc_name = os.path.basename(docx_path)
    logger.debug("Parsing DOCX: %s", doc_name)
    try:
        doc = Document(docx_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)
        if not text:
            logger.warning("SKIPPED (empty content): %s", doc_name)
            return []
        logger.debug("%s: extracted %d paragraphs", doc_name, len(paragraphs))
        return [{
            "text": text,
            "page": 1,
            "doc_name": doc_name,
            "file_path": docx_path,
            "file_type": "docx",
            "breadcrumb": "",
            "title": "",
        }]
    except Exception as e:
        logger.error("Failed to parse %s: %s", doc_name, e, exc_info=True)
        return []


def parse_all_docs(docs_dir: str) -> list[dict]:
    """Parse all PDFs and DOCXs in docs_dir. Returns list of page dicts."""
    all_pages: list[dict] = []
    files = os.listdir(docs_dir)
    pdf_files = sorted(f for f in files if f.lower().endswith(".pdf"))
    docx_files = sorted(f for f in files if f.lower().endswith(".docx"))

    logger.info(
        "Scanning %s: %d PDFs, %d DOCX files",
        docs_dir, len(pdf_files), len(docx_files)
    )

    skipped: list[str] = []

    for fname in pdf_files:
        path = os.path.join(docs_dir, fname)
        pages = extract_pdf(path)
        if not pages:
            skipped.append(fname)
        all_pages.extend(pages)

    for fname in docx_files:
        path = os.path.join(docs_dir, fname)
        pages = extract_docx(path)
        if not pages:
            skipped.append(fname)
        all_pages.extend(pages)

    logger.info("Total pages extracted: %d", len(all_pages))
    if skipped:
        logger.warning(
            "%d file(s) yielded no extractable content: %s",
            len(skipped), skipped
        )

    return all_pages


if __name__ == "__main__":
    from config import DOCS_DIR
    pages = parse_all_docs(DOCS_DIR)
    if pages:
        p = pages[0]
        print(f"\nSample — {p['doc_name']}  (page {p['page']})")
        print(f"Breadcrumb : {p['breadcrumb']}")
        print(f"Title      : {p['title']}")
        print(f"Text preview:\n{p['text'][:600]}")
