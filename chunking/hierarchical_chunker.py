"""
hierarchical_chunker.py
Steps 4, 5, 6 of the implementation plan:
  - Section-aware hierarchical chunking (not naive fixed-size splitting)
  - 10-15% chunk overlap
  - Metadata creation and validation

Heading detection strategy:
  For documents extracted with PyMuPDF, each line carries its rendered
  font size and bold flag. A line is treated as a heading if its font
  size is meaningfully larger than the page's dominant (body) font size,
  or if it is short, bold, and matches common guideline heading patterns
  (numbered sections, ALL-CAPS headers, Title Case section names).

  For pages recovered via the pdfplumber fallback (no font metadata),
  headings are detected heuristically from text patterns only.

Chunking strategy:
  1. Walk the document top to bottom, building a running "current section"
     stack (supports nested headings, e.g. "4. MANAGEMENT AT AN ADVANCED
     STROKE FACILITY" > "Airway breathing circulation (ABC) management").
  2. Accumulate paragraph text under the current section.
  3. When accumulated text reaches the target token window (400-800
     tokens), close the chunk, then start the next chunk with the last
     10-15% of the previous chunk's tokens prepended (overlap), so
     evidence is not lost at a chunk boundary.
  4. A chunk never silently spans two top-level sections without at least
     recording the section it started in; every chunk keeps the
     section_title that was active when its text began.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from ingestion.pdf_loader import DocumentExtraction, PageExtraction, TextBlock

TARGET_MIN_TOKENS = 400
TARGET_MAX_TOKENS = 800
OVERLAP_FRACTION = 0.12  # within the requested 10-15%

_HEADING_PATTERNS = [
    re.compile(r"^\d{1,2}\.\s+[A-Z][A-Za-z /\-()]+$"),          # "4. MANAGEMENT ..."
    re.compile(r"^[A-Z][A-Z /\-()]{4,}$"),                       # ALL CAPS headings
    re.compile(r"^(Figure|Table|Box)\s+\d+", re.IGNORECASE),     # captions (not headings, excluded)
]


def _approx_token_count(text: str) -> int:
    """
    Lightweight, dependency-free token estimate (no network calls / no
    downloaded tokenizer vocab required, so it runs fully offline).
    Approximates common BPE tokenizers: ~1 token per word plus extra
    tokens for punctuation and long words. Close enough to enforce the
    400-800 token chunk-size target; swap in a model-specific tokenizer
    (e.g. the Qwen3 tokenizer) for exact counts once you have internet
    access on the machine that runs this notebook.
    """
    if not text:
        return 0
    words = re.findall(r"\w+|[^\w\s]", text)
    extra_for_long_words = sum(max(0, len(w) // 6) for w in words if w.isalpha())
    return len(words) + extra_for_long_words


@dataclass
class Paragraph:
    text: str
    page_number: int
    section_title: str


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    section_title: str
    page_number: int          # page where the chunk's non-overlap text starts
    page_range: List[int]
    text: str
    token_count: int
    source_type: str
    publication_year: int
    chunk_index: int
    has_overlap_from_previous: bool


def _is_heading_by_font(block: TextBlock, body_font_size: float) -> bool:
    if block.font_size <= 0:
        return False
    is_larger = block.font_size >= body_font_size + 1.5
    is_short = len(block.text) <= 90
    looks_like_caption = bool(re.match(r"^(Figure|Table|Box)\s+\d+", block.text, re.IGNORECASE))
    return is_short and not looks_like_caption and (is_larger or block.is_bold)


def _is_heading_by_pattern(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 100:
        return False
    if re.match(r"^(Figure|Table|Box)\s+\d+", line, re.IGNORECASE):
        return False
    for pattern in _HEADING_PATTERNS[:2]:
        if pattern.match(line):
            return True
    return False


def _dominant_font_size(pages: List[PageExtraction]) -> float:
    sizes = [b.font_size for p in pages for b in p.blocks if b.font_size > 0]
    if not sizes:
        return 10.0
    sizes.sort()
    return sizes[len(sizes) // 2]  # median as a robust "body text" estimate


def build_paragraphs(doc_extraction: DocumentExtraction) -> List[Paragraph]:
    """
    Flatten the document into an ordered list of (paragraph_text,
    page_number, section_title) records, using structural heading
    detection where font metadata is available and falling back to
    pattern-based heading detection for pdfplumber-recovered pages.
    """
    body_font_size = _dominant_font_size(doc_extraction.pages)
    current_section = "Document Start"
    paragraphs: List[Paragraph] = []

    for page in doc_extraction.pages:
        if page.error and not page.raw_text:
            continue  # unrecoverable page; already logged upstream

        if page.blocks:
            buffer: List[str] = []
            for block in page.blocks:
                if _is_heading_by_font(block, body_font_size):
                    if buffer:
                        paragraphs.append(
                            Paragraph(" ".join(buffer), page.page_number, current_section)
                        )
                        buffer = []
                    current_section = block.text.strip()
                    continue
                buffer.append(block.text.strip())
            if buffer:
                paragraphs.append(Paragraph(" ".join(buffer), page.page_number, current_section))
        else:
            # pdfplumber fallback page: pattern-based heading detection
            buffer = []
            for line in page.raw_text.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if _is_heading_by_pattern(line):
                    if buffer:
                        paragraphs.append(
                            Paragraph(" ".join(buffer), page.page_number, current_section)
                        )
                        buffer = []
                    current_section = line
                    continue
                buffer.append(line)
            if buffer:
                paragraphs.append(Paragraph(" ".join(buffer), page.page_number, current_section))

    return [p for p in paragraphs if p.text.strip()]


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;])\s+(?=[A-Z0-9])")


def _split_oversized_paragraph(paragraph: "Paragraph") -> List["Paragraph"]:
    """
    A paragraph built from a long, heading-free run of text (e.g. a
    References list, or a long guideline subsection with no interior
    headings) can be far larger than TARGET_MAX_TOKENS on its own. Split
    it on sentence boundaries into sub-paragraphs so the main chunking
    loop can size it normally, instead of ever emitting one oversized
    chunk that would blow past the plan's 400-800 token target.
    """
    if _approx_token_count(paragraph.text) <= TARGET_MAX_TOKENS:
        return [paragraph]

    sentences = _SENTENCE_SPLIT_RE.split(paragraph.text)
    sub_paragraphs: List[Paragraph] = []
    buffer: List[str] = []
    for sentence in sentences:
        buffer.append(sentence)
        if _approx_token_count(" ".join(buffer)) >= TARGET_MIN_TOKENS:
            sub_paragraphs.append(
                Paragraph(" ".join(buffer), paragraph.page_number, paragraph.section_title)
            )
            buffer = []
    if buffer:
        sub_paragraphs.append(
            Paragraph(" ".join(buffer), paragraph.page_number, paragraph.section_title)
        )
    return sub_paragraphs


def _overlap_tail(text: str, fraction: float) -> str:
    words = text.split()
    if not words:
        return ""
    n = max(1, int(len(words) * fraction))
    return " ".join(words[-n:])


def _chunk_paragraphs(
    paragraphs: List[Paragraph],
    document_id: str,
    document_name: str,
    source_type: str,
    publication_year: int,
) -> List[Chunk]:
    """
    Core chunking loop, factored out from chunk_document so it can be
    unit-tested directly against a hand-built List[Paragraph] without
    needing a real PDF / PyMuPDF available.

    BUGFIX (see chunking_bugfix_notes.md): this function tracks TWO
    separate notions of "section", which the previous version
    conflated into a single `current_section` variable:

      - `chunk_start_section`: the section title that was active when
        the CURRENTLY-OPEN chunk's first paragraph was appended. This
        is the value written to Chunk.section_title, and it must never
        change until the chunk is flushed and a new one starts -- that
        is the documented contract ("every chunk keeps the
        section_title that was active when its text began").

      - `running_section`: the most recently seen paragraph's section
        title, used ONLY to detect the next boundary (has the heading
        changed since the last paragraph?).

    The previous implementation used one variable for both jobs. When a
    short section (under TARGET_MIN_TOKENS) was merged forward into the
    next section instead of being flushed on its own, that single
    variable was overwritten to the NEW heading -- which silently
    relabelled the chunk with a heading that only covers its tail, not
    the text that actually starts the chunk (e.g. a chunk whose text is
    about thrombolysis timing being labelled "Treating haemorrhagic
    strokes" because that heading happened to appear a few paragraphs
    in). That is a citation-accuracy bug: the section/page shown to the
    clinician next to a claim can point at the wrong part of the
    document.
    """
    chunks: List[Chunk] = []
    current_text_parts: List[str] = []
    current_pages: List[int] = []
    chunk_start_section: Optional[str] = None
    running_section: Optional[str] = None
    chunk_start_page: Optional[int] = None
    overlap_prefix = ""
    chunk_index = 0

    def flush_chunk(has_overlap: bool):
        nonlocal chunk_index, current_text_parts, current_pages, chunk_start_page, overlap_prefix
        body = " ".join(current_text_parts).strip()
        if not body:
            return
        full_text = (overlap_prefix + " " + body).strip() if overlap_prefix else body
        chunk_index += 1
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}_chunk_{chunk_index:04d}",
                document_id=document_id,
                document_name=document_name,
                section_title=chunk_start_section or "Document Start",
                page_number=chunk_start_page or (current_pages[0] if current_pages else 1),
                page_range=sorted(set(current_pages)) if current_pages else [chunk_start_page or 1],
                text=full_text,
                token_count=_approx_token_count(full_text),
                source_type=source_type,
                publication_year=publication_year,
                chunk_index=chunk_index,
                has_overlap_from_previous=has_overlap,
            )
        )
        overlap_prefix = _overlap_tail(full_text, OVERLAP_FRACTION)
        current_text_parts = []
        current_pages = []
        chunk_start_page = None

    had_overlap = False
    for para in paragraphs:
        if chunk_start_section is None:
            chunk_start_section = para.section_title
        if running_section is None:
            running_section = para.section_title
        if chunk_start_page is None:
            chunk_start_page = para.page_number

        # Section boundary: if we already have content and the section
        # changes, close the current chunk so sections don't bleed together
        # unless the current chunk is still under the minimum size (then we
        # allow one section's tail to combine with the next section's start,
        # which keeps small guideline subsections from becoming tiny chunks).
        projected_tokens = _approx_token_count(
            (overlap_prefix + " " + " ".join(current_text_parts + [para.text])).strip()
        )

        section_changed = para.section_title != running_section
        current_tokens = _approx_token_count(" ".join(current_text_parts))

        if section_changed and current_tokens >= TARGET_MIN_TOKENS:
            flush_chunk(has_overlap=had_overlap)
            had_overlap = True
            chunk_start_section = para.section_title
            chunk_start_page = para.page_number

        current_text_parts.append(para.text)
        current_pages.append(para.page_number)
        # Always keep the boundary tracker current, whether or not we
        # flushed -- this is what fixes the mislabelling bug. When the
        # section changed but the chunk was too small to flush, the
        # chunk keeps its ORIGINAL chunk_start_section (the section its
        # text actually began in); running_section still advances so the
        # *next* real heading change is still detected correctly.
        running_section = para.section_title

        if projected_tokens >= TARGET_MAX_TOKENS:
            flush_chunk(has_overlap=had_overlap)
            had_overlap = True
            chunk_start_section = None

    flush_chunk(has_overlap=had_overlap)  # flush whatever remains

    return chunks


def chunk_document(
    doc_extraction: DocumentExtraction,
    document_id: str,
    document_name: str,
    source_type: str,
    publication_year: int,
) -> List[Chunk]:
    """
    Section-aware hierarchical chunking with 10-15% overlap.
    Returns a list of validated Chunk objects (see validate_chunks).
    """
    raw_paragraphs = build_paragraphs(doc_extraction)
    paragraphs: List[Paragraph] = []
    for p in raw_paragraphs:
        paragraphs.extend(_split_oversized_paragraph(p))

    return _chunk_paragraphs(paragraphs, document_id, document_name, source_type, publication_year)


def validate_chunks(chunks: List[Chunk]) -> List[str]:
    """
    Step 6: Metadata validation.
    Returns a list of human-readable problems found (empty list = all good).
    Required fields per the plan: document_name, document_id, section_title,
    page_number, chunk_id, source_type, publication_year.
    """
    problems: List[str] = []
    seen_ids = set()

    for c in chunks:
        if not c.chunk_id or c.chunk_id in seen_ids:
            problems.append(f"duplicate or missing chunk_id: {c.chunk_id!r}")
        seen_ids.add(c.chunk_id)

        for field_name in ["document_id", "document_name", "section_title", "source_type"]:
            if not getattr(c, field_name):
                problems.append(f"{c.chunk_id}: missing required field '{field_name}'")

        if not c.page_number or c.page_number < 1:
            problems.append(f"{c.chunk_id}: invalid page_number {c.page_number}")

        if not c.publication_year or c.publication_year < 1990:
            problems.append(f"{c.chunk_id}: invalid publication_year {c.publication_year}")

        if not c.text or len(c.text.strip()) < 20:
            problems.append(f"{c.chunk_id}: text too short / empty")

        if c.token_count > TARGET_MAX_TOKENS * 1.5:
            problems.append(
                f"{c.chunk_id}: token_count {c.token_count} far exceeds target max {TARGET_MAX_TOKENS}"
            )

    return problems
