"""
Phase 7: ingestion for user-uploaded lab documents.

Runs the SAME extract -> chunk pipeline your curated manual went
through, but live, per upload, in memory, and with a fallback: your
structural chunker (chunk_structural.py) is tuned to THIS manual's
header conventions (Experiment No. X, Objective/Apparatus/Procedure,
etc — see its own docstring). An arbitrary uploaded document has no
guarantee of using that format at all. If we blindly ran structural
chunking on a differently-formatted document, the header patterns
would likely match nothing, silently dumping the whole document into
one giant untitled section — the exact failure mode you already hit
once with the lab manual before informal-header detection was added.

So: try structural first, then check whether it actually found enough
structure to be worth it. If header density is too low, fall back to
chunk_naive, which makes no assumptions about formatting and always
produces reasonable, evenly-sized chunks.

ASSUMPTION TO VERIFY: this calls `extract_pages(pdf_path) -> list[dict]`
from your extract.py, matching that file's documented return shape
(a list of pages, each with "page_number" and an "items" list of
{"type": "line"/"table", ...} sorted into true reading order).
"""
from extract import extract_pages
from chunk_naive import chunk_naive
from chunk_structural import chunk_structural
from common import Chunk

# If fewer than this fraction of structural chunks end up with a real
# (non-empty) section_title, the document probably isn't formatted in
# a way chunk_structural's header patterns understand — fall back.
MIN_TITLED_CHUNK_RATIO = 0.5

# The other failure direction: header patterns (especially the informal
# heuristic) firing TOO often on an unfamiliar document — e.g. treating
# part numbers, brand names, or short capitalized noise as headers.
# That produces plenty of "titled" chunks (passing the ratio check
# above) that are actually tiny, meaningless fragments. Catch it by
# checking average chunk length: real sections have real content;
# noise-triggered splits produce a pile of near-empty chunks.
MIN_AVG_CHUNK_TOKENS = 15


def _structural_looks_reliable(chunks: list[Chunk]) -> bool:
    if not chunks:
        return False

    titled = sum(1 for c in chunks if c.section_title.strip())
    if (titled / len(chunks)) < MIN_TITLED_CHUNK_RATIO:
        return False  # under-detection: too few real headers found

    prose_chunks = [c for c in chunks if not c.is_table]
    if not prose_chunks:
        return True  # nothing but tables — nothing to fragment
    avg_tokens = sum(len(c.chunk_text.split()) for c in prose_chunks) / len(prose_chunks)
    if avg_tokens < MIN_AVG_CHUNK_TOKENS:
        return False  # over-detection: headers firing on noise, chunks too tiny to be real

    return True


def ingest_document(file_path: str) -> list[dict]:
    """
    Full pipeline for one uploaded file: extract -> chunk (structural
    with naive fallback) -> return as plain dicts, ready for
    Reranker.from_chunks(). Not written to disk anywhere.
    """
    pages = extract_pages(file_path)

    structural_chunks = chunk_structural(pages)
    if _structural_looks_reliable(structural_chunks):
        chunks = structural_chunks
        strategy_used = "structural"
    else:
        chunks = chunk_naive(pages)
        strategy_used = "naive"

    print(f"Ingested {file_path}: {len(chunks)} chunks via {strategy_used} strategy")

    return [c.__dict__ if hasattr(c, "__dict__") else c for c in chunks]