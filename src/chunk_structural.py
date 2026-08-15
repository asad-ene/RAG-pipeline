"""
Strategy B: structure-aware chunking.

Design decisions (the actual engineering judgment part):

1. Headers define section boundaries. A chunk never spans two
   sections — this is what lets us attach a meaningful section_title
   to every chunk, which naive chunking can't do.

2. Numbered procedures (1. Remove cover... 2. Drain oil... 3. ...)
   are kept as a single chunk even if that pushes the chunk above the
   target size. Splitting "step 4" onto a different chunk than "step
   3" is exactly the failure mode that makes a maintenance assistant
   useless — this is the main hypothesis Phase 3 will test.

3. Tables are never split. Each table extracted by pdfplumber becomes
   its own chunk, tagged is_table=True, associated with the nearest
   preceding header on that page.

4. Oversized prose sections (no procedure, just long paragraphs) still
   get split by paragraph boundary, capped at ~500 tokens, same budget
   as the naive strategy, so the comparison in Phase 3 is fair.
"""
import re
from common import Chunk, save_chunks
import tokens

# Header detection now recognizes TWO header styles, since real manuals
# rarely use just one consistent numbering scheme:
#
# 1. Numbered headers like "3.2 Oil Change Procedure" (service-manual style)
# 2. Lab-manual style: "Experiment No. 1" as the major section, and
#    labeled subsections like "Objective:", "Apparatus:", "Procedure:",
#    "Observations:", "Precautions:", "Conclusion:" within each experiment.
#
# This is exactly the kind of thing that's invisible until you run the
# pipeline against a REAL document — the first version only knew about
# style 1 and silently matched zero headers in a lab manual, which is
# why every chunk came back with an empty section_title.
NUMBERED_HEADER_PATTERN = re.compile(r"^\s*(\d+(\.\d+)*)\s+([A-Z][A-Za-z0-9 ,/\-]{3,60})\s*$")
EXPERIMENT_HEADER_PATTERN = re.compile(r"^\s*Experiment\s*No\.?\s*\d+", re.IGNORECASE)
LABELED_SUBSECTION_PATTERN = re.compile(
    r"^\s*(Objective|Aim|Apparatus|Equipment|Materials(\s*Required)?|Requirements?|"
    r"Theory|Background|Procedure|Method|Observations?|"
    r"Precautions?|Safety(\s*Precautions?)?|Results?|Conclusion|Discussion|Summary|"
    r"Analysis|Assignment|Viva\s*Questions?)\s*:?\s*$",
    re.IGNORECASE,
)

# Catches informal component-level headers this manual uses heavily —
# short standalone lines like "Oil Pump", "Pressure Relief Valve",
# "The Splash System" — that aren't numbered and don't end in a colon,
# so neither pattern above catches them. Without this, a whole cluster
# of components (Oil Sump, Oil Pump, Oil Gallery, Pickup Tube, etc.)
# all get lumped into one giant "Introduction"-tagged chunk, which is
# exactly what happened before this was added — a query for "what does
# the oil pump do" retrieved a broad chunk covering seven components
# instead of the two sentences actually about the oil pump.
#
# Tuned and verified against real lines from this manual: catches all
# 20 real informal headers found in the lubrication section, with zero
# false positives against the surrounding sentences. Still a heuristic
# though — verify it holds up on other sections of your manual too.
_STOPWORDS = {"of", "the", "and", "to", "in", "on", "for", "a", "an", "or", "with"}


def _looks_like_informal_header(line: str) -> bool:
    stripped = line.strip()
    words = stripped.split()
    if not (1 <= len(words) <= 6):
        return False
    if stripped.endswith((".", ",", ";")):
        return False
    significant = [w.strip("()/") for w in words if w.lower().strip("()/") not in _STOPWORDS]
    if not significant:
        return False
    return all(w[:1].isupper() for w in significant if w)




# Matches numbered procedure steps: "1. Remove the cover", "Step 1: ..."
STEP_PATTERN = re.compile(r"^\s*(Step\s*\d+|(\d+)\.)\s+\S")

MAX_CHUNK_TOKENS = 500


def _token_len(text: str) -> int:
    return len(tokens.encode(text))


def _split_into_sections(pages: list[dict]):
    """
    Walk every page's items (lines AND tables) IN READING ORDER.
    Whenever a line matches a header pattern, start a new section.

    Tracks TWO levels of header separately: a "major" header (e.g.
    "Experiment No. 2") and a "minor" header nested under it (e.g.
    "Objective:"). Every subsection's title is the combination of
    both, e.g. "Experiment No. 2 - Objective" — not just "Objective".
    Without this, every experiment's Objective/Procedure/etc. section
    ends up with the identical, context-free title, which is exactly
    what you'd see if two completely different experiments both
    retrieved as section_title='Objective' with no way to tell them
    apart — a real bug this fixes.

    Because tables arrive interleaved with text at their true vertical
    position (see extract.py), a table is attached to whichever header
    actually precedes it on the page — not just whatever section
    happened to be open when the page ended.

    Returns a list of:
    {"title": str, "page_number": int, "lines": [str, ...],
     "tables": [(page_number, rows), ...]}
    """
    sections = []
    major_title = ""
    current = {"title": "", "page_number": 1, "lines": [], "tables": []}

    # Gate for the informal-header heuristic: only trust it once the
    # document has proven it actually HAS real structure (a numbered,
    # experiment, or labeled header). Added for arbitrary uploaded
    # documents — without this gate, a document with no real headers
    # at all (e.g. a scanned form, a dense prose report) could get
    # fragmented by informal-header false positives on things like
    # part numbers, brand names, or ALL-CAPS warnings, none of which
    # this heuristic was ever verified against. Once real structure
    # is confirmed, informal headers are much more likely to be
    # genuine (they're filling in the gaps between confirmed sections)
    # rather than noise.
    seen_real_header = False

    def flush():
        if current["lines"] or current["tables"]:
            sections.append(current)

    for page in pages:
        for item in page["items"]:
            if item["type"] == "line":
                line = item["text"]
                stripped = line.strip()
                if NUMBERED_HEADER_PATTERN.match(stripped) or EXPERIMENT_HEADER_PATTERN.match(stripped):
                    flush()
                    seen_real_header = True
                    major_title = stripped
                    current = {"title": major_title, "page_number": page["page_number"],
                               "lines": [], "tables": []}
                elif LABELED_SUBSECTION_PATTERN.match(stripped):
                    flush()
                    seen_real_header = True
                    combined = f"{major_title} - {stripped}" if major_title else stripped
                    current = {"title": combined, "page_number": page["page_number"],
                               "lines": [], "tables": []}
                elif seen_real_header and _looks_like_informal_header(stripped):
                    flush()
                    combined = f"{major_title} - {stripped}" if major_title else stripped
                    current = {"title": combined, "page_number": page["page_number"],
                               "lines": [], "tables": []}
                else:
                    current["lines"].append(line)
            else:  # table, in correct reading-order position
                current["tables"].append((page["page_number"], item["rows"]))

    flush()
    return sections


def _group_procedure_blocks(lines: list[str]) -> list[tuple[str, bool]]:
    """
    Splits a section's lines into blocks of (text, is_procedure).
    Consecutive numbered-step lines are merged into a single
    is_procedure=True block so they can never be separated across
    chunks.
    """
    blocks = []
    buf = []
    in_procedure = False

    def flush():
        if buf:
            blocks.append(("\n".join(buf).strip(), in_procedure))
            buf.clear()

    for line in lines:
        is_step = bool(STEP_PATTERN.match(line.strip()))
        if is_step and not in_procedure:
            flush()
            in_procedure = True
        elif not is_step and in_procedure and line.strip() == "":
            # blank line ends a procedure block
            flush()
            in_procedure = False
        buf.append(line)
    flush()

    return [(t, p) for t, p in blocks if t.strip()]


def chunk_structural(pages: list[dict]) -> list[Chunk]:
    sections = _split_into_sections(pages)
    chunks = []
    idx = 0

    for section in sections:
        title = section["title"]
        page_number = section["page_number"]

        # 1. Tables: always their own chunk, never split
        for tpage, table in section["tables"]:
            table_text = "\n".join(
                " | ".join(str(cell) if cell else "" for cell in row)
                for row in table
            )
            if table_text.strip():
                chunks.append(Chunk(
                    chunk_id=f"struct_{idx:04d}",
                    chunk_text=table_text,
                    page_number=tpage,
                    section_title=title,
                    strategy="structural",
                    is_table=True,
                ))
                idx += 1

        # 2. Prose + procedure blocks within this section
        blocks = _group_procedure_blocks(section["lines"])
        buf_text = ""
        for text, is_procedure in blocks:
            if is_procedure:
                # flush whatever prose was accumulating, then emit the
                # whole procedure as its own chunk regardless of size
                if buf_text.strip():
                    chunks.append(Chunk(
                        chunk_id=f"struct_{idx:04d}", chunk_text=buf_text.strip(),
                        page_number=page_number, section_title=title, strategy="structural",
                    ))
                    idx += 1
                    buf_text = ""
                chunks.append(Chunk(
                    chunk_id=f"struct_{idx:04d}", chunk_text=text.strip(),
                    page_number=page_number, section_title=title, strategy="structural",
                ))
                idx += 1
            else:
                # accumulate prose, flush when it hits the token budget
                candidate = (buf_text + "\n" + text).strip()
                if _token_len(candidate) > MAX_CHUNK_TOKENS and buf_text.strip():
                    chunks.append(Chunk(
                        chunk_id=f"struct_{idx:04d}", chunk_text=buf_text.strip(),
                        page_number=page_number, section_title=title, strategy="structural",
                    ))
                    idx += 1
                    buf_text = text
                else:
                    buf_text = candidate

        if buf_text.strip():
            chunks.append(Chunk(
                chunk_id=f"struct_{idx:04d}", chunk_text=buf_text.strip(),
                page_number=page_number, section_title=title, strategy="structural",
            ))
            idx += 1

    return chunks


if __name__ == "__main__":
    import json
    with open("extracted_pages.json") as f:
        pages = json.load(f)
    chunks = chunk_structural(pages)
    print(f"Structural strategy produced {len(chunks)} chunks")
    save_chunks(chunks, "chunks_structural.json")