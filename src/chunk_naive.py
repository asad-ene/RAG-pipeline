"""
Strategy A: naive fixed-size token chunking.

This is the default most tutorials use. It ignores document structure
entirely — it just walks through the concatenated text in fixed token
windows with some overlap so context isn't lost at the boundary.

Why this is the "control group": it's fast to build and often works
okay for prose, but it will split tables mid-row and separate a
procedure step from its heading. Phase 3 will measure how much that
actually hurts retrieval on this specific manual.
"""
from common import Chunk, save_chunks
import tokens


def chunk_naive(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """
    Concatenates all page text (keeping track of which page each
    character range came from), then slides a fixed-size token window
    across it with `overlap` tokens shared between consecutive chunks.
    """
    # Build one big token stream, but remember page boundaries as we go.
    # Deliberately naive: tables get flattened into text with no special
    # treatment at all, same as headers and prose — this is the baseline
    # the structural strategy is being compared against.
    full_text = ""
    page_boundaries = []  # (char_offset, page_number)
    for p in pages:
        page_boundaries.append((len(full_text), p["page_number"]))
        for item in p["items"]:
            if item["type"] == "line":
                full_text += item["text"] + "\n"
            else:  # table -> just flatten rows into text, no special handling
                for row in item["rows"]:
                    full_text += " | ".join(str(c) if c else "" for c in row) + "\n"

    all_tokens = tokens.encode(full_text)

    chunks = []
    start = 0
    idx = 0
    while start < len(all_tokens):
        end = min(start + chunk_size, len(all_tokens))
        chunk_tokens = all_tokens[start:end]
        chunk_text = tokens.decode(chunk_tokens)

        # Figure out which page this chunk starts on by mapping the
        # decoded text back to a character offset in full_text
        char_offset = len(tokens.decode(all_tokens[:start]))
        page_number = 1
        for offset, pnum in page_boundaries:
            if offset <= char_offset:
                page_number = pnum
            else:
                break

        chunks.append(Chunk(
            chunk_id=f"naive_{idx:04d}",
            chunk_text=chunk_text.strip(),
            page_number=page_number,
            section_title="",  # naive chunking doesn't track sections
            strategy="naive",
        ))

        idx += 1
        start += chunk_size - overlap  # slide forward, leaving `overlap` tokens shared

    return [c for c in chunks if c.chunk_text]  # drop any empty trailing chunk


if __name__ == "__main__":
    import json
    with open("extracted_pages.json") as f:
        pages = json.load(f)
    chunks = chunk_naive(pages)
    print(f"Naive strategy produced {len(chunks)} chunks")
    save_chunks(chunks, "chunks_naive.json")
