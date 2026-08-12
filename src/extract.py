"""
Phase 1 step 1: extract raw text + tables from the manual, page by page.

Both chunking strategies read from this output, so extraction only
happens once. Page numbers are attached here because they get lost
the moment you concatenate everything into one blob of text.

Important gotcha this file exists to solve: pdfplumber gives you text
and tables as two separate, unordered streams. If you naively grab
`page.extract_text()` and `page.extract_tables()` separately (the
version I first wrote), you lose the information of WHERE on the page
the table actually sits relative to the surrounding headings. That
caused a real bug when I tested this against a sample manual: a torque
table ended up attached to "Troubleshooting" instead of "Torque
Specifications" simply because it was the last section open when the
page ended.

The fix: pull word-level bounding boxes and table bounding boxes, then
merge everything into one reading-order sequence per page using their
vertical position. This is the kind of detail that's invisible until
you actually inspect output on a real document — which is exactly why
Phase 3 (eval) exists.
"""
import pdfplumber
import json


def _lines_from_words(words: list) -> list[dict]:
    """Groups word-level bounding boxes into lines by vertical position."""
    lines = []
    current_top = None
    buf = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if current_top is None or abs(w["top"] - current_top) > 3:
            if buf:
                lines.append({"top": current_top, "text": " ".join(x["text"] for x in buf)})
            buf, current_top = [w], w["top"]
        else:
            buf.append(w)
    if buf:
        lines.append({"top": current_top, "text": " ".join(x["text"] for x in buf)})
    return lines


def _word_in_any_bbox(word: dict, bboxes: list) -> bool:
    for (x0, top, x1, bottom) in bboxes:
        if x0 <= word["x0"] <= x1 and top <= word["top"] <= bottom:
            return True
    return False


def extract_pages(pdf_path: str) -> list[dict]:
    """
    Returns a list of page dicts:
    {
        "page_number": 1,
        "items": [
            {"type": "line", "top": 102.3, "text": "3.1 Oil Change Procedure"},
            {"type": "table", "top": 210.5, "rows": [[...], [...]]},
            ...
        ]
    }
    `items` is sorted by vertical position, so text and tables appear
    in true reading order on the page — this is what lets the
    structural chunker attach each table to the correct section.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            found_tables = page.find_tables()
            table_bboxes = [t.bbox for t in found_tables]

            words = page.extract_words()
            # drop words that fall inside a table's bounding box so the
            # table's own (garbled) text doesn't also show up as a "line"
            text_words = [w for w in words if not _word_in_any_bbox(w, table_bboxes)]
            lines = _lines_from_words(text_words)

            items = [{"type": "line", "top": ln["top"], "text": ln["text"]} for ln in lines]
            for t in found_tables:
                items.append({"type": "table", "top": t.bbox[1], "rows": t.extract()})

            items.sort(key=lambda it: it["top"])
            pages.append({"page_number": i, "items": items})
    return pages


if __name__ == "__main__":
    import sys
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "sample_manual.pdf"
    pages = extract_pages(pdf_path)
    print(f"Extracted {len(pages)} pages from {pdf_path}")
    for p in pages[:2]:
        print(f"\n--- Page {p['page_number']} ---")
        for item in p["items"][:8]:
            if item["type"] == "line":
                print(f"  [line]  {item['text'][:80]}")
            else:
                print(f"  [table] {len(item['rows'])} rows")
    with open("extracted_pages.json", "w") as f:
        json.dump(pages, f, indent=2)
