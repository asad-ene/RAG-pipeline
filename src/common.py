"""
Shared data structures used by both chunking strategies.

Every chunk, regardless of which strategy produced it, ends up as a
Chunk object so that Phase 3 (eval) and Phase 4 (indexing) don't need
to know or care which strategy created it.
"""
from dataclasses import dataclass, asdict
import json


@dataclass
class Chunk:
    chunk_id: str          # unique id, e.g. "naive_0007" or "struct_0012"
    chunk_text: str        # the actual text that will be embedded
    page_number: int       # 1-indexed page this chunk starts on
    section_title: str     # nearest header above this chunk, "" if none found
    strategy: str          # "naive" or "structural" — lets you filter later
    is_table: bool = False # True if this chunk is a table kept intact


def save_chunks(chunks: list[Chunk], path: str):
    with open(path, "w") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2)
    print(f"Saved {len(chunks)} chunks -> {path}")


def load_chunks(path: str) -> list[Chunk]:
    with open(path) as f:
        raw = json.load(f)
    return [Chunk(**r) for r in raw]
