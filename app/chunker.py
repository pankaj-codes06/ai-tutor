"""Sentence-aware chunking with overlap. Keeps page + section metadata."""

import re

from . import config as C

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z][^?]{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def chunk_pages(
    pages: list[dict],
    target_words: int = C.CHUNK_TARGET_WORDS,
    overlap_words: int = C.CHUNK_OVERLAP_WORDS,
) -> list[dict]:
    """Split extracted pages into overlapping sentence-aligned chunks."""
    chunks: list[dict] = []
    section = "Introduction"
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush(carry_overlap: bool = True) -> None:
        nonlocal buf, buf_pages
        if not buf:
            return
        # Skip flushing an overlap-only tail at a section heading or EOF (already emitted)
        if not buf_pages:
            buf = []
            return
        text = " ".join(buf).strip()
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(buf_pages),
                    "section": section,
                }
            )

        if not carry_overlap or overlap_words <= 0:
            buf, buf_pages = [], set()
            return

        # Overlap: carry the tail sentences forward so ideas on a boundary stay intact
        tail: list[str] = []
        n = 0
        for s in reversed(buf):
            n += _words(s)
            tail.insert(0, s)
            if n >= overlap_words:
                break
        buf, buf_pages = tail, set()

    for p in pages:
        # Join hard-wrapped lines into paragraphs, keeping numbered headings on their own
        lines = p["text"].split("\n")
        para: list[str] = []
        units: list = []
        for ln in lines:
            if HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                units.append(("H", ln))
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush(carry_overlap=False)
                section = u[1]
                continue

            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue

                # Very long 'sentences' (bullet lists, formulas) -> hard split by words
                if _words(s) > target_words:
                    w = s.split()
                    parts = [
                        " ".join(w[i : i + target_words])
                        for i in range(0, len(w), target_words)
                    ]
                else:
                    parts = [s]

                for part in parts:
                    buf.append(part)
                    buf_pages.add(p["page"])
                    if _words(" ".join(buf)) >= target_words:
                        flush(carry_overlap=True)

    flush(carry_overlap=False)
    return chunks
