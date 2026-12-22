"""Find MIN_SIM: print top-1 cosine similarity for in-scope vs out-of-scope questions.

Run: python -m scripts.calibrate path/to/Sound.pdf
"""

import sys

import numpy as np

from app import chunker
from app import extract
from app import llm

IN = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]

OUT = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.calibrate path/to/Sound.pdf")
        sys.exit(1)

    pages = extract.extract_pages(sys.argv[1])
    chunks = chunker.chunk_pages(pages)
    vecs = np.vstack(
        [
            llm.embed([llm.format_doc(c["text"]) for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    )

    def top(q: str) -> float:
        return float((vecs @ llm.embed([llm.format_query(q)])[0]).max())

    in_scores = [top(q) for q in IN]
    out_scores = [top(q) for q in OUT]
    print(f"chunks: {len(chunks)}")
    print("in-scope :", [round(x, 2) for x in in_scores])
    print("out-scope:", [round(x, 2) for x in out_scores])
    suggested = round((min(in_scores) + max(out_scores)) / 2, 2)
    print(
        "suggested MIN_SIM ~",
        suggested,
        "(if min(in) <= max(out) your retrieval/chunking needs work)",
    )


if __name__ == "__main__":
    main()
