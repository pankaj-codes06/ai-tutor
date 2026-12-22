"""Run golden-set evaluation without starting the server.

Run: python -m scripts.eval path/to/Sound.pdf [--target-words 140] [--overlap-words 30]
"""

import argparse
import json

import numpy as np

from app import chunker
from app import config as C
from app import extract
from app import images
from app import llm
from app import rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG gating and image retrieval")
    parser.add_argument("pdf", help="Path to chapter PDF (e.g., Sound.pdf)")
    parser.add_argument("--golden", default="tests/golden.json", help="Path to golden JSON")
    parser.add_argument("--target-words", type=int, default=C.CHUNK_TARGET_WORDS)
    parser.add_argument("--overlap-words", type=int, default=C.CHUNK_OVERLAP_WORDS)
    parser.add_argument("--alpha", type=float, default=C.HYBRID_ALPHA, help="1.0=vector only, <1 blends BM25")
    args = parser.parse_args()

    pages = extract.extract_pages(args.pdf)
    chunks = chunker.chunk_pages(
        pages,
        target_words=args.target_words,
        overlap_words=args.overlap_words,
    )
    vecs = np.vstack(
        [
            llm.embed([llm.format_doc(c["text"]) for c in chunks[i : i + 16]])
            for i in range(0, len(chunks), 16)
        ]
    )

    items = images.load_images()
    img_vecs = images.build_image_index(items)

    with open(args.golden, "r", encoding="utf-8") as f:
        gold = json.load(f)

    ok_gate = 0
    ok_words = 0
    ok_img = 0

    print(
        f"Config: target_words={args.target_words}, overlap={args.overlap_words}, "
        f"alpha={args.alpha}, chunks={len(chunks)}, MIN_SIM={C.MIN_SIM}, IMG_MIN_SIM={C.IMG_MIN_SIM}"
    )
    print(f"{'question':55} {'top':>5} {'grounded':<8} {'image':<8} {'status'}")
    print("-" * 88)

    for g in gold:
        res = rag.answer(g["q"], chunks, vecs, alpha=args.alpha)
        img = images.pick_image(g["q"], res["answer"], items, img_vecs, res["grounded"])
        iid = img["id"] if img else None

        gate_ok = (not res["grounded"]) if g.get("expect_refusal") else res["grounded"]
        img_ok = iid == g.get("expect_image")

        words = g.get("expect_words", [])
        if words:
            lower_ans = res["answer"].lower()
            words_ok = all(w.lower() in lower_ans for w in words)
        else:
            words_ok = True

        ok_gate += int(gate_ok)
        ok_words += int(words_ok)
        ok_img += int(img_ok)

        status = "OK" if (gate_ok and img_ok and words_ok) else "CHECK"
        print(
            f"{g['q'][:54]:55} {res['top_score']:5.2f} "
            f"{str(res['grounded']):<8} {str(iid):<8} {status}"
        )

    n = len(gold)
    print("-" * 88)
    print(f"answer-gating: {ok_gate}/{n} | expected-words: {ok_words}/{n} | image: {ok_img}/{n}")


if __name__ == "__main__":
    main()
