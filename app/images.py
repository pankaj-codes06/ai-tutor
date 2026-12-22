"""Image metadata loading, embedding, and best-match selection."""

import json
import logging
import os

import numpy as np

from . import config as C
from . import llm

logger = logging.getLogger(__name__)


def load_images(path: str = C.IMAGES_JSON, strict: bool = False) -> list[dict]:
    """Load image metadata JSON. Logs warnings for missing PNGs unless strict=True."""
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)

    missing = []
    for it in items:
        img_path = os.path.join(C.IMAGES_DIR, it["filename"])
        if not os.path.exists(img_path):
            missing.append(it["filename"])

    if strict and missing:
        raise FileNotFoundError(f"Missing image files in {C.IMAGES_DIR}: {missing}")
    if missing:
        logger.warning(
            "Image files not yet present in %s: %s (metadata loaded; copy PNGs to enable display)",
            C.IMAGES_DIR,
            ", ".join(missing),
        )
    return items


def image_text(it: dict) -> str:
    """Text embedded for each diagram: caption + title + keywords + description + nearby text."""
    parts = [
        it.get("caption", ""),
        it.get("title", ""),
        ", ".join(it.get("keywords", [])),
        it.get("description", ""),
        it.get("nearby_text", ""),
    ]
    # Preserve order while avoiding exact duplicate segments when description already includes nearby text
    seen = []
    for p in parts:
        p = str(p).strip()
        if p and p not in seen:
            seen.append(p)
    return llm.format_doc(". ".join(seen))


def build_image_index(items: list[dict]) -> np.ndarray:
    """Embed all image metadata descriptions once."""
    if not items:
        return np.zeros((0, llm.DIM), dtype="float32")
    return llm.embed([image_text(i) for i in items])


def pick_image(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
    grounded: bool = True,
    images_dir: str = C.IMAGES_DIR,
    min_sim: float | None = None,
) -> dict | None:
    """Return ONE best image dict or None.

    Score = 0.6 * sim(query) + 0.4 * sim(answer[:500]) + 0.03 * keyword_hits.
    Returns None when the answer is a refusal or the best score is below min_sim.
    """
    if not grounded or not items or len(img_vecs) == 0:
        return None

    threshold = C.IMG_MIN_SIM if min_sim is None else min_sim
    qv = llm.embed([llm.format_query(query), llm.format_query(answer_text[:500])])
    scores = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    ql = (query + " " + answer_text).lower()
    for j, it in enumerate(items):
        # Small tie-breaker bonus for exact keyword matches
        scores[j] += 0.03 * sum(k.lower() in ql for k in it["keywords"])

    best_idx = int(np.argmax(scores))
    if scores[best_idx] < threshold:
        return None

    chosen = items[best_idx]
    if not os.path.exists(os.path.join(images_dir, chosen["filename"])):
        return None

    return {
        **chosen,
        "url": chosen.get("url") or f"/static/images/{chosen['filename']}",
        "score": round(float(scores[best_idx]), 3),
    }
