"""Image metadata loading, embedding, candidate score logging, and best-match selection."""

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


import re


GENERIC_NEARBY_WORDS = {
    "sound", "sounds", "wave", "waves", "used", "uses", "part", "parts",
    "show", "shows", "high", "low", "from", "into", "with", "that", "this",
    "medium", "object", "objects", "inside", "back", "creating", "series",
    "between", "above", "below", "when", "what", "which", "where", "there",
    "figure", "diagram",
}


def _filter_relevant_nearby(it: dict) -> str:
    """Keep only nearby_text sentences that specifically reference or match this figure.

    Excludes ultra-generic chapter words (like 'sound' or 'wave') so unrelated sections
    on the same page (e.g. a stethoscope paragraph next to a sound-board diagram) cannot
    pollute the figure's embedding vector.
    """
    nearby = str(it.get("nearby_text", "")).strip()
    if not nearby:
        return ""
    kws = {
        k.lower()
        for k in it.get("keywords", [])
        if len(k) >= 4
        and not k[0].isdigit()
        and not k.startswith(("fig", "figure"))
        and k.lower() not in GENERIC_NEARBY_WORDS
    }
    # Extract figure number if present (e.g. fig_11_11 -> 11.11)
    fig_id = str(it.get("id", ""))
    m = re.match(r"^fig_(\d+)_(\d+)$", fig_id)
    fig_ref = re.compile(rf"\b(?:fig\.?|figure)\s*{m.group(1)}\.{m.group(2)}\b", re.I) if m else None

    kept = []
    for sent in re.split(r"(?<=[.!?])\s+", nearby):
        sl = sent.lower()
        explicit = bool(fig_ref and fig_ref.search(sl))
        hits = sum(1 for k in kws if k in sl)
        # Accept if sentence explicitly cites Fig. X.Y OR matches >= 2 specific terms (or 1 when title has 1)
        min_hits = 1 if len(kws) == 1 else 2
        if explicit or (kws and hits >= min_hits):
            kept.append(sent.strip())
    return " ".join(kept).strip()


def image_text(it: dict) -> str:
    """Text embedded for each diagram: title + concept + caption + keywords + filtered nearby context."""
    raw_desc = str(it.get("description", "")).strip()
    raw_nearby = str(it.get("nearby_text", "")).strip()
    # Strip un-filtered nearby_text that extract_figures() may have appended into description
    if raw_nearby and raw_nearby in raw_desc:
        clean_desc = raw_desc.replace(raw_nearby, "").strip(" .")
    else:
        clean_desc = raw_desc
    relevant_nearby = _filter_relevant_nearby(it)

    parts = [
        it.get("title", ""),
        it.get("concept", ""),
        it.get("caption", ""),
        ", ".join(it.get("labels", [])),
        ", ".join(it.get("keywords", [])),
        clean_desc,
        relevant_nearby,
    ]
    seen: list[str] = []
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


def score_images(
    query: str,
    answer_text: str,
    items: list[dict],
    img_vecs: np.ndarray,
) -> list[dict]:
    """Compute and return scores for ALL candidate images for diagnostics and tuning.

    Formula (assignment baseline):
        score = 0.6 * sim(query) + 0.4 * sim(answer[:500]) + 0.03 * keyword_hits
    """
    if not items or len(img_vecs) == 0:
        return []

    qv = llm.embed([llm.format_query(query), llm.format_query(answer_text[:500])])
    q_sims = img_vecs @ qv[0]
    a_sims = img_vecs @ qv[1]
    ql = (query + " " + answer_text).lower()

    results: list[dict] = []
    for j, it in enumerate(items):
        kw_hits = sum(k.lower() in ql for k in it.get("keywords", []))
        total = 0.6 * float(q_sims[j]) + 0.4 * float(a_sims[j]) + 0.03 * kw_hits
        results.append(
            {
                "id": it["id"],
                "filename": it["filename"],
                "q_sim": round(float(q_sims[j]), 3),
                "a_sim": round(float(a_sims[j]), 3),
                "kw_hits": kw_hits,
                "score": round(total, 3),
                "index": j,
            }
        )
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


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
    Logs all candidate scores at DEBUG level for diagnosis.
    Returns None when the answer is a refusal or the best score is below min_sim.
    """
    if not grounded or not items or len(img_vecs) == 0:
        return None

    threshold = C.IMG_MIN_SIM if min_sim is None else min_sim
    ranked = score_images(query, answer_text, items, img_vecs)
    logger.debug(
        "Image candidates for %r (threshold=%.2f): %s",
        query[:80],
        threshold,
        [(r["id"], r["score"], f"q={r['q_sim']}", f"a={r['a_sim']}", f"kw={r['kw_hits']}") for r in ranked],
    )

    best = ranked[0]
    if best["score"] < threshold:
        return None

    chosen = items[best["index"]]
    if not os.path.exists(os.path.join(images_dir, chosen["filename"])):
        return None

    return {
        **chosen,
        "url": chosen.get("url") or f"/static/images/{chosen['filename']}",
        "score": best["score"],
    }
