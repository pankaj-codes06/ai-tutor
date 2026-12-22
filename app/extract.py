"""PDF -> clean text pages + automatic figure/diagram extraction with captions."""

import os
import re

import pymupdf  # pip install pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)
# Guard against inline prose references starting a line like "Fig. 5.10 shows..." or "Fig. 5.10)."
_INLINE_VERB_RE = re.compile(
    r"^(?:shows?|illustrates?|depicts?|represents?|explains?|demonstrates?|"
    r"is|are|was|were|has|have|can|will|may|also)\b",
    re.I,
)
FIG_CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?)\s*(\d+\.\d+)(?!\s*[\),;])\s*[:\-–]?\s*(.*)$", re.I)
STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "into",
    "show", "view", "using", "between", "under", "during", "over", "its",
}


def _dedupe_lines(text: str) -> str:
    """Bold text in NCERT-style PDFs is overprinted ('Fig. 11.7:' repeated). Collapse repeats."""
    out = []
    for ln in (line.strip() for line in text.splitlines()):
        if not ln or NOISE.match(ln):
            continue
        if out and ln == out[-1]:
            continue
        out.append(ln)
    return "\n".join(out)


def extract_pages(pdf_path: str) -> list[dict]:
    """Return list of {"page": int, "text": str}. Raises ValueError for unreadable/scanned PDFs."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}") from e

    with doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")

        pages = []
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]

            # Reading order: left column top->bottom, then right column top->bottom.
            # Wide blocks starting in the left half (e.g., titles) stay in the left group.
            def sort_key(b):
                col = 0 if b[0] < mid - 20 else 1
                return (col, round(b[1]), b[0])

            blocks.sort(key=sort_key)
            raw_text = "\n".join(b[4] for b in blocks)
            cleaned = _dedupe_lines(raw_text)
            if cleaned:
                pages.append({"page": i, "text": cleaned})

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < 200:
        raise ValueError("No extractable text (scanned PDF?). OCR is not supported.")

    return pages


def _keywords_from_caption(fig_num: str, title: str) -> list[str]:
    words = re.findall(r"[a-z]{3,}", title.lower())
    seen = set()
    kws = [f"figure {fig_num}", f"fig {fig_num}", fig_num]
    for w in words:
        if w in STOP_WORDS or w in seen:
            continue
        seen.add(w)
        kws.append(w)
        if len(kws) >= 12:
            break
    return kws


def _clean_caption_text(raw: str) -> tuple[str, str] | None:
    """Parse 'Figure 5.10 Schematic sectional view...' -> ('5.10', 'Schematic sectional view...')."""
    lines = []
    for ln in (l.strip() for l in raw.splitlines()):
        if not ln:
            continue
        if lines and ln == lines[-1]:
            continue
        lines.append(ln)
    if not lines:
        return None
    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
    m = FIG_CAPTION_RE.match(joined)
    if not m:
        return None
    fig_num = m.group(1)
    title = m.group(2).strip(" .:-–")
    # Remove duplicated prefix if overprinted inline (e.g. 'Figure 5.3 Figure 5.3 (a) ...')
    dup = re.match(rf"^(?:Figure|Fig\.?)\s*{re.escape(fig_num)}\s*[:\-–]?\s*(.*)$", title, re.I)
    if dup:
        title = dup.group(1).strip(" .:-–")
    # Ignore prose sentences like "Fig. 5.10 shows the chambers of the heart."
    if _INLINE_VERB_RE.match(title):
        return None
    cleaned_title = (title or f"Diagram {fig_num}")[:180]
    caption = f"Figure {fig_num}: {cleaned_title}"
    return fig_num, cleaned_title, caption


def _nearby_chapter_text(blocks: list, cap_idx: int, cap_rect: pymupdf.Rect, max_chars: int = 280) -> str:
    """Collect a concise snippet of non-caption body text nearest to the figure on the same page."""
    ranked: list[tuple[float, str]] = []
    for idx, b in enumerate(blocks):
        if idx == cap_idx:
            continue
        r = pymupdf.Rect(b[:4])
        txt = re.sub(r"\s+", " ", _dedupe_lines(b[4])).strip()
        if len(txt) < 25:
            continue
        if FIG_CAPTION_RE.match(txt):
            continue
        # Prefer text blocks vertically close to the caption (above or below)
        if r.y0 >= cap_rect.y1 - 4:
            dist = r.y0 - cap_rect.y1
        elif r.y1 <= cap_rect.y0 + 4:
            dist = cap_rect.y0 - r.y1
        else:
            dist = 0.0
        ranked.append((dist, txt))
    ranked.sort(key=lambda item: item[0])
    parts: list[str] = []
    total = 0
    for _, txt in ranked[:2]:
        remaining = max_chars - total
        if remaining <= 20:
            break
        snippet = txt[:remaining].rsplit(" ", 1)[0] if len(txt) > remaining else txt
        parts.append(snippet)
        total += len(snippet) + 1
    return " ".join(parts).strip()


def _find_figure_crop(page: pymupdf.Page, cap_rect: pymupdf.Rect) -> pymupdf.Rect | None:
    """Find the visual region (images + drawings) directly above a figure caption."""
    page_rect = page.rect
    search_top = max(page_rect.y0 + 18, cap_rect.y0 - 380)
    search_bottom = cap_rect.y0 + 4

    # Horizontal window centered loosely on caption (handles both full-width and column figures)
    is_narrow = cap_rect.width < page_rect.width * 0.55
    if is_narrow:
        x_pad = 45
        x_min = max(page_rect.x0, cap_rect.x0 - x_pad)
        x_max = min(page_rect.x1, cap_rect.x1 + x_pad)
    else:
        x_min = page_rect.x0 + 18
        x_max = page_rect.x1 - 18

    search_box = pymupdf.Rect(x_min, search_top, x_max, search_bottom)
    candidates: list[pymupdf.Rect] = []

    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width < 35 or r.height < 35:
            continue
        if r.width > page_rect.width * 0.95 and r.height > page_rect.height * 0.85:
            continue  # skip full-page background
        if r.intersects(search_box) and r.y1 <= cap_rect.y1 + 5:
            candidates.append(r)

    for d in page.get_drawings():
        r = d.get("rect")
        if r is None:
            continue
        r = pymupdf.Rect(r)
        if r.is_empty or (r.width < 8 and r.height < 8):
            continue
        if r.width > page_rect.width * 0.92 and r.height > page_rect.height * 0.80:
            continue  # skip page border
        if r.intersects(search_box) and r.y1 <= cap_rect.y0 + 6:
            candidates.append(r)

    if candidates:
        # Keep only elements near the bottom of the candidate cluster (closest to this caption)
        # so we don't accidentally swallow a different figure higher on the page.
        candidates.sort(key=lambda r: r.y1, reverse=True)
        union = pymupdf.Rect(candidates[0])
        for r in candidates[1:]:
            gap = union.y0 - r.y1
            if gap <= 55 or r.intersects(union):
                union |= r
        # Add generous padding for text labels/arrows surrounding the artwork
        crop = pymupdf.Rect(union.x0 - 24, union.y0 - 20, union.x1 + 24, cap_rect.y1 + 6)
    else:
        # Fallback: capture a modest box right above the caption when artwork isn't boxed
        crop = pymupdf.Rect(x_min, max(page_rect.y0 + 25, cap_rect.y0 - 180), x_max, cap_rect.y1 + 6)

    crop &= page_rect
    if crop.width < 80 or crop.height < 60:
        return None
    return crop


def extract_figures(pdf_path: str, out_dir: str, topic_id: str, dpi: int = 180) -> list[dict]:
    """Extract labeled figures ('Figure X.Y ...') as PNGs and return image metadata dicts.

    Uses 180 DPI (within 150-200 DPI target) and captures caption, title, page, keywords,
    description, nearby_text, and a safe /topic-images/{topic_id}/{filename} URL.
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return []

    os.makedirs(out_dir, exist_ok=True)
    figures: dict[str, dict] = {}

    with doc:
        for page_num, page in enumerate(doc, start=1):
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            # Sort top-to-bottom so captions are processed in natural order
            blocks.sort(key=lambda b: (round(b[1]), b[0]))

            for cap_idx, b in enumerate(blocks):
                parsed = _clean_caption_text(b[4])
                if not parsed:
                    continue
                fig_num, title, caption = parsed
                # Skip tiny fragments that lack a real descriptive title
                if len(title) < 4:
                    continue
                if fig_num in figures:
                    continue

                cap_rect = pymupdf.Rect(b[:4])
                crop = _find_figure_crop(page, cap_rect)
                if crop is None:
                    continue

                slug = fig_num.replace(".", "_")
                filename = f"fig_{slug}.png"
                out_path = os.path.join(out_dir, filename)
                try:
                    pix = page.get_pixmap(clip=crop, dpi=dpi, alpha=False)
                    if pix.width < 120 or pix.height < 90:
                        continue
                    pix.save(out_path)
                except Exception:
                    continue

                nearby = _nearby_chapter_text(blocks, cap_idx, cap_rect)
                desc = f"{title} (page {page_num})."
                if nearby:
                    desc = f"{desc} {nearby}"

                figures[fig_num] = {
                    "id": f"fig_{slug}",
                    "filename": filename,
                    "title": title,
                    "caption": caption,
                    "page": page_num,
                    "keywords": _keywords_from_caption(fig_num, title),
                    "description": desc,
                    "nearby_text": nearby,
                    "url": f"/topic-images/{topic_id}/{filename}",
                }

    # Sort naturally by chapter.figure number (e.g. 5.2 before 5.10)
    def _fig_key(fig_id: str) -> tuple[int, ...]:
        parts = re.findall(r"\d+", fig_id)
        return tuple(int(p) for p in parts) if parts else (0,)

    return sorted(figures.values(), key=lambda it: _fig_key(it["id"]))
