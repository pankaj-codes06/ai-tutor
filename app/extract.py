"""PDF -> clean text pages (band-aware 2-column order) + robust figure/diagram extraction."""

from collections import Counter
import os
import re

import pymupdf  # pip install pymupdf

from .images import GENERIC_NEARBY_WORDS

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)
# Guard against inline prose references starting a line like "Fig. 5.10 shows..." or "Fig. 5.10)."
_INLINE_VERB_RE = re.compile(
    r"^(?:shows?|illustrates?|depicts?|represents?|explains?|demonstrates?|"
    r"is|are|was|were|has|have|can|will|may|also|and|or|to|of|in|on|at)\b",
    re.I,
)
# Reject inline sub-panel prose like "Fig. 11.6(b) represent..." or "Fig. 11.6(c), which..."
_INLINE_SUBPANEL_RE = re.compile(r"^\([a-z]\)\s*(?:,|and\b|[a-z])", re.I)
FIG_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?)\s*(\d+\.\d+)(?!\s*[\),;])(\s*[:\-–])?\s*(.*)$",
    re.I,
)
# Matches a caption embedded later on a line (only when followed by explicit colon ':')
_COLON_CAPTION_SEARCH_RE = re.compile(
    r"(?<![\"'`])(?<!\w)((?:Figure|Fig\.?)\s*(\d+\.\d+)\s*:\s*([A-Za-z(].+))$",
    re.I,
)
HEADING_RE = re.compile(r"^\d{1,2}\.\d(?:\.\d)?\s+[A-Za-z]")
_SECTION_NOISE_RE = re.compile(r"^(?:activity|uestion|questions?|exercises?|table\s+\d|example\s+\d)", re.I)
STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "into",
    "show", "view", "using", "between", "under", "during", "over", "its",
}


def _dedupe_lines(text: str) -> str:
    """Collapse overprinted bold lines and drop running headers/footers/page numbers."""
    out: list[str] = []
    for raw_ln in text.splitlines():
        # Repair replacement-char soft hyphens emitted by some PDFs (e.g. 'well\ufffddefined' -> 'well-defined')
        ln = re.sub(r"([A-Za-z])\ufffd([A-Za-z])", r"\1-\2", raw_ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if not ln or NOISE.match(ln):
            continue
        ln = re.sub(
            r"^((?:Figure|Fig\.?)\s*\d+\.\d+\s*[:\-–]?)\s+\1",
            r"\1",
            ln,
            flags=re.I,
        ).strip()
        if out and ln == out[-1]:
            continue
        if (
            out
            and FIG_CAPTION_RE.match(ln)
            and FIG_CAPTION_RE.match(out[-1])
            and ln.rstrip(".") == out[-1].rstrip(".")
        ):
            continue
        out.append(ln)
    return "\n".join(out)


def _join_hyphenated_lines(text: str) -> str:
    """Rejoin words split across PDF hard line-breaks (e.g., 'trans-\\nport' -> 'transport')."""
    return re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)


def _is_running_margin_noise(rect: pymupdf.Rect, page_rect: pymupdf.Rect, text: str) -> bool:
    """Detect running headers/footers in the top/bottom 5.5% margin bands."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return True
    in_top = rect.y1 <= page_rect.y0 + page_rect.height * 0.055
    in_bottom = rect.y0 >= page_rect.y1 - page_rect.height * 0.055
    if (in_top or in_bottom) and (NOISE.match(clean) or (len(clean) <= 24 and clean.isupper())):
        return True
    return False


def _is_full_width_block(
    rect: pymupdf.Rect,
    page_rect: pymupdf.Rect,
    text: str = "",
    all_blocks: list | None = None,
    self_block=None,
) -> bool:
    """True when a heading/caption spans across the midline OR sits alone vertically with no side neighbor."""
    mid = page_rect.x0 + page_rect.width / 2
    spans_mid = rect.x0 < mid - 20 and rect.x1 > mid + 20
    if spans_mid and rect.width > page_rect.width * 0.55:
        return True
    if all_blocks is not None and rect.x0 < mid - 20:
        first_ln = text.splitlines()[0].strip() if text.strip() else ""
        if HEADING_RE.match(first_ln) or (first_ln and len(first_ln) <= 65 and len(text.splitlines()) <= 2):
            has_side_neighbor = any(
                other is not self_block
                and other[0] >= mid - 20
                and pymupdf.Rect(other[:4]).y0 < rect.y1
                and pymupdf.Rect(other[:4]).y1 > rect.y0
                for other in all_blocks
            )
            if not has_side_neighbor:
                return True
    return False


def _order_blocks_reading_order(blocks: list, page_rect: pymupdf.Rect) -> list:
    """Order PDF text blocks with band-aware two-column detection."""
    filtered = []
    for b in blocks:
        r = pymupdf.Rect(b[:4])
        if _is_running_margin_noise(r, page_rect, b[4]):
            continue
        filtered.append(b)

    filtered.sort(key=lambda b: (round(b[1]), b[0]))
    mid = page_rect.x0 + page_rect.width / 2

    ordered: list = []
    band: list = []

    def flush_band() -> None:
        if not band:
            return
        left = [b for b in band if b[0] < mid - 20]
        right = [b for b in band if b[0] >= mid - 20]
        left.sort(key=lambda b: (round(b[1]), b[0]))
        right.sort(key=lambda b: (round(b[1]), b[0]))
        ordered.extend(left)
        ordered.extend(right)
        band.clear()

    for b in filtered:
        r = pymupdf.Rect(b[:4])
        if _is_full_width_block(r, page_rect, b[4], filtered, b):
            flush_band()
            ordered.append(b)
        else:
            band.append(b)

    flush_band()
    return ordered


def _reconstruct_block_text(raw: str) -> str:
    """Preserve headings and figure captions on their own lines; rejoin broken paragraph wraps."""
    cleaned = _dedupe_lines(_join_hyphenated_lines(raw))
    if not cleaned:
        return ""
    lines = cleaned.splitlines()
    out: list[str] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            out.append(" ".join(para))
            para.clear()

    for ln in lines:
        if HEADING_RE.match(ln) or FIG_CAPTION_RE.match(ln):
            flush_para()
            out.append(ln)
        else:
            para.append(ln)
    flush_para()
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
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            ordered = _order_blocks_reading_order(blocks, page.rect)
            parts = [p for p in (_reconstruct_block_text(b[4]) for b in ordered) if p]
            cleaned = _dedupe_lines("\n".join(parts))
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


def _clean_caption_text(raw: str, is_italic: bool = False) -> tuple[str, str, str] | None:
    """Parse a genuine figure caption; reject inline body references like 'Fig. 11.6(b) represent...'."""
    lines = []
    for ln in (line.strip() for line in raw.splitlines()):
        if not ln:
            continue
        if lines and ln == lines[-1]:
            continue
        lines.append(ln)
    if not lines:
        return None
    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()

    m = FIG_CAPTION_RE.match(joined)
    has_colon = False
    if m:
        fig_num = m.group(1)
        has_colon = bool(m.group(2) and ":" in m.group(2))
        title = m.group(3).strip(" .:-–")
    else:
        # Handle rare PDF block merging where 'Fig. 11.9: Reflection of sound' follows a table row
        cm = _COLON_CAPTION_SEARCH_RE.search(joined)
        if not cm:
            return None
        fig_num = cm.group(2)
        has_colon = True
        title = cm.group(3).strip(" .:-–")

    dup = re.match(
        rf"^(?:Figure|Fig\.?)\s*{re.escape(fig_num)}\s*[:\-–]?\s*(.*)$",
        title,
        re.I,
    )
    if dup:
        title = dup.group(1).strip(" .:-–")

    # Reject inline prose sentences when there is no explicit colon or italic caption styling
    if not has_colon and not is_italic:
        if _INLINE_VERB_RE.match(title) or _INLINE_SUBPANEL_RE.match(title):
            return None
    elif not has_colon and _INLINE_SUBPANEL_RE.match(title):
        return None
    # Also reject inline sub-panel comma clauses like "Fig. 11.6(c), which..." regardless of styling
    if re.match(r"^\([a-z]\)\s*,", title, re.I):
        return None

    cleaned_title = (title or f"Diagram {fig_num}")[:220]
    caption = f"Figure {fig_num}: {cleaned_title}"
    return fig_num, cleaned_title, caption


def _extract_caption_candidates(page: pymupdf.Page) -> list[dict]:
    """Detect figure captions using line/span geometry, baseline merging, and font styling."""
    page_dict = page.get_text("dict")
    all_lines: list[dict] = []

    for blk in page_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            spans = ln.get("spans", [])
            txt = "".join(s.get("text", "") for s in spans).strip()
            if not txt:
                continue
            italic_chars = sum(len(s.get("text", "")) for s in spans if s.get("flags", 0) & 2)
            total_chars = max(1, sum(len(s.get("text", "")) for s in spans))
            all_lines.append(
                {
                    "text": txt,
                    "rect": pymupdf.Rect(ln["bbox"]),
                    "is_italic": (italic_chars / total_chars) >= 0.4,
                }
            )

    all_lines.sort(key=lambda e: (round(e["rect"].y0), e["rect"].x0))
    raw_hits: list[dict] = []
    used: set[int] = set()

    for i, cur in enumerate(all_lines):
        if i in used:
            continue
        if not (FIG_CAPTION_RE.match(cur["text"]) or _COLON_CAPTION_SEARCH_RE.search(cur["text"])):
            continue

        combined_text = cur["text"]
        combined_rect = pymupdf.Rect(cur["rect"])
        is_italic = cur["is_italic"]
        has_colon = ":" in cur["text"]
        used.add(i)

        # Merge horizontally adjacent text on the SAME baseline (fixes "Fig. 11.7:" split from title!)
        if has_colon and re.match(r"^(?:Figure|Fig\.?)\s*\d+\.\d+\s*:\s*$", combined_text, re.I):
            for k in range(len(all_lines)):
                if k in used:
                    continue
                cand = all_lines[k]
                if (
                    abs(cand["rect"].y0 - combined_rect.y0) <= 5
                    and -4 <= cand["rect"].x0 - combined_rect.x1 <= 140
                ):
                    combined_text += " " + cand["text"]
                    combined_rect |= cand["rect"]
                    is_italic = is_italic or cand["is_italic"]
                    used.add(k)
                    break

        # Merge up to 2 wrapped continuation lines directly below the caption
        for _ in range(2):
            best_nxt = None
            for k in range(len(all_lines)):
                if k in used:
                    continue
                nxt = all_lines[k]
                gap = nxt["rect"].y0 - combined_rect.y1
                if not (-1 <= gap <= 8):
                    continue
                if nxt["rect"].x0 < cur["rect"].x0 - 20 or nxt["rect"].x0 > combined_rect.x1:
                    continue
                if FIG_CAPTION_RE.match(nxt["text"]) or HEADING_RE.match(nxt["text"]) or _SECTION_NOISE_RE.match(nxt["text"]):
                    continue
                # Must stay aligned with caption block (avoid swallowing prose in same column)
                if not (nxt["is_italic"] or gap <= 4.5):
                    continue
                if best_nxt is None or nxt["rect"].y0 < all_lines[best_nxt]["rect"].y0:
                    best_nxt = k
            if best_nxt is None:
                break
            nxt = all_lines[best_nxt]
            combined_text += " " + nxt["text"]
            combined_rect |= nxt["rect"]
            used.add(best_nxt)

        parsed = _clean_caption_text(combined_text, is_italic=is_italic)
        if parsed:
            fig_num, title, caption = parsed
            if len(title) >= 4:
                # Quality score: real colon+italic captions outrank plain inline text mentions
                quality = (2 if has_colon else 0) + (1 if is_italic else 0)
                raw_hits.append(
                    {
                        "fig_num": fig_num,
                        "title": title,
                        "caption": caption,
                        "rect": combined_rect,
                        "has_colon": has_colon,
                        "is_italic": is_italic,
                        "quality": quality,
                    }
                )

    best_by_num: dict[str, dict] = {}
    for h in raw_hits:
        prev = best_by_num.get(h["fig_num"])
        if prev is None or h["quality"] > prev["quality"]:
            best_by_num[h["fig_num"]] = h

    return sorted(best_by_num.values(), key=lambda h: (round(h["rect"].y0), h["rect"].x0))


def _nearby_chapter_text(
    blocks: list,
    cap_rect: pymupdf.Rect,
    fig_num: str = "",
    keywords: list[str] | None = None,
    max_chars: int = 280,
) -> str:
    """Collect concise *relevant* body text referencing or specifically matching this figure."""
    kw_set = {
        k.lower()
        for k in (keywords or [])
        if len(k) >= 4
        and not k[0].isdigit()
        and not k.startswith(("fig", "figure"))
        and k.lower() not in GENERIC_NEARBY_WORDS
    }
    min_hits = 1 if len(kw_set) == 1 else 2
    fig_ref = re.compile(rf"\b(?:fig\.?|figure)\s*{re.escape(fig_num)}\b", re.I) if fig_num else None

    ranked: list[tuple[tuple[int, int, float], str]] = []
    for b in blocks:
        r = pymupdf.Rect(b[:4])
        if r.intersects(cap_rect) and r.height <= cap_rect.height + 10:
            continue
        txt = re.sub(r"\s+", " ", _dedupe_lines(b[4])).strip()
        if len(txt) < 25 or FIG_CAPTION_RE.match(txt):
            continue
        if r.y0 >= cap_rect.y1 - 4:
            dist = r.y0 - cap_rect.y1
        elif r.y1 <= cap_rect.y0 + 4:
            dist = cap_rect.y0 - r.y1
        else:
            dist = 0.0
        if dist > 95:
            continue
        if cap_rect.width < 320 and (r.x0 > cap_rect.x1 + 30 or r.x1 < cap_rect.x0 - 30):
            continue
        tl = txt.lower()
        explicit_ref = bool(fig_ref and fig_ref.search(tl))
        overlap = sum(1 for k in kw_set if k in tl)
        if not explicit_ref and (not kw_set or overlap < min_hits):
            continue
        ranked.append(((0 if explicit_ref else 1, -overlap, dist), txt))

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


def _is_body_paragraph_block(text: str, rect: pymupdf.Rect) -> bool:
    """True for dense prose paragraphs, Activity boxes, or Questions (excluded from diagram boxes)."""
    clean = re.sub(r"\s+", " ", text).strip()
    if _SECTION_NOISE_RE.match(clean):
        return True
    if len(clean) >= 75:
        return True
    if rect.height > 85 and len(clean.split()) >= 12:
        return True
    return False


def _is_short_label_block(text: str, rect: pymupdf.Rect) -> bool:
    """True for short callout labels near a diagram (e.g., 'Aorta', 'Vibrating tuning fork')."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean or len(clean) > 52 or len(clean.split()) > 8:
        return False
    if FIG_CAPTION_RE.match(clean) or NOISE.match(clean) or HEADING_RE.match(clean):
        return False
    if _SECTION_NOISE_RE.match(clean):
        return False
    # Allow both horizontal labels (h <= 42) and rotated vertical labels like "Ultrasound" (w <= 22)
    return rect.height <= 42 or rect.width <= 24


def _is_decorative_drawing(d: dict, page_rect: pymupdf.Rect) -> bool:
    """Filter out page borders, tall Activity margin bars, horizontal rules, and giant watermarks."""
    r = d.get("rect")
    if r is None:
        return True
    r = pymupdf.Rect(r)
    if r.is_empty or (r.width < 6 and r.height < 6):
        return True
    # Full-page or near-full-page borders / backgrounds / giant diagonal watermarks
    if r.width > page_rect.width * 0.85 or r.height > page_rect.height * 0.55:
        return True
    # Tall thin margin accent bars (NCERT Activity / Question vertical bars & red footer stripe)
    if r.width <= 16 and r.height >= 55:
        return True
    # Long thin horizontal underline rules (e.g., 'Activity ____________ 11.2')
    if r.height <= 3.0 and r.width >= 100:
        return True
    # Very faint neutral light-grey large watermark fills WITH no dark border stroke
    fill = d.get("fill")
    color = d.get("color")
    has_visible_stroke = bool(color and len(color) == 3 and min(color) <= 0.80)
    if (
        not has_visible_stroke
        and fill
        and len(fill) == 3
        and min(fill) > 0.84
        and (max(fill) - min(fill)) < 0.08
        and r.width * r.height > 12000
    ):
        return True
    return False


def _repeated_image_xrefs(doc: pymupdf.Document, min_pages: int = 3) -> set[int]:
    """Identify image xrefs appearing across many pages (logos, watermarks, headers)."""
    if doc.page_count < min_pages:
        return set()
    page_hits: Counter[int] = Counter()
    for page in doc:
        seen_on_page = {info.get("xref") for info in page.get_image_info(xrefs=True) if info.get("xref")}
        for xref in seen_on_page:
            page_hits[xref] += 1
    return {xref for xref, count in page_hits.items() if count >= min_pages}


def _find_figure_crop(
    page: pymupdf.Page,
    blocks: list,
    cap_idx: int,
    cap_rect: pymupdf.Rect,
    top_limit: float,
    ignored_xrefs: set[int],
    col_bounds: tuple[float, float] | None = None,
) -> tuple[pymupdf.Rect | None, int | None]:
    """Find the tight visual region directly above a figure caption.

    Enforces column isolation for single-column figures, excludes decorative watermarks /
    margin bars / horizontal rules, stops strictly above the printed caption, and includes
    surrounding short callout labels without swallowing adjacent body paragraphs.
    """
    page_rect = page.rect
    search_top = max(page_rect.y0 + 18, top_limit, cap_rect.y0 - 380)
    search_bottom = cap_rect.y0 + 2

    if col_bounds is not None:
        x_min, x_max = col_bounds
    else:
        is_narrow = cap_rect.width < page_rect.width * 0.56
        mid = page_rect.x0 + page_rect.width / 2
        if is_narrow:
            if cap_rect.x0 < mid - 20 and cap_rect.x1 <= mid + 25:
                x_min, x_max = page_rect.x0 + 12, mid + 8
            elif cap_rect.x0 >= mid - 25:
                x_min, x_max = mid - 8, page_rect.x1 - 12
            else:
                x_min = max(page_rect.x0 + 12, cap_rect.x0 - 60)
                x_max = min(page_rect.x1 - 12, cap_rect.x1 + 60)
        else:
            x_min, x_max = page_rect.x0 + 14, page_rect.x1 - 14

    search_box = pymupdf.Rect(x_min, search_top, x_max, search_bottom)

    image_candidates: list[tuple[pymupdf.Rect, int | None]] = []
    drawing_candidates: list[pymupdf.Rect] = []

    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref")
        if xref and xref in ignored_xrefs:
            continue
        r = pymupdf.Rect(info["bbox"])
        if r.width < 35 or r.height < 35:
            continue
        if r.width * r.height > page_rect.width * page_rect.height * 0.55:
            continue  # skip full-page background / giant watermark image
        if r.intersects(search_box) and r.y1 <= cap_rect.y0 + 8:
            # Ensure the image belongs predominantly to this column
            cx = (r.x0 + r.x1) / 2
            if x_min - 10 <= cx <= x_max + 10:
                image_candidates.append((r, xref))

    for d in page.get_drawings():
        if _is_decorative_drawing(d, page_rect):
            continue
        r = pymupdf.Rect(d["rect"])
        if r.intersects(search_box) and r.y1 <= cap_rect.y0 + 4:
            cx = (r.x0 + r.x1) / 2
            if x_min - 8 <= cx <= x_max + 8:
                drawing_candidates.append(r)

    visual_rects = [r for r, _ in image_candidates] + drawing_candidates

    # Body paragraphs / Activity / Question blocks act as hard walls above AND beside the figure
    body_rects = [
        pymupdf.Rect(b[:4])
        for idx, b in enumerate(blocks)
        if idx != cap_idx
        and _is_body_paragraph_block(b[4], pymupdf.Rect(b[:4]))
        and not pymupdf.Rect(b[:4]).intersects(cap_rect)
    ]

    # Raise top_limit if a dense prose paragraph sits strictly above the caption in this column
    prose_ceiling = search_top
    if visual_rects:
        closest_vis_y1 = max(r.y1 for r in visual_rects)
        for br in body_rects:
            in_col = br.x1 > x_min + 12 and br.x0 < x_max - 12
            above_vis = br.y1 <= closest_vis_y1 - 8 and br.y0 >= search_top - 4
            # Only act as ceiling if it doesn't overlap vertically with the primary bottom visual
            if in_col and above_vis and br.height >= 28 and br.y1 < cap_rect.y0 - 45:
                prose_ceiling = max(prose_ceiling, br.y1 + 2)

    if visual_rects:
        # Filter out elements stranded above a dense prose paragraph ceiling
        filtered_vis = [r for r in visual_rects if r.y1 > prose_ceiling]
        if not filtered_vis:
            filtered_vis = visual_rects

        # Tightly cluster elements upward starting from the lowest visual directly above the caption
        filtered_vis.sort(key=lambda r: r.y1, reverse=True)
        union = pymupdf.Rect(filtered_vis[0])
        for r in filtered_vis[1:]:
            if r.y0 < prose_ceiling - 12:
                continue
            gap_y = union.y0 - r.y1
            gap_x = max(0.0, union.x0 - r.x1, r.x0 - union.x1)
            if (gap_y <= 26 and gap_x <= 36) or r.intersects(union):
                union |= r

        # Expand to include short callout labels (including dotted-leader labels and rotated side labels)
        label_zone = pymupdf.Rect(
            max(x_min, union.x0 - 95),
            max(prose_ceiling - 4, union.y0 - 24),
            min(x_max, union.x1 + 125),
            cap_rect.y0 - 1,
        )
        label_rects: list[pymupdf.Rect] = []
        for idx, b in enumerate(blocks):
            if idx == cap_idx:
                continue
            br = pymupdf.Rect(b[:4])
            if br.intersects(cap_rect):
                continue
            if _is_short_label_block(b[4], br) and br.intersects(label_zone):
                if br.x0 >= x_min - 6 and br.x1 <= x_max + 6:
                    label_rects.append(br)
                    union |= br

        standalone_xref = None
        if (
            len(image_candidates) == 1
            and not drawing_candidates
            and not label_rects
            and image_candidates[0][1]
        ):
            standalone_xref = image_candidates[0][1]

        # Generous padding around diagram + labels, strictly clamped inside column & above caption
        crop_x0 = max(x_min, union.x0 - 12)
        crop_x1 = min(x_max, union.x1 + 12)
        crop_y0 = max(page_rect.y0 + 14, prose_ceiling - 2, union.y0 - 12)
        crop_y1 = cap_rect.y0 - 3

        # Clamp horizontally against any dense body paragraph overlapping the diagram's vertical band
        for br in body_rects:
            overlaps_y = br.y1 > union.y0 + 10 and br.y0 < union.y1 - 10
            if not overlaps_y:
                continue
            if br.x0 >= union.x1 - 4 and br.x0 < crop_x1:
                crop_x1 = max(union.x1 + 2, br.x0 - 5)
            elif br.x1 <= union.x0 + 4 and br.x1 > crop_x0:
                crop_x0 = min(union.x0 - 2, br.x1 + 5)

        crop = pymupdf.Rect(crop_x0, crop_y0, crop_x1, crop_y1)
        crop &= page_rect
        if crop.width < 60 or crop.height < 50:
            return None, None
        return crop, standalone_xref

    # Do NOT return a blind empty-region fallback crop when no visual elements exist above caption
    return None, None


def extract_figures(pdf_path: str, out_dir: str, topic_id: str, dpi: int = 250) -> list[dict]:
    """Extract labeled figures ('Figure X.Y ...' / 'Fig. X.Y: ...') as PNGs with metadata.

    Uses line/font-aware caption detection, watermark & margin-bar filtering, strict column
    clamping, tight upward clustering, native embedded raster extraction when standalone,
    and 250 DPI fallback rendering (excluding the printed caption).
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return []

    os.makedirs(out_dir, exist_ok=True)
    figures: dict[str, dict] = {}

    with doc:
        ignored_xrefs = _repeated_image_xrefs(doc, min_pages=3)

        for page_num, page in enumerate(doc, start=1):
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            captions = _extract_caption_candidates(page)
            if not captions:
                continue

            mid = page.rect.x0 + page.rect.width / 2
            last_cap_bottom: dict[str, float] = {"left": page.rect.y0 + 16, "right": page.rect.y0 + 16}

            for cap in captions:
                fig_num = cap["fig_num"]
                prev_fig = figures.get(fig_num)
                if prev_fig is not None and cap.get("quality", 0) <= prev_fig.get("_quality", 0):
                    continue

                cap_rect = cap["rect"]
                # Detect full-width figures via EITHER a wide caption OR a wide diagram right above it
                cap_spans_mid = cap_rect.width >= page.rect.width * 0.56 or (
                    cap_rect.x0 < mid - 25 and cap_rect.x1 > mid + 25
                )
                vis_spans_mid = False
                if not cap_spans_mid:
                    check_top = max(last_cap_bottom["left"], last_cap_bottom["right"], cap_rect.y0 - 260)
                    for d in page.get_drawings():
                        if _is_decorative_drawing(d, page.rect):
                            continue
                        dr = pymupdf.Rect(d["rect"])
                        if dr.y1 <= cap_rect.y0 + 4 and dr.y0 >= check_top and dr.x0 < mid - 30 and dr.x1 > mid + 30:
                            vis_spans_mid = True
                            break
                    if not vis_spans_mid:
                        for info in page.get_image_info(xrefs=True):
                            xref = info.get("xref")
                            if xref and xref in ignored_xrefs:
                                continue
                            ir = pymupdf.Rect(info["bbox"])
                            if (
                                ir.width * ir.height <= page.rect.width * page.rect.height * 0.55
                                and ir.y1 <= cap_rect.y0 + 8
                                and ir.y0 >= check_top
                                and ir.x0 < mid - 30
                                and ir.x1 > mid + 30
                            ):
                                vis_spans_mid = True
                                break
                is_full = cap_spans_mid or vis_spans_mid
                if is_full:
                    top_limit = max(last_cap_bottom["left"], last_cap_bottom["right"])
                    col_bounds = (page.rect.x0 + 14, page.rect.x1 - 14)
                else:
                    col = "left" if cap_rect.x0 < mid - 20 else "right"
                    top_limit = last_cap_bottom[col]
                    col_bounds = (page.rect.x0 + 12, mid + 2) if col == "left" else (mid - 2, page.rect.x1 - 12)

                crop, standalone_xref = _find_figure_crop(
                    page,
                    blocks,
                    -1,
                    cap_rect,
                    top_limit=top_limit,
                    ignored_xrefs=ignored_xrefs,
                    col_bounds=col_bounds,
                )
                if crop is None:
                    continue

                slug = fig_num.replace(".", "_")
                filename = f"fig_{slug}.png"
                out_path = os.path.join(out_dir, filename)
                saved = False

                if standalone_xref:
                    try:
                        img_info = doc.extract_image(standalone_xref)
                        if img_info and img_info.get("width", 0) >= 120 and img_info.get("height", 0) >= 90:
                            pix = pymupdf.Pixmap(img_info["image"])
                            if pix.n - pix.alpha > 3:
                                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                            pix.save(out_path)
                            saved = True
                    except Exception:
                        saved = False

                if not saved:
                    try:
                        pix = page.get_pixmap(clip=crop, dpi=dpi, alpha=False)
                        if pix.width < 120 or pix.height < 90:
                            continue
                        pix.save(out_path)
                        saved = True
                    except Exception:
                        continue

                if is_full:
                    last_cap_bottom["left"] = cap_rect.y1 + 8
                    last_cap_bottom["right"] = cap_rect.y1 + 8
                else:
                    col = "left" if cap_rect.x0 < mid - 20 else "right"
                    last_cap_bottom[col] = cap_rect.y1 + 8

                kws = _keywords_from_caption(fig_num, cap["title"])
                nearby = _nearby_chapter_text(blocks, cap_rect, fig_num=fig_num, keywords=kws)
                desc = f"{cap['title']} (page {page_num})."
                if nearby:
                    desc = f"{desc} {nearby}"

                # Capture short visible labels lying inside the finalized crop box for richer metadata
                vis_labels: list[str] = []
                for b in blocks:
                    br = pymupdf.Rect(b[:4])
                    if br.intersects(cap_rect):
                        continue
                    if br.intersects(crop) and _is_short_label_block(b[4], br):
                        lbl = re.sub(r"\s+", " ", b[4]).strip()
                        if lbl and lbl not in vis_labels:
                            vis_labels.append(lbl)

                figures[fig_num] = {
                    "id": f"fig_{slug}",
                    "filename": filename,
                    "title": cap["title"],
                    "caption": cap["caption"],
                    "page": page_num,
                    "labels": vis_labels[:15],
                    "keywords": kws,
                    "description": desc,
                    "nearby_text": nearby,
                    "url": f"/topic-images/{topic_id}/{filename}",
                    "_quality": cap.get("quality", 0),
                }

    def _fig_key(fig_id: str) -> tuple[int, ...]:
        parts = re.findall(r"\d+", fig_id)
        return tuple(int(p) for p in parts) if parts else (0,)

    cleaned_figs = []
    for it in sorted(figures.values(), key=lambda x: _fig_key(x["id"])):
        it.pop("_quality", None)
        cleaned_figs.append(it)
    return cleaned_figs
