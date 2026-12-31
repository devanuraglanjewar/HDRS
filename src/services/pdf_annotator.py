import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

UPLOADED_PDF_DIR = os.path.join("data", "uploaded_pdfs")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "that", "this", "these", "those", "it", "its", "their",
    "they", "we", "you", "your", "our", "has", "have", "had", "do", "does",
    "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "not", "no", "also", "very", "more", "most", "such", "into", "about",
    "paper", "document", "study", "source", "text", "answer", "question",
    "author", "authors", "title", "name", "names", "according", "based",
    "states", "mentions", "shows", "says", "explain", "explains", "detail",
    "could", "verified", "provided",
}


def _safe_filename(source_name: str) -> str:
    base = os.path.basename((source_name or "").strip())
    return base.replace("/", "_").replace("\\", "_")


def save_uploaded_pdf(temp_path: str, source_name: str) -> str:
    """Persist an uploaded PDF so it can be viewed and annotated later."""
    os.makedirs(UPLOADED_PDF_DIR, exist_ok=True)
    dest = os.path.join(UPLOADED_PDF_DIR, _safe_filename(source_name))
    with open(temp_path, "rb") as src, open(dest, "wb") as dst:
        dst.write(src.read())
    return dest


def get_pdf_path(source_name: str) -> Optional[str]:
    if not source_name or not source_name.lower().endswith(".pdf"):
        return None
    candidate = os.path.join(UPLOADED_PDF_DIR, _safe_filename(source_name))
    return candidate if os.path.exists(candidate) else None


def delete_saved_pdf(source_name: str) -> None:
    path = get_pdf_path(source_name)
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except Exception as err:
            logger.warning("Failed to delete saved PDF %s: %s", path, err)


def clear_saved_pdfs() -> None:
    if not os.path.exists(UPLOADED_PDF_DIR):
        return
    for name in os.listdir(UPLOADED_PDF_DIR):
        p = os.path.join(UPLOADED_PDF_DIR, name)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _content_tokens(text: str) -> List[str]:
    return [
        t for t in re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
        if len(t) >= 2 and t not in _STOPWORDS
    ]


def _get_page_lines(page: fitz.Page) -> List[Tuple[str, fitz.Rect]]:
    """Extract clean text lines along with their exact bounding rectangles."""
    lines_out: List[Tuple[str, fitz.Rect]] = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(s.get("text", "") for s in spans).strip()
            line_text = re.sub(r"\s+", " ", line_text)
            if not line_text:
                continue
            bbox = fitz.Rect(line.get("bbox"))
            if bbox.is_empty or bbox.is_infinite:
                continue
            lines_out.append((line_text, bbox))
    return lines_out


def _add_clean_yellow_highlight(page: fitz.Page, rect: fitz.Rect) -> None:
    """Apply a crisp, continuous yellow highlight across the exact line rectangle."""
    annot = page.add_highlight_annot(rect)
    annot.set_colors(stroke=(1.0, 0.92, 0.15))
    annot.set_opacity(0.45)
    annot.update()


def _highlight_best_matching_lines(page: fitz.Page, query_text: str, max_lines: int = 4) -> bool:
    """Find and highlight ONLY the specific line(s) that match `query_text` start-to-end."""
    target_tokens = set(_content_tokens(query_text))
    if not target_tokens:
        return False

    page_lines = _get_page_lines(page)
    if not page_lines:
        return False

    scored: List[Tuple[float, int, str, fitz.Rect]] = []
    for idx, (line_text, rect) in enumerate(page_lines):
        line_tokens = set(_content_tokens(line_text))
        if not line_tokens:
            continue
        hits = target_tokens.intersection(line_tokens)
        if not hits:
            continue
        # Score favors high coverage of the answer's distinctive tokens, plus density
        coverage = len(hits) / len(target_tokens)
        density = len(hits) / max(1, len(line_tokens))
        score = 0.72 * coverage + 0.28 * density
        scored.append((score, idx, line_text, rect))

    if not scored:
        return False

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = scored[0][0]

    # Select ONLY the top-matching line(s) whose score is close to the best match
    # (prevents spraying highlights over the entire title/abstract).
    min_keep = max(0.32, best_score * 0.65)
    chosen = [item for item in scored if item[0] >= min_keep][:max_lines]

    # If the top line alone covers >= 75% of all distinctive answer tokens, keep ONLY that exact line!
    top_line_hits = len(target_tokens.intersection(set(_content_tokens(scored[0][2]))))
    if top_line_hits / len(target_tokens) >= 0.75:
        chosen = [scored[0]]

    # Highlight each chosen line continuously from start to end
    highlighted_any = False
    covered_tokens = set()
    for _, _, line_text, rect in chosen:
        line_tokens = set(_content_tokens(line_text))
        new_hits = target_tokens.intersection(line_tokens) - covered_tokens
        if not new_hits and highlighted_any:
            continue
        _add_clean_yellow_highlight(page, rect)
        covered_tokens.update(new_hits)
        highlighted_any = True

    return highlighted_any


def annotate_pdf_bytes(
    pdf_path: str,
    highlights: List[Dict[str, Any]],
    answer_text: str = "",
) -> bytes:
    """Return PDF bytes with clean, specific start-to-end yellow highlights.

    When `answer_text` is provided, highlights ONLY the exact line(s) on the target
    page(s) that directly support the answer instead of the entire 1,500-char chunk.
    """
    doc = fitz.open(pdf_path)
    try:
        clean_answer = (answer_text or "").strip()

        # Determine unique target pages ordered by relevance (skip ultra-weak matches < 0.15)
        target_page_indices: List[int] = []
        filtered_items = []
        for item in highlights or []:
            score = item.get("score")
            if isinstance(score, (int, float)) and score < 0.15 and len(highlights) > 1:
                continue
            filtered_items.append(item)
        if not filtered_items:
            filtered_items = highlights or []

        for item in filtered_items:
            pnum = item.get("page_number")
            if isinstance(pnum, int) and 1 <= pnum <= len(doc):
                pidx = pnum - 1
                if pidx not in target_page_indices:
                    target_page_indices.append(pidx)

        if not target_page_indices and filtered_items:
            target_page_indices = list(range(len(doc)))

        if clean_answer:
            # Exact answer-targeted highlighting on the matched page(s)
            highlighted = False
            for pidx in target_page_indices:
                if _highlight_best_matching_lines(doc[pidx], clean_answer, max_lines=4):
                    highlighted = True
                    # Once we find a strong match on the top page, stop unless multiple pages were explicitly passed
                    if len(filtered_items) == 1:
                        break
            # Fallback: try searching exact answer phrase across all pages if page metadata missed
            if not highlighted:
                for page in doc:
                    if _highlight_best_matching_lines(page, clean_answer, max_lines=3):
                        break
        else:
            # Direct chunk/sentence highlight fallback (used when no answer_text is supplied)
            for item in filtered_items:
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                pnum = item.get("page_number")
                pages_to_scan = [doc[pnum - 1]] if (isinstance(pnum, int) and 1 <= pnum <= len(doc)) else list(doc)
                for page in pages_to_scan:
                    # 1. Try exact contiguous match first
                    normalized = re.sub(r"\s+", " ", text).strip()
                    quads = page.search_for(normalized[:180], quads=True)
                    if quads:
                        annot = page.add_highlight_annot(quads)
                        annot.set_colors(stroke=(1.0, 0.92, 0.15))
                        annot.set_opacity(0.45)
                        annot.update()
                        break
                    # 2. Otherwise highlight best matching line(s)
                    if _highlight_best_matching_lines(page, normalized, max_lines=4):
                        break

        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def get_pdf_info(pdf_path: str) -> Dict[str, Any]:
    """Return page count and dimensions for the custom PDF viewer."""
    doc = fitz.open(pdf_path)
    try:
        pages = []
        for idx, page in enumerate(doc, start=1):
            r = page.rect
            pages.append({
                "page_number": idx,
                "width": round(float(r.width), 2),
                "height": round(float(r.height), 2),
            })
        return {"page_count": len(doc), "pages": pages}
    finally:
        doc.close()


def render_pdf_page_png(pdf_path: str, page_number: int, zoom: float = 2.0) -> bytes:
    """Render a single PDF page to crisp PNG bytes in memory (no disk writes)."""
    doc = fitz.open(pdf_path)
    try:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(f"Page number {page_number} out of range (1..{len(doc)}).")
        page = doc[page_number - 1]
        safe_zoom = max(0.75, min(3.0, float(zoom)))
        mat = fitz.Matrix(safe_zoom, safe_zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def _select_matching_line_rects(page: fitz.Page, query_text: str, max_lines: int = 4) -> List[fitz.Rect]:
    """Return exact start-to-end bounding rects of only the line(s) matching `query_text`."""
    target_tokens = set(_content_tokens(query_text))
    if not target_tokens:
        return []
    page_lines = _get_page_lines(page)
    if not page_lines:
        return []

    scored: List[Tuple[float, int, str, fitz.Rect]] = []
    for idx, (line_text, rect) in enumerate(page_lines):
        line_tokens = set(_content_tokens(line_text))
        if not line_tokens:
            continue
        hits = target_tokens.intersection(line_tokens)
        if not hits:
            continue
        coverage = len(hits) / len(target_tokens)
        density = len(hits) / max(1, len(line_tokens))
        score = 0.72 * coverage + 0.28 * density
        scored.append((score, idx, line_text, rect))

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = scored[0][0]
    min_keep = max(0.32, best_score * 0.65)
    chosen = [item for item in scored if item[0] >= min_keep][:max_lines]

    top_line_hits = len(target_tokens.intersection(set(_content_tokens(scored[0][2]))))
    if top_line_hits / len(target_tokens) >= 0.75:
        chosen = [scored[0]]

    rects: List[fitz.Rect] = []
    covered_tokens = set()
    for _, _, line_text, rect in chosen:
        line_tokens = set(_content_tokens(line_text))
        new_hits = target_tokens.intersection(line_tokens) - covered_tokens
        if not new_hits and rects:
            continue
        rects.append(rect)
        covered_tokens.update(new_hits)
    return rects


def find_highlight_rects(
    pdf_path: str,
    highlights: List[Dict[str, Any]],
    answer_text: str = "",
) -> Dict[str, Any]:
    """Return normalized (0..100%) yellow highlight rectangles per page."""
    doc = fitz.open(pdf_path)
    try:
        clean_answer = (answer_text or "").strip()
        filtered_items = []
        for item in highlights or []:
            score = item.get("score")
            if isinstance(score, (int, float)) and score < 0.15 and len(highlights) > 1:
                continue
            filtered_items.append(item)
        if not filtered_items:
            filtered_items = highlights or []

        target_page_indices: List[int] = []
        for item in filtered_items:
            pnum = item.get("page_number")
            if isinstance(pnum, int) and 1 <= pnum <= len(doc):
                pidx = pnum - 1
                if pidx not in target_page_indices:
                    target_page_indices.append(pidx)
        if not target_page_indices and filtered_items:
            target_page_indices = list(range(len(doc)))

        results: Dict[int, List[Dict[str, float]]] = {}

        def _norm(page: fitz.Page, r: fitz.Rect) -> Dict[str, float]:
            pr = page.rect
            pw = max(1.0, float(pr.width))
            ph = max(1.0, float(pr.height))
            return {
                "x": round(max(0.0, (r.x0 - pr.x0) / pw * 100.0), 3),
                "y": round(max(0.0, (r.y0 - pr.y0) / ph * 100.0), 3),
                "w": round(max(0.0, r.width / pw * 100.0), 3),
                "h": round(max(0.0, r.height / ph * 100.0), 3),
            }

        if clean_answer:
            for pidx in target_page_indices:
                rects = _select_matching_line_rects(doc[pidx], clean_answer, max_lines=4)
                if rects:
                    results[pidx + 1] = [_norm(doc[pidx], r) for r in rects]
                    if len(filtered_items) == 1:
                        break
            if not results:
                for pidx in range(len(doc)):
                    rects = _select_matching_line_rects(doc[pidx], clean_answer, max_lines=3)
                    if rects:
                        results[pidx + 1] = [_norm(doc[pidx], r) for r in rects]
                        break
        else:
            for item in filtered_items:
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                pnum = item.get("page_number")
                scan = [pnum - 1] if (isinstance(pnum, int) and 1 <= pnum <= len(doc)) else list(range(len(doc)))
                for pidx in scan:
                    rects = _select_matching_line_rects(doc[pidx], text, max_lines=4)
                    if rects:
                        results.setdefault(pidx + 1, []).extend([_norm(doc[pidx], r) for r in rects])
                        break

        first_page = min(results.keys()) if results else None
        return {
            "page_count": len(doc),
            "first_page": first_page,
            "highlights": [
                {"page_number": pnum, "rects": rlist}
                for pnum, rlist in sorted(results.items())
            ],
        }
    finally:
        doc.close()
