"""Stamp a copyright footer in the bottom-left corner of every page of every
PDF in the source lectures folder.

Design notes:
  * Reads from ``../Lectures`` and writes to this script's own folder, so the
    originals are never modified and the script is re-runnable.
  * The footer is drawn as a one-page overlay that is merged *on top* of each
    page, so existing slide content and in-class annotations are preserved.
  * It sits on a 90%-opaque white plate so it stays legible where the slide's
    bottom-left corner already has art (the mascot appears on ~20% of slides).
  * Pages here are 1920x1080 *points* (Keynote 16:9 export), so the font size
    below is chosen for that scale — 18pt is roughly body-text proportion there.
  * Uses pikepdf (qpdf bindings) rather than pypdf: it preserves the original
    object/shared-image structure, so stamped files stay near original size
    instead of ballooning ~50%.

Run with:  uv run python stamp_footer.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pikepdf
from reportlab.pdfgen import canvas

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SOURCE_DIR = Path(__file__).resolve().parent.parent / "Lectures"
OUTPUT_DIR = Path(__file__).resolve().parent

FOOTER_TEXT = (
    "Cyrus Neary  \u00b7  UBC  \u00b7  "
    "EECE 576N: From Markov Decision Processes to Deep Reinforcement Learning"
    "  \u00b7  Fall 2026"
)
FONT_NAME = "Helvetica"
FONT_SIZE = 18
# Distance of the text baseline from the bottom-left corner, in points.
MARGIN_X = 30
MARGIN_Y = 22
# Muted grey so the footer is present but unobtrusive (0 = black, 1 = white).
GREY = 0.35

# Semi-transparent white plate behind the text, so the footer stays legible on
# slides whose bottom-left corner already has content (e.g. the course mascot).
PLATE_OPACITY = 0.90  # 0 = transparent, 1 = opaque
PLATE_PADDING = 7     # points of white margin around the text
PLATE_RADIUS = 5      # corner rounding

AUTHOR = "Cyrus Neary"
# ---------------------------------------------------------------------------


def make_overlay(width: float, height: float):
    """Return a one-page overlay PDF (as a BytesIO) with the footer text on a
    semi-transparent white plate."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))

    text_width = c.stringWidth(FOOTER_TEXT, FONT_NAME, FONT_SIZE)
    plate_x = MARGIN_X - PLATE_PADDING
    plate_y = MARGIN_Y - PLATE_PADDING
    plate_w = text_width + 2 * PLATE_PADDING
    plate_h = FONT_SIZE + 2 * PLATE_PADDING

    c.saveState()
    c.setFillColorRGB(1, 1, 1)
    c.setFillAlpha(PLATE_OPACITY)
    c.roundRect(plate_x, plate_y, plate_w, plate_h, PLATE_RADIUS, stroke=0, fill=1)
    c.restoreState()

    c.setFillColorRGB(GREY, GREY, GREY)
    c.setFont(FONT_NAME, FONT_SIZE)
    c.drawString(MARGIN_X, MARGIN_Y, FOOTER_TEXT)

    c.showPage()
    c.save()
    buf.seek(0)
    return buf


def stamp(src: Path, dst: Path) -> int:
    pdf = pikepdf.open(src)
    for page in pdf.pages:
        box = page.MediaBox
        width = float(box[2]) - float(box[0])
        height = float(box[3]) - float(box[1])
        with pikepdf.open(make_overlay(width, height)) as overlay:
            page.add_overlay(overlay.pages[0])

    with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
        meta["dc:creator"] = [AUTHOR]
        meta["dc:title"] = src.stem

    dst.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(dst, linearize=False)
    return len(pdf.pages)


def main() -> None:
    pdfs = sorted(SOURCE_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {SOURCE_DIR}")
    for src in pdfs:
        dst = OUTPUT_DIR / src.name
        n = stamp(src, dst)
        print(f"{src.name}: {n} pages  ->  {dst.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
