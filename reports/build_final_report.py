"""Build the final report: python reports/build_final_report.py.

Only ReportLab is required. Source: reports/final_report.md. Diagrams are
native PDF vectors, not external executables or raster screenshots.
"""

from html import escape
from pathlib import Path
import re

import reportlab
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/final_report.md"
OUTPUT = ROOT / "F26-04_final_report.pdf"
INK = colors.HexColor("#183C38")
GREEN = colors.HexColor("#236452")
LIGHT = colors.HexColor("#F0F5F3")
WIDTH = A4[0] - 88

# Bundled fonts make the build independent of OS font installations.
font_dir = Path(reportlab.__file__).parent / "fonts"
for name, file in (("Vera", "Vera.ttf"), ("Vera-Bold", "VeraBd.ttf"), ("Vera-Italic", "VeraIt.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="Vera-Bold", italic="Vera-Italic", boldItalic="Vera-Bold")
base = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle("final-title", fontName="Vera-Bold", fontSize=26, leading=33, textColor=INK, spaceAfter=18),
    "h2": ParagraphStyle("final-h2", fontName="Vera-Bold", fontSize=17, leading=23, textColor=GREEN, spaceAfter=13, keepWithNext=True),
    "h3": ParagraphStyle("final-h3", fontName="Vera-Bold", fontSize=11, leading=15, textColor=INK, spaceBefore=9, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("final-body", parent=base["BodyText"], fontName="Vera", fontSize=9.5, leading=12.5, spaceAfter=6),
    "cell": ParagraphStyle("final-cell", fontName="Vera", fontSize=8.5, leading=12),
    "head": ParagraphStyle("final-head", fontName="Vera-Bold", fontSize=8.5, leading=12, textColor=colors.white),
    "code": ParagraphStyle("final-code", fontName="Courier", fontSize=8, leading=10, backColor=LIGHT, borderPadding=8, spaceBefore=5, spaceAfter=9),
    "caption": ParagraphStyle("final-caption", fontName="Vera-Italic", fontSize=8.5, leading=12, textColor=INK, spaceAfter=12),
}


def inline(text):
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)


def table(lines):
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Inconsistent table columns")
    weights = [max(9, min(36, max(len(r[i]) for r in rows))) for i in range(len(rows[0]))]
    widths = [WIDTH / 3, WIDTH * 2 / 3] if len(weights) == 2 else [WIDTH * w / sum(weights) for w in weights]
    data = [[Paragraph(inline(c), STYLES["head" if n == 0 else "cell"]) for c in r] for n, r in enumerate(rows)]
    result = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), .5, GREEN),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def diagram(kind):
    d = Drawing(WIDTH, 260 if kind == "architecture" else 300)

    def box(x, y, w, h, lines):
        d.add(Rect(x, y, w, h, rx=6, ry=6, fillColor=LIGHT, strokeColor=GREEN, strokeWidth=.8))
        for i, text in enumerate(lines):
            d.add(String(x + w / 2, y + h / 2 + (len(lines) - 1) * 7 - i * 14 - 3,
                         text, fontName="Vera-Bold" if i == 0 else "Vera", fontSize=9, textAnchor="middle", fillColor=INK))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREEN, strokeWidth=1.2))
        if y2 < y1:
            points = [x2, y2, x2 - 4, y2 + 7, x2 + 4, y2 + 7]
        elif y2 > y1:
            points = [x2, y2, x2 - 4, y2 - 7, x2 + 4, y2 - 7]
        else:
            sign = 1 if x2 > x1 else -1
            points = [x2, y2, x2 - 7 * sign, y2 - 4, x2 - 7 * sign, y2 + 4]
        d.add(Polygon(points, fillColor=GREEN, strokeColor=GREEN))

    if kind == "architecture":
        box(0, 190, 210, 60, ["Browser", "HTML / CSS / JavaScript", "claim, scope, evidence, JSON export"])
        box(287, 190, 220, 60, ["Flask on 127.0.0.1", "status / verify / retry", "background load; one inference lock"])
        arrow(210, 220, 287, 220)
        arrow(397, 190, 397, 150)
        box(287, 85, 220, 65, ["ClaimVerifier", "hybrid BM25 + pair-feature LR", "top two sentences; threshold 0.76"])
        box(0, 85, 210, 65, ["Verified data on disk", "SciFact original sentence IDs", "supplied train CSVs only"])
        arrow(210, 117, 287, 117)
        box(0, 0, 507, 50, ["Separate research workflow", "notebook -> Phase 3/4/5 scripts -> results CSV/JSON and figures"])
        caption = "Figure 1. Implemented local architecture. Data feeds indexing and startup training; research evaluation is separate from interactive requests. No external model service."
    else:
        box(0, 235, 507, 50, ["One English claim + optional SciFact document ID", "Validate input; reject malformed, unavailable or busy requests"])
        arrow(253, 235, 253, 210)
        box(0, 155, 507, 55, ["Score all sentences using hybrid BM25", "optionally filter document; retain positive scores; stable top five"])
        arrow(130, 155, 130, 125)
        arrow(386, 155, 386, 125)
        box(0, 65, 240, 60, ["No positive candidates", "NO_EVIDENCE / no_matches", "no classifier; scores null"])
        box(267, 65, 240, 60, ["Join first two candidate sentences", "TF-IDF blocks + 8 numeric features", "LR probabilities -> strict rule"])
        arrow(120, 65, 120, 45)
        arrow(387, 65, 387, 45)
        box(0, 0, 507, 45, ["Tentative verdict or abstention + exact sources", "show used/context roles, uncalibrated scores and provenance; export JSON"])
        caption = "Figure 2. End-to-end request workflow. Below-threshold results abstain even when SUPPORT or CONTRADICT is the largest single class score."
    return KeepTogether([d, Spacer(1, 7), Paragraph(caption, STYLES["caption"])])


def build():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    story, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line == "<!-- page -->":
            story.append(PageBreak())
        elif line.startswith("::: "):
            kind = line[4:]
            if kind not in ("architecture", "workflow"):
                raise ValueError(f"Unknown diagram: {kind}")
            story.append(diagram(kind))
        elif line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                if pdfmetrics.stringWidth(lines[i], "Courier", 8) > WIDTH - 16:
                    raise ValueError(f"Code line too wide at source line {i + 1}")
                code.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(code), STYLES["code"]))
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            story += [table(block), Spacer(1, 10)]
            continue
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            story.append(Paragraph(inline(line.lstrip("#").strip()), STYLES[{1: "title", 2: "h2", 3: "h3"}[level]]))
        else:
            block = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "```", "<!--", ":::")):
                block.append(lines[i])
                i += 1
            story.append(Paragraph(inline(" ".join(block)), STYLES["body"]))
            continue
        i += 1

    def footer(canvas, doc):
        canvas.setStrokeColor(GREEN)
        canvas.line(44, 39, A4[0] - 44, 39)
        canvas.setFont("Vera", 8)
        canvas.setFillColor(INK)
        canvas.drawString(44, 25, "CitationGuard | F26-04 | Final technical report")
        canvas.drawRightString(A4[0] - 44, 25, str(doc.page))

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=40, bottomMargin=53, title="CitationGuard: Final Technical Report",
                            author="Team F26-04", pageCompression=1, invariant=1)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    build()
