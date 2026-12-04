"""Static report exports: standalone HTML and DOCX.

The report page renders live map iframes; exports only use each block's saved
snapshot, so the downloaded document is reproducible and script-free.
"""

from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path

from markdown_it import MarkdownIt

from ..contracts.errors import ToolInputError

_MD = MarkdownIt("commonmark", {"html": False, "linkify": False})
try:
    _MD.enable("table")
except Exception:  # noqa: BLE001 - commonmark build without the table rule
    pass

CSS_PATH = Path(__file__).resolve().parent.parent / "web" / "css" / "report-doc.css"


def _escape(value) -> str:
    return (
        str(value if value is not None else "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _asset(root: Path, rel: str | None) -> Path | None:
    if not rel or str(rel).startswith(("http://", "https://", "data:")):
        return None
    path = (root / str(rel)).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _image(root: Path, rel: str | None, alt: str = "") -> str:
    if not rel:
        return ""
    if str(rel).startswith(("http://", "https://", "data:")):
        return f'<img src="{_escape(rel)}" alt="{_escape(alt)}">'
    path = _asset(root, rel)
    if path is None:
        return f'<p class="missing">Missing image: {_escape(rel)}</p>'
    media = mimetypes.guess_type(path.name)[0] or "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:{media};base64,{payload}" alt="{_escape(alt)}">'


def _figure(root: Path, item: dict) -> str:
    label = item.get("label") or item.get("title") or ""
    caption = item.get("caption") or ""
    image = _image(root, item.get("snapshot") or item.get("src"), caption or label)
    return (
        f'<figure class="figure">{image}'
        + (f"<figcaption><strong>{_escape(label)}</strong>" if label else "<figcaption>")
        + (f"<span>{_escape(caption)}</span>" if caption else "")
        + "</figcaption></figure>"
    )


def _block(root: Path, block: dict) -> str:
    kind = block.get("type")
    if kind == "markdown":
        return f'<div class="md">{_MD.render(str(block.get("text") or ""))}</div>'
    if kind == "kpis":
        items = block.get("items") or []
        cards = "".join(
            '<div class="kpi"><span class="kpi-value">{}{}</span>'
            '<span class="kpi-label">{}</span>{}</div>'.format(
                _escape(item.get("value")),
                _escape(item.get("unit")),
                _escape(item.get("label")),
                f'<span class="kpi-note">{_escape(item.get("note"))}</span>'
                if item.get("note")
                else "",
            )
            for item in items
        )
        return f'<div class="kpi-grid">{cards}</div>'
    if kind == "table":
        columns = block.get("columns") or []
        rows = block.get("rows") or []
        head = "".join(f"<th>{_escape(column)}</th>" for column in columns)
        body = "".join(
            "<tr>" + "".join(f"<td>{_escape(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        title = block.get("title") or ""
        caption = block.get("caption") or ""
        return (
            '<div class="table-block">'
            + (f"<h4>{_escape(title)}</h4>" if title else "")
            + f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
            + (f'<p class="source">{_escape(caption)}</p>' if caption else "")
            + (
                f'<p class="source">{_escape(block.get("source"))}</p>'
                if block.get("source")
                else ""
            )
            + "</div>"
        )
    if kind == "callout":
        return (
            f'<div class="callout callout-{_escape(block.get("tone") or "info")}">'
            f'<strong>{_escape(block.get("title"))}</strong>'
            f'<p>{_escape(block.get("text"))}</p></div>'
        )
    if kind == "image":
        return _figure(root, block)
    if kind == "map":
        return _figure(
            root,
            {
                "snapshot": block.get("snapshot"),
                "title": block.get("title"),
                "caption": block.get("caption"),
            },
        )
    if kind == "comparison":
        return (
            '<div class="compare">'
            + _figure(root, block.get("left") or {})
            + _figure(root, block.get("right") or {})
            + "</div>"
            + (
                f'<p class="source">{_escape(block.get("caption"))}</p>'
                if block.get("caption")
                else ""
            )
        )
    if kind == "divider":
        return '<hr class="divider">'
    return ""


def _snapshot_current(report: dict, item: dict) -> bool:
    maps = {artifact.get("id"): artifact for artifact in report.get("maps") or []}
    artifact = maps.get(item.get("map_id"))
    if artifact is None:
        return False
    revision = int(artifact.get("revision") or 0)
    return bool(item.get("snapshot")) and int(item.get("snapshot_revision") or 0) >= revision


def missing_snapshots(report: dict) -> list[str]:
    """Return map blocks whose static preview is missing or stale."""
    missing = []
    for section in report.get("sections") or []:
        for block in section.get("blocks") or []:
            if block.get("type") == "map":
                if not _snapshot_current(report, block):
                    missing.append(block.get("id") or "map")
            elif block.get("type") == "comparison":
                for side in ("left", "right"):
                    item = block.get(side) or {}
                    if item.get("map_id") and not _snapshot_current(report, item):
                        missing.append(f"{block.get('id') or 'comparison'}:{side}")
    return missing


def _block_html(root: Path, block: dict) -> str:
    body = _block(root, block)
    if not body:
        return ""
    span = block.get("span") or "full"
    if span not in {"full", "half", "third"}:
        span = "full"
    kind = _escape(block.get("type") or "unknown")
    return (
        f'<div class="report-block span-{span} type-{kind}">'
        f'<div class="report-block-body">{body}</div></div>'
    )


def render_html(report: dict, workspace_root: Path, *, print_mode: bool = False) -> str:
    """Return a standalone, script-free HTML document."""
    css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    sections = []
    for index, section in enumerate(report.get("sections") or [], start=1):
        blocks = "".join(
            _block_html(workspace_root, block) for block in section.get("blocks") or []
        )
        description = (
            f'<p class="report-section-description">{_escape(section.get("description"))}</p>'
            if section.get("description")
            else ""
        )
        sections.append(
            f'<section class="report-section layout-{_escape(section.get("layout") or "single")}">'
            '<div class="report-section-head">'
            f'<span class="report-section-number">{index:02d}</span>'
            '<div class="report-section-copy">'
            f'<h2 class="report-section-title">{_escape(section.get("title"))}</h2>'
            f"{description}</div></div>"
            f'<div class="section-blocks">{blocks}</div></section>'
        )
    layout = report.get("layout") or {}
    doc_class = (
        "report-doc"
        f" layout-{_escape(layout.get('preset') or 'narrative')}"
        f" density-{_escape(layout.get('density') or 'comfortable')}"
        f" theme-{_escape(layout.get('theme') or 'professional')}"
    )
    meta = "".join(
        f"<span>{_escape(value)}</span>"
        for value in (
            report.get("status") or "draft",
            report.get("author") or "Spatial Intelligence",
            layout.get("preset") or "narrative",
        )
    )
    script = "<script>window.addEventListener('load',()=>window.print())</script>" if print_mode else ""
    title = _escape(report.get("title"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main class="{doc_class}">
<header class="report-cover"><p class="eyebrow">Spatial Intelligence report</p>
<h1>{title}</h1>
<p class="subtitle">{_escape(report.get("subtitle"))}</p>
<p class="abstract">{_escape(report.get("abstract"))}</p>
<div class="report-meta">{meta}</div></header>
{''.join(sections)}
<footer class="report-footer">{_escape(report.get("author"))} · {_escape(report.get("updated_at"))}</footer>
</main>{script}</body></html>"""


def _docx_inline(paragraph, text: str) -> None:
    import re

    for token in re.split(r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)", str(text or "")):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)


def _markdown_paragraphs(document, text: str) -> None:
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "* ")):
            _docx_inline(document.add_paragraph(style="List Bullet"), stripped[2:])
        elif stripped.startswith("#"):
            level = min(3, len(stripped) - len(stripped.lstrip("#")))
            _docx_inline(
                document.add_heading(level=level),
                stripped.lstrip("#").strip(),
            )
        else:
            _docx_inline(document.add_paragraph(), stripped)


def _shade_docx_cell(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def _docx_kpis(document, items: list[dict]) -> None:
    from docx.shared import Pt
    from math import ceil

    if not items:
        return
    rows = ceil(len(items) / 2)
    table = document.add_table(rows=rows, cols=2)
    table.autofit = True
    for index, item in enumerate(items):
        cell = table.rows[index // 2].cells[index % 2]
        cell.text = ""
        value = cell.paragraphs[0]
        run = value.add_run(f"{item.get('value', '')}{item.get('unit', '')}")
        run.bold = True
        run.font.size = Pt(15)
        label = cell.add_paragraph()
        label_run = label.add_run(str(item.get("label") or ""))
        label_run.bold = True
        label_run.font.size = Pt(8.5)
        if item.get("note"):
            note = cell.add_paragraph()
            note_run = note.add_run(str(item["note"]))
            note_run.font.size = Pt(7.5)
        _shade_docx_cell(cell, "F4F6FB")
    document.add_paragraph()


def _docx_image(document, path: Path, width_inches: float = 6.2) -> None:
    from PIL import Image
    from docx.shared import Inches

    with Image.open(path) as image:
        width, height = image.size
    width = width_inches
    if width / max(height, 1) > 1.2:
        width = min(width, 6.2)
    document.add_picture(str(path), width=Inches(width))


def render_docx(report: dict, workspace_root: Path) -> bytes:
    """Return a DOCX with headings, text, tables, and snapshot images."""
    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError as exc:  # pragma: no cover - dependency declared
        raise ToolInputError("DOCX export needs python-docx") from exc
    document = Document()
    document.add_heading(report.get("title") or "Report", level=0)
    if report.get("subtitle"):
        document.add_paragraph(report["subtitle"], style="Subtitle")
    if report.get("abstract"):
        document.add_paragraph(report["abstract"])
    for section in report.get("sections") or []:
        document.add_heading(section.get("title") or "Section", level=1)
        if section.get("description"):
            document.add_paragraph(section["description"])
        for block in section.get("blocks") or []:
            kind = block.get("type")
            if kind == "markdown":
                _markdown_paragraphs(document, block.get("text"))
            elif kind == "kpis":
                _docx_kpis(document, block.get("items") or [])
            elif kind == "table":
                columns = block.get("columns") or []
                rows = block.get("rows") or []
                if block.get("title"):
                    document.add_heading(str(block["title"]), level=3)
                table = document.add_table(rows=1, cols=max(1, len(columns)))
                table.style = "Table Grid"
                for index, column in enumerate(columns):
                    cell = table.rows[0].cells[index]
                    cell.text = str(column)
                    _shade_docx_cell(cell, "EEF0F4")
                for row in rows:
                    cells = table.add_row().cells
                    for index, cell in enumerate(row[: len(columns)]):
                        cells[index].text = str(cell)
                if block.get("caption"):
                    document.add_paragraph(str(block["caption"]), style="Caption")
                if block.get("source"):
                    document.add_paragraph(str(block["source"]), style="Caption")
            elif kind == "callout":
                table = document.add_table(rows=1, cols=1)
                cell = table.cell(0, 0)
                cell.text = ""
                title = cell.paragraphs[0]
                title.add_run(str(block.get("title") or "")).bold = True
                body = cell.add_paragraph()
                _docx_inline(body, str(block.get("text") or ""))
                _shade_docx_cell(cell, "F4F6FB")
            elif kind in {"image", "map"}:
                path = _asset(workspace_root, block.get("snapshot") or block.get("src"))
                if path is not None:
                    _docx_image(document, path)
                if block.get("caption"):
                    document.add_paragraph(str(block["caption"]), style="Caption")
            elif kind == "comparison":
                table = document.add_table(rows=2, cols=2)
                for index, item in enumerate((block.get("left") or {}, block.get("right") or {})):
                    cell = table.rows[0].cells[index]
                    path = _asset(workspace_root, item.get("snapshot") or item.get("src"))
                    if path is not None:
                        cell.paragraphs[0].add_run().add_picture(str(path), width=Pt(220))
                    table.rows[1].cells[index].text = str(item.get("label") or "")
            elif kind == "divider":
                document.add_paragraph("—" * 20)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_inline(value) -> str:
    import re
    from xml.sax.saxutils import escape

    text = escape(str(value if value is not None else ""))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)
    return text


def _pdf_markdown(story, text: str, styles) -> None:
    from reportlab.platypus import Paragraph, Spacer

    paragraph = []
    def flush():
        if paragraph:
            story.append(Paragraph(_pdf_inline(" ".join(paragraph)), styles["Body"]))
            story.append(Spacer(1, 5))
            paragraph.clear()

    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if line.startswith("#"):
            flush()
            level = min(3, len(line) - len(line.lstrip("#")))
            story.append(Paragraph(_pdf_inline(line.lstrip("#").strip()), styles[f"H{level}"]))
        elif line.startswith(("- ", "* ")):
            flush()
            story.append(Paragraph(_pdf_inline(line[2:]), styles["Body"], bulletText="•"))
        elif line.startswith(">"):
            flush()
            story.append(Paragraph(_pdf_inline(line[1:].strip()), styles["Quote"]))
        else:
            paragraph.append(line)
    flush()


def _pdf_image(path: Path, max_width: float = 470, max_height: float = 310):
    from PIL import Image as PILImage
    from reportlab.platypus import Image as PDFImage

    with PILImage.open(path) as image:
        width, height = image.size
    scale = min(max_width / width, max_height / height, 1.0)
    return PDFImage(str(path), width=width * scale, height=height * scale)


def _pdf_kpis(items: list[dict], styles, width: float):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle

    cards = []
    for item in items:
        value = _pdf_inline(f"{item.get('value', '')}{item.get('unit', '')}")
        card = [
            Paragraph(value, styles["KpiValue"]),
            Paragraph(_pdf_inline(item.get("label")), styles["KpiLabel"]),
        ]
        if item.get("note"):
            card.append(Paragraph(_pdf_inline(item.get("note")), styles["KpiNote"]))
        cards.append(card)
    per_row = 4
    rows = []
    for start in range(0, len(cards), per_row):
        chunk = cards[start : start + per_row]
        chunk += [[] for _ in range(per_row - len(chunk))]
        rows.append(chunk)
    table = Table(rows, colWidths=[width / per_row] * per_row)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f6fb")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde2ea")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e9f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def render_pdf(report: dict, workspace_root: Path) -> bytes:
    """Return a compact A4 PDF built from the same typed blocks as HTML/DOCX."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buffer = io.BytesIO()
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontSize=24, leading=28, spaceAfter=10
        ),
        "Subtitle": ParagraphStyle(
            "ReportSubtitle", parent=base["Normal"], fontSize=12, leading=16,
            textColor=colors.HexColor("#5c6677"), spaceAfter=10,
        ),
        "H1": ParagraphStyle(
            "ReportH1", parent=base["Heading1"], fontSize=16, leading=20, spaceBefore=4,
            spaceAfter=8, textColor=colors.HexColor("#172033"),
        ),
        "H2": ParagraphStyle(
            "ReportH2", parent=base["Heading2"], fontSize=12, leading=15, spaceBefore=4,
            spaceAfter=5, textColor=colors.HexColor("#172033"),
        ),
        "H3": ParagraphStyle(
            "ReportH3", parent=base["Heading3"], fontSize=10.5, leading=13,
            spaceAfter=4, textColor=colors.HexColor("#172033"),
        ),
        "Body": ParagraphStyle(
            "ReportBody", parent=base["BodyText"], fontSize=9.2, leading=12.5,
            spaceAfter=5,
        ),
        "Quote": ParagraphStyle(
            "ReportQuote", parent=base["BodyText"], fontSize=9, leading=12,
            leftIndent=12, textColor=colors.HexColor("#5c6677"),
        ),
        "Caption": ParagraphStyle(
            "ReportCaption", parent=base["BodyText"], fontSize=7.8, leading=10,
            textColor=colors.HexColor("#7a8494"), spaceBefore=2, spaceAfter=8,
        ),
        "KpiValue": ParagraphStyle(
            "ReportKpi", parent=base["Heading2"], fontSize=15, leading=18,
            textColor=colors.HexColor("#172033"),
        ),
        "KpiLabel": ParagraphStyle(
            "ReportKpiLabel", parent=base["Normal"], fontSize=8.4, leading=10,
            spaceBefore=2, textColor=colors.HexColor("#172033"),
        ),
        "KpiNote": ParagraphStyle(
            "ReportKpiNote", parent=base["Normal"], fontSize=7.2, leading=9,
            spaceBefore=2, textColor=colors.HexColor("#5c6677"),
        ),
    }

    title = report.get("title") or "Report"
    author = report.get("author") or "Spatial Intelligence"

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#8b94a4"))
        canvas.drawString(18 * mm, 12 * mm, title)
        canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=title,
        author=author,
    )
    story = [Paragraph(_pdf_inline(title), styles["Title"])]
    if report.get("subtitle"):
        story.append(Paragraph(_pdf_inline(report["subtitle"]), styles["Subtitle"]))
    if report.get("abstract"):
        story.append(Paragraph(_pdf_inline(report["abstract"]), styles["Body"]))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#172033"), thickness=1))
    story.append(Spacer(1, 12))

    for section in report.get("sections") or []:
        story.append(Spacer(1, 4))
        story.append(Paragraph(_pdf_inline(section.get("title") or "Section"), styles["H1"]))
        if section.get("description"):
            story.append(Paragraph(_pdf_inline(section["description"]), styles["Body"]))
        for block in section.get("blocks") or []:
            kind = block.get("type")
            if kind == "markdown":
                _pdf_markdown(story, block.get("text"), styles)
            elif kind == "kpis":
                items = block.get("items") or []
                if items:
                    story.append(_pdf_kpis(items, styles, doc_width(document)))
                    story.append(Spacer(1, 6))
            elif kind == "table":
                columns = block.get("columns") or []
                rows = block.get("rows") or []
                if block.get("title"):
                    story.append(Paragraph(_pdf_inline(block["title"]), styles["H3"]))
                data = [
                    [Paragraph(_pdf_inline(cell), styles["Body"]) for cell in columns]
                ] + [
                    [Paragraph(_pdf_inline(cell), styles["Body"]) for cell in row]
                    for row in rows
                ]
                if data:
                    table = Table(data, repeatRows=1, colWidths=None)
                    table.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f4")),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dde2ea")),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                ("TOPPADDING", (0, 0), (-1, -1), 2),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                            ]
                        )
                    )
                    story.append(table)
                    story.append(Spacer(1, 5))
                if block.get("caption"):
                    story.append(Paragraph(_pdf_inline(block["caption"]), styles["Caption"]))
                if block.get("source"):
                    story.append(Paragraph(_pdf_inline(block["source"]), styles["Caption"]))
            elif kind == "callout":
                content = [
                    Paragraph(_pdf_inline(block.get("title")), styles["H3"]),
                    Paragraph(_pdf_inline(block.get("text")), styles["Body"]),
                ]
                table = Table([[content]], colWidths=[doc_width(document)])
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f6fb")),
                            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde2ea")),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ]
                    )
                )
                story.append(table)
                story.append(Spacer(1, 6))
            elif kind in {"image", "map"}:
                path = _asset(workspace_root, block.get("snapshot") or block.get("src"))
                if path is not None:
                    try:
                        story.append(_pdf_image(path))
                    except Exception:
                        pass
                if block.get("caption"):
                    story.append(Paragraph(_pdf_inline(block["caption"]), styles["Caption"]))
            elif kind == "comparison":
                cells = []
                for side in ("left", "right"):
                    item = block.get(side) or {}
                    path = _asset(workspace_root, item.get("snapshot") or item.get("src"))
                    content = []
                    if path is not None:
                        try:
                            content.append(_pdf_image(path, max_width=220, max_height=180))
                        except Exception:
                            pass
                    content.append(Paragraph(_pdf_inline(item.get("label")), styles["Caption"]))
                    cells.append(content)
                if cells:
                    table = Table([[cells[0], cells[1]]], colWidths=[doc_width(document) / 2] * 2)
                    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
                    story.append(table)
                if block.get("caption"):
                    story.append(Paragraph(_pdf_inline(block["caption"]), styles["Caption"]))
            elif kind == "divider":
                story.append(HRFlowable(width="100%", color=colors.HexColor("#dde2ea")))
                story.append(Spacer(1, 4))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            _pdf_inline(f"{author} · {report.get('updated_at', '')}"),
            styles["Caption"],
        )
    )
    document.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buffer.getvalue()


def doc_width(document) -> float:
    """Usable content width in points."""
    return document.width
