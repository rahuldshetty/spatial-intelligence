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


def missing_snapshots(report: dict) -> list[str]:
    """Return map blocks whose static preview has not been captured."""
    missing = []
    for section in report.get("sections") or []:
        for block in section.get("blocks") or []:
            if block.get("type") == "map":
                if not block.get("snapshot"):
                    missing.append(block.get("id") or "map")
            elif block.get("type") == "comparison":
                for side in ("left", "right"):
                    item = block.get(side) or {}
                    if item.get("map_id") and not item.get("snapshot"):
                        missing.append(f"{block.get('id') or 'comparison'}:{side}")
    return missing


def render_html(report: dict, workspace_root: Path, *, print_mode: bool = False) -> str:
    """Return a standalone, script-free HTML document."""
    css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    sections = []
    for section in report.get("sections") or []:
        blocks = "".join(_block(workspace_root, block) for block in section.get("blocks") or [])
        sections.append(
            f'<section class="report-section layout-{_escape(section.get("layout") or "single")}">'
            f'<h2>{_escape(section.get("title"))}</h2>'
            + (
                f'<p class="section-description">{_escape(section.get("description"))}</p>'
                if section.get("description")
                else ""
            )
            + f'<div class="section-blocks">{blocks}</div></section>'
        )
    script = "<script>window.addEventListener('load',()=>window.print())</script>" if print_mode else ""
    title = _escape(report.get("title"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main class="report-doc">
<header class="report-cover"><p class="eyebrow">Spatial Intelligence report</p>
<h1>{title}</h1>
<p class="subtitle">{_escape(report.get("subtitle"))}</p>
<p class="abstract">{_escape(report.get("abstract"))}</p></header>
{''.join(sections)}
<footer class="report-footer">{_escape(report.get("author"))} · {_escape(report.get("updated_at"))}</footer>
</main>{script}</body></html>"""


def _markdown_paragraphs(document, text: str) -> None:
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "* ")):
            document.add_paragraph(stripped[2:], style="List Bullet")
        elif stripped.startswith("#"):
            level = min(3, len(stripped) - len(stripped.lstrip("#")))
            document.add_heading(stripped.lstrip("#").strip(), level=level)
        else:
            document.add_paragraph(stripped)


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
        document.add_page_break()
        document.add_heading(section.get("title") or "Section", level=1)
        if section.get("description"):
            document.add_paragraph(section["description"])
        for block in section.get("blocks") or []:
            kind = block.get("type")
            if kind == "markdown":
                _markdown_paragraphs(document, block.get("text"))
            elif kind == "kpis":
                for item in block.get("items") or []:
                    paragraph = document.add_paragraph()
                    paragraph.add_run(f"{item.get('value', '')}{item.get('unit', '')}  ").bold = True
                    paragraph.add_run(str(item.get("label") or ""))
            elif kind == "table":
                columns = block.get("columns") or []
                rows = block.get("rows") or []
                table = document.add_table(rows=1, cols=max(1, len(columns)))
                table.style = "Table Grid"
                for index, column in enumerate(columns):
                    table.rows[0].cells[index].text = str(column)
                for row in rows:
                    cells = table.add_row().cells
                    for index, cell in enumerate(row[: len(columns)]):
                        cells[index].text = str(cell)
            elif kind == "callout":
                paragraph = document.add_paragraph()
                paragraph.add_run(str(block.get("title") or "")).bold = True
                paragraph.add_run(" " + str(block.get("text") or ""))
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
