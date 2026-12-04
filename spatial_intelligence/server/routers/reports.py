"""Report document, map artifact, chat, and export routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from ...contracts.errors import ToolInputError
from ...reports.export import missing_snapshots, render_docx, render_html, render_pdf
from ..assets import WEB_DIR
from ..deps import app_state

router = APIRouter(tags=["reports"])


class NewReport(BaseModel):
    title: str
    brief: str = ""
    source_cells: list[str] = Field(default_factory=list)
    seed_map: bool = False


class ReportPatch(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    abstract: str | None = None
    author: str | None = None
    status: str | None = None
    tags: list[str] | None = None
    layout: dict | None = None


class SectionIn(BaseModel):
    title: str
    description: str = ""
    layout: str = "single"
    index: int | None = None


class SectionPatch(BaseModel):
    title: str | None = None
    description: str | None = None
    layout: str | None = None


class BlockIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    id: str | None = None
    span: str = "full"


class BlockPatch(BaseModel):
    patch: dict = Field(default_factory=dict)


class MoveBlock(BaseModel):
    section_id: str
    index: int | None = None


class ChatIn(BaseModel):
    text: str


class SnapshotIn(BaseModel):
    image: str
    view: dict | None = None
    map_revision: int | None = None
    side: str | None = None


class MapIn(BaseModel):
    name: str
    source: str = "empty"


class MapPatch(BaseModel):
    name: str


class ProjectIn(BaseModel):
    project: dict


@router.get("/reports/{report_id}", include_in_schema=False)
def report_page(report_id: str) -> FileResponse:
    """Serve the standalone report app shell."""
    if not app_state().reports.exists(report_id):
        raise HTTPException(status_code=404, detail="report not found")
    return FileResponse(WEB_DIR / "report.html", headers={"Cache-Control": "no-store"})


@router.get("/api/reports")
def list_reports() -> dict:
    return {"reports": app_state().reports.list()}


@router.post("/api/reports")
def create_report(body: NewReport) -> dict:
    return app_state().report_create(
        body.title,
        brief=body.brief,
        source_cells=body.source_cells,
        seed_map=body.seed_map,
    )


@router.get("/api/reports/{report_id}")
def get_report(report_id: str) -> dict:
    return app_state().report_page_payload(report_id)


@router.put("/api/reports/{report_id}")
def update_report(report_id: str, body: ReportPatch) -> dict:
    patch = {key: value for key, value in body.model_dump().items() if value is not None}
    return app_state().report_update(report_id, patch)


@router.delete("/api/reports/{report_id}")
def delete_report(report_id: str) -> dict:
    app_state().report_delete(report_id)
    return {"deleted": report_id}


@router.post("/api/reports/{report_id}/duplicate")
def duplicate_report(report_id: str) -> dict:
    return app_state().report_duplicate(report_id)


@router.post("/api/reports/{report_id}/sections")
def add_section(report_id: str, body: SectionIn) -> dict:
    section = app_state().reports.add_section(
        report_id, body.title, body.description, body.layout
    )
    if body.index is not None:
        section = app_state().reports.move_section(report_id, section["id"], body.index)
    return section


@router.put("/api/reports/{report_id}/sections/{section_id}")
def update_section(report_id: str, section_id: str, body: SectionPatch) -> dict:
    patch = {key: value for key, value in body.model_dump().items() if value is not None}
    return app_state().reports.update_section(report_id, section_id, patch)


@router.delete("/api/reports/{report_id}/sections/{section_id}")
def delete_section(report_id: str, section_id: str) -> dict:
    app_state().reports.delete_section(report_id, section_id)
    return {"deleted": section_id}


@router.post("/api/reports/{report_id}/sections/{section_id}/blocks")
def add_block(report_id: str, section_id: str, body: BlockIn) -> dict:
    block = body.model_dump(exclude_none=True)
    return app_state().reports.add_block(report_id, section_id, block)


@router.put("/api/reports/{report_id}/blocks/{block_id}")
def update_block(report_id: str, block_id: str, body: BlockPatch) -> dict:
    return app_state().reports.update_block(report_id, block_id, body.patch)


@router.delete("/api/reports/{report_id}/blocks/{block_id}")
def delete_block(report_id: str, block_id: str) -> dict:
    app_state().reports.delete_block(report_id, block_id)
    return {"deleted": block_id}


@router.post("/api/reports/{report_id}/blocks/{block_id}/move")
def move_block(report_id: str, block_id: str, body: MoveBlock) -> dict:
    return app_state().reports.move_block(
        report_id, block_id, body.section_id, body.index
    )


@router.post("/api/reports/{report_id}/blocks/{block_id}/snapshot")
def upload_snapshot(report_id: str, block_id: str, body: SnapshotIn) -> dict:
    return app_state().report_snapshot(
        report_id,
        block_id,
        body.image,
        view=body.view,
        map_revision=body.map_revision,
        side=body.side,
    )


@router.get("/api/reports/{report_id}/maps/{map_id}/project")
def get_map_project(report_id: str, map_id: str) -> dict:
    return app_state().reports.map_project(report_id, map_id)


@router.post("/api/reports/{report_id}/maps")
def create_map(report_id: str, body: MapIn) -> dict:
    return app_state().report_create_map(report_id, body.name, body.source)


@router.put("/api/reports/{report_id}/maps/{map_id}")
def rename_map(report_id: str, map_id: str, body: MapPatch) -> dict:
    return app_state().reports.rename_map(report_id, map_id, {"name": body.name})


@router.put("/api/reports/{report_id}/maps/{map_id}/project")
def save_map_project(report_id: str, map_id: str, body: ProjectIn) -> dict:
    return app_state().report_save_map_project(report_id, map_id, body.project)


@router.delete("/api/reports/{report_id}/maps/{map_id}")
def delete_map(report_id: str, map_id: str) -> dict:
    app_state().reports.delete_map(report_id, map_id)
    return {"deleted": map_id}


@router.post("/api/reports/{report_id}/chat")
def chat(report_id: str, body: ChatIn) -> dict:
    return app_state().report_chat_submit(report_id, body.text)


@router.post("/api/reports/{report_id}/chat/stop")
def stop_chat(report_id: str) -> dict:
    return {"stopped": app_state().report_chat_stop(report_id)}


@router.post("/api/reports/{report_id}/render-maps")
def render_maps(report_id: str) -> dict:
    return app_state().reports.ensure_snapshots(report_id)


@router.post("/api/reports/{report_id}/blocks/{block_id}/render")
def render_block(report_id: str, block_id: str, side: str | None = None) -> dict:
    return app_state().reports.render_map_snapshot(report_id, block_id, side)


@router.get("/api/reports/{report_id}/export.html")
def export_html(report_id: str, print: int = 0) -> Response:
    state = app_state()
    report = state.reports.ensure_snapshots(report_id)
    workspace = state.workspaces.workspace
    if workspace is None:
        raise ToolInputError("no workspace open")
    missing = missing_snapshots(report)
    if missing:
        raise ToolInputError(
            "render the report maps before exporting: " + ", ".join(missing)
        )
    html = render_html(report, workspace.root, print_mode=bool(print))
    filename = f"{report_id}.html"
    disposition = "inline" if print else "attachment"
    return Response(
        html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
    )


@router.get("/api/reports/{report_id}/export.pdf")
def export_pdf(report_id: str) -> Response:
    state = app_state()
    report = state.reports.ensure_snapshots(report_id)
    workspace = state.workspaces.workspace
    if workspace is None:
        raise ToolInputError("no workspace open")
    missing = missing_snapshots(report)
    if missing:
        raise ToolInputError(
            "render the report maps before exporting: " + ", ".join(missing)
        )
    payload = render_pdf(report, workspace.root)
    return Response(
        payload,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{report_id}.pdf"'},
    )


@router.get("/api/reports/{report_id}/export.docx")
def export_docx(report_id: str) -> Response:
    state = app_state()
    report = state.reports.ensure_snapshots(report_id)
    workspace = state.workspaces.workspace
    if workspace is None:
        raise ToolInputError("no workspace open")
    missing = missing_snapshots(report)
    if missing:
        raise ToolInputError(
            "render the report maps before exporting: " + ", ".join(missing)
        )
    payload = render_docx(report, workspace.root)
    return Response(
        payload,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f'attachment; filename="{report_id}.docx"'
        },
    )
