"""Report authoring tools: structure, blocks, map artifacts, and sources."""

from __future__ import annotations

import uuid

from ...contracts.effects import Effect
from ...contracts.errors import ToolInputError
from ...contracts.services import (
    NOTEBOOK_SERVICE,
    REPORT_MAPS_SERVICE,
    REPORT_SERVICE,
)
from ...reports.maps import ReportMapSession
from ..runtime import ToolRuntime
from ..spec import pack, tool

def _store(runtime: ToolRuntime):
    store = runtime.services.get(REPORT_SERVICE)
    if store is None:
        raise ToolInputError("no report store is open")
    return store


def _maps(runtime: ToolRuntime) -> ReportMapSession:
    session = runtime.services.get(REPORT_MAPS_SERVICE)
    if session is None:
        raise ToolInputError("report maps are only available inside a report run")
    return session


def _report_id(runtime: ToolRuntime) -> str:
    if not runtime.report_id:
        raise ToolInputError("report tools are only available inside a report chat")
    return runtime.report_id


def _block_id() -> str:
    return f"blk-{uuid.uuid4().hex[:10]}"


@pack(category="report", effects=frozenset({Effect.WORKSPACE_WRITE}))
class ReportPack:
    """Tools that edit the active report and its isolated map artifacts."""

    def __init__(self, runtime: ToolRuntime) -> None:
        self._rt = runtime

    # -- document --------------------------------------------------------

    @tool(core=True, effects=frozenset({Effect.READ}))
    def report_read(self) -> dict:
        """Return the active report: metadata, sections, blocks, and map artifacts."""
        return _store(self._rt).get(_report_id(self._rt))
    @tool(core=True, effects=frozenset({Effect.READ}))
    def report_list_components(self) -> dict:
        """List the predefined report UI elements and layout presets.

        The renderer owns all styling. Compose these blocks instead of custom
        HTML, CSS, or inline styles.
        """
        return {
            "layouts": ["narrative", "dashboard", "brief", "comparison"],
            "section_layouts": ["single", "two-column", "dashboard"],
            "spans": ["full", "half", "third"],
            "blocks": {
                "markdown": "narrative prose, lists, quotes, links",
                "kpis": "headline values; items: label, value, unit, note",
                "table": "columns, rows, title, caption, source",
                "callout": "tone info|warning|success|error, title, text",
                "image": "workspace image copied into the report",
                "map": "live map artifact reference with caption and view",
                "comparison": "two map or image figures side by side",
                "divider": "spacing/break",
            },
        }

    @tool(core=True)
    def report_set_header(
        self,
        title: str | None = None,
        subtitle: str | None = None,
        abstract: str | None = None,
        author: str | None = None,
        tags: list[str] | None = None,
    ) -> dict:
        """Update the report title, subtitle, abstract, author, or tags."""
        patch = {
            key: value
            for key, value in {
                "title": title,
                "subtitle": subtitle,
                "abstract": abstract,
                "author": author,
                "tags": tags,
            }.items()
            if value is not None
        }
        return _store(self._rt).update(_report_id(self._rt), patch)

    @tool(core=True)
    def report_set_layout(
        self,
        preset: str = "narrative",
        density: str = "comfortable",
    ) -> dict:
        """Set the report layout: narrative, dashboard, brief, or comparison."""
        return _store(self._rt).update(
            _report_id(self._rt),
            {"layout": {"preset": preset, "density": density, "theme": "professional"}},
        )

    @tool(core=True)
    def report_add_section(
        self,
        title: str,
        description: str = "",
        layout: str = "single",
        index: int | None = None,
    ) -> dict:
        """Add a section. Layout is single, two-column, or dashboard."""
        report_id = _report_id(self._rt)
        store = _store(self._rt)
        section = store.add_section(report_id, title, description, layout)
        if index is not None:
            section = store.move_section(report_id, section["id"], index)
        return section

    @tool(core=True)
    def report_update_section(
        self,
        section_id: str,
        title: str | None = None,
        description: str | None = None,
        layout: str | None = None,
    ) -> dict:
        """Update a section's title, description, or layout."""
        patch = {
            key: value
            for key, value in {
                "title": title,
                "description": description,
                "layout": layout,
            }.items()
            if value is not None
        }
        return _store(self._rt).update_section(_report_id(self._rt), section_id, patch)

    @tool(core=True)
    def report_remove_section(self, section_id: str) -> dict:
        """Delete a section and its blocks."""
        store = _store(self._rt)
        report_id = _report_id(self._rt)
        store.delete_section(report_id, section_id)
        return {"removed": section_id}

    @tool(core=True)
    def report_add_markdown(self, section_id: str, markdown: str) -> dict:
        """Add a narrative markdown block to a section."""
        return _store(self._rt).add_block(
            _report_id(self._rt),
            section_id,
            {"type": "markdown", "text": markdown},
        )

    @tool(core=True)
    def report_add_kpis(self, section_id: str, items: list[dict]) -> dict:
        """Add a KPI strip. Each item: label, value, optional unit and note."""
        return _store(self._rt).add_block(
            _report_id(self._rt), section_id, {"type": "kpis", "items": items}
        )

    @tool(core=True)
    def report_add_table(
        self,
        section_id: str,
        columns: list[str],
        rows: list[list],
        title: str = "",
        caption: str = "",
        source: str = "",
    ) -> dict:
        """Add a data table. Keep rows to the detail the reader needs."""
        return _store(self._rt).add_block(
            _report_id(self._rt),
            section_id,
            {
                "type": "table",
                "columns": columns,
                "rows": rows,
                "title": title,
                "caption": caption,
                "source": source,
            },
        )

    @tool(core=True)
    def report_add_callout(
        self, section_id: str, title: str, text: str, tone: str = "info"
    ) -> dict:
        """Add a callout: info, warning, success, or error."""
        return _store(self._rt).add_block(
            _report_id(self._rt),
            section_id,
            {"type": "callout", "title": title, "text": text, "tone": tone},
        )

    @tool(core=True)
    def report_add_image(
        self,
        section_id: str,
        path: str,
        title: str = "",
        caption: str = "",
        alt: str = "",
    ) -> dict:
        """Copy a workspace image into the report and add it as a figure."""
        report_id = _report_id(self._rt)
        source = self._rt.workspace.resolve(path, must_exist=True)
        if not source.is_file():
            raise ToolInputError(f"not a file: {path!r}")
        block_id = _block_id()
        src = _store(self._rt).copy_image(report_id, block_id, source)
        return _store(self._rt).add_block(
            report_id,
            section_id,
            {
                "id": block_id,
                "type": "image",
                "src": src,
                "title": title,
                "caption": caption,
                "alt": alt or title,
                "source": path,
            },
        )

    @tool(core=True)
    def report_update_block(self, block_id: str, patch: dict) -> dict:
        """Patch one block. Never pass id or type."""
        return _store(self._rt).update_block(_report_id(self._rt), block_id, patch)

    @tool(core=True)
    def report_remove_block(self, block_id: str) -> dict:
        """Delete one block."""
        _store(self._rt).delete_block(_report_id(self._rt), block_id)
        return {"removed": block_id}

    @tool(core=True)
    def report_move_block(
        self, block_id: str, section_id: str, index: int | None = None
    ) -> dict:
        """Move a block to another section or position."""
        return _store(self._rt).move_block(
            _report_id(self._rt), block_id, section_id, index
        )

    @tool(core=True)
    def report_set_block_span(self, block_id: str, span: str) -> dict:
        """Set a block's width: full, half, or third."""
        return _store(self._rt).update_block(
            _report_id(self._rt), block_id, {"span": span}
        )

    # -- map artifacts ---------------------------------------------------

    @tool(core=True, effects=frozenset({Effect.READ}))
    def report_list_maps(self) -> dict:
        """List report map artifacts and the active map."""
        return _maps(self._rt).describe()

    @tool(core=True, effects=frozenset({Effect.READ}))
    def report_get_active_map(self) -> dict:
        """Describe the active isolated map, or report that none is selected."""
        return _maps(self._rt).describe()

    @tool(core=True, effects=frozenset({Effect.WORKSPACE_WRITE, Effect.MAP_WRITE}))
    def report_create_map(
        self,
        name: str,
        source: str = "empty",
        project_path: str = "",
        map_id: str = "",
    ) -> dict:
        """Create an isolated map artifact and make it active.

        source: empty, notebook (copy the notebook map once), project (copy a
        ``maps/*.geolibre.json`` file), or map (copy another report artifact).
        """
        session = _maps(self._rt)
        artifact = session.create(
            name,
            source=source,
            project_path=project_path or None,
            map_id=map_id or None,
        )
        self._rt.map = session.active_map
        return {"map": artifact, "active": session.describe()}

    @tool(core=True, effects=frozenset({Effect.MAP_WRITE}))
    def report_select_map(self, map_id: str) -> dict:
        """Select an artifact. Subsequent map tools mutate only this map."""
        session = _maps(self._rt)
        session.select(map_id)
        self._rt.map = session.active_map
        return session.describe()

    @tool(core=True, effects=frozenset({Effect.WORKSPACE_WRITE, Effect.MAP_WRITE}))
    def report_duplicate_map(self, map_id: str, name: str) -> dict:
        """Copy a map artifact, including its current project."""
        session = _maps(self._rt)
        artifact = session.duplicate(map_id, name)
        return {"map": artifact}

    @tool(core=True, effects=frozenset({Effect.WORKSPACE_WRITE}))
    def report_delete_map(self, map_id: str) -> dict:
        """Delete an unreferenced map artifact."""
        session = _maps(self._rt)
        session.delete(map_id)
        if self._rt.map is not None and session.active_id is None:
            self._rt.map = None
        return {"removed": map_id}

    @tool(core=True, effects=frozenset({Effect.WORKSPACE_WRITE}))
    def report_add_map_reference(
        self,
        section_id: str,
        map_id: str,
        title: str = "",
        caption: str = "",
        view: dict | None = None,
        span: str = "full",
    ) -> dict:
        """Place a map artifact in a section. The report page renders it live."""
        return _store(self._rt).add_map_reference(
            _report_id(self._rt),
            section_id,
            map_id,
            title=title,
            caption=caption,
            view=view,
            span=span,
        )

    @tool(core=True, effects=frozenset({Effect.WORKSPACE_WRITE}))
    def report_compare_maps(
        self,
        section_id: str,
        left_map_id: str,
        right_map_id: str,
        left_label: str = "Left",
        right_label: str = "Right",
        caption: str = "",
    ) -> dict:
        """Add a side-by-side comparison of two map artifacts."""
        report_id = _report_id(self._rt)
        store = _store(self._rt)
        known = {item["id"] for item in store.get(report_id).get("maps") or []}
        if left_map_id not in known or right_map_id not in known:
            raise ToolInputError("both map ids must be report map artifacts")
        left = {"map_id": left_map_id, "label": left_label}
        right = {"map_id": right_map_id, "label": right_label}
        block = store.add_block(
            report_id,
            section_id,
            {"type": "comparison", "left": left, "right": right, "caption": caption},
        )
        for side in ("left", "right"):
            try:
                store.render_map_snapshot(report_id, block["id"], side)
            except Exception:
                pass
        return block

    @tool(core=True, effects=frozenset({Effect.READ}))
    def report_list_map_references(self, map_id: str) -> list[dict]:
        """List the blocks that reference one map artifact."""
        report = _store(self._rt).get(_report_id(self._rt))
        found = []
        for section in report.get("sections") or []:
            for block in section.get("blocks") or []:
                if block.get("map_id") == map_id or map_id in {
                    (block.get("left") or {}).get("map_id"),
                    (block.get("right") or {}).get("map_id"),
                }:
                    found.append(
                        {
                            "section_id": section["id"],
                            "section": section.get("title"),
                            "block_id": block.get("id"),
                            "type": block.get("type"),
                        }
                    )
        return found

    # -- notebook sources ------------------------------------------------

    @tool(core=True, effects=frozenset({Effect.READ}))
    def list_analysis_prompts(self, limit: int = 20) -> list[dict]:
        """List recent notebook prompt cells and their output previews."""
        reader = self._rt.services.get(NOTEBOOK_SERVICE)
        if reader is None:
            raise ToolInputError("notebook context is unavailable")
        return reader.list_prompts(limit=limit)

    @tool(core=True, effects=frozenset({Effect.READ}))
    def read_analysis_prompt(self, cell_id: str) -> dict:
        """Read one prompt cell's source, output, and tool calls."""
        reader = self._rt.services.get(NOTEBOOK_SERVICE)
        if reader is None:
            raise ToolInputError("notebook context is unavailable")
        return reader.read_prompt(cell_id)


__all__ = ["ReportPack"]
