"""Isolated map instances for report authoring.

The report agent never mutates the notebook's shared map. Each artifact is a
project file; a run loads only the artifact it selects into a private ``Map``.
"""

from __future__ import annotations

import json
from pathlib import Path

from geolibre import Map
from geolibre.project import build_empty_project

from ..contracts.errors import ToolInputError, WorkspaceError
from ..map import MAP_LOCK
from .store import ReportStore


class ReportMapSession:
    """Map artifacts for one report run, with one active isolated map."""

    def __init__(
        self,
        store: ReportStore,
        report_id: str,
        source_map: Map | None = None,
    ) -> None:
        self.store = store
        self.report_id = report_id
        self.source_map = source_map
        self.active_id: str | None = None
        self._maps: dict[str, Map] = {}

    @property
    def active_map(self) -> Map | None:
        return self._maps.get(self.active_id) if self.active_id else None

    @property
    def persist_path(self) -> Path | None:
        if not self.active_id:
            return None
        return self.store.map_path(self.report_id, self.active_id)

    def list(self) -> list[dict]:
        return list(self.store.get(self.report_id).get("maps") or [])

    def _from_source(
        self,
        source: str,
        *,
        project: dict | None = None,
        project_path: str | None = None,
        map_id: str | None = None,
    ) -> tuple[dict, dict]:
        if source == "empty":
            return build_empty_project(center=(0, 0), zoom=2), {"kind": "empty"}
        if source == "notebook":
            if self.source_map is None:
                raise ToolInputError("the notebook map is not available")
            with MAP_LOCK:
                return self.source_map.to_project(), {"kind": "copy", "from": "notebook"}
        if source == "map":
            if not map_id:
                raise ToolInputError("source='map' needs map_id")
            return self.store.map_project(self.report_id, map_id), {
                "kind": "copy",
                "from": "map",
                "map_id": map_id,
            }
        if source == "project":
            if not project_path:
                raise ToolInputError("source='project' needs project_path")
            root = (self.store.root.parent if self.store.root else None)
            if root is None:
                raise ToolInputError("no workspace open")
            path = (root / project_path).resolve()
            try:
                path.relative_to(root.resolve())
            except ValueError as exc:
                raise WorkspaceError(f"project path escapes the workspace: {project_path!r}") from exc
            if not path.is_file():
                raise ToolInputError(f"map project not found: {project_path!r}")
            return json.loads(path.read_text(encoding="utf-8")), {
                "kind": "copy",
                "from": "project",
                "path": project_path,
            }
        if project is not None:
            return project, {"kind": "copy", "from": "project"}
        raise ToolInputError(f"unknown map source: {source!r}")

    def create(
        self,
        name: str,
        *,
        source: str = "empty",
        project: dict | None = None,
        project_path: str | None = None,
        map_id: str | None = None,
    ) -> dict:
        data, origin = self._from_source(
            source, project=project, project_path=project_path, map_id=map_id
        )
        artifact = self.store.create_map(self.report_id, name, data, source=origin)
        self._load(artifact["id"], data)
        return artifact

    def select(self, map_id: str) -> dict:
        artifact = next(
            (item for item in self.list() if item.get("id") == map_id), None
        )
        if artifact is None:
            raise KeyError(f"map not found: {map_id}")
        if map_id not in self._maps:
            self._load(map_id, self.store.map_project(self.report_id, map_id))
        self.active_id = map_id
        return artifact

    def duplicate(self, map_id: str, name: str) -> dict:
        source = next((item for item in self.list() if item.get("id") == map_id), None)
        if source is None:
            raise KeyError(f"map not found: {map_id}")
        return self.create(name, source="map", map_id=map_id)

    def delete(self, map_id: str) -> None:
        self.store.delete_map(self.report_id, map_id)
        self._maps.pop(map_id, None)
        if self.active_id == map_id:
            self.active_id = None

    def describe(self) -> dict:
        if not self.active_map or not self.active_id:
            return {"active": None, "maps": self.list()}
        return {
            "active": self.active_id,
            "map": self.active_map.describe(),
            "maps": self.list(),
        }

    def _load(self, map_id: str, project: dict) -> None:
        with MAP_LOCK:
            map_obj = Map(height="100%", app_layout="embed", theme="light")
            map_obj.load_project(project)
            self._maps[map_id] = map_obj
            self.active_id = map_id

    def close(self) -> None:
        self._maps.clear()
        self.active_id = None
