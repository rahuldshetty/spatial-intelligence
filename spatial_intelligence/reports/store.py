"""Report persistence: documents, map artifacts, assets, and chat.

A report is one directory under ``<workspace>/reports/``. ``report.json`` keeps
the document and its map-artifact registry; map projects live in their own
artifact directories; assistant turns reuse the workspace trace format.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..contracts.errors import ToolInputError, WorkspaceError
from ..workspace import traces
from ..workspace.store import Workspace
from .static_map import render_project

BLOCK_TYPES = frozenset(
    {"markdown", "kpis", "table", "callout", "image", "map", "comparison", "divider"}
)
REPORT_FIELDS = frozenset(
    {"title", "subtitle", "abstract", "author", "status", "layout", "tags"}
)
SECTION_LAYOUTS = frozenset({"single", "two-column", "dashboard"})
REPORT_LAYOUTS = frozenset({"narrative", "dashboard", "brief", "comparison"})
BLOCK_SPANS = frozenset({"full", "half", "third"})



def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(value: str, fallback: str = "report") -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return (text[:48] or fallback).strip("-")


def _write_json(path: Path, data: dict) -> None:
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read_json(path: Path, default: dict | None = None) -> dict:
    if not path.exists():
        return dict(default or {})
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(report: dict) -> dict:
    sections = report.get("sections") or []
    return {
        "id": report["id"],
        "title": report.get("title") or "Untitled report",
        "subtitle": report.get("subtitle") or "",
        "status": report.get("status") or "draft",
        "updated_at": report.get("updated_at"),
        "created_at": report.get("created_at"),
        "section_count": len(sections),
        "block_count": sum(len(section.get("blocks") or []) for section in sections),
        "map_count": len(report.get("maps") or []),
        "cover": report.get("layout", {}).get("cover"),
    }


class ReportStore:
    """One open workspace's reports. All writes are serialized and atomic."""

    def __init__(self) -> None:
        self.root: Path | None = None
        self._lock = threading.RLock()
        self._live_steps: dict[str, list[dict]] = {}
        self._active_turn: dict[str, str] = {}
        #: AppState publishes the changed document on every write.
        self.on_change = None

    # -- lifecycle -------------------------------------------------------

    def open(self, workspace: Workspace) -> None:
        with self._lock:
            self.root = workspace.reports
            self.root.mkdir(parents=True, exist_ok=True)
            self._live_steps.clear()
            self._active_turn.clear()
            self._recover_running()

    def close(self) -> None:
        with self._lock:
            self.root = None
            self._live_steps.clear()
            self._active_turn.clear()

    def _require_root(self) -> Path:
        if self.root is None:
            raise ToolInputError("no workspace open")
        return self.root

    def _dir(self, report_id: str) -> Path:
        root = self._require_root()
        report_dir = (root / str(report_id)).resolve()
        if report_dir.parent != root.resolve():
            raise WorkspaceError(f"invalid report id: {report_id!r}")
        return report_dir

    def _report_path(self, report_id: str) -> Path:
        return self._dir(report_id) / "report.json"

    def _load(self, report_id: str) -> dict:
        path = self._report_path(report_id)
        if not path.is_file():
            raise KeyError(f"report not found: {report_id}")
        try:
            report = _read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkspaceError(f"report is unreadable: {report_id}") from exc
        if not isinstance(report, dict) or report.get("id") != report_id:
            raise WorkspaceError(f"report is invalid: {report_id}")
        return report

    def _save(self, report: dict, *, notify: bool = True) -> dict:
        report["revision"] = int(report.get("revision") or 0) + 1
        report["updated_at"] = now_iso()
        _write_json(self._report_path(report["id"]), report)
        if notify:
            self._notify(report)
        return report

    def _notify(self, report: dict) -> None:
        if self.on_change is not None:
            self.on_change(report)

    # -- listing and CRUD ------------------------------------------------

    def list(self) -> list[dict]:
        with self._lock:
            if self.root is None:
                return []
            root = self._require_root()
            reports: list[dict] = []
            for path in root.glob("*/report.json"):
                try:
                    report = _read_json(path)
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(report, dict) and report.get("id"):
                    reports.append(_summary(report))
            reports.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
            return reports

    def exists(self, report_id: str) -> bool:
        if self.root is None:
            return False
        try:
            return self._report_path(report_id).is_file()
        except (WorkspaceError, ToolInputError):
            return False

    def get(self, report_id: str) -> dict:
        with self._lock:
            return self._load(report_id)

    def create(
        self,
        title: str,
        *,
        brief: str = "",
        source_cells: list[str] | None = None,
        source_project: dict | None = None,
        source_label: str = "notebook",
    ) -> dict:
        with self._lock:
            root = self._require_root()
            report_id = f"{slug(title)}-{uuid.uuid4().hex[:6]}"
            report_dir = root / report_id
            if report_dir.exists():
                report_id = f"{slug(title)}-{uuid.uuid4().hex}"
                report_dir = root / report_id
            (report_dir / "maps").mkdir(parents=True)
            (report_dir / "assets").mkdir(parents=True)
            (report_dir / "chat").mkdir()
            report = {
                "schema_version": 2,
                "id": report_id,
                "title": str(title or "Untitled report").strip() or "Untitled report",
                "subtitle": "",
                "abstract": brief.strip(),
                "status": "draft",
                "revision": 0,
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "author": "Spatial Intelligence",
                "layout": {"preset": "narrative", "theme": "professional", "density": "comfortable"},
                "tags": [],
                "source_cells": source_cells or [],
                "maps": [],
                "sections": [],
            }
            if source_project is not None:
                map_id = f"map-{uuid.uuid4().hex[:8]}"
                self._write_map_project(report_id, map_id, source_project)
                report["maps"].append(
                    {
                        "id": map_id,
                        "name": "Report map",
                        "project": f"reports/{report_id}/maps/{map_id}/current.geolibre.json",
                        "revision": 1,
                        "created_at": now_iso(),
                        "updated_at": now_iso(),
                        "source": {"kind": "copy", "from": source_label},
                    }
                )
            _write_json(report_dir / "report.json", report)
            _write_json(report_dir / "chat.json", {"schema_version": 1, "turns": []})
            self._notify(report)
            return report

    def update(self, report_id: str, patch: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            for key, value in patch.items():
                if key in REPORT_FIELDS:
                    report[key] = value
            if isinstance(report.get("layout"), dict):
                report["layout"]["preset"] = (
                    report["layout"].get("preset") if report["layout"].get("preset") in REPORT_LAYOUTS else "narrative"
                )
                report["layout"]["density"] = (
                    report["layout"].get("density")
                    if report["layout"].get("density") in {"comfortable", "compact"}
                    else "comfortable"
                )
                if report["layout"].get("theme") not in {
                    "professional",
                    "minimal",
                    "technical",
                }:
                    report["layout"]["theme"] = "professional"
            return self._save(report)

    def delete(self, report_id: str) -> None:
        with self._lock:
            directory = self._dir(report_id)
            if not directory.is_dir():
                raise KeyError(f"report not found: {report_id}")
            shutil.rmtree(directory)

    def duplicate(self, report_id: str) -> dict:
        with self._lock:
            source = self._load(report_id)
            root = self._require_root()
            new_id = f"{slug(source.get('title', ''))}-{uuid.uuid4().hex[:6]}"
            target = root / new_id
            shutil.copytree(self._dir(report_id), target)
            duplicate = _read_json(target / "report.json")
            duplicate["id"] = new_id
            duplicate["title"] = f"{source.get('title') or 'Report'} (copy)"
            duplicate["revision"] = 0
            duplicate["created_at"] = now_iso()
            duplicate["updated_at"] = now_iso()
            map_ids = {}
            for artifact in duplicate.get("maps") or []:
                old = artifact["id"]
                artifact["id"] = f"map-{uuid.uuid4().hex[:8]}"
                map_ids[old] = artifact["id"]
                artifact["project"] = (
                    f"reports/{new_id}/maps/{artifact['id']}/current.geolibre.json"
                )
                old_dir = target / "maps" / old
                new_dir = target / "maps" / artifact["id"]
                if old_dir.exists():
                    old_dir.rename(new_dir)
            for section in duplicate.get("sections") or []:
                section["id"] = f"sec-{uuid.uuid4().hex[:10]}"
                for block in section.get("blocks") or []:
                    block["id"] = f"blk-{uuid.uuid4().hex[:10]}"
                    if block.get("map_id") in map_ids:
                        block["map_id"] = map_ids[block["map_id"]]
                    for side in ("left", "right"):
                        item = block.get(side)
                        if isinstance(item, dict):
                            if item.get("map_id") in map_ids:
                                item["map_id"] = map_ids[item["map_id"]]
                            if isinstance(item.get("snapshot"), str):
                                item["snapshot"] = item["snapshot"].replace(
                                    f"reports/{report_id}/", f"reports/{new_id}/", 1
                                )
                    snapshot = block.get("snapshot")
                    if isinstance(snapshot, str) and snapshot.startswith(f"reports/{report_id}/"):
                        block["snapshot"] = snapshot.replace(
                            f"reports/{report_id}/", f"reports/{new_id}/", 1
                        )
            _write_json(target / "report.json", duplicate)
            shutil.rmtree(target / "chat", ignore_errors=True)
            (target / "chat").mkdir()
            _write_json(target / "chat.json", {"schema_version": 1, "turns": []})
            self._notify(duplicate)
            return duplicate

    # -- sections and blocks --------------------------------------------

    def _find_section(self, report: dict, section_id: str) -> dict:
        for section in report.get("sections") or []:
            if section.get("id") == section_id:
                return section
        raise KeyError(f"section not found: {section_id}")

    def _find_block(self, report: dict, block_id: str) -> tuple[dict, dict, int]:
        for section in report.get("sections") or []:
            for index, block in enumerate(section.get("blocks") or []):
                if block.get("id") == block_id:
                    return section, block, index
        raise KeyError(f"block not found: {block_id}")

    def add_section(
        self, report_id: str, title: str, description: str = "", layout: str = "single"
    ) -> dict:
        with self._lock:
            report = self._load(report_id)
            section = {
                "id": f"sec-{uuid.uuid4().hex[:10]}",
                "title": str(title or "Section").strip() or "Section",
                "description": str(description or ""),
                "layout": layout if layout in SECTION_LAYOUTS else "single",
                "blocks": [],
            }
            report.setdefault("sections", []).append(section)
            self._save(report)
            return section

    def move_section(self, report_id: str, section_id: str, index: int) -> dict:
        with self._lock:
            report = self._load(report_id)
            section = self._find_section(report, section_id)
            sections = report.setdefault("sections", [])
            sections.remove(section)
            sections.insert(min(max(0, int(index)), len(sections)), section)
            self._save(report)
            return section

    def update_section(self, report_id: str, section_id: str, patch: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            section = self._find_section(report, section_id)
            for key in ("title", "description", "layout"):
                if key in patch:
                    section[key] = patch[key]
            if section.get("layout") not in SECTION_LAYOUTS:
                section["layout"] = "single"
            self._save(report)
            return section

    def delete_section(self, report_id: str, section_id: str) -> None:
        with self._lock:
            report = self._load(report_id)
            self._find_section(report, section_id)
            report["sections"] = [
                section
                for section in report.get("sections") or []
                if section.get("id") != section_id
            ]
            self._save(report)

    def add_block(self, report_id: str, section_id: str, block: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            section = self._find_section(report, section_id)
            kind = block.get("type")
            if kind not in BLOCK_TYPES:
                raise ToolInputError(f"unknown block type: {kind!r}")
            item = {**block, "id": block.get("id") or f"blk-{uuid.uuid4().hex[:10]}", "type": kind}
            item["span"] = item.get("span") if item.get("span") in BLOCK_SPANS else "full"
            section.setdefault("blocks", []).append(item)
            self._save(report)
            return item

    def update_block(self, report_id: str, block_id: str, patch: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            _, block, _ = self._find_block(report, block_id)
            for key, value in patch.items():
                if key in {"id", "type"}:
                    continue
                block[key] = value
            if block.get("span") not in BLOCK_SPANS:
                block["span"] = "full"
            self._save(report)
            return block

    def delete_block(self, report_id: str, block_id: str) -> None:
        with self._lock:
            report = self._load(report_id)
            section, _, index = self._find_block(report, block_id)
            del section["blocks"][index]
            self._save(report)

    def move_block(
        self, report_id: str, block_id: str, section_id: str, index: int | None = None
    ) -> dict:
        with self._lock:
            report = self._load(report_id)
            source, block, _ = self._find_block(report, block_id)
            source["blocks"].remove(block)
            target = self._find_section(report, section_id)
            at = len(target.setdefault("blocks", [])) if index is None else max(0, int(index))
            target["blocks"].insert(min(at, len(target["blocks"])), block)
            self._save(report)
            return block

    # -- map artifacts ---------------------------------------------------

    def _map_project_path(self, report_id: str, map_id: str) -> Path:
        return self._dir(report_id) / "maps" / str(map_id) / "current.geolibre.json"

    def map_path(self, report_id: str, map_id: str) -> Path:
        self._load(report_id)
        return self._map_project_path(report_id, map_id)

    def _write_map_project(self, report_id: str, map_id: str, project: dict) -> None:
        _write_json(self._map_project_path(report_id, map_id), project)

    def _find_map(self, report: dict, map_id: str) -> dict:
        for artifact in report.get("maps") or []:
            if artifact.get("id") == map_id:
                return artifact
        raise KeyError(f"map not found: {map_id}")

    def create_map(
        self,
        report_id: str,
        name: str,
        project: dict,
        *,
        source: dict | None = None,
    ) -> dict:
        with self._lock:
            report = self._load(report_id)
            map_id = f"map-{uuid.uuid4().hex[:8]}"
            self._write_map_project(report_id, map_id, project)
            artifact = {
                "id": map_id,
                "name": str(name or "Map").strip() or "Map",
                "project": f"reports/{report_id}/maps/{map_id}/current.geolibre.json",
                "revision": 1,
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "source": source or {"kind": "empty"},
            }
            report.setdefault("maps", []).append(artifact)
            self._save(report)
            return artifact

    def map_project(self, report_id: str, map_id: str) -> dict:
        with self._lock:
            report = self._load(report_id)
            self._find_map(report, map_id)
            return _read_json(self._map_project_path(report_id, map_id))

    def save_map_project(self, report_id: str, map_id: str, project: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            artifact = self._find_map(report, map_id)
            self._write_map_project(report_id, map_id, project)
            artifact["revision"] = int(artifact.get("revision") or 0) + 1
            artifact["updated_at"] = now_iso()
            self._save(report)
            return artifact

    def touch_map(self, report_id: str, map_id: str | None) -> dict | None:
        if not map_id:
            return None
        with self._lock:
            report = self._load(report_id)
            artifact = self._find_map(report, map_id)
            artifact["revision"] = int(artifact.get("revision") or 0) + 1
            artifact["updated_at"] = now_iso()
            self._save(report, notify=False)
            return artifact

    def rename_map(self, report_id: str, map_id: str, patch: dict) -> dict:
        with self._lock:
            report = self._load(report_id)
            artifact = self._find_map(report, map_id)
            if "name" in patch:
                artifact["name"] = str(patch["name"] or artifact["name"]).strip() or artifact["name"]
            self._save(report)
            return artifact

    def delete_map(self, report_id: str, map_id: str) -> None:
        with self._lock:
            report = self._load(report_id)
            self._find_map(report, map_id)
            for section in report.get("sections") or []:
                for block in section.get("blocks") or []:
                    refs = {block.get("map_id")}
                    refs.update(
                        (block.get(side) or {}).get("map_id")
                        for side in ("left", "right")
                    )
                    if map_id in refs:
                        raise ToolInputError("map is still referenced by a report block")
            report["maps"] = [
                artifact for artifact in report.get("maps") or [] if artifact.get("id") != map_id
            ]
            self._save(report)
            shutil.rmtree(self._dir(report_id) / "maps" / map_id, ignore_errors=True)

    def add_map_reference(
        self,
        report_id: str,
        section_id: str,
        map_id: str,
        *,
        title: str = "",
        caption: str = "",
        view: dict | None = None,
        span: str = "full",
    ) -> dict:
        with self._lock:
            report = self._load(report_id)
            artifact = self._find_map(report, map_id)
            block = {
                "type": "map",
                "map_id": map_id,
                "title": title or artifact.get("name") or "Map",
                "caption": caption,
                "view": view,
                "snapshot": "",
                "snapshot_revision": 0,
                "span": span if span in BLOCK_SPANS else "full",
            }
            block = self.add_block(report_id, section_id, block)
        try:
            return self.render_map_snapshot(report_id, block["id"])
        except Exception:
            return block

    def _snapshot_current(self, report: dict, item: dict) -> bool:
        maps = {artifact.get("id"): artifact for artifact in report.get("maps") or []}
        artifact = maps.get(item.get("map_id"))
        if artifact is None:
            return False
        revision = int(artifact.get("revision") or 0)
        return (
            item.get("preview_kind") == "static"
            and bool(item.get("snapshot"))
            and bool(item.get("snapshot_version"))
            and int(item.get("snapshot_revision") or 0) >= revision
        )

    def render_map_snapshot(
        self, report_id: str, block_id: str, side: str | None = None
    ) -> dict:
        """Render one map block (or comparison side) from its project."""
        from PIL import Image

        with self._lock:
            report = self._load(report_id)
            _, block, _ = self._find_block(report, block_id)
            item = block.get(side) if side in {"left", "right"} else block
            if not isinstance(item, dict):
                raise KeyError(f"block side not found: {block_id}:{side}")
            artifact = self._find_map(report, item.get("map_id"))
            project = _read_json(self._map_project_path(report_id, artifact["id"]))
            view = item.get("view")
            if view:
                project["mapView"] = {
                    **(project.get("mapView") or {}),
                    **({"center": view["center"]} if view.get("center") else {}),
                    **({"zoom": view["zoom"]} if view.get("zoom") is not None else {}),
                    **({"bbox": view["bbox"]} if view.get("bbox") else {}),
                }
            root = (self.root.parent if self.root else Path("."))
            image = render_project(project, root)
            with Image.open(io.BytesIO(image)) as probe:
                width, height = probe.size
            asset_key = f"{block_id}-{side}" if side else block_id
            source = self.save_asset(report_id, asset_key, image, "image/png")
            revision = int(artifact.get("revision") or 0)
            patch = {
                "snapshot": source,
                "snapshot_revision": revision,
                "snapshot_width": width,
                "snapshot_height": height,
                "preview_kind": "static",
                "snapshot_version": uuid.uuid4().hex,
            }
            if side:
                item.update(patch)
                return self.update_block(report_id, block_id, {side: item})
            return self.update_block(report_id, block_id, patch)

    def ensure_snapshots(self, report_id: str) -> dict:
        """Render every missing or stale map preview, then return the report."""
        report = self.get(report_id)
        for section in report.get("sections") or []:
            for block in section.get("blocks") or []:
                if block.get("type") == "map" and not self._snapshot_current(report, block):
                    try:
                        self.render_map_snapshot(report_id, block["id"])
                    except Exception:
                        continue
                elif block.get("type") == "comparison":
                    for side in ("left", "right"):
                        item = block.get(side) or {}
                        if item.get("map_id") and not self._snapshot_current(report, item):
                            try:
                                self.render_map_snapshot(report_id, block["id"], side)
                            except Exception:
                                continue
        return self.get(report_id)

    # -- assets ----------------------------------------------------------

    def asset_path(self, report_id: str, rel: str) -> Path:
        directory = self._dir(report_id).resolve()
        path = (directory / str(rel)).resolve()
        try:
            path.relative_to(directory)
        except ValueError as exc:
            raise WorkspaceError(f"asset escapes report: {rel!r}") from exc
        return path

    def save_asset(
        self, report_id: str, block_id: str, data: bytes, media_type: str = "image/png"
    ) -> str:
        suffix = ".jpg" if "jpeg" in media_type else ".png"
        rel = f"assets/{block_id}{suffix}"
        path = self.asset_path(report_id, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        import time

        try:
            temporary.write_bytes(data)
            for attempt in range(6):
                try:
                    temporary.replace(path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.02)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return f"reports/{report_id}/{rel}"

    def copy_image(self, report_id: str, block_id: str, source: Path) -> str:
        import io

        from PIL import Image

        with Image.open(source) as image:
            if image.mode not in {"RGB", "RGBA"}:
                image = image.convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        return self.save_asset(report_id, block_id, buffer.getvalue(), "image/png")

    # -- chat ------------------------------------------------------------

    def _chat_path(self, report_id: str) -> Path:
        return self._dir(report_id) / "chat.json"

    def _chat(self, report_id: str) -> dict:
        return _read_json(self._chat_path(report_id), {"schema_version": 1, "turns": []})

    def turn_trace_path(self, report_id: str, turn_id: str) -> Path:
        return self._dir(report_id) / "chat" / f"{turn_id}.jsonl"

    def chat(self, report_id: str) -> dict:
        with self._lock:
            self._load(report_id)
            chat = self._chat(report_id)
            for turn in chat.get("turns") or []:
                if turn.get("role") != "assistant":
                    continue
                live = self._live_steps.get(turn.get("id"))
                if live is not None:
                    turn["steps"] = list(live)
                else:
                    loaded = traces.read_trace(
                        self.turn_trace_path(report_id, turn["id"]), include_messages=False
                    )
                    turn["steps"] = loaded["steps"]
            return chat

    def begin_turn(self, report_id: str, text: str) -> dict:
        with self._lock:
            self._load(report_id)
            chat = self._chat(report_id)
            if any(
                turn.get("role") == "assistant" and turn.get("status") == "running"
                for turn in chat.get("turns") or []
            ):
                raise ToolInputError("the report agent is already responding")
            user = {
                "id": f"msg-{uuid.uuid4().hex[:10]}",
                "role": "user",
                "text": str(text or ""),
                "created_at": now_iso(),
            }
            assistant = {
                "id": f"msg-{uuid.uuid4().hex[:10]}",
                "role": "assistant",
                "prompt": str(text or ""),
                "text": "",
                "status": "running",
                "created_at": now_iso(),
            }
            chat.setdefault("turns", []).extend([user, assistant])
            _write_json(self._chat_path(report_id), chat)
            self._live_steps[assistant["id"]] = []
            self._active_turn[report_id] = assistant["id"]
            return assistant

    def active_turn(self, report_id: str) -> dict | None:
        with self._lock:
            chat = self._chat(report_id)
            turn_id = self._active_turn.get(report_id)
            for turn in chat.get("turns") or []:
                if turn.get("id") == turn_id and turn.get("status") == "running":
                    return turn
            for turn in reversed(chat.get("turns") or []):
                if turn.get("role") == "assistant" and turn.get("status") == "running":
                    return turn
            return None

    def append_step(self, report_id: str, turn_id: str, step: dict) -> None:
        with self._lock:
            self._live_steps.setdefault(turn_id, []).append(step)

    def finish_turn(
        self,
        report_id: str,
        turn_id: str,
        *,
        status: str,
        output: str | None = None,
        error: str | None = None,
        usage: dict | None = None,
    ) -> dict:
        with self._lock:
            if not self._report_path(report_id).is_file():
                return {}
            chat = self._chat(report_id)
            for turn in chat.get("turns") or []:
                if turn.get("id") == turn_id:
                    turn.update(
                        {
                            "status": status,
                            "text": output or "",
                            "output": output or "",
                            "error": error,
                            "usage": usage,
                        }
                    )
                    break
            _write_json(self._chat_path(report_id), chat)
            self._live_steps.pop(turn_id, None)
            self._active_turn.pop(report_id, None)
            for turn in chat.get("turns") or []:
                if turn.get("id") == turn_id:
                    return turn
            return {}

    def message_history(self, report_id: str) -> list:
        messages = []
        with self._lock:
            chat = self._chat(report_id)
            for turn in chat.get("turns") or []:
                if turn.get("role") != "assistant":
                    continue
                path = self.turn_trace_path(report_id, turn["id"])
                messages.extend(traces.read_messages(path))
        return messages

    def _recover_running(self) -> None:
        root = self._require_root()
        for path in root.glob("*/chat.json"):
            try:
                chat = _read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            changed = False
            for turn in chat.get("turns") or []:
                if turn.get("role") == "assistant" and turn.get("status") == "running":
                    turn["status"] = "error"
                    turn["error"] = "the server stopped during this response"
                    changed = True
            if changed:
                _write_json(path, chat)

    # -- agent context ---------------------------------------------------

    def outline(self, report_id: str) -> str:
        report = self.get(report_id)
        lines = [f"Report: {report.get('title')} ({report['id']})"]
        if report.get("subtitle"):
            lines.append(report["subtitle"])
        for index, section in enumerate(report.get("sections") or [], 1):
            lines.append(f"{index}. {section.get('title')} [{section.get('layout')}]")
            for block in section.get("blocks") or []:
                label = block.get("title") or block.get("caption") or ""
                if block.get("type") == "markdown":
                    label = str(block.get("text") or "")[:90]
                lines.append(
                    f"   - {block.get('type')} {block.get('id')} {label}".rstrip()
                )
        for artifact in report.get("maps") or []:
            lines.append(
                f"Map artifact {artifact['id']}: {artifact.get('name')} "
                f"(revision {artifact.get('revision')})"
            )
        return "\n".join(lines)

    def augment_prompt(self, report_id: str, source: str) -> str:
        workspace = self.root.parent if self.root else None
        files: list[str] = []
        if workspace is not None:
            files = [
                path.relative_to(workspace).as_posix()
                for path in workspace.glob("**/*")
                if path.is_file()
                and not path.relative_to(workspace).as_posix().startswith(("reports/", "traces/"))
            ][:80]
        context = "ACTIVE REPORT\n" + self.outline(report_id)
        if files:
            context += "\n\nWORKSPACE FILES\n" + "\n".join(f"- {path}" for path in files)
        return context + "\n\n" + source
