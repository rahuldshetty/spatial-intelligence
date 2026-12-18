"""The session facade: notebook, workspace, run worker, jobs, and settings.

Composed of the collaborators built in this package rather than doing their
work: the notebook owns cells, the run queue owns scheduling, the job registry
owns progress, the services object owns the runtime and agent. This class wires
them together, guards mutation with one short-lived lock, and drains the run
queue on a single worker thread.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import threading
import traceback
import uuid

from .. import workflows
from ..agent import verdict
from ..agent.model import validate_model
from ..agent.runner import PromptRunner, RunnerHooks
from ..agent.vision import VisionService
from ..ai import profiles
from ..contracts.errors import ToolInputError
from ..contracts.services import NOTEBOOK_SERVICE, REPORT_MAPS_SERVICE, REPORT_SERVICE
from ..contracts.ids import new_id
from ..data_sources import DataQuery, DataService, DataSourceRegistry, default_sources
from ..data_sources.store import (
    effective_data_source_config,
    load_global_data_source_config,
    load_workspace_data_source_config,
    normalize_data_source_config,
    save_global_data_source_config,
    save_workspace_data_source_config,
)
from ..map.bridge import reset_bridge
from ..reports import ReportStore
from ..reports.maps import ReportMapSession
from ..map import MAP_LOCK
from ..settings import prefs
from ..settings.env import DEFAULT_MODEL, list_workspaces, workspace_root
from ..tools.catalog import catalog_payload
from ..tools.config import normalize_tool_config, rejected_disables
from ..tools.config_store import (
    load_global_tool_config,
    load_workspace_tool_config,
    migrate_legacy_tool_configs,
    save_global_tool_config,
    save_workspace_tool_config,
)
from ..tools.runtime import ToolRuntime, bind
from ..workflows import library
from ..workspace import traces
from ..workspace.conversation import ConversationStore
from .bus import EventBus
from .capture import CaptureBroker
from .jobs import JobRegistry
from .map_bridge import MapBridgeBroker
from .notebook_session import RUNNABLE_KINDS, NotebookSession
from .runs import RunQueue
from .services import SessionServices
from .workspace_session import WorkspaceSession


REPORT_PREFIX = "report:"


class AppState:
    """Single-owner state for the running server."""

    def __init__(
        self,
        *,
        settings: dict | None = None,
        worker: bool = True,
        probe_vision: bool = False,
    ) -> None:
        self.lock = threading.RLock()
        self._drone_cancels: dict[str, threading.Event] = {}
        # Move tool policy out of settings.json/workspace.json before the
        # session reads either file. Idempotent and a no-op on a new install.
        migrate_legacy_tool_configs()
        self.settings = settings or prefs.load_settings()
        self.bus = EventBus()
        self.jobs = JobRegistry(self.bus)
        self.runs = RunQueue()
        self.notebook = NotebookSession()
        self.workspaces = WorkspaceSession()
        self.conversation = ConversationStore()
        self.reports = ReportStore()
        self.reports.on_change = self._publish_report
        self._snapshot_jobs: set[str] = set()
        self.capture = CaptureBroker(self.bus)
        self.map_bridge = MapBridgeBroker(self.bus)
        self.vision = VisionService(
            self.settings.get("model", DEFAULT_MODEL),
            on_change=self._vision_changed,
            enabled=probe_vision,
        )
        self.services = SessionServices(
            bus=self.bus,
            jobs=self.jobs,
            settings=lambda: self.settings,
            tool_config=lambda: self.effective_tool_config(),
            files_provider=lambda: self.list_files(),
            map_state=self.workspaces.map_state,
            bump_map=self.workspaces.bump_map_revision,
            trace_length=self._trace_length,
            vision=self.vision,
            capture=self.capture,
            map_bridge=self.map_bridge,
            conversation=self.conversation,
            recall=self._publish_recall,
        )
        self._worker: threading.Thread | None = None
        if worker:
            self._start_worker()
        if probe_vision:
            self.vision.start()

    # -- snapshot --------------------------------------------------------

    def snapshot(self) -> dict:
        """Everything the browser needs to render the app from scratch."""
        with self.lock:
            map_state = self.workspaces.map_state()
            effective, source = self._tool_config()
            return {
                # The directory name, not the name as typed on open: the two
                # differ on case-insensitive filesystems and the capture bridge
                # compares this value verbatim.
                "active_workspace": map_state["workspace"],
                "workspaces": list_workspaces(),
                "cells": self.notebook.cells(),
                "map_project": map_state["project"],
                "map_revision": map_state["revision"],
                "map_app_url": self.workspaces.map._app_url,
                "files": self.list_files(),
                "reports": self.reports.list(),
                "jobs": self.jobs.snapshot(),
                "running_cell": (
                    None
                    if str(self.runs.active_id() or "").startswith(REPORT_PREFIX)
                    else self.runs.active_id()
                ),
                "settings": dict(self.settings),
                "tool_config": effective,
                "tool_config_source": source,
                "vision": self.vision.snapshot(),
            }

    def subscribe(self):
        """Register an SSE subscriber."""
        return self.bus.subscribe()
    # -- reports ---------------------------------------------------------

    def _publish_report(self, report: dict) -> None:
        self.bus.publish("report", {"report": report})
        self.bus.publish("reports", {"reports": self.reports.list()})

    def report_page_payload(self, report_id: str) -> dict:
        with self.lock:
            payload = {
                "report": self.reports.get(report_id),
                "chat": self.reports.chat(report_id),
                "map_app_url": self.workspaces.map._app_url,
                "theme": self.settings.get("theme", "light"),
                "workspace": self.workspaces.name,
            }
        self._schedule_snapshots(report_id)
        return payload

    def _schedule_snapshots(self, report_id: str) -> None:
        """Render stale map previews off the request path."""
        with self.lock:
            if report_id in self._snapshot_jobs:
                return
            self._snapshot_jobs.add(report_id)

        def work() -> None:
            try:
                self.reports.ensure_snapshots(report_id)
            except Exception:
                traceback.print_exc()
            finally:
                with self.lock:
                    self._snapshot_jobs.discard(report_id)

        threading.Thread(
            target=work, name=f"report-snapshots-{report_id}", daemon=True
        ).start()

    def report_create(
        self,
        title: str,
        *,
        brief: str = "",
        source_cells: list[str] | None = None,
        seed_map: bool = False,
    ) -> dict:
        project = self.workspaces.project() if seed_map else None
        with self.lock:
            report = self.reports.create(
                title,
                brief=brief,
                source_cells=source_cells,
                source_project=project,
                source_label="notebook",
            )
        self.bus.publish("reports", {"reports": self.reports.list()})
        return report

    def report_update(self, report_id: str, patch: dict) -> dict:
        with self.lock:
            return self.reports.update(report_id, patch)

    def report_duplicate(self, report_id: str) -> dict:
        with self.lock:
            return self.reports.duplicate(report_id)

    def report_delete(self, report_id: str) -> None:
        self.runs.stop(REPORT_PREFIX + report_id)
        self.jobs.clear_parent(REPORT_PREFIX + report_id)
        with self.lock:
            self.reports.delete(report_id)
        self.bus.publish("report_deleted", {"id": report_id})
        self.bus.publish("reports", {"reports": self.reports.list()})

    def report_save_map_project(self, report_id: str, map_id: str, project: dict) -> dict:
        with self.lock:
            return self.reports.save_map_project(report_id, map_id, project)

    def report_create_map(
        self, report_id: str, name: str, source: str = "empty"
    ) -> dict:
        session = ReportMapSession(self.reports, report_id, source_map=self.workspaces.map)
        try:
            return session.create(name, source=source)
        finally:
            session.close()

    def report_snapshot(
        self,
        report_id: str,
        block_id: str,
        image: str,
        view: dict | None = None,
        map_revision: int | None = None,
        side: str | None = None,
    ) -> dict:
        from .capture import decode_capture

        capture = decode_capture(image or "", view or {})
        report = self.reports.get(report_id)
        block = next(
            (
                block
                for section in report.get("sections") or []
                for block in section.get("blocks") or []
                if block.get("id") == block_id
            ),
            None,
        )
        if block is None:
            raise KeyError(f"block not found: {block_id}")
        target = block
        asset_key = block_id
        if side in {"left", "right"} and block.get("type") == "comparison":
            target = block.get(side) or {}
            asset_key = f"{block_id}-{side}"
        artifacts = {item["id"]: item for item in report.get("maps") or []}
        artifact = artifacts.get(target.get("map_id"))
        if artifact is None:
            raise ToolInputError("only map blocks can store a snapshot")
        revision = int(artifact.get("revision") or 0)
        if map_revision is not None and int(map_revision) != revision:
            raise ToolInputError("the map changed; refresh the preview before capturing")
        source = self.reports.save_asset(
            report_id, asset_key, capture.image, capture.media_type
        )
        patch = {
            "snapshot": source,
            "snapshot_revision": revision,
            "snapshot_width": capture.width,
            "snapshot_height": capture.height,
            "snapshot_version": uuid.uuid4().hex,
        }
        if view:
            patch["view"] = view
        if side in {"left", "right"} and block.get("type") == "comparison":
            target.update(patch)
            return self.reports.update_block(
                report_id, block_id, {side: target}
            )
        return self.reports.update_block(report_id, block_id, patch)

    def report_chat_submit(self, report_id: str, text: str) -> dict:
        self.reports.get(report_id)
        turn = self.reports.begin_turn(report_id, text)
        self.bus.publish(
            "report_chat",
            {"report_id": report_id, "chat": self.reports.chat(report_id)},
        )
        self.runs.submit(REPORT_PREFIX + report_id)
        return turn

    def report_chat_stop(self, report_id: str) -> bool:
        stopped = self.runs.stop(REPORT_PREFIX + report_id)
        self.jobs.clear_parent(REPORT_PREFIX + report_id)
        return stopped

    def list_prompts(self, limit: int = 20) -> list[dict]:
        with self.lock:
            rows = []
            for cell in self.notebook.cells():
                if cell.get("kind") != "prompt":
                    continue
                output = "".join(
                    item.get("text") or ""
                    for item in cell.get("outputs") or []
                    if item.get("output_type") == "stream"
                )
                rows.append(
                    {
                        "id": cell["id"],
                        "prompt": cell.get("source") or "",
                        "status": cell.get("status"),
                        "output": output[:600],
                        "updated_at": cell.get("updated_at"),
                    }
                )
            return list(reversed(rows))[: max(1, int(limit))]

    def read_prompt(self, cell_id: str) -> dict:
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is None:
                raise KeyError(f"cell not found: {cell_id}")
            steps = [
                {
                    "type": step.get("type"),
                    "name": step.get("name"),
                    "content": step.get("content"),
                }
                for step in cell.get("trace") or []
                if step.get("type") in {"tool_call", "tool_result"}
            ]
            return {
                "id": cell_id,
                "prompt": cell.get("source") or "",
                "status": cell.get("status"),
                "outputs": cell.get("outputs") or [],
                "steps": steps,
                "run_id": cell.get("run_id"),
            }

    def _report_map_changed(self, report_id: str, map_id: str | None) -> None:
        artifact = self.reports.touch_map(report_id, map_id)
        if artifact is not None:
            self.bus.publish(
                "report_map", {"report_id": report_id, "map": artifact}
            )

    def _publish_report_trace(self, report_id: str, turn_id: str, step: dict) -> None:
        self.reports.append_step(report_id, turn_id, step)
        self.bus.publish(
            "report_trace",
            {"report_id": report_id, "turn_id": turn_id, "step": step},
        )

    def _report_runner_hooks(
        self, report_id: str, turn: dict, report_maps: ReportMapSession
    ) -> RunnerHooks:
        turn_id = turn["id"]

        def noop(*args, **kwargs):
            return None

        return RunnerHooks(
            registry=self.services.report_registry,
            agent=lambda: self.services.report_agent,
            plan_store=lambda: self.services.report_plan_store,
            model=lambda: self.settings.get("model", DEFAULT_MODEL),
            settings=lambda: self.settings,
            augment_prompt=lambda source: self.reports.augment_prompt(report_id, source),
            trace_path=lambda _key: self.reports.turn_trace_path(report_id, turn_id),
            publish_trace=lambda _key, step: self._publish_report_trace(
                report_id, turn_id, step
            ),
            conversation_begin=noop,
            conversation_resume=noop,
            conversation_step=noop,
            conversation_result=noop,
            find_recorded_tool=lambda _id: None,
            record_tool_call=lambda _id, _step: {},
            record_tool_result=noop,
            record_agent_response=noop,
            mark_tool_waiting=noop,
            state_version=lambda: self._report_state_version(report_id),
        )

    def _execute_report(self, report_id: str, token) -> None:
        turn = self.reports.active_turn(report_id)
        if turn is None:
            return
        runtime = self.services.runtime
        if runtime is None:
            return
        report_maps = ReportMapSession(
            self.reports, report_id, source_map=self.workspaces.map
        )
        finished: dict = {}
        runtime.services[REPORT_SERVICE] = self.reports
        runtime.services[REPORT_MAPS_SERVICE] = report_maps
        try:
            with self.services.run_scope(
                REPORT_PREFIX + report_id,
                report_id=report_id,
                report_maps=report_maps,
                on_report_map=lambda: self._report_map_changed(
                    report_id, report_maps.active_id
                ),
            ):
                runner = PromptRunner(self._report_runner_hooks(report_id, turn, report_maps))
                outcome = runner.run(
                    REPORT_PREFIX + report_id,
                    turn.get("prompt") or "",
                    [],
                    token=token,
                    history=self.reports.message_history(report_id),
                )
            finished = self.reports.finish_turn(
                report_id,
                turn["id"],
                status=outcome.status,
                output=outcome.output,
                error=outcome.error,
                usage=outcome.usage,
            )
        except Exception as exc:  # keep a failed report run observable in chat
            traceback.print_exc()
            finished = self.reports.finish_turn(
                report_id,
                turn["id"],
                status="error",
                error=str(exc),
            )
        finally:
            report_maps.close()
            runtime.services.pop(REPORT_MAPS_SERVICE, None)
            self.services.flush()
        self.bus.publish(
            "report_chat",
            {"report_id": report_id, "turn": finished, "chat": self.reports.chat(report_id)},
        )
        try:
            self._publish_report(self.reports.ensure_snapshots(report_id))
        except KeyError:
            pass
        self.bus.publish("files", {"files": self.list_files()})


    def unsubscribe(self, subscriber) -> None:
        """Deregister an SSE subscriber."""
        self.bus.unsubscribe(subscriber)

    def complete_capture(
        self,
        capture_id: str,
        token: str,
        *,
        image: str | None = None,
        view: dict | None = None,
        error: str | None = None,
    ) -> bool:
        """Resolve a browser capture request (see ``CaptureBroker``)."""
        return self.capture.complete(
            capture_id, token, image=image, view=view, error=error
        )

    def complete_map_bridge(
        self,
        request_id: str,
        token: str,
        *,
        result: object = None,
        error: str | None = None,
    ) -> bool:
        """Resolve a JSON map query (see ``MapBridgeBroker``)."""
        return self.map_bridge.complete(request_id, token, result=result, error=error)

    def _vision_changed(self) -> None:
        """Publish a probe result and add/remove the image tool accordingly."""
        with self.lock:
            if self.services.bound:
                self.services.sync_vision()
            snapshot = self.vision.snapshot()
        self.bus.publish("vision", snapshot)

    # -- settings --------------------------------------------------------

    def _tool_config(self) -> tuple[dict, str]:
        """Return the effective configuration and where it came from.

        A workspace override is authoritative while it exists; otherwise the
        global configuration applies. This is read on every bind and snapshot,
        so a workspace switch needs no cache invalidation.
        """
        global_config = load_global_tool_config()
        workspace = self.workspaces.workspace
        if workspace is not None:
            stored = load_workspace_tool_config(workspace)
            if stored is not None:
                return stored, "workspace"
        return global_config, "global"

    def effective_tool_config(self) -> dict:
        """Return the configuration the next agent build will use."""
        return self._tool_config()[0]

    def tool_config_payload(self) -> dict:
        """Return both scopes, the effective config, and the UI catalog."""
        with self.lock:
            effective, source = self._tool_config()
            global_config = load_global_tool_config()
            workspace = self.workspaces.workspace
            workspace_config = (
                load_workspace_tool_config(workspace)
                if workspace is not None
                else None
            )
            vision_supported = bool(self.vision.supported)
        return {
            "source": source,
            "global": global_config,
            "workspace": workspace_config,
            "effective": effective,
            **catalog_payload(effective, vision_supported),
        }

    def update_tool_config(self, scope: str, config: dict) -> dict:
        """Persist a Tool Configuration for ``scope`` and rebuild the session.

        Required tools are rejected rather than silently ignored: the UI locks
        them, so a request that disables one is a stale page or a hand-written
        request, and the caller deserves the reason. A workspace save needs an
        open workspace; a global save works with none.
        """
        if scope not in ("global", "workspace"):
            raise ToolInputError(f"unknown tool configuration scope: {scope!r}")
        normalized = normalize_tool_config(config)
        locked = rejected_disables(normalized)
        if locked:
            names = ", ".join(locked)
            raise ToolInputError(f"required tools cannot be disabled: {names}")
        self.runs.wait_idle()
        with self.lock:
            before, before_source = self._tool_config()
            if scope == "global":
                save_global_tool_config(normalized)
            else:
                workspace = self.workspaces.workspace
                if workspace is None:
                    raise ToolInputError(
                        "open a workspace before saving a workspace tool configuration"
                    )
                save_workspace_tool_config(workspace, normalized)
            after, after_source = self._tool_config()
            if (before, before_source) != (after, after_source) and self.services.bound:
                self.services.rebind()
            payload = self.tool_config_payload()
        self.bus.publish(
            "tool_config",
            {"effective": payload["effective"], "source": payload["source"]},
        )
        return payload

    # -- data sources ----------------------------------------------------

    def _data_source_config(self) -> tuple[dict, str]:
        """Return the effective data-source config and where it came from."""
        global_config = load_global_data_source_config()
        workspace = self.workspaces.workspace
        if workspace is not None:
            stored = load_workspace_data_source_config(workspace)
            if stored is not None:
                return stored, "workspace"
        return global_config, "global"

    def _data_source_registry(self) -> DataSourceRegistry:
        """Return the bound registry, or a fresh one before a workspace opens."""
        bound = self.services.data_source_registry
        if bound is not None:
            return bound
        return DataSourceRegistry(
            default_sources(), effective_data_source_config(self.workspaces.workspace)
        )

    def data_sources_payload(self) -> dict:
        """Return both scopes, the effective config, and every source row."""
        with self.lock:
            effective, source = self._data_source_config()
            workspace = self.workspaces.workspace
            workspace_config = (
                load_workspace_data_source_config(workspace)
                if workspace is not None
                else None
            )
            registry = DataSourceRegistry(default_sources(), effective)
            return {
                "source": source,
                "global": load_global_data_source_config(),
                "workspace": workspace_config,
                "effective": effective,
                "categories": registry.categories(),
                "sources": registry.payload(),
            }

    def update_data_source_config(self, scope: str, config: dict) -> dict:
        """Persist enable/disable choices and reconfigure the live registry."""
        if scope not in ("global", "workspace"):
            raise ToolInputError(f"unknown data-source configuration scope: {scope!r}")
        normalized = normalize_data_source_config(config)
        self.runs.wait_idle()
        with self.lock:
            if scope == "global":
                save_global_data_source_config(normalized)
            else:
                workspace = self.workspaces.workspace
                if workspace is None:
                    raise ToolInputError(
                        "open a workspace before saving a workspace data-source configuration"
                    )
                save_workspace_data_source_config(workspace, normalized)
            registry = self.services.data_source_registry
            if registry is not None:
                registry.configure(normalized)
            payload = self.data_sources_payload()
        self.bus.publish(
            "data_sources",
            {"effective": payload["effective"], "source": payload["source"]},
        )
        return payload

    def search_data_source(self, source_id: str, body: dict) -> dict:
        """Run one source query for the registry modal."""
        query = DataQuery(
            text=str(body.get("text") or ""),
            bbox=body.get("bbox"),
            start=body.get("start_date"),
            end=body.get("end_date"),
            limit=int(body.get("limit") or 20),
            cursor=body.get("cursor"),
            filters=body.get("filters") or {},
        )
        service = DataService(self.workspaces.workspace, self._data_source_registry())
        page = service.search(source_id, query)
        return _data_page(source_id, page)

    def _data_source_service(self) -> DataService:
        runtime = self.services.runtime
        workspace = self.workspaces.workspace
        if runtime is None or workspace is None:
            raise ToolInputError("open a workspace before adding or downloading data")
        registry = self.services.data_source_registry or self._data_source_registry()
        return DataService(
            workspace,
            registry,
            map_obj=runtime.map,
            reporter=lambda: runtime.reporter,
            file_url=runtime.file_url,
            notify_files=runtime.events.notify_files,
            notify_map=runtime.events.notify_map,
            record_artifact=runtime.record_artifact,
        )

    def add_data_source_dataset(
        self,
        source_id: str,
        dataset_id: str,
        *,
        asset_id: str | None = None,
        name: str | None = None,
        download: bool = True,
    ) -> dict:
        """Add one searched dataset to the live map from the registry modal."""
        return self._data_source_service().add(
            source_id,
            dataset_id,
            asset_id=asset_id,
            name=name,
            download=download,
        )

    def download_data_source_dataset(
        self,
        source_id: str,
        dataset_id: str,
        *,
        asset_id: str | None = None,
        filename: str | None = None,
    ) -> dict:
        """Download one searched dataset into the workspace from the modal."""
        return self._data_source_service().download(
            source_id,
            dataset_id,
            asset_id=asset_id,
            filename=filename,
        )

    def update_settings(self, patch: dict) -> dict:
        """Merge ``patch`` into settings, persist, and rebuild the agent on change.

        A model change requires a rebuilt agent; theme, dangerous mode, retry
        cap, and recording do not. A failed rebuild rolls the model back, so an
        invalid model string cannot leave the session unusable.
        """
        with self.lock:
            previous_model = self.settings.get("model")
            model_changed = False
            if patch.get("model"):
                candidate = str(patch["model"]).strip()
                if candidate and candidate != previous_model:
                    self.settings["model"] = candidate
                    model_changed = True
            if patch.get("theme") in ("light", "dark"):
                self.settings["theme"] = patch["theme"]
            if patch.get("dangerous_mode") is not None:
                self.settings["dangerous_mode"] = bool(patch["dangerous_mode"])
            if patch.get("max_retries") is not None:
                try:
                    self.settings["max_retries"] = max(1, int(patch["max_retries"]))
                except (TypeError, ValueError):
                    self.settings["max_retries"] = prefs.load_settings()["max_retries"]
            if patch.get("record_agent_steps") is not None:
                self.settings["record_agent_steps"] = bool(patch["record_agent_steps"])
            try:
                if model_changed:
                    validate_model(self.settings["model"])
                self.settings = prefs.save_settings(self.settings)
                if model_changed:
                    self.vision.reconfigure(self.settings["model"])
                if model_changed and self.services.bound:
                    self.services.rebuild_agent()
                    self.services.sync_vision()
            except Exception as exc:  # roll back and surface
                self.settings["model"] = previous_model
                self.settings = prefs.save_settings(self.settings)
                raise ToolInputError(f"could not apply settings: {exc}") from exc
            settings = dict(self.settings)
        self.bus.publish("settings", {"settings": settings})
        return settings

    # -- workspace lifecycle ---------------------------------------------

    def _leave_workspace(self, reason: str) -> None:
        """Drop everything owned by the workspace being left.

        The live map, notebook, and services are per workspace; a pending
        capture/query, a throttled map notification, or a running drone import
        must not leak into the next one.
        """
        reset_bridge()
        self.capture.cancel_all(reason)
        self.map_bridge.cancel_all(reason)
        for stop in self._drone_cancels.values():
            stop.set()
        self._drone_cancels.clear()
        self.services.map_notifier.reset()
        self.jobs.clear()
        self.services.unbind()
        self.conversation.close()
        self.reports.close()

    def _open_conversation(self, workspace) -> None:
        """Open the history index and import trace files it has not seen.

        A corrupt or unwritable file must not make the workspace impossible to
        open; the recall tool then reports the index unavailable.
        """
        try:
            self.conversation.open_at(workspace.conversation_db)
        except (sqlite3.Error, OSError) as exc:
            self.conversation.close()
            print(
                f"spatial-intelligence: conversation index unavailable: {exc}",
                file=sys.stderr,
            )
            return
        try:
            self.conversation.rebuild_missing(workspace.traces)
        except (sqlite3.Error, OSError) as exc:
            print(
                f"spatial-intelligence: conversation index backfill failed: {exc}",
                file=sys.stderr,
            )

    def open_workspace(self, name: str) -> dict:
        """Open a workspace, binding a fresh runtime and agent to it."""
        self.runs.wait_idle()
        with self.lock:
            previous = self.workspaces.name
            # Open first: a missing/unreadable workspace must not tear down the
            # one that is currently open. Re-opening the same workspace leaves
            # the iframe in place, so it skips the teardown.
            workspace = self.workspaces.open(name)
            if name != previous:
                self._leave_workspace("the workspace changed")
            self.notebook.load(workspace)
            self.reports.open(workspace)
            self._open_conversation(workspace)
            self.jobs.clear()
            runtime = self.services.bind(workspace, self.workspaces.map)
            runtime.services[REPORT_SERVICE] = self.reports
            runtime.services[NOTEBOOK_SERVICE] = self
            from ..map.layers import repoint_local_rasters

            repoint_local_rasters(self.workspaces.map, workspace, runtime.file_url)
            return self.snapshot()

    def new_workspace(
        self, name: str, workflow: str = "", params: dict | None = None
    ) -> dict:
        """Create a workspace directory, open it, and seed a workflow's cells.

        The workflow's answers are checked *before* anything is written, so a
        model that cannot do the task or a place name that does not resolve is a
        plain error rather than a directory that has to be rolled back.
        """
        spec = None
        if workflow and workflow != "blank":
            spec = workflows.get(workflow)
            # Renders the prompt (and validates the model and the area of
            # interest) without touching the workspace that does not exist yet.
            workflows.prompt_text(spec, params or {}, verdict=self._model_verdict)
        with self.lock:
            previous = self.workspaces.name
            # `new` refuses an existing name before touching anything, then
            # opens the new directory. Clean up the old state after that switch
            # so a failed creation leaves the current workspace intact.
            self.workspaces.new(name)
            if previous is not None and previous != name:
                self._leave_workspace("the workspace changed")
        try:
            self.open_workspace(name)
            if spec is not None:
                workflows.seed(
                    self.workspaces.workspace,
                    self.notebook,
                    spec,
                    params or {},
                    verdict=self._model_verdict,
                )
                return self.snapshot()
        except Exception:
            with self.lock:
                self.workspaces.close()
                self.notebook.close()
                self.jobs.clear()
                self.services.unbind()
                self.conversation.close()
                self.reports.close()
            # Only ever reached when something failed *after* the directory was
            # created by this call: `new` refuses an existing name, so nothing
            # here can hold a user's work.
            shutil.rmtree(workspace_root(name), ignore_errors=True)
            raise
        return self.snapshot()

    def model_profile(self, model_ref: str, task: str = "") -> dict:
        """Describe one candidate model, for the wizard's up-front check."""
        profile = profiles.resolve(
            model_ref,
            task,
            verdict=self._model_verdict,
            hint=library.option_hint(model_ref),
        )
        answer = profile.as_dict()
        answer["supported"] = profile.supports(task)
        return answer

    def _model_verdict(self, *, ref: str, facts: dict, task: str) -> dict | None:
        """Ask the session's model about a checkpoint its metadata does not describe."""
        return verdict.classify(self.settings.get("model", ""), ref, facts, task)

    def close_workspace(self) -> dict:
        """Close the open workspace and reset the map and notebook."""
        self.runs.wait_idle()
        with self.lock:
            self._leave_workspace("the workspace was closed")
            self.workspaces.close()
            self.notebook.close()
            return self.snapshot()

    def save_workspace(self) -> dict:
        """Persist the notebook and the live map."""
        with self.lock:
            self.notebook.save()
            self.workspaces.save_map()
            return {"ok": True}

    def set_map_project(
        self,
        project: dict,
        *,
        revision: int | None = None,
        workspace: str | None = None,
    ) -> dict:
        """Adopt a project pushed by the browser.

        A push is accepted only when it is based on the current revision; a
        stale push gets the authoritative project back so the tab can catch up.
        """
        with self.lock, MAP_LOCK:
            active = self.workspaces.workspace
            if active is None:
                return {
                    "ok": True,
                    "accepted": False,
                    "no_workspace": True,
                    "workspace": None,
                }
            active_name = active.root.name
            if workspace is not None and workspace != active_name:
                return {
                    "ok": True,
                    "accepted": False,
                    "workspace_mismatch": True,
                    "workspace": active_name,
                }
            current = self.workspaces.map_revision
            if revision is not None and revision != current:
                return {
                    "ok": True,
                    "accepted": False,
                    "workspace": active_name,
                    "revision": current,
                    "project": self.workspaces.project(),
                }
            if project == self.workspaces.project():
                # An echo of the project the browser already has: nothing to
                # adopt, but still make sure the workspace snapshot exists.
                self.workspaces.save_map()
                return {
                    "ok": True,
                    "accepted": True,
                    "workspace": active_name,
                    "revision": current,
                }
            self.workspaces.set_map_project(project)
            event = self._map_event()
            self.bus.publish("map", event)
            return {
                "ok": True,
                "accepted": True,
                "workspace": active_name,
                "revision": event["revision"],
            }

    def _map_event(self) -> dict:
        """Return the SSE map payload for the current workspace."""
        return self.workspaces.map_state()

    # -- cells -----------------------------------------------------------

    def add_cell(self, kind: str, source: str = "", index: int | None = None) -> dict:
        """Add a cell and return the new snapshot."""
        with self.lock:
            self.notebook.add(kind, source, index)
            return self.snapshot()

    def update_cell(self, cell_id: str, source: str) -> dict:
        """Replace a cell's source and return the new snapshot."""
        with self.lock:
            self.notebook.update_source(cell_id, source)
            return self.snapshot()

    def delete_cell(self, cell_id: str) -> dict:
        """Delete a cell, its provenance, its traces, and its progress jobs.

        Idempotent: a stale tab that deletes the same cell twice gets the current
        snapshot instead of a 404. Every deletion is broadcast so other tabs drop
        the row without waiting for a reload.
        """
        with self.lock:
            if self.notebook.find_or_none(cell_id) is None:
                return self.snapshot()
            self.notebook.delete(cell_id)
            self.conversation.forget_cell(cell_id)
            self.jobs.clear_parent(cell_id)
            self.bus.publish("cell_deleted", {"id": cell_id})
            return self.snapshot()

    def move_cell(self, cell_id: str, index: int) -> dict:
        """Reorder a cell and return the new snapshot."""
        with self.lock:
            self.notebook.move(cell_id, index)
            return self.snapshot()

    # -- running ---------------------------------------------------------

    def run_cell(self, cell_id: str) -> None:
        """Reset a cell and queue it for execution."""
        with self.lock:
            # The whole reset cell goes out, not a patch: the browser repaints
            # this cell from the event, so the previous run's output and trace
            # cannot survive into the new one.
            cell = self.notebook.begin_run(cell_id)
            # A fresh run replaces the cell's trace, so it replaces its indexed
            # rows too. The runner indexes the new prompt when it starts.
            self.conversation.forget_cell(cell_id)
            self.jobs.clear_parent(cell_id)
            self.bus.publish("cell", cell)
        self.runs.submit(cell_id)

    def run_all(self) -> None:
        """Queue every runnable cell, in order."""
        with self.lock:
            runnable = [
                cell["id"] for cell in self.notebook.cells() if cell["kind"] in RUNNABLE_KINDS
            ]
        for cell_id in runnable:
            self.run_cell(cell_id)

    def stop_cell(self, cell_id: str) -> bool:
        """Cancel a running or queued cell."""
        stopped = self.runs.stop(cell_id)
        if stopped:
            self.jobs.clear_parent(cell_id)
        return stopped

    # -- interactions ----------------------------------------------------

    def respond_interaction(self, cell_id: str, interaction_id: str, answers: dict) -> None:
        """Resume a paused prompt with the user's answers."""
        with self.lock:
            trace_path = self.notebook.trace_path(cell_id)
            from ..workspace import traces

            messages = traces.read_messages(trace_path) if trace_path is not None else []
            cell, payload = self.notebook.prepare_resume(
                cell_id, interaction_id, answers, messages=messages
            )
            self.jobs.clear_parent(cell_id)
            self.bus.publish("cell", cell)
        self.runs.submit(cell_id, resume=payload)

    def cancel_interaction(self, cell_id: str, interaction_id: str) -> None:
        """Stop a prompt that is paused for input."""
        self.runs.stop(cell_id)
        with self.lock:
            cell = self.notebook.cancel_interaction(cell_id, interaction_id)
            self.bus.publish("cell", cell)

    # -- imports ---------------------------------------------------------

    def import_local(self, uploaded: list[tuple[str, bytes]]) -> dict:
        """Copy uploaded files into the workspace ``data/`` folder."""
        with self.lock:
            workspace = self._require_workspace()
            imported: list[str] = []
            for filename, data in uploaded:
                if not filename:
                    raise ToolInputError("empty filename")
                dest = workspace.resolve_under(workspace.data, filename)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                imported.append(workspace.relative(dest))
            self.bus.publish("files", {"files": self.list_files()})
            return {"imported": imported}

    def import_url(self, url: str, filename: str | None = None) -> dict:
        """Download a URL into the workspace ``data/`` folder."""
        from ..workspace.files import download_file, filename_from_url

        with self.lock:
            workspace = self._require_workspace()
            name = filename or filename_from_url(url)
            job = self.jobs.reporter().job("download", name, unit="bytes")
        # The network transfer must not hold the session lock: a slow download
        # would otherwise block /api/state and every other request for its whole
        # duration (and make a URL served by this same app deadlock).
        with job:
            path = download_file(workspace, url, name, job=job)
            relative = workspace.relative(path)
            job.done(artifact=relative)
        with self.lock:
            self.bus.publish("files", {"files": self.list_files()})
            return {"path": relative}

    def detect_drone_files(self, paths: list[str]) -> dict:
        """List drone photos and georeferenced rasters in a selection."""
        with self.lock:
            workspace = self._require_workspace()
        from ..geo import drone

        return drone.detect_files(workspace, paths)

    def import_drone_files(self, paths: list[str], orthorectify: bool = False) -> dict:
        """Add detected drone files to the live GeoLibre map.

        Detection, COG conversion, and orthorectification run outside the
        session/map locks so a long run does not stall state polling; only the
        final layer insertion is serialized. A workspace switch during the run
        aborts instead of adding layers to the wrong map.
        """
        from ..geo import drone
        from ..geo import orthorectify as ortho_service
        from ..geo import raster as raster_ops

        with self.lock:
            workspace = self._require_workspace()
            if self.services.runtime is None:
                raise ToolInputError("no workspace open")

        detected = drone.detect_files(workspace, paths)
        prepared = None
        stop: threading.Event | None = None
        if orthorectify:
            status = detected["orthorectify"]
            if not status.get("available"):
                raise ToolInputError(
                    status.get("reason") or "this selection cannot be orthorectified"
                )
            job = self.jobs.reporter().job(
                "drone.orthorectify",
                f"Orthorectify {status['photos']} photo(s)",
                unit="frames",
                total=status["photos"] or None,
            )
            stop = threading.Event()
            with self.lock:
                self._drone_cancels[job.id] = stop
            try:
                prepared = ortho_service.prepare_orthomosaic(
                    workspace,
                    paths,
                    detected=detected,
                    progress=lambda index, total, detail: job.progress(
                        index, total=total, detail=detail
                    ),
                    cancelled=stop.is_set,
                )
            except Exception as exc:
                if stop.is_set():
                    job.cancel(detail="cancelled by user")
                    raise ToolInputError("orthorectification cancelled") from None
                job.fail(exc)
                raise
            else:
                job.done(artifact=prepared["path"])
            finally:
                with self.lock:
                    self._drone_cancels.pop(job.id, None)

        # Conversion is slow and writes only to results/; keep it out of the
        # lock so the map and /api/state stay responsive.
        for record in detected["files"]:
            if record["kind"] == "raster":
                raster_ops.to_cog_if_needed(workspace, record["path"])

        with self.lock:
            if self.workspaces.workspace is not workspace:
                raise ToolInputError(
                    "the workspace changed while the import was running; nothing was added"
                )
            if stop is not None and stop.is_set():
                raise ToolInputError("orthorectification cancelled")
            runtime = self.services.runtime
            if runtime is None:
                raise ToolInputError("no workspace open")
            with MAP_LOCK:
                result = drone.import_files(
                    workspace,
                    self.workspaces.map,
                    runtime.file_url,
                    paths,
                    orthorectify=orthorectify,
                    prepared=prepared,
                    detected=detected,
                )
                if result["layers"]:
                    self.workspaces.bump_map_revision()
                    self.bus.publish("map", self._map_event())
                    self.bus.publish("files", {"files": self.list_files()})
                return result

    def cancel_drone_import(self, job_id: str) -> dict:
        """Ask a running orthorectification job to stop between frames."""
        with self.lock:
            stop = self._drone_cancels.get(job_id)
            if stop is None:
                raise KeyError(f"no running drone import with id {job_id!r}")
            stop.set()
        return {"cancelled": True}

    def delete_file(self, path: str) -> dict:
        """Delete a user file and drop any map layer that served it."""
        from ..map.layers import remove_local_sources
        from ..workspace import files as fileops

        with self.lock, MAP_LOCK:
            workspace = self._require_workspace()
            relative = fileops.delete_file(workspace, path)
            removed = remove_local_sources(self.workspaces.map, workspace, relative)
            if removed:
                self.workspaces.save_map()
                self.workspaces.bump_map_revision()
                self.bus.publish("map", self._map_event())
            self.bus.publish("files", {"files": self.list_files()})
            return self.snapshot()

    def rename_file(self, path: str, name: str) -> dict:
        """Rename a user file and re-point the layers that served it."""
        from ..map.layers import rename_local_sources
        from ..workspace import files as fileops

        with self.lock, MAP_LOCK:
            workspace = self._require_workspace()
            old_rel, new_rel = fileops.rename_file(workspace, path, name)
            changed = 0
            runtime = self.services.runtime
            if runtime is not None and old_rel != new_rel:
                changed = rename_local_sources(
                    self.workspaces.map, workspace, old_rel, new_rel, runtime.file_url
                )
            if changed:
                self.workspaces.save_map()
                self.workspaces.bump_map_revision()
                self.bus.publish("map", self._map_event())
            self.bus.publish("files", {"files": self.list_files()})
            return self.snapshot()

    def list_files(self) -> list[str]:
        """List workspace files."""
        with self.lock:
            return self.workspaces.list_files()

    # -- run worker ------------------------------------------------------

    def _start_worker(self) -> None:
        self._worker = threading.Thread(
            target=self._worker_loop, name="spatial-intelligence-run-worker", daemon=True
        )
        self._worker.start()

    def stop_worker(self, timeout: float | None = None) -> bool:
        """Stop the run worker and wait for it to leave, if one is running.

        The server does not need this while it serves, but every other owner
        does: a stopped worker is what makes it safe to delete or replace the
        workspace tree, and it stops a process from accumulating one idle thread
        per opened session. Idempotent, so a caller may stop an already-stopped
        state.

        ``timeout`` bounds the wait for the queue to drain and for the thread to
        leave, and returning ``False`` says it was still busy. The server passes
        a bound because it calls this from the lifespan shutdown, which uvicorn
        awaits without one: an unbounded wait would make the first Ctrl+C hang
        until a queued batch finished. The sentinel is queued either way, so a
        worker that outlasts the bound still leaves once its cell ends.
        """
        worker = self._worker
        if worker is None:
            self.conversation.close()
            return True
        self.runs.wait_idle(timeout)
        self.runs.shutdown()
        worker.join(timeout)
        if worker.is_alive():
            return False
        self._worker = None
        self.conversation.close()
        return True

    def _worker_loop(self) -> None:
        while True:
            cell_id = self.runs.take()
            if cell_id is None:  # the queue was shut down
                return
            try:
                token = self.runs.start(cell_id)
                if token is None:
                    continue  # cancelled before it started
                resume = self.runs.resume_payload(cell_id)
                self._execute(cell_id, token, resume)
            except Exception:  # a run must never kill the worker
                traceback.print_exc()
            finally:
                self.runs.finish(cell_id)
                self.runs.task_done()

    def _execute(self, cell_id: str, token, resume: dict | None) -> None:
        if cell_id.startswith(REPORT_PREFIX):
            self._execute_report(cell_id[len(REPORT_PREFIX):], token)
            return
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is None:
                return
            kind = cell["kind"]
            source = cell["source"]
            # Every execution attempt counts, including a resumed one.
            cell["execution_count"] = (cell.get("execution_count") or 0) + 1
        if kind == "prompt":
            self.bus.publish("running", {"cell_id": cell_id})
        try:
            with self.services.run_scope(cell_id) as runtime:
                if kind == "python":
                    self._execute_python(cell_id, source, runtime)
                else:
                    self._execute_prompt(cell_id, source, token, resume, runtime)
        finally:
            if kind == "prompt":
                self.bus.publish("running", {"cell_id": None})
            with self.lock:
                cell = self.notebook.find_or_none(cell_id)
                if cell is not None:
                    self.notebook.save()
                    self.bus.publish("cell", cell)
            self.services.flush()
            self.bus.publish("map", self._map_event())
            self.bus.publish("files", {"files": self.list_files()})

    def _execute_python(self, cell_id: str, source: str, runtime: ToolRuntime) -> None:
        # The cell shows the FULL output (the tool's return value is only the
        # bounded preview the model sees); `inspect_output` pages it later.
        executor = self.services.python_executor(runtime)
        failed = False
        try:
            with bind(runtime):
                executor.run(source)
            output = executor.output.text
        except Exception as exc:  # surface a crash in the cell output
            output = f"ERROR: {exc}"
            failed = True
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is not None:
                self.notebook.apply_python_result(cell_id, output, failed=failed)

    def _execute_prompt(
        self,
        cell_id: str,
        source: str,
        token,
        resume: dict | None,
        runtime: ToolRuntime,
    ) -> None:
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is None:
                return
            # The runner streams into the cell's own list. The snapshot serves
            # these very cell dicts, so a browser that reloads mid-run rebuilds
            # the whole trace instead of only the steps published after it
            # reconnected.
            trace_steps = list(cell.get("trace", [])) if resume else []
            cell["trace"] = trace_steps
        runner = PromptRunner(self._runner_hooks())
        with bind(runtime):
            outcome = runner.run(cell_id, source, trace_steps, token=token, resume=resume)
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is None:
                return
            cell["trace"] = trace_steps
            self.notebook.apply_outcome(cell_id, outcome)

    def _runner_hooks(self) -> RunnerHooks:
        return RunnerHooks(
            registry=self.services.registry,
            agent=lambda: self.services.agent,
            plan_store=lambda: self.services.plan_store,
            model=lambda: self.settings.get("model", DEFAULT_MODEL),
            settings=lambda: self.settings,
            augment_prompt=self._augment_prompt,
            trace_path=self.notebook.trace_path,
            publish_trace=lambda cell_id, step: self.bus.publish(
                "trace", {"id": cell_id, "step": step}
            ),
            conversation_begin=self._conversation_begin,
            conversation_resume=self._conversation_resume,
            conversation_step=self._conversation_step,
            conversation_result=self._conversation_result,
            find_recorded_tool=self.notebook.find_recorded_tool,
            record_tool_call=self.notebook.record_tool_call,
            record_tool_result=self.notebook.record_tool_result,
            record_agent_response=self.notebook.record_agent_response,
            mark_tool_waiting=self.notebook.mark_tool_waiting,
            state_version=self._state_version,
        )

    def _state_version(self) -> tuple:
        """Fingerprint workspace/map state so retries know whether a tool mutated."""
        workspace = self.workspaces.workspace
        return (
            self.workspaces.map_revision,
            workspace.state_token() if workspace is not None else None,
        )

    def _report_state_version(self, report_id: str) -> tuple:
        """Fingerprint report, report-map, and workspace state for retry safety."""
        workspace = self.workspaces.workspace
        try:
            revision = int(self.reports.get(report_id).get("revision", 0))
        except Exception:  # noqa: BLE001 - a missing report cannot be replayed safely
            revision = None
        return (
            self.workspaces.map_revision,
            revision,
            workspace.state_token() if workspace is not None else None,
        )

    # -- conversation history --------------------------------------------

    def _conversation_begin(self, cell_id: str, run_id: str, prompt: str) -> None:
        """Index a run's prompt, unless the cell was deleted in the meantime."""
        with self.lock:
            if self.notebook.find_or_none(cell_id) is None:
                return
            self.conversation.begin_run(cell_id, run_id, prompt)

    def _conversation_resume(self, cell_id: str, run_id: str, answers: dict) -> None:
        """Index a resumed run's answers as its prompt."""
        with self.lock:
            if self.notebook.find_or_none(cell_id) is None:
                return
            self.conversation.index_resume(cell_id, run_id, answers)

    def _conversation_step(self, cell_id: str, step: dict, step_index: int) -> None:
        """Index one streamed tool call or result next to its trace step."""
        with self.lock:
            if self.notebook.find_or_none(cell_id) is None:
                return
            self.conversation.index_step(cell_id, step, step_index)

    def _conversation_result(
        self,
        cell_id: str,
        status: str,
        output: str | None,
        error: str | None,
    ) -> None:
        """Index a finished run's answer or failure."""
        with self.lock:
            if self.notebook.find_or_none(cell_id) is None:
                return
            self.conversation.index_result(cell_id, status, output, error)

    def _publish_recall(self, cell_id: str | None, payload: dict) -> None:
        """Append a history-recall step to the running cell's trace."""
        if not cell_id:
            return
        with self.lock:
            cell = self.notebook.find_or_none(cell_id)
            if cell is None:
                return
            step = {"type": "recall", "id": new_id(), **payload}
            trace = cell.setdefault("trace", [])
            trace.append(step)
            path = self.notebook.trace_path(cell_id)
            if path is not None:
                traces.append_step(path, step)
            self.bus.publish("trace", {"id": cell_id, "step": step})

    # -- helpers ---------------------------------------------------------

    def _trace_length(self, cell_id: str) -> int:
        """How many steps ``cell_id`` has published (where its next job starts)."""
        cell = self.notebook.find_or_none(cell_id)
        return len(cell.get("trace") or []) if cell is not None else 0

    def _augment_prompt(self, source: str) -> str:
        """Prepend the ``data/`` listing to the current user turn."""
        workspace = self.workspaces.workspace
        if workspace is None:
            return source
        files = workspace.list_files("data")
        if not files:
            return source
        listing = "\n".join(f"- {name}" for name in files)
        context = (
            "Files currently available in the workspace data/ folder "
            "(imported inputs the user may refer to):\n" + listing
        )
        return context + "\n\n" + source

    def _require_workspace(self):
        workspace = self.workspaces.workspace
        if workspace is None:
            raise ToolInputError("no workspace open")
        return workspace


def _data_page(source_id: str, page) -> dict:
    """Serialize a SearchPage with the stable key the modal sends back."""
    return {
        "source": source_id,
        "total": page.total,
        "next_cursor": page.next_cursor,
        "datasets": [
            {**dataset.as_dict(), "key": dataset.key} for dataset in page.datasets
        ],
    }
