"""Reports: store, isolated map artifacts, HTTP surface, and agent chat."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest

from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ToolCallPart
from PIL import Image
from starlette.testclient import TestClient

from spatial_intelligence.contracts.errors import ToolInputError
from spatial_intelligence.map.document import create_map, persist_to
from spatial_intelligence.map import layers as layerops
from spatial_intelligence.reports import ReportStore
from spatial_intelligence.reports.maps import ReportMapSession
from spatial_intelligence.reports.static_map import render_project
from spatial_intelligence.server import deps
from spatial_intelligence.server.app import create_app
from spatial_intelligence.session.app_state import AppState
from spatial_intelligence.workspace import Workspace

from .support import Fails, TurnScript, scripted


class ReportStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Workspace(self._tmp.name).create()
        self.store = ReportStore()
        self.store.open(self.workspace)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def test_report_document_lifecycle(self):
        report = self.store.create("Flood impact")
        self.assertEqual(report["sections"], [])
        self.assertEqual(self.store.list()[0]["title"], "Flood impact")

        section = self.store.add_section(report["id"], "Findings", "numbers")
        block = self.store.add_block(
            report["id"], section["id"], {"type": "markdown", "text": "Hello"}
        )
        self.assertEqual(self.store.get(report["id"])["title"], "Flood impact")
        self.store.update_block(report["id"], block["id"], {"text": "Changed"})
        self.assertEqual(
            self.store.get(report["id"])["sections"][-1]["blocks"][0]["text"], "Changed"
        )

        copy = self.store.duplicate(report["id"])
        self.assertNotEqual(copy["id"], report["id"])
        self.assertEqual(copy["sections"][-1]["blocks"][0]["text"], "Changed")

        self.store.delete(copy["id"])
        self.assertFalse(self.store.exists(copy["id"]))

    def test_map_artifact_reference_and_delete_guard(self):
        report = self.store.create("Maps")
        artifact = self.store.create_map(report["id"], "Flood", {"layers": []})
        section = self.store.add_section(report["id"], "Findings")
        block = self.store.add_map_reference(
            report["id"], section["id"], artifact["id"], caption="Extent"
        )
        self.assertEqual(block["map_id"], artifact["id"])
        with self.assertRaises(ToolInputError):
            self.store.delete_map(report["id"], artifact["id"])
        self.store.delete_block(report["id"], block["id"])
        self.store.delete_map(report["id"], artifact["id"])
        self.assertEqual(self.store.get(report["id"])["maps"], [])

    def test_chat_turns_and_trace_round_trip(self):
        report = self.store.create("Chat")
        turn = self.store.begin_turn(report["id"], "Start")
        with self.assertRaises(ToolInputError):
            self.store.begin_turn(report["id"], "Second")
        self.store.append_step(report["id"], turn["id"], {"type": "text", "content": "a"})
        self.store.finish_turn(report["id"], turn["id"], status="done", output="Answer")
        chat = self.store.chat(report["id"])
        self.assertEqual([item["role"] for item in chat["turns"]], ["user", "assistant"])
        self.assertEqual(chat["turns"][-1]["output"], "Answer")


class ReportMapIsolationTests(unittest.TestCase):
    def test_layer_mutations_never_touch_the_notebook_map(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            workspace = Workspace(tmp.name).create()
            store = ReportStore()
            store.open(workspace)
            report = store.create("Isolation")
            main = create_map(workspace)
            before = main.to_project()
            session = ReportMapSession(store, report["id"], source_map=main)
            artifact = session.create("Flood", source="notebook")
            with persist_to(lambda: session.persist_path):
                layerops.add_basemap(workspace, session.active_map, "esri_world_imagery")
            self.assertEqual(main.to_project(), before)
            stored = store.map_project(report["id"], artifact["id"])
            self.assertEqual(len(stored["layers"]), 1)
            self.assertFalse((workspace.maps / "current.geolibre.json").exists())
            session.close()
            store.close()
        finally:
            tmp.cleanup()


class StaticMapTests(unittest.TestCase):
    def test_local_raster_renders_a_png_without_the_browser(self):
        import numpy as np
        import rasterio

        tmp = tempfile.TemporaryDirectory()
        try:
            workspace = Workspace(tmp.name).create()
            raster = workspace.data / "sample.tif"
            with rasterio.open(
                raster,
                "w",
                driver="GTiff",
                width=20,
                height=20,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=rasterio.transform.from_bounds(0, 0, 1, 1, 20, 20),
            ) as dataset:
                dataset.write(np.linspace(0, 1, 400).reshape(20, 20), 1)
            project = {
                "mapView": {"bbox": [-180, -90, 180, 90]},
                "layers": [
                    {
                        "type": "cog",
                        "visible": True,
                        "source": {"url": "http://invalid/data/sample.tif"},
                        "metadata": {
                            "geoaiSourcePath": "data/sample.tif",
                            "bounds": [0, 0, 1, 1],
                            "rasterState": {"bands": [1], "colormap": "viridis"},
                        },
                    }
                ],
            }
            payload = render_project(project, workspace.root)
            self.assertTrue(payload.startswith(b"\x89PNG"))
        finally:
            tmp.cleanup()


class DisplayCopyTests(unittest.TestCase):
    def test_large_three_band_raster_is_downsampled_for_the_browser(self):
        import numpy as np
        import rasterio
        from unittest import mock

        from spatial_intelligence.geo import raster as raster_ops

        tmp = tempfile.TemporaryDirectory()
        try:
            workspace = Workspace(tmp.name).create()
            source = workspace.data / "large.tif"
            with rasterio.open(
                source,
                "w",
                driver="GTiff",
                width=40,
                height=20,
                count=3,
                dtype="uint8",
                crs="EPSG:4326",
                transform=rasterio.transform.from_bounds(0, 0, 1, 1, 40, 20),
            ) as dataset:
                dataset.write(np.ones((3, 20, 40), dtype="uint8") * 100)
            with mock.patch.object(raster_ops, "MAX_DISPLAY_DIM", 20):
                target = raster_ops.rgb_display_copy(
                    workspace, "data/large.tif", [1, 2, 3]
                )
            self.assertIsNotNone(target)
            with rasterio.open(target) as dataset:
                self.assertEqual((dataset.width, dataset.height), (20, 10))
        finally:
            tmp.cleanup()


class ReportApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("GEOAI_HOME")
        os.environ["GEOAI_HOME"] = self._tmp.name
        deps.close_app_state()
        self.client = TestClient(create_app())

    def tearDown(self):
        deps.close_app_state()
        if self._previous_home is None:
            os.environ.pop("GEOAI_HOME", None)
        else:
            os.environ["GEOAI_HOME"] = self._previous_home
        self._tmp.cleanup()

    def test_report_routes_and_static_export(self):
        self.assertEqual(self.client.get("/api/state").json()["reports"], [])
        self.assertEqual(
            self.client.post("/api/workspace/new", json={"name": "demo"}).status_code, 200
        )
        response = self.client.post(
            "/api/reports", json={"title": "Flood", "seed_map": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        report_id = report["id"]

        page = self.client.get("/reports/" + report_id)
        self.assertEqual(page.status_code, 200)
        self.assertIn("report-main.js", page.text)

        payload = self.client.get("/api/reports/" + report_id).json()
        self.assertEqual(payload["report"]["id"], report_id)
        self.assertIn("maps", payload["report"])

        section = self.client.post(
            "/api/reports/" + report_id + "/sections", json={"title": "Findings"}
        ).json()
        map_block = self.client.post(
            "/api/reports/" + report_id + "/sections/" + section["id"] + "/blocks",
            json={
                "type": "map",
                "map_id": report["maps"][0]["id"],
                "caption": "Extent",
                "span": "full",
            },
        ).json()

        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
        image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        saved = self.client.post(
            "/api/reports/" + report_id + "/blocks/" + map_block["id"] + "/snapshot",
            json={"image": image, "view": {"center": [1, 2], "zoom": 4}, "map_revision": 1},
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertTrue(saved.json()["snapshot"].endswith(".png"))
        self.client.post(
            "/api/reports/" + report_id + "/sections/" + section["id"] + "/blocks",
            json={
                "type": "kpis",
                "span": "full",
                "items": [{"label": "Coverage", "value": "34.47", "unit": "km²"}],
            },
        )

        html = self.client.get("/api/reports/" + report_id + "/export.html")
        self.assertEqual(html.status_code, 200)
        self.assertNotIn("<iframe", html.text)
        self.assertIn("data:image/png;base64,", html.text)
        self.assertIn('class="report-section-head"', html.text)
        self.assertIn('class="report-block span-full type-map"', html.text)
        self.assertIn('class="report-block span-full type-kpis"', html.text)
        self.assertIn('class="kpi-grid"', html.text)
        docx = self.client.get("/api/reports/" + report_id + "/export.docx")
        self.assertEqual(docx.status_code, 200)
        self.assertTrue(docx.content.startswith(b"PK"))
        pdf = self.client.get("/api/reports/" + report_id + "/export.pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))


class ReportAgentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._previous_home = os.environ.get("GEOAI_HOME")
        os.environ["GEOAI_HOME"] = self._tmp.name
        self.state = AppState(
            settings={
                "model": scripted(ToolCallPart("report_read", {}), final="Draft ready."),
                "theme": "light",
                "dangerous_mode": False,
                "max_retries": 1,
                "record_agent_steps": True,
            },
            worker=True,
        )
        self.state.open_workspace("report-agent")

    def tearDown(self):
        self.assertTrue(self.state.stop_worker(30))
        if self._previous_home is None:
            os.environ.pop("GEOAI_HOME", None)
        else:
            os.environ["GEOAI_HOME"] = self._previous_home
        self._tmp.cleanup()

    def test_report_agent_retries_after_read_only_python_failure(self):
        self.assertTrue(self.state.stop_worker(30))
        script = TurnScript(
            ToolCallPart("run_python", {"code": "print('ok')"}),
            Fails(ModelHTTPError(503, "test-model")),
            final="Report drafted after retry.",
        )
        self.state = AppState(
            settings={
                "model": script.model,
                "theme": "light",
                "dangerous_mode": False,
                "max_retries": 2,
                "record_agent_steps": True,
            },
            worker=True,
        )
        self.state.open_workspace("report-agent-retry")
        report = self.state.report_create("Retry report", brief="Draft it")
        self.state.report_chat_submit(report["id"], "Draft this report")
        self.assertTrue(self.state.runs.wait_idle(60))
        chat = self.state.reports.chat(report["id"])

        self.assertEqual(chat["turns"][-1]["status"], "done")
        self.assertEqual(chat["turns"][-1]["output"], "Report drafted after retry.")
        self.assertEqual(script.requests, 3)

    def test_report_chat_runs_the_report_agent_and_persists_the_turn(self):
        report = self.state.report_create("Agent report", brief="Draft it")
        turn = self.state.report_chat_submit(report["id"], "Draft this report")
        self.assertEqual(turn["status"], "running")
        self.assertTrue(self.state.runs.wait_idle(60))
        chat = self.state.reports.chat(report["id"])
        self.assertEqual(chat["turns"][-1]["status"], "done")
        self.assertEqual(chat["turns"][-1]["output"], "Draft ready.")
        self.assertTrue(
            (self.state.workspaces.workspace.reports / report["id"] / "chat").is_dir()
        )
