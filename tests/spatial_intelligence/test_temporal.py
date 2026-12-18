"""Temporal helpers, inventory, and GeoLibre Time Slider bindings."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from spatial_intelligence.contracts.errors import ToolInputError
from spatial_intelligence.geo.temporal_scan import scan_temporal
from spatial_intelligence.map import document
from spatial_intelligence.map import layers as layerops
from spatial_intelligence.map import temporal
from spatial_intelligence.workspace import Workspace


class TemporalTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Workspace(Path(self._tmp.name) / "workspace").create()
        self.map = document.create_map(self.workspace)

    def write_raster(self, relative: str, value: float = 1.0) -> str:
        path = self.workspace.resolve(relative, write=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=4,
            height=3,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(0, 1, 0.25, 0.25),
        ) as dataset:
            dataset.write(np.full((1, 3, 4), value, dtype="float32"))
        return relative

    def write_geojson(
        self, relative: str, features: list[dict], crs: dict | None = None
    ) -> str:
        path = self.workspace.resolve(relative, write=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        collection = {"type": "FeatureCollection", "features": features}
        if crs is not None:
            collection["crs"] = crs
        path.write_text(json.dumps(collection), encoding="utf-8")
        return relative

    def snapshot(self) -> dict:
        return json.loads(
            document.snapshot_path(self.workspace).read_text(encoding="utf-8")
        )

    def layer(self, layer_id: str, project: dict | None = None) -> dict:
        project = project or self.map.project
        return next(layer for layer in project["layers"] if layer["id"] == layer_id)


def point(timestamp: str) -> dict:
    return {
        "type": "Feature",
        "properties": {"name": "obs", "timestamp": timestamp},
        "geometry": {"type": "Point", "coordinates": [85.3, 27.7]},
    }


class TemporalHelperTests(unittest.TestCase):
    def test_timestamps_and_granularity_match_geolibre(self):
        stamp, kind = temporal.parse_time_value("2026-01-15")
        self.assertEqual(kind, "isoDate")
        self.assertEqual(
            datetime.fromtimestamp(stamp / 1000, tz=timezone.utc).date().isoformat(),
            "2026-01-15",
        )
        self.assertEqual(temporal.parse_time_value(1_767_225_600_000)[1], "epochMs")
        self.assertEqual(temporal.parse_time_value(1_767_225_600)[1], "epochS")
        self.assertEqual(temporal.parse_time_value(2026)[1], "year")
        self.assertEqual(temporal.granularity_for_span(3_600_000), "hour")
        self.assertEqual(temporal.granularity_for_span(2 * 86_400_000), "hour")
        self.assertEqual(temporal.granularity_for_span(3 * 86_400_000), "day")
        self.assertEqual(temporal.granularity_for_span(120 * 86_400_000), "day")
        self.assertEqual(temporal.granularity_for_span(121 * 86_400_000), "month")

    def test_binding_uses_one_timestamp_form_and_rejects_mixed_values(self):
        binding = temporal.build_binding(
            [point("2026-01-01T00:00:00Z"), point("2026-01-20T00:00:00Z")],
            "timestamp",
            window_before=1,
            window_after=2,
            cumulative=True,
        )
        self.assertEqual(binding["valueKind"], "isoDateTime")
        self.assertEqual(binding["granularity"], "day")
        self.assertEqual(binding["window"], {"unit": "day", "before": 1, "after": 2})
        self.assertTrue(binding["cumulative"])

        with self.assertRaises(ToolInputError) as caught:
            temporal.build_binding(
                [point("2026-01-01"), point("2026-01-02T00:00:00Z")],
                "timestamp",
            )
        self.assertIn("mixes", str(caught.exception))

    def test_binding_rejects_a_zero_width_window(self):
        with self.assertRaises(ToolInputError) as caught:
            temporal.build_binding(
                [point("2026-01-01T00:00:00Z")],
                "timestamp",
                window_before=0,
                window_after=0,
            )
        self.assertIn("window_after must be at least 1", str(caught.exception))

    def test_month_binding_aligns_bounds_to_month_starts(self):
        binding = temporal.build_binding(
            [point("2026-01-22T05:25:15Z"), point("2026-10-29T05:25:20Z")],
            "timestamp",
            granularity="month",
            window_before=0,
            window_after=1,
        )
        state = temporal.slider_state(binding)

        self.assertEqual(temporal.format_time(binding["min"], "month"), "2026-01-01")
        self.assertEqual(temporal.format_time(binding["max"], "month"), "2026-10-01")
        self.assertEqual(state["startDate"], "2026-01-01")
        self.assertEqual(state["endDate"], "2026-10-01")
        self.assertEqual(state["currentDate"], "2026-01-01")
        self.assertEqual(state["interval"], 1)


class TemporalInventoryTests(TemporalTestCase):
    def test_inventory_finds_dated_rasters_stac_items_and_vector_columns(self):
        self.write_raster("data/scene_2026-01-01.tif")
        self.write_raster("data/no_date.tif")
        self.write_geojson(
            "data/observations.geojson",
            [point("2026-01-01T00:00:00Z"), point("2026-01-10T00:00:00Z")],
        )
        stac = {
            "type": "Feature",
            "stac_version": "1.0.0",
            "properties": {"datetime": "2026-02-01T10:30:00Z"},
            "assets": {
                "visual": {
                    "href": "https://example.com/scene.tif",
                    "media_type": "image/tiff",
                    "roles": ["visual"],
                }
            },
        }
        path = self.workspace.resolve("data/item.json", write=True)
        path.write_text(json.dumps(stac), encoding="utf-8")

        found = scan_temporal(self.workspace)

        self.assertEqual(
            found["rasters"],
            [
                {
                    "path": "data/scene_2026-01-01.tif",
                    "timestamp": "2026-01-01",
                    "source": "filename",
                }
            ],
        )
        self.assertEqual(found["stac_items"][0]["datetime"], "2026-02-01T10:30:00Z")
        self.assertEqual(found["stac_items"][0]["assets"][0]["id"], "visual")
        self.assertEqual(found["vectors"][0]["path"], "data/observations.geojson")
        column = found["vectors"][0]["time_columns"][0]
        self.assertEqual(column["property"], "timestamp")
        self.assertEqual(column["valueKind"], "isoDateTime")
        self.assertIn("data/no_date.tif", [item["path"] for item in found["skipped"]])


class TemporalLayerTests(TemporalTestCase):
    def test_add_temporal_layer_binds_metadata_and_slider_state(self):
        source = self.write_geojson(
            "data/observations.geojson",
            [
                point("2026-01-01T00:00:00Z"),
                point("2026-01-10T00:00:00Z"),
                point("2026-01-20T00:00:00Z"),
            ],
        )

        result = layerops.add_temporal_layer(
            self.workspace,
            self.map,
            source,
            "Observations",
            window_before=1,
            window_after=1,
            cumulative=True,
        )

        layer = self.layer(result["layerId"])
        self.assertEqual(layer["metadata"]["timeBinding"], result["binding"])
        self.assertEqual(result["granularity"], "day")
        self.assertEqual(result["timeRange"], {"start": "2026-01-01", "end": "2026-01-20"})
        project = self.snapshot()
        state = project["plugins"]["settings"][temporal.TIME_SLIDER_PLUGIN]
        self.assertEqual(state["startDate"], "2026-01-01")
        self.assertEqual(state["endDate"], "2026-01-20")
        self.assertEqual(state["interval"], 1)
        self.assertIn(temporal.TIME_SLIDER_PLUGIN, project["plugins"]["activePluginIds"])
        self.assertEqual(
            self.reload_timeline()["bindings"][0]["layerId"], result["layerId"]
        )

    def test_adding_temporal_layers_accumulates_range_and_available_dates(self):
        january = self.write_geojson(
            "data/jan.geojson", [point("2026-01-22")]
        )
        april = self.write_geojson(
            "data/apr.geojson", [point("2026-04-22")]
        )
        october = self.write_geojson(
            "data/oct.geojson", [point("2026-10-29")]
        )

        layerops.add_temporal_layer(self.workspace, self.map, january, "Jan")
        layerops.add_temporal_layer(self.workspace, self.map, april, "Apr")
        result = layerops.add_temporal_layer(
            self.workspace, self.map, october, "Oct"
        )

        state = self.snapshot()["plugins"]["settings"][temporal.TIME_SLIDER_PLUGIN]
        self.assertEqual(state["startDate"], "2026-01-22")
        self.assertEqual(state["endDate"], "2026-10-29")
        self.assertEqual(state["currentDate"], "2026-01-22")
        self.assertEqual(
            state["dates"], ["2026-01-22", "2026-04-22", "2026-10-29"]
        )
        self.assertEqual(
            result["timeRange"], {"start": "2026-01-22", "end": "2026-10-29"}
        )
        self.assertEqual(
            [layer["metadata"]["timeBinding"]["min"] for layer in self.map.project["layers"]],
            [
                temporal.parse_time_value("2026-01-22")[0],
                temporal.parse_time_value("2026-04-22")[0],
                temporal.parse_time_value("2026-10-29")[0],
            ],
        )

    def test_add_temporal_layer_reprojects_projected_geojson_to_wgs84(self):
        from pyproj import Transformer

        source_coord = [790825.742312411, 1454573.8501638644]
        feature = {
            "type": "Feature",
            "properties": {"name": "water", "timestamp": "2026-01-22T05:25:15Z"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        source_coord,
                        [source_coord[0] + 10, source_coord[1]],
                        [source_coord[0] + 10, source_coord[1] + 10],
                        source_coord,
                    ]
                ],
            },
        }
        source = self.write_geojson(
            "data/projected.geojson",
            [feature],
            crs={"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32643"}},
        )

        result = layerops.add_temporal_layer(
            self.workspace, self.map, source, "Projected"
        )

        layer = self.layer(result["layerId"])
        self.assertNotIn("crs", layer["geojson"])
        expected_x, expected_y = Transformer.from_crs(
            "EPSG:32643", "EPSG:4326", always_xy=True
        ).transform(*source_coord)
        actual_x, actual_y = layer["geojson"]["features"][0]["geometry"]["coordinates"][0][0]
        self.assertAlmostEqual(actual_x, expected_x, places=6)
        self.assertAlmostEqual(actual_y, expected_y, places=6)
        self.assertLess(abs(actual_x), 180)
        self.assertLess(abs(actual_y), 90)

    def test_add_temporal_layer_rejects_mixed_date_forms(self):
        source = self.write_geojson(
            "data/mixed.geojson",
            [point("2026-01-01"), point("2026-01-02T00:00:00Z")],
        )

        with self.assertRaises(ToolInputError):
            layerops.add_temporal_layer(self.workspace, self.map, source, "Mixed")

    def reload_timeline(self) -> dict:
        restored = document.create_map(self.workspace)
        return layerops.describe(restored)["timeline"]

    def test_add_temporal_rasters_binds_spans_and_slider_state(self):
        entries = [
            {"path": self.write_raster("data/rain_2026-01-01.tif", 1.0), "timestamp": "2026-01-01"},
            {"path": self.write_raster("data/rain_2026-01-15.tif", 2.0), "timestamp": "2026-01-15"},
            {"path": self.write_raster("data/rain_2026-02-01.tif", 3.0), "timestamp": "2026-02-01"},
        ]

        result = layerops.add_temporal_rasters(
            self.workspace,
            self.map,
            entries,
            name="Rain",
            granularity="day",
            colormap="blues",
        )

        self.assertEqual([item["start"] for item in result["layers"]], [
            "2026-01-01", "2026-01-15", "2026-02-01"
        ])
        self.assertEqual([item["end"] for item in result["layers"]], [
            "2026-01-15", "2026-02-01", "2026-02-02"
        ])
        layers = [self.layer(item["layerId"]) for item in result["layers"]]
        self.assertTrue(layers[0]["visible"])
        self.assertFalse(layers[1]["visible"])
        self.assertEqual(layers[0]["metadata"]["timeSpan"]["begin"], result["layers"][0]["timeSpan"]["begin"])
        project = self.snapshot()
        state = project["plugins"]["settings"][temporal.TIME_SLIDER_PLUGIN]
        self.assertEqual(state["granularity"], "day")
        self.assertEqual(state["endDate"], "2026-02-02")
        self.assertEqual(
            state["dates"], ["2026-01-01", "2026-01-15", "2026-02-01"]
        )
        self.assertEqual(self.reload_timeline()["frames"][0]["layerId"], result["layers"][0]["layerId"])

    def test_add_temporal_rasters_rejects_duplicate_dates(self):
        path = self.write_raster("data/rain.tif")
        with self.assertRaises(ToolInputError):
            layerops.add_temporal_rasters(
                self.workspace,
                self.map,
                [{"path": path, "timestamp": "2026-01-01"}, {"path": path, "timestamp": "2026-01-01"}],
            )

    def test_clear_timeline_unbinds_layers_and_deactivates_plugin(self):
        self.write_geojson(
            "data/observations.geojson",
            [point("2026-01-01T00:00:00Z"), point("2026-01-10T00:00:00Z")],
        )
        result = layerops.add_temporal_layer(
            self.workspace, self.map, "data/observations.geojson", "Observations"
        )
        self.layer(result["layerId"])["timeFilter"] = ["all", True]

        cleared = layerops.clear_timeline(self.workspace, self.map)

        self.assertEqual(cleared["unboundLayers"], 1)
        self.assertEqual(len(self.map.project["layers"]), 1)
        layer = self.layer(result["layerId"])
        self.assertNotIn("timeBinding", layer["metadata"])
        self.assertNotIn("timeFilter", layer)
        project = self.snapshot()
        plugins = project["plugins"]
        self.assertNotIn(temporal.TIME_SLIDER_PLUGIN, plugins.get("activePluginIds", []))
        self.assertNotIn(temporal.TIME_SLIDER_PLUGIN, plugins.get("settings", {}))
        restored = document.create_map(self.workspace)
        self.assertNotIn("timeline", layerops.describe(restored))


if __name__ == "__main__":
    unittest.main()
