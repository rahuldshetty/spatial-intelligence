"""The registry manifest: complete, classified, and free of drift.

This is where the three hand-maintained name lists of the previous package are
replaced by one manifest, so these tests are the guard that the replacement
stays complete: every tool classified, every capability's tools real, and the
externally-registered names still matching the installed libraries.
"""

import tempfile
import unittest
from pathlib import Path

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from spatial_intelligence import discovery
from spatial_intelligence.agent.builder import build_agent
from spatial_intelligence.contracts.effects import Effect
from spatial_intelligence.contracts.services import VISION_SERVICE
from spatial_intelligence.tools.build import (
    PLAN_MUTATION_NAMES,
    PLAN_TOOL_NAMES,
    TOOL_SEARCH_NAME,
    WEB_SEARCH_NAME,
    default_registry,
)
from spatial_intelligence.tools.registry import PLAN_MUTATION_TAG
from spatial_intelligence.tools.runtime import ToolRuntime
from spatial_intelligence.workspace import Workspace

#: Routing, interaction, and orientation tools the model always sees.
EXPECTED_CORE = frozenset(
    {
        "ai_models",
        "analyze_image",
        "describe_geolibre_bridge",
        "describe_map",
        "describe_tool",
        "discover_capabilities",
        "find_files",
        "get_drawn_features",
        "list_files",
        "read_file",
        "request_user_input",
        "run_python",
        "search_conversation_history",
        "skill",
        "write_file",
    }
)

EXPECTED_CATEGORY_COUNTS = {
    "ai": 4,
    "capability": 2,
    "conversation": 1,
    "data": 5,
    "geo": 1,
    "detection": 1,
    "files": 6,
    "interaction": 1,
    "layers": 29,
    "plan": 6,
    "python": 4,
    "raster": 20,
    "search": 1,
    "segmentation": 1,
    "skills": 1,
    "super-resolution": 1,
    "vector": 25,
    "vision": 1,
    "web": 1,
}


class _SupportedVision:
    supported = True


class ManifestTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        workspace = Workspace(Path(cls._tmp.name) / "workspace").create()
        cls.runtime = ToolRuntime(
            workspace=workspace,
            services={VISION_SERVICE: _SupportedVision()},
        )
        cls.registry = default_registry(cls.runtime)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class ManifestTests(ManifestTestCase):
    def test_every_tool_is_registered_with_a_category(self):
        self.assertEqual(len(self.registry), 111)
        counted = {
            category: len(names)
            for category, names in self.registry.categories().items()
        }
        self.assertEqual(counted, EXPECTED_CATEGORY_COUNTS)
        for spec in self.registry.specs():
            self.assertTrue(spec.category, spec.name)
            self.assertTrue(spec.summary, spec.name)

    def test_core_tools_are_the_routing_set(self):
        self.assertEqual(self.registry.core_names(), EXPECTED_CORE)

    def test_every_registered_tool_carries_effects(self):
        for spec in self.registry.specs():
            self.assertTrue(spec.effects, spec.name)
            self.assertIsInstance(spec.effects, frozenset)

    def test_mutating_tools_are_not_replay_safe(self):
        for spec in self.registry.specs():
            expected = not (spec.effects & {Effect.WORKSPACE_WRITE, Effect.MAP_WRITE})
            self.assertEqual(spec.replay_safe, expected, spec.name)
        self.assertFalse(self.registry.replay_safe("add_raster"))
        self.assertTrue(self.registry.replay_safe("raster_info"))
        self.assertFalse(self.registry.replay_safe("brand_new_tool"))

    def test_map_writes_are_executed_sequentially(self):
        for spec in self.registry.specs():
            if Effect.MAP_WRITE in spec.effects:
                self.assertTrue(spec.sequential, spec.name)
        self.assertTrue(self.registry.get("add_raster").sequential)
        self.assertTrue(self.registry.get("add_geojson").sequential)
        self.assertFalse(self.registry.get("describe_map").sequential)
        self.assertFalse(self.registry.get("raster_info").sequential)

    def test_plan_tools_are_classified_and_replay_safe(self):
        for name in PLAN_TOOL_NAMES:
            spec = self.registry.get(name)
            self.assertEqual(spec.category, "plan")
            self.assertEqual(spec.origin, "harness")
            self.assertTrue(spec.replay_safe, name)
            self.assertEqual(
                self.registry.plan_mutation(name), name in PLAN_MUTATION_NAMES
            )

    def test_tool_search_is_classified_read_only(self):
        spec = self.registry.get(TOOL_SEARCH_NAME)
        self.assertEqual(spec.origin, "toolsearch")
        self.assertEqual(spec.effects, frozenset({Effect.READ}))
        self.assertFalse(spec.implemented)

    def test_web_search_is_classified_as_a_network_read(self):
        # The WebSearch capability registers the implementation, so the spec is
        # declarative: it exists for replay-safety and discovery only.
        spec = self.registry.get(WEB_SEARCH_NAME)
        self.assertEqual(spec.category, "web")
        self.assertEqual(spec.origin, "capability")
        self.assertEqual(spec.effects, frozenset({Effect.READ, Effect.NETWORK}))
        self.assertTrue(spec.replay_safe)
        self.assertFalse(spec.implemented)

    def test_implemented_tools_exclude_foreign_ones(self):
        implemented = {spec.name for spec in self.registry.implemented()}
        self.assertEqual(len(implemented), 103)
        self.assertNotIn(TOOL_SEARCH_NAME, implemented)
        for name in PLAN_TOOL_NAMES:
            self.assertNotIn(name, implemented)

    def test_the_handoff_tools_are_declared(self):
        self.assertEqual(
            [spec.name for spec in self.registry.interactive()], ["request_user_input"]
        )

    def test_only_band_math_requires_approval(self):
        requiring = {
            spec.name for spec in self.registry.specs() if spec.requires_approval
        }
        self.assertEqual(requiring, {"band_math"})

    def test_reporting_tools_are_declared_as_such(self):
        reporting = {spec.name for spec in self.registry.specs() if spec.kind.value == "reporting"}
        self.assertTrue(
            {
                "download",
                "download_files",
                "add_data",
                "download_data",
                "to_cog",
                "reproject",
                "clip",
                "rescale",
            }.issubset(reporting),
            reporting,
        )


#: The tools each capability routes to, pinned. ``discover_capabilities`` is how
#: the model finds its way to the right pack, and a tool missing from this table is
#: a tool the model has to reach by exact name — which is how ``reproject_vector``
#: silently dropped out of the routing index when the vector tools were expanded.
#: Changing this dict is how a new tool is advertised, not an accident.
EXPECTED_CAPABILITY_TOOLS: dict[str, tuple[str, ...]] = {
    "ai.sandbox-packages": (
        "run_python",
        "skill",
        "python_help",
        "ai_fetch_model",
    ),
    "imagery.detection": (
        "ai_models",
        "ai_pull_model",
        "ai_unload_model",
        "detect_objects",
    ),
    "imagery.segmentation": (
        "ai_models",
        "ai_pull_model",
        "ai_unload_model",
        "segment_image",
    ),
    "imagery.super-resolution": (
        "ai_models",
        "ai_pull_model",
        "ai_unload_model",
        "super_resolve",
    ),
    "workspace.files": (
        "list_files",
        "find_files",
        "read_file",
        "write_file",
        "download",
        "download_files",
    ),
    "map.layers": (
        "add_raster",
        "add_vector",
        "add_vector_to_map",
        "add_geojson",
        "add_heatmap",
        "add_basemap",
        "swipe_compare",
        "style_layer",
        "fit_bounds",
    ),
    "map.timeline": (
        "temporal_inventory",
        "add_temporal_rasters",
        "add_temporal_layer",
        "clear_timeline",
    ),
    "raster.processing": (
        "raster_info",
        "raster_stats",
        "clip",
        "reproject",
        "rescale",
        "band_math",
        "to_cog",
        "spectral_index",
        "mask_classes",
        "clean_mask",
        "threshold",
        "zonal_stats",
        "hillshade",
        "slope",
        "aspect",
        "polygonize",
        "contour",
        "compose_rgb",
        "gdal_translate",
        "sample_point",
    ),
    "vector.processing": (
        "list_layers",
        "read_vector",
        "check_geometry",
        "fix_geometry",
        "reproject_vector",
        "buffer",
        "clip_vector",
        "dissolve",
        "overlay",
        "spatial_join",
        "attribute_join",
        "select_by_value",
        "select_by_location",
        "aggregate",
        "centroids",
        "convex_hull",
        "bounding_box",
        "simplify",
        "explode",
        "voronoi",
        "points_along",
        "grid",
        "export_vector",
        "add_heatmap",
    ),
    "python.execution": (
        "run_python",
        "inspect_output",
        "query_output",
        "python_help",
    ),
    "data.sources": (
        "list_data_sources",
        "describe_data_source",
        "search_data",
        "add_data",
        "download_data",
    ),
    "web.search": ("web_search",),
    "catalog.planet-stac": (),
    "map.compare": (
        "swipe_compare",
    ),
    "map.terrain": (
        "hillshade",
        "slope",
        "aspect",
    ),
    "map.aoi": ("get_drawn_features",),
    "map.vision": ("analyze_image",),
    "catalog.overture": (),
}


class DriftTests(ManifestTestCase):
    def test_plan_tool_names_match_the_installed_harness(self):
        from pydantic_ai_harness.planning._toolset import CORE_TOOL_NAMES

        self.assertEqual(set(PLAN_TOOL_NAMES), set(CORE_TOOL_NAMES))
        self.assertTrue(PLAN_MUTATION_NAMES.issubset(set(CORE_TOOL_NAMES)))

    def test_tool_search_name_matches_the_installed_toolset(self):
        from pydantic_ai.toolsets._tool_search import TOOL_SEARCH_FUNCTION_TOOL_NAME

        self.assertEqual(TOOL_SEARCH_NAME, TOOL_SEARCH_FUNCTION_TOOL_NAME)


    def test_the_routing_index_matches_the_capability_table(self):
        self.assertEqual(
            sorted(cap.id for cap in discovery.CAPABILITIES),
            sorted(EXPECTED_CAPABILITY_TOOLS),
        )
        for capability in discovery.CAPABILITIES:
            with self.subTest(capability=capability.id):
                self.assertEqual(capability.tools, EXPECTED_CAPABILITY_TOOLS[capability.id])


class DiscoveryTests(ManifestTestCase):
    def test_every_capability_names_registered_tools(self):
        for capability in discovery.CAPABILITIES:
            for name in capability.tools:
                self.assertIn(
                    name,
                    self.registry,
                    f"capability {capability.id} names an unregistered tool",
                )

    def test_the_catalog_still_ranks_and_annotates(self):
        results = discovery.discover(self.registry, "flood imagery download")

        self.assertEqual(results[0]["id"], "data.sources")
        annotated = [tool for tool in results[0]["tools"] if isinstance(tool, dict)]
        self.assertTrue(annotated)
        for tool in annotated:
            self.assertIn(tool["name"], self.registry)
            self.assertTrue(tool["summary"])


class BuildTests(ManifestTestCase):
    def test_an_agent_can_be_built_from_the_manifest(self):
        built = build_agent(self.registry, "test")

        self.assertIsNotNone(built.agent)
        self.assertIsNotNone(built.plan_store)

    def test_web_search_reaches_a_model_without_native_search(self):
        # The WebSearch capability is provider-adaptive; on a model that has no
        # native tool (the shipped DeepSeek/OpenAI-compatible endpoint's profile
        # is ``supported_native_tools=frozenset()``) the local DuckDuckGo
        # function must be the tool the model is offered.
        seen: list[str] = []

        def respond(messages, info: AgentInfo) -> ModelResponse:
            seen.extend(tool.name for tool in info.function_tools)
            return ModelResponse(parts=[TextPart("ok")])

        model = FunctionModel(
            respond, profile=ModelProfile(supported_native_tools=frozenset())
        )
        built = build_agent(self.registry, model)
        built.agent.run_sync("what does STAC mean?")

        self.assertIn(WEB_SEARCH_NAME, seen)

    def test_the_runtime_carries_the_registry_for_pack_lookups(self):
        from spatial_intelligence.session.services import REGISTRY_SERVICE

        runtime = self.runtime.evolve(services={REGISTRY_SERVICE: self.registry})
        self.assertIs(runtime.services[REGISTRY_SERVICE], self.registry)

    def test_plan_mutation_tag_is_declared_on_the_tools_that_change_the_plan(self):
        tagged = {
            spec.name for spec in self.registry.with_capability(PLAN_MUTATION_TAG)
        }
        self.assertEqual(tagged, set(PLAN_MUTATION_NAMES))


if __name__ == "__main__":
    unittest.main()
