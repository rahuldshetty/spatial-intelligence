"""Map tools: mutate the shared live GeoLibre map.

Every mutation persists the project to ``maps/current.geolibre.json`` so the map
survives a kernel restart and stays in sync with the workspace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shapely.geometry import shape

from ...contracts.effects import Effect
from ...contracts.errors import ToolInputError
from ...contracts.services import MAP_BRIDGE_SERVICE
from ...geo import raster
from ...geo.temporal_scan import scan_temporal
from ...map import bridge
from ...map import layers as layerops
from ..runtime import ToolRuntime
from ..spec import pack, tool


def _source(data: str | None, path: str | None) -> str:
    """Return the layer source from ``data`` or its synonym ``path``."""
    if data is not None and path is not None:
        raise ToolInputError("pass either data= or path=, not both")
    source = data if data is not None else path
    if not source:
        raise ToolInputError("data (or path) is required")
    return source


@pack(category="layers", effects=frozenset({Effect.MAP_WRITE}))
class LayersPack:
    """Map tools; every mutation persists the workspace snapshot."""

    def __init__(self, runtime: ToolRuntime) -> None:
        self._rt = runtime

    @property
    def _map(self):
        """The session's live map, raising when the session has none."""
        return self._rt.require_map()

    def _mutated(self) -> None:
        """Tell the UI the live map project changed."""
        self._rt.events.notify_map()

    # -- read-only ---------------------------------------------------------

    @tool(core=True, effects=frozenset({Effect.READ}))
    def describe_map(self) -> dict:
        """Return a compact summary of the current map (layers, view, basemap).

        Every layer entry carries ``style``: the style GeoLibre renders for it
        (fill, stroke, marker radius, and the label object), so a styling call
        can be checked here instead of assumed.
        """
        return layerops.describe(self._map)

    @tool(core=True, effects=frozenset({Effect.READ}))
    def get_drawn_features(self, path: str = "results/drawn_aoi.geojson") -> dict:
        """Read the AOI shapes the user drew with GeoLibre's GeoEditor.

        Returns every point, line, and polygon as a GeoJSON FeatureCollection
        summary with per-feature ``bbox`` and ``center``, and by default saves the
        collection to ``path`` so clip, buffer, grid, segment_image, and the
        vector tools can use it. The live browser must be open: the features are
        read from the map, not from a workspace file.

        Use each feature's ``bbox`` as a processing window. A point's bbox is
        zero-area; buffer the saved point (or use the ``buffer`` tool) before
        clipping or tiling around it. Pass ``path=""`` to skip saving.
        """
        broker = self._rt.services.get(MAP_BRIDGE_SERVICE)
        if broker is None:
            raise ToolInputError("the map query service is not available")
        raw = broker.request(
            "getDrawnFeatures", {}, workspace=self._rt.workspace.root.name
        )
        if isinstance(raw, dict) and isinstance(raw.get("features"), list):
            raw = raw["features"]
        if raw is None:
            raw = []
        if not isinstance(raw, list):
            raise ToolInputError("the map returned an unexpected drawn-feature payload")

        features: list[dict] = []
        types: dict[str, int] = {}
        union: list[float] | None = None
        for index, item in enumerate(raw):
            if not isinstance(item, dict) or not isinstance(item.get("geometry"), dict):
                continue
            try:
                geometry = shape(item["geometry"])
            except Exception as exc:  # noqa: BLE001 - a bad sketch is user input
                raise ToolInputError(
                    f"drawn feature {index + 1} has invalid geometry: {exc}"
                ) from exc
            if geometry.is_empty:
                continue
            bbox = [float(value) for value in geometry.bounds]
            center = [float(geometry.centroid.x), float(geometry.centroid.y)]
            properties = item.get("properties")
            feature = {
                "type": "Feature",
                "id": item.get("id") or f"drawn-{index + 1}",
                "properties": properties if isinstance(properties, dict) else {},
                "geometry": item["geometry"],
                "bbox": bbox,
                "center": center,
            }
            features.append(feature)
            kind = geometry.geom_type
            types[kind] = types.get(kind, 0) + 1
            union = (
                bbox
                if union is None
                else [
                    min(union[0], bbox[0]),
                    min(union[1], bbox[1]),
                    max(union[2], bbox[2]),
                    max(union[3], bbox[3]),
                ]
            )

        saved: str | None = None
        if features and path:
            if not path.lower().endswith((".geojson", ".json")):
                raise ToolInputError("path must end in .geojson or .json")
            destination = self._rt.workspace.resolve(path, write=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            collection = {"type": "FeatureCollection", "features": features}
            destination.write_text(
                json.dumps(collection, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._rt.record_artifact(destination)
            saved = self._rt.workspace.relative(destination)

        return {
            "count": len(features),
            "geometry_types": types,
            "bbox": union,
            "features": features,
            "path": saved,
            "note": (
                "No shapes were drawn with the map's GeoEditor."
                if not features
                else "Use each bbox as a processing window; buffer point features "
                "before clipping or tiling."
            ),
        }

    @tool(core=True, effects=frozenset({Effect.READ}))
    def describe_geolibre_bridge(self) -> dict:
        """Return the connected GeoLibre version and callable embed methods.

        Plugin methods are not advertised by GeoLibre's embed protocol yet;
        use capability discovery for an explicit interactive handoff instead of
        assuming that a plugin can be called programmatically.
        """
        return bridge.bridge_info()

    @tool(effects=frozenset({Effect.READ}))
    def list_colormaps(self) -> dict[str, list[str]]:
        """Return the named color ramps valid for ``colormap``/``palette`` arguments.

        Each key is a valid ``colormap`` value for ``add_raster``/``add_colorbar``
        and a valid ``palette`` value for ``classify_layer``/``add_vector_to_map``;
        the value is the ramp's anchor CSS colors. Prefer this over guessing a name.
        """
        return layerops.list_colormaps()

    @tool(effects=frozenset({Effect.READ}))
    def list_style_keys(self) -> dict:
        """Return the style vocabulary ``style_layer`` and the add tools accept.

        ``style`` lists layer style keys, ``labels`` the keys of the nested text
        label object, and ``aliases`` the foreign names translated for you.
        GeoLibre ignores style keys it does not know, so ``style_layer`` rejects
        them; call this instead of guessing.
        """
        return layerops.list_style_keys()

    # -- layer writes ------------------------------------------------------

    @tool()
    def add_geojson(
        self,
        data: str | None = None,
        name: str = "GeoJSON",
        style: dict[str, Any] | None = None,
        path: str | None = None,
    ) -> str:
        """Add a GeoJSON layer and return its id.

        ``data`` (or its synonym ``path``) may be a workspace-relative path, an
        http(s) URL, or a literal GeoJSON string; ``name`` is the layer's display
        name, which later calls may reference (keep it unique per map). ``style``
        is applied like ``style_layer`` does; see ``list_style_keys``.
        """
        layer_id = layerops.add_geojson(
            self._rt.workspace, self._map, _source(data, path), name, style=style
        )
        self._mutated()
        return layer_id

    @tool()
    def add_vector(
        self,
        data: str | None = None,
        name: str = "Vector",
        data_format: str | None = None,
        source_layer: str | None = None,
        style: dict[str, Any] | None = None,
        path: str | None = None,
    ) -> str:
        """Add a vector layer from a path/URL and return its id.

        ``data`` (or its synonym ``path``) is a workspace-relative path or an
        http(s) URL. ``style`` is applied like ``style_layer`` does; see
        ``list_style_keys``.
        """
        layer_id = layerops.add_vector(
            self._rt.workspace,
            self._map,
            _source(data, path),
            name,
            data_format=data_format,
            source_layer=source_layer,
            style=style,
        )
        self._mutated()
        return layer_id

    @tool()
    def add_raster(
        self,
        path: str,
        name: str,
        colormap: str | None = None,
        rescale: list[float] | None = None,
        bands: list[int] | None = None,
    ) -> str:
        """Add a raster (COG/GeoTIFF) layer and return its id.

        ``bands`` picks which bands to draw (1-based): ``[1]`` for one band of a
        multi-band file, ``[1, 2, 3]`` for a colour composite, ``[4]`` for a
        single-band index such as NDVI. ``rescale`` is a ``[min, max]`` stretch for
        a single band. ``colormap`` is one of the names from
        :func:`list_colormaps` (e.g. ``"viridis"``, ``"gray"``, ``"blues"``,
        ``"terrain"``); omit it to render the raw values.

        A striped GeoTIFF is converted to a COG first, because that is what the
        app can load; the conversion shows as its own progress cell and the copy
        is registered like every other output.

        A three-band selection from a four-band raster is written to a separate
        three-band RGB copy. GeoLibre's browser GeoTIFF reader reliably renders
        three-band RGB, but rejects four-band uint16 (the NIR band is not needed
        to draw the layer).
        """
        path, layer_bands = self._as_displayable(path, bands)
        layer_id = layerops.add_raster(
            self._rt.workspace,
            self._map,
            path,
            name,
            colormap=colormap,
            rescale=rescale,
            bands=layer_bands,
            file_url=self._rt.file_url,
        )
        if layerops.find_layer(self._map, layer_id) is None:
            raise ToolInputError(
                "the raster layer was not present after it was added; the map changed "
                "while the layer was being added — retry the call"
            )
        self._mutated()
        return layer_id

    def _as_displayable(
        self, path: str, bands: list[int] | None
    ) -> tuple[str, list[int] | None]:
        """Return a browser-renderable path and the band indexes for the layer."""
        if path.startswith(("http://", "https://")):
            return self._as_cog(path), bands
        job = self._rt.reporter.job("convert", f"{Path(path).stem} display", unit="bands")
        with job:
            copy = raster.rgb_display_copy(
                self._rt.workspace, path, bands, job=job
            )
        if copy is None:
            return self._as_cog(path), bands
        self._rt.record_artifact(copy)
        return self._rt.workspace.relative(copy), [1, 2, 3]

    def _as_cog(self, path: str) -> str:
        """Return ``path`` or a fresh COG copy of it, recorded as an output.

        ``map.layers.add_raster`` converts as a fallback too; doing it here is what
        gives the conversion a progress cell and puts the copy in the outputs
        manifest and the file list.
        """
        if path.startswith(("http://", "https://")):
            return path
        source = self._rt.workspace.resolve(path, must_exist=True)
        if raster.looks_cog(source) is not False:
            return path
        job = self._rt.reporter.job("convert", Path(path).name, unit="bands")
        with job:
            converted = raster.to_cog(
                self._rt.workspace,
                self._rt.workspace.relative(source),
                self._rt.workspace.relative(
                    self._rt.workspace.results / f"{source.stem}_cog{source.suffix or '.tif'}"
                ),
                job=job,
            )
        self._rt.record_artifact(converted)
        return self._rt.workspace.relative(converted)

    @tool()
    def add_temporal_layer(
        self,
        data: str | None = None,
        name: str = "Temporal layer",
        time_property: str = "timestamp",
        style: dict[str, Any] | None = None,
        window_before: int = 0,
        window_after: int = 1,
        cumulative: bool = False,
        granularity: str | None = None,
        speed: int = 1000,
        loop: bool = True,
        autoplay: bool = False,
        path: str | None = None,
    ) -> dict:
        """Add a GeoJSON layer and animate it with GeoLibre's Time Slider.

        Every feature needs the same timestamp property (default ``timestamp``),
        using one form: ISO date, ISO datetime in UTC, epoch milliseconds, epoch
        seconds, or a four-digit year. ``window_before``/``window_after`` are
        slider steps shown around the current date; ``cumulative=True`` keeps
        earlier features visible as a trail. ``granularity`` is hour, day, month,
        or year and defaults to the time span. Use ``add_temporal_rasters`` for
        per-date rasters. For large point/event layers, drop unused properties
        or dissolve by the time property into per-period MultiPoint features
        first: GeoLibre inlines GeoJSON and rebuilds the source on time changes.
        """
        result = layerops.add_temporal_layer(
            self._rt.workspace,
            self._map,
            _source(data, path),
            name,
            time_property=time_property,
            style=style,
            window_before=window_before,
            window_after=window_after,
            cumulative=cumulative,
            granularity=granularity,
            speed=speed,
            loop=loop,
            autoplay=autoplay,
        )
        self._mutated()
        return result

    @tool()
    def add_temporal_rasters(
        self,
        entries: list[dict[str, Any]],
        name: str = "Time series",
        bands: list[int] | None = None,
        colormap: str | None = None,
        rescale: list[float] | None = None,
        granularity: str | None = None,
        speed: int = 1000,
        loop: bool = True,
        autoplay: bool = False,
    ) -> dict:
        """Add one raster layer per timestamp and animate the scene series.

        Pass entries like ``[{"path": "data/scene_1.tif", "timestamp":
        "2026-01-01"}, {"path": "data/scene_2.tif", "timestamp": "2026-01-06"}]``.
        ``start`` or ``datetime`` is accepted instead of ``timestamp``; ``end`` is
        optional. Each raster gets ``metadata.timeSpan`` and the Time Slider
        shows the layer covering the current date. Pass the same ``colormap`` and
        ``rescale`` for every frame so colors stay comparable across dates.
        """
        result = layerops.add_temporal_rasters(
            self._rt.workspace,
            self._map,
            entries,
            name=name,
            bands=bands,
            colormap=colormap,
            rescale=rescale,
            granularity=granularity,
            speed=speed,
            loop=loop,
            autoplay=autoplay,
            file_url=self._rt.file_url,
        )
        self._mutated()
        return result

    @tool(effects=frozenset({Effect.READ}))
    def temporal_inventory(self, subdir: str = "", pattern: str = "*") -> dict:
        """List dated rasters, STAC Items, and timestamped vector layers.

        Call this before building a Time Slider: rasters report the date found in
        their filename, STAC Item JSON reports its datetime and assets, and vector
        layers report columns whose values parse as timestamps with their
        coverage, value kind, and range. Nothing is added to the map.
        """
        return scan_temporal(self._rt.workspace, subdir, pattern)

    @tool()
    def clear_timeline(self) -> dict:
        """Remove GeoLibre's Time Slider and unbind temporal layers.

        Deactivates the Time Slider and removes ``timeSpan``/``timeBinding``
        metadata from every layer, leaving the layers themselves on the map.
        Use ``remove_layer`` or ``clear_layers`` to delete layers.
        """
        result = layerops.clear_timeline(self._rt.workspace, self._map)
        self._mutated()
        return result

    @tool()
    def add_tile_layer(self, url: str, name: str, attribution: str | None = None) -> str:
        """Add an XYZ tile layer and return its id."""
        layer_id = layerops.add_tile_layer(
            self._rt.workspace, self._map, url, name, attribution
        )
        self._mutated()
        return layer_id

    @tool()
    def add_wms(
        self, endpoint: str, layers: str, name: str, styles: str | None = None
    ) -> str:
        """Add a WMS tiled layer and return its id.

        ``layers`` is the service's LAYER value (comma-separated for several).
        ``styles`` is its STYLES value; omit it for the service default.

        A service that selects its frame by date takes that date on the endpoint,
        e.g. ``https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi?TIME=2026-09-24``:
        the layer builder appends its own GetMap parameters after the existing
        query, so the date is preserved. A service whose tiles only exist up to a
        low zoom is better added as WMS than as XYZ, because the WMS request is
        rendered per tile box and keeps working when the user zooms in.
        """
        layer_id = layerops.add_wms(
            self._rt.workspace, self._map, endpoint, layers, name, styles=styles
        )
        self._mutated()
        return layer_id

    # -- view --------------------------------------------------------------

    @tool()
    def set_view(self, center: list[float] | None = None, zoom: float | None = None) -> dict:
        """Center/zoom the map. ``center`` is ``[lng, lat]``."""
        result = layerops.set_view(self._rt.workspace, self._map, center, zoom)
        self._mutated()
        return result

    @tool()
    def set_basemap(self, basemap: str) -> dict:
        """Set the background basemap (name or MapLibre style URL)."""
        result = layerops.set_basemap(self._rt.workspace, self._map, basemap)
        self._mutated()
        return result

    @tool()
    def add_basemap(
        self,
        basemap: str,
        name: str | None = None,
        url: str | None = None,
        attribution: str | None = None,
    ) -> dict:
        """Add a raster basemap (satellite imagery) beneath the other layers.

        ``basemap`` is ``google_satellite``, ``google_hybrid``, or
        ``esri_world_imagery`` (dashes and spaces accepted too); pass ``url``
        for any other XYZ tile template. The layer is moved to the bottom of the
        draw order, so analysis layers stay on top. Use this rather than
        ``set_basemap`` when the wanted background is raster imagery such as
        Google satellite: ``set_basemap`` swaps the MapLibre vector style and
        cannot show it. Returns the new layer's id, name, and URL.
        """
        result = layerops.add_basemap(
            self._rt.workspace,
            self._map,
            basemap,
            name=name,
            url=url,
            attribution=attribution,
        )
        self._mutated()
        return result

    @tool()
    def fit_bounds(self, bounds: list[float]) -> dict:
        """Fit the map camera and return confirmation of the resulting view."""
        result = layerops.fit_bounds(self._rt.workspace, self._map, bounds)
        self._mutated()
        return result

    # -- styling -----------------------------------------------------------

    @tool()
    def style_layer(self, layer: str, style: dict[str, Any]) -> dict:
        """Merge style overrides onto a layer (e.g. ``{"fillColor": "#ff0000"}``).

        ``layer`` is a layer id or display name. ``style`` uses GeoLibre's style
        keys, including the nested text label object::

            {"fillColor": "#ff8c00", "fillOpacity": 0.85,
             "labels": {"enabled": true, "field": "pop_fmt", "size": 13}}

        Label text needs ``labels.enabled`` and a ``field`` naming a feature
        property. A point layer draws circle markers unless told otherwise, so a
        text-only label layer also sets ``{"circleRadius": 0}``. Keys GeoLibre
        does not know are rejected, so call ``list_style_keys`` rather than
        guessing; the result echoes the layer's complete rendered style.
        """
        result = layerops.style_layer(self._rt.workspace, self._map, layer, style)
        self._mutated()
        return result

    @tool()
    def classify_layer(
        self,
        layer: str,
        column: str,
        palette: str = "viridis",
        method: str = "quantile",
        k: int = 5,
    ) -> dict:
        """Symbolize a GeoJSON layer as a choropleth on a numeric ``column``.

        ``method`` is ``"quantile"`` or ``"equal-interval"``; ``k`` is the class
        count; ``palette`` is a color-ramp name (see ``list_colormaps``). The
        result echoes the layer's complete rendered style.
        """
        result = layerops.classify_layer(
            self._rt.workspace, self._map, layer, column, palette, method, k
        )
        self._mutated()
        return result

    @tool()
    def swipe_compare(
        self,
        left: str | list[str] | None = None,
        right: str | list[str] | None = None,
        orientation: str = "vertical",
        position: float = 50,
        control_position: str = "top-right",
        enabled: bool = True,
    ) -> dict:
        """Configure or remove GeoLibre's swipe control comparing two layer sets.

        ``left``/``right`` are a layer id or display name, or a list of them; a
        single name is the usual call. ``__basemap__``
        stands for the background map, which is how imagery is compared against
        the basemap. ``orientation`` is ``vertical`` or ``horizontal`` and
        ``position`` is the initial slider percentage (0-100). Both sides stay in
        the project as ordinary layers.

        Set ``enabled=False`` to remove the comparison control; ``left`` and
        ``right`` are then not needed. The layers themselves are untouched.
        """
        if enabled:
            if left is None or right is None:
                raise ToolInputError(
                    "swipe_compare needs left and right layers, or enabled=False"
                )
            result = layerops.swipe_compare(
                self._rt.workspace,
                self._map,
                left,
                right,
                orientation,
                position,
                control_position,
            )
        else:
            result = layerops.clear_swipe(self._rt.workspace, self._map)
        self._mutated()
        return result

    @tool()
    def set_layer_visibility(self, layer: str, visible: bool) -> dict:
        """Show or hide a layer."""
        result = layerops.set_layer_visibility(
            self._rt.workspace, self._map, layer, visible
        )
        self._mutated()
        return result

    @tool()
    def set_layer_opacity(self, layer: str, opacity: float) -> dict:
        """Set a layer's opacity in ``[0, 1]``."""
        result = layerops.set_layer_opacity(
            self._rt.workspace, self._map, layer, opacity
        )
        self._mutated()
        return result

    @tool()
    def remove_layer(self, layer: str) -> dict:
        """Remove a layer by id or display name."""
        result = layerops.remove_layer(self._rt.workspace, self._map, layer)
        self._mutated()
        return result

    @tool()
    def clear_layers(self) -> dict:
        """Remove all layers from the map."""
        result = layerops.clear_layers(self._rt.workspace, self._map)
        self._mutated()
        return result

    @tool()
    def add_legend(
        self,
        title: str | None = None,
        items: dict[str, str] | None = None,
        shape: str = "square",
    ) -> dict:
        """Add a legend. ``items`` maps label -> CSS color."""
        result = layerops.add_legend(
            self._rt.workspace, self._map, title, items, shape
        )
        self._mutated()
        return result

    @tool()
    def add_colorbar(
        self, colormap: str = "viridis", vmin: float = 0.0, vmax: float = 1.0
    ) -> dict:
        """Add a colorbar for a continuous (single-band) raster.

        ``colormap`` is one of the names from :func:`list_colormaps`.
        """
        result = layerops.add_colorbar(
            self._rt.workspace, self._map, colormap, vmin, vmax
        )
        self._mutated()
        return result

    # -- files -------------------------------------------------------------

    @tool(effects=frozenset({Effect.WORKSPACE_WRITE}))
    def save_map(self, path: str) -> str:
        """Save the current project under ``maps/``; returns the absolute path."""
        out = layerops.save_map(self._rt.workspace, self._map, path)
        return self._rt.record_artifact(out)

    @tool(effects=frozenset({Effect.WORKSPACE_WRITE}))
    def export_html(self, path: str, title: str = "GeoLibre Map") -> str:
        """Export the map as a standalone HTML page under ``results/``."""
        out = layerops.export_html(self._rt.workspace, self._map, path, title)
        return self._rt.record_artifact(out)


__all__ = ["LayersPack"]
