"""Layer operations on the shared live GeoLibre map.

Ported from the pre-package ``skills/map_tools.py``: each operation is a plain
service function taking the workspace and the live map explicitly (never
ambient state), and every mutation persists the project through
:func:`spatial_intelligence.map.document.persist_map` so the map survives a
kernel restart and stays in sync with the workspace.

``add_raster`` receives the serving URL through a ``file_url`` callable instead
of importing the runtime, which keeps this module free of tool-layer
dependencies and lets headless callers pass any URL builder.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import unquote, urlparse

from geolibre import Map
from geolibre import authoring as geolibre_authoring
from geolibre import project as geolibre_project

from ..contracts.errors import ToolInputError
from ..workspace import Workspace, WorkspaceError
from ..geo import raster
from . import locked, styles
from . import temporal as temporal_layers
from .document import persist_map

#: Layer metadata key holding the workspace-relative path of a local source.
LOCAL_SOURCE_KEY = "geoaiSourcePath"

__all__ = [
    "LOCAL_SOURCE_KEY",
    "add_basemap",
    "add_colorbar",
    "add_geojson",
    "add_legend",
    "add_raster",
    "add_temporal_layer",
    "add_temporal_rasters",
    "clear_timeline",
    "add_tile_layer",
    "add_vector",
    "add_wms",
    "add_wmts",
    "classify_layer",
    "clean_layer_name",
    "clear_layers",
    "clear_swipe",
    "describe",
    "export_html",
    "find_layer",
    "fit_bounds",
    "layers",
    "list_colormaps",
    "list_style_keys",
    "remove_layer",
    "remove_local_sources",
    "rename_local_sources",
    "repoint_local_rasters",
    "save_map",
    "set_basemap",
    "set_layer_metadata",
    "set_layer_opacity",
    "set_layer_visibility",
    "set_view",
    "swipe_compare",
    "style_layer",
]


# -- inspection ------------------------------------------------------------


def layers(map_obj: Map) -> list[dict[str, Any]]:
    """Return the live project's layer records (the mutable dicts themselves)."""
    return map_obj.project.get("layers", [])


def find_layer(map_obj: Map, layer_id: str) -> dict[str, Any] | None:
    """Return the layer record with ``layer_id``, or ``None`` when absent."""
    for layer in layers(map_obj):
        if layer.get("id") == layer_id:
            return layer
    return None


@locked
def set_layer_metadata(map_obj: Map, layer_id: str, key: str, value: Any) -> None:
    """Set ``metadata[key]`` on a layer; a no-op when the layer is gone."""
    layer = find_layer(map_obj, layer_id)
    if layer is not None:
        layer.setdefault("metadata", {})[key] = value


def describe(map_obj: Map) -> dict:
    """Return a compact summary of the current map (layers, view, basemap).

    Each layer summary carries ``style``: the style GeoLibre renders for it,
    so a caller can confirm a styling call instead of assuming it landed.
    """
    summary = map_obj.describe()
    records = {str(layer.get("id")): layer for layer in layers(map_obj)}
    for entry in summary.get("layers", []):
        record = records.get(str(entry.get("id")))
        if record is not None:
            entry["style"] = styles.summary(map_obj.project, record)
    timeline = temporal_layers.timeline_summary(map_obj.project)
    if timeline is not None:
        summary["timeline"] = timeline
    return summary


def list_style_keys() -> dict:
    """Return the style vocabulary ``style_layer`` accepts.

    ``style`` lists the layer style keys, ``labels`` the keys of the nested
    text-label object, and ``aliases`` the foreign names translated for you.
    Call this instead of guessing a key: GeoLibre ignores keys it does not
    know, and ``style_layer`` rejects them for that reason.
    """
    return styles.style_keys()


def list_colormaps() -> dict[str, list[str]]:
    """Return the named color ramps valid for ``colormap``/``palette`` arguments.

    Each key is a valid ``colormap`` value for ``add_raster``/``add_colorbar``
    and a valid ``palette`` value for ``classify_layer``/``add_vector_to_map``;
    the value is the ramp's anchor CSS colors. Prefer this over guessing a name.
    """
    from geolibre.color_ramp import VECTOR_COLOR_RAMPS

    return {name: list(colors) for name, colors in VECTOR_COLOR_RAMPS.items()}


# -- local-source bookkeeping ---------------------------------------------


def _is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def _is_geojson_literal(s: str) -> bool:
    return s.lstrip().startswith(("{", "["))


def _tag_local_source(map_obj: Map, layer_id: str, rel: str) -> None:
    """Record the workspace-relative path of a locally-served raster layer."""
    set_layer_metadata(map_obj, layer_id, LOCAL_SOURCE_KEY, rel)


def _local_rel_for_layer(layer: dict, workspace: Workspace) -> str | None:
    """Return the workspace-relative path of a locally-served raster layer.

    Prefers the ``geoaiSourcePath`` metadata tag. Falls back to recovering the
    path from a session URL — either the old ``_geolibre_local/...`` scheme (by
    filename under ``results/``/``data/``/``maps/``) or a ``/api/files/<rel>``
    URL saved under a previous server port — so projects persist across restarts
    and port changes.
    """
    meta = layer.get("metadata") or {}
    rel = meta.get(LOCAL_SOURCE_KEY)
    if rel:
        return rel
    raw = layer.get("sourcePath")
    if not isinstance(raw, str):
        source = layer.get("source")
        if isinstance(source, dict):
            raw = source.get("url")
    if not isinstance(raw, str):
        return None
    if "_geolibre_local/" in raw:
        name = Path(urlparse(raw).path).name
        if not name:
            return None
        for sub in ("results", "data", "maps"):
            rel = f"{sub}/{name}"
            try:
                candidate = workspace.resolve(rel, must_exist=True)
            except WorkspaceError:
                continue
            if candidate.is_file():
                return rel
        return None
    if "/api/files/" in raw:
        # Return the path even when the file is gone: the reload pass uses it to
        # prune a layer whose source was deleted (instead of letting the browser
        # request a missing range).
        return unquote(urlparse(raw).path.split("/api/files/", 1)[1])
    return None


@locked
def repoint_local_rasters(
    map_obj: Map, workspace: Workspace, file_url: Callable[[str], str]
) -> int:
    """Re-point local raster layers to the app's stable file route.

    ``add_raster`` embeds a stable ``/api/files/<rel>`` URL served by this
    harness's own server (with CORS), so local rasters survive a server restart
    without the geolibre static server's per-session token. This migrates layers
    saved with the old ``_geolibre_local/...`` session URL back to the stable URL
    (recovering the workspace path from ``metadata.geoaiSourcePath`` or, when
    that tag is missing, by filename). A local layer whose file no longer exists
    is dropped, so a deleted temporary raster cannot produce a failing layer and
    a 416 range request on every restore. Returns the number of layers re-pointed.
    """
    count = 0
    stale: list[dict] = []
    for layer in layers(map_obj):
        rel = _local_rel_for_layer(layer, workspace)
        if not rel:
            continue
        try:
            present = workspace.resolve(rel, must_exist=True).is_file()
        except WorkspaceError:
            present = False
        if not present:
            stale.append(layer)
            continue
        metadata = layer.setdefault("metadata", {})
        state = metadata.get("rasterState") or {}
        bands = state.get("bands") or []
        if metadata.get("customLayerType") == "raster" and len(bands) == 3:
            try:
                copy = raster.rgb_display_copy(workspace, rel, bands)
            except Exception:  # noqa: BLE001 - an unreadable layer is pruned by the browser
                copy = None
            if copy is not None:
                rel = workspace.relative(copy)
                state["bands"] = [1, 2, 3]
                state["mode"] = "rgb"
                if isinstance(metadata.get("rasterState"), dict):
                    metadata["rasterState"] = state
                metadata["bandCount"] = 3
                try:
                    info = raster.raster_info(workspace, rel)
                    from rasterio.warp import transform_bounds

                    metadata["bounds"] = [
                        round(float(value), 6)
                        for value in transform_bounds(
                            info["crs"], "EPSG:4326", *info["bounds"], densify_pts=21
                        )
                    ]
                except Exception:  # noqa: BLE001 - metadata is best effort
                    pass
        url = file_url(rel)
        source = layer.get("source")
        if isinstance(source, dict):
            source["url"] = url
        layer["sourcePath"] = url
        metadata[LOCAL_SOURCE_KEY] = rel
        metadata.pop("error", None)
        count += 1
    for layer in stale:
        map_obj.project["layers"].remove(layer)
    return count


@locked
def rename_local_sources(
    map_obj: Map,
    workspace: Workspace,
    old_rel: str,
    new_rel: str,
    file_url: Callable[[str], str],
) -> int:
    """Point layers that served ``old_rel`` at ``new_rel`` after a rename."""
    count = 0
    url = file_url(new_rel)
    for layer in layers(map_obj):
        if _local_rel_for_layer(layer, workspace) != old_rel:
            continue
        source = layer.get("source")
        if isinstance(source, dict):
            source["url"] = url
        layer["sourcePath"] = url
        layer.setdefault("metadata", {})[LOCAL_SOURCE_KEY] = new_rel
        count += 1
    return count


@locked
def remove_local_sources(map_obj: Map, workspace: Workspace, rel: str) -> list[str]:
    """Remove layers that served ``rel`` after the file was deleted."""
    removed: list[str] = []
    for layer in list(layers(map_obj)):
        if _local_rel_for_layer(layer, workspace) != rel:
            continue
        layer_id = layer.get("id")
        if layer_id is None:
            continue
        map_obj.remove_layer(layer_id)
        removed.append(str(layer_id))
    return removed


# -- writers ---------------------------------------------------------------


def clean_layer_name(name: str) -> str:
    """Return a new layer's display name, cleaned the way GeoLibre's own setter is.

    GeoLibre strips and refuses a blank name when a layer is *renamed* but not
    when one is *added*, so a padded or empty name would otherwise persist
    verbatim and render as an unreferenceable row. The basemap pseudo-id is
    refused too: ``resolve_layer_ids`` passes it through as the basemap
    sentinel, so a layer wearing it would be silently unaddressable there.

    Raises:
        ToolInputError: If the name is blank or the reserved basemap id.
    """
    clean = str(name).strip()
    if not clean:
        raise ToolInputError("a layer name must be a non-empty string")
    if clean == geolibre_authoring.BASEMAP_LAYER_ID:
        raise ToolInputError(
            f"{geolibre_authoring.BASEMAP_LAYER_ID!r} is reserved for the basemap"
        )
    return clean


@locked
def add_geojson(
    workspace: Workspace,
    map_obj: Map,
    data: str,
    name: str,
    *,
    style: dict[str, Any] | None = None,
    source: str | None = None,
) -> str:
    """Add a GeoJSON layer and return its id.

    ``data`` may be a workspace-relative path, an http(s) URL, or a literal
    GeoJSON string; ``name`` is the layer's display name. ``source`` records the
    workspace-relative file the layer was built from so a re-import can find it.
    """
    name = clean_layer_name(name)
    if not _is_url(data) and not _is_geojson_literal(data):
        data = str(workspace.resolve(data, must_exist=True))
    layer_id = map_obj.add_geojson(data, name)
    if style:
        styles.apply_style(map_obj.project, layer_id, style)
    if source is not None:
        _tag_local_source(map_obj, layer_id, source)
    persist_map(map_obj, workspace)
    return layer_id


def _transform_position(position: Any, transformer: Any) -> Any:
    if not isinstance(position, (list, tuple)) or len(position) < 2:
        return position
    x, y = transformer.transform(position[0], position[1])
    return [x, y, *position[2:]]


def _transform_geometry(geometry: dict[str, Any], transformer: Any) -> None:
    kind = geometry.get("type")
    if kind == "GeometryCollection":
        for child in geometry.get("geometries") or []:
            if isinstance(child, dict):
                _transform_geometry(child, transformer)
        return
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return
    if kind == "Point":
        geometry["coordinates"] = _transform_position(coords, transformer)
    elif kind in {"MultiPoint", "LineString"}:
        geometry["coordinates"] = [_transform_position(p, transformer) for p in coords]
    elif kind in {"MultiLineString", "Polygon"}:
        geometry["coordinates"] = [
            [_transform_position(p, transformer) for p in part] for part in coords
        ]
    elif kind == "MultiPolygon":
        geometry["coordinates"] = [
            [[_transform_position(p, transformer) for p in ring] for ring in polygon]
            for polygon in coords
        ]


def _to_wgs84_collection(collection: dict[str, Any]) -> dict[str, Any]:
    """Transform a projected GeoJSON collection to WGS84 for MapLibre."""
    crs_info = collection.get("crs")
    if not crs_info:
        return collection
    name = None
    if isinstance(crs_info, dict):
        properties = crs_info.get("properties")
        if isinstance(properties, dict):
            name = properties.get("name")
    elif isinstance(crs_info, str):
        name = crs_info
    if not name:
        return collection
    from pyproj import CRS, Transformer

    try:
        source_crs = CRS.from_user_input(name)
    except Exception as exc:  # noqa: BLE001 - report the invalid source CRS
        raise ToolInputError(f"invalid GeoJSON CRS {name!r}: {exc}") from exc
    if source_crs.equals("EPSG:4326") or source_crs.equals("OGC:CRS84"):
        collection.pop("crs", None)
        return collection
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    for feature in collection.get("features") or []:
        geometry = feature.get("geometry") if isinstance(feature, dict) else None
        if isinstance(geometry, dict):
            _transform_geometry(geometry, transformer)
    collection.pop("crs", None)
    collection.pop("bbox", None)
    return collection


@locked
def add_temporal_layer(
    workspace: Workspace,
    map_obj: Map,
    data: str,
    name: str,
    *,
    time_property: str = "timestamp",
    style: dict[str, Any] | None = None,
    window_before: int = 0,
    window_after: int = 1,
    cumulative: bool = False,
    granularity: str | None = None,
    speed: int = 1000,
    loop: bool = True,
    autoplay: bool = False,
) -> dict[str, Any]:
    """Add a GeoJSON layer and bind its features to GeoLibre's Time Slider."""
    rel = None
    source = data
    if not _is_url(data) and not _is_geojson_literal(data):
        resolved = workspace.resolve(data, must_exist=True)
        rel = workspace.relative(resolved)
        source = str(resolved)
    try:
        collection = geolibre_project.load_featurecollection(source)
    except ValueError as exc:
        raise ToolInputError(f"could not read the temporal layer: {exc}") from exc
    collection = _to_wgs84_collection(collection)
    features = collection.get("features")
    if not isinstance(features, list) or not features:
        raise ToolInputError("the GeoJSON has no features to bind to a timeline")
    binding = temporal_layers.build_binding(
        features,
        time_property,
        window_before=window_before,
        window_after=window_after,
        cumulative=cumulative,
        granularity=granularity,
    )
    previous = temporal_layers.timeline_summary(map_obj.project)
    previous_state = previous["state"] if previous else None
    layer_id = map_obj.add_geojson(collection, clean_layer_name(name))
    if style:
        styles.apply_style(map_obj.project, layer_id, style)
    if rel is not None:
        _tag_local_source(map_obj, layer_id, rel)
    layer = find_layer(map_obj, layer_id)
    if layer is None:
        raise ToolInputError("the temporal layer was not present after it was added")
    layer.setdefault("metadata", {})[temporal_layers.TIME_BINDING_KEY] = binding
    state = temporal_layers.merged_timeline_state(
        map_obj.project,
        speed=speed,
        loop=loop,
        autoplay=autoplay,
        previous_state=previous_state,
    )
    if state is None:
        raise ToolInputError("could not build the Time Slider state for the layer")
    map_obj.set_plugin_state(temporal_layers.TIME_SLIDER_PLUGIN, state, activate=True)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "layer": layer.get("name"),
        "layerId": layer_id,
        "features": len(features),
        "timeProperty": binding["property"],
        "valueKind": binding["valueKind"],
        "granularity": binding["granularity"],
        "timeRange": {"start": state["startDate"], "end": state["endDate"]},
        "binding": binding,
        "plugin": temporal_layers.TIME_SLIDER_PLUGIN,
        "pluginState": state,
    }


@locked
def add_temporal_rasters(
    workspace: Workspace,
    map_obj: Map,
    entries: list[dict[str, Any]],
    *,
    name: str = "Time series",
    bands: list[int] | None = None,
    colormap: str | None = None,
    rescale: list[float] | None = None,
    speed: int = 1000,
    loop: bool = True,
    autoplay: bool = False,
    granularity: str | None = None,
    file_url: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Add one raster layer per timestamp and bind them to GeoLibre's Time Slider."""
    if not entries:
        raise ToolInputError("entries must contain at least one raster")
    normalized: list[dict[str, Any]] = []
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ToolInputError(f"entry {position} must be an object")
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ToolInputError(f"entry {position} needs a path")
        raw_start = entry.get("timestamp", entry.get("start", entry.get("datetime")))
        parsed_start = temporal_layers.parse_time_value(raw_start)
        if parsed_start is None:
            raise ToolInputError(
                f"entry {position} needs a supported timestamp, start, or datetime"
            )
        start_ms = parsed_start[0]
        raw_end = entry.get("end", entry.get("end_datetime"))
        end_ms = None
        if raw_end is not None:
            parsed_end = temporal_layers.parse_time_value(raw_end)
            if parsed_end is None:
                raise ToolInputError(f"entry {position} has an unsupported end: {raw_end!r}")
            end_ms = parsed_end[0]
            if end_ms <= start_ms:
                raise ToolInputError(f"entry {position} end must be after its start")
        normalized.append(
            {"path": path, "start": start_ms, "end": end_ms, "position": position}
        )
    normalized.sort(key=lambda item: (item["start"], item["position"]))
    if len({item["start"] for item in normalized}) != len(normalized):
        raise ToolInputError("entries must have distinct start timestamps")
    for item in normalized:
        if not _is_url(item["path"]):
            workspace.resolve(item["path"], must_exist=True)

    previous = temporal_layers.timeline_summary(map_obj.project)
    previous_state = previous["state"] if previous else None
    first_start = normalized[0]["start"]
    last_start = normalized[-1]["start"]
    span = (last_start - first_start) if len(normalized) > 1 else 86_400_000
    unit = granularity or temporal_layers.granularity_for_span(span)
    if granularity is not None and unit not in temporal_layers.GRANULARITIES:
        raise ToolInputError(
            f"granularity must be one of {', '.join(temporal_layers.GRANULARITIES)}"
        )

    base_name = clean_layer_name(name)
    used_names = {str(layer.get("name")) for layer in layers(map_obj)}
    timeline: list[dict[str, Any]] = []
    for index, item in enumerate(normalized):
        next_start = normalized[index + 1]["start"] if index + 1 < len(normalized) else None
        end = item["end"]
        if end is None:
            end = next_start if next_start is not None else temporal_layers.shift_time(
                item["start"], unit, 1
            )
        candidate = f"{base_name} {temporal_layers.format_time(item['start'], unit)}"
        layer_name = candidate
        suffix = 2
        while layer_name in used_names:
            layer_name = f"{candidate} ({suffix})"
            suffix += 1
        used_names.add(layer_name)
        layer_id = add_raster(
            workspace,
            map_obj,
            item["path"],
            layer_name,
            bands=bands,
            colormap=colormap,
            rescale=rescale,
            file_url=file_url,
        )
        layer = find_layer(map_obj, layer_id)
        if layer is None:
            raise ToolInputError(
                f"the raster layer {layer_name!r} was not present after it was added"
            )
        metadata = layer.setdefault("metadata", {})
        metadata[temporal_layers.TIME_SPAN_KEY] = temporal_layers.time_span(item["start"], end)
        layer["visible"] = index == 0
        timeline.append(
            {
                "path": item["path"],
                "name": layer_name,
                "layerId": layer_id,
                "start": temporal_layers.format_time(item["start"], unit),
                "end": temporal_layers.format_time(end, unit),
                "timeSpan": metadata[temporal_layers.TIME_SPAN_KEY],
            }
        )

    state = temporal_layers.merged_timeline_state(
        map_obj.project,
        speed=speed,
        loop=loop,
        autoplay=autoplay,
        previous_state=previous_state,
    )
    if state is None:
        raise ToolInputError("could not build the Time Slider state for the rasters")
    map_obj.set_plugin_state(temporal_layers.TIME_SLIDER_PLUGIN, state, activate=True)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "layers": timeline,
        "granularity": unit,
        "timeRange": {
            "start": state["startDate"],
            "end": state["endDate"],
        },
        "plugin": temporal_layers.TIME_SLIDER_PLUGIN,
        "pluginState": state,
    }


@locked
def clear_timeline(workspace: Workspace, map_obj: Map) -> dict[str, Any]:
    """Remove the Time Slider plugin and unbind temporal metadata from layers."""
    unbound = 0
    for layer in layers(map_obj):
        metadata = layer.get("metadata")
        removed = False
        if isinstance(metadata, dict):
            for key in (temporal_layers.TIME_SPAN_KEY, temporal_layers.TIME_BINDING_KEY):
                if key in metadata:
                    metadata.pop(key, None)
                    removed = True
        if "timeFilter" in layer:
            layer.pop("timeFilter", None)
            removed = True
        if removed:
            unbound += 1
    map_obj.set_plugin_state(temporal_layers.TIME_SLIDER_PLUGIN, clear=True)
    map_obj.set_plugin_state(temporal_layers.TIME_SLIDER_PLUGIN, activate=False)
    plugins = map_obj.project.get("plugins")
    if isinstance(plugins, dict):
        positions = plugins.get("mapControlPositions")
        if isinstance(positions, dict):
            positions.pop(temporal_layers.TIME_SLIDER_PLUGIN, None)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "plugin": temporal_layers.TIME_SLIDER_PLUGIN,
        "unboundLayers": unbound,
    }


@locked
def add_vector(
    workspace: Workspace,
    map_obj: Map,
    data: str,
    name: str,
    *,
    data_format: str | None = None,
    source_layer: str | None = None,
    style: dict[str, Any] | None = None,
) -> str:
    """Add a vector layer from a path/URL and return its id.

    ``name`` is the layer's display name. ``style`` is applied through the same
    path as :func:`style_layer`.
    """
    name = clean_layer_name(name)
    if not _is_url(data):
        data = str(workspace.resolve(data, must_exist=True))
    layer_id = map_obj.add_vector(
        data, name, data_format=data_format, source_layer=source_layer
    )
    if style:
        styles.apply_style(map_obj.project, layer_id, style)
    persist_map(map_obj, workspace)
    return layer_id


@locked
def add_raster(
    workspace: Workspace,
    map_obj: Map,
    path: str,
    name: str,
    *,
    colormap: str | None = None,
    rescale: list[float] | None = None,
    bands: list[int] | None = None,
    file_url: Callable[[str], str] | None = None,
) -> str:
    """Add a raster (COG/GeoTIFF) layer and return its id.

    ``bands`` selects the bands to draw (1-based) -- ``[1]`` for one band of a
    multi-band file, ``[1, 2, 3]`` for a colour composite. ``rescale`` is a
    ``[min, max]`` stretch for a single band. ``colormap`` is
    one of the names from :func:`list_colormaps` (e.g. ``"viridis"``, ``"gray"``,
    ``"blues"``, ``"terrain"``); omit it to render the raw values.

    A workspace-local ``path`` is validated for confinement/existence and, when
    ``file_url`` is given, embedded as that stable ``/api/files/<rel>`` URL (the
    workspace path is tagged in layer metadata so it can be re-pointed later).
    """
    name = clean_layer_name(name)
    rel = None
    if not _is_url(path):
        workspace.resolve(path, must_exist=True)
        # The app loads a COG: handed a striped GeoTIFF it asks its Python
        # sidecar to convert the file, and this harness embeds the static app
        # without that sidecar, so the conversion could never succeed. Convert
        # here, so every raster any tool wrote is loadable on the map.
        loadable, _ = raster.to_cog_if_needed(workspace, path)
        rel = workspace.relative(loadable)
        path = file_url(rel) if file_url is not None else str(loadable)
    rescale_arg = [list(rescale)] if rescale else None
    layer_id = map_obj.add_raster(
        path, name, bands=bands, colormap=colormap, rescale=rescale_arg
    )
    if rel is not None and file_url is not None:
        _tag_local_source(map_obj, layer_id, rel)
    _complete_raster_state(map_obj, layer_id, bands, colormap, rescale_arg)
    _fill_raster_metadata(map_obj, layer_id, workspace, rel, path)
    persist_map(map_obj, workspace)
    return layer_id


def _fill_raster_metadata(
    map_obj: Map,
    layer_id: str,
    workspace: Workspace,
    rel: str | None,
    path: str,
) -> None:
    """Record WGS84 bounds and band count from the file the layer points at.

    GeoLibre's browser reader enriches a layer after it loads; if that reader
    rejects the file the layer keeps null bounds and the control cannot place or
    fit it. Filling the values here makes the persisted project useful even
    before the browser has read the raster.
    """
    from rasterio.warp import transform_bounds

    layer = find_layer(map_obj, layer_id)
    if layer is None:
        return
    source = rel if rel is not None else path
    try:
        info = raster.raster_info(workspace, source)
        bounds = list(
            transform_bounds(info["crs"], "EPSG:4326", *info["bounds"], densify_pts=21)
        )
    except Exception:  # noqa: BLE001 - an unreadable file is the caller's concern
        return
    metadata = layer.setdefault("metadata", {})
    if not metadata.get("bounds"):
        metadata["bounds"] = [round(float(value), 6) for value in bounds]
    if not metadata.get("bandCount"):
        metadata["bandCount"] = int(info["count"])


def _complete_raster_state(
    map_obj: Map,
    layer_id: str,
    bands: list[int] | None,
    colormap: str | None,
    rescale: list[list[float]] | None,
) -> None:
    """Fill the raster-control defaults before the app ever sees the layer.

    GeoLibre's bundled layer control expects a complete raster state (including
    ``gamma``) and its restore path can render before its own normalizer runs.
    Persisting the defaults here avoids a transient
    ``e.gamma.toFixed is not a function`` error when the layer lands on the map.
    """
    layer = find_layer(map_obj, layer_id)
    if layer is None:
        return
    metadata = layer.setdefault("metadata", {})
    state = metadata.setdefault("rasterState", {})
    band_list = list(bands) if bands else [1]
    state.setdefault("mode", "rgb" if len(band_list) >= 3 else "single")
    state.setdefault("bands", band_list)
    state.setdefault("rescale", rescale)
    state.setdefault("colormap", colormap or "gray")
    state.setdefault("reversed", False)
    state.setdefault("nodata", "auto")
    state.setdefault("gamma", 1)
    state.setdefault("stretch", "linear")
    state.setdefault("opacity", 1)
    state.setdefault("visible", True)
    state.setdefault("minZoom", 0)
    state.setdefault("maxZoom", 24)


@locked
def add_tile_layer(
    workspace: Workspace, map_obj: Map, url: str, name: str, attribution: str | None = None
) -> str:
    """Add an XYZ tile layer and return its id."""
    layer_id = map_obj.add_tile_layer(url, clean_layer_name(name), attribution=attribution)
    persist_map(map_obj, workspace)
    return layer_id


@locked
def add_wms(
    workspace: Workspace,
    map_obj: Map,
    endpoint: str,
    layers: str,
    name: str,
    styles: str | None = None,
) -> str:
    """Add a WMS tiled layer and return its id.

    ``styles`` is the service's ``STYLES`` parameter; an empty string asks for the
    default style, which is also what a caller who passes nothing means. It must
    reach the layer builder as a string: GeoLibre encodes the query with
    ``urllib.parse.quote``, which rejects ``None`` ("quote_from_bytes() expected
    bytes") and would fail the whole call.

    A service that selects its frame by date carries that date on the endpoint
    (``.../wms.cgi?TIME=2026-09-24``); the builder appends its own parameters to
    whatever query is already there, so the date survives.
    """
    layer_id = map_obj.add_wms(
        endpoint, layers, clean_layer_name(name), styles=styles or ""
    )
    persist_map(map_obj, workspace)
    return layer_id


@locked
def add_wmts(
    workspace: Workspace,
    map_obj: Map,
    url: str,
    name: str,
    *,
    tile_size: int = 256,
) -> str:
    """Add a WMTS tile layer from a ``{z}/{y}/{x}`` URL template."""
    layer_id = map_obj.add_wmts(url, clean_layer_name(name), tile_size=tile_size)
    persist_map(map_obj, workspace)
    return layer_id


@locked
def set_view(
    workspace: Workspace,
    map_obj: Map,
    center: list[float] | None = None,
    zoom: float | None = None,
) -> dict:
    """Center/zoom the map. ``center`` is ``[lng, lat]``."""
    if center is not None:
        map_obj.set_center(center[0], center[1], zoom=zoom)
    elif zoom is not None:
        map_obj.set_zoom(zoom)
    persist_map(map_obj, workspace)
    return {"status": "applied", "mapView": deepcopy(map_obj.project.get("mapView"))}


@locked
def set_basemap(workspace: Workspace, map_obj: Map, basemap: str) -> dict:
    """Set the background basemap (name or MapLibre style URL)."""
    map_obj.set_basemap(basemap)
    persist_map(map_obj, workspace)
    return {"status": "applied", "basemap": basemap}


#: Known raster basemaps, mirrored from GeoLibre's app catalog (``RASTER_BASEMAPS``
#: in the bundled maplibre-geoagent build). A MapLibre style URL cannot express
#: these — ``basemapStyleUrl`` takes a vector style JSON — so each is an XYZ
#: template added as an ordinary raster layer. Attribution is the provider's,
#: as the app requires.
RASTER_BASEMAPS: dict[str, dict[str, str]] = {
    "google_satellite": {
        "name": "Google Satellite",
        "url": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "attribution": "Google",
    },
    "google_hybrid": {
        "name": "Google Hybrid",
        "url": "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        "attribution": "Google",
    },
    "esri_world_imagery": {
        "name": "Esri World Imagery",
        "url": (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        ),
        "attribution": "Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    },
}


@locked
def add_basemap(
    workspace: Workspace,
    map_obj: Map,
    basemap: str,
    *,
    name: str | None = None,
    url: str | None = None,
    attribution: str | None = None,
) -> dict:
    """Add a known raster basemap (satellite/imagery) beneath the other layers.

    ``basemap`` names a provider in :data:`RASTER_BASEMAPS`
    (``google_satellite``, ``google_hybrid``, ``esri_world_imagery``; dashes and
    spaces are accepted), or pass ``url`` with any XYZ template. Unlike
    :func:`set_basemap`, which swaps the MapLibre vector *style*, this adds a
    layer and moves it to the bottom of the draw order, so analysis layers stay
    on top. Raises :class:`ToolInputError` when the name is unknown and no
    ``url`` is given.
    """
    key = str(basemap or "").strip().lower().replace("-", "_").replace(" ", "_")
    entry = RASTER_BASEMAPS.get(key)
    if url is None:
        if entry is None:
            options = ", ".join(sorted(RASTER_BASEMAPS))
            raise ToolInputError(
                f"unknown basemap {basemap!r}; expected one of {options}, or a url"
            )
        url = entry["url"]
        attribution = attribution or entry["attribution"]
    layer_name = clean_layer_name(
        name or (entry["name"] if entry else key) or "Basemap"
    )
    layer_id = add_tile_layer(workspace, map_obj, url, layer_name, attribution)
    map_obj.move_layer(layer_id, 0)
    persist_map(map_obj, workspace)
    return {"status": "applied", "layer": layer_id, "name": layer_name, "url": url}


#: Swipe placeholder selecting the basemap as one side of the comparison.
#: Geolibre's own sentinel, not a second copy of the literal: it crosses this
#: boundary in both directions, so one definition has to win.
BASEMAP_SIDE = geolibre_authoring.BASEMAP_LAYER_ID


def _refs(value: str | Iterable[str]) -> list[str]:
    """Return layer references from a single name or a list of them.

    A bare name is the common call, and iterating it directly would split it into
    characters ("unknown layer 'R'").
    """
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _layer_ids(map_obj: Map, refs: list[str]) -> list[str]:
    """Resolve layer references (id or display name) to layer ids.

    ``__basemap__`` passes through: GeoLibre's split map can compare a layer
    against the basemap itself, which is how "before/after imagery over the
    basemap" is expressed.
    """
    known = layers(map_obj)
    ids = {str(layer.get("id")) for layer in known}
    by_name = {str(layer.get("name")): str(layer.get("id")) for layer in known}
    resolved: list[str] = []
    for ref in refs:
        if ref == BASEMAP_SIDE:
            resolved.append(ref)
        elif ref in ids:
            resolved.append(ref)
        elif ref in by_name:
            resolved.append(by_name[ref])
        else:
            raise ToolInputError(
                f"unknown layer {ref!r}; call describe_map for the layer ids and names"
            )
    return resolved


@locked
def swipe_compare(
    workspace: Workspace,
    map_obj: Map,
    left: str | list[str],
    right: str | list[str],
    orientation: str = "vertical",
    position: float = 50,
    control_position: str = "top-right",
) -> dict:
    """Configure the split-map (swipe) control between two sets of layers.

    ``left``/``right`` are layer ids or display names — one name or a list of them
    — and ``__basemap__`` stands for the background map. ``orientation`` is
    ``vertical`` or ``horizontal``; ``position`` is the initial slider percentage;
    ``control_position`` is which corner holds the handle. GeoLibre draws the two
    sides as one comparison, so the layers stay in the project and remain
    individually styleable.
    """
    left_ids = _layer_ids(map_obj, _refs(left))
    right_ids = _layer_ids(map_obj, _refs(right))
    if not left_ids or not right_ids:
        raise ToolInputError("swipe_compare needs at least one layer on each side")
    try:
        state = geolibre_authoring.add_swipe(
            map_obj.project,
            left_layers=left_ids,
            right_layers=right_ids,
            orientation=orientation,
            position=position,
            control_position=control_position,
        )
    except ValueError as exc:
        raise ToolInputError(str(exc)) from exc
    persist_map(map_obj, workspace)
    return {"status": "applied", "swipe": state}


@locked
def clear_swipe(workspace: Workspace, map_obj: Map) -> dict:
    """Remove the split-map control and its saved state.

    The two sides are layers like any other, so they stay in the project; only
    the control is deactivated and forgotten. Removing the plugin id from
    ``activePluginIds`` is what makes GeoLibre unmount it on restore, and
    dropping the settings blob keeps a later project load from bringing it back.
    """
    plugins = geolibre_project.ensure_plugins_block(map_obj.project)
    plugins["activePluginIds"] = [
        plugin_id
        for plugin_id in plugins["activePluginIds"]
        if plugin_id != geolibre_project.SWIPE_PLUGIN_ID
    ]
    plugins["settings"].pop(geolibre_project.SWIPE_PLUGIN_ID, None)
    plugins["mapControlPositions"].pop(geolibre_project.SWIPE_PLUGIN_ID, None)
    persist_map(map_obj, workspace)
    return {"status": "cleared", "swipe": None}


@locked
def style_layer(
    workspace: Workspace, map_obj: Map, layer: str, style: dict[str, Any]
) -> dict:
    """Merge style overrides onto a layer (e.g. ``{"fillColor": "#ff0000"}``).

    ``layer`` is a layer id or display name. ``style`` uses GeoLibre's own
    style keys -- ``fillColor``, ``strokeColor``, ``strokeWidth``,
    ``fillOpacity``, ``circleRadius``, ... -- plus the nested text-label object::

        {"labels": {"enabled": true, "field": "pop_fmt", "size": 13}}

    Label text needs both ``labels.enabled`` and a ``field`` naming a feature
    property. A point layer draws circle markers unless told otherwise, so a
    text-only label layer also sets ``{"circleRadius": 0}``.

    A few foreign names are translated (``textField`` -> ``labels.field``,
    ``color`` -> ``strokeColor``); every other unknown key is rejected rather
    than accepted as the silent no-op GeoLibre makes of it. Call
    :func:`list_style_keys` for the full vocabulary.

    The result carries the layer's complete, rendered style, so the caller can
    read back what the map will draw.
    """
    target, merged = styles.apply_style(map_obj.project, layer, style)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "layer": target.get("name"),
        "layerId": target.get("id"),
        "style": merged,
    }


@locked
def classify_layer(
    workspace: Workspace,
    map_obj: Map,
    layer: str,
    column: str,
    palette: str = "viridis",
    method: str = "quantile",
    k: int = 5,
) -> dict:
    """Symbolize a GeoJSON layer as a choropleth on a numeric ``column``.

    ``method`` is ``"quantile"`` or ``"equal-interval"``; ``k`` is the class
    count; ``palette`` is a color-ramp name.
    """
    project = map_obj.project
    target = styles.resolve(project, layer)
    try:
        fragment = geolibre_authoring.build_choropleth_style(
            geolibre_authoring.column_values(target, column),
            column,
            class_count=k,
            colormap=palette,
            scheme=method,
        )
    except ValueError as exc:
        raise ToolInputError(str(exc)) from exc
    _, merged = styles.apply_style(project, target["id"], fragment)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "layer": target.get("name"),
        "layerId": target.get("id"),
        "column": column,
        "palette": palette,
        "method": method,
        "classes": k,
        "style": merged,
    }


@locked
def set_layer_visibility(
    workspace: Workspace, map_obj: Map, layer: str, visible: bool
) -> dict:
    """Show or hide a layer."""
    map_obj.set_layer_visibility(layer, visible)
    persist_map(map_obj, workspace)
    return {"status": "applied", "layer": layer, "visible": visible}


@locked
def set_layer_opacity(
    workspace: Workspace, map_obj: Map, layer: str, opacity: float
) -> dict:
    """Set a layer's opacity in ``[0, 1]``."""
    map_obj.set_layer_opacity(layer, opacity)
    persist_map(map_obj, workspace)
    return {"status": "applied", "layer": layer, "opacity": opacity}


@locked
def remove_layer(workspace: Workspace, map_obj: Map, layer: str) -> dict:
    """Remove a layer by id or display name."""
    map_obj.remove_layer(layer)
    persist_map(map_obj, workspace)
    return {"status": "applied", "removed": layer}


@locked
def clear_layers(workspace: Workspace, map_obj: Map) -> dict:
    """Remove all layers from the map."""
    map_obj.clear_layers()
    persist_map(map_obj, workspace)
    return {"status": "applied", "layerCount": 0}


@locked
def add_legend(
    workspace: Workspace,
    map_obj: Map,
    title: str | None = None,
    items: dict[str, str] | None = None,
    shape: str = "square",
) -> dict:
    """Add a legend. ``items`` maps label -> CSS color."""
    map_obj.add_legend(title=title, legend_dict=items, shape=shape)
    persist_map(map_obj, workspace)
    return {"status": "applied", "title": title, "items": items, "shape": shape}


@locked
def add_colorbar(
    workspace: Workspace,
    map_obj: Map,
    colormap: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> dict:
    """Add a colorbar for a continuous (single-band) raster.

    ``colormap`` is one of the names from :func:`list_colormaps`.
    """
    map_obj.add_colorbar(colormap=colormap, vmin=vmin, vmax=vmax)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "colormap": colormap,
        "min": vmin,
        "max": vmax,
    }


@locked
def fit_bounds(workspace: Workspace, map_obj: Map, bounds: list[float]) -> dict:
    """Fit the map camera and return confirmation of the resulting view."""
    map_obj.fit_project_bounds(bounds)
    persist_map(map_obj, workspace)
    return {
        "status": "applied",
        "mapView": deepcopy(map_obj.project.get("mapView")),
    }


@locked
def save_map(workspace: Workspace, map_obj: Map, path: str) -> Path:
    """Save the current project under ``maps/``; returns the written path."""
    out = workspace.resolve_under(workspace.maps, path)
    map_obj.save_project(str(out))
    return out


@locked
def export_html(
    workspace: Workspace, map_obj: Map, path: str, title: str = "GeoLibre Map"
) -> Path:
    """Export the map as a standalone HTML page under ``results/``."""
    out = workspace.resolve_under(workspace.results, path)
    map_obj.to_html(str(out), title=title)
    return out
