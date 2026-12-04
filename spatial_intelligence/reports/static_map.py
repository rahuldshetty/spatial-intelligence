"""Static map previews rendered from a GeoLibre project.

The report page never embeds the GeoLibre UI. Local raster and vector layers
are drawn into a PNG with matplotlib, so previews and exports are stable even
when the browser map is unavailable.
"""

from __future__ import annotations

import io
from pathlib import Path
from urllib.parse import unquote

import numpy as np

MAX_WIDTH = 1200
MAX_HEIGHT = 750


def _workspace_path(root: Path, layer: dict) -> Path | None:
    metadata = layer.get("metadata") or {}
    rel = metadata.get("geoaiSourcePath")
    if not rel:
        source = layer.get("source") or {}
        url = source.get("url") if isinstance(source, dict) else None
        if isinstance(url, str) and "/api/files/" in url:
            rel = unquote(url.split("/api/files/", 1)[1])
    if not rel:
        return None
    path = (root / str(rel)).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _extent(project: dict, layers: list[dict]) -> list[float] | None:
    view = project.get("mapView") or {}
    bbox = view.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return [float(value) for value in bbox]
    boxes = []
    for layer in layers:
        bounds = (layer.get("metadata") or {}).get("bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
            boxes.append([float(value) for value in bounds])
    if not boxes:
        return None
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def _colormap(name: str | None):
    from matplotlib import colormaps

    candidate = str(name or "gray").strip()
    for key in (candidate, candidate.capitalize(), candidate.lower()):
        if key in colormaps:
            return colormaps[key]
    return colormaps["gray"]


def _draw_raster(ax, path: Path, layer: dict) -> None:
    import rasterio

    metadata = layer.get("metadata") or {}
    state = metadata.get("rasterState") or {}
    bands = state.get("bands") or layer.get("bands") or [1]
    bounds = metadata.get("bounds")
    if not (isinstance(bounds, (list, tuple)) and len(bounds) == 4):
        return
    extent = [bounds[0], bounds[2], bounds[1], bounds[3]]
    opacity = float(layer.get("opacity", 1) or 1)
    with rasterio.open(path) as dataset:
        count = dataset.count
        selected = [min(max(1, int(band)), count) for band in bands]
        height = min(MAX_HEIGHT, dataset.height)
        width = min(MAX_WIDTH, dataset.width)
        data = dataset.read(
            selected, out_shape=(len(selected), height, width), masked=True
        )
        data = np.ma.filled(data.astype(float), np.nan)
    if not len(selected):
        return
    if len(selected) >= 3:
        rgb = np.moveaxis(data[:3], 0, -1).astype(float)
        for index in range(3):
            band = rgb[..., index]
            low, high = np.nanpercentile(band, [2, 98])
            rgb[..., index] = np.clip((band - low) / max(high - low, 1e-9), 0, 1)
        ax.imshow(rgb, extent=extent, origin="upper", alpha=opacity, interpolation="bilinear")
        return
    band = data[0]
    rescale = state.get("rescale")
    if (
        isinstance(rescale, (list, tuple))
        and len(rescale) == 1
        and isinstance(rescale[0], (list, tuple))
        and len(rescale[0]) == 2
    ):
        rescale = rescale[0]
    if isinstance(rescale, (list, tuple)) and len(rescale) == 2:
        low, high = float(rescale[0]), float(rescale[1])
    else:
        low, high = np.nanpercentile(band, [2, 98])
    normalized = np.clip((band - low) / max(high - low, 1e-9), 0, 1)
    mask = ~np.isfinite(normalized)
    if np.nanmax(band) <= 1 and np.nanmin(band) >= 0:
        mask |= band <= 0
    cmap = _colormap(state.get("colormap")).with_extremes(bad=(0, 0, 0, 0))
    ax.imshow(
        np.ma.masked_array(normalized, mask=mask),
        extent=extent,
        origin="upper",
        alpha=opacity,
        cmap=cmap,
        interpolation="bilinear",
    )


def _draw_vector(ax, path: Path, layer: dict) -> None:
    import geopandas as gpd

    try:
        frame = gpd.read_file(path)
    except Exception:
        return
    if frame.empty:
        return
    try:
        frame = frame.to_crs(4326)
    except Exception:
        pass
    style = layer.get("style") or {}
    kind = (frame.geom_type.iloc[0] or "").lower()
    opacity = float(layer.get("opacity", 1) or 1)
    if "point" in kind:
        frame.plot(
            ax=ax,
            color=style.get("fillColor") or "#3b82f6",
            edgecolor=style.get("strokeColor") or "#1e40af",
            markersize=float(style.get("circleRadius") or 5) * 2,
            alpha=opacity,
        )
    elif "line" in kind:
        frame.plot(
            ax=ax,
            color=style.get("strokeColor") or "#1e40af",
            linewidth=float(style.get("strokeWidth") or 2),
            alpha=opacity,
        )
    else:
        frame.plot(
            ax=ax,
            facecolor=style.get("fillColor") or "#3b82f6",
            edgecolor=style.get("strokeColor") or "#1e40af",
            linewidth=float(style.get("strokeWidth") or 1),
            alpha=opacity,
        )


def render_project(project: dict, workspace_root: Path) -> bytes:
    """Render visible local layers of a GeoLibre project to PNG bytes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    layers = [layer for layer in project.get("layers") or [] if layer.get("visible", True)]
    extent = _extent(project, layers)
    if not extent or extent[0] >= extent[2] or extent[1] >= extent[3]:
        extent = [-180, -90, 180, 90]
    width, height = extent[2] - extent[0], extent[3] - extent[1]
    aspect = width / max(height, 1e-9)
    if aspect >= MAX_WIDTH / MAX_HEIGHT:
        fig_width, fig_height = MAX_WIDTH, max(400, int(MAX_WIDTH / aspect))
    else:
        fig_height, fig_width = MAX_HEIGHT, max(600, int(MAX_HEIGHT * aspect))
    figure = Figure(figsize=(fig_width / 100, fig_height / 100), dpi=100)
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot(111)
    ax.set_facecolor("#f1f4f8")
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    if extent != [-180, -90, 180, 90]:
        try:
            import contextily as cx

            cx.add_basemap(
                ax,
                crs="EPSG:4326",
                source=cx.providers.Esri.WorldImagery,
                attribution="",
            )
            ax.text(
                0.995,
                0.005,
                "Esri, Maxar, Earthstar Geographics",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=5,
                color="#6b7280",
            )
        except Exception:
            pass
    for layer in layers:
        path = _workspace_path(workspace_root, layer)
        if path is None:
            continue
        kind = str(layer.get("type") or "").lower()
        try:
            if kind in {"cog", "raster"} or path.suffix.lower() in {".tif", ".tiff"}:
                _draw_raster(ax, path, layer)
            elif path.suffix.lower() in {".geojson", ".gpkg", ".shp", ".json"}:
                _draw_vector(ax, path, layer)
        except Exception:
            continue
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buffer = io.BytesIO()
    canvas.print_png(buffer)
    return buffer.getvalue()
