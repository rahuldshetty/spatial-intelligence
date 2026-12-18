"""Scan workspace files for temporal rasters, vectors, and STAC Items."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ..contracts.errors import ToolInputError
from ..map import temporal
from ..workspace import Workspace
from ..workspace.files import is_harness_file

_RASTER_SUFFIXES = {".tif", ".tiff", ".vrt", ".jp2", ".img"}
_VECTOR_SUFFIXES = {".geojson", ".gpkg", ".shp", ".fgb"}
_DATE_TOKEN = re.compile(r"(?<!\d)(\d{4})[-_]?(\d{2})[-_]?(\d{2})(?!\d)")
MAX_JSON_BYTES = 50 * 1024 * 1024
MAX_SAMPLE_ROWS = 500
MIN_COVERAGE = 0.6


def _date_from_name(stem: str) -> str | None:
    for match in _DATE_TOKEN.finditer(stem):
        try:
            value = date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            continue
        return value.isoformat()
    return None


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return _clean_value(value.item())
        except (TypeError, ValueError):
            return value
    if str(value) in {"NaT", "nan", "None"}:
        return None
    return value


def _stac_item(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    properties = data.get("properties")
    is_item = (
        isinstance(properties, dict)
        and (data.get("type") == "Feature" or "stac_version" in data)
        and ("stac_version" in data or "assets" in data)
        and (
            properties.get("datetime") is not None
            or properties.get("start_datetime") is not None
        )
    )
    if not is_item:
        return None
    raw = properties.get("datetime") or properties.get("start_datetime")
    parsed = temporal.parse_time_value(raw)
    if parsed is None:
        return None
    stamp, kind = parsed
    granularity = "hour" if kind == "isoDateTime" else "day"
    assets = []
    for asset_id, asset in (data.get("assets") or {}).items():
        if not isinstance(asset, dict) or not isinstance(asset.get("href"), str):
            continue
        assets.append(
            {
                "id": str(asset.get("id") or asset_id),
                "href": asset["href"],
                "media_type": asset.get("media_type"),
                "role": asset.get("roles") or asset.get("role"),
            }
        )
    return {
        "datetime": temporal.format_time(stamp, granularity),
        "end_datetime": properties.get("end_datetime"),
        "assets": assets,
    }


def _scan_vector(path: Path) -> list[dict[str, Any]]:
    import pyogrio

    if path.suffix.lower() in {".gpkg", ".fgb"}:
        try:
            layers = [str(row[0]) for row in pyogrio.list_layers(path)]
        except Exception as exc:  # noqa: BLE001 - unreadable input is reported
            raise ToolInputError(f"could not list layers in {path.name}: {exc}") from exc
    else:
        layers = [None]

    results = []
    for layer in layers:
        try:
            frame = pyogrio.read_dataframe(
                path,
                layer=layer,
                max_features=MAX_SAMPLE_ROWS,
                read_geometry=False,
            )
        except Exception as exc:  # noqa: BLE001 - unreadable input is reported
            raise ToolInputError(f"could not read {path.name}: {exc}") from exc
        if frame.empty:
            continue
        columns = []
        for name in frame.columns:
            raw_values = [_clean_value(value) for value in frame[name].tolist()]
            analysis = temporal.analyze_values(raw_values)
            if analysis is None or analysis["coverage"] < MIN_COVERAGE:
                continue
            columns.append(
                {
                    "property": str(name),
                    "coverage": analysis["coverage"],
                    "valueKind": analysis["valueKind"],
                    "min": temporal.format_time(
                        analysis["minMs"], analysis["granularity"]
                    ),
                    "max": temporal.format_time(
                        analysis["maxMs"], analysis["granularity"]
                    ),
                    "granularity": analysis["granularity"],
                    "count": analysis["count"],
                }
            )
        if columns:
            columns.sort(key=lambda item: (-item["coverage"], -item["count"]))
            results.append(
                {
                    "layer": layer,
                    "sampled": len(frame),
                    "time_columns": columns,
                }
            )
    return results


def scan_temporal(workspace: Workspace, subdir: str = "", pattern: str = "*") -> dict:
    """Return dated rasters, STAC Items, and timestamped vector layers."""
    rasters: list[dict[str, Any]] = []
    stac_items: list[dict[str, Any]] = []
    vectors: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for rel in workspace.list_files(subdir, pattern):
        if is_harness_file(rel):
            continue
        try:
            path = workspace.resolve(rel, must_exist=True)
        except Exception as exc:  # noqa: BLE001 - report the skipped file
            skipped.append({"path": rel, "reason": str(exc)})
            continue
        suffix = path.suffix.lower()

        if suffix in _RASTER_SUFFIXES:
            stamp = _date_from_name(path.stem)
            if stamp is None:
                skipped.append({"path": rel, "reason": "no YYYYMMDD or YYYY-MM-DD date in filename"})
            else:
                rasters.append({"path": rel, "timestamp": stamp, "source": "filename"})
            continue

        if suffix == ".json":
            item = _stac_item(path)
            if item is not None:
                stac_items.append({"path": rel, **item})
                continue
            try:
                head = path.read_text(encoding="utf-8")[:200].lstrip()
            except OSError:
                head = ""
            if not head.startswith(("{", "[")):
                skipped.append({"path": rel, "reason": "not a STAC Item or GeoJSON"})
                continue
            if suffix not in _VECTOR_SUFFIXES and "FeatureCollection" not in head:
                skipped.append({"path": rel, "reason": "not a STAC Item or GeoJSON"})
                continue

        if suffix in _VECTOR_SUFFIXES or suffix == ".json":
            try:
                layers = _scan_vector(path)
            except ToolInputError as exc:
                skipped.append({"path": rel, "reason": str(exc)})
                continue
            if layers:
                for layer in layers:
                    vectors.append({"path": rel, **layer})
            else:
                skipped.append({"path": rel, "reason": "no timestamp-like property found"})

    return {
        "rasters": rasters,
        "stac_items": stac_items,
        "vectors": vectors,
        "skipped": skipped,
    }


__all__ = ["scan_temporal"]
