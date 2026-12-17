"""GeoLibre Time Slider metadata: timestamps, bindings, and plugin state."""

from __future__ import annotations

import calendar
import math
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from ..contracts.errors import ToolInputError

TIME_SLIDER_PLUGIN = "maplibre-gl-time-slider"
TIME_BINDING_KEY = "timeBinding"
TIME_SPAN_KEY = "timeSpan"
GRANULARITIES = ("hour", "day", "month", "year")

_DAY_MS = 86_400_000
_MS_THRESHOLD = 1e11
_SEC_THRESHOLD = 1e8
_DATE_ONLY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")


def _from_ms(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)


def _to_ms(value: datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp() * 1000)


def parse_time_value(value: Any) -> tuple[int, str] | None:
    """Return ``(epoch_ms, value_kind)`` for a GeoLibre-supported timestamp."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, datetime):
        return _to_ms(value), "isoDateTime"
    if isinstance(value, date):
        return _to_ms(datetime(value.year, value.month, value.day, tzinfo=timezone.utc)), "isoDate"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        magnitude = abs(value)
        if magnitude >= _MS_THRESHOLD:
            return int(value), "epochMs"
        if magnitude >= _SEC_THRESHOLD:
            return int(value * 1000), "epochS"
        if isinstance(value, int) and 1000 <= value <= 9999:
            return _to_ms(datetime(value, 1, 1, tzinfo=timezone.utc)), "year"
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if _NUMBER.match(text):
            return parse_time_value(float(text) if "." in text else int(text))
        cleaned = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            parsed = datetime.fromisoformat(cleaned)
        except ValueError:
            return None
        kind = "isoDate" if _DATE_ONLY.match(text) else "isoDateTime"
        return _to_ms(parsed), kind
    return None


def granularity_for_span(span_ms: float) -> str:
    """GeoLibre's span convention: hour, day, month, or year."""
    if span_ms <= 2 * _DAY_MS:
        return "hour"
    if span_ms <= 120 * _DAY_MS:
        return "day"
    if span_ms <= 1095 * _DAY_MS:
        return "month"
    return "year"


def shift_time(value: int, unit: str, amount: int) -> int:
    moment = _from_ms(value)
    if unit == "hour":
        return _to_ms(moment + timedelta(hours=amount))
    if unit == "day":
        return _to_ms(moment + timedelta(days=amount))
    months = amount if unit == "month" else amount * 12
    index = moment.year * 12 + (moment.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    day = min(moment.day, calendar.monthrange(year, month)[1])
    return _to_ms(moment.replace(year=year, month=month, day=day))


def format_time(value: int, granularity: str) -> str:
    moment = _from_ms(value)
    if granularity == "year":
        return f"{moment.year:04d}"
    if granularity == "hour":
        return moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    return moment.strftime("%Y-%m-%d")


def _is_numeric_raw(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)) or (
        isinstance(value, str) and bool(_NUMBER.match(value.strip()))
    )


def _classify_value_kind(raw_values: list[Any]) -> str | None:
    total = numeric = non_numeric = iso_date_only = 0
    year_ok = True
    max_abs = 0.0
    for raw in raw_values:
        if raw is None or raw == "" or isinstance(raw, bool):
            continue
        parsed = parse_time_value(raw)
        if parsed is None:
            continue
        total += 1
        if _is_numeric_raw(raw):
            number = float(raw.strip()) if isinstance(raw, str) else float(raw)
            numeric += 1
            max_abs = max(max_abs, abs(number))
            if not (number.is_integer() and 1000 <= number <= 9999):
                year_ok = False
        else:
            non_numeric += 1
            if isinstance(raw, datetime):
                pass
            elif isinstance(raw, date) or _DATE_ONLY.match(str(raw).strip()):
                iso_date_only += 1
    if total == 0 or (numeric and non_numeric):
        return None
    if non_numeric == 0:
        if year_ok and numeric == total:
            return "year"
        return "epochMs" if max_abs >= _MS_THRESHOLD else "epochS"
    return "isoDate" if iso_date_only == total else "isoDateTime"


def analyze_values(values: list[Any]) -> dict[str, Any] | None:
    """Summarize timestamp-like values for inventory and binding checks."""
    present = [value for value in values if value is not None and value != ""]
    parsed = [result for value in present if (result := parse_time_value(value)) is not None]
    if not present or not parsed:
        return None
    value_kind = _classify_value_kind(present)
    if value_kind is None:
        return None
    stamps = [stamp for stamp, _ in parsed]
    minimum, maximum = min(stamps), max(stamps)
    span = maximum - minimum
    if span <= 0:
        span = _DAY_MS
    return {
        "coverage": round(len(parsed) / len(present), 3),
        "valueKind": value_kind,
        "minMs": minimum,
        "maxMs": maximum,
        "granularity": granularity_for_span(span),
        "count": len(parsed),
    }


def build_binding(
    features: list[dict[str, Any]],
    time_property: str,
    *,
    window_before: int = 0,
    window_after: int = 1,
    cumulative: bool = False,
    granularity: str | None = None,
) -> dict[str, Any]:
    """Build GeoLibre's ``metadata.timeBinding`` from GeoJSON features."""
    name = str(time_property or "").strip()
    if not name:
        raise ToolInputError("time_property must be a non-empty property name")
    if not features:
        raise ToolInputError("the GeoJSON has no features to bind to a timeline")
    for key, label in ((window_before, "window_before"), (window_after, "window_after")):
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise ToolInputError(f"{label} must be a non-negative integer")
    if granularity is not None and granularity not in GRANULARITIES:
        raise ToolInputError(f"granularity must be one of {', '.join(GRANULARITIES)}")

    raw_values: list[Any] = []
    for index, feature in enumerate(features, start=1):
        props = feature.get("properties") if isinstance(feature, dict) else None
        if not isinstance(props, dict):
            raise ToolInputError(f"feature {index} has no properties object")
        value = props.get(name)
        if parse_time_value(value) is None:
            raise ToolInputError(
                f"feature {index} has no parseable {name!r} timestamp: {value!r}"
            )
        raw_values.append(value)

    analysis = analyze_values(raw_values)
    if analysis is None or analysis["coverage"] < 1:
        raise ToolInputError(
            f"property {name!r} mixes numeric and text timestamps; use one form"
        )
    value_kind = analysis["valueKind"]
    if value_kind in {"isoDate", "isoDateTime"}:
        forms = {
            bool(_DATE_ONLY.match(str(value).strip()))
            for value in raw_values
        }
        if len(forms) > 1:
            raise ToolInputError(
                f"property {name!r} mixes date-only and date-time values; use one form"
            )
    if value_kind == "isoDateTime":
        for value in raw_values:
            text = value.strip() if isinstance(value, str) else ""
            if not _ISO_DATETIME.match(text):
                raise ToolInputError(
                    f"property {name!r} datetimes must use YYYY-MM-DDTHH:MM:SS in UTC"
                )
            cleaned = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            parsed = datetime.fromisoformat(cleaned)
            if parsed.tzinfo is not None and parsed.utcoffset() != timedelta(0):
                raise ToolInputError(f"property {name!r} datetimes must be in UTC")

    selected = granularity or analysis["granularity"]
    minimum = int(analysis["minMs"])
    maximum = int(analysis["maxMs"])
    if maximum <= minimum:
        maximum = shift_time(minimum, selected, 1)
    binding: dict[str, Any] = {
        "property": name,
        "valueKind": value_kind,
        "min": minimum,
        "max": maximum,
        "granularity": selected,
        "window": {"unit": selected, "before": int(window_before), "after": int(window_after)},
    }
    if cumulative:
        binding["cumulative"] = True
    return binding


def time_span(start_ms: int, end_ms: int | None = None) -> dict[str, int | None]:
    """Build a raster layer's ``metadata.timeSpan``."""
    return {"begin": int(start_ms), "end": None if end_ms is None else int(end_ms)}


def slider_state(
    binding: dict[str, Any],
    *,
    speed: int = 1000,
    loop: bool = True,
    autoplay: bool = False,
    dates: list[Any] | None = None,
    current_date: Any = None,
) -> dict[str, Any]:
    """Build the Time Slider plugin's saved project state."""
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed <= 0:
        raise ToolInputError("speed must be a positive number of milliseconds")
    granularity = str(binding.get("granularity") or "day")
    if granularity not in GRANULARITIES:
        raise ToolInputError(f"granularity must be one of {', '.join(GRANULARITIES)}")

    formatted_dates: list[str] | None = None
    if dates is not None:
        parsed_dates = []
        for raw in dates:
            parsed = parse_time_value(raw)
            if parsed is None:
                raise ToolInputError(f"unsupported timeline date: {raw!r}")
            parsed_dates.append(parsed[0])
        if not parsed_dates:
            raise ToolInputError("dates must not be empty")
        parsed_dates = sorted(set(parsed_dates))
        formatted_dates = [format_time(value, granularity) for value in parsed_dates]
        start_ms, end_ms = parsed_dates[0], parsed_dates[-1]
    else:
        start_ms, end_ms = int(binding["min"]), int(binding["max"])

    if current_date is None:
        current_ms = start_ms
    else:
        parsed_current = parse_time_value(current_date)
        if parsed_current is None:
            raise ToolInputError(f"unsupported current_date: {current_date!r}")
        current_ms = parsed_current[0]

    state: dict[str, Any] = {
        "startDate": format_time(start_ms, granularity),
        "endDate": format_time(end_ms, granularity),
        "granularity": granularity,
        "granularities": list(GRANULARITIES),
        "currentDate": format_time(current_ms, granularity),
        "speed": int(speed),
        "loop": bool(loop),
        "autoPlay": bool(autoplay),
        "collapsed": False,
        "sources": [],
    }
    if formatted_dates:
        state["dates"] = formatted_dates
    return state


def timeline_summary(project: dict[str, Any]) -> dict[str, Any] | None:
    """Return the map's Time Slider state and bound layers, for verification."""
    plugins = project.get("plugins") if isinstance(project, dict) else None
    if not isinstance(plugins, dict):
        plugins = {}
    settings = plugins.get("settings")
    state = settings.get(TIME_SLIDER_PLUGIN) if isinstance(settings, dict) else None
    active_ids = plugins.get("activePluginIds")
    active = isinstance(active_ids, list) and TIME_SLIDER_PLUGIN in active_ids
    frames: list[dict[str, Any]] = []
    bindings: list[dict[str, Any]] = []
    for layer in project.get("layers") or []:
        metadata = layer.get("metadata") if isinstance(layer, dict) else None
        if not isinstance(metadata, dict):
            continue
        base = {"layerId": layer.get("id"), "name": layer.get("name")}
        if isinstance(metadata.get(TIME_SPAN_KEY), dict):
            frames.append({**base, **metadata[TIME_SPAN_KEY]})
        if isinstance(metadata.get(TIME_BINDING_KEY), dict):
            bindings.append({**base, **metadata[TIME_BINDING_KEY]})
    if not (state or frames or bindings):
        return None
    return {
        "plugin": TIME_SLIDER_PLUGIN,
        "active": active,
        "state": state,
        "frames": frames,
        "bindings": bindings,
    }


__all__ = [
    "GRANULARITIES",
    "TIME_BINDING_KEY",
    "TIME_SLIDER_PLUGIN",
    "TIME_SPAN_KEY",
    "analyze_values",
    "build_binding",
    "format_time",
    "granularity_for_span",
    "parse_time_value",
    "shift_time",
    "slider_state",
    "time_span",
    "timeline_summary",
]
