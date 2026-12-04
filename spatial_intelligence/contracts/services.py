"""Service-bag keys shared across layers without importing those layers."""

#: The configured model's image-input profile.
VISION_SERVICE = "vision.service"

#: The request/response bridge to the live map canvas.
CAPTURE_SERVICE = "map.capture"

#: One-shot map queries (currently the user's drawn sketches).
MAP_BRIDGE_SERVICE = "map.bridge"

#: The open workspace's searchable conversation index.
CONVERSATION_SERVICE = "conversation.store"

#: The configured data-source registry (providers plus enabled/disabled state).
DATA_SOURCES_SERVICE = "data.sources"

#: The open report store.
REPORT_SERVICE = "report.store"

#: Read-only access to the notebook for the report agent.
NOTEBOOK_SERVICE = "notebook.reader"

#: The report run's isolated map session.
REPORT_MAPS_SERVICE = "report.maps"

__all__ = [
    "CAPTURE_SERVICE",
    "CONVERSATION_SERVICE",
    "DATA_SOURCES_SERVICE",
    "MAP_BRIDGE_SERVICE",
    "NOTEBOOK_SERVICE",
    "REPORT_MAPS_SERVICE",
    "REPORT_SERVICE",
    "VISION_SERVICE",
]
