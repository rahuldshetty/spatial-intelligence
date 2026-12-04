/* Report page API. One module owns the report id and every URL. */

let reportId = null;

export function configure(id) {
  reportId = id;
}

export function id() {
  return reportId;
}

async function request(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const payload = await response.json();
      if (payload.detail) {
        detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      }
    } catch (_) {
      /* keep the status text */
    }
    throw new Error(detail);
  }
  return response.json();
}

function base() {
  return "/api/reports/" + encodeURIComponent(reportId);
}

export function getReport() {
  return request("GET", base());
}

export function updateReport(patch) {
  return request("PUT", base(), patch);
}

export function addSection(title, options = {}) {
  return request("POST", base() + "/sections", {
    title,
    description: options.description || "",
    layout: options.layout || "single",
    index: options.index,
  });
}

export function updateSection(sectionId, patch) {
  return request("PUT", base() + "/sections/" + encodeURIComponent(sectionId), patch);
}

export function deleteSection(sectionId) {
  return request("DELETE", base() + "/sections/" + encodeURIComponent(sectionId));
}

export function addBlock(sectionId, block) {
  return request(
    "POST",
    base() + "/sections/" + encodeURIComponent(sectionId) + "/blocks",
    block
  );
}

export function updateBlock(blockId, patch) {
  return request("PUT", base() + "/blocks/" + encodeURIComponent(blockId), { patch });
}

export function deleteBlock(blockId) {
  return request("DELETE", base() + "/blocks/" + encodeURIComponent(blockId));
}

export function moveBlock(blockId, sectionId, index) {
  return request("POST", base() + "/blocks/" + encodeURIComponent(blockId) + "/move", {
    section_id: sectionId,
    index,
  });
}

export function renderMaps() {
  return request("POST", base() + "/render-maps");
}

export function renderBlock(blockId, side) {
  const query = side ? "?side=" + encodeURIComponent(side) : "";
  return request(
    "POST",
    base() + "/blocks/" + encodeURIComponent(blockId) + "/render" + query
  );
}

export function saveSnapshot(blockId, image, view, mapRevision, side) {
  return request("POST", base() + "/blocks/" + encodeURIComponent(blockId) + "/snapshot", {
    image,
    view,
    map_revision: mapRevision,
    side: side || null,
  });
}

export function getMapProject(mapId) {
  return request("GET", base() + "/maps/" + encodeURIComponent(mapId) + "/project");
}

export function saveMapProject(mapId, project) {
  return request("PUT", base() + "/maps/" + encodeURIComponent(mapId) + "/project", {
    project,
  });
}

export function createMap(name, source = "empty") {
  return request("POST", base() + "/maps", { name, source });
}

export function renameMap(mapId, name) {
  return request("PUT", base() + "/maps/" + encodeURIComponent(mapId), { name });
}

export function deleteMap(mapId) {
  return request("DELETE", base() + "/maps/" + encodeURIComponent(mapId));
}

export function chat(text) {
  return request("POST", base() + "/chat", { text });
}

export function stopChat() {
  return request("POST", base() + "/chat/stop");
}

export function fileUrl(rel) {
  return rel ? "/api/files/" + String(rel).split("/").map(encodeURIComponent).join("/") : "";
}
