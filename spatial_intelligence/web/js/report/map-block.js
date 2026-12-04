/* Static report map preview, rendered from a hidden GeoLibre iframe. */

import { el, toast } from "../dom.js";
import { icon } from "../icons.js";
import * as api from "./api.js";

const TIMEOUT = 9000;
const frames = new Map();
let listening = false;
let seq = 0;

function ensureListener() {
  if (listening) return;
  listening = true;
  window.addEventListener("message", (event) => {
    const frame = frames.get(event.source);
    if (!frame || event.origin !== frame.origin) return;
    const data = event.data;
    if (!data || typeof data !== "object") return;
    if (data.type === "geolibre:ready") {
      frame.ready = true;
      frame.flush();
    } else if (data.type === "geolibre:state") {
      frame.project = data.project || null;
    } else if (data.type === "geolibre:result") {
      const pending = frame.pending.get(data.requestId);
      if (!pending) return;
      frame.pending.delete(data.requestId);
      clearTimeout(pending.timer);
      if (data.ok) pending.resolve(data.value);
      else pending.reject(new Error(String(data.value || "map command failed")));
    }
  });
}

function controller(iframe, origin) {
  const frame = {
    iframe,
    origin,
    ready: false,
    project: null,
    pending: new Map(),
    waiters: [],
    flush() {
      const waiters = frame.waiters.splice(0);
      for (const resolve of waiters) resolve();
    },
  };
  frames.set(iframe.contentWindow, frame);
  return frame;
}

function ready(frame) {
  if (frame.ready) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("the map did not become ready")), TIMEOUT);
    frame.waiters.push(() => {
      clearTimeout(timer);
      resolve();
    });
  });
}

function rpc(frame, method, params = {}) {
  return ready(frame).then(
    () =>
      new Promise((resolve, reject) => {
        const requestId = "report-" + Date.now() + "-" + (seq += 1);
        const timer = setTimeout(() => {
          frame.pending.delete(requestId);
          reject(new Error("the map did not answer " + method));
        }, TIMEOUT);
        frame.pending.set(requestId, { resolve, reject, timer });
        frame.iframe.contentWindow.postMessage(
          { type: "geolibre:command", requestId, method, params },
          frame.origin
        );
      })
  );
}

function loadProject(frame, project) {
  return new Promise((resolve) => {
    ready(frame).then(() => {
      frame.iframe.contentWindow.postMessage(
        { type: "geolibre:load-project", seq: ++seq, project },
        frame.origin
      );
      window.setTimeout(resolve, 650);
    });
  });
}

function mapArtifact(report, block) {
  return (report.maps || []).find((item) => item.id === block.map_id) || null;
}

function styledProject(project, view) {
  if (!view) return project;
  return {
    ...project,
    mapView: {
      ...(project.mapView || {}),
      ...(view.center ? { center: view.center } : {}),
      ...(view.zoom != null ? { zoom: view.zoom } : {}),
    },
  };
}

export function createMapBlock(block, ctx) {
  ensureListener();
  const artifact = mapArtifact(ctx.report, block);
  const wrap = el("div", { class: "report-map" });
  const poster = el("div", { class: "report-map-poster" });
  if (block.snapshot) {
    poster.append(
      el("img", {
        src: api.fileUrl(block.snapshot) + "?v=" + encodeURIComponent(block.snapshot_revision || 0),
        alt: block.caption || block.title || "Report map",
      })
    );
  } else {
    poster.append(el("span", { class: "report-map-placeholder", text: "Rendering map preview…" }));
  }
  const status = el("div", { class: "report-map-status" });
  const stage = el("div", { class: "report-map-stage" });
  stage.append(poster);
  wrap.append(stage);

  let iframe = null;
  let frame = null;
  let loading = null;

  function setStatus(text, kind = "") {
    status.textContent = text || "";
    status.className = "report-map-status" + (kind ? " " + kind : "");
  }

  async function load() {
    if (loading) return loading;
    if (!ctx.mapAppUrl || !artifact) {
      setStatus("Live map unavailable", "error");
      return Promise.reject(new Error("Live map unavailable"));
    }
    loading = (async () => {
      setStatus("Rendering map preview…");
      const url = new URL(ctx.mapAppUrl);
      iframe = el("iframe", {
        allow: "fullscreen",
        title: block.title || "Report map",
      });
      iframe.setAttribute(
        "src",
        ctx.mapAppUrl +
          "index.html?embed=1&theme=" +
          encodeURIComponent(ctx.theme || "light") +
          "&layout=embed"
      );
      frame = controller(iframe, url.origin);
      iframe.addEventListener("load", () => {
        frames.set(iframe.contentWindow, frame);
      });
      iframe.className = "report-map-live";
      stage.append(iframe);
      const project = await api.getMapProject(block.map_id);
      await loadProject(frame, styledProject(project, block.view));
      setStatus("");
    })().catch((error) => {
      loading = null;
      setStatus(error.message || String(error), "error");
      throw error;
    });
    return loading;
  }

  async function capture(force = false) {
    const revision = Number(artifact.revision) || 0;
    if (
      !force &&
      block.snapshot &&
      Number(block.snapshot_revision || 0) >= revision
    ) {
      return { image: null, view: block.view };
    }
    if (!artifact) throw new Error("map artifact not found");
    await load();
    const [image, view] = await Promise.all([
      rpc(frame, "toImage", {}),
      rpc(frame, "getView", {}),
    ]);
    await api.saveSnapshot(block.id, image, view, revision, block.side);
    if (image) {
      poster.replaceChildren(el("img", { src: image, alt: block.caption || "" }));
    }
    setStatus("Preview updated", "ok");
    return { image, view };
  }

  const actions = el("div", { class: "report-map-actions" });
  const add = (name, title, action) => {
    const button = el("button", { type: "button", title, "aria-label": title });
    button.append(icon(name, { size: 13 }));
    button.addEventListener("click", () => {
      Promise.resolve()
        .then(action)
        .catch((error) => {
          setStatus(error.message || String(error), "error");
          toast(error.message || String(error), "error");
        });
    });
    actions.append(button);
  };
  add("file-image", "Refresh map preview", () => capture(true));
  wrap.append(actions, status);
  if (block.caption) wrap.append(el("div", { class: "report-map-caption", text: block.caption }));

  const stale = () => {
    const revision = Number(artifact?.revision) || 0;
    return !block.snapshot || Number(block.snapshot_revision || 0) < revision;
  };
  if (stale()) {
    capture().catch((error) => setStatus(error.message || String(error), "error"));
  }

  ctx.registerMap({ block, capture, load });
  return wrap;
}
