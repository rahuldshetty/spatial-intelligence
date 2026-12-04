/* Standalone report page: document, maps, chat, and exports. */

"use strict";

import { connectEvents } from "./events.js";
import { el, openDialog, toast } from "./dom.js";
import { icon } from "./icons.js";
import { renderDocument } from "./report/document.js";
import { appendStep, renderChatPanel, updateChat } from "./report/chat.js";
import { exportDocx, exportHtml, exportPdf, refreshPreviews } from "./report/export.js";
import * as api from "./report/api.js";

const state = {
  reportId: null,
  report: null,
  chat: { turns: [] },
  mapAppUrl: null,
  theme: "light",
  editing: false,
  pendingRender: false,
};
let root;
let scroll;

function reportIdFromPath() {
  const parts = window.location.pathname.split("/").filter(Boolean);
  return parts[parts.length - 1] || "";
}

function isEditing() {
  const active = document.activeElement;
  if (!active || !active.closest || !active.closest("#report-scroll")) return false;
  return (
    active.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)
  );
}

const ctx = {
  get report() {
    return state.report;
  },
  get mapAppUrl() {
    return state.mapAppUrl;
  },
  get theme() {
    return document.documentElement.getAttribute("data-theme") || "light";
  },
  updateReport(patch) {
    return run(() => api.updateReport(patch), "Saved");
  },
  updateSection(sectionId, patch) {
    return run(() => api.updateSection(sectionId, patch));
  },
  deleteSection(sectionId) {
    return run(() => api.deleteSection(sectionId));
  },
  addSection(title) {
    return run(() => api.addSection(title));
  },
  addBlock(sectionId, block) {
    return run(() => api.addBlock(sectionId, block));
  },
  updateBlock(blockId, patch) {
    return run(() => api.updateBlock(blockId, patch));
  },
  deleteBlock(blockId) {
    return run(() => api.deleteBlock(blockId));
  },
  moveBlock(blockId, sectionId, index) {
    return run(() => api.moveBlock(blockId, sectionId, index));
  },
  sendChat(text) {
    return run(() => api.chat(text));
  },
  stopChat() {
    return run(() => api.stopChat());
  },
  async refreshMaps() {
    await api.renderMaps();
    const payload = await api.getReport();
    state.report = payload.report;
    if (payload.chat) state.chat = payload.chat;
    refreshDocument();
    updateChat(state.chat, ctx);
  },
  exportHtml,
  exportDocx,
  exportPdf,
  refreshPreviews,
};

function run(action, savedText) {
  return Promise.resolve()
    .then(action)
    .then((value) => {
      if (savedText) setSaved(savedText);
      return value;
    })
    .catch((error) => {
      toast(error.message || String(error), "error");
      return null;
    });
}

function setSaved(text = "Saved") {
  const node = document.getElementById("report-saved");
  if (!node) return;
  node.textContent = text;
  window.clearTimeout(setSaved.timer);
  setSaved.timer = window.setTimeout(() => {
    node.textContent = "Autosaves";
  }, 1800);
}

function topbar() {
  const bar = el("header", { id: "report-topbar" });
  const back = el("a", { class: "report-back", href: "/", title: "Back to workspace" });
  back.append(icon("chevron-left", { size: 16 }), el("span", { text: "Workspace" }));
  const title = el("input", {
    id: "report-title-input",
    "aria-label": "Report title",
  });
  title.value = state.report.title || "";
  title.addEventListener("input", () => {
    window.clearTimeout(title.saveTimer);
    title.saveTimer = window.setTimeout(() => ctx.updateReport({ title: title.value }), 500);
  });
  const saved = el("span", { id: "report-saved", text: "Autosaves" });
  const actions = el("div", { class: "report-top-actions" });
  actions.append(
    button("layers", "Maps", openMapsDialog),
    button("download", "Export", openExportDialog)
  );
  bar.append(back, title, saved, actions);
  return bar;
}

function button(name, label, onclick) {
  const node = el("button", { class: "report-top-button", type: "button" });
  node.append(icon(name, { size: 14 }), el("span", { text: label }));
  node.addEventListener("click", onclick);
  return node;
}

function renderShell() {
  document.title = (state.report.title || "Report") + " — Spatial Intelligence";
  document.documentElement.dataset.theme = state.theme || "light";
  root = document.getElementById("report-root") || document.body.appendChild(el("div", { id: "report-root" }));
  root.replaceChildren();
  const shell = el("div", { id: "report-shell" });
  scroll = el("main", { id: "report-scroll" });
  scroll.append(renderDocument(state.report, ctx));
  shell.append(topbar(), el("div", { id: "report-body" }, [scroll, renderChatPanel(state.chat, ctx)]));
  root.append(shell);
  scroll.addEventListener("focusout", () => {
    window.setTimeout(() => {
      if (!isEditing() && state.pendingRender) refreshDocument();
    }, 120);
  });
}

function refreshDocument() {
  if (!state.report || !scroll) return;
  if (isEditing()) {
    state.pendingRender = true;
    return;
  }
  state.pendingRender = false;
  const top = scroll.scrollTop;
  scroll.replaceChildren(renderDocument(state.report, ctx));
  scroll.scrollTop = top;
  const title = document.getElementById("report-title-input");
  if (title && document.activeElement !== title) title.value = state.report.title || "";
  document.title = (state.report.title || "Report") + " — Spatial Intelligence";
}

function openMapsDialog() {
  openDialog((dialog) => {
    const report = state.report;
    dialog.append(
      el("h2", { text: "Maps" }),
      el("p", {
        class: "dialog-note",
        text: "Map artifacts are isolated from the notebook map. Add one to a section as a live block.",
      })
    );
    const list = el("div", { class: "map-list" });
    for (const artifact of report.maps || []) {
      const row = el("div", { class: "map-row" });
      row.append(
        el("div", {}, [
          el("strong", { text: artifact.name }),
          el("span", {
            class: "map-row-meta",
            text: "revision " + artifact.revision + " · " + artifact.id,
          }),
        ]),
        el("button", {
          class: "secondary",
          type: "button",
          text: "Add to section",
          onclick: () => addMapReference(dialog, artifact),
        }),
        el("button", {
          class: "report-card-action",
          type: "button",
          title: "Delete map",
          onclick: () =>
            run(async () => {
              await api.deleteMap(artifact.id);
              dialog.closest("#overlay").remove();
              toast("Map deleted", "success");
            }),
        }, [icon("trash-2", { size: 14 })])
      );
      list.append(row);
    }
    if (!(report.maps || []).length) {
      list.append(el("p", { class: "dialog-note", text: "No map artifacts yet." }));
    }
    const create = el("div", { class: "map-create" });
    const name = el("input", { type: "text", placeholder: "Map name" });
    create.append(name);
    for (const [label, source] of [
      ["From notebook map", "notebook"],
      ["Blank map", "empty"],
    ]) {
      create.append(
        el("button", {
          class: "secondary",
          type: "button",
          text: label,
          onclick: () =>
            run(async () => {
              await api.createMap(name.value.trim() || "Map", source);
              dialog.closest("#overlay").remove();
              toast("Map created", "success");
            }),
        })
      );
    }
    dialog.append(list, create);
  });
}

function addMapReference(dialog, artifact) {
  const sections = state.report.sections || [];
  if (!sections.length) {
    toast("Add a section first", "warning");
    return;
  }
  const section = el("select", { "aria-label": "Section" });
  for (const item of sections) section.append(el("option", { value: item.id, text: item.title }));
  const caption = el("input", { type: "text", placeholder: "Caption" });
  const apply = el("button", { class: "primary", type: "button", text: "Add map block" });
  apply.addEventListener("click", () =>
    run(async () => {
      await api.addBlock(section.value, {
        type: "map",
        map_id: artifact.id,
        title: artifact.name,
        caption: caption.value,
        view: null,
        span: "full",
      });
      dialog.closest("#overlay").remove();
      toast("Map added", "success");
    })
  );
  const picker = el("div", { class: "map-picker" });
  picker.append(el("strong", { text: "Add " + artifact.name }), section, caption, apply);
  dialog.append(picker);
}

function openExportDialog() {
  openDialog((dialog) => {
    dialog.append(
      el("h2", { text: "Export report" }),
      el("p", {
        class: "dialog-note",
        text: "Map previews are refreshed automatically before exporting.",
      })
    );
    const actions = el("div", { class: "dialog-actions" });
    actions.append(
      el("button", {
        class: "secondary",
        type: "button",
        text: "Refresh map previews",
        onclick: () => run(() => refreshPreviews(ctx)),
      })
    );
    for (const [label, action] of [
      ["HTML", exportHtml],
      ["PDF", exportPdf],
      ["DOCX", exportDocx],
    ]) {
      actions.append(
        el("button", {
          class: "secondary",
          type: "button",
          text: label,
          onclick: () => run(() => action(ctx)),
        })
      );
    }
    dialog.append(actions);
  });
}

function connect() {
  connectEvents({
    onReport(payload) {
      if (!payload || !payload.report || payload.report.id !== state.reportId) return;
      state.report = payload.report;
      refreshDocument();
    },
    onReportChat(payload) {
      if (!payload || payload.report_id !== state.reportId) return;
      if (payload.chat) state.chat = payload.chat;
      updateChat(state.chat, ctx);
    },
    onReportTrace(payload) {
      if (!payload || payload.report_id !== state.reportId) return;
      appendStep(state.chat, payload.turn_id, payload.step, ctx);
    },
    onReportDeleted(payload) {
      if (payload && payload.id !== state.reportId) return;
      document.body.replaceChildren(
        el("div", { class: "report-dead" }, [
          el("h1", { text: "Report not found" }),
          el("a", { href: "/", text: "Back to workspace" }),
        ])
      );
    },
    onStatus() {},
  });
}

async function boot() {
  state.reportId = reportIdFromPath();
  api.configure(state.reportId);
  try {
    const payload = await api.getReport();
    state.report = payload.report;
    state.chat = payload.chat || { turns: [] };
    state.mapAppUrl = payload.map_app_url;
    state.theme = payload.theme || "light";
    renderShell();
    connect();
  } catch (error) {
    document.body.replaceChildren(
      el("div", { class: "report-dead" }, [
        el("h1", { text: "Report unavailable" }),
        el("p", { text: error.message || String(error) }),
        el("a", { href: "/", text: "Back to workspace" }),
      ])
    );
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
