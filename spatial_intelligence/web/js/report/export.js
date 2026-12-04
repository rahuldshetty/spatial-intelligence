/* Immediate static exports. The server renders missing map snapshots first. */

import { toast } from "../dom.js";
import * as api from "./api.js";

function download(path) {
  const frame = document.createElement("iframe");
  frame.style.display = "none";
  frame.src = path;
  document.body.append(frame);
  window.setTimeout(() => frame.remove(), 60000);
}

export async function refreshPreviews(ctx) {
  await ctx.refreshMaps();
  toast("Map previews refreshed", "success");
}

export function exportHtml(ctx) {
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.html");
  toast("Preparing HTML export", "info");
}

export function exportDocx(ctx) {
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.docx");
  toast("Preparing DOCX export", "info");
}

export function exportPdf(ctx) {
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.pdf");
  toast("Preparing PDF export", "info");
}
