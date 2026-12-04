/* Export actions: refresh stale map snapshots, then download static output. */

import { toast } from "../dom.js";
import * as api from "./api.js";

export async function ensureSnapshots(ctx) {
  const blocks = ctx.mapBlocks || [];
  for (const item of blocks) {
    try {
      await item.capture();
    } catch (error) {
      toast(
        "Could not capture map " + (item.block.title || item.block.id) + ": " + (error.message || error),
        "warning"
      );
    }
  }
}

function download(path) {
  const link = document.createElement("a");
  link.href = path;
  link.download = "";
  document.body.append(link);
  link.click();
  link.remove();
}

export async function exportHtml(ctx) {
  await ensureSnapshots(ctx);
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.html");
}

export async function exportDocx(ctx) {
  await ensureSnapshots(ctx);
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.docx");
}

export async function exportPdf(ctx) {
  await ensureSnapshots(ctx);
  download("/api/reports/" + encodeURIComponent(api.id()) + "/export.pdf");
}
