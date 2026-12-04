/* Static report map preview rendered by the server from its project. */

import { el, openDialog, toast } from "../dom.js";
import { icon } from "../icons.js";
import * as api from "./api.js";

function setStatus(node, text, kind = "") {
  node.textContent = text || "";
  node.className = "report-map-status" + (kind ? " " + kind : "");
}

export function createMapBlock(block, ctx) {
  const wrap = el("div", { class: "report-map" });
  const stage = el("div", { class: "report-map-stage" });
  const poster = el("div", { class: "report-map-poster" });
  const status = el("div", { class: "report-map-status" });
  const ratio =
    block.snapshot_width && block.snapshot_height
      ? Number(block.snapshot_width) / Number(block.snapshot_height)
      : 0;
  if (ratio >= 0.5) {
    stage.style.aspectRatio = block.snapshot_width + " / " + block.snapshot_height;
  }
  if (block.snapshot) {
    poster.append(
      el("img", {
        src:
          api.fileUrl(block.snapshot) +
          "?v=" +
          encodeURIComponent(block.snapshot_version || block.snapshot_revision || 0),
        alt: block.caption || block.title || "Report map",
      })
    );
  } else {
    poster.append(
      el("span", { class: "report-map-placeholder", text: "Preview not available" })
    );
  }
  stage.append(poster);
  wrap.append(stage);

  function openLarge() {
    const image = poster.querySelector("img");
    if (!image) return;
    openDialog((dialog) => {
      dialog.classList.add("report-map-dialog");
      dialog.append(
        el("h2", { text: block.title || "Map" }),
        el("img", {
          class: "report-map-large",
          src: image.src,
          alt: block.caption || block.title || "Report map",
        })
      );
    });
  }

  poster.addEventListener("click", openLarge);
  const actions = el("div", { class: "report-map-actions" });
  const action = (name, title, run) => {
    const button = el("button", { type: "button", title, "aria-label": title });
    button.append(icon(name, { size: 13 }));
    button.addEventListener("click", () => {
      Promise.resolve()
        .then(run)
        .catch((error) => {
          setStatus(status, error.message || String(error), "error");
          toast(error.message || String(error), "error");
        });
    });
    actions.append(button);
  };
  action("eye", "Expand map", openLarge);
  action("file-image", "Refresh map preview", async () => {
    setStatus(status, "Rendering preview…");
    await api.renderBlock(block.id, block.side);
    setStatus(status, "Preview updated", "ok");
  });
  wrap.append(actions, status);
  if (block.caption) {
    wrap.append(el("div", { class: "report-map-caption", text: block.caption }));
  }
  return wrap;
}
