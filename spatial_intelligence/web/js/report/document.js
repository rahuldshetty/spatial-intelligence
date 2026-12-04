/* Report document renderer and component-level editing. */

import { confirmDialog, el } from "../dom.js";
import { icon } from "../icons.js";
import { renderMarkdown } from "../components/markdown.js";
import { htmlToMarkdown, toolbar } from "./editor.js";
import { createMapBlock } from "./map-block.js";

const timers = new Map();

function schedule(key, fn) {
  clearTimeout(timers.get(key));
  timers.set(key, setTimeout(fn, 450));
}

function input(className, value, onInput) {
  const node = el("input", { class: className, type: "text" });
  node.value = value == null ? "" : String(value);
  node.addEventListener("input", () => onInput(node.value));
  return node;
}

function textarea(className, value, onInput, rows = 3) {
  const node = el("textarea", { class: className, rows });
  node.value = value == null ? "" : String(value);
  node.addEventListener("input", () => onInput(node.value));
  return node;
}

function saveBlock(ctx, block, patch) {
  schedule("block:" + block.id, () => ctx.updateBlock(block.id, patch));
}

function saveReport(ctx, patch) {
  schedule("report", () => ctx.updateReport(patch));
}

function sectionIndex(report, id) {
  return (report.sections || []).findIndex((section) => section.id === id);
}

function move(array, index, delta) {
  const target = index + delta;
  if (target < 0 || target >= array.length) return;
  const [item] = array.splice(index, 1);
  array.splice(target, 0, item);
}

export function renderDocument(report, ctx) {
  if (ctx.mapBlocks) ctx.mapBlocks.length = 0;
  const layout = report.layout || {};
  const article = el("article", {
    class:
      "report-doc layout-" +
      (layout.preset || "narrative") +
      " density-" +
      (layout.density || "comfortable") +
      " theme-" +
      (layout.theme || "professional"),
  });
  const cover = el("header", { class: "report-cover" });
  const title = el("input", { class: "report-title", "aria-label": "Report title" });
  title.value = report.title || "";
  title.addEventListener("input", () => saveReport(ctx, { title: title.value }));
  const subtitle = el("input", { class: "report-subtitle", "aria-label": "Report subtitle" });
  subtitle.value = report.subtitle || "";
  subtitle.addEventListener("input", () => saveReport(ctx, { subtitle: subtitle.value }));
  const abstract = textarea("report-abstract", report.abstract, (value) =>
    saveReport(ctx, { abstract: value })
  );
  const meta = el("div", { class: "report-meta" });
  meta.append(
    el("span", { text: report.status || "draft" }),
    el("span", { text: report.author || "Spatial Intelligence" }),
    el("span", { text: report.layout?.preset || "narrative" })
  );
  cover.append(el("p", { class: "eyebrow", text: "Spatial Intelligence report" }), title, subtitle, abstract, meta);
  article.append(cover);

  if ((report.maps || []).length) {
    const maps = el("div", { class: "report-map-index" });
    maps.append(el("span", { text: "Maps" }));
    for (const artifact of report.maps) {
      maps.append(
        el("span", { class: "report-map-chip", text: artifact.name + " · rev " + artifact.revision })
      );
    }
    article.append(maps);
  }

  const sections = report.sections || [];
  for (const [index, section] of sections.entries()) {
    article.append(renderSection(report, section, index, ctx));
  }
  const add = el("button", { class: "report-add-section", type: "button" });
  add.append(icon("file", { size: 14 }), el("span", { text: "Add section" }));
  add.addEventListener("click", () => {
    const name = window.prompt("Section title");
    if (name) ctx.addSection(name);
  });
  article.append(add);
  return article;
}

function renderSection(report, section, index, ctx) {
  const wrap = el("section", {
    class: "report-section layout-" + (section.layout || "single"),
    "data-section-id": section.id,
  });
  const head = el("div", { class: "report-section-head" });
  const number = el("span", { class: "report-section-number", text: String(index + 1).padStart(2, "0") });
  const copy = el("div", { class: "report-section-copy" });
  const title = input("report-section-title", section.title, (value) =>
    saveSection(ctx, section.id, { title: value })
  );
  const description = textarea("report-section-description", section.description, (value) =>
    saveSection(ctx, section.id, { description: value })
  );
  description.rows = 2;
  copy.append(title, description);
  const tools = el("div", { class: "report-section-tools" });
  const layout = el("select", { "aria-label": "Section layout" });
  for (const value of ["single", "two-column", "dashboard"]) {
    const option = el("option", { value, text: value });
    if (value === section.layout) option.selected = true;
    layout.append(option);
  }
  layout.addEventListener("change", () => ctx.updateSection(section.id, { layout: layout.value }));
  const remove = el("button", { type: "button", title: "Delete section", "aria-label": "Delete section" });
  remove.append(icon("trash-2", { size: 13 }));
  remove.addEventListener("click", () => {
    confirmDialog({
      title: "Delete this section?",
      message: "Its blocks and map references will be removed.",
      confirmLabel: "Delete",
      danger: true,
      onConfirm: () => ctx.deleteSection(section.id),
    });
  });
  tools.append(layout, remove);
  head.append(number, copy, tools);

  const grid = el("div", { class: "section-blocks" });
  for (const [blockIndex, block] of (section.blocks || []).entries()) {
    grid.append(renderBlock(report, section, block, blockIndex, ctx));
  }
  const addRow = el("div", { class: "report-add-block" });
  for (const [label, kind, extra] of [
    ["+ Text", "markdown", { text: "New paragraph." }],
    ["+ KPI", "kpis", { items: [{ label: "Metric", value: "0" }] }],
    ["+ Table", "table", { columns: ["Column"], rows: [["Value"]] }],
    ["+ Callout", "callout", { title: "Note", text: "", tone: "info" }],
  ]) {
    const button = el("button", { type: "button", text: label });
    button.addEventListener("click", () => ctx.addBlock(section.id, { type: kind, ...extra }));
    addRow.append(button);
  }
  wrap.append(head, grid, addRow);
  return wrap;
}

function saveSection(ctx, id, patch) {
  schedule("section:" + id, () => ctx.updateSection(id, patch));
}

function renderBlock(report, section, block, index, ctx) {
  const wrap = el("div", {
    class: "report-block span-" + (block.span || "full") + " type-" + block.type,
    "data-block-id": block.id,
  });
  const body = el("div", { class: "report-block-body" });
  body.append(renderBlockBody(report, block, ctx));
  const tools = blockTools(section, block, index, ctx);
  wrap.append(body, tools);
  return wrap;
}

function blockTools(section, block, index, ctx) {
  const tools = el("div", { class: "report-block-tools" });
  const span = el("select", { "aria-label": "Block width" });
  for (const value of ["full", "half", "third"]) {
    const option = el("option", { value, text: value });
    if (value === block.span) option.selected = true;
    span.append(option);
  }
  span.addEventListener("change", () => ctx.updateBlock(block.id, { span: span.value }));
  const up = iconButton("chevron-up", "Move up", () => ctx.moveBlock(block.id, section.id, index - 1));
  const down = iconButton("chevron-down", "Move down", () => ctx.moveBlock(block.id, section.id, index + 1));
  const remove = iconButton("trash-2", "Delete block", () => ctx.deleteBlock(block.id));
  tools.append(span, up, down);
  if (block.type === "markdown") {
    tools.append(
      iconButton("pencil", "Edit text", () => editMarkdown(block, ctx))
    );
  }
  tools.append(remove);
  return tools;
}

function iconButton(name, title, action) {
  const button = el("button", { type: "button", title, "aria-label": title });
  button.append(icon(name, { size: 13 }));
  button.addEventListener("click", action);
  return button;
}

function renderBlockBody(report, block, ctx) {
  if (block.type === "markdown") {
    const node = el("div", { class: "md report-markdown" });
    node.innerHTML = renderMarkdown(block.text || "");
    node.addEventListener("dblclick", () => editMarkdown(block, ctx, node));
    return node;
  }
  if (block.type === "kpis") {
    const grid = el("div", { class: "kpi-grid" });
    for (const item of block.items || []) {
      const card = el("div", { class: "kpi" });
      const value = input("kpi-value", item.value, (next) => {
        item.value = next;
        saveBlock(ctx, block, { items: block.items });
      });
      const unit = input("kpi-unit", item.unit, (next) => {
        item.unit = next;
        saveBlock(ctx, block, { items: block.items });
      });
      const label = input("kpi-label", item.label, (next) => {
        item.label = next;
        saveBlock(ctx, block, { items: block.items });
      });
      const note = input("kpi-note", item.note, (next) => {
        item.note = next;
        saveBlock(ctx, block, { items: block.items });
      });
      card.append(value, unit, label, note);
      grid.append(card);
    }
    return grid;
  }
  if (block.type === "table") {
    const wrap = el("div", { class: "table-block" });
    if (block.title) wrap.append(el("h4", { text: block.title }));
    const table = el("table");
    const head = el("thead");
    const headRow = el("tr");
    for (const [columnIndex, column] of (block.columns || []).entries()) {
      const cell = el("th", { contenteditable: "true", text: column });
      cell.addEventListener("blur", () => {
        block.columns[columnIndex] = cell.textContent || "";
        saveBlock(ctx, block, { columns: block.columns });
      });
      headRow.append(cell);
    }
    head.append(headRow);
    const body = el("tbody");
    for (const [rowIndex, row] of (block.rows || []).entries()) {
      const tr = el("tr");
      for (const [cellIndex, value] of row.entries()) {
        const cell = el("td", { contenteditable: "true", text: value == null ? "" : String(value) });
        cell.addEventListener("blur", () => {
          block.rows[rowIndex][cellIndex] = cell.textContent || "";
          saveBlock(ctx, block, { rows: block.rows });
        });
        tr.append(cell);
      }
      body.append(tr);
    }
    table.append(head, body);
    wrap.append(table);
    const add = el("button", { type: "button", class: "table-add", text: "+ Row" });
    add.addEventListener("click", () => {
      block.rows = [...(block.rows || []), (block.columns || []).map(() => "")];
      ctx.updateBlock(block.id, { rows: block.rows });
    });
    wrap.append(add);
    if (block.caption) {
      const caption = input("report-caption", block.caption, (value) =>
        saveBlock(ctx, block, { caption: value })
      );
      wrap.append(caption);
    }
    if (block.source) wrap.append(el("div", { class: "source", text: block.source }));
    return wrap;
  }
  if (block.type === "callout") {
    const wrap = el("div", { class: "callout callout-" + (block.tone || "info") });
    const title = input("callout-title", block.title, (value) =>
      saveBlock(ctx, block, { title: value })
    );
    const text = textarea("callout-text", block.text, (value) =>
      saveBlock(ctx, block, { text: value })
    );
    const tone = el("select", { class: "callout-tone", "aria-label": "Callout tone" });
    for (const value of ["info", "warning", "success", "error"]) {
      const option = el("option", { value, text: value });
      if (value === block.tone) option.selected = true;
      tone.append(option);
    }
    tone.addEventListener("change", () => ctx.updateBlock(block.id, { tone: tone.value }));
    wrap.append(title, text, tone);
    return wrap;
  }
  if (block.type === "image") {
    const figure = el("figure", { class: "figure" });
    if (block.src) {
      figure.append(el("img", { src: apiFile(block.src), alt: block.alt || "" }));
    }
    const caption = input("report-caption", block.caption, (value) =>
      saveBlock(ctx, block, { caption: value })
    );
    figure.append(el("figcaption", {}, [caption]));
    return figure;
  }
  if (block.type === "map") {
    return createMapBlock(block, {
      ...ctx,
      registerMap: (item) => ctx.mapBlocks.push(item),
    });
  }
  if (block.type === "comparison") {
    const wrap = el("div", { class: "compare" });
    for (const side of ["left", "right"]) {
      const item = block[side] || {};
      const figure = el("figure", { class: "figure" });
      if (item.map_id) {
        figure.append(
          createMapBlock(
            {
              id: block.id,
              side,
              sideItem: item,
              map_id: item.map_id,
              view: item.view,
              snapshot: item.snapshot,
              snapshot_revision: item.snapshot_revision,
              caption: item.label || "",
              title: item.label || "Comparison map",
            },
            { ...ctx, registerMap: (value) => ctx.mapBlocks.push(value) }
          )
        );
      } else if (item.snapshot || item.src) {
        figure.append(el("img", { src: apiFile(item.snapshot || item.src), alt: item.label || "" }));
      } else {
        figure.append(el("div", { class: "report-map-placeholder", text: item.label || "Map" }));
      }
      const label = input("report-caption", item.label, (value) => {
        item.label = value;
        saveBlock(ctx, block, { [side]: item });
      });
      figure.append(el("figcaption", {}, [label]));
      wrap.append(figure);
    }
    if (block.caption) {
      wrap.append(input("report-caption", block.caption, (value) =>
        saveBlock(ctx, block, { caption: value })
      ));
    }
    return wrap;
  }
  if (block.type === "divider") {
    return el("hr", { class: "divider" });
  }
  return el("div", { class: "report-unknown", text: block.type || "unknown block" });
}

function apiFile(rel) {
  return rel ? "/api/files/" + rel : "";
}

function editMarkdown(block, ctx, existing) {
  const node = existing || document.querySelector(
    '[data-block-id="' + block.id + '"] .report-markdown'
  );
  if (!node || node.dataset.editing === "1") return;
  node.dataset.editing = "1";
  const original = block.text || "";
  node.innerHTML = renderMarkdown(original);
  node.setAttribute("contenteditable", "true");
  node.focus();
  const bar = toolbar();
  node.parentElement.insertBefore(bar, node);
  const finish = () => {
    node.removeAttribute("contenteditable");
    node.dataset.editing = "0";
    const text = htmlToMarkdown(node);
    block.text = text;
    ctx.updateBlock(block.id, { text });
    bar.remove();
  };
  node.addEventListener("blur", finish, { once: true });
}
