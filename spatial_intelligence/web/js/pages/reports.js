/* Reports tab: create, list, and open reports in their own browser tab. */

import {
  createReport,
  deleteReport,
  duplicateReport,
  openReportWindow,
} from "../api.js";
import { confirmDialog, el, openDialog, toast } from "../dom.js";
import { icon } from "../icons.js";
import { state } from "../store.js";

let selectedId = null;

export function renderReportsTab() {
  const wrap = el("div", { class: "reports-tab" });
  if (!state.active_workspace) {
    wrap.append(
      emptyState(
        "globe",
        "No workspace open — File → New or Open",
        "Reports live in a workspace and reuse its analyses and files."
      )
    );
    return wrap;
  }
  const reports = state.reports || [];
  const head = el("div", { class: "reports-heading" });
  head.append(
    el("div", { class: "reports-heading-copy" }, [
      el("strong", { class: "reports-heading-label", text: "Reports" }),
      el("span", {
        class: "reports-count",
        text: reports.length + (reports.length === 1 ? " report" : " reports"),
      }),
    ]),
    el("button", {
      class: "primary reports-new",
      type: "button",
      onclick: newReportDialog,
    }, [icon("file", { size: 14 }), el("span", { text: "New report" })])
  );
  wrap.append(head);

  if (!reports.length) {
    wrap.append(
      emptyState(
        "file",
        "No reports yet.",
        "Create a report, then double-click it to open the reporting workspace."
      )
    );
    return wrap;
  }

  const list = el("div", { class: "report-list" });
  for (const report of reports) {
    list.append(reportCard(report));
  }
  wrap.append(list);
  return wrap;
}

export function renderReportsOnly() {
  const content = document.getElementById("tab-content");
  if (!content || state.selected_tab !== "Reports") return;
  content.replaceChildren(renderReportsTab());
}

function emptyState(iconName, title, detail) {
  const box = el("div", { class: "empty-hint" });
  box.append(
    icon(iconName, { size: 26, class: "empty-icon" }),
    el("strong", { class: "empty-title", text: title }),
    el("span", { class: "empty-detail", text: detail })
  );
  return box;
}

function reportCard(report) {
  const card = el("div", {
    class: "report-card" + (report.id === selectedId ? " selected" : ""),
    tabindex: "0",
    role: "button",
    "aria-label": "Open report " + report.title,
    ondblclick: () => run(() => openReportWindow(report.id)),
    onclick: () => {
      selectedId = report.id;
      renderReportsOnly();
    },
    onkeydown: (event) => {
      if (event.key === "Enter") run(() => openReportWindow(report.id));
    },
  });
  const copy = el("div", { class: "report-card-copy" });
  copy.append(
    el("div", { class: "report-card-title", text: report.title || "Untitled report" }),
    el("div", {
      class: "report-card-subtitle",
      text: report.subtitle || "No subtitle",
    }),
    el("div", {
      class: "report-card-meta",
      text: [
        report.section_count + " sections",
        report.block_count + " blocks",
        report.map_count + " maps",
        report.updated_at ? new Date(report.updated_at).toLocaleString() : "",
      ]
        .filter(Boolean)
        .join(" · "),
    })
  );
  const actions = el("div", { class: "report-card-actions" });
  actions.append(
    action("open", "Open in new tab", () => run(() => openReportWindow(report.id))),
    action("copy", "Duplicate", () => run(() => duplicateReport(report.id))),
    action("trash-2", "Delete", () => askDelete(report))
  );
  card.append(copy, actions);
  return card;
}

function action(name, title, onclick) {
  const button = el("button", {
    class: "report-card-action",
    type: "button",
    title,
    "aria-label": title,
    onclick: (event) => {
      event.stopPropagation();
      onclick();
    },
  });
  button.append(icon(name === "copy" ? "file" : name, { size: 15 }));
  return button;
}

function run(action) {
  Promise.resolve()
    .then(action)
    .catch((error) => toast(error.message || String(error), "error"));
}

function askDelete(report) {
  confirmDialog({
    title: "Delete this report?",
    message: `"${report.title}" and its maps, chat, and exports will be removed.`,
    confirmLabel: "Delete",
    danger: true,
    onConfirm: () => run(() => deleteReport(report.id)),
  });
}

function newReportDialog() {
  let titleInput;
  let briefInput;
  let templateInput;
  let seedInput;
  openDialog((dialog) => {
    dialog.append(
      el("h2", { text: "New report" }),
      el("p", {
        class: "dialog-note",
        text: "The report opens in a new tab. The report agent can then draft the layout.",
      })
    );
    const form = el("div", { class: "report-form" });
    titleInput = el("input", {
      type: "text",
      placeholder: "Flood impact assessment",
      "aria-label": "Report title",
    });
    briefInput = el("textarea", {
      rows: "3",
      placeholder: "What should this report cover?",
      "aria-label": "Report brief",
    });
    templateInput = el("select", { "aria-label": "Template" });
    for (const [value, label] of [
      ["blank", "Blank"],
      ["impact", "Impact assessment"],
      ["comparison", "Site comparison"],
      ["profile", "Data profile"],
    ]) {
      templateInput.append(el("option", { value, text: label }));
    }
    const seedLabel = el("label", { class: "report-check" });
    seedInput = el("input", { type: "checkbox" });
    seedLabel.append(seedInput, el("span", { text: "Start from the current notebook map" }));
    form.append(
      field("Title", titleInput),
      field("Brief", briefInput),
      field("Template", templateInput),
      seedLabel
    );
    dialog.append(form);
    const actions = el("div", { class: "dialog-actions" });
    actions.append(
      el("button", {
        class: "secondary",
        type: "button",
        text: "Cancel",
        onclick: () => dialog.closest("#overlay").remove(),
      }),
      el("button", {
        class: "primary",
        type: "button",
        text: "Create",
        onclick: () => {
          const title = titleInput.value.trim();
          if (!title) {
            titleInput.focus();
            return;
          }
          run(async () => {
            const report = await createReport(title, {
              brief: briefInput.value,
              template: templateInput.value,
              seed_map: seedInput.checked,
            });
            dialog.closest("#overlay").remove();
            selectedId = report.id;
            toast("Report created", "success");
            renderReportsOnly();
          });
        },
      })
    );
    dialog.append(actions);
  });
}

function field(label, control) {
  const row = el("label", { class: "report-field" });
  row.append(el("span", { text: label }), control);
  return row;
}
