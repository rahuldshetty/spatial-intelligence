/* Report chat: turns, streamed agent steps, and the composer. */

import { codeBlock, el, openDialog, prettyValue } from "../dom.js";
import { icon } from "../icons.js";
import { renderMarkdown } from "../components/markdown.js";

export function renderChatPanel(chat, ctx) {
  const panel = el("aside", { id: "report-chat" });
  const head = el("div", { class: "report-chat-head" });
  head.append(
    el("div", {}, [
      el("strong", { text: "Report agent" }),
      el("span", { class: "report-chat-sub", text: "Builds the document and its maps" }),
    ])
  );
  const log = el("div", { id: "report-chat-log" });
  const turns = chat?.turns || [];
  if (!turns.length) {
    const empty = el("div", { class: "report-chat-empty" });
    empty.append(
      el("p", { text: "Ask for a first draft, a new figure, or a follow-up analysis." }),
      suggestion("Draft this report from the workspace analysis"),
      suggestion("Add a map for this finding"),
      suggestion("Summarize the key numbers in a KPI strip")
    );
    log.append(empty);
  }
  for (const turn of turns) log.append(renderTurn(turn, ctx));
  panel.append(head, log);
  panel.append(renderComposer(chat, ctx));
  window.requestAnimationFrame(() => {
    log.scrollTop = log.scrollHeight;
  });
  return panel;
}

function suggestion(text) {
  const button = el("button", { class: "report-suggestion", type: "button", text });
  button.addEventListener("click", () => {
    const box = document.getElementById("report-chat-input");
    if (box) {
      box.value = text;
      box.focus();
    }
  });
  return button;
}

export function renderTurn(turn, ctx) {
  const wrap = el("div", {
    class: "report-turn " + (turn.role === "user" ? "user" : "assistant"),
    "data-turn-id": turn.id,
  });
  if (turn.role === "user") {
    wrap.append(el("div", { class: "report-user-text", text: turn.text || turn.prompt || "" }));
    return wrap;
  }
  const status = turn.status || "done";
  const head = el("div", { class: "report-turn-head" });
  head.append(
    el("span", { class: "report-turn-role", text: "Agent" }),
    el("span", { class: "report-turn-status status-" + status, text: status })
  );
  wrap.append(head);
  const actions = actionRows(turn.steps || []);
  if (actions.length) {
    const actionButton = el("button", {
      class: "report-actions-button",
      type: "button",
      title: "Open agent actions",
    });
    actionButton.append(
      icon("list-todo", { size: 12 }),
      el("span", { text: "Actions · " + actions.length })
    );
    actionButton.addEventListener("click", () => openActions(turn));
    wrap.append(actionButton);
  }
  if (status === "running" && actions.length) {
    const last = actions[actions.length - 1];
    wrap.append(
      el("div", {
        class: "report-current-action",
        text: last.result ? "Running report step…" : "Running " + last.name + "…",
      })
    );
  }
  if (turn.error) {
    wrap.append(el("div", { class: "report-chat-error", text: turn.error }));
  }
  const answer = turn.output || turn.text || "";
  if (answer) {
    const body = el("div", { class: "md report-answer" });
    body.innerHTML = renderMarkdown(answer);
    wrap.append(body);
  }
  if (status === "running") {
    const stop = el("button", { class: "report-stop", type: "button" });
    stop.append(icon("stop", { size: 13 }), el("span", { text: "Stop" }));
    stop.addEventListener("click", () => ctx.stopChat());
    wrap.append(stop);
  }
  return wrap;
}

function actionRows(steps) {
  const rows = [];
  const byId = new Map();
  for (const step of steps) {
    if (step.type === "tool_call") {
      const row = {
        id: step.tool_call_id || step.name + ":" + rows.length,
        name: step.name || "tool",
        args: step.args,
        result: null,
      };
      rows.push(row);
      byId.set(row.id, row);
    } else if (step.type === "tool_result") {
      const row = byId.get(step.tool_call_id);
      if (row) row.result = step.content;
    }
  }
  return rows;
}

function openActions(turn) {
  const rows = actionRows(turn.steps || []);
  openDialog((dialog) => {
    dialog.classList.add("report-actions-dialog");
    dialog.append(
      el("h2", { text: "Agent actions" }),
      el("p", {
        class: "dialog-note",
        text: rows.length + " tool calls in this response.",
      })
    );
    const list = el("div", { class: "report-actions-list" });
    for (const row of rows) {
      const details = el("details", { class: "report-action-details" });
      const summary = el("summary", {});
      summary.append(
        el("span", { class: "report-action-name", text: row.name }),
        el("span", {
          class: "report-action-status",
          text: row.result == null ? "pending" : "done",
        })
      );
      details.append(summary);
      const body = el("div", { class: "report-action-body" });
      body.append(el("div", { class: "trace-io-label", text: "Input" }));
      body.append(codeBlock(prettyValue(row.args)));
      if (row.result != null) {
        body.append(el("div", { class: "trace-io-label", text: "Output" }));
        body.append(codeBlock(prettyValue(row.result)));
      }
      details.append(body);
      list.append(details);
    }
    dialog.append(list);
  });
}


export function appendStep(chat, turnId, step, ctx) {
  const turn = (chat.turns || []).find((item) => item.id === turnId);
  if (!turn) return;
  if (!Array.isArray(turn.steps)) turn.steps = [];
  turn.steps.push(step);
  const node = document.querySelector('.report-turn[data-turn-id="' + turnId + '"]');
  if (!node) return;
  const log = document.getElementById("report-chat-log");
  const follow = log && log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
  node.replaceWith(renderTurn(turn, ctx));
  if (follow && log) log.scrollTop = log.scrollHeight;
}

function renderComposer(chat, ctx) {
  const running = (chat?.turns || []).some(
    (turn) => turn.role === "assistant" && turn.status === "running"
  );
  const form = el("div", { class: "report-composer" });
  const box = el("textarea", {
    id: "report-chat-input",
    rows: "3",
    placeholder: running ? "Agent is responding…" : "Ask the report agent…",
  });
  box.disabled = running;
  const send = el("button", { class: "primary", type: "button", text: "Send" });
  send.disabled = running;
  const submit = () => {
    const text = box.value.trim();
    if (!text || running) return;
    box.value = "";
    ctx.sendChat(text);
  };
  send.addEventListener("click", submit);
  box.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  });
  form.append(box, send);
  return form;
}

export function updateChat(chat, ctx) {
  const panel = document.getElementById("report-chat");
  if (!panel) return;
  const scroll = panel.querySelector("#report-chat-log");
  const atBottom = !scroll || scroll.scrollTop + scroll.clientHeight >= scroll.scrollHeight - 40;
  panel.replaceWith(renderChatPanel(chat, ctx));
  if (atBottom) {
    const log = document.getElementById("report-chat-log");
    if (log) log.scrollTop = log.scrollHeight;
  }
}
