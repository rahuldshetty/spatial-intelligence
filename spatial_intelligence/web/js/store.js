/* Single mutable application store shared by every frontend module.

`state` is the one mutable object; `setState`/`applySnapshot` write it and
notify subscribers. `upsertJob` is a pure write used by the SSE path, which
updates its own region of the DOM instead of repainting the whole shell.
*/

"use strict";

const DEFAULT_SETTINGS = {
  model: "",
  theme: "light",
  dangerous_mode: false,
  max_retries: 5,
  record_agent_steps: true,
};

export const state = {
  active_workspace: null,
  workspaces: [],
  cells: [],
  map_project: null,
  map_revision: 0,
  map_app_url: null,
  files: [],
  reports: [],
  jobs: [],
  selected_tab: "Cells",
  settings: { ...DEFAULT_SETTINGS },
  tool_config: null,
  tool_config_source: "global",
  data_sources: null,
  data_sources_source: "global",
  vision: null,
  running_cell: null,
};

const listeners = new Set();

export function subscribe(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function notify() {
  for (const listener of [...listeners]) listener(state);
}

export function setState(patch) {
  if (!patch) return state;
  const next = { ...patch };
  if ("cells" in next) next.cells = normalizeCells(next.cells);
  if ("files" in next) next.files = normalizeFilePaths(next.files);
  if ("reports" in next) next.reports = normalizeReports(next.reports);
  if ("jobs" in next) next.jobs = normalizeJobs(next.jobs);
  Object.assign(state, next);
  if ("settings" in next) applyTheme();
  notify();
  return state;
}

export function applySnapshot(snapshot) {
  const snap = snapshot || {};
  const incoming = Array.isArray(snap.cells) ? snap.cells : [];
  const live = new Map((state.cells || []).map((cell) => [cell.id, cell]));
  // Revisions are scoped to one workspace. A switch resets the server's
  // counter to 0, so the old workspace's revision must not make the new
  // project look stale. Within one workspace, never let a late snapshot put an
  // older project back under a revision the tab already knows.
  const hasWorkspace = Object.prototype.hasOwnProperty.call(snap, "active_workspace");
  const activeWorkspace = hasWorkspace
    ? snap.active_workspace != null
      ? snap.active_workspace
      : null
    : state.active_workspace;
  const workspaceChanged = hasWorkspace && activeWorkspace !== state.active_workspace;
  const revision = snap.map_revision != null ? Number(snap.map_revision) : null;
  const current = Number(state.map_revision) || 0;
  const staleMap = !workspaceChanged && revision != null && revision < current;
  return setState({
    active_workspace: activeWorkspace,
    workspaces: snap.workspaces || [],
    cells: incoming.map((cell) => keepStreamedSteps(cell, live.get(cell.id))),
    map_project: workspaceChanged
      ? snap.map_project != null
        ? snap.map_project
        : null
      : staleMap
        ? state.map_project
        : snap.map_project != null
          ? snap.map_project
          : null,
    map_revision: workspaceChanged
      ? revision != null
        ? revision
        : 0
      : revision != null
        ? Math.max(current, revision)
        : state.map_revision,
    map_app_url: snap.map_app_url != null ? snap.map_app_url : null,
    files: snap.files || [],
    reports: snap.reports || [],
    jobs: snap.jobs || [],
    settings: snap.settings || state.settings,
    tool_config: snap.tool_config || state.tool_config,
    tool_config_source: snap.tool_config_source || state.tool_config_source,
    data_sources: snap.data_sources || state.data_sources,
    data_sources_source: snap.data_sources_source || state.data_sources_source,
    vision: snap.vision != null ? snap.vision : state.vision,
    running_cell: snap.running_cell != null ? snap.running_cell : null,
  });
}

/**
 * The identity of one streamed step, for matching what the browser already has
 * against a snapshot.
 */
export function stepKey(step) {
  if (!step) return "";
  if (step.tool_call_id) return step.type + ":" + step.tool_call_id;
  if (step.type === "recall") return "recall:" + (step.id || step.query || "");
  if (step.type === "plan") return "plan:" + JSON.stringify(step.items || []);
  if (step.type === "usage") return "usage:" + JSON.stringify(step.usage || null);
  return (
    step.type + ":" + (step.name || "") + ":" + String(step.content == null ? "" : step.content)
  );
}

/**
 * Carry over the steps the browser streamed after the snapshot was built.
 *
 * A snapshot is built before its response arrives, so a run that kept streaming
 * during the request has steps in the browser's copy that the snapshot does not
 * carry yet. They are the tail of the cell's trace: the ones the snapshot does
 * not already hold, matched by key, are appended to it. Without this a refresh
 * mid-run silently drops everything streamed while the request was in flight.
 */
function keepStreamedSteps(incoming, previous) {
  if (!incoming || !previous) return incoming;
  if (previous.status !== "running" || incoming.status !== "running") return incoming;
  const known = new Map();
  for (const step of incoming.trace || []) {
    const key = stepKey(step);
    known.set(key, (known.get(key) || 0) + 1);
  }
  const extra = [];
  for (const step of previous.trace || []) {
    const key = stepKey(step);
    const remaining = known.get(key) || 0;
    if (remaining > 0) {
      known.set(key, remaining - 1);
      continue;
    }
    extra.push(step);
  }
  if (!extra.length) return incoming;
  return { ...incoming, trace: [...(incoming.trace || []), ...extra] };
}

export function isGeneratedCell(cell) {
  const geoai = (cell && cell.metadata && cell.metadata.geoai) || {};
  return Boolean(geoai.generated || geoai.kind === "interaction");
}

export function normalizeCells(cells) {
  return Array.isArray(cells)
    ? cells
        .filter((cell) => cell && typeof cell === "object" && !isGeneratedCell(cell))
        .map((cell) => {
          const normalized = { ...cell };
          if (Object.prototype.hasOwnProperty.call(cell, "source")) {
            normalized.source = cell.source == null ? "" : String(cell.source);
          }
          return normalized;
        })
    : [];
}

export function setFiles(files) {
  state.files = normalizeFilePaths(files);
  return state.files;
}

/* Drone orthorectification still records progress for tracing, but its job
   card is intentionally hidden in the notebook for now. */
const HIDDEN_JOB_KINDS = new Set(["drone.orthorectify"]);

export function isHiddenJob(job) {
  return Boolean(job && HIDDEN_JOB_KINDS.has(job.kind));
}

export function jobsFor(cellId) {
  return (state.jobs || []).filter(
    (job) => job && job.parent_id === cellId && !isHiddenJob(job)
  );
}

export function upsertJob(job) {
  if (!job) return null;
  const id = job.job_id || job.id;
  if (!id) return null;
  const jobs = (state.jobs || []).slice();
  const index = jobs.findIndex((item) => (item.job_id || item.id) === id);
  const stored = index === -1 ? { ...job, job_id: id } : { ...jobs[index], ...job, job_id: id };
  if (index === -1) jobs.push(stored);
  else jobs[index] = stored;
  state.jobs = jobs;
  return stored;
}

export function usageTotals() {
  let input = 0;
  let output = 0;
  let requests = 0;
  let toolCalls = 0;
  let cost = 0;
  let cacheRead = 0;
  let has = false;
  for (const cell of state.cells || []) {
    const usage = cell.usage;
    if (!usage) continue;
    has = true;
    input += usage.input_tokens || 0;
    output += usage.output_tokens || 0;
    requests += usage.requests || 0;
    toolCalls += usage.tool_calls || 0;
    if (usage.cost != null) cost += Number(usage.cost) || 0;
    cacheRead += usage.cache_read_tokens || 0;
  }
  return { input, output, requests, toolCalls, cost, cacheRead, has };
}

function normalizeReports(reports) {
  return Array.isArray(reports)
    ? reports.filter((report) => report && typeof report.id === "string")
    : [];
}

function normalizeFilePaths(files) {
  return Array.isArray(files)
    ? files.filter((path) => typeof path === "string" && path.trim())
    : [];
}

function normalizeJobs(jobs) {
  return Array.isArray(jobs) ? jobs.filter((job) => job && typeof job === "object") : [];
}

function applyTheme() {
  const theme = (state.settings && state.settings.theme) || "light";
  document.documentElement.setAttribute("data-theme", theme === "dark" ? "dark" : "light");
}
