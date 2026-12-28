import { projectMetadata } from "./project-metadata.ts";
import type { TaskSummary } from "./tasks";

export type TaskDomain = "inference" | "training" | "agent_harness";
export const DOMAIN_LABELS: Record<TaskDomain, string> = {
  inference: "Inference",
  training: "Training",
  agent_harness: "Agent harness",
};
export function taskDomain(
  task: Pick<TaskSummary, "repository" | "domain">,
): TaskDomain | null {
  const domain = task.domain ||
    (task.repository && projectMetadata.get(task.repository.toLowerCase())?.defaultDomain);
  return domain && Object.hasOwn(DOMAIN_LABELS, domain)
    ? (domain as TaskDomain)
    : null;
}
export function availableDomains(tasks: TaskSummary[]) {
  return (Object.keys(DOMAIN_LABELS) as TaskDomain[]).filter((domain) =>
    tasks.some((task) => taskDomain(task) === domain),
  );
}

export type ScoringMode = "binary" | "continuous";
export const SCORING_LABELS: Record<ScoringMode, string> = {
  binary: "Binary 0/1",
  continuous: "Continuous [0, 1]",
};
export function taskScoringMode(
  task: Pick<TaskSummary, "rewardType">,
): ScoringMode {
  return task.rewardType === "float" ? "continuous" : "binary";
}
export function availableScoringModes(tasks: TaskSummary[]): ScoringMode[] {
  return (Object.keys(SCORING_LABELS) as ScoringMode[]).filter((mode) =>
    tasks.some((task) => taskScoringMode(task) === mode),
  );
}

export type FilterState = {
  q: string;
  workload: string;
  domain: "all" | TaskDomain;
  scoring: "all" | ScoringMode;
  page: number;
};
export const DEFAULT_FILTERS: FilterState = {
  q: "",
  workload: "all",
  domain: "all",
  scoring: "all",
  page: 1,
};
export function workloadKey(value: string | null) {
  return (
    value
      ?.trim()
      .toLowerCase()
      .replace(/[\s_-]+/g, "") || "unknown"
  );
}
function text(value: string) {
  return value.normalize("NFKC").toLowerCase().replace(/[_-]+/g, " ");
}

export function filterTasks(tasks: TaskSummary[], state: FilterState) {
  const words = text(state.q).trim().split(/\s+/).filter(Boolean);
  return tasks
    .filter((task) => {
      if (
        state.workload !== "all" &&
        workloadKey(task.taskType) !== state.workload
      )
        return false;
      const domain = taskDomain(task);
      if (state.domain !== "all" && domain !== state.domain) return false;
      const scoringMode = taskScoringMode(task);
      if (state.scoring !== "all" && scoringMode !== state.scoring) return false;
      const haystack = text(
        [
          task.name,
          task.slug,
          task.description,
          ...task.keywords.slice(1),
          task.repository ?? "",
          task.gpus > 0 ? "GPU" : "CPU",
          ...task.gpuTypes,
          domain ? DOMAIN_LABELS[domain] : "",
          scoringMode === "continuous" ? "continuous float rubric" : "binary",
        ].join(" "),
      );
      return words.every((word) => haystack.includes(word));
    })
    .sort((a, b) => a.slug.localeCompare(b.slug, "en"));
}
export function paginateTasks<T>(
  tasks: T[],
  requestedPage: number,
  pageSize: number,
) {
  const size = Number.isSafeInteger(pageSize) && pageSize > 0 ? pageSize : 8;
  const pageCount = Math.max(1, Math.ceil(tasks.length / size));
  const page = Math.min(
    pageCount,
    Math.max(1, Number.isSafeInteger(requestedPage) ? requestedPage : 1),
  );
  const start = (page - 1) * size;
  return {
    page,
    pageCount,
    start,
    end: Math.min(start + size, tasks.length),
    items: tasks.slice(start, start + size),
  };
}
export function readFilters(search: string, tasks: TaskSummary[]): FilterState {
  const params = new URLSearchParams(search);
  const workloads = new Set(tasks.map((t) => workloadKey(t.taskType)));
  const workload = workloadKey(params.get("type"));
  const domain = params.get("domain") as TaskDomain;
  const scoring = params.get("scoring") as ScoringMode;
  const rawPage = params.get("page") ?? "1",
    page = /^\d+$/.test(rawPage) ? Number(rawPage) : 1;
  return {
    q: params.get("q") ?? "",
    workload: workloads.has(workload) ? workload : "all",
    domain: availableDomains(tasks).includes(domain) ? domain : "all",
    scoring: availableScoringModes(tasks).includes(scoring) ? scoring : "all",
    page: Number.isSafeInteger(page) && page > 0 ? page : 1,
  };
}
export function writeFilters(state: FilterState, existingSearch = "") {
  const params = new URLSearchParams(existingSearch);
  // Retired filters must not survive as invisible state in bookmarked URLs.
  for (const key of [
    "q",
    "type",
    "domain",
    "scoring",
    "page",
    "subsystem",
    "result",
    "sort",
    "set",
  ])
    params.delete(key);
  if (state.q) params.set("q", state.q);
  if (state.workload !== "all") params.set("type", state.workload);
  if (state.domain !== "all") params.set("domain", state.domain);
  if (state.scoring !== "all") params.set("scoring", state.scoring);
  if (state.page > 1) params.set("page", String(state.page));
  const query = params.toString();
  return query ? "?" + query : "";
}
export function hasFilters(state: FilterState) {
  return Boolean(
    state.q ||
      state.workload !== "all" ||
      state.domain !== "all" ||
      state.scoring !== "all",
  );
}
