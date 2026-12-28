"use client";

import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import {
  ArrowDownIcon,
  ArrowUpIcon,
  ChevronRightIcon,
} from "@radix-ui/react-icons";
import { withRouteBasePath } from "@/app/lib/base-path";
import { modelColor } from "@/app/lib/leaderboard-chart";
import {
  attemptDotClass,
  formatMeanScore,
  formatMeanScoreCi95,
  hasContinuousLeaderboard,
  type LeaderboardConfiguration,
  type LeaderboardData,
} from "@/app/lib/leaderboard-scoring";
import { formatTaskTitle } from "@/app/lib/task-format";
import { tasks as activeTasks } from "@/app/lib/tasks";

const ACTIVE_TASK_SLUGS = new Set(activeTasks.map((task) => task.slug));
const ARCHIVED_TASK_BASE_URL =
  "https://github.com/ai-infra-bench/ai-infra-bench/tree/main/archived_tasks/";

type SortKey =
  | "meanScore"
  | "passAverage"
  | "totalCostUsd"
  | "averageTurns"
  | "averageToolCalls";

function percentage(value: number | null) {
  return value === null ? "N/A" : value.toFixed(1) + "%";
}

function decimal(value: number | null, digits = 1) {
  return value === null ? "N/A" : value.toFixed(digits);
}

function money(value: number | null) {
  return value === null ? "N/A" : "$" + value.toFixed(2);
}

function passAverage(configuration: LeaderboardConfiguration) {
  const { passAverage: mean, passAverageStd: std } = configuration.metrics;
  if (mean === null) return "N/A";
  return (
    <span
      className={
        "pass-average-pair" + (std === null ? " without-deviation" : "")
      }
    >
      <span className="stat-rate">{percentage(mean)}</span>
      {std !== null && (
        <>
          <span className="stat-plusminus">{" ± "}</span>
          <span className="stat-deviation">{percentage(std)}</span>
        </>
      )}
    </span>
  );
}

function meanScoreCell(configuration: LeaderboardConfiguration) {
  const { meanScore, meanScoreCi95 } = configuration.metrics;
  if (meanScore === null || meanScore === undefined) return "N/A";
  const ci = formatMeanScoreCi95(meanScoreCi95);
  return (
    <span className="mean-score-cell">
      <span className="stat-rate">{formatMeanScore(meanScore)}</span>
      {ci && <span className="stat-ci">{ci}</span>}
    </span>
  );
}

export function LeaderboardExplorer({
  data,
  headingLevel = "h2",
}: {
  data: LeaderboardData;
  headingLevel?: "h2" | "h3";
}) {
  const Heading = headingLevel;
  const BreakdownHeading = headingLevel === "h2" ? "h3" : "h4";
  const showContinuous = hasContinuousLeaderboard(data);
  const fullSolveThreshold =
    data.release.scoringSummary?.fullSolveThreshold ?? 1.0;
  const [sortKey, setSortKey] = useState<SortKey>(
    showContinuous ? "meanScore" : "passAverage",
  );
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("desc");
  const [expanded, setExpanded] = useState<string | null>(null);
  const attempts = data.release.expectedAttempts;
  const tableViewport = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const viewport = tableViewport.current,
      table = viewport?.querySelector("table");
    if (!viewport || !table) return;
    const updateScrollState = () => {
      const atTop = String(viewport.scrollTop <= 1);
      if (viewport.dataset.scrollAtTop !== atTop)
        viewport.dataset.scrollAtTop = atTop;
    };
    const measure = () => {
      updateScrollState();
      viewport.dataset.horizontalOverflow = String(
        viewport.scrollWidth > viewport.clientWidth + 1,
      );
      const rows = [
        ...table.querySelectorAll<HTMLTableRowElement>("tbody > .ledger-row"),
      ];
      if (!rows.length) return;
      const heights = rows
        .slice(0, 9)
        .map((row) => row.getBoundingClientRect().height);
      const rowHeight = Math.max(...heights);
      const height =
        (table.tHead?.getBoundingClientRect().height ?? 0) +
        heights.reduce((sum, value) => sum + value, 0) +
        Math.max(0, 9 - heights.length) * rowHeight +
        1;
      viewport.style.setProperty(
        "--ledger-scroll-max",
        Math.ceil(height) + "px",
      );
      viewport.style.setProperty(
        "--ledger-header-height",
        Math.ceil(table.tHead?.getBoundingClientRect().height ?? 0) + "px",
      );
    };
    measure();
    viewport.addEventListener("scroll", updateScrollState, { passive: true });
    const observer = new ResizeObserver(measure);
    observer.observe(table);
    observer.observe(viewport);
    return () => {
      observer.disconnect();
      viewport.removeEventListener("scroll", updateScrollState);
    };
  }, [data.configurations]);

  const sorted = useMemo(() => {
    const sign = sortDirection === "desc" ? -1 : 1;
    return [...data.configurations].sort((a, b) => {
      const left = a.metrics[sortKey] ?? null;
      const right = b.metrics[sortKey] ?? null;
      if (left === null) return right === null ? a.id.localeCompare(b.id) : 1;
      if (right === null) return -1;
      return (left - right) * sign || a.id.localeCompare(b.id);
    });
  }, [data.configurations, sortDirection, sortKey]);

  const changeSort = (key: SortKey) => {
    if (key === sortKey)
      setSortDirection((direction) => (direction === "desc" ? "asc" : "desc"));
    else {
      setSortKey(key);
      setSortDirection(
        ["totalCostUsd", "averageTurns", "averageToolCalls"].includes(key)
          ? "asc"
          : "desc",
      );
    }
  };

  const columns: { key: SortKey; label: string }[] = showContinuous
    ? [
        { key: "meanScore", label: "Mean score (95% CI)" },
        { key: "passAverage", label: "Full-solve" },
        { key: "averageTurns", label: "Avg turns" },
        { key: "averageToolCalls", label: "Avg tools" },
        { key: "totalCostUsd", label: "Cost" },
      ]
    : [
        { key: "passAverage", label: "Pass avg" },
        { key: "averageTurns", label: "Avg turns" },
        { key: "averageToolCalls", label: "Avg tools" },
        { key: "totalCostUsd", label: "Cost" },
      ];

  return (
    <>
      <section className="leaderboard-ledger" aria-labelledby="ledger-title">
        <div className="ledger-heading">
          <div className="ledger-title-block">
            <Heading id="ledger-title">Results</Heading>
            <p>
              Each configuration is evaluated four times per task.
              {showContinuous &&
                " Dual reporting shows mean score on [0, 1] with 95% bootstrap CI alongside full-solve rate."}
            </p>
          </div>
        </div>
        <div
          ref={tableViewport}
          className="leaderboard-table-wrap"
          data-visible-row-limit="9"
          data-scroll-at-top="true"
          role="region"
          aria-label="Evaluation results"
          tabIndex={0}
        >
          <table className="leaderboard-table">
            <caption className="sr-only">
              Model results. Sort a column or expand a configuration to see its
              task-level results.
            </caption>
            <colgroup>
              <col className="column-expander" />
              <col span={columns.length + 3} />
            </colgroup>
            <thead>
              <tr>
                <th scope="col">
                  <span className="sr-only">Task details</span>
                </th>
                <th scope="col" className="column-model">
                  Model
                </th>
                <th scope="col" className="column-text">
                  Effort
                </th>
                <th scope="col" className="column-text">
                  Agent
                </th>
                {columns.map((column) => (
                  <th
                    key={column.key}
                    scope="col"
                    aria-sort={
                      sortKey === column.key
                        ? sortDirection === "desc"
                          ? "descending"
                          : "ascending"
                        : "none"
                    }
                  >
                    <button
                      type="button"
                      className={sortKey === column.key ? "is-active" : ""}
                      onClick={() => changeSort(column.key)}
                      title={
                        column.key === "meanScore"
                          ? "Mean reward across valid trials on [0, 1], with deterministic 95% bootstrap confidence interval (seed=42, 2000 resamples)."
                          : column.key === "passAverage"
                            ? (showContinuous
                                ? "Full-solve runs (reward >= " +
                                  fullSolveThreshold.toFixed(1) +
                                  ") / valid runs. "
                                : "Successful valid runs / valid runs. ") +
                              "± is the sample standard deviation across " +
                              attempts +
                              " repetition pass rates (ddof=1). Each repetition uses its observed task count."
                            : undefined
                      }
                    >
                      <span>{column.label}</span>
                      {sortKey === column.key && sortDirection === "asc" ? (
                        <ArrowUpIcon aria-hidden="true" />
                      ) : (
                        <ArrowDownIcon aria-hidden="true" />
                      )}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sorted.map((configuration) => {
                const isExpanded = expanded === configuration.id;
                const metrics = configuration.metrics;
                const detailsId = "details-" + configuration.id;
                return (
                  <Fragment key={configuration.id}>
                    <tr
                      className={
                        "ledger-row" + (isExpanded ? " is-expanded" : "")
                      }
                    >
                      <td>
                        <button
                          className="row-expander"
                          type="button"
                          disabled={configuration.tasks.length === 0}
                          aria-label={
                            (isExpanded ? "Hide" : "Show") +
                            " task results for " +
                            configuration.model +
                            " " +
                            configuration.effort
                          }
                          aria-expanded={isExpanded}
                          aria-controls={isExpanded ? detailsId : undefined}
                          onClick={() =>
                            setExpanded(isExpanded ? null : configuration.id)
                          }
                        >
                          <ChevronRightIcon aria-hidden="true" />
                        </button>
                      </td>
                      <th scope="row" className="column-model">
                        <div
                          className="ledger-model-name"
                          style={
                            {
                              "--series-color": modelColor(configuration.model),
                            } as CSSProperties
                          }
                        >
                          <i
                            className={
                              "series-key" +
                              (configuration.model === "gpt-5.6-sol"
                                ? " is-square"
                                : "")
                            }
                            aria-hidden="true"
                          />
                          <span>{configuration.model}</span>
                        </div>
                        <span className="ledger-source-batch">
                          {configuration.batchLabel}
                        </span>
                        <span
                          className="mobile-model-effort"
                          aria-hidden="true"
                        >
                          {configuration.effort}
                        </span>
                      </th>
                      <td className="column-text">{configuration.effort}</td>
                      <td className="column-text">
                        {configuration.agent} {configuration.agentVersion}
                      </td>
                      {showContinuous && (
                        <td
                          title={
                            metrics.meanScoreCi95
                              ? "95% bootstrap CI: " +
                                (formatMeanScoreCi95(metrics.meanScoreCi95, 4) ??
                                  "N/A")
                              : undefined
                          }
                        >
                          {meanScoreCell(configuration)}
                        </td>
                      )}
                      <td
                        title={
                          metrics.repetitionPassRates
                            ? "Repetition pass rates: " +
                              metrics.repetitionPassRates
                                .map(percentage)
                                .join(", ")
                            : "Standard deviation requires complete repetitions."
                        }
                      >
                        {passAverage(configuration)}
                      </td>
                      <td>
                        <span className="ledger-number">
                          {decimal(metrics.averageTurns)}
                        </span>
                      </td>
                      <td>
                        <span className="ledger-number">
                          {decimal(metrics.averageToolCalls)}
                        </span>
                      </td>
                      <td title={`Cost for ${metrics.costObservedTrials}/${metrics.validTrials} valid runs`}>
                        <span className="ledger-amount">
                          {money(metrics.totalCostUsd)}
                        </span>
                      </td>
                    </tr>
                    {isExpanded && (
                      <tr className="task-breakdown-row">
                        <td colSpan={columns.length + 4} id={detailsId}>
                          <div className="configuration-panel">
                            <div className="task-breakdown-heading">
                              <BreakdownHeading>Task results</BreakdownHeading>
                              <p className="breakdown-identity">
                                {configuration.model}{" "}
                                <span>{configuration.effort}</span>
                                <span>{configuration.batchLabel}</span>
                              </p>
                            </div>
                            <div className="task-breakdown">
                              {configuration.tasks.map((task) => (
                                <div className="task-score" key={task.task}>
                                  {ACTIVE_TASK_SLUGS.has(task.task) ? (
                                    <a
                                      href={withRouteBasePath(
                                        "/tasks/" + task.task,
                                      )}
                                    >
                                      {formatTaskTitle(task.task)}
                                    </a>
                                  ) : (
                                    <a
                                      href={ARCHIVED_TASK_BASE_URL + task.task}
                                      rel="noopener noreferrer"
                                      target="_blank"
                                      title="Archived task in archived_tasks/"
                                    >
                                      {formatTaskTitle(task.task)}
                                    </a>
                                  )}
                                  <span
                                    className="attempt-dots"
                                    aria-hidden="true"
                                  >
                                    {Array.from(
                                      { length: attempts },
                                      (_, attempt) => (
                                        <i
                                          key={attempt}
                                          className={attemptDotClass(
                                            task,
                                            attempt,
                                            fullSolveThreshold,
                                          )}
                                        />
                                      ),
                                    )}
                                  </span>
                                  <strong
                                    title={
                                      (task.scores?.length
                                        ? "Scores: " +
                                          task.scores
                                            .map((score) => score.toFixed(2))
                                            .join(", ") +
                                          " · "
                                        : "") +
                                      `${money(task.costUsd)} cost for ${task.costObservedAttempts}/${task.attempts} attempts`
                                    }
                                  >
                                    <span aria-hidden="true">
                                      {task.rewardType === "float" &&
                                      typeof task.meanScore === "number"
                                        ? `${task.meanScore.toFixed(2)} (${task.passes}/${task.attempts})`
                                        : `${task.passes}/${task.attempts}`}
                                    </span>
                                    <span className="sr-only">
                                      {task.rewardType === "float" &&
                                      typeof task.meanScore === "number"
                                        ? `Mean score ${task.meanScore.toFixed(2)}; ${task.passes} of ${task.attempts} runs achieved full solve`
                                        : `${task.passes} of ${task.attempts} runs passed`}
                                    </span>
                                  </strong>
                                </div>
                              ))}
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
