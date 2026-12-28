export type LeaderboardTaskScore = {
  task: string;
  attempts: number;
  passes: number;
  costUsd: number | null;
  costObservedAttempts: number;
  rewardType?: "binary" | "float";
  meanScore?: number | null;
  scores?: number[];
};

export type LeaderboardScoringSummary = {
  hasContinuousTasks: boolean;
  binaryTaskCount: number;
  continuousTaskCount: number;
  fullSolveThreshold: number;
  meanScore?: number | null;
  meanScoreCi95?: [number | null, number | null] | null;
};

export type LeaderboardMetrics = {
  passAverage: number | null;
  passAverageStd: number | null;
  repetitionPassRates: number[] | null;
  passAtK: number | null;
  passedTrials: number;
  validTrials: number;
  expectedTrials: number;
  tasksPassed: number;
  taskCount: number;
  completeTasks: number;
  totalCostUsd: number | null;
  costObservedTrials: number;
  averageCostUsd: number | null;
  averageTurns: number | null;
  averageToolCalls: number | null;
  averageOutputTokens: number | null;
  averageDurationMinutes: number | null;
  hasContinuousTasks?: boolean;
  meanScore?: number | null;
  meanScoreStd?: number | null;
  meanScoreCi95?: [number | null, number | null] | null;
  fullSolveRate?: number | null;
  fullSolveThreshold?: number;
  binaryTaskCount?: number;
  continuousTaskCount?: number;
};

export type LeaderboardConfiguration = {
  id: string;
  model: string;
  effort: string;
  batchLabel: string;
  agent: string;
  agentVersion: string;
  status: string;
  metrics: LeaderboardMetrics;
  tasks: LeaderboardTaskScore[];
};

export type LeaderboardData = {
  release: {
    expectedAttempts: number;
    validTrials: number;
    expectedTrials: number;
    status: string;
    batches?: { release: string; label: string }[];
    hasContinuousTasks?: boolean;
    binaryTaskCount?: number;
    continuousTaskCount?: number;
    scoringSummary?: LeaderboardScoringSummary;
  };
  configurations: LeaderboardConfiguration[];
};

export function hasContinuousLeaderboard(data: LeaderboardData): boolean {
  if (data.release.hasContinuousTasks === true) return true;
  if (data.release.scoringSummary?.hasContinuousTasks === true) return true;
  if ((data.release.continuousTaskCount ?? 0) > 0) return true;
  return data.configurations.some(
    (configuration) =>
      configuration.metrics.hasContinuousTasks === true ||
      (configuration.metrics.continuousTaskCount ?? 0) > 0,
  );
}

export function formatMeanScore(value: number | null | undefined, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "N/A";
}

export function formatMeanScoreCi95(
  ci: [number | null, number | null] | null | undefined,
  digits = 2,
): string | null {
  if (!ci) return null;
  const [low, high] = ci;
  if (
    typeof low !== "number" ||
    !Number.isFinite(low) ||
    typeof high !== "number" ||
    !Number.isFinite(high)
  ) {
    return null;
  }
  return `[${low.toFixed(digits)}, ${high.toFixed(digits)}]`;
}

export function attemptDotClass(
  task: Pick<LeaderboardTaskScore, "passes" | "attempts" | "scores">,
  attempt: number,
  fullSolveThreshold = 1.0,
): "is-pass" | "is-partial" | "is-fail" | "is-missing" {
  if (task.scores && attempt < task.scores.length) {
    const score = task.scores[attempt];
    if (score >= fullSolveThreshold) return "is-pass";
    if (score > 0) return "is-partial";
    return "is-fail";
  }
  if (attempt < task.passes) return "is-pass";
  if (attempt < task.attempts) return "is-fail";
  return "is-missing";
}
