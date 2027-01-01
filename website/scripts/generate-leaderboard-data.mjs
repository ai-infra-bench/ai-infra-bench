import { readFile, readdir, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  bootstrapMeanCi95,
  continuousScoreStatistics,
  orderTaskRepetitions,
  repetitionStatistics,
} from './leaderboard-statistics.mjs';
import { assertArchiveCoverage, assertTrialIdentity, assertValidOutcome, manifestPathParts, recordedMetric } from './leaderboard-archive.mjs';

const projectDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function readOption(name, fallback) {
  const index = process.argv.indexOf(name);
  return index === -1 ? fallback : process.argv[index + 1];
}

const archiveRoot = path.resolve(
  readOption('--root', '/mnt/nas/ai-infra-bench/leaderboard'),
);
const explicitLocation = ['--root', '--release', '--archive-dir', '--manifest-dir'].some(option => process.argv.includes(option));
const sourcePath = readOption('--source', explicitLocation ? null : path.join(projectDir, 'leaderboard-source.json'));
const source = sourcePath ? JSON.parse(await readFile(path.resolve(sourcePath), 'utf8')) : {};
const release = readOption('--release', source.release ?? '2026-09-08');
const expectedAttempts = Number(readOption('--attempts', source.expectedAttempts ?? '4'));
const archiveDirectory = path.resolve(readOption('--archive-dir', source.archiveDirectory ?? path.join(archiveRoot, 'archive', release)));
const manifestDirectory = path.resolve(readOption('--manifest-dir', source.manifestDirectory ?? path.join(archiveRoot, 'manifests', release)));
if (source.sources?.length && ['--root', '--archive-dir', '--manifest-dir'].some(option => process.argv.includes(option))) {
  throw new Error('Location overrides cannot be combined with multiple leaderboard sources');
}
const locations = source.sources?.length
  ? source.sources.map((entry) => {
    if (!entry.release || !entry.archiveDirectory || !entry.manifestDirectory || !entry.batchLabel) {
      throw new Error('Each leaderboard source needs release, archiveDirectory, manifestDirectory and batchLabel');
    }
    return {
      release: entry.release,
      archiveDirectory: path.resolve(entry.archiveDirectory),
      manifestDirectory: path.resolve(entry.manifestDirectory),
      batchLabel: entry.batchLabel,
      tokenPricing: entry.tokenPricing ?? {},
      requireUniformTaskChecksum: entry.requireUniformTaskChecksum === true,
    };
  })
  : [{ release: source.manifestRelease ?? null, archiveDirectory, manifestDirectory, batchLabel: source.batchLabel ?? release, tokenPricing: source.tokenPricing ?? {}, requireUniformTaskChecksum: false }];
const outputPath = path.resolve(
  readOption('--output', path.join(projectDir, 'app/generated/leaderboard.json')),
);

if (!Number.isInteger(expectedAttempts) || expectedAttempts < 1) {
  throw new Error(`--attempts must be a positive integer, received ${expectedAttempts}`);
}

async function walkJsonFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const entryPath = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await walkJsonFiles(entryPath));
    else if (entry.isFile() && entry.name.endsWith('.json')) files.push(entryPath);
  }
  return files.sort();
}

async function readJson(file) {
  return JSON.parse(await readFile(file, 'utf8'));
}

function mean(values) {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function round(value, places = 4) {
  if (value === null || value === undefined || !Number.isFinite(value)) return null;
  const scale = 10 ** places;
  return Math.round(value * scale) / scale;
}

function parseDate(value) {
  const timestamp = Date.parse(value ?? '');
  return Number.isFinite(timestamp) ? timestamp : null;
}

function wilsonInterval(successes, total) {
  if (!total) return { low: null, high: null };
  const z = 1.959963984540054;
  const z2 = z ** 2;
  const proportion = successes / total;
  const denominator = 1 + z2 / total;
  const center = (proportion + z2 / (2 * total)) / denominator;
  const spread = z * Math.sqrt(
    proportion * (1 - proportion) / total + z2 / (4 * total ** 2),
  ) / denominator;
  return {
    low: round(Math.max(0, center - spread) * 100, 2),
    high: round(Math.min(1, center + spread) * 100, 2),
  };
}

function effortRank(effort) {
  return ({ low: 0, medium: 1, high: 2, xhigh: 3 })[effort] ?? 99;
}

const manifestBatches = await Promise.all(locations.map(async (location) => {
  const entries = await Promise.all(
    (await walkJsonFiles(location.manifestDirectory)).map(readJson),
  );
  if (!entries.length) throw new Error(`No manifests found in ${location.manifestDirectory}`);
  for (const manifest of entries) {
    if (location.release && manifest.release !== location.release) {
      throw new Error(`${manifest.trial_name}: manifest release differs from ${location.release}`);
    }
  }
  if (typeof location.tokenPricing !== 'object' || location.tokenPricing === null || Array.isArray(location.tokenPricing)
    || Object.entries(location.tokenPricing).some(([model, rates]) => !model || !rates
      || ['uncachedInputUsdPerMillion', 'cachedInputUsdPerMillion', 'outputUsdPerMillion']
        .some(key => typeof rates[key] !== 'number' || !Number.isFinite(rates[key]) || rates[key] < 0))) {
    throw new Error(`Invalid tokenPricing in ${location.batchLabel}`);
  }
  if (location.requireUniformTaskChecksum) {
    const checksums = new Map();
    for (const manifest of entries) {
      if (typeof manifest.task_checksum !== 'string' || !manifest.task_checksum) {
        throw new Error(`Missing task checksum in ${location.batchLabel}: ${manifest.trial_name}`);
      }
      const previous = checksums.get(manifest.task);
      if (previous && previous !== manifest.task_checksum) {
        throw new Error(`Task checksum differs within ${location.batchLabel}: ${manifest.task}`);
      }
      checksums.set(manifest.task, manifest.task_checksum);
    }
  }
  await assertArchiveCoverage(location.archiveDirectory, entries);
  return entries.map((manifest) => ({
    ...manifest,
    archiveDirectory: location.archiveDirectory,
    batchLabel: location.batchLabel,
    tokenPricing: location.tokenPricing[manifest.model] ?? null,
  }));
}));
if (manifestBatches.length > 1) {
  const firstTasks = [...new Set(manifestBatches[0].map(manifest => manifest.task))].sort().join('\u0000');
  if (manifestBatches.some(batch => [...new Set(batch.map(manifest => manifest.task))].sort().join('\u0000') !== firstTasks)) {
    throw new Error('Evaluation batches have different task names');
  }
}
const manifests = manifestBatches.flat();

const tasks = [...new Set(manifests.map((manifest) => manifest.task))].sort();
const configurationKeys = [...new Set(manifests.map((manifest) => [
  manifest.model,
  manifest.reasoning_effort,
  manifest.agent,
  manifest.agent_version,
].join('\u0000')))];

const validTrials = [];
const excludedTrials = [];

for (const manifest of manifests) {
  const publicManifest = {
    task: manifest.task,
    model: manifest.model,
    effort: manifest.reasoning_effort,
    agent: manifest.agent,
    agentVersion: manifest.agent_version,
    trial: manifest.trial_name,
    batchLabel: manifest.batchLabel,
    reasons: manifest.exclusion_reasons ?? [],
  };

  if (manifest.status !== 'valid') {
    excludedTrials.push(publicManifest);
    continue;
  }

  const trialDirectory = path.join(manifest.archiveDirectory, ...manifestPathParts(manifest));
  const [result, trajectory, config] = await Promise.all([
    readJson(path.join(trialDirectory, 'result.json')),
    readJson(path.join(trialDirectory, 'agent/trajectory.json')),
    readJson(path.join(trialDirectory, 'config.json')),
  ]);
  assertTrialIdentity(manifest, result, config, trajectory);
  assertValidOutcome(manifest, result, trajectory);
  const agentSteps = (trajectory.steps ?? []).filter((step) => step.source === 'agent');
  const inputTokens = recordedMetric(result.agent_result?.n_input_tokens, trajectory.final_metrics.total_prompt_tokens, 'input tokens');
  const cachedTokens = recordedMetric(result.agent_result?.n_cache_tokens, trajectory.final_metrics.total_cached_tokens, 'cached tokens');
  const outputTokens = recordedMetric(result.agent_result?.n_output_tokens, trajectory.final_metrics.total_completion_tokens, 'output tokens');
  if (cachedTokens > inputTokens) throw new Error(`${manifest.trial_name}: cached tokens exceed input tokens`);
  const rates = manifest.tokenPricing;

  const startedAt = parseDate(result.started_at);
  const finishedAt = parseDate(result.finished_at);
  validTrials.push({
    ...publicManifest,
    sourceJob: manifest.source_job,
    rewardType: manifest.reward_type === 'float' || manifest.reward_type === 'rubric' ? 'float' : 'binary',
    reward: result.verifier_result.rewards.reward,
    // Gateway models can inherit Claude Code's unrelated model tariff.
    // Reprice from recorded tokens when an explicit official list rate is supplied.
    costUsd: rates
      ? ((inputTokens - cachedTokens) * rates.uncachedInputUsdPerMillion
        + cachedTokens * rates.cachedInputUsdPerMillion
        + outputTokens * rates.outputUsdPerMillion) / 1_000_000
      : recordedMetric(result.agent_result?.cost_usd, trajectory.final_metrics.total_cost_usd, 'cost', true),
    inputTokens,
    cachedTokens,
    outputTokens,
    turns: agentSteps.length,
    toolCalls: agentSteps.reduce((sum, step) => sum + (step.tool_calls?.length ?? 0), 0),
    durationSeconds: startedAt !== null && finishedAt !== null ? (finishedAt - startedAt) / 1000 : null,
    startedAt: result.started_at,
    finishedAt: result.finished_at,
  });
}

const FULL_SOLVE_THRESHOLD = 1.0;
const taskRewardTypes = Object.fromEntries(tasks.map((task) => {
  const hasContinuousManifest = manifests.some((manifest) => (
    manifest.task === task && (manifest.reward_type === 'float' || manifest.reward_type === 'rubric')
  ));
  const hasContinuousTrial = validTrials.some((trial) => (
    trial.task === task && trial.reward !== 0 && trial.reward !== 1
  ));
  return [task, hasContinuousManifest || hasContinuousTrial ? 'float' : 'binary'];
}));
const continuousTasks = tasks.filter((task) => taskRewardTypes[task] === 'float');
const binaryTasks = tasks.filter((task) => taskRewardTypes[task] === 'binary');
const hasContinuousTasks = continuousTasks.length > 0;

const configurations = configurationKeys.map((key) => {
  const [model, effort, agent, agentVersion] = key.split('\u0000');
  const configurationManifests = manifests.filter((manifest) => manifest.model === model
    && manifest.reasoning_effort === effort && manifest.agent === agent && manifest.agent_version === agentVersion);
  const batches = [...new Set(configurationManifests.map((manifest) => manifest.batchLabel))];
  if (batches.length !== 1) throw new Error(`Configuration crosses evaluation batches: ${model}/${effort}`);
  const pricingPolicies = [...new Set(configurationManifests.map((manifest) => JSON.stringify(manifest.tokenPricing)))];
  if (pricingPolicies.length !== 1) throw new Error(`Configuration crosses pricing policies: ${model}/${effort}`);
  const tokenPricing = configurationManifests[0].tokenPricing;
  const trials = validTrials.filter((trial) => (
    trial.model === model
    && trial.effort === effort
    && trial.agent === agent
    && trial.agentVersion === agentVersion
  ));
  const taskResults = tasks.map((task) => {
    const attempts = trials.filter((trial) => trial.task === task);
    if (attempts.length > expectedAttempts) throw new Error(`Too many valid attempts: ${model}/${effort}/${task}`);
    const rewardType = taskRewardTypes[task];
    const sortedAttempts = [...attempts].sort((a, b) => (
      (parseDate(a.startedAt) ?? 0) - (parseDate(b.startedAt) ?? 0)
      || a.trial.localeCompare(b.trial)
    ));
    return {
      task,
      attempts: attempts.length,
      passes: attempts.filter((trial) => trial.reward >= FULL_SOLVE_THRESHOLD).length,
      costUsd: attempts.some((trial) => trial.costUsd !== null)
        ? round(attempts.reduce((sum, trial) => sum + (trial.costUsd ?? 0), 0)) : null,
      costObservedAttempts: attempts.filter((trial) => trial.costUsd !== null).length,
      rewardType,
      meanScore: attempts.length ? round(mean(attempts.map((trial) => trial.reward)), 4) : null,
      ...(rewardType === 'float' ? { scores: sortedAttempts.map((trial) => round(trial.reward, 6)) } : {}),
    };
  });
  const passes = trials.filter((trial) => trial.reward >= FULL_SOLVE_THRESHOLD).length;
  const tasksPassed = taskResults.filter((task) => task.passes > 0).length;
  const configurationId = [model, effort, agent, agentVersion].join('--');
  const costedTrials = trials.filter((trial) => trial.costUsd !== null);
  if (trials.length && !costedTrials.length) throw new Error(`No recorded cost for ${configurationId}`);
  const totalCostUsd = costedTrials.reduce((sum, trial) => sum + trial.costUsd, 0);
  const passAverage = trials.length ? passes / trials.length * 100 : null;
  const passAtK = tasks.length ? tasksPassed / tasks.length * 100 : null;
  const orderedMatrix = tasks.map((task) => orderTaskRepetitions(
    trials.filter((trial) => trial.task === task),
    configurationManifests.filter((manifest) => manifest.task === task),
    expectedAttempts,
    source.missingRepetitions?.find(item => item.configurationId === configurationId && item.task === task)?.slots ?? [],
  ));
  const hasNonBinaryTrials = trials.some((trial) => trial.reward !== 0 && trial.reward !== 1);
  const continuousStats = continuousScoreStatistics(orderedMatrix, expectedAttempts, {
    allowPartial: true,
    fullSolveThreshold: FULL_SOLVE_THRESHOLD,
  });
  const repetitions = hasNonBinaryTrials
    ? (continuousStats ? {
      passes: continuousStats.fullSolves,
      passRates: continuousStats.fullSolveRates,
      taskCounts: continuousStats.taskCounts,
      mean: continuousStats.fullSolveRate,
      standardDeviation: continuousStats.fullSolveStd,
    } : null)
    : repetitionStatistics(orderedMatrix, expectedAttempts, { allowPartial: true });
  if (trials.length && !repetitions) throw new Error(`Cannot establish repetition slots for ${configurationId}; provide verified missingRepetitions in --source`);
  const fallbackBootstrap = !continuousStats && trials.length
    ? bootstrapMeanCi95(trials.map((trial) => trial.reward))
    : null;
  const meanScoreValue = continuousStats
    ? round(continuousStats.meanScore, 6)
    : fallbackBootstrap?.mean ?? null;
  const meanScoreCi95 = continuousStats
    ? [continuousStats.meanScoreBootstrapCi95.ci95Low, continuousStats.meanScoreBootstrapCi95.ci95High]
    : fallbackBootstrap
      ? [fallbackBootstrap.ci95Low, fallbackBootstrap.ci95High]
      : null;

  return {
    id: configurationId,
    model,
    modelLabel: model,
    batchLabel: batches[0],
    costBasis: tokenPricing ? 'official-list-estimate' : 'agent-reported',
    ...(tokenPricing ? { tokenPricing } : {}),
    effort,
    agent,
    agentVersion,
    status: taskResults.every((task) => task.attempts === expectedAttempts) ? 'complete' : 'partial',
    metrics: {
      passAverage: round(passAverage, 2),
      passAverageStd: round(repetitions?.standardDeviation, 2),
      repetitionPassRates: repetitions?.passRates.map((rate) => round(rate, 4)) ?? null,
      repetitionPassedTasks: repetitions?.passes ?? null,
      repetitionTaskCounts: repetitions?.taskCounts ?? null,
      passAverageCi95: wilsonInterval(passes, trials.length),
      passAtK: round(passAtK, 2),
      passAtKCi95: wilsonInterval(tasksPassed, tasks.length),
      passedTrials: passes,
      validTrials: trials.length,
      expectedTrials: tasks.length * expectedAttempts,
      tasksPassed,
      taskCount: tasks.length,
      completeTasks: taskResults.filter((task) => task.attempts === expectedAttempts).length,
      hasContinuousTasks,
      meanScore: meanScoreValue,
      meanScoreStd: continuousStats ? round(continuousStats.meanScoreStd, 6) : null,
      meanScoreCi95,
      fullSolveRate: round(passAverage, 2),
      fullSolveThreshold: FULL_SOLVE_THRESHOLD,
      binaryTaskCount: binaryTasks.length,
      continuousTaskCount: continuousTasks.length,
      totalCostUsd: costedTrials.length ? round(totalCostUsd) : null,
      averageCostUsd: round(mean(costedTrials.map((trial) => trial.costUsd))),
      costObservedTrials: costedTrials.length,
      passesPer100Usd: costedTrials.length === trials.length && totalCostUsd
        ? round(passes / totalCostUsd * 100, 2) : null,
      averageTurns: round(mean(trials.map((trial) => trial.turns)), 2),
      averageToolCalls: round(mean(trials.map((trial) => trial.toolCalls)), 2),
      averageOutputTokens: round(mean(trials.map((trial) => trial.outputTokens)), 0),
      averageDurationMinutes: round(mean(
        trials.map((trial) => trial.durationSeconds).filter((value) => value !== null),
      ) / 60, 2),
      inputTokens: trials.reduce((sum, trial) => sum + trial.inputTokens, 0),
      cachedTokens: trials.reduce((sum, trial) => sum + trial.cachedTokens, 0),
      outputTokens: trials.reduce((sum, trial) => sum + trial.outputTokens, 0),
    },
    tasks: taskResults,
  };
}).sort((a, b) => (
  (hasContinuousTasks ? (b.metrics.meanScore ?? -1) - (a.metrics.meanScore ?? -1) : 0)
  || (b.metrics.passAverage ?? -1) - (a.metrics.passAverage ?? -1)
  || a.model.localeCompare(b.model)
  || effortRank(b.effort) - effortRank(a.effort)
));

const finishedTimes = validTrials.map((trial) => parseDate(trial.finishedAt)).filter((value) => value !== null);
const startedTimes = validTrials.map((trial) => parseDate(trial.startedAt)).filter((value) => value !== null);
const exclusionReasons = {};
for (const trial of excludedTrials) {
  for (const reason of trial.reasons.length ? trial.reasons : ['unspecified']) {
    exclusionReasons[reason] = (exclusionReasons[reason] ?? 0) + 1;
  }
}

const suiteBootstrap = validTrials.length
  ? bootstrapMeanCi95(validTrials.map((trial) => trial.reward))
  : { mean: null, ci95Low: null, ci95High: null };

const data = {
  schemaVersion: 'ai_infra_bench_leaderboard.v1',
  generatedAt: new Date().toISOString(),
  release: {
    id: release,
    label: source.label ?? 'September 2026',
    expectedAttempts,
    batches: locations.map(({ release: sourceRelease, batchLabel }) => ({ release: sourceRelease ?? release, label: batchLabel })),
    taskCount: tasks.length,
    configurationCount: configurations.length,
    validTrials: validTrials.length,
    expectedTrials: tasks.length * configurations.length * expectedAttempts,
    excludedTrials: excludedTrials.length,
    hasContinuousTasks,
    binaryTaskCount: binaryTasks.length,
    continuousTaskCount: continuousTasks.length,
    scoringSummary: {
      hasContinuousTasks,
      binaryTaskCount: binaryTasks.length,
      continuousTaskCount: continuousTasks.length,
      fullSolveThreshold: FULL_SOLVE_THRESHOLD,
      meanScore: suiteBootstrap.mean,
      meanScoreCi95: [suiteBootstrap.ci95Low, suiteBootstrap.ci95High],
    },
    status: configurations.every((configuration) => configuration.status === 'complete') ? 'complete' : 'partial',
    evaluatedFrom: startedTimes.length ? new Date(Math.min(...startedTimes)).toISOString() : null,
    evaluatedThrough: finishedTimes.length ? new Date(Math.max(...finishedTimes)).toISOString() : null,
  },
  methodology: {
    passAverage: 'Successful trials divided by all valid trials.',
    passAverageStd: `Sample standard deviation (ddof=1) of the ${expectedAttempts} repetition pass rates, in percentage points. Each repetition uses its observed task count; missing attempts are not failures.`,
    ...(hasContinuousTasks ? {
      meanScore: 'Mean reward across valid trials on [0, 1], with deterministic 95% bootstrap confidence interval (seed=42, 2000 resamples).',
      fullSolveRate: `Percentage of valid trials achieving reward >= ${FULL_SOLVE_THRESHOLD.toFixed(1)}. Matches passAverage for binary suites.`,
    } : {}),
    repetitions: 'Attempts are ordered by execution start within each task. A later infrastructure replacement fills its original attempt slot; a complete task rerun uses the new batch order. Missing slots require explicit, verified source metadata. Ambiguous mappings are rejected.',
    incompleteConfigurations: 'Pass average and costs use actual valid trials. Repetition pass rates use the observed task counts recorded in repetitionTaskCounts, without zero-imputation.',
    passAtK: `Tasks with at least one success across ${expectedAttempts} valid attempts, divided by all tasks.`,
    confidenceInterval: 'Wilson score interval at 95% confidence.',
    costEfficiency: 'Successful trials per $100 of recorded model cost.',
    costCoverage: 'Cost sums and averages use only trials with a recorded or repriced cost. costObservedTrials records coverage; cost efficiency is unavailable when any valid trial lacks cost. DeepSeek Flash is repriced from recorded input/cache/output tokens at DeepSeek official peak list rates without off-peak discounts; this is an estimate, not the third-party gateway bill.',
    evaluationBatches: 'Rows retain their evaluation batch. Task names match across batches, while frozen task checksums may differ; cross-batch curves are descriptive comparisons.',
  },
  tasks,
  configurations,
  exclusions: {
    count: excludedTrials.length,
    byReason: exclusionReasons,
    trials: excludedTrials.sort((a, b) => a.trial.localeCompare(b.trial)),
  },
};

await mkdir(path.dirname(outputPath), { recursive: true });
await writeFile(outputPath, `${JSON.stringify(data, null, 2)}\n`);
console.log(JSON.stringify({
  output: outputPath,
  release,
  tasks: tasks.length,
  configurations: configurations.length,
  validTrials: validTrials.length,
  excludedTrials: excludedTrials.length,
  status: data.release.status,
}));
