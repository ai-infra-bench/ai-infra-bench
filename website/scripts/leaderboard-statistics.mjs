function chronological(trials, startedAt, name) {
  for (const trial of trials) {
    if (!Number.isFinite(Date.parse(trial[startedAt]))) {
      throw new Error(`Missing execution time for ${trial[name]}`);
    }
  }
  return [...trials].sort((a, b) => Date.parse(a[startedAt]) - Date.parse(b[startedAt])
    || a[startedAt].localeCompare(b[startedAt]) || a[name].localeCompare(b[name]));
}

// Harbor submits repetitions in order. Number each task's attempts by execution
// start, preserving an invalid original's slot when its replacement runs later.
export function orderTaskRepetitions(trials, manifests, expectedAttempts, missingSlots = []) {
  if (trials.length < expectedAttempts && missingSlots.length) {
    const missing = new Set(missingSlots);
    if (missing.size !== missingSlots.length || [...missing].some(slot => !Number.isInteger(slot) || slot < 1 || slot > expectedAttempts)
      || trials.length + missing.size !== expectedAttempts) throw new Error('Invalid missing repetition slots');
    if (new Set(trials.map(trial => trial.sourceJob)).size !== 1 || manifests.some(manifest => manifest.status !== 'valid')) {
      throw new Error('Partial repetitions with replacements require an explicit full mapping');
    }
    if (new Set(trials.map(trial => trial.trial)).size !== trials.length) throw new Error('Duplicate trial in repetition data');
    const ordered = chronological(trials, 'startedAt', 'trial');
    let index = 0;
    return Array.from({ length: expectedAttempts }, (_, slot) => missing.has(slot + 1) ? null : ordered[index++]);
  }
  if (trials.length !== expectedAttempts) return null;
  const byName = new Map(trials.map((trial) => [trial.trial, trial]));
  if (byName.size !== trials.length) throw new Error('Duplicate trial in repetition data');

  const jobs = new Set(trials.map((trial) => trial.sourceJob));
  if (jobs.size === 1) return chronological(trials, 'startedAt', 'trial');

  const sourceBatches = new Map();
  for (const manifest of manifests) {
    const batch = sourceBatches.get(manifest.source_job) ?? [];
    batch.push(manifest);
    sourceBatches.set(manifest.source_job, batch);
  }
  const originals = [...sourceBatches.values()].filter((batch) => batch.length === expectedAttempts
    && batch.some((manifest) => byName.has(manifest.trial_name)));
  if (originals.length === 1) {
    const original = chronological(originals[0], 'started_at', 'trial_name');
    const originalNames = new Set(original.map((manifest) => manifest.trial_name));
    const missing = original.filter((manifest) => !byName.has(manifest.trial_name));
    const replacements = trials.filter((trial) => !originalNames.has(trial.trial));
    if (missing.length === 1 && missing[0].status === 'excluded' && replacements.length === 1) {
      return original.map((manifest) => byName.get(manifest.trial_name) ?? replacements[0]);
    }
  }

  if (manifests.every((manifest) => manifest.status === 'valid')) {
    return chronological(trials, 'startedAt', 'trial');
  }
  throw new Error(`Ambiguous replacement-to-repetition mapping for ${trials[0]?.task ?? 'task'}`);
}

export function repetitionStatistics(taskRepetitions, expectedAttempts, { allowPartial = false } = {}) {
  if (!taskRepetitions.length || taskRepetitions.some((trials) => !trials || trials.length !== expectedAttempts)) return null;
  if (!allowPartial && taskRepetitions.some(trials => trials.some(trial => trial === null))) return null;
  const taskCounts = Array.from({ length: expectedAttempts }, (_, index) => taskRepetitions.filter(trials => trials[index] !== null).length);
  if (taskCounts.some(count => count === 0)) return null;
  const passes = Array.from({ length: expectedAttempts }, (_, index) => (
    taskRepetitions.reduce((sum, trials) => {
      if (trials[index] === null) return sum;
      const reward = trials[index].reward;
      if (reward !== 0 && reward !== 1) throw new Error('Pass statistics require binary rewards');
      return sum + reward;
    }, 0)
  ));
  const passRates = passes.map((count, index) => 100 * count / taskCounts[index]);
  const mean = passRates.reduce((sum, value) => sum + value, 0) / expectedAttempts;
  const standardDeviation = expectedAttempts > 1
    ? Math.sqrt(passRates.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (expectedAttempts - 1))
    : null;
  return { passes, passRates, taskCounts, mean, standardDeviation };
}

function lcgNext(state) {
  return (Math.imul(state, 1664525) + 1013904223) >>> 0;
}

function round6(value) {
  return Math.round(value * 1e6) / 1e6;
}

function isValidContinuousReward(reward) {
  return typeof reward === 'number' && Number.isFinite(reward) && reward >= 0 && reward <= 1;
}

// Deterministic 95% bootstrap CI for the mean of continuous [0, 1] scores.
// Matches `bootstrap_mean_ci_95` in tools/eval_receipt.py using the same 32-bit LCG
// (exact 6-decimal bootstrap CI parity). Pass nResamples=0 to skip resampling.
export function bootstrapMeanCi95(values, { nResamples = 2000, seed = 42 } = {}) {
  if (!values.length) return { mean: null, ci95Low: null, ci95High: null };
  if (!Number.isInteger(nResamples) || nResamples < 0) {
    throw new Error('nResamples must be a non-negative integer');
  }
  for (const value of values) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error('Bootstrap scores must be finite numbers');
    }
  }
  const n = values.length;
  const observed = values.reduce((sum, value) => sum + value, 0) / n;
  if (nResamples === 0) {
    return { mean: round6(observed), ci95Low: null, ci95High: null };
  }
  let state = seed >>> 0;
  const samples = new Array(nResamples);
  for (let i = 0; i < nResamples; i += 1) {
    let total = 0;
    for (let j = 0; j < n; j += 1) {
      state = lcgNext(state);
      total += values[state % n];
    }
    samples[i] = total / n;
  }
  samples.sort((a, b) => a - b);
  const lowIdx = Math.max(0, Math.floor(0.025 * (nResamples - 1)));
  const highIdx = Math.min(nResamples - 1, Math.floor(0.975 * (nResamples - 1)));
  return {
    mean: round6(observed),
    ci95Low: round6(samples[lowIdx]),
    ci95High: round6(samples[highIdx]),
  };
}

// Dual continuous/binary repetition statistics: Mean Score ([0, 1] + 95% bootstrap CI)
// alongside Full-Solve Rate (reward >= fullSolveThreshold, default 1.0).
// Matches `continuous_score_statistics` in tools/eval_receipt.py.
export function continuousScoreStatistics(
  taskRepetitions,
  expectedAttempts,
  { allowPartial = false, fullSolveThreshold = 1.0, bootstrapResamples = 2000, seed = 42 } = {},
) {
  if (!taskRepetitions.length || taskRepetitions.some((trials) => !trials || trials.length !== expectedAttempts)) return null;
  if (!allowPartial && taskRepetitions.some((trials) => trials.some((trial) => trial === null))) return null;
  const taskCounts = Array.from({ length: expectedAttempts }, (_, index) => taskRepetitions.filter((trials) => trials[index] !== null).length);
  if (taskCounts.some((count) => count === 0)) return null;
  if (!isValidContinuousReward(fullSolveThreshold) || fullSolveThreshold <= 0) {
    throw new Error('fullSolveThreshold must be a finite positive number');
  }

  const meanScores = [];
  const fullSolves = [];
  const allRewards = [];
  for (let index = 0; index < expectedAttempts; index += 1) {
    let repTotal = 0;
    let repFull = 0;
    for (const trials of taskRepetitions) {
      const trial = trials[index];
      if (trial === null) continue;
      const reward = trial.reward;
      if (!isValidContinuousReward(reward)) {
        throw new Error('Continuous score statistics require finite rewards in [0, 1]');
      }
      repTotal += reward;
      allRewards.push(reward);
      if (reward >= fullSolveThreshold) repFull += 1;
    }
    meanScores.push(repTotal / taskCounts[index]);
    fullSolves.push(repFull);
  }

  const fullSolveRates = fullSolves.map((count, index) => (100 * count) / taskCounts[index]);
  const repetitionMeanScore = meanScores.reduce((sum, value) => sum + value, 0) / expectedAttempts;
  const meanScore = allRewards.reduce((sum, value) => sum + value, 0) / allRewards.length;
  const meanScoreStd = expectedAttempts > 1
    ? Math.sqrt(meanScores.reduce((sum, value) => sum + (value - repetitionMeanScore) ** 2, 0) / (expectedAttempts - 1))
    : null;
  const fullSolveRate = fullSolveRates.reduce((sum, value) => sum + value, 0) / expectedAttempts;
  const fullSolveStd = expectedAttempts > 1
    ? Math.sqrt(fullSolveRates.reduce((sum, value) => sum + (value - fullSolveRate) ** 2, 0) / (expectedAttempts - 1))
    : null;
  const meanScoreBootstrapCi95 = bootstrapMeanCi95(allRewards, { nResamples: bootstrapResamples, seed });

  return {
    taskCounts,
    meanScores,
    meanScore,
    repetitionMeanScore,
    meanScoreStd,
    meanScoreBootstrapCi95,
    fullSolves,
    fullSolveRates,
    fullSolveRate,
    fullSolveStd,
    fullSolveThreshold,
  };
}
