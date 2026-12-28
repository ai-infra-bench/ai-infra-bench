import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { extractTaskScoring } from './task-scoring.mjs';
import { formatScoringMode } from '../app/lib/task-format.ts';
import {
  attemptDotClass,
  formatMeanScore,
  formatMeanScoreCi95,
  hasContinuousLeaderboard,
} from '../app/lib/leaderboard-scoring.ts';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

test('extractTaskScoring classifies binary and continuous ci-cases manifests', () => {
  assert.deepEqual(extractTaskScoring(null), { rewardType: 'binary', oracleExpectedReward: null });
  assert.deepEqual(extractTaskScoring({ cases: [{ name: 'neg', expected_reward: 0 }] }), {
    rewardType: 'binary',
    oracleExpectedReward: null,
  });
  assert.deepEqual(
    extractTaskScoring({ reward_type: 'binary', cases: [{ name: 'alt', expected_reward: 1 }] }),
    { rewardType: 'binary', oracleExpectedReward: null },
  );

  // Explicit float with Mode A mid-band oracle target.
  assert.deepEqual(
    extractTaskScoring({
      reward_type: 'float',
      oracle_expected_reward: 0.667,
      cases: [{ name: 'alt-kernel', expected_reward: 0.51, reward_tolerance: 0.05 }],
    }),
    { rewardType: 'float', oracleExpectedReward: 0.667 },
  );

  // Explicit rubric normalizes to float rewardType.
  assert.deepEqual(
    extractTaskScoring({
      reward_type: 'rubric',
      cases: [
        { name: 'oracle', expected_reward: 1.0 },
        { name: 'neg-partial', expected_reward: 0.75, reward_tolerance: 0.05 },
      ],
    }),
    { rewardType: 'float', oracleExpectedReward: 1.0 },
  );

  // Inferred continuous from fractional expected_reward or reward_tolerance.
  assert.deepEqual(
    extractTaskScoring({
      cases: [{ name: 'partial', expected_reward: 0.5 }],
    }),
    { rewardType: 'float', oracleExpectedReward: null },
  );
  assert.deepEqual(
    extractTaskScoring({
      cases: [{ name: 'tol-only', expected_reward: 0, reward_tolerance: 0.02 }],
    }),
    { rewardType: 'float', oracleExpectedReward: null },
  );

  // Booleans, NaN, Infinity, and out-of-range oracle values are ignored cleanly.
  assert.deepEqual(
    extractTaskScoring({
      cases: [{ name: 'bool', expected_reward: true, reward_tolerance: false }],
    }),
    { rewardType: 'binary', oracleExpectedReward: null },
  );
  for (const badOracle of [0, -0.2, 1.1, Number.NaN, Number.POSITIVE_INFINITY, '0.8', true]) {
    assert.deepEqual(
      extractTaskScoring({ reward_type: 'float', oracle_expected_reward: badOracle }),
      { rewardType: 'float', oracleExpectedReward: null },
    );
  }
});

test('every task in tasks/ produces valid scoring metadata', () => {
  const tasksDir = path.join(repoRoot, 'tasks');
  for (const entry of readdirSync(tasksDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    let manifest = null;
    try {
      manifest = JSON.parse(readFileSync(path.join(tasksDir, entry.name, 'validation', 'ci-cases.json'), 'utf8'));
    } catch {
      manifest = null;
    }
    const scoring = extractTaskScoring(manifest);
    assert.ok(scoring.rewardType === 'binary' || scoring.rewardType === 'float', entry.name);
    if (scoring.oracleExpectedReward !== null) {
      assert.ok(
        scoring.oracleExpectedReward > 0 && scoring.oracleExpectedReward <= 1,
        `${entry.name}: oracleExpectedReward out of range`,
      );
    }
  }
});

test('formatScoringMode and leaderboard scoring helpers behave deterministically', () => {
  assert.equal(formatScoringMode('binary'), 'Binary 0/1');
  assert.equal(formatScoringMode(undefined), 'Binary 0/1');
  assert.equal(formatScoringMode('float'), 'Continuous [0, 1]');
  assert.equal(formatScoringMode('rubric'), 'Continuous [0, 1]');

  assert.equal(formatMeanScore(0.65), '0.650');
  assert.equal(formatMeanScore(null), 'N/A');
  assert.equal(formatMeanScoreCi95([0.412, 0.889]), '[0.41, 0.89]');
  assert.equal(formatMeanScoreCi95([null, null]), null);

  const baseRelease = {
    expectedAttempts: 4,
    validTrials: 4,
    expectedTrials: 4,
    status: 'complete',
  };
  assert.equal(hasContinuousLeaderboard({ release: baseRelease, configurations: [] }), false);
  assert.equal(
    hasContinuousLeaderboard({
      release: { ...baseRelease, hasContinuousTasks: true },
      configurations: [],
    }),
    true,
  );
  assert.equal(
    hasContinuousLeaderboard({
      release: baseRelease,
      configurations: [{
        id: 'cfg',
        model: 'm',
        effort: 'high',
        batchLabel: 'b',
        agent: 'a',
        agentVersion: '1',
        status: 'complete',
        metrics: {
          passAverage: 50,
          passAverageStd: null,
          repetitionPassRates: null,
          passAtK: 50,
          passedTrials: 2,
          validTrials: 4,
          expectedTrials: 4,
          tasksPassed: 1,
          taskCount: 1,
          completeTasks: 1,
          totalCostUsd: 1,
          costObservedTrials: 4,
          averageCostUsd: 0.25,
          averageTurns: 1,
          averageToolCalls: 1,
          averageOutputTokens: 10,
          averageDurationMinutes: 1,
          hasContinuousTasks: true,
        },
        tasks: [],
      }],
    }),
    true,
  );

  assert.equal(attemptDotClass({ passes: 1, attempts: 4, scores: [1.0, 0.65, 0.0] }, 0), 'is-pass');
  assert.equal(attemptDotClass({ passes: 1, attempts: 4, scores: [1.0, 0.65, 0.0] }, 1), 'is-partial');
  assert.equal(attemptDotClass({ passes: 1, attempts: 4, scores: [1.0, 0.65, 0.0] }, 2), 'is-fail');
  assert.equal(attemptDotClass({ passes: 1, attempts: 3, scores: [1.0, 0.65, 0.0] }, 3), 'is-missing');
  assert.equal(attemptDotClass({ passes: 2, attempts: 3 }, 1), 'is-pass');
  assert.equal(attemptDotClass({ passes: 2, attempts: 3 }, 2), 'is-fail');
  assert.equal(attemptDotClass({ passes: 2, attempts: 3 }, 3), 'is-missing');
});
