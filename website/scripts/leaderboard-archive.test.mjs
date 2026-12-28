import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { assertArchiveCoverage, assertTrialIdentity, assertValidOutcome, manifestPathParts, recordedMetric } from './leaderboard-archive.mjs';
import { bootstrapMeanCi95 } from './leaderboard-statistics.mjs';

const manifest = { task: 'task-a', model: 'model-a', reasoning_effort: 'high', agent: 'codex', agent_version: '0.153.4', trial_name: 'trial-a', status: 'valid', reward: 1, task_checksum: 'task-hash', started_at: '2026-09-08T00:00:00Z', finished_at: '2026-09-08T00:01:00Z' };
function fixture(m = manifest) {
  const agent = { name: m.agent, model_name: m.model, kwargs: { version: m.agent_version } };
  const result = { task_name: 'ai-infra-bench/' + m.task, trial_name: m.trial_name, task_checksum: m.task_checksum, started_at: m.started_at, finished_at: m.finished_at, exception_info: null, agent_result: { cost_usd: 1, n_input_tokens: 100, n_cache_tokens: 50, n_output_tokens: 20 }, verifier_result: { rewards: { reward: m.reward } } };
  const config = { trial_name: m.trial_name, agent };
  const trajectory = { agent: { model_name: m.model, version: m.agent_version }, final_metrics: { total_cost_usd: 1 }, steps: [{ source: 'agent', message: 'done', tool_calls: [] }] };
  return { result, config, trajectory };
}

test('archive identity and outcomes are validated before aggregation', () => {
  const { result, config, trajectory } = fixture();
  assertTrialIdentity(manifest, result, config, trajectory);
  assertValidOutcome(manifest, result, trajectory);
  assert.throws(() => assertTrialIdentity(manifest, { ...result, task_name: 'wrong' }, config, trajectory), /task mismatch/);
  assert.throws(() => assertTrialIdentity(manifest, result, { ...config, agent: { ...config.agent, model_name: 'wrong' } }, trajectory), /model mismatch/);
  for (const reward of [undefined, null, '1', 0.5, NaN]) assert.throws(() => assertValidOutcome(manifest, { ...result, verifier_result: { rewards: { reward } } }, trajectory), /reward/);
  assert.throws(() => assertValidOutcome(manifest, result, { ...trajectory, steps: [{ message: '<turn_aborted>' }] }), /invalid/);
  assert.throws(() => assertValidOutcome(manifest, { ...result, exception_info: { exception_type: 'ApiRateLimitError' } }, trajectory), /invalid/);
  const timeoutManifest = { ...manifest, budget_timeout: true };
  const timeoutResult = { ...result, exception_info: { exception_type: 'AgentTimeoutError' } };
  assertValidOutcome(timeoutManifest, timeoutResult, trajectory);
  assert.throws(() => assertValidOutcome(manifest, timeoutResult, trajectory), /budget-timeout/);
  assert.throws(() => assertValidOutcome({ ...manifest, budget_timeout: false }, timeoutResult, trajectory), /budget-timeout/);
});

test('safe metadata paths and zero versus missing measurements', () => {
  assert.equal(manifestPathParts(manifest).join('/'), 'task-a/model-a/high/codex-0.153.4/trial-a');
  for (const task of ['../outside', '', undefined]) assert.throws(() => manifestPathParts({ ...manifest, task }), /Unsafe/);
  assert.throws(() => manifestPathParts({ ...manifest, agent: undefined }), /Unsafe/);
  assert.throws(() => manifestPathParts({ ...manifest, status: 'pending' }), /status/);
  assert.equal(recordedMetric(0, 10, 'cost'), 0);
  assert.equal(recordedMetric(null, 10, 'cost'), 10);
  assert.equal(recordedMetric(null, null, 'cost', true), null);
  for (const value of [null, undefined, NaN, Infinity, -1, '0']) assert.throws(() => recordedMetric(value, null, 'cost'), /invalid/);
});

test('two archive batches remain visible as separate configurations', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'leaderboard-batches-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const sources = [];
  for (const [release, model, batchLabel] of [
    ['old-release', 'old-model', 'Earlier batch'],
    ['new-release', 'new-model', 'Later batch'],
  ]) {
    const archive = path.join(root, 'archive', release);
    const manifests = path.join(root, 'manifests', release);
    const m = { ...manifest, release, model, trial_name: `${model}-trial`, source_job: `${model}-job` };
    const trial = path.join(archive, ...manifestPathParts(m));
    const { result, config, trajectory } = fixture(m);
    if (model === 'new-model') {
      result.agent_result.n_input_tokens = 1_000_000;
      result.agent_result.n_cache_tokens = 500_000;
      result.agent_result.n_output_tokens = 100_000;
    }
    await mkdir(trial, { recursive: true });
    await writeFile(path.join(trial, 'result.json'), JSON.stringify(result));
    await writeFile(path.join(trial, 'config.json'), JSON.stringify(config));
    await mkdir(path.join(trial, 'agent'));
    await writeFile(path.join(trial, 'agent/trajectory.json'), JSON.stringify(trajectory));
    const manifestFile = path.join(manifests, ...manifestPathParts(m).slice(0, -1), `${m.trial_name}.json`);
    await mkdir(path.dirname(manifestFile), { recursive: true });
    await writeFile(manifestFile, JSON.stringify(m));
    sources.push({ release, archiveDirectory: archive, manifestDirectory: manifests, batchLabel,
      ...(model === 'new-model' ? { tokenPricing: { 'new-model': {
        uncachedInputUsdPerMillion: 0.3,
        cachedInputUsdPerMillion: 0.006,
        outputUsdPerMillion: 1.2,
      } } } : {}) });
  }
  const sourceFile = path.join(root, 'source.json'), output = path.join(root, 'data.json');
  await writeFile(sourceFile, JSON.stringify({ release: 'combined', expectedAttempts: 1, sources }));
  const run = spawnSync(process.execPath, [new URL('./generate-leaderboard-data.mjs', import.meta.url).pathname, '--source', sourceFile, '--output', output], { encoding: 'utf8' });
  assert.equal(run.status, 0, run.stderr);
  const data = JSON.parse(await readFile(output, 'utf8'));
  assert.equal(data.release.configurationCount, 2);
  assert.equal(data.release.validTrials, 2);
  assert.deepEqual(data.configurations.map(c => c.batchLabel).sort(), ['Earlier batch', 'Later batch']);
  const repriced = data.configurations.find(c => c.model === 'new-model');
  assert.equal(repriced.costBasis, 'official-list-estimate');
  assert.equal(repriced.metrics.averageCostUsd, 0.273);
});

test('moved archive, independent manifest location and partial statistics work end to end', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'leaderboard-fixture-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const archive = path.join(root, 'archive', 'v0-17task'), manifests = path.join(root, 'manifests', 'old-date');
  const all = [];
  for (const [task, rewards] of [['task-a', [1, 0, 1, 1]], ['task-b', [1, 0, 0]]]) {
    for (const [index, reward] of rewards.entries()) {
      const m = { ...manifest, task, trial_name: task + '-' + index, reward, source_job: 'single-job', started_at: `2026-09-08T0${index}:00:00Z`, finished_at: `2026-09-08T0${index}:01:00Z` };
      const parts = manifestPathParts(m), trial = path.join(archive, ...parts), mf = path.join(manifests, ...parts.slice(0, -1), parts.at(-1) + '.json');
      await mkdir(trial, { recursive: true }); await mkdir(path.join(trial, 'agent')); await mkdir(path.dirname(mf), { recursive: true });
      const f = fixture(m); await writeFile(mf, JSON.stringify(m));
      await writeFile(path.join(trial, 'result.json'), JSON.stringify(f.result)); await writeFile(path.join(trial, 'config.json'), JSON.stringify(f.config)); await writeFile(path.join(trial, 'agent/trajectory.json'), JSON.stringify(f.trajectory));
      all.push(m);
    }
  }
  const configFile = path.join(root, 'source.json'), output = path.join(root, 'data.json');
  await writeFile(configFile, JSON.stringify({ release: 'v0-17task', archiveDirectory: archive, manifestDirectory: manifests, expectedAttempts: 4, missingRepetitions: [{ configurationId: 'model-a--high--codex--0.153.4', task: 'task-b', slots: [4] }] }));
  const command = () => spawnSync(process.execPath, [new URL('./generate-leaderboard-data.mjs', import.meta.url).pathname, '--source', configFile, '--output', output], { encoding: 'utf8' });
  const run = command(); assert.equal(run.status, 0, run.stderr);
  const data = JSON.parse(await readFile(output, 'utf8')), metrics = data.configurations[0].metrics;
  assert.equal(data.release.id, 'v0-17task'); assert.equal(data.release.validTrials, 7); assert.equal(metrics.passAverage, 57.14);
  assert.equal(metrics.passAverageStd, 47.87); assert.deepEqual(metrics.repetitionTaskCounts, [2, 2, 2, 1]);
  const saved = await readFile(output, 'utf8');
  await mkdir(path.join(archive, 'task-a/model-a/high/codex-0.153.4/unlisted-trial'));
  await assert.rejects(assertArchiveCoverage(archive, all), /1 unlisted/);
  assert.notEqual(command().status, 0); assert.equal(await readFile(output, 'utf8'), saved);
});

test('assertValidOutcome allows continuous float/rubric rewards while keeping binary strict', () => {
  for (const rewardType of ['float', 'rubric']) {
    for (const reward of [0, 0.0, 0.25, 0.667, 1, 1.0]) {
      const m = { ...manifest, reward_type: rewardType, reward };
      const { result, trajectory } = fixture(m);
      assertValidOutcome(m, result, trajectory);
    }
    for (const badReward of [-0.01, 1.01, Number.NaN, Number.POSITIVE_INFINITY, '0.5', null, undefined]) {
      const m = { ...manifest, reward_type: rewardType, reward: badReward };
      const { result, trajectory } = fixture(m);
      assert.throws(() => assertValidOutcome(m, result, trajectory), /continuous reward/);
    }
  }
  const unsupported = { ...manifest, reward_type: 'percentile', reward: 0.5 };
  const f = fixture(unsupported);
  assert.throws(() => assertValidOutcome(unsupported, f.result, f.trajectory), /unsupported reward_type/);
});

test('generate-leaderboard-data computes dual reporting for mixed binary and continuous float suites', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'leaderboard-continuous-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const archive = path.join(root, 'archive', 'mixed'), manifests = path.join(root, 'manifests', 'mixed');
  const specs = [
    { task: 'bin-task', rewardType: 'binary', rewards: [1, 0] },
    { task: 'cont-task', rewardType: 'float', rewards: [1.0, 0.5] },
  ];
  for (const spec of specs) {
    for (const [index, reward] of spec.rewards.entries()) {
      const m = {
        ...manifest,
        task: spec.task,
        trial_name: `${spec.task}-${index}`,
        reward_type: spec.rewardType,
        reward,
        source_job: 'mixed-job',
        started_at: `2026-09-10T0${index}:00:00Z`,
        finished_at: `2026-09-10T0${index}:01:00Z`,
      };
      const parts = manifestPathParts(m);
      const trial = path.join(archive, ...parts);
      const mf = path.join(manifests, ...parts.slice(0, -1), `${parts.at(-1)}.json`);
      await mkdir(trial, { recursive: true });
      await mkdir(path.join(trial, 'agent'));
      await mkdir(path.dirname(mf), { recursive: true });
      const f = fixture(m);
      await writeFile(mf, JSON.stringify(m));
      await writeFile(path.join(trial, 'result.json'), JSON.stringify(f.result));
      await writeFile(path.join(trial, 'config.json'), JSON.stringify(f.config));
      await writeFile(path.join(trial, 'agent/trajectory.json'), JSON.stringify(f.trajectory));
    }
  }
  const configFile = path.join(root, 'source.json');
  const output = path.join(root, 'data.json');
  await writeFile(configFile, JSON.stringify({
    release: 'mixed',
    archiveDirectory: archive,
    manifestDirectory: manifests,
    expectedAttempts: 2,
  }));
  const run = spawnSync(
    process.execPath,
    [new URL('./generate-leaderboard-data.mjs', import.meta.url).pathname, '--source', configFile, '--output', output],
    { encoding: 'utf8' },
  );
  assert.equal(run.status, 0, run.stderr);
  const data = JSON.parse(await readFile(output, 'utf8'));
  const expectedBoot = bootstrapMeanCi95([1, 1.0, 0, 0.5]);

  assert.equal(data.release.hasContinuousTasks, true);
  assert.equal(data.release.binaryTaskCount, 1);
  assert.equal(data.release.continuousTaskCount, 1);
  assert.equal(data.release.scoringSummary.hasContinuousTasks, true);
  assert.equal(data.release.scoringSummary.fullSolveThreshold, 1);

  const metrics = data.configurations[0].metrics;
  assert.equal(metrics.hasContinuousTasks, true);
  assert.equal(metrics.binaryTaskCount, 1);
  assert.equal(metrics.continuousTaskCount, 1);
  assert.equal(metrics.passedTrials, 2);
  assert.equal(metrics.validTrials, 4);
  assert.equal(metrics.passAverage, 50);
  assert.equal(metrics.fullSolveRate, 50);
  assert.equal(metrics.meanScore, 0.625);
  assert.deepEqual(metrics.meanScoreCi95, [expectedBoot.ci95Low, expectedBoot.ci95High]);
  assert.equal(metrics.meanScoreCi95[0] <= metrics.meanScore && metrics.meanScore <= metrics.meanScoreCi95[1], true);

  const contTask = data.configurations[0].tasks.find(item => item.task === 'cont-task');
  const binTask = data.configurations[0].tasks.find(item => item.task === 'bin-task');
  assert.equal(contTask.rewardType, 'float');
  assert.equal(contTask.meanScore, 0.75);
  assert.deepEqual(contTask.scores, [1, 0.5]);
  assert.equal(contTask.passes, 1);
  assert.equal(binTask.rewardType, 'binary');
  assert.equal(binTask.meanScore, 0.5);
  assert.equal(binTask.scores, undefined);
});

test('generate-leaderboard-data marks purely binary suites with hasContinuousTasks=false', async t => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'leaderboard-binary-only-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const archive = path.join(root, 'archive', 'bin'), manifests = path.join(root, 'manifests', 'bin');
  for (const [index, reward] of [1, 0].entries()) {
    const m = {
      ...manifest,
      task: 'bin-only',
      trial_name: `bin-only-${index}`,
      reward,
      source_job: 'bin-job',
      started_at: `2026-09-10T0${index}:00:00Z`,
      finished_at: `2026-09-10T0${index}:01:00Z`,
    };
    const parts = manifestPathParts(m);
    const trial = path.join(archive, ...parts);
    const mf = path.join(manifests, ...parts.slice(0, -1), `${parts.at(-1)}.json`);
    await mkdir(trial, { recursive: true });
    await mkdir(path.join(trial, 'agent'));
    await mkdir(path.dirname(mf), { recursive: true });
    const f = fixture(m);
    await writeFile(mf, JSON.stringify(m));
    await writeFile(path.join(trial, 'result.json'), JSON.stringify(f.result));
    await writeFile(path.join(trial, 'config.json'), JSON.stringify(f.config));
    await writeFile(path.join(trial, 'agent/trajectory.json'), JSON.stringify(f.trajectory));
  }
  const configFile = path.join(root, 'source.json');
  const output = path.join(root, 'data.json');
  await writeFile(configFile, JSON.stringify({
    release: 'bin',
    archiveDirectory: archive,
    manifestDirectory: manifests,
    expectedAttempts: 2,
  }));
  const run = spawnSync(
    process.execPath,
    [new URL('./generate-leaderboard-data.mjs', import.meta.url).pathname, '--source', configFile, '--output', output],
    { encoding: 'utf8' },
  );
  assert.equal(run.status, 0, run.stderr);
  const data = JSON.parse(await readFile(output, 'utf8'));
  assert.equal(data.release.hasContinuousTasks, false);
  assert.equal(data.release.binaryTaskCount, 1);
  assert.equal(data.release.continuousTaskCount, 0);
  const metrics = data.configurations[0].metrics;
  assert.equal(metrics.hasContinuousTasks, false);
  assert.equal(metrics.meanScore, 0.5);
  assert.equal(metrics.fullSolveRate, 50);
  assert.equal(metrics.passAverage, 50);
});
