import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_PROJECTS_PATH,
  listProjectKeywords,
  loadProjectsRegistry,
  resolveProjectRepository,
} from './project-registry.mjs';

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptsDir, '..', '..');

test('projects registry loads from .github/projects.json and resolves registered projects', () => {
  const registry = loadProjectsRegistry(DEFAULT_PROJECTS_PATH);
  const keywords = listProjectKeywords(registry);
  for (const expected of ['vllm', 'pi', 'nemo-gym']) {
    assert.ok(keywords.includes(expected), `missing ${expected} in .github/projects.json`);
  }
  assert.equal(resolveProjectRepository(['vllm', 'scheduler'], registry), 'vllm-project/vllm');
  assert.equal(resolveProjectRepository(['pi', 'trace'], registry), 'earendil-works/pi');
  assert.equal(resolveProjectRepository(['nemo-gym', 'bridge'], registry), 'NVIDIA-NeMo/Gym');
});

test('unknown or missing project keyword throws loudly instead of returning null', () => {
  const registry = loadProjectsRegistry(DEFAULT_PROJECTS_PATH);
  assert.throws(
    () => resolveProjectRepository(['unregistered-infra', 'bugfix'], registry, 'demo-task'),
    /unknown project keyword "unregistered-infra"/,
  );
  assert.throws(
    () => resolveProjectRepository([], registry, 'demo-task'),
    /must begin with a registered project keyword/,
  );
});

test('every task in tasks/ resolves to a non-null repository in .github/projects.json', () => {
  const registry = loadProjectsRegistry(DEFAULT_PROJECTS_PATH);
  const tasksDir = path.join(repoRoot, 'tasks');
  const entries = readdirSync(tasksDir, { withFileTypes: true }).filter((d) => d.isDirectory());
  assert.ok(entries.length > 0, 'tasks directory must not be empty');
  for (const entry of entries) {
    const tomlPath = path.join(tasksDir, entry.name, 'task.toml');
    const text = readFileSync(tomlPath, 'utf8');
    const match = text.match(/^keywords\s*=\s*(\[[^\]]*\])/m);
    assert.ok(match, `${entry.name}: missing keywords in task.toml`);
    const keywords = JSON.parse(match[1]);
    const repo = resolveProjectRepository(keywords, registry, entry.name);
    assert.ok(typeof repo === 'string' && repo.includes('/'), `${entry.name}: invalid repository ${repo}`);
  }
});

test('generate-task-data.mjs reads from project-registry.mjs instead of hardcoding PROJECT_REPOSITORIES', () => {
  const source = readFileSync(path.join(scriptsDir, 'generate-task-data.mjs'), 'utf8');
  assert.match(source, /project-registry\.mjs/);
  assert.match(source, /resolveProjectRepository\(/);
  assert.doesNotMatch(source, /const PROJECT_REPOSITORIES\s*=/);
});

test('invalid project registry schema is rejected', () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'projects-registry-test-'));
  try {
    const badPath = path.join(dir, 'projects.json');
    writeFileSync(badPath, JSON.stringify({ schema_version: 'wrong', projects: {} }));
    assert.throws(() => loadProjectsRegistry(badPath), /Unsupported projects registry schema/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
