import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_PROJECTS_PATH = path.resolve(scriptsDir, '..', '..', '.github', 'projects.json');

export function loadProjectsRegistry(registryPath = DEFAULT_PROJECTS_PATH) {
  const raw = JSON.parse(readFileSync(registryPath, 'utf8'));
  if (raw?.schema_version !== 'ai_infra_bench_projects.v1') {
    throw new Error(`Unsupported projects registry schema in ${registryPath}: ${raw?.schema_version}`);
  }
  const projects = raw.projects;
  if (!projects || typeof projects !== 'object' || Array.isArray(projects) || !Object.keys(projects).length) {
    throw new Error(`Projects registry ${registryPath} must define a non-empty projects object`);
  }
  for (const [keyword, entry] of Object.entries(projects)) {
    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(keyword)) {
      throw new Error(`Invalid project keyword ${JSON.stringify(keyword)} in ${registryPath}`);
    }
    if (!entry || typeof entry !== 'object' || typeof entry.repository !== 'string' || !/^[^/\s]+\/[^/\s]+$/.test(entry.repository)) {
      throw new Error(`Project ${JSON.stringify(keyword)} must specify a valid owner/repo repository`);
    }
    if (typeof entry.displayName !== 'string' || !entry.displayName.trim()) {
      throw new Error(`Project ${JSON.stringify(keyword)} must specify a non-empty displayName`);
    }
  }
  return projects;
}

export function listProjectKeywords(registry = loadProjectsRegistry()) {
  return Object.keys(registry);
}

export function resolveProjectRepository(keywords, registry = loadProjectsRegistry(), context = '') {
  const prefix = context ? `${context}: ` : '';
  if (!Array.isArray(keywords) || !keywords.length || typeof keywords[0] !== 'string' || !keywords[0].trim()) {
    throw new Error(`${prefix}task keywords must begin with a registered project keyword`);
  }
  const projectKey = keywords[0];
  if (!Object.hasOwn(registry, projectKey)) {
    const known = Object.keys(registry).join(', ');
    throw new Error(
      `${prefix}unknown project keyword ${JSON.stringify(projectKey)}; register it in .github/projects.json (known: ${known})`,
    );
  }
  return registry[projectKey].repository;
}
