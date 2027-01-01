import { projectMetadata } from './project-metadata.ts';

export function formatLabel(value: string | null) {
  if (!value) return 'Unknown';
  const normalized = value.trim().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ');
  if (/^bug\s*fix$/i.test(normalized)) return 'Bug fix';
  const acronyms: Record<string, string> = {
    ai: 'AI', api: 'API', asr: 'ASR', cpu: 'CPU', gpu: 'GPU', kv: 'KV',
    e2e: 'e2e', rpc: 'RPC', http: 'HTTP', sdk: 'SDK', os: 'OS',
  };
  return normalized.split(' ').map((word, index) => {
    const lower = word.toLowerCase();
    return acronyms[lower] ?? (index === 0 ? lower.charAt(0).toUpperCase() + lower.slice(1) : lower);
  }).join(' ');
}

export function formatTaskTitle(slug: string) {
  const spellings: Record<string, string> = {
    api: 'API',
    asr: 'ASR',
    cpu: 'CPU',
    eagle: 'Eagle',
    kv: 'KV',
    m3: 'M3',
    minimax: 'MiniMax',
    nemo: 'NeMo',
    mooncake: 'Mooncake',
    pyav: 'PyAV',
    ray: 'Ray',
    vllm: 'vLLM',
  };

  return slug
    .replace(/^vllm-/, '')
    .split('-')
    .map((part) => spellings[part] ?? part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

export function formatTaskHardware(task: { gpus: number; gpuTypes: string[] }) {
  if (task.gpus === 0) return 'CPU';
  const models = task.gpuTypes.join(' / ') || 'GPU';
  return `${task.gpus} × ${models}`;
}

export function formatScoringMode(rewardType?: string | null) {
  return rewardType === 'float' || rewardType === 'rubric' || rewardType === 'continuous'
    ? 'Continuous [0, 1]'
    : 'Binary 0/1';
}

export function formatProjectName(repository: string | null) {
  if (!repository) return 'Unknown project';

  const normalized = repository.toLowerCase();
  const project = projectMetadata.get(normalized);
  if (project) return project.displayName;
  if (normalized.includes('sglang')) return 'SGLang';
  if (normalized.includes('tensorrt-llm')) return 'TensorRT-LLM';

  return repository.split('/').at(-1) ?? repository;
}
