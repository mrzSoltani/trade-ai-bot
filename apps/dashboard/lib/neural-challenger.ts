export type NeuralIdentity = {
  algorithm?: string | null;
  architecture?: string | null;
  challenger?: string | null;
  stage?: string | null;
};

const tabmAlgorithms = new Set(['tabm', 'neural_tabm', 'neural_tabm_v1']);
const causalTcnAlgorithms = new Set(['temporal_cnn', 'causal_tcn', 'causal_tcn_v1']);
const sequenceArchitectures = new Set(['causal_tcn_v1', 'patchtst_lite_v1']);

export function isNeuralChallenger(value: NeuralIdentity | null | undefined): boolean {
  if (!value) return false;
  const algorithm = String(value.algorithm ?? '').trim().toLowerCase();
  const architecture = String(value.architecture ?? '').trim().toLowerCase();
  return value.challenger === 'neural'
    || tabmAlgorithms.has(algorithm)
    || causalTcnAlgorithms.has(algorithm)
    || architecture === 'neural_tabm_v1'
    || sequenceArchitectures.has(architecture);
}

export function neuralChallengerName(value: NeuralIdentity): string {
  const architecture = String(value.architecture ?? '').trim().toLowerCase();
  if (architecture === 'causal_tcn_v1' || causalTcnAlgorithms.has(String(value.algorithm ?? '').trim().toLowerCase())) return 'Causal TCN sequence classifier';
  if (architecture === 'patchtst_lite_v1') return 'PatchTST-lite sequence classifier';
  if (architecture === 'neural_multi_architecture_shadow_v1') return 'Multi-architecture neural challenger';
  return 'TabM neural classifier';
}

export function recordedEpochCurves(value: unknown): Array<[string, number[]]> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
  return Object.entries(value as Record<string, unknown>)
    .filter((entry): entry is [string, number[]] =>
      Array.isArray(entry[1])
      && entry[1].length > 0
      && entry[1].every((item) => typeof item === 'number' && Number.isFinite(item))
    )
    .slice(0, 8);
}
