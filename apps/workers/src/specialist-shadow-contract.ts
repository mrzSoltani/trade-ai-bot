export const SPECIALIST_SHADOW_CONTRACT_VERSION = 'specialist-shadow-v1' as const;

export type SpecialistAlgorithm =
  | 'diffusion_scenarios'
  | 'cross_asset_gnn'
  | 'candlestick_vision'
  | 'tlob_lit';

export type SpecialistShadowStatus = {
  contractVersion: typeof SPECIALIST_SHADOW_CONTRACT_VERSION;
  algorithm: SpecialistAlgorithm;
  status: 'blocked' | 'ready' | 'predicted' | 'failed';
  stage: 'research_shadow';
  researchOnly: true;
  shadowOnly: true;
  executionAllowed: false;
  effectiveDecisionWeight: 0;
  readiness: {
    ready: boolean;
    blockers: string[];
    evidence?: Record<string, unknown>;
  };
  feedbackContract?: {
    sink: 'ModelPrediction';
    eligibleWhenPredicted: boolean;
    executionAuthority: false;
  };
  [key: string]: unknown;
};

export function specialistStatus(
  algorithm: SpecialistAlgorithm,
  status: SpecialistShadowStatus['status'],
  blockers: string[],
  evidence: Record<string, unknown> = {}
): SpecialistShadowStatus {
  return {
    contractVersion: SPECIALIST_SHADOW_CONTRACT_VERSION,
    algorithm,
    status,
    stage: 'research_shadow',
    researchOnly: true,
    shadowOnly: true,
    executionAllowed: false,
    effectiveDecisionWeight: 0,
    readiness: {
      ready: blockers.length === 0,
      blockers: [...new Set(blockers)],
      evidence
    },
    feedbackContract: {
      sink: 'ModelPrediction',
      eligibleWhenPredicted: algorithm !== 'tlob_lit',
      executionAuthority: false
    }
  };
}

/** Reject a child-process or file payload that tries to widen its authority. */
export function assertSpecialistShadowScope(
  value: unknown,
  expected?: SpecialistAlgorithm
): asserts value is SpecialistShadowStatus {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('SPECIALIST_SHADOW_OUTPUT_INVALID');
  }
  const output = value as Record<string, unknown>;
  if (
    output.contractVersion !== SPECIALIST_SHADOW_CONTRACT_VERSION
    || (expected !== undefined && output.algorithm !== expected)
    || output.stage !== 'research_shadow'
    || output.researchOnly !== true
    || output.shadowOnly !== true
    || output.executionAllowed !== false
    || output.effectiveDecisionWeight !== 0
  ) throw new Error('SPECIALIST_SHADOW_SCOPE_VIOLATION');
}
