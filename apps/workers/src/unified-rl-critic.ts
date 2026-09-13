import { createHash } from 'node:crypto';

export const UNIFIED_RL_POLICY_CONTRACT_VERSION = 'unified-rl-entry-policy-v1';
export const UNIFIED_RL_ACTION_CONTRACT_VERSION = 'target-position-5-v1';
export const UNIFIED_RL_REWARD_CONTRACT_VERSION = 'net-return-dd-turnover-v1';
export const UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION =
  'unified-demo-fast-profit-target-and-explicit-weight-v3';
export const UNIFIED_RL_TEMPORAL_SPLIT_CONTRACT_VERSION =
  'chronological-source-window-purged-locked-holdout-v2';
export const UNIFIED_RL_EVIDENCE_SCHEMA_VERSION = 'unified-rl-policy-evidence-v1';

const ACTION_NAMES = [
  'hold',
  'target_long',
  'target_short',
  'target_flat',
  'reduce_half'
] as const;

export type UnifiedRlAction = typeof ACTION_NAMES[number];
export type UnifiedRlActionProbabilities = Record<UnifiedRlAction, number>;
export type UnifiedThreeClassProbabilities = {
  buy: number;
  flat: number;
  sell: number;
};

export type UnifiedRlShadowFeedback = {
  samples: number;
  wins: number;
  losses: number;
  meanPolicyReward: number;
  cumulativePolicyReward: number;
  meanAdvantage: number;
  positiveAdvantageRate: number;
  maxDrawdown: number;
  latestAvailableAt: string | null;
  stage: 'shadow' | 'bootstrap_blend' | 'progressive_blend';
};

type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type UnifiedRlPolicy = {
  policyVersion?: unknown;
  algorithm?: unknown;
  status?: unknown;
  trainingConfig?: unknown;
};
type UnifiedRlPrediction = {
  policy_version?: unknown;
  algorithm?: unknown;
  action?: unknown;
  action_name?: unknown;
  confidence?: unknown;
  probabilities?: unknown;
  status?: unknown;
};

export type UnifiedRlPolicyEvidence = {
  schemaVersion: typeof UNIFIED_RL_EVIDENCE_SCHEMA_VERSION;
  policyVersion: string | null;
  algorithm: string | null;
  status: string;
  stateVersion: string;
  featureSetVersion: string;
  featureCount: number;
  featureSetHash: string;
  actionContractVersion: typeof UNIFIED_RL_ACTION_CONTRACT_VERSION;
  actionIndex: number | null;
  action: UnifiedRlAction | null;
  confidence: number;
  probabilities: UnifiedRlActionProbabilities;
  compatibility: 'compatible' | 'mismatch' | 'unavailable' | 'error';
  contractMatched: boolean;
  qualityGatePassed: boolean;
  influenceStage: 'shadow' | 'bootstrap_blend' | 'progressive_blend';
  requestedWeight: number;
  effectiveWeight: number;
  maximumWeight: number;
  demoOnly: true;
  advisoryOnly: true;
  executionAuthority: false;
  alignment: 'agree' | 'conflict' | 'neutral' | 'unavailable';
  baselineProbabilities: UnifiedThreeClassProbabilities;
  blendedProbabilities: UnifiedThreeClassProbabilities;
  shadowFeedback: UnifiedRlShadowFeedback;
  reasons: string[];
};

export type UnifiedRlCriticInput = {
  symbol: string;
  stateVersion: string;
  featureNames: string[];
  features: number[];
  baseDirection: 'buy' | 'sell';
  baselineProbabilities: UnifiedThreeClassProbabilities;
  demoCandidate: boolean;
  transactionCost: number;
  labelContractVersion: string;
  costModelVersion: string;
};

export const UNIFIED_SHARED_ADVISORY_BUDGET_CONTRACT_VERSION =
  'unified-external-expert-plus-rl-budget-v1' as const;

export type UnifiedSharedAdvisoryBudget = {
  contractVersion: typeof UNIFIED_SHARED_ADVISORY_BUDGET_CONTRACT_VERSION;
  maximumCombinedAdvisoryWeight: number;
  externalNominalWeight: number;
  externalEffectiveContribution: number;
  rlRequestedWeight: number;
  rlUncappedEffectiveWeight: number;
  rlMaximumSequentialWeight: number;
  rlEffectiveContribution: number;
  combinedAdvisoryWeight: number;
  coordinatorBaselineResidual: number;
  coordinatorBaselineMinimum: number;
  capped: boolean;
};

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const rlBase = (): string =>
  (process.env.RL_LAB_URL ?? 'http://localhost:5005').replace(/\/$/, '');
const secret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const clip = (value: number, minimum = 0, maximum = 1): number =>
  Math.max(minimum, Math.min(maximum, finite(value)));
const bounded = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, finite(value, minimum)));

type FeedbackLookup = {
  feedback: UnifiedRlShadowFeedback;
  available: boolean;
  failed: boolean;
};

const feedbackCache = new Map<string, {
  expiresAt: number;
  value: FeedbackLookup;
}>();

const emptyShadowFeedback = (): UnifiedRlShadowFeedback => ({
  samples: 0,
  wins: 0,
  losses: 0,
  meanPolicyReward: 0,
  cumulativePolicyReward: 0,
  meanAdvantage: 0,
  positiveAdvantageRate: 0,
  maxDrawdown: 0,
  latestAvailableAt: null,
  stage: 'shadow'
});

export function clearUnifiedRlFeedbackCacheForTests(): void {
  feedbackCache.clear();
}

function normalizeThreeClass(
  value: UnifiedThreeClassProbabilities
): UnifiedThreeClassProbabilities {
  const buy = Math.max(0, finite(value.buy));
  const flat = Math.max(0, finite(value.flat));
  const sell = Math.max(0, finite(value.sell));
  const total = buy + flat + sell;
  return total > Number.EPSILON
    ? { buy: buy / total, flat: flat / total, sell: sell / total }
    : { buy: 0, flat: 1, sell: 0 };
}

export function unifiedRlFeatureSetHash(featureNames: readonly string[]): string {
  return createHash('sha256').update(JSON.stringify(featureNames)).digest('hex');
}

const emptyProbabilities = (): UnifiedRlActionProbabilities => ({
  hold: 1,
  target_long: 0,
  target_short: 0,
  target_flat: 0,
  reduce_half: 0
});

function emptyEvidence(
  input: UnifiedRlCriticInput,
  overrides: Partial<UnifiedRlPolicyEvidence> = {}
): UnifiedRlPolicyEvidence {
  const baselineProbabilities = normalizeThreeClass(input.baselineProbabilities);
  return {
    schemaVersion: UNIFIED_RL_EVIDENCE_SCHEMA_VERSION,
    policyVersion: null,
    algorithm: null,
    status: 'unavailable',
    stateVersion: input.stateVersion,
    featureSetVersion: input.stateVersion,
    featureCount: input.featureNames.length,
    featureSetHash: unifiedRlFeatureSetHash(input.featureNames),
    actionContractVersion: UNIFIED_RL_ACTION_CONTRACT_VERSION,
    actionIndex: null,
    action: null,
    confidence: 0,
    probabilities: emptyProbabilities(),
    compatibility: 'unavailable',
    contractMatched: false,
    qualityGatePassed: false,
    influenceStage: 'shadow',
    requestedWeight: 0,
    effectiveWeight: 0,
    maximumWeight: 0.15,
    demoOnly: true,
    advisoryOnly: true,
    executionAuthority: false,
    alignment: 'unavailable',
    baselineProbabilities,
    blendedProbabilities: baselineProbabilities,
    shadowFeedback: emptyShadowFeedback(),
    reasons: ['RL_POLICY_UNAVAILABLE'],
    ...overrides
  };
}

export function blendUnifiedRlProbabilities(
  baseline: UnifiedThreeClassProbabilities,
  policy: UnifiedRlActionProbabilities,
  requestedWeight: number,
  maximumWeight = .15
): UnifiedThreeClassProbabilities {
  const base = normalizeThreeClass(baseline);
  const cap = clip(maximumWeight, 0, .15);
  const weight = clip(requestedWeight, 0, cap);
  const rl = normalizeThreeClass({
    buy: policy.target_long,
    sell: policy.target_short,
    flat: policy.hold + policy.target_flat + policy.reduce_half
  });
  return normalizeThreeClass({
    buy: ((1 - weight) * base.buy) + (weight * rl.buy),
    flat: ((1 - weight) * base.flat) + (weight * rl.flat),
    sell: ((1 - weight) * base.sell) + (weight * rl.sell)
  });
}

/**
 * Bound the *combined* sequential mixture, not each advisor independently.
 * For external weight E followed by RL weight R, the original coordinator
 * residual is (1-E)(1-R), so total advisory influence is E+R-ER.
 */
export function unifiedSharedAdvisoryBudget(
  externalWeight: number,
  rlRequestedWeight: number,
  maximumCombinedWeight = .15
): UnifiedSharedAdvisoryBudget {
  const maximum = clip(maximumCombinedWeight, 0, .15);
  const external = clip(externalWeight, 0, maximum);
  const requested = clip(rlRequestedWeight, 0, .15);
  const rlMaximumSequentialWeight = external >= 1
    ? 0
    : clip((maximum - external) / (1 - external), 0, .15);
  const rl = Math.min(requested, rlMaximumSequentialWeight);
  const externalContribution = (1 - rl) * external;
  const combined = rl + externalContribution;
  const baseline = (1 - external) * (1 - rl);
  return {
    contractVersion: UNIFIED_SHARED_ADVISORY_BUDGET_CONTRACT_VERSION,
    maximumCombinedAdvisoryWeight: maximum,
    externalNominalWeight: external,
    externalEffectiveContribution: externalContribution,
    rlRequestedWeight: requested,
    rlUncappedEffectiveWeight: requested,
    rlMaximumSequentialWeight,
    rlEffectiveContribution: rl,
    combinedAdvisoryWeight: combined,
    coordinatorBaselineResidual: baseline,
    coordinatorBaselineMinimum: 1 - maximum,
    capped: rl + Number.EPSILON < requested
  };
}

export function capUnifiedRlEvidenceToSharedAdvisoryBudget(
  evidence: UnifiedRlPolicyEvidence,
  externalWeight: number,
  maximumCombinedWeight = .15
): { evidence: UnifiedRlPolicyEvidence; budget: UnifiedSharedAdvisoryBudget } {
  const budget = unifiedSharedAdvisoryBudget(
    externalWeight,
    evidence.effectiveWeight,
    maximumCombinedWeight
  );
  const effectiveWeight = budget.rlEffectiveContribution;
  const blendedProbabilities = blendUnifiedRlProbabilities(
    evidence.baselineProbabilities,
    evidence.probabilities,
    effectiveWeight,
    effectiveWeight
  );
  return {
    evidence: {
      ...evidence,
      effectiveWeight,
      blendedProbabilities,
      reasons: [...new Set([
        ...evidence.reasons,
        ...(budget.capped
          ? ['RL_WEIGHT_REDUCED_BY_SHARED_EXPERT_RL_BUDGET']
          : []),
        'SHARED_EXPERT_RL_ADVISORY_BUDGET_ENFORCED'
      ])]
    },
    budget: {
      ...budget,
      rlRequestedWeight: evidence.requestedWeight,
      rlUncappedEffectiveWeight: evidence.effectiveWeight
    }
  };
}

function configuredBlendWeight(
  input: UnifiedRlCriticInput,
  lookup: FeedbackLookup
): {
  requestedWeight: number;
  maximumWeight: number;
  influenceStage: UnifiedRlPolicyEvidence['influenceStage'];
  shadowFeedback: UnifiedRlShadowFeedback;
  reasons: string[];
} {
  const maximumWeight = clip(
    Number.parseFloat(process.env.UNIFIED_RL_CRITIC_MAX_WEIGHT ?? '.15'),
    0,
    .15
  );
  const shadow = { ...lookup.feedback, stage: 'shadow' as const };
  const zero = (reasons: string[]) => ({
    requestedWeight: 0,
    maximumWeight,
    influenceStage: 'shadow' as const,
    shadowFeedback: shadow,
    reasons
  });
  if (!input.demoCandidate) return zero(['RL_POLICY_NON_DEMO_SHADOW_ONLY']);
  if ((process.env.TRADING_MODE ?? 'demo').toLowerCase() !== 'demo'
    || (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() === 'true') {
    return zero(['RL_POLICY_BLEND_REQUIRES_DEMO_MODE']);
  }
  if ((process.env.UNIFIED_RL_CRITIC_BLEND_ENABLED ?? 'true').toLowerCase() !== 'true') {
    return zero(['RL_POLICY_BLEND_DISABLED']);
  }
  if (lookup.failed) return zero(['RL_SHADOW_FEEDBACK_LOOKUP_FAILED']);
  if (!lookup.available) return zero(['RL_SHADOW_FEEDBACK_UNAVAILABLE']);

  const numberSetting = (
    name: string,
    fallback: number,
    minimum: number,
    maximum: number
  ): number => bounded(
    finite(Number.parseFloat(process.env[name] ?? ''), fallback),
    minimum,
    maximum
  );
  const bootstrapSamples = Math.trunc(numberSetting(
    'UNIFIED_RL_FEEDBACK_BOOTSTRAP_SAMPLES', 30, 10, 1_000
  ));
  const progressiveSamples = Math.max(bootstrapSamples, Math.trunc(numberSetting(
    'UNIFIED_RL_FEEDBACK_PROGRESSIVE_SAMPLES', 75, 10, 1_000
  )));
  const maximumSamples = Math.max(progressiveSamples, Math.trunc(numberSetting(
    'UNIFIED_RL_FEEDBACK_MAX_WEIGHT_SAMPLES', 150, 10, 1_000
  )));
  const bootstrapRate = numberSetting(
    'UNIFIED_RL_FEEDBACK_BOOTSTRAP_MIN_POSITIVE_ADVANTAGE_RATE', .50, 0, 1
  );
  const progressiveRate = Math.max(bootstrapRate, numberSetting(
    'UNIFIED_RL_FEEDBACK_PROGRESSIVE_MIN_POSITIVE_ADVANTAGE_RATE', .52, 0, 1
  ));
  const maximumRate = Math.max(progressiveRate, numberSetting(
    'UNIFIED_RL_FEEDBACK_MAX_WEIGHT_MIN_POSITIVE_ADVANTAGE_RATE', .55, 0, 1
  ));
  const bootstrapDrawdown = numberSetting(
    'UNIFIED_RL_FEEDBACK_BOOTSTRAP_MAX_DRAWDOWN', .10, 0, 1
  );
  const progressiveDrawdown = Math.min(bootstrapDrawdown, numberSetting(
    'UNIFIED_RL_FEEDBACK_PROGRESSIVE_MAX_DRAWDOWN', .08, 0, 1
  ));
  const maximumDrawdown = Math.min(progressiveDrawdown, numberSetting(
    'UNIFIED_RL_FEEDBACK_MAX_WEIGHT_MAX_DRAWDOWN', .06, 0, 1
  ));
  const feedback = lookup.feedback;
  if (feedback.samples < bootstrapSamples) {
    return zero(['RL_SHADOW_FEEDBACK_INSUFFICIENT_MATURE_SAMPLES']);
  }
  if (!(feedback.meanPolicyReward > 0)) {
    return zero(['RL_SHADOW_FEEDBACK_MEAN_POLICY_REWARD_NOT_POSITIVE']);
  }
  if (feedback.meanAdvantage < 0) {
    return zero(['RL_SHADOW_FEEDBACK_MEAN_ADVANTAGE_NEGATIVE']);
  }
  if (feedback.positiveAdvantageRate < bootstrapRate) {
    return zero(['RL_SHADOW_FEEDBACK_POSITIVE_ADVANTAGE_RATE_BELOW_BOOTSTRAP']);
  }
  if (feedback.maxDrawdown > bootstrapDrawdown) {
    return zero(['RL_SHADOW_FEEDBACK_DRAWDOWN_ABOVE_BOOTSTRAP_LIMIT']);
  }

  const maximumPassed = feedback.samples >= maximumSamples
    && feedback.positiveAdvantageRate >= maximumRate
    && feedback.maxDrawdown <= maximumDrawdown;
  const progressivePassed = feedback.samples >= progressiveSamples
    && feedback.positiveAdvantageRate >= progressiveRate
    && feedback.maxDrawdown <= progressiveDrawdown;
  const targetWeight = maximumPassed ? maximumWeight : progressivePassed ? .10 : .05;
  const requestedWeight = clip(targetWeight, 0, maximumWeight);
  const influenceStage = requestedWeight <= 0
    ? 'shadow' as const
    : requestedWeight > .05
    ? 'progressive_blend' as const
    : 'bootstrap_blend' as const;
  const reasons = [maximumPassed
    ? 'RL_SHADOW_FEEDBACK_MAX_WEIGHT_THRESHOLD_PASSED'
    : progressivePassed
      ? 'RL_SHADOW_FEEDBACK_PROGRESSIVE_THRESHOLD_PASSED'
      : 'RL_SHADOW_FEEDBACK_BOOTSTRAP_THRESHOLD_PASSED'];
  if (feedback.samples >= maximumSamples && !maximumPassed) {
    reasons.push('RL_SHADOW_FEEDBACK_MAX_WEIGHT_THRESHOLD_NOT_MET_STEP_DOWN');
  }
  if (feedback.samples >= progressiveSamples && !progressivePassed) {
    reasons.push('RL_SHADOW_FEEDBACK_PROGRESSIVE_THRESHOLD_NOT_MET_STEP_DOWN');
  }
  return {
    requestedWeight,
    maximumWeight,
    influenceStage,
    shadowFeedback: { ...feedback, stage: influenceStage },
    reasons
  };
}

async function parseJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | null;
  if (!response.ok || payload === null) throw new Error(`HTTP_${response.status}`);
  return payload;
}

export function unifiedRlPolicyLookupQuery(
  input: Pick<UnifiedRlCriticInput,
    | 'symbol'
    | 'stateVersion'
    | 'featureNames'
    | 'labelContractVersion'
    | 'costModelVersion'>
): URLSearchParams {
  return new URLSearchParams({
    allowEvaluated: 'true',
    allowRejectedExploration: 'true',
    symbol: input.symbol.trim().toUpperCase(),
    timeframe: 'M1',
    stateVersion: input.stateVersion,
    featureCount: String(input.featureNames.length),
    featureSetHash: unifiedRlFeatureSetHash(input.featureNames),
    labelContractVersion: input.labelContractVersion,
    costModelVersion: input.costModelVersion,
    policyContractVersion: UNIFIED_RL_POLICY_CONTRACT_VERSION,
    actionContractVersion: UNIFIED_RL_ACTION_CONTRACT_VERSION,
    rewardContractVersion: UNIFIED_RL_REWARD_CONTRACT_VERSION,
    demoRewardDetailContractVersion:
      UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
    temporalSplitContractVersion:
      UNIFIED_RL_TEMPORAL_SPLIT_CONTRACT_VERSION
  });
}

async function latestPolicy(input: UnifiedRlCriticInput): Promise<UnifiedRlPolicy | null> {
  const query = unifiedRlPolicyLookupQuery(input);
  const response = await fetch(`${apiBase()}/v1/models/rl/latest?${query.toString()}`, {
    headers: { 'x-internal-secret': secret() },
    signal: AbortSignal.timeout(10_000)
  });
  const envelope = await parseJson<ApiEnvelope<UnifiedRlPolicy | null>>(response);
  if (!envelope.success || envelope.data === undefined) {
    throw new Error(envelope.error ?? 'RL_POLICY_RESPONSE_INVALID');
  }
  return envelope.data;
}

async function latestShadowFeedback(
  policyVersion: string,
  symbol: string
): Promise<FeedbackLookup> {
  const normalizedSymbol = symbol.toUpperCase();
  const key = `${policyVersion}\u001f${normalizedSymbol}`;
  const now = Date.now();
  const cached = feedbackCache.get(key);
  if (cached && cached.expiresAt > now) return cached.value;
  const ttlSeconds = Math.max(
    10,
    Math.min(
      300,
      Math.trunc(finite(Number.parseFloat(
        process.env.UNIFIED_RL_FEEDBACK_CACHE_SECONDS ?? '60'
      ), 60))
    )
  );
  const limit = Math.max(
    30,
    Math.min(
      1_000,
      Math.trunc(finite(Number.parseFloat(
        process.env.UNIFIED_RL_FEEDBACK_WINDOW_LIMIT ?? '1000'
      ), 1_000))
    )
  );
  let value: FeedbackLookup;
  try {
    const query = new URLSearchParams({
      policyVersion,
      symbol: normalizedSymbol,
      limit: String(limit)
    });
    const response = await fetch(
      `${apiBase()}/v1/models/rl/shadow-feedback?${query.toString()}`,
      {
        headers: { 'x-internal-secret': secret() },
        signal: AbortSignal.timeout(10_000)
      }
    );
    const envelope = await parseJson<ApiEnvelope<Record<string, unknown>>>(response);
    if (!envelope.success || !envelope.data) throw new Error('RL_FEEDBACK_RESPONSE_INVALID');
    const data = envelope.data;
    const samples = Math.trunc(finite(data.samples, Number.NaN));
    const wins = Math.trunc(finite(data.wins, Number.NaN));
    const losses = Math.trunc(finite(data.losses, Number.NaN));
    const meanPolicyReward = finite(data.meanPolicyReward, Number.NaN);
    const cumulativePolicyReward = finite(data.cumulativePolicyReward, Number.NaN);
    const meanAdvantage = finite(data.meanAdvantage, Number.NaN);
    const positiveAdvantageRate = finite(data.positiveAdvantageRate, Number.NaN);
    const maxDrawdown = Math.abs(finite(data.maxDrawdown, Number.NaN));
    const latestAvailableAt = data.latestAvailableAt === null
      ? null
      : typeof data.latestAvailableAt === 'string'
        && Number.isFinite(Date.parse(data.latestAvailableAt))
        ? new Date(data.latestAvailableAt).toISOString()
        : null;
    const valid = String(data.policyVersion ?? '') === policyVersion
      && String(data.symbol ?? '').toUpperCase() === normalizedSymbol
      && Number.isInteger(samples)
      && samples >= 0
      && samples <= limit
      && Number.isInteger(wins)
      && wins >= 0
      && Number.isInteger(losses)
      && losses >= 0
      && wins + losses <= samples
      && Number.isFinite(meanPolicyReward)
      && Number.isFinite(cumulativePolicyReward)
      && Number.isFinite(meanAdvantage)
      && Number.isFinite(positiveAdvantageRate)
      && positiveAdvantageRate >= 0
      && positiveAdvantageRate <= 1
      && Number.isFinite(maxDrawdown)
      && maxDrawdown >= 0
      && maxDrawdown <= 1
      && (samples === 0 || latestAvailableAt !== null);
    value = valid
      ? {
          available: true,
          failed: false,
          feedback: {
            samples,
            wins,
            losses,
            meanPolicyReward,
            cumulativePolicyReward,
            meanAdvantage,
            positiveAdvantageRate,
            maxDrawdown,
            latestAvailableAt,
            // The Worker derives stage from current safety thresholds below;
            // the endpoint stage is telemetry, never execution authority.
            stage: 'shadow'
          }
        }
      : { available: false, failed: true, feedback: emptyShadowFeedback() };
  } catch {
    value = { available: false, failed: true, feedback: emptyShadowFeedback() };
  }
  feedbackCache.set(key, { expiresAt: now + (ttlSeconds * 1_000), value });
  return value;
}

function contractMismatchReasons(
  policy: UnifiedRlPolicy,
  input: UnifiedRlCriticInput
): string[] {
  const config = record(policy.trainingConfig);
  const expectedHash = unifiedRlFeatureSetHash(input.featureNames);
  const policyFeatureNames = Array.isArray(config.featureNames)
    ? config.featureNames.filter((value): value is string => typeof value === 'string')
    : [];
  const reasons: string[] = [];
  if (String(config.policyContractVersion ?? '') !== UNIFIED_RL_POLICY_CONTRACT_VERSION) {
    reasons.push('RL_POLICY_CONTRACT_VERSION_MISMATCH');
  }
  if (String(config.stateVersion ?? '') !== input.stateVersion) {
    reasons.push('RL_POLICY_STATE_VERSION_MISMATCH');
  }
  if (String(config.labelContractVersion ?? '') !== input.labelContractVersion) {
    reasons.push('RL_POLICY_LABEL_CONTRACT_MISMATCH');
  }
  if (String(config.costModelVersion ?? '') !== input.costModelVersion) {
    reasons.push('RL_POLICY_COST_MODEL_MISMATCH');
  }
  if (String(config.actionContractVersion ?? '') !== UNIFIED_RL_ACTION_CONTRACT_VERSION) {
    reasons.push('RL_POLICY_ACTION_CONTRACT_MISMATCH');
  }
  if (String(config.rewardContractVersion ?? '') !== UNIFIED_RL_REWARD_CONTRACT_VERSION) {
    reasons.push('RL_POLICY_REWARD_CONTRACT_MISMATCH');
  }
  if (
    String(config.demoRewardDetailContractVersion ?? '')
    !== UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION
  ) {
    reasons.push('RL_POLICY_DEMO_EXIT_REWARD_CONTRACT_MISMATCH');
  }
  if (
    String(config.temporalSplitContractVersion ?? '')
    !== UNIFIED_RL_TEMPORAL_SPLIT_CONTRACT_VERSION
  ) {
    reasons.push('RL_POLICY_LOCKED_HOLDOUT_CONTRACT_MISMATCH');
  }
  if (String(config.featureSetHash ?? '') !== expectedHash) {
    reasons.push('RL_POLICY_FEATURE_HASH_MISMATCH');
  }
  if (Number(config.featureCount) !== input.featureNames.length) {
    reasons.push('RL_POLICY_FEATURE_COUNT_MISMATCH');
  }
  if (policyFeatureNames.join('\u001f') !== input.featureNames.join('\u001f')) {
    reasons.push('RL_POLICY_FEATURE_NAMES_MISMATCH');
  }
  if (String(config.symbol ?? '').toUpperCase() !== input.symbol.toUpperCase()) {
    reasons.push('RL_POLICY_SYMBOL_MISMATCH');
  }
  if (String(config.timeframe ?? '').toUpperCase() !== 'M1') {
    reasons.push('RL_POLICY_TIMEFRAME_MISMATCH');
  }
  return reasons;
}

function normalizedProbabilities(value: unknown): UnifiedRlActionProbabilities | null {
  const raw = record(value);
  const entries = ACTION_NAMES.map((name) => Math.max(0, finite(raw[name], Number.NaN)));
  if (entries.some((item) => !Number.isFinite(item))) return null;
  const total = entries.reduce((sum, item) => sum + item, 0);
  if (!(total > Number.EPSILON)) return null;
  return Object.fromEntries(
    ACTION_NAMES.map((name, index) => [name, entries[index] / total])
  ) as UnifiedRlActionProbabilities;
}

function actionAlignment(
  action: UnifiedRlAction,
  baseDirection: 'buy' | 'sell'
): UnifiedRlPolicyEvidence['alignment'] {
  if (action === 'target_long') return baseDirection === 'buy' ? 'agree' : 'conflict';
  if (action === 'target_short') return baseDirection === 'sell' ? 'agree' : 'conflict';
  return 'neutral';
}

async function predictPolicy(
  policyVersion: string,
  rejected: boolean,
  input: UnifiedRlCriticInput
): Promise<UnifiedRlPrediction> {
  const response = await fetch(`${rlBase()}/predict`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      policy_version: policyVersion,
      exploration: rejected,
      features: input.features,
      // Unified Hybrid v1 is an entry critic. Position management remains in
      // the existing audited exit policy, so the critic always observes a
      // flat, pre-entry portfolio and cannot close or reverse a broker trade.
      position: 0,
      unrealized_return: 0,
      equity_return: 0,
      drawdown: 0,
      episode_progress: 0,
      friction: Math.max(0, finite(input.transactionCost)),
      position_size: 1
    }),
    signal: AbortSignal.timeout(10_000)
  });
  return parseJson<UnifiedRlPrediction>(response);
}

/**
 * Research-only RL policy output for the single Unified decision journal.
 *
 * The adapter deliberately has no signal, order, close, or risk-authorization
 * dependency. A compatible policy that passed its historical quality gate is
 * still shadow-only until exact-policy, exact-symbol mature close feedback
 * earns 5%, then 10%, and at most 15%. Deteriorating reward, advantage, or
 * drawdown steps that weight down again. A missing, stale, rejected, or
 * incompatible policy stays at zero and never creates a second trader.
 */
export async function evaluateUnifiedRlCritic(
  input: UnifiedRlCriticInput
): Promise<UnifiedRlPolicyEvidence> {
  if (
    input.featureNames.length === 0
    || input.features.length !== input.featureNames.length
    || input.features.some((value) => !Number.isFinite(value))
  ) {
    return emptyEvidence(input, {
      compatibility: 'error',
      reasons: ['RL_CRITIC_INPUT_CONTRACT_INVALID']
    });
  }
  let policy: UnifiedRlPolicy | null;
  try {
    policy = await latestPolicy(input);
  } catch {
    return emptyEvidence(input, {
      compatibility: 'error',
      reasons: ['RL_POLICY_LOOKUP_FAILED']
    });
  }
  if (!policy) return emptyEvidence(input);

  const policyVersion = String(policy.policyVersion ?? '').trim();
  const algorithm = String(policy.algorithm ?? '').trim().toLowerCase();
  const status = String(policy.status ?? '').trim().toLowerCase();
  const common = {
    policyVersion: policyVersion || null,
    algorithm: algorithm || null,
    status: status || 'unknown'
  } as const;
  if (!policyVersion || !['ppo', 'dqn'].includes(algorithm)) {
    return emptyEvidence(input, {
      ...common,
      compatibility: 'mismatch',
      reasons: ['RL_POLICY_IDENTITY_INVALID']
    });
  }
  const mismatch = contractMismatchReasons(policy, input);
  if (mismatch.length > 0) {
    return emptyEvidence(input, {
      ...common,
      compatibility: 'mismatch',
      reasons: mismatch
    });
  }

  const qualityGatePassed = status === 'evaluated' || status === 'approved_for_research';
  if (!qualityGatePassed && status !== 'rejected') {
    return emptyEvidence(input, {
      ...common,
      compatibility: 'mismatch',
      contractMatched: true,
      reasons: ['RL_POLICY_STATUS_NOT_EVALUATED']
    });
  }
  let prediction: UnifiedRlPrediction;
  try {
    prediction = await predictPolicy(policyVersion, status === 'rejected', input);
  } catch {
    return emptyEvidence(input, {
      ...common,
      compatibility: 'error',
      contractMatched: true,
      qualityGatePassed,
      reasons: ['RL_POLICY_PREDICTION_FAILED']
    });
  }
  const actionIndex = Math.trunc(finite(prediction.action, Number.NaN));
  const action = typeof prediction.action_name === 'string'
    && ACTION_NAMES.includes(prediction.action_name as UnifiedRlAction)
    ? prediction.action_name as UnifiedRlAction
    : null;
  const probabilities = normalizedProbabilities(prediction.probabilities);
  if (
    !action
    || !Number.isInteger(actionIndex)
    || ACTION_NAMES[actionIndex] !== action
    || !probabilities
  ) {
    return emptyEvidence(input, {
      ...common,
      compatibility: 'error',
      contractMatched: true,
      qualityGatePassed,
      reasons: ['RL_POLICY_OUTPUT_CONTRACT_INVALID']
    });
  }
  const feedbackLookup = qualityGatePassed
    ? await latestShadowFeedback(policyVersion, input.symbol)
    : { available: false, failed: false, feedback: emptyShadowFeedback() };
  const blend = qualityGatePassed
    ? configuredBlendWeight(input, feedbackLookup)
    : {
        requestedWeight: 0,
        maximumWeight: .15,
        influenceStage: 'shadow' as const,
        shadowFeedback: emptyShadowFeedback(),
        reasons: ['RL_POLICY_REJECTED_SHADOW_ONLY']
      };
  const blendedProbabilities = blendUnifiedRlProbabilities(
    input.baselineProbabilities,
    probabilities,
    blend.requestedWeight,
    blend.maximumWeight
  );
  return {
    ...emptyEvidence(input),
    ...common,
    actionIndex,
    action,
    confidence: probabilities[action],
    probabilities,
    compatibility: 'compatible',
    contractMatched: true,
    qualityGatePassed,
    influenceStage: blend.influenceStage,
    requestedWeight: blend.requestedWeight,
    effectiveWeight: blend.requestedWeight,
    maximumWeight: blend.maximumWeight,
    alignment: actionAlignment(action, input.baseDirection),
    blendedProbabilities,
    shadowFeedback: blend.shadowFeedback,
    reasons: [
      ...blend.reasons,
      'RL_ENTRY_CRITIC_EXIT_OUTCOME_REWARD_CONTRACT_MATCHED'
    ]
  };
}
