import { createHash } from 'node:crypto';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import {
  FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
  NEXT_OPEN_FILL_POLICY
} from './bounded-expert-coordinator';
import {
  OFFLINE_RL_ACTION_CONTRACT_VERSION,
  OFFLINE_RL_MODEL_TYPE,
  OFFLINE_RL_TRANSITION_CONTRACT_VERSION
} from './rl-training';
import { unifiedRlFeatureSetHash } from './unified-rl-critic';
import {
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION
} from './unified-market-training';
import {
  getUnifiedCurrentDecisionState,
  type UnifiedCurrentDecisionState
} from './unified-current-decision-state';

export const OFFLINE_CQL_CURRENT_INFERENCE_CONTRACT_VERSION =
  'offline-cql-exact-current-prequential-shadow-v1' as const;
export const OFFLINE_CQL_ALGORITHM = 'discrete-cql-terminal-v1' as const;
export const OFFLINE_CQL_ARTIFACT_CONTRACT =
  'offline-cql-shadow-artifact-v1' as const;
export const OFFLINE_CQL_COST_MODEL_VERSION =
  'spread_plus_max_25pct_spread_3pct_risk_v1' as const;

type JsonRecord = Record<string, unknown>;

export type OfflineCqlPolicyArtifact = {
  policyVersion: string;
  algorithm: typeof OFFLINE_CQL_ALGORITHM;
  architecture: string;
  status: 'evaluated' | 'rejected';
  createdAt: string;
  artifactPath: string;
  artifactSha256: string;
  symbol: string;
  timeframe: 'M1';
  stateVersion: string;
  featureNames: string[];
  featureCount: number;
  featureSetHash: string;
  datasetLineage: string;
  transitionFingerprint: string;
  transitionContractVersion: typeof OFFLINE_RL_TRANSITION_CONTRACT_VERSION;
  actionContractVersion: typeof OFFLINE_RL_ACTION_CONTRACT_VERSION;
  rewardContractVersion: string;
  qualityGatePassed: boolean;
};

export type OfflineCqlPolicyDiscovery = {
  artifactRoot: string;
  filesScanned: number;
  validPolicies: number;
  invalidArtifacts: number;
  rejectedPoliciesDisabled: number;
  latestBySymbol: Map<string, OfflineCqlPolicyArtifact>;
  reasons: string[];
};

export type OfflineCqlCurrentState = {
  symbol: string;
  timeframe: 'M1';
  timestamp: string;
  horizonMinutes: 5;
  features: number[];
  featureNames: string[];
  stateVersion: string;
  featureSetVersion: string;
  featureSetHash: string;
  labelContractVersion: typeof UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION;
  costModelVersion: typeof OFFLINE_CQL_COST_MODEL_VERSION;
  datasetVersion: string;
  manifestId: string;
  decisionPrice: number;
  riskDistance: number;
  targetDistance: number;
  transactionCost: number;
  minimumRiskReward: number;
  feedbackMaturityAt: string;
};

export type OfflineCqlPrediction = {
  policy_version: string;
  algorithm: typeof OFFLINE_CQL_ALGORITHM;
  action: 0 | 1 | 2;
  action_name: 'hold' | 'target_long' | 'target_short';
  confidence: number;
  probabilities: Record<'hold' | 'target_long' | 'target_short', number>;
  q_values: Record<'hold' | 'target_long' | 'target_short', number>;
  status: 'evaluated' | 'rejected';
  research_only: true;
  shadow_only: true;
  execution_allowed: false;
};

export type OfflineCqlCurrentOutput = {
  symbol: string;
  status: 'predicted' | 'unchanged' | 'blocked' | 'failed';
  reason: string;
  policyVersion?: string;
  policyStatus?: 'evaluated' | 'rejected';
  timestamp?: string;
  prediction?: -1 | 0 | 1;
  confidence?: number;
  predictionRecorded?: boolean;
};

export type OfflineCqlCurrentInferenceResult = {
  contractVersion: typeof OFFLINE_CQL_CURRENT_INFERENCE_CONTRACT_VERSION;
  generatedAt: string;
  stage: 'research_shadow';
  researchOnly: true;
  shadowOnly: true;
  executionAllowed: false;
  maximumSharedExpertAndRlWeight: .15;
  outputs: OfflineCqlCurrentOutput[];
  summary: {
    configuredSymbols: number;
    artifactFilesScanned: number;
    validPolicies: number;
    invalidArtifacts: number;
    rejectedPoliciesDisabled: number;
    predicted: number;
    unchanged: number;
    blocked: number;
    failed: number;
    predictionsRecorded: number;
    reasons: string[];
  };
};

export type OfflineCqlCurrentInferenceDependencies = {
  loadUnifiedDecisionState: (
    symbol: string,
    horizonMinutes: 5,
    upperBoundTimestamp: string,
    options?: { waitTimeoutMs?: number }
  ) => Promise<UnifiedCurrentDecisionState | null>;
  discoverPolicies: () => Promise<OfflineCqlPolicyDiscovery>;
  predict: (
    policy: OfflineCqlPolicyArtifact,
    state: OfflineCqlCurrentState
  ) => Promise<OfflineCqlPrediction>;
  record: (body: Record<string, unknown>) => Promise<boolean>;
  now: () => Date;
};

const asRecord = (value: unknown): JsonRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonRecord
    : {};

const finite = (value: unknown): number | null => {
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};

const exactIso = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};

const bounded = (value: number, minimum: number, maximum: number): number =>
  Number.isFinite(value) ? Math.max(minimum, Math.min(maximum, value)) : minimum;

const enabled = (
  name: string,
  fallback: boolean,
  environment: NodeJS.ProcessEnv = process.env
): boolean => {
  const value = environment[name]?.trim().toLowerCase();
  return value === 'true' ? true : value === 'false' ? false : fallback;
};

const projectRoot = (): string => path.resolve(__dirname, '..', '..', '..');

export function offlineCqlArtifactRoot(
  environment: NodeJS.ProcessEnv = process.env
): string {
  const configured = environment.RL_ARTIFACTS_DIR?.trim()
    || './storage/models/rl';
  const base = path.isAbsolute(configured)
    ? path.resolve(configured)
    : path.resolve(projectRoot(), configured);
  return path.join(base, 'offline-cql');
}

function insideRoot(root: string, candidate: string): boolean {
  const relative = path.relative(path.resolve(root), path.resolve(candidate));
  return relative === ''
    || (!relative.startsWith(`..${path.sep}`)
      && relative !== '..'
      && !path.isAbsolute(relative));
}

function safeText(value: unknown, maximum = 240): string | null {
  const text = typeof value === 'string' ? value.trim() : '';
  return text.length > 0 && text.length <= maximum
    ? text
    : null;
}

export async function validateOfflineCqlPolicyArtifact(
  raw: unknown,
  metadataPath: string,
  artifactRoot: string,
  allowRejectedShadow: boolean
): Promise<{ policy: OfflineCqlPolicyArtifact | null; reason: string }> {
  const metadata = asRecord(raw);
  const policyVersion = safeText(metadata.policyVersion, 180);
  const status = metadata.status === 'evaluated' || metadata.status === 'rejected'
    ? metadata.status
    : null;
  const createdAt = exactIso(metadata.createdAt);
  const artifactPathText = safeText(metadata.artifactPath, 2_048);
  const artifactSha256 = safeText(metadata.artifactSha256, 64);
  const symbol = safeText(metadata.symbol, 20)?.toUpperCase() ?? null;
  const stateVersion = safeText(metadata.stateVersion, 180);
  const architecture = safeText(metadata.architecture, 240);
  const datasetLineage = safeText(metadata.datasetLineage, 64);
  const transitionFingerprint = safeText(metadata.transitionFingerprint, 64);
  const rewardContractVersion = safeText(metadata.rewardContractVersion, 180);
  const featureNames = Array.isArray(metadata.featureNames)
    ? metadata.featureNames.filter((value): value is string =>
        typeof value === 'string' && value.length > 0 && value.length <= 160
      )
    : [];
  const featureCount = finite(metadata.featureCount);
  const featureSetHash = safeText(metadata.featureSetHash, 64);
  const qualityGate = asRecord(metadata.qualityGate);
  if (
    metadata.artifactContract !== OFFLINE_CQL_ARTIFACT_CONTRACT
    || metadata.algorithm !== OFFLINE_CQL_ALGORITHM
    || metadata.researchOnly !== true
    || metadata.shadowOnly !== true
    || metadata.executionAllowed !== false
    || finite(metadata.authorityWeight) !== 0
    || metadata.autoDeployAllowed !== false
  ) return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_SAFETY_CONTRACT_INVALID' };
  if (
    !policyVersion
    || !/^[A-Za-z0-9._-]+$/.test(policyVersion)
    || path.basename(metadataPath) !== `${policyVersion}.metadata.json`
    || !status
    || !createdAt
    || !artifactPathText
    || !artifactSha256
    || !/^[0-9a-f]{64}$/.test(artifactSha256)
    || !symbol
    || !/^[A-Z0-9._-]{3,20}$/.test(symbol)
    || metadata.timeframe !== 'M1'
    || !stateVersion
    || !architecture
    || !datasetLineage
    || !/^[0-9a-f]{64}$/.test(datasetLineage)
    || !transitionFingerprint
    || !/^[0-9a-f]{64}$/.test(transitionFingerprint)
    || metadata.transitionContractVersion !== OFFLINE_RL_TRANSITION_CONTRACT_VERSION
    || metadata.actionContractVersion !== OFFLINE_RL_ACTION_CONTRACT_VERSION
    || !rewardContractVersion
    || featureCount === null
    || !Number.isInteger(featureCount)
    || featureCount < 1
    || featureCount > 500
    || featureNames.length !== featureCount
    || new Set(featureNames).size !== featureNames.length
    || !featureSetHash
    || !/^[0-9a-f]{64}$/.test(featureSetHash)
    || unifiedRlFeatureSetHash(featureNames) !== featureSetHash
    || qualityGate.passed !== (status === 'evaluated')
  ) return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_METADATA_INVALID' };
  if (status === 'rejected' && !allowRejectedShadow) {
    return { policy: null, reason: 'OFFLINE_CQL_REJECTED_SHADOW_DISABLED' };
  }
  const artifactPath = path.resolve(artifactPathText);
  if (!insideRoot(artifactRoot, metadataPath) || !insideRoot(artifactRoot, artifactPath)) {
    return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_PATH_INVALID' };
  }
  try {
    const artifactStat = await stat(artifactPath);
    if (!artifactStat.isFile() || artifactStat.size <= 0 || artifactStat.size > 128 * 1024 * 1024) {
      return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_FILE_INVALID' };
    }
    const artifact = await readFile(artifactPath);
    const actualSha256 = createHash('sha256').update(artifact).digest('hex');
    if (actualSha256 !== artifactSha256) {
      return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_INTEGRITY_FAILED' };
    }
  } catch {
    return { policy: null, reason: 'OFFLINE_CQL_ARTIFACT_NOT_READABLE' };
  }
  return {
    policy: {
      policyVersion,
      algorithm: OFFLINE_CQL_ALGORITHM,
      architecture,
      status,
      createdAt,
      artifactPath,
      artifactSha256,
      symbol,
      timeframe: 'M1',
      stateVersion,
      featureNames,
      featureCount,
      featureSetHash,
      datasetLineage,
      transitionFingerprint,
      transitionContractVersion: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
      actionContractVersion: OFFLINE_RL_ACTION_CONTRACT_VERSION,
      rewardContractVersion,
      qualityGatePassed: status === 'evaluated'
    },
    reason: 'OFFLINE_CQL_POLICY_ARTIFACT_VALID'
  };
}

let discoveryCache: {
  key: string;
  expiresAt: number;
  value: Promise<OfflineCqlPolicyDiscovery>;
} | null = null;

export function clearOfflineCqlPolicyDiscoveryCacheForTests(): void {
  discoveryCache = null;
}

export async function discoverOfflineCqlPolicies(
  options: {
    artifactRoot?: string;
    allowRejectedShadow?: boolean;
    bypassCache?: boolean;
  } = {}
): Promise<OfflineCqlPolicyDiscovery> {
  const artifactRoot = path.resolve(options.artifactRoot ?? offlineCqlArtifactRoot());
  const allowRejectedShadow = options.allowRejectedShadow
    ?? enabled('RL_SHADOW_ALLOW_REJECTED_INFERENCE', true);
  const key = `${artifactRoot}:${allowRejectedShadow}`;
  if (
    !options.bypassCache
    && discoveryCache?.key === key
    && discoveryCache.expiresAt > Date.now()
  ) return discoveryCache.value;
  const pending = (async (): Promise<OfflineCqlPolicyDiscovery> => {
    let files: string[];
    try {
      files = (await readdir(artifactRoot))
        .filter((name) => name.endsWith('.metadata.json'))
        .sort();
    } catch {
      return {
        artifactRoot,
        filesScanned: 0,
        validPolicies: 0,
        invalidArtifacts: 0,
        rejectedPoliciesDisabled: 0,
        latestBySymbol: new Map(),
        reasons: ['OFFLINE_CQL_ARTIFACT_DIRECTORY_UNAVAILABLE']
      };
    }
    const policies: OfflineCqlPolicyArtifact[] = [];
    let invalidArtifacts = 0;
    let rejectedPoliciesDisabled = 0;
    const reasons = new Set<string>();
    for (const filename of files) {
      const metadataPath = path.join(artifactRoot, filename);
      try {
        const metadataStat = await stat(metadataPath);
        if (!metadataStat.isFile() || metadataStat.size <= 0 || metadataStat.size > 2 * 1024 * 1024) {
          invalidArtifacts += 1;
          reasons.add('OFFLINE_CQL_ARTIFACT_METADATA_FILE_INVALID');
          continue;
        }
        const parsed = JSON.parse(await readFile(metadataPath, 'utf8')) as unknown;
        const validated = await validateOfflineCqlPolicyArtifact(
          parsed,
          metadataPath,
          artifactRoot,
          allowRejectedShadow
        );
        if (validated.policy) policies.push(validated.policy);
        else if (validated.reason === 'OFFLINE_CQL_REJECTED_SHADOW_DISABLED') {
          rejectedPoliciesDisabled += 1;
          reasons.add(validated.reason);
        } else {
          invalidArtifacts += 1;
          reasons.add(validated.reason);
        }
      } catch {
        invalidArtifacts += 1;
        reasons.add('OFFLINE_CQL_ARTIFACT_METADATA_NOT_READABLE');
      }
    }
    policies.sort((left, right) =>
      Date.parse(right.createdAt) - Date.parse(left.createdAt)
      || right.policyVersion.localeCompare(left.policyVersion)
    );
    const latestBySymbol = new Map<string, OfflineCqlPolicyArtifact>();
    for (const policy of policies) {
      if (!latestBySymbol.has(policy.symbol)) {
        latestBySymbol.set(policy.symbol, policy);
      }
    }
    if (!policies.length && !reasons.size) {
      reasons.add('OFFLINE_CQL_POLICY_ARTIFACT_NOT_FOUND');
    }
    return {
      artifactRoot,
      filesScanned: files.length,
      validPolicies: policies.length,
      invalidArtifacts,
      rejectedPoliciesDisabled,
      latestBySymbol,
      reasons: [...reasons].sort()
    };
  })();
  if (!options.bypassCache) {
    const configuredCacheSeconds = Number.parseInt(
      process.env.OFFLINE_RL_POLICY_DISCOVERY_CACHE_SECONDS ?? '300',
      10
    );
    const cacheMilliseconds = Math.max(
      30,
      Math.min(900, configuredCacheSeconds || 300)
    ) * 1_000;
    // Artifact publication is atomic and training is hours apart. A five
    // minute validation cache avoids re-reading and hashing every historical
    // PT file on every 60-second inference cycle while still adopting a new
    // policy within a bounded delay. `/offline/predict` re-verifies the exact
    // selected artifact checksum before every actual model invocation.
    discoveryCache = {
      key,
      expiresAt: Date.now() + cacheMilliseconds,
      value: pending
    };
    void pending.catch(() => {
      if (discoveryCache?.value === pending) discoveryCache = null;
    });
  }
  return pending;
}

export function resolveOfflineCqlCurrentState(
  current: UnifiedCurrentDecisionState | null,
  symbol: string,
  now = new Date()
): { state: OfflineCqlCurrentState | null; reason: string } {
  const normalizedSymbol = symbol.trim().toUpperCase();
  if (!current) {
    return { state: null, reason: 'OFFLINE_CQL_CURRENT_UNIFIED_ROW_UNAVAILABLE' };
  }
  if (
    !/^[A-Z0-9._-]{3,20}$/.test(normalizedSymbol)
    || current.symbol !== normalizedSymbol
    || current.timeframe !== 'M1'
    || current.horizonMinutes !== 5
    || current.labelContractVersion !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
    || current.fillPolicy !== NEXT_OPEN_FILL_POLICY
    || current.costModelVersion !== OFFLINE_CQL_COST_MODEL_VERSION
    || current.feedbackContractVersion !== FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
    || current.stateVersion !== UNIFIED_STATE_VERSION
    || !current.featureSetVersion
    || !current.datasetVersion
    || !current.manifestId
    || !current.featureNames.length
    || current.featureNames.length > 500
    || new Set(current.featureNames).size !== current.featureNames.length
    || current.features.length !== current.featureNames.length
    || current.features.some((value) => !Number.isFinite(value))
  ) return { state: null, reason: 'OFFLINE_CQL_UNIFIED_DATASET_CONTRACT_MISMATCH' };
  const maximumAgeSeconds = Math.max(
    30,
    Math.min(
      180,
      Number.parseInt(process.env.UNIFIED_MARKET_MAX_STATE_AGE_SECONDS ?? '180', 10)
        || 180
    )
  );
  const ageMs = now.getTime() - Date.parse(current.timestamp);
  if (ageMs < -5_000 || ageMs > maximumAgeSeconds * 1_000) {
    return { state: null, reason: 'OFFLINE_CQL_CURRENT_UNIFIED_ROW_STALE' };
  }
  if (
    !(current.decisionPrice > 0)
    || !(current.riskDistance > 0)
    || !(current.targetDistance > 0)
    || current.transactionCost < 0
  ) return { state: null, reason: 'OFFLINE_CQL_CURRENT_DECISION_GEOMETRY_INVALID' };
  return {
    state: {
      symbol: normalizedSymbol,
      timeframe: 'M1',
      timestamp: current.timestamp,
      horizonMinutes: 5,
      features: [...current.features],
      featureNames: [...current.featureNames],
      stateVersion: current.stateVersion,
      featureSetVersion: current.featureSetVersion,
      featureSetHash: unifiedRlFeatureSetHash(current.featureNames),
      labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
      costModelVersion: OFFLINE_CQL_COST_MODEL_VERSION,
      datasetVersion: current.datasetVersion,
      manifestId: current.manifestId,
      decisionPrice: current.decisionPrice,
      riskDistance: current.riskDistance,
      targetDistance: current.targetDistance,
      transactionCost: current.transactionCost,
      minimumRiskReward: current.minimumRiskReward,
      feedbackMaturityAt: current.feedbackMaturityAt
    },
    reason: 'OFFLINE_CQL_EXACT_CURRENT_UNIFIED_ROW_READY'
  };
}

export function offlineCqlPolicyCompatibilityReason(
  policy: OfflineCqlPolicyArtifact,
  state: OfflineCqlCurrentState
): string | null {
  if (policy.symbol !== state.symbol || policy.timeframe !== state.timeframe) {
    return 'OFFLINE_CQL_POLICY_SYMBOL_OR_TIMEFRAME_MISMATCH';
  }
  if (policy.stateVersion !== state.stateVersion) {
    return 'OFFLINE_CQL_POLICY_STATE_VERSION_MISMATCH';
  }
  if (
    policy.featureCount !== state.featureNames.length
    || policy.featureSetHash !== state.featureSetHash
    || policy.featureNames.join('\u001f') !== state.featureNames.join('\u001f')
  ) return 'OFFLINE_CQL_POLICY_FEATURE_CONTRACT_MISMATCH';
  // A policy created after this decision clock was not available to make that
  // decision. Recording it against an older row would be post-event leakage.
  if (Date.parse(policy.createdAt) > Date.parse(state.timestamp)) {
    return 'OFFLINE_CQL_POLICY_NOT_AVAILABLE_AT_DECISION_CLOCK';
  }
  return null;
}

export function buildOfflineCqlCurrentPredictionRecord(
  policy: OfflineCqlPolicyArtifact,
  state: OfflineCqlCurrentState,
  prediction: OfflineCqlPrediction,
  recordedAt = new Date()
): Record<string, unknown> {
  const compatibility = offlineCqlPolicyCompatibilityReason(policy, state);
  if (compatibility) throw new Error(compatibility);
  const hold = finite(prediction.probabilities?.hold);
  const targetLong = finite(prediction.probabilities?.target_long);
  const targetShort = finite(prediction.probabilities?.target_short);
  const confidence = finite(prediction.confidence);
  const qValues = prediction.q_values;
  const total = (hold ?? 0) + (targetLong ?? 0) + (targetShort ?? 0);
  const selectedProbability = prediction.action === 0
    ? hold
    : prediction.action === 1
      ? targetLong
      : prediction.action === 2
        ? targetShort
        : null;
  const expectedActionName = prediction.action === 0
    ? 'hold'
    : prediction.action === 1
      ? 'target_long'
      : 'target_short';
  if (
    prediction.policy_version !== policy.policyVersion
    || prediction.algorithm !== OFFLINE_CQL_ALGORITHM
    || prediction.status !== policy.status
    || prediction.research_only !== true
    || prediction.shadow_only !== true
    || prediction.execution_allowed !== false
    || ![0, 1, 2].includes(prediction.action)
    || prediction.action_name !== expectedActionName
    || hold === null || targetLong === null || targetShort === null
    || hold < 0 || hold > 1
    || targetLong < 0 || targetLong > 1
    || targetShort < 0 || targetShort > 1
    || !(total > 0) || Math.abs(total - 1) > .02
    || confidence === null || confidence < 0 || confidence > 1
    || selectedProbability === null
    || Math.abs(confidence - selectedProbability) > .02
    || selectedProbability + 1e-8 < Math.max(hold, targetLong, targetShort)
    || !qValues
    || [qValues.hold, qValues.target_long, qValues.target_short]
      .some((value) => finite(value) === null)
  ) throw new Error('OFFLINE_CQL_CURRENT_PREDICTION_CONTRACT_INVALID');
  const probabilityNoTrade = hold / total;
  const probabilityUp = targetLong / total;
  const probabilityDown = targetShort / total;
  const direction: -1 | 0 | 1 = prediction.action === 1
    ? 1
    : prediction.action === 2
      ? -1
      : 0;
  return {
    modelVersion: policy.policyVersion,
    modelType: OFFLINE_RL_MODEL_TYPE,
    symbol: state.symbol,
    timeframe: state.timeframe,
    timestamp: state.timestamp,
    horizon: '5m',
    prediction: direction,
    probabilityUp,
    probabilityDown,
    probabilityNoTrade,
    confidence,
    featuresUsed: state.features.length,
    metadata: {
      source: 'offline_cql_exact_current',
      algorithm: OFFLINE_CQL_ALGORITHM,
      architecture: policy.architecture,
      modelStatus: policy.status,
      stateVersion: state.stateVersion,
      featureSetVersion: state.featureSetVersion,
      featureSetHash: state.featureSetHash,
      timestampSemantics: 'completed_candle_close',
      currentInferenceContractVersion:
        OFFLINE_CQL_CURRENT_INFERENCE_CONTRACT_VERSION,
      researchOnly: true,
      shadowOnly: true,
      executionAllowed: false,
      executionEligible: false,
      authorityWeight: 0,
      effectiveDecisionWeight: 0,
      sharedExpertAndRlMaximumWeight: .15,
      directExecutionAuthority: false,
      feedbackEligible: true,
      prequential: true,
      policyAvailableAtDecision: true,
      recordedAt: recordedAt.toISOString(),
      decisionLagMilliseconds: Math.max(
        0,
        recordedAt.getTime() - Date.parse(state.timestamp)
      ),
      feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION,
      feedbackMaturityPolicy: 'decision_timestamp_plus_full_horizon_v1',
      feedbackMaturityAt: state.feedbackMaturityAt,
      labelContractVersion: state.labelContractVersion,
      fillPolicy: NEXT_OPEN_FILL_POLICY,
      costModelVersion: state.costModelVersion,
      decisionPrice: state.decisionPrice,
      riskDistance: state.riskDistance,
      targetDistance: state.targetDistance,
      minimumRiskReward: state.minimumRiskReward,
      transactionCost: state.transactionCost,
      transactionCostReturn: state.transactionCost,
      qualityGatePassed: policy.qualityGatePassed,
      policyArtifactSha256: policy.artifactSha256,
      policyArtifactCreatedAt: policy.createdAt,
      trainingDatasetLineage: policy.datasetLineage,
      trainingTransitionFingerprint: policy.transitionFingerprint,
      trainingTransitionContractVersion: policy.transitionContractVersion,
      trainingActionContractVersion: policy.actionContractVersion,
      trainingRewardContractVersion: policy.rewardContractVersion,
      trainingObjective: 'factual_closed_demo_terminal_contextual_cql',
      counterfactualOutcomesInvented: false,
      grpoAuthorityWeight: 0,
      qValues: prediction.q_values,
      decisionContract: {
        datasetVersion: state.datasetVersion,
        manifestId: state.manifestId,
        stateVersion: state.stateVersion,
        featureSetVersion: state.featureSetVersion,
        labelContractVersion: state.labelContractVersion,
        fillPolicy: NEXT_OPEN_FILL_POLICY,
        costModelVersion: state.costModelVersion,
        feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
      },
      allowedUse:
        'prequential_feedback_then_bounded_demo_router_only',
      feedbackUse:
        'exact_first_passage_model_prediction_maturity_labeler',
      compatibilityScope:
        'exact_symbol_m1_timestamp_5m_label_fill_cost_feedback_and_policy_feature_lineage'
    }
  };
}

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const rlBase = (): string =>
  (process.env.RL_LAB_URL ?? 'http://localhost:5005').replace(/\/$/, '');
const internalSecret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

async function responseDetail(response: Response): Promise<string> {
  const payload = await response.json().catch(() => null) as unknown;
  const detail = asRecord(payload).detail;
  return typeof detail === 'string'
    ? detail
    : detail === undefined
      ? `HTTP_${response.status}`
      : JSON.stringify(detail).slice(0, 1_000);
}

async function predictOfflineCqlCurrent(
  policy: OfflineCqlPolicyArtifact,
  state: OfflineCqlCurrentState
): Promise<OfflineCqlPrediction> {
  const response = await fetch(`${rlBase()}/offline/predict`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      policy_version: policy.policyVersion,
      features: state.features,
      allow_rejected_shadow: policy.status === 'rejected'
    }),
    signal: AbortSignal.timeout(20_000)
  });
  if (!response.ok) throw new Error(await responseDetail(response));
  return await response.json() as OfflineCqlPrediction;
}

async function recordOfflineCqlCurrent(
  body: Record<string, unknown>
): Promise<boolean> {
  const response = await fetch(`${apiBase()}/v1/models/predictions`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-internal-secret': internalSecret()
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(20_000)
  });
  if (!response.ok) throw new Error(await responseDetail(response));
  const envelope = await response.json().catch(() => null) as unknown;
  return asRecord(envelope).success === true
    && asRecord(asRecord(envelope).data).recorded === true;
}

const lastRecorded = new Set<string>();

export function clearOfflineCqlCurrentInferenceCacheForTests(): void {
  lastRecorded.clear();
}

function configuredSymbols(environment: NodeJS.ProcessEnv = process.env): string[] {
  const source = environment.UNIFIED_RL_TRAINING_SYMBOLS
    ?? environment.TRADE_SYMBOLS
    ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD';
  return [...new Set(source.split(',')
    .map((value) => value.trim().toUpperCase())
    .filter((value) => /^[A-Z0-9._-]{3,20}$/.test(value)))];
}

export async function runOfflineCqlCurrentInference(
  dependencies: Partial<OfflineCqlCurrentInferenceDependencies> = {},
  environment: NodeJS.ProcessEnv = process.env
): Promise<OfflineCqlCurrentInferenceResult> {
  const now = dependencies.now ?? (() => new Date());
  const generatedAt = now();
  const symbols = configuredSymbols(environment);
  const outputs: OfflineCqlCurrentOutput[] = [];
  if (
    !enabled('OFFLINE_RL_SHADOW_ENABLED', true, environment)
    || !enabled('OFFLINE_RL_CURRENT_SHADOW_ENABLED', true, environment)
  ) {
    outputs.push({
      symbol: '*',
      status: 'blocked',
      reason: 'OFFLINE_CQL_CURRENT_SHADOW_DISABLED_BY_CONFIG'
    });
    return summarizeCurrentResult(generatedAt, symbols.length, {
      artifactRoot: '',
      filesScanned: 0,
      validPolicies: 0,
      invalidArtifacts: 0,
      rejectedPoliciesDisabled: 0,
      latestBySymbol: new Map(),
      reasons: ['OFFLINE_CQL_CURRENT_SHADOW_DISABLED_BY_CONFIG']
    }, outputs);
  }
  const discovery = await (dependencies.discoverPolicies
    ?? (() => discoverOfflineCqlPolicies()))();
  const predict = dependencies.predict ?? predictOfflineCqlCurrent;
  const record = dependencies.record ?? recordOfflineCqlCurrent;
  const loadUnifiedDecisionState = dependencies.loadUnifiedDecisionState
    ?? getUnifiedCurrentDecisionState;
  const configuredStateWaitMs = Number.parseInt(
    environment.OFFLINE_RL_CURRENT_STATE_WAIT_MS ?? '500',
    10
  );
  const stateWaitMs = Math.max(
    100,
    Math.min(500, configuredStateWaitMs || 500)
  );
  const processSymbol = async (symbol: string): Promise<OfflineCqlCurrentOutput> => {
    const policy = discovery.latestBySymbol.get(symbol);
    if (!policy) {
      return {
        symbol,
        status: 'blocked',
        reason: 'OFFLINE_CQL_POLICY_ARTIFACT_NOT_FOUND'
      };
    }
    try {
      const decisionClock = now();
      const current = await loadUnifiedDecisionState(
        symbol,
        5,
        decisionClock.toISOString(),
        { waitTimeoutMs: stateWaitMs }
      );
      const resolved = resolveOfflineCqlCurrentState(
        current,
        symbol,
        decisionClock
      );
      if (!resolved.state) {
        return {
          symbol,
          status: 'blocked',
          reason: resolved.reason,
          policyVersion: policy.policyVersion,
          policyStatus: policy.status
        };
      }
      const compatibility = offlineCqlPolicyCompatibilityReason(
        policy,
        resolved.state
      );
      if (compatibility) {
        return {
          symbol,
          status: 'blocked',
          reason: compatibility,
          policyVersion: policy.policyVersion,
          policyStatus: policy.status,
          timestamp: resolved.state.timestamp
        };
      }
      const recordKey = [
        policy.policyVersion,
        symbol,
        resolved.state.timestamp,
        '5m'
      ].join(':');
      if (lastRecorded.has(recordKey)) {
        return {
          symbol,
          status: 'unchanged',
          reason: 'OFFLINE_CQL_EXACT_CURRENT_PREDICTION_ALREADY_RECORDED',
          policyVersion: policy.policyVersion,
          policyStatus: policy.status,
          timestamp: resolved.state.timestamp,
          predictionRecorded: true
        };
      }
      const prediction = await predict(policy, resolved.state);
      const body = buildOfflineCqlCurrentPredictionRecord(
        policy,
        resolved.state,
        prediction,
        now()
      );
      const recorded = await record(body);
      if (!recorded) throw new Error('OFFLINE_CQL_MODELPREDICTION_NOT_RECORDED');
      lastRecorded.add(recordKey);
      // Keep only a bounded in-memory idempotency window. Mongo's immutable
      // prediction key remains authoritative across Worker restarts.
      while (lastRecorded.size > 2_000) {
        const oldest = lastRecorded.values().next().value as string | undefined;
        if (!oldest) break;
        lastRecorded.delete(oldest);
      }
      return {
        symbol,
        status: 'predicted',
        reason: policy.status === 'evaluated'
          ? 'OFFLINE_CQL_EVALUATED_POLICY_CURRENT_SHADOW_RECORDED'
          : 'OFFLINE_CQL_REJECTED_POLICY_CURRENT_SHADOW_RECORDED_WEIGHT_ZERO',
        policyVersion: policy.policyVersion,
        policyStatus: policy.status,
        timestamp: resolved.state.timestamp,
        prediction: prediction.action === 1
          ? 1
          : prediction.action === 2
            ? -1
            : 0,
        confidence: bounded(prediction.confidence, 0, 1),
        predictionRecorded: true
      };
    } catch (error) {
      return {
        symbol,
        status: 'failed',
        reason: error instanceof Error
          ? error.message
          : 'OFFLINE_CQL_CURRENT_INFERENCE_FAILED',
        policyVersion: policy.policyVersion,
        policyStatus: policy.status
      };
    }
  };
  // Every symbol is independent and advisory. Run them in parallel and cap
  // the whole lane: a cold/slow RL Lab must never delay the single baseline
  // Coordinator. Timed-out work remains safely Shadow; any shared dataset
  // single-flight keeps warming for the Coordinator and the next cycle.
  const slots: Array<OfflineCqlCurrentOutput | undefined> = symbols.map(() =>
    undefined
  );
  const tasks = symbols.map((symbol, index) => processSymbol(symbol)
    .then((output) => { slots[index] = output; }));
  const configuredCycleBudgetMs = Number.parseInt(
    environment.OFFLINE_RL_CURRENT_CYCLE_BUDGET_MS ?? '2500',
    10
  );
  const cycleBudgetMs = Math.max(
    500,
    Math.min(5_000, configuredCycleBudgetMs || 2_500)
  );
  let deadline: NodeJS.Timeout | undefined;
  await Promise.race([
    Promise.all(tasks),
    new Promise<void>((resolve) => {
      deadline = setTimeout(resolve, cycleBudgetMs);
      deadline.unref?.();
    })
  ]).finally(() => {
    if (deadline) clearTimeout(deadline);
  });
  outputs.push(...symbols.map((symbol, index) => slots[index] ?? {
    symbol,
    status: 'blocked' as const,
    reason: 'OFFLINE_CQL_CURRENT_ADVISORY_DEADLINE_DEFERRED',
    ...(discovery.latestBySymbol.get(symbol)
      ? {
          policyVersion: discovery.latestBySymbol.get(symbol)!.policyVersion,
          policyStatus: discovery.latestBySymbol.get(symbol)!.status
        }
      : {})
  }));
  return summarizeCurrentResult(generatedAt, symbols.length, discovery, outputs);
}

function summarizeCurrentResult(
  generatedAt: Date,
  configuredSymbolCount: number,
  discovery: OfflineCqlPolicyDiscovery,
  outputs: OfflineCqlCurrentOutput[]
): OfflineCqlCurrentInferenceResult {
  return {
    contractVersion: OFFLINE_CQL_CURRENT_INFERENCE_CONTRACT_VERSION,
    generatedAt: generatedAt.toISOString(),
    stage: 'research_shadow',
    researchOnly: true,
    shadowOnly: true,
    executionAllowed: false,
    maximumSharedExpertAndRlWeight: .15,
    outputs,
    summary: {
      configuredSymbols: configuredSymbolCount,
      artifactFilesScanned: discovery.filesScanned,
      validPolicies: discovery.validPolicies,
      invalidArtifacts: discovery.invalidArtifacts,
      rejectedPoliciesDisabled: discovery.rejectedPoliciesDisabled,
      predicted: outputs.filter((item) => item.status === 'predicted').length,
      unchanged: outputs.filter((item) => item.status === 'unchanged').length,
      blocked: outputs.filter((item) => item.status === 'blocked').length,
      failed: outputs.filter((item) => item.status === 'failed').length,
      predictionsRecorded: outputs.filter((item) =>
        item.predictionRecorded === true
      ).length,
      reasons: [...new Set([
        ...discovery.reasons,
        ...outputs.map((item) => item.reason)
      ])].sort()
    }
  };
}
