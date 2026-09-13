import { BadRequestException, Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { ArrayMaxSize, ArrayMinSize, IsArray, IsBoolean, IsIn, IsInt, IsISO8601, IsNumber, IsObject, IsOptional, IsString, Matches, Max, MaxLength, Min } from 'class-validator';
import { createHash, timingSafeEqual } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import type { Model } from 'mongoose';
import { ModelsModule } from '../database/models.module';
import { selectFastScalpDemoCandidate } from './fast-scalp-candidate';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';
import { sanitizeTradeFactorSnapshot } from '../reports/trade-learning-scorecard';
import { UNIFIED_MARKET_FEATURE_NAMES, UNIFIED_MARKET_STATE_VERSION } from '../research/multi-timeframe-state';
import {
  buildUnifiedTrainingProgress,
  limitUnifiedTrainingProgress,
  type UnifiedTrainingProgress
} from './unified-training-progress';
import {
  CLOSE_TO_CLOSE_FEEDBACK_CONTRACT_VERSION,
  evaluateFirstPassageFeedback,
  FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
} from './first-passage-feedback';
import { aggregateStableFeedbackExperts } from './feedback-experts';
import { buildFastProfitTelemetry, type FastProfitTelemetry } from './fast-profit-telemetry';
import {
  buildCoordinatorExpertRouter,
  buildExpertPortfolio,
  COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT,
  selectExpertRouterView,
  unavailableCoordinatorExpertRouter,
  type ExpertRouterFilter
} from './expert-portfolio';

type RecordDocument = Record<string, any>;
const modelStatuses = ['trained', 'validated', 'backtested', 'shadow_testing', 'approved', 'deployed'] as const;
const unifiedModelTypes = ['unified_market_5m', 'unified_market_15m', 'unified_market_30m'] as const;
const unifiedCandidateShadowStatuses = ['trained', 'rejected'] as const;
const unifiedProgressCacheTtlMs = 12_000;
const tabmAlgorithms = new Set(['tabm', 'neural_tabm', 'neural_tabm_v1']);
const causalTcnAlgorithms = new Set(['temporal_cnn', 'causal_tcn', 'causal_tcn_v1']);
const causalSsmAlgorithms = new Set(['causal_ssm', 'causal_ssm_v1']);
const sequenceNeuralArchitectures = new Set(['causal_tcn_v1', 'patchtst_lite_v1', 'causal_ssm_v1']);
const neuralArchitectureIds = ['neural_tabm_v1', ...sequenceNeuralArchitectures] as const;
const defaultUnifiedArchitecture = 'shared_state_multi_horizon_gbdt_v4';
const rlTemporalSplitContractVersion =
  'chronological-source-window-purged-locked-holdout-v2';
const expertRouterEvidenceWindowDays = 31;
const expertRouterEvidenceHardLimit = 120_000;
const expertRouterEvidencePerScopeLineageLimit = 1_024;
const expertRouterEvidenceSamplingContract =
  'independent-decision-bucket-per-scope-lineage-v1';
const coordinatorExpertRouterCacheTtlMs = 5 * 60_000;
const coordinatorExpertRouterMaximumStaleMs = 15 * 60_000;
const coordinatorExpertRouterMaximumStoredBytes = 8 * 1024 * 1024;
const coordinatorExpertRouterHorizons = ['5m', '15m', '30m'] as const;
const expertPortfolioMaterializationContract = 'expert-portfolio-materialization-v1';
const expertPortfolioSettingKey = 'materializedExpertPortfolioV2';
const expertPortfolioCacheTtlMs = 15 * 60_000;
const expertPortfolioMaximumStaleMs = 24 * 60 * 60_000;
const expertPortfolioMaximumStoredBytes = 12 * 1024 * 1024;

const objectRecord = (value: unknown): Record<string, any> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, any>
    : {};

export function expertRouterEvidenceWindow(nowMs: number): {
  windowDays: number;
  hardLimit: number;
  windowStart: Date;
  query: Record<string, unknown>;
} {
  const boundedNow = Number.isFinite(nowMs) ? nowMs : Date.now();
  const windowStart = new Date(
    boundedNow - expertRouterEvidenceWindowDays * 86_400_000
  );
  return {
    windowDays: expertRouterEvidenceWindowDays,
    hardLimit: expertRouterEvidenceHardLimit,
    windowStart,
    query: {
      'realizedOutcome.status': 'labeled',
      'realizedOutcome.maturedAt': { $gte: windowStart },
      'metadata.feedbackEligible': true
    }
  };
}

/**
 * Bound Router evidence before it leaves MongoDB. Minute-by-minute forecasts
 * for the same horizon overlap heavily, so only the newest observation in an
 * independent horizon bucket is retained and every exact scope/lineage gets
 * its own bounded history. The final limit is a transport guard, not a reason
 * to discard every other expert when the raw collection grows.
 */
export function expertRouterEvidenceAggregationPipeline(
  query: Record<string, unknown>,
  hardLimit = expertRouterEvidenceHardLimit
): Record<string, unknown>[] {
  const boundedHardLimit = Number.isFinite(hardLimit)
    ? Math.max(1, Math.trunc(hardLimit))
    : expertRouterEvidenceHardLimit;
  return [
    { $match: query },
    {
      $project: {
        _id: 0,
        modelVersion: 1,
        modelType: 1,
        symbol: 1,
        timeframe: 1,
        timestamp: 1,
        horizon: 1,
        prediction: 1,
        probabilityUp: 1,
        probabilityDown: 1,
        probabilityNoTrade: 1,
        probabilities: 1,
        'metadata.algorithm': 1,
        'metadata.source': 1,
        'metadata.feedbackEligible': 1,
        'metadata.labelContractVersion': 1,
        'metadata.stateVersion': 1,
        'metadata.featureSetVersion': 1,
        'metadata.inputContractVersion': 1,
        'metadata.contractVersion': 1,
        'metadata.fillPolicy': 1,
        'metadata.costModelVersion': 1,
        'metadata.transactionCostReturn': 1,
        'metadata.edgeReturn': 1,
        'metadata.task': 1,
        'realizedOutcome.status': 1,
        'realizedOutcome.maturedAt': 1,
        'realizedOutcome.feedbackContractVersion': 1,
        'realizedOutcome.labelContractVersion': 1,
        'realizedOutcome.actualDirection': 1,
        'realizedOutcome.predictedDirection': 1,
        'realizedOutcome.directionalReturn': 1
      }
    },
    {
      $set: {
        __routerHorizonMs: {
          $switch: {
            branches: [
              { case: { $eq: ['$horizon', '15m'] }, then: 900_000 },
              { case: { $eq: ['$horizon', '30m'] }, then: 1_800_000 }
            ],
            default: 300_000
          }
        },
        __routerTimestampMs: {
          $convert: { input: '$timestamp', to: 'long', onError: 0, onNull: 0 }
        }
      }
    },
    {
      $set: {
        __routerDecisionBucket: {
          $subtract: [
            '$__routerTimestampMs',
            { $mod: ['$__routerTimestampMs', '$__routerHorizonMs'] }
          ]
        }
      }
    },
    { $sort: { 'realizedOutcome.maturedAt': -1, timestamp: -1 } },
    {
      $group: {
        _id: {
          scope: {
            symbol: '$symbol',
            timeframe: '$timeframe',
            horizon: '$horizon',
            task: '$metadata.task'
          },
          lineage: {
            modelVersion: '$modelVersion',
            modelType: '$modelType',
            algorithm: '$metadata.algorithm',
            source: '$metadata.source',
            stateVersion: '$metadata.stateVersion',
            featureSetVersion: '$metadata.featureSetVersion',
            inputContractVersion: '$metadata.inputContractVersion',
            labelContractVersion: '$metadata.labelContractVersion',
            fillPolicy: '$metadata.fillPolicy',
            costModelVersion: '$metadata.costModelVersion',
            feedbackContractVersion: '$realizedOutcome.feedbackContractVersion'
          },
          decisionBucket: '$__routerDecisionBucket'
        },
        document: { $first: '$$ROOT' },
        maturedAt: { $first: '$realizedOutcome.maturedAt' },
        timestamp: { $first: '$timestamp' }
      }
    },
    {
      $group: {
        _id: { scope: '$_id.scope', lineage: '$_id.lineage' },
        predictions: {
          $topN: {
            n: expertRouterEvidencePerScopeLineageLimit,
            sortBy: { maturedAt: -1, timestamp: -1 },
            output: '$document'
          }
        }
      }
    },
    { $unwind: '$predictions' },
    { $replaceWith: '$predictions' },
    { $unset: ['__routerHorizonMs', '__routerTimestampMs', '__routerDecisionBucket'] },
    { $sort: { 'realizedOutcome.maturedAt': -1, timestamp: -1 } },
    // One extra row lets callers report a truthful global transport cap while
    // still consuming the bounded sample instead of zeroing every scope.
    { $limit: boundedHardLimit + 1 }
  ];
}

export function boundedExpertRouterEvidenceRows<T>(
  rows: readonly T[],
  hardLimit: number
): { rows: T[]; truncated: boolean } {
  const boundedHardLimit = Number.isFinite(hardLimit)
    ? Math.max(1, Math.trunc(hardLimit))
    : expertRouterEvidenceHardLimit;
  return {
    rows: rows.slice(0, boundedHardLimit),
    truncated: rows.length > boundedHardLimit
  };
}

export type RlPolicyContractFilter = {
  stateVersion?: string;
  timeframe?: string;
  featureCount?: number;
  featureSetHash?: string;
  labelContractVersion?: string;
  costModelVersion?: string;
  policyContractVersion?: string;
  actionContractVersion?: string;
  rewardContractVersion?: string;
  demoRewardDetailContractVersion?: string;
  temporalSplitContractVersion?: string;
};

const readSpecialistShadowSnapshot = async (): Promise<Record<string, unknown> | null> => {
  const projectRoot = path.resolve(__dirname, '..', '..', '..', '..');
  const target = path.join(
    projectRoot,
    'storage',
    'runtime',
    'specialist-shadow-status.json'
  );
  try {
    const raw = await readFile(target, 'utf8');
    if (raw.length > 2 * 1024 * 1024) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (
      !parsed
      || typeof parsed !== 'object'
      || Array.isArray(parsed)
      || (parsed as Record<string, unknown>).schemaVersion !== 'specialist-shadow-snapshot-v1'
      || (parsed as Record<string, unknown>).executionAllowed !== false
      || !Array.isArray((parsed as Record<string, unknown>).outputs)
      || ((parsed as Record<string, unknown>).outputs as unknown[]).length > 50
    ) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
};

const readFoundationHistoricalSnapshot = async (): Promise<Record<string, unknown> | null> => {
  const projectRoot = path.resolve(__dirname, '..', '..', '..', '..');
  const target = path.join(
    projectRoot,
    'storage',
    'runtime',
    'foundation-historical-evaluation.json'
  );
  try {
    const raw = await readFile(target, 'utf8');
    if (raw.length > 8 * 1024 * 1024) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (
      !parsed
      || typeof parsed !== 'object'
      || Array.isArray(parsed)
      || (parsed as Record<string, unknown>).schemaVersion !== 'foundation-rolling-origin-evaluation-v1'
      || (parsed as Record<string, unknown>).researchOnly !== true
      || (parsed as Record<string, unknown>).shadowOnly !== true
      || (parsed as Record<string, unknown>).executionAllowed !== false
      || (parsed as Record<string, unknown>).promotionEvidence !== false
      || !Array.isArray((parsed as Record<string, unknown>).providers)
      || ((parsed as Record<string, unknown>).providers as unknown[]).length > 4
      || !Array.isArray((parsed as Record<string, unknown>).points)
      || ((parsed as Record<string, unknown>).points as unknown[]).length > 5_000
    ) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
};

// The status page never needs artifact paths, fold/seed matrices or complete
// training histories.  Projecting only the fields used below prevents a
// dashboard refresh from materializing hundreds of large model documents in
// the API process before the public sanitizer gets a chance to discard them.
const unifiedStatusVersionProjection = {
  modelVersion: 1,
  modelType: 1,
  trainingSymbol: 1,
  algorithm: 1,
  architecture: 1,
  inputContract: 1,
  sequenceLength: 1,
  parameterCount: 1,
  inferenceLatencyMs: 1,
  runtimeMetadata: 1,
  featureSet: 1,
  featureSetVersion: 1,
  bundleId: 1,
  stateVersion: 1,
  datasetVersion: 1,
  datasetManifestId: 1,
  hyperparameters: 1,
  labelContract: 1,
  trainingPeriod: 1,
  validationMetrics: 1,
  backtestMetrics: 1,
  shadowTestMetrics: 1,
  calibrationMetrics: 1,
  trainingConfig: 1,
  parameters: 1,
  artifactMetadata: 1,
  seed: 1,
  status: 1,
  createdAt: 1
} as const;

const unifiedStatusTrainingRunProjection = {
  runId: 1,
  modelType: 1,
  trainingSymbol: 1,
  status: 1,
  startedAt: 1,
  finishedAt: 1,
  algorithm: 1,
  architecture: 1,
  inputContract: 1,
  sequenceLength: 1,
  parameterCount: 1,
  inferenceLatencyMs: 1,
  calibrationMetrics: 1,
  parameters: 1,
  metrics: 1,
  createdAt: 1
} as const;

const unifiedStatusPolicyProjection = {
  policyVersion: 1,
  algorithm: 1,
  trainingConfig: 1,
  evaluationMetrics: 1,
  qualityGate: 1,
  status: 1,
  createdAt: 1
} as const;

const unifiedStatusDecisionProjection = {
  decisionKey: 1,
  symbol: 1,
  timestamp: 1,
  bundleId: 1,
  decision: 1,
  action: 1,
  dominantDirection: 1,
  executionStage: 1,
  riskDecision: 1,
  confidence: 1,
  edgeR: 1,
  newsBlackout: 1,
  newsQuality: 1,
  newsScore: 1,
  newsConflict: 1,
  calendarQuality: 1,
  heads: 1,
  reasons: 1,
  paper: 1,
  demoExecution: 1,
  attribution: 1,
  gateChecks: 1,
  marketSnapshot: 1,
  rlPolicyEvidence: 1,
  expertBlend: 1,
  featureVectorHash: 1,
  signalId: 1,
  executionSnapshot: 1,
  stateVersion: 1,
  labelContractVersion: 1
} as const;

const recordValue = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};

const modelAlgorithm = (value: RecordDocument): string => {
  const training = recordValue(value.trainingConfig);
  const parameters = recordValue(value.parameters);
  const artifact = recordValue(value.artifactMetadata);
  return String(value.algorithm ?? training.algorithm ?? parameters.algorithm ?? artifact.algorithm ?? '').trim().toLowerCase();
};

export const isNeuralTabmModel = (value: RecordDocument): boolean =>
  tabmAlgorithms.has(modelAlgorithm(value));

const explicitArchitecture = (value: RecordDocument): string | null => {
  if (typeof value.architecture === 'string' && value.architecture.trim()) return value.architecture.trim();
  const architecture = recordValue(value.architecture);
  for (const key of ['id', 'name', 'type', 'architecture']) {
    if (typeof architecture[key] === 'string' && String(architecture[key]).trim()) return String(architecture[key]).trim();
  }
  return null;
};

/** Canonical public architecture label. Neural challengers are never presented as the legacy GBDT. */
export const registryArchitecture = (value: RecordDocument): string | null =>
  isNeuralTabmModel(value)
    ? 'neural_tabm_v1'
    : causalTcnAlgorithms.has(modelAlgorithm(value))
      ? 'causal_tcn_v1'
      : causalSsmAlgorithms.has(modelAlgorithm(value))
        ? 'causal_ssm_v1'
      : explicitArchitecture(value);

export const isSequenceNeuralModel = (value: RecordDocument): boolean => {
  const architecture = registryArchitecture(value);
  return architecture !== null && sequenceNeuralArchitectures.has(architecture.toLowerCase());
};

export const isNeuralChallengerModel = (value: RecordDocument): boolean =>
  isNeuralTabmModel(value) || isSequenceNeuralModel(value);

export const unifiedBundleArchitecture = (heads: readonly RecordDocument[]): string => {
  const neuralArchitectures = [...new Set(
    heads
      .filter((head) => isNeuralChallengerModel(head))
      .map((head) => registryArchitecture(head))
      .filter((value): value is string => value !== null)
  )];
  if (neuralArchitectures.length === 1) return neuralArchitectures[0]!;
  if (neuralArchitectures.length > 1) return 'neural_multi_architecture_shadow_v1';
  return defaultUnifiedArchitecture;
};

/** Pick one complete, newest coordinated training bundle. */
export function selectLatestUnifiedBundle(
  versions: RecordDocument[],
  statuses: readonly string[] = modelStatuses,
  requestedSymbol?: string
): { bundleId: string; trainingSymbol: string; heads: RecordDocument[] } | null {
  const allowed = new Set(statuses);
  const exactSymbol = requestedSymbol?.trim().toUpperCase() || null;
  const grouped = new Map<string, Map<string, RecordDocument>>();
  for (const version of versions) {
    const modelType = String(version.modelType ?? '');
    const bundleId = String(version.bundleId ?? '').trim();
    const trainingSymbol = String(version.trainingSymbol ?? '').trim().toUpperCase();
    // Missing scope means a pooled/legacy artifact. It remains visible in
    // history but cannot form a serving bundle.
    if (!(unifiedModelTypes as readonly string[]).includes(modelType)
      || !bundleId
      || !trainingSymbol
      || (exactSymbol !== null && trainingSymbol !== exactSymbol)
      || !allowed.has(String(version.status ?? ''))) continue;
    const composite = `${trainingSymbol}\u001f${bundleId}`;
    const bundle = grouped.get(composite) ?? new Map<string, RecordDocument>();
    const previous = bundle.get(modelType);
    const createdAt = new Date(version.createdAt ?? 0).getTime();
    const previousCreatedAt = previous ? new Date(previous.createdAt ?? 0).getTime() : -Infinity;
    if (!previous || createdAt >= previousCreatedAt) bundle.set(modelType, version);
    grouped.set(composite, bundle);
  }
  const candidates = [...grouped.entries()]
    .filter(([, heads]) => unifiedModelTypes.every((modelType) => heads.has(modelType)))
    .map(([, heads]) => {
      const values = unifiedModelTypes.map((modelType) => heads.get(modelType)!);
      const symbols = new Set(values.map((head) => String(head.trainingSymbol ?? '').trim().toUpperCase()));
      if (symbols.size !== 1) return null;
      return {
        bundleId: String(values[0]!.bundleId),
        trainingSymbol: [...symbols][0]!,
        heads: values,
        newest: Math.max(...values.map((head) => new Date(head.createdAt ?? 0).getTime()))
      };
    })
    .filter((value): value is NonNullable<typeof value> => value !== null)
    .sort((left, right) => right.newest - left.newest);
  const selected = candidates[0];
  return selected ? { bundleId: selected.bundleId, trainingSymbol: selected.trainingSymbol, heads: selected.heads } : null;
}

/** Select the flat serving candidate, excluding isolated sequence challengers. */
export function selectServingUnifiedCandidateBundle(
  versions: RecordDocument[],
  algorithm: string,
  statuses: readonly string[] = unifiedCandidateShadowStatuses,
  requestedSymbol?: string
): { bundleId: string; trainingSymbol: string; heads: RecordDocument[] } | null {
  const requestedAlgorithm = algorithm.trim().toLowerCase();
  return selectLatestUnifiedBundle(
    versions.filter((version) =>
      modelAlgorithm(version) === requestedAlgorithm
      && !isSequenceNeuralModel(version)
    ),
    statuses,
    requestedSymbol
  );
}
const durationMs = (value: unknown): number | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase();
  const suffix = normalized.match(/^(\d+)(m|h|d)$/);
  const prefix = normalized.match(/^(m|h|d)(\d+)$/);
  const amount = Number.parseInt(suffix?.[1] ?? prefix?.[2] ?? '', 10);
  const unit = suffix?.[2] ?? prefix?.[1];
  if (!Number.isFinite(amount) || amount <= 0 || !unit) return null;
  return amount * (unit === 'm' ? 60_000 : unit === 'h' ? 3_600_000 : 86_400_000);
};
const finiteNumber = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null;
const boundedDecisionPrimitive = (value: unknown): string | number | boolean | null => {
  if (typeof value === 'number') return Number.isFinite(value) ? Math.max(-1_000_000, Math.min(1_000_000, value)) : null;
  if (typeof value === 'boolean') return value;
  if (typeof value === 'string') return value.trim().slice(0, 160);
  return null;
};
const sanitizeDecisionGateChecks = (value: unknown): Record<string, unknown>[] =>
  (Array.isArray(value) ? value : []).slice(0, 32).flatMap((item) => {
    const raw = recordValue(item);
    const code = typeof raw.code === 'string' ? raw.code.trim().slice(0, 80) : '';
    if (!code || !/^[A-Z0-9_]+$/i.test(code)) return [];
    return [{
      code,
      passed: raw.passed === true,
      actual: boundedDecisionPrimitive(raw.actual),
      threshold: boundedDecisionPrimitive(raw.threshold),
      detail: typeof raw.detail === 'string' ? raw.detail.trim().slice(0, 160) : undefined
    }];
  });
const sanitizeDecisionSnapshot = (
  value: unknown,
  allowedKeys: readonly string[]
): Record<string, string | number | boolean | null> => {
  const source = recordValue(value);
  return Object.fromEntries(
    allowedKeys.flatMap((key) => {
      const clean = boundedDecisionPrimitive(source[key]);
      return clean === null && source[key] !== null ? [] : [[key, clean]];
    })
  );
};

const weakUnifiedExecutionStatuses = ['not_attempted'] as const;
const progressingUnifiedExecutionStatuses = [
  'planned',
  'risk_allowed',
  'submitted',
  'sent',
  'accepted'
] as const;
const terminalUnifiedExecutionStatuses = [
  'preflight_blocked',
  'blocked',
  'rejected',
  'failed'
] as const;
const knownUnifiedExecutionStatuses = new Set<string>([
  ...weakUnifiedExecutionStatuses,
  ...progressingUnifiedExecutionStatuses,
  'opened',
  ...terminalUnifiedExecutionStatuses,
  'filled'
]);

const normalizedUnifiedExecutionStatus = (value: unknown): string =>
  typeof value === 'string' ? value.trim().toLowerCase().slice(0, 80) : '';

/**
 * Return the existing statuses that an incoming execution observation may
 * replace atomically. Terminal observations are sticky, `filled` is the
 * strongest state, and an unknown state can only repeat itself. This keeps a
 * later same-candle `not_attempted` replay from erasing broker truth.
 */
export function replaceableUnifiedDecisionExecutionStatuses(
  incomingValue: unknown
): string[] | null {
  const incoming = normalizedUnifiedExecutionStatus(incomingValue);
  if (!incoming) return [];
  if (incoming === 'filled') return null;
  if (incoming === 'opened') {
    return [...weakUnifiedExecutionStatuses, ...progressingUnifiedExecutionStatuses, 'opened'];
  }
  if ((terminalUnifiedExecutionStatuses as readonly string[]).includes(incoming)) {
    return [...weakUnifiedExecutionStatuses, ...progressingUnifiedExecutionStatuses, incoming];
  }
  if ((progressingUnifiedExecutionStatuses as readonly string[]).includes(incoming)) {
    const index = progressingUnifiedExecutionStatuses.indexOf(
      incoming as typeof progressingUnifiedExecutionStatuses[number]
    );
    return [
      ...weakUnifiedExecutionStatuses,
      ...progressingUnifiedExecutionStatuses.slice(0, index + 1)
    ];
  }
  if (incoming === 'not_attempted') return [...weakUnifiedExecutionStatuses];
  return [incoming];
}

const unifiedDecisionExecutionMayAdvance = (
  existingValue: unknown,
  incomingValue: unknown
): boolean => {
  const existing = normalizedUnifiedExecutionStatus(existingValue);
  const incoming = normalizedUnifiedExecutionStatus(incomingValue);
  if (!incoming) return false;
  if (!existing) return true;
  // Replays at the same terminal/progress state are immutable observations,
  // not permission to rewrite broker truth with a contradictory payload.
  if (existing === incoming) return false;
  const replaceable = replaceableUnifiedDecisionExecutionStatuses(incoming);
  return replaceable === null
    ? existing !== 'filled'
    : replaceable.includes(existing);
};

const unifiedExecutionSignalId = (value: unknown): string | undefined => {
  if (typeof value !== 'string') return undefined;
  const normalized = value.trim();
  return normalized || undefined;
};

type UnifiedDecisionExecutionTelemetry = {
  signalId?: string;
  demoExecution?: string;
  executionSnapshot?: Record<string, unknown>;
};

export function mergeUnifiedDecisionExecutionTelemetry(
  existingValue: unknown,
  incomingValue: UnifiedDecisionExecutionTelemetry
): UnifiedDecisionExecutionTelemetry & { conflict: boolean; advanced: boolean } {
  const existing = recordValue(existingValue);
  const existingSnapshot = recordValue(existing.executionSnapshot);
  const incomingSnapshot = recordValue(incomingValue.executionSnapshot);
  const incomingTopSignalId = unifiedExecutionSignalId(incomingValue.signalId);
  const incomingNestedSignalId = unifiedExecutionSignalId(incomingSnapshot.signalId);
  if (
    incomingTopSignalId
    && incomingNestedSignalId
    && incomingTopSignalId !== incomingNestedSignalId
  ) {
    return { conflict: true, advanced: false };
  }
  const incomingSignalId = incomingTopSignalId ?? incomingNestedSignalId;
  const existingTopSignalId = unifiedExecutionSignalId(existing.signalId);
  const existingNestedSignalId = unifiedExecutionSignalId(existingSnapshot.signalId);
  const existingSignalIds = [...new Set(
    [existingTopSignalId, existingNestedSignalId].filter(
      (value): value is string => Boolean(value)
    )
  )];
  if (
    existingSignalIds.length > 1
    || (incomingSignalId && existingSignalIds.length === 1
      && incomingSignalId !== existingSignalIds[0])
  ) {
    return { conflict: true, advanced: false };
  }
  const resolvedSignalId = existingSignalIds[0] ?? incomingSignalId;
  const existingStatus = existingSnapshot.status;
  const incomingStatus = incomingSnapshot.status;
  const advanced = unifiedDecisionExecutionMayAdvance(existingStatus, incomingStatus);
  const mergedSnapshot: Record<string, unknown> = { ...existingSnapshot };
  if (advanced) {
    for (const [key, value] of Object.entries(incomingSnapshot)) {
      if (key === 'signalId' || value === null || value === undefined) continue;
      mergedSnapshot[key] = value;
    }
    const normalizedStatus = normalizedUnifiedExecutionStatus(incomingStatus);
    if (normalizedStatus) mergedSnapshot.status = normalizedStatus;
    if (normalizedStatus === 'filled') {
      mergedSnapshot.accepted = true;
      mergedSnapshot.blocked = false;
    } else if ((terminalUnifiedExecutionStatuses as readonly string[]).includes(normalizedStatus)) {
      mergedSnapshot.accepted = false;
      mergedSnapshot.blocked = true;
    }
  }
  if (resolvedSignalId) mergedSnapshot.signalId = resolvedSignalId;
  const existingDemoExecution = typeof existing.demoExecution === 'string'
    ? existing.demoExecution
    : undefined;
  const incomingDemoExecution = typeof incomingValue.demoExecution === 'string'
    ? incomingValue.demoExecution.slice(0, 500)
    : undefined;
  return {
    conflict: false,
    advanced,
    ...(resolvedSignalId ? { signalId: resolvedSignalId } : {}),
    ...(advanced && incomingDemoExecution !== undefined
      ? { demoExecution: incomingDemoExecution }
      : existingDemoExecution !== undefined
        ? { demoExecution: existingDemoExecution }
        : {}),
    ...(Object.keys(mergedSnapshot).length > 0
      ? { executionSnapshot: mergedSnapshot }
      : {})
  };
}

const unifiedDecisionJournalCasFilter = (
  decisionKey: string,
  existing: Record<string, unknown>
): Record<string, unknown> => {
  const filter: Record<string, unknown> = { decisionKey };
  if (existing._id !== undefined) filter._id = existing._id;
  for (const field of ['updatedAt', 'signalId', 'demoExecution', 'executionSnapshot']) {
    filter[field] = Object.prototype.hasOwnProperty.call(existing, field)
      ? existing[field]
      : { $exists: false };
  }
  return filter;
};

const mongoDuplicateKey = (error: unknown): boolean =>
  Boolean(
    error
    && typeof error === 'object'
    && Number((error as { code?: unknown }).code) === 11_000
    && (
      Number(recordValue((error as Record<string, unknown>).keyPattern).decisionKey) === 1
      || typeof recordValue((error as Record<string, unknown>).keyValue).decisionKey === 'string'
    )
  );

const definedDecisionFields = (
  value: Record<string, unknown>
): Record<string, unknown> => Object.fromEntries(
  Object.entries(value).filter(([, item]) => item !== undefined)
);

const unifiedRlActions = [
  'hold',
  'target_long',
  'target_short',
  'target_flat',
  'reduce_half'
] as const;

const boundedRlIdentifier = (value: unknown, maximum = 200): string | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().slice(0, maximum);
  return normalized && /^[A-Za-z0-9_.:+-]+$/.test(normalized)
    ? normalized
    : null;
};

const boundedRlReasonCodes = (value: unknown): string[] => (
  Array.isArray(value) ? value : []
).slice(0, 24).flatMap((item) => {
  const reason = boundedRlIdentifier(item, 120);
  return reason ? [reason.toUpperCase()] : [];
});

const unifiedRlFeedbackStages = ['shadow', 'bootstrap_blend', 'progressive_blend'] as const;
type UnifiedRlFeedbackStage = typeof unifiedRlFeedbackStages[number];
type UnifiedRlShadowFeedback = {
  samples: number;
  wins: number;
  losses: number;
  meanPolicyReward: number;
  cumulativePolicyReward: number;
  meanAdvantage: number;
  positiveAdvantageRate: number;
  maxDrawdown: number;
  latestAvailableAt: string | null;
  stage: UnifiedRlFeedbackStage;
};

const roundedRlMetric = (value: number): number => Number(value.toFixed(8));
const strictInteger = (value: unknown, minimum: number, maximum: number): number | null => {
  const numeric = finiteNumber(value);
  return numeric !== null && Number.isInteger(numeric) && numeric >= minimum && numeric <= maximum
    ? numeric
    : null;
};
const strictMetric = (value: unknown, minimum: number, maximum: number): number | null => {
  const numeric = finiteNumber(value);
  return numeric !== null && numeric >= minimum && numeric <= maximum
    ? numeric
    : null;
};
const isoTimestamp = (value: unknown): string | null => {
  if (!(typeof value === 'string' || value instanceof Date)) return null;
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};

const sanitizeUnifiedRlShadowFeedback = (value: unknown): {
  supplied: boolean;
  valid: boolean;
  value?: UnifiedRlShadowFeedback;
} => {
  if (value === undefined) return { supplied: false, valid: true };
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return { supplied: true, valid: false };
  }
  const raw = recordValue(value);
  const samples = strictInteger(raw.samples, 0, 1_000);
  const wins = strictInteger(raw.wins, 0, 1_000);
  const losses = strictInteger(raw.losses, 0, 1_000);
  const meanPolicyReward = strictMetric(raw.meanPolicyReward, -2, 2);
  const cumulativePolicyReward = strictMetric(raw.cumulativePolicyReward, -2_000, 2_000);
  const meanAdvantage = strictMetric(raw.meanAdvantage, -4, 4);
  const positiveAdvantageRate = strictMetric(raw.positiveAdvantageRate, 0, 1);
  const maxDrawdown = strictMetric(raw.maxDrawdown, 0, 4_000);
  const latestAvailableAt = raw.latestAvailableAt === null
    ? null
    : isoTimestamp(raw.latestAvailableAt);
  const stage = (unifiedRlFeedbackStages as readonly string[]).includes(String(raw.stage))
    ? String(raw.stage) as UnifiedRlFeedbackStage
    : null;
  if (samples === null || wins === null || losses === null
    || meanPolicyReward === null || cumulativePolicyReward === null
    || meanAdvantage === null || positiveAdvantageRate === null
    || maxDrawdown === null || stage === null
    || wins + losses > samples
    || (samples > 0 && latestAvailableAt === null)
    || (samples === 0 && (wins !== 0 || losses !== 0 || latestAvailableAt !== null
      || meanPolicyReward !== 0 || cumulativePolicyReward !== 0 || meanAdvantage !== 0
      || positiveAdvantageRate !== 0 || maxDrawdown !== 0))
    || (stage === 'bootstrap_blend' && samples < 30)
    || (stage === 'progressive_blend' && samples < 75)) {
    return { supplied: true, valid: false };
  }
  const aggregateTolerance = Math.max(1e-6, samples * 1e-7);
  if (Math.abs((meanPolicyReward * samples) - cumulativePolicyReward) > aggregateTolerance) {
    return { supplied: true, valid: false };
  }
  return {
    supplied: true,
    valid: true,
    value: {
      samples,
      wins,
      losses,
      meanPolicyReward: roundedRlMetric(meanPolicyReward),
      cumulativePolicyReward: roundedRlMetric(cumulativePolicyReward),
      meanAdvantage: roundedRlMetric(meanAdvantage),
      positiveAdvantageRate: roundedRlMetric(positiveAdvantageRate),
      maxDrawdown: roundedRlMetric(maxDrawdown),
      latestAvailableAt,
      stage
    }
  };
};

/** Entry-flat counterfactual: position-management actions keep exposure at zero. */
export function unifiedRlEntryReward(
  action: unknown,
  marketReturnValue: unknown,
  transactionCostValue: unknown
): number | null {
  if (!(unifiedRlActions as readonly string[]).includes(String(action))) return null;
  const marketReturn = finiteNumber(marketReturnValue);
  const transactionCost = finiteNumber(transactionCostValue);
  if (marketReturn === null || transactionCost === null || transactionCost < 0 || transactionCost > 1) return null;
  if (action === 'hold' || action === 'target_flat' || action === 'reduce_half') return 0;
  const boundedMarketReturn = Math.max(-1, Math.min(1, marketReturn));
  return action === 'target_long'
    ? boundedMarketReturn - transactionCost
    : -boundedMarketReturn - transactionCost;
}

function unifiedDecisionActionAsRlAction(action: unknown): string | null {
  if (action === 'buy') return 'target_long';
  if (action === 'sell') return 'target_short';
  if (action === 'no_trade' || action === 'abstain' || action === 'hold') {
    return 'target_flat';
  }
  return null;
}

export function buildUnifiedRlShadowFeedback(
  rows: readonly RecordDocument[],
  requestedPolicyVersion: string,
  requestedSymbol: string,
  requestedLimit: number
): Record<string, unknown> {
  const policyVersion = boundedRlIdentifier(requestedPolicyVersion) ?? '';
  const symbol = requestedSymbol.trim().toUpperCase();
  const windowLimit = Math.max(1, Math.min(1_000, Math.trunc(requestedLimit) || 250));
  const byDecision = new Map<string, {
    availableAt: string;
    policyReward: number;
    advantage: number;
    action: string;
    source: 'closed_demo_trade' | 'mature_counterfactual';
    session: string;
  }>();
  for (const row of rows) {
    const decisionKey = boundedRlIdentifier(row.decisionKey, 256);
    if (!decisionKey || row.policyVersion !== policyVersion
      || row.decisionSymbol !== symbol || row.experienceSymbol !== symbol) continue;
    const availableAt = isoTimestamp(row.maturedAt ?? row.closedAt);
    const actualCost = finiteNumber(row.actualCostReturn);
    const totalCost = finiteNumber(row.totalCostReturn);
    const cost = actualCost !== null && actualCost >= 0 && actualCost <= 1
      ? actualCost
      : totalCost;
    if (availableAt === null || cost === null) continue;
    const policyRewardValue = unifiedRlEntryReward(row.action, row.marketReturn, cost);
    if (policyRewardValue === null) continue;
    const suppliedBaselineReward = finiteNumber(row.baselineReward);
    const counterfactualBaselineAction = unifiedDecisionActionAsRlAction(row.baselineAction);
    const counterfactualBaselineReward = counterfactualBaselineAction === null
      ? null
      : unifiedRlEntryReward(counterfactualBaselineAction, row.marketReturn, cost);
    const baselineRewardValue = suppliedBaselineReward ?? counterfactualBaselineReward;
    if (baselineRewardValue === null) continue;
    const policyReward = Math.max(-2, Math.min(2, policyRewardValue));
    const baselineReward = Math.max(-2, Math.min(2, baselineRewardValue));
    const source = row.evidenceSource === 'mature_counterfactual'
      ? 'mature_counterfactual' as const
      : 'closed_demo_trade' as const;
    const session = typeof row.session === 'string' && row.session.trim()
      ? row.session.trim().toLowerCase().slice(0, 32)
      : 'unknown';
    const next = {
      availableAt,
      policyReward,
      advantage: Math.max(-4, Math.min(4, policyReward - baselineReward)),
      action: String(row.action),
      source,
      session
    };
    const previous = byDecision.get(decisionKey);
    if (!previous || Date.parse(next.availableAt) >= Date.parse(previous.availableAt)) {
      byDecision.set(decisionKey, next);
    }
  }
  const window = [...byDecision.values()]
    .sort((left, right) => Date.parse(left.availableAt) - Date.parse(right.availableAt))
    .slice(-windowLimit);
  const samples = window.length;
  const wins = window.filter((row) => row.policyReward > 0).length;
  const losses = window.filter((row) => row.policyReward < 0).length;
  const cumulativePolicyReward = window.reduce((sum, row) => sum + row.policyReward, 0);
  const meanPolicyReward = samples ? cumulativePolicyReward / samples : 0;
  const meanAdvantage = samples
    ? window.reduce((sum, row) => sum + row.advantage, 0) / samples
    : 0;
  const positiveAdvantageRate = samples
    ? window.filter((row) => row.advantage > 0).length / samples
    : 0;
  let cumulative = 0;
  let peak = 0;
  let maxDrawdown = 0;
  for (const row of window) {
    cumulative += row.policyReward;
    peak = Math.max(peak, cumulative);
    maxDrawdown = Math.max(maxDrawdown, peak - cumulative);
  }
  cumulative = 0;
  const rewardSeries = window.map((row) => {
    const previous = cumulative;
    cumulative += row.policyReward;
    return {
      availableAt: row.availableAt,
      policyReward: roundedRlMetric(row.policyReward),
      advantage: roundedRlMetric(row.advantage),
      cumulativePolicyReward: roundedRlMetric(cumulative),
      action: row.action,
      source: row.source,
      session: row.session,
      previousCumulativePolicyReward: roundedRlMetric(previous)
    };
  });
  const sessionPerformance = [...new Set(window.map((row) => row.session))]
    .sort()
    .map((session) => {
      const rows = window.filter((row) => row.session === session);
      return {
        session,
        samples: rows.length,
        meanPolicyReward: roundedRlMetric(
          rows.reduce((sum, row) => sum + row.policyReward, 0) / Math.max(1, rows.length)
        ),
        meanAdvantage: roundedRlMetric(
          rows.reduce((sum, row) => sum + row.advantage, 0) / Math.max(1, rows.length)
        ),
        positiveAdvantageRate: roundedRlMetric(
          rows.filter((row) => row.advantage > 0).length / Math.max(1, rows.length)
        )
      };
    });
  const positiveCore = meanPolicyReward > 0 && meanAdvantage >= 0;
  const stage: UnifiedRlFeedbackStage = positiveCore
    && samples >= 75 && positiveAdvantageRate >= .52 && maxDrawdown <= .08
    ? 'progressive_blend'
    : positiveCore && samples >= 30 && positiveAdvantageRate >= .5 && maxDrawdown <= .1
      ? 'bootstrap_blend'
      : 'shadow';
  return {
    policyVersion,
    symbol,
    windowLimit,
    samples,
    wins,
    losses,
    meanPolicyReward: roundedRlMetric(meanPolicyReward),
    cumulativePolicyReward: roundedRlMetric(cumulativePolicyReward),
    meanAdvantage: roundedRlMetric(meanAdvantage),
    positiveAdvantageRate: roundedRlMetric(positiveAdvantageRate),
    maxDrawdown: roundedRlMetric(maxDrawdown),
    latestAvailableAt: window.at(-1)?.availableAt ?? null,
    stage,
    insufficientSamples: samples < 30,
    actualTradeSamples: window.filter((row) => row.source === 'closed_demo_trade').length,
    counterfactualSamples: window.filter((row) => row.source === 'mature_counterfactual').length,
    rewardSeries,
    sessionPerformance
  };
}

/**
 * Persist the RL contribution as bounded, advisory evidence inside the one
 * Unified decision.  This function deliberately never grants execution
 * authority.  A rejected policy, a failed quality gate, or any state/feature
 * contract mismatch forces the effective weight to zero even if a caller
 * asks for a non-zero influence.
 */
export function sanitizeUnifiedRlPolicyEvidence(
  value: unknown,
  expected: {
    stateVersion: string;
    featureCount: number;
    featureSetHash: string | null;
    demoInfluenceAllowed?: boolean;
  }
): Record<string, unknown> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  const raw = recordValue(value);
  const policyVersion = boundedRlIdentifier(raw.policyVersion);
  const hybridPolicyVersion = boundedRlIdentifier(raw.hybridPolicyVersion);
  const algorithm = ['ppo', 'dqn'].includes(String(raw.algorithm).toLowerCase())
    ? String(raw.algorithm).toLowerCase()
    : 'unknown';
  const status = [
    'evaluated',
    'approved_for_research',
    'rejected',
    'unavailable'
  ].includes(String(raw.status))
    ? String(raw.status)
    : 'unavailable';
  const compatibility = [
    'compatible',
    'state_mismatch',
    'feature_mismatch',
    'contract_mismatch',
    'mismatch',
    'policy_rejected',
    'quality_gate_failed',
    'error',
    'unavailable'
  ].includes(String(raw.compatibility))
    ? String(raw.compatibility)
    : 'unavailable';
  const action = (unifiedRlActions as readonly string[]).includes(String(raw.action))
    ? String(raw.action)
    : 'hold';
  const expectedActionIndex = unifiedRlActions.indexOf(action as typeof unifiedRlActions[number]);
  const suppliedActionIndex = finiteNumber(raw.actionIndex);
  const actionContractMatched = suppliedActionIndex !== null
    && Number.isInteger(suppliedActionIndex)
    && suppliedActionIndex === expectedActionIndex;
  const rawProbabilities = recordValue(raw.probabilities);
  const probabilityKeys = Object.keys(rawProbabilities).sort();
  const expectedProbabilityKeys = [...unifiedRlActions].sort();
  const probabilityValues = Object.fromEntries(unifiedRlActions.map((name) => [
    name,
    Math.max(0, Math.min(1, finiteNumber(rawProbabilities[name]) ?? 0))
  ]));
  const probabilityTotal = Object.values(probabilityValues).reduce((sum, item) => sum + item, 0);
  const probabilityContractMatched = probabilityKeys.length === expectedProbabilityKeys.length
    && probabilityKeys.every((key, index) => key === expectedProbabilityKeys[index])
    && Math.abs(probabilityTotal - 1) <= 1e-4;
  const probabilities = probabilityContractMatched
    ? probabilityValues
    : Object.fromEntries(unifiedRlActions.map((name, index) => [
        name,
        index === expectedActionIndex ? 1 : 0
      ]));
  const threeClassProbabilities = (sourceValue: unknown): {
    value: Record<'buy' | 'flat' | 'sell', number>;
    valid: boolean;
  } => {
    const source = recordValue(sourceValue);
    const keys = Object.keys(source).sort();
    const expectedKeys = ['buy', 'flat', 'sell'];
    const value = {
      buy: Math.max(0, Math.min(1, finiteNumber(source.buy) ?? 0)),
      flat: Math.max(0, Math.min(1, finiteNumber(source.flat) ?? 0)),
      sell: Math.max(0, Math.min(1, finiteNumber(source.sell) ?? 0))
    };
    const total = value.buy + value.flat + value.sell;
    const valid = keys.length === expectedKeys.length
      && keys.every((key, index) => key === expectedKeys[index])
      && Math.abs(total - 1) <= 1e-4;
    return {
      value: valid ? value : { buy: 0, flat: 1, sell: 0 },
      valid
    };
  };
  const baselineProbabilities = threeClassProbabilities(raw.baselineProbabilities);
  const blendedProbabilities = threeClassProbabilities(raw.blendedProbabilities);
  const stateVersion = boundedRlIdentifier(raw.stateVersion, 160);
  const featureSetVersion = boundedRlIdentifier(raw.featureSetVersion, 160);
  const actionContractVersion = boundedRlIdentifier(raw.actionContractVersion, 160);
  const featureSetHash = typeof raw.featureSetHash === 'string'
    && /^[a-f0-9]{64}$/.test(raw.featureSetHash)
    ? raw.featureSetHash
    : null;
  const suppliedFeatureCount = finiteNumber(raw.featureCount);
  const featureCount = suppliedFeatureCount !== null
    ? Math.max(0, Math.min(512, Math.trunc(suppliedFeatureCount)))
    : 0;
  const stateContractMatched = stateVersion === expected.stateVersion;
  const versionContractMatched = featureSetVersion === expected.stateVersion
    && actionContractVersion === 'target-position-5-v1';
  const featureContractMatched = featureCount === expected.featureCount
    && expected.featureCount > 0
    && featureSetHash !== null
    && expected.featureSetHash !== null
    && featureSetHash === expected.featureSetHash;
  const declaredContractMatched = raw.contractMatched === true;
  const declaredAdvisoryBoundary = raw.advisoryOnly === true
    && raw.executionAuthority !== true;
  const qualityGatePassed = raw.qualityGatePassed === true;
  const statusEligible = status === 'evaluated' || status === 'approved_for_research';
  const compatible = compatibility === 'compatible';
  const baseContractMatched = declaredContractMatched
    && stateContractMatched
    && featureContractMatched
    && versionContractMatched
    && actionContractMatched
    && probabilityContractMatched
    && baselineProbabilities.valid
    && blendedProbabilities.valid;
  const requestedWeightValue = finiteNumber(raw.requestedWeight);
  const suppliedEffectiveWeightValue = finiteNumber(raw.effectiveWeight);
  const requestedWeight = Math.max(
    0,
    Math.min(1, requestedWeightValue ?? suppliedEffectiveWeightValue ?? 0)
  );
  const suppliedEffectiveWeight = Math.max(
    0,
    Math.min(1, suppliedEffectiveWeightValue ?? requestedWeight)
  );
  const maximumEffectiveWeight = .15;
  const requestedMaximumWeight = finiteNumber(raw.maximumWeight);
  const maximumWeight = Math.max(
    0,
    Math.min(maximumEffectiveWeight, requestedMaximumWeight ?? maximumEffectiveWeight)
  );
  const influenceStage = ['shadow', 'bootstrap_blend', 'progressive_blend'].includes(String(raw.influenceStage))
    ? String(raw.influenceStage)
    : 'shadow';
  const influenceStageEnabled = influenceStage === 'bootstrap_blend'
    || influenceStage === 'progressive_blend';
  const shadowFeedback = sanitizeUnifiedRlShadowFeedback(raw.shadowFeedback);
  const feedbackRequired = influenceStageEnabled
    || requestedWeight > 0
    || suppliedEffectiveWeight > 0;
  const shadowFeedbackStageMatched = !shadowFeedback.supplied
    || (shadowFeedback.valid && shadowFeedback.value?.stage === influenceStage);
  const feedbackTierWeight = Math.min(maximumEffectiveWeight, Math.max(
    requestedWeight,
    suppliedEffectiveWeight,
    influenceStage === 'bootstrap_blend' ? .05 : influenceStage === 'progressive_blend' ? .10 : 0
  ));
  const feedbackValue = shadowFeedback.value;
  const shadowFeedbackTierMatched = feedbackTierWeight <= 0
    || (feedbackValue !== undefined
      && feedbackValue.meanPolicyReward > 0
      && feedbackValue.meanAdvantage >= 0
      && (feedbackTierWeight > .10
        ? feedbackValue.samples >= 150
          && feedbackValue.positiveAdvantageRate >= .55
          && feedbackValue.maxDrawdown <= .06
        : feedbackTierWeight > .05
          ? feedbackValue.samples >= 75
            && feedbackValue.positiveAdvantageRate >= .52
            && feedbackValue.maxDrawdown <= .08
          : feedbackValue.samples >= 30
            && feedbackValue.positiveAdvantageRate >= .50
            && feedbackValue.maxDrawdown <= .10));
  const shadowFeedbackContractMatched = (!feedbackRequired && !shadowFeedback.supplied)
    || (shadowFeedback.supplied
      && shadowFeedback.valid
      && shadowFeedbackStageMatched
      && shadowFeedbackTierMatched);
  const contractMatched = baseContractMatched && shadowFeedbackContractMatched;
  const mayInfluence = Boolean(policyVersion)
    && algorithm !== 'unknown'
    && statusEligible
    && qualityGatePassed
    && compatible
    && contractMatched
    && declaredAdvisoryBoundary
    && influenceStageEnabled
    && expected.demoInfluenceAllowed === true;
  const effectiveWeight = mayInfluence
    ? Math.min(maximumEffectiveWeight, maximumWeight, requestedWeight, suppliedEffectiveWeight)
    : 0;
  const reasons = boundedRlReasonCodes(raw.reasons);
  if (!statusEligible) reasons.push(status === 'rejected' ? 'RL_POLICY_REJECTED' : 'RL_POLICY_UNAVAILABLE');
  if (!qualityGatePassed) reasons.push('RL_POLICY_QUALITY_GATE_FAILED');
  if (!stateContractMatched) reasons.push('RL_POLICY_STATE_MISMATCH');
  if (!featureContractMatched) reasons.push('RL_POLICY_FEATURE_CONTRACT_MISMATCH');
  if (!versionContractMatched
    || !actionContractMatched
    || !probabilityContractMatched
    || !baselineProbabilities.valid
    || !blendedProbabilities.valid
    || !declaredContractMatched) {
    reasons.push('RL_POLICY_INPUT_CONTRACT_MISMATCH');
  }
  if (!compatible) reasons.push('RL_POLICY_NOT_COMPATIBLE');
  if (!declaredAdvisoryBoundary) reasons.push('RL_POLICY_ADVISORY_BOUNDARY_INVALID');
  if (!influenceStageEnabled && (requestedWeight > 0 || suppliedEffectiveWeight > 0)) {
    reasons.push('RL_POLICY_SHADOW_STAGE_WEIGHT_FORCED_ZERO');
  }
  if (feedbackRequired && !shadowFeedback.supplied) {
    reasons.push('RL_POLICY_SHADOW_FEEDBACK_REQUIRED');
  } else if (shadowFeedback.supplied && !shadowFeedback.valid) {
    reasons.push('RL_POLICY_SHADOW_FEEDBACK_MALFORMED');
  } else if (shadowFeedback.supplied && !shadowFeedbackStageMatched) {
    reasons.push('RL_POLICY_SHADOW_FEEDBACK_STAGE_MISMATCH');
  } else if (shadowFeedback.supplied && !shadowFeedbackTierMatched) {
    reasons.push('RL_POLICY_SHADOW_FEEDBACK_TIER_NOT_MET');
  }
  if (expected.demoInfluenceAllowed !== true) reasons.push('RL_POLICY_DEMO_INFLUENCE_NOT_ALLOWED');
  if ((raw.requestedWeight !== undefined && requestedWeightValue === null)
    || (raw.effectiveWeight !== undefined && suppliedEffectiveWeightValue === null)) {
    reasons.push('RL_POLICY_WEIGHT_MALFORMED');
  }
  if ((requestedWeightValue ?? 0) > maximumEffectiveWeight
    || (suppliedEffectiveWeightValue ?? 0) > maximumEffectiveWeight
    || (requestedMaximumWeight ?? 0) > maximumEffectiveWeight) {
    reasons.push('RL_POLICY_WEIGHT_CAPPED');
  }
  if (!mayInfluence && (requestedWeight > 0 || suppliedEffectiveWeight > 0)) {
    reasons.push('RL_POLICY_WEIGHT_FORCED_ZERO');
  }
  const confidence = Math.max(0, Math.min(1, finiteNumber(raw.confidence) ?? 0));
  return {
    schemaVersion: 'unified-rl-policy-evidence-v1',
    hybridPolicyVersion,
    policyVersion,
    algorithm,
    status,
    stateVersion,
    featureSetVersion,
    featureSetHash,
    featureCount,
    actionContractVersion,
    action,
    actionIndex: expectedActionIndex,
    probabilities,
    baselineProbabilities: baselineProbabilities.value,
    blendedProbabilities: blendedProbabilities.value,
    confidence,
    alignment: boundedRlIdentifier(raw.alignment, 80) ?? 'neutral',
    contractMatched,
    compatibility,
    qualityGatePassed,
    influenceStage,
    requestedWeight,
    effectiveWeight,
    maximumEffectiveWeight,
    maximumWeight,
    demoOnly: true,
    advisoryOnly: true,
    executionAuthority: false,
    ...(shadowFeedback.valid && shadowFeedback.value
      ? { shadowFeedback: shadowFeedback.value }
      : {}),
    reasons: [...new Set(reasons)].slice(0, 24)
  };
}

const expertBlendActions = ['buy', 'sell', 'no_trade', 'waiting', 'abstain'] as const;

/**
 * Fail-closed audit contract for bounded external expert influence. This only
 * records a contribution inside the single Unified coordinator; it never
 * creates a second order authority.
 */
export function sanitizeExpertBlend(
  value: unknown,
  expected: { timestamp: Date; demoInfluenceAllowed: boolean }
): Record<string, unknown> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  const raw = recordValue(value);
  const text = (candidate: unknown, maximum = 200): string | null => {
    const resolved = String(candidate ?? '').trim();
    return resolved && resolved.length <= maximum && /^[A-Za-z0-9_.:+/-]+$/.test(resolved)
      ? resolved
      : null;
  };
  const probabilities = (candidate: unknown) => {
    const source = recordValue(candidate);
    const buy = finiteNumber(source.buy ?? source['1']);
    const flat = finiteNumber(source.flat ?? source['0']);
    const sell = finiteNumber(source.sell ?? source['-1']);
    const total = (buy ?? 0) + (flat ?? 0) + (sell ?? 0);
    const valid = buy !== null && flat !== null && sell !== null
      && buy >= 0 && flat >= 0 && sell >= 0
      && buy <= 1 && flat <= 1 && sell <= 1
      && Math.abs(total - 1) <= 1e-4;
    return {
      valid,
      value: valid
        ? { buy: buy! / total, flat: flat! / total, sell: sell! / total }
        : { buy: 0, flat: 1, sell: 0 }
    };
  };
  const decision = (candidate: unknown) =>
    (expertBlendActions as readonly string[]).includes(String(candidate))
      ? String(candidate)
      : 'no_trade';
  const snapshot = (candidate: unknown) => {
    const source = recordValue(candidate);
    const resolvedProbabilities = probabilities(source.probabilities);
    return {
      valid: resolvedProbabilities.valid,
      value: {
        probabilities: resolvedProbabilities.value,
        action: decision(source.action),
        edgeR: Math.max(-20, Math.min(20, finiteNumber(source.edgeR) ?? 0))
      }
    };
  };
  const baseline = snapshot(raw.baseline ?? raw.before);
  const final = snapshot(raw.final ?? raw.after);
  const timestamp = new Date(String(raw.timestamp ?? ''));
  const timestampMatched = Number.isFinite(timestamp.getTime())
    && timestamp.getTime() === expected.timestamp.getTime();
  const reasons = [
    ...boundedRlReasonCodes(raw.reasons),
    ...boundedRlReasonCodes(raw.statusReasons)
  ];
  const sourceModelVersions = (Array.isArray(raw.sourceModelVersions)
    ? raw.sourceModelVersions
    : []).flatMap((item) => {
      const version = text(item, 240);
      return version ? [version] : [];
    }).slice(0, 32);
  let malformedWeight = false;
  let malformedEvidence = false;
  const boundedWeight = (candidate: unknown, maximum = .15): number => {
    const parsed = finiteNumber(candidate);
    if (parsed === null || parsed < 0 || parsed > maximum) malformedWeight = true;
    return Math.max(0, Math.min(maximum, parsed ?? 0));
  };
  type BlendExpert = Record<string, unknown> & { effectiveWeight: number };
  type BlendHorizon = {
    horizon: string;
    totalWeight: number;
    experts: BlendExpert[];
  };
  const perHorizon: BlendHorizon[] = (Array.isArray(raw.perHorizon) ? raw.perHorizon : [])
    .slice(0, 3)
    .flatMap((item) => {
      const source = recordValue(item);
      const horizon = text(source.horizon, 16);
      if (!horizon || !['5m', '15m', '30m'].includes(horizon)) return [];
      const rawExperts: unknown[] = Array.isArray(source.experts)
        ? source.experts
        : Array.isArray(source.perExpert)
          ? source.perExpert
          : [];
      const experts: BlendExpert[] = rawExperts.slice(0, 16).flatMap((expertValue: unknown) => {
          const expert = recordValue(expertValue);
          const expertId = text(expert.expertId, 120);
          const modelVersion = text(expert.modelVersion, 240);
          const rawProbabilities = probabilities(
            expert.rawProbabilities ?? expert.probabilities
          );
          if (!expertId || !modelVersion || !rawProbabilities.valid) return [];
          const evidence = recordValue(expert.evidence);
          const routerWeight = boundedWeight(expert.routerWeight, 1);
          const effectiveWeight = boundedWeight(expert.effectiveWeight);
          const evidenceStatus = text(evidence.status, 100);
          const maturePredictions = Math.max(
            0,
            Math.trunc(finiteNumber(evidence.maturePredictions) ?? 0)
          );
          const independentDays = Math.max(
            0,
            Math.trunc(finiteNumber(evidence.independentDays) ?? 0)
          );
          const lastEvidenceAt = isoTimestamp(evidence.lastEvidenceAt);
          if (
            effectiveWeight > 0
            && (!evidenceStatus || maturePredictions < 1 || independentDays < 1
              || lastEvidenceAt === null || routerWeight <= 0)
          ) malformedEvidence = true;
          return [{
            expertId,
            modelVersion,
            algorithm: text(expert.algorithm, 120),
            horizon,
            rawProbabilities: rawProbabilities.value,
            routerWeight,
            effectiveWeight,
            evidence: {
              status: evidenceStatus,
              maturePredictions,
              activePredictions: Math.max(0, Math.trunc(finiteNumber(evidence.activePredictions) ?? 0)),
              independentDays,
              activeHitRate: Math.max(0, Math.min(1, finiteNumber(evidence.activeHitRate) ?? 0)),
              netDirectionalReturn: Math.max(-100, Math.min(100, finiteNumber(evidence.netDirectionalReturn) ?? 0)),
              lastEvidenceAt,
              reasons: boundedRlReasonCodes(evidence.reasons)
            },
            reasons: boundedRlReasonCodes(expert.reasons)
          }];
        });
      const horizonWeight = boundedWeight(source.totalWeight);
      const expertWeight = experts.reduce(
        (sum, expert) => sum + expert.effectiveWeight,
        0
      );
      if (Math.abs(horizonWeight - expertWeight) > 1e-6) malformedWeight = true;
      return [{
        horizon,
        totalWeight: horizonWeight,
        experts
      }];
    });
  const totalWeight = boundedWeight(raw.totalWeight);
  const effectiveExternalWeight = boundedWeight(
    raw.effectiveExternalWeight ?? raw.totalExternalWeight
  );
  const summedEffectiveWeight = perHorizon.reduce(
    (outer, horizon) => outer + horizon.experts.reduce(
      (inner, expert) => inner + expert.effectiveWeight,
      0
    ),
    0
  );
  if (Math.abs(summedEffectiveWeight - effectiveExternalWeight) > 1e-6) {
    malformedWeight = true;
  }
  const boundaryMatched = raw.contractVersion === 'bounded-demo-expert-blend-v1'
    && (raw.schemaVersion === undefined || raw.schemaVersion === 'bounded-demo-expert-blend-v1')
    && raw.demoOnly === true
    && raw.singleCoordinator === true
    && raw.executionAuthority === false
    && expected.demoInfluenceAllowed
    && timestampMatched
    && baseline.valid
    && final.valid
    && !malformedWeight
    && !malformedEvidence;
  const applied = raw.applied === true && boundaryMatched && effectiveExternalWeight > 0;
  if (!boundaryMatched) reasons.push('EXPERT_BLEND_CONTRACT_MISMATCH');
  if (!expected.demoInfluenceAllowed) reasons.push('EXPERT_BLEND_DEMO_INFLUENCE_NOT_ALLOWED');
  if (!timestampMatched) reasons.push('EXPERT_BLEND_TIMESTAMP_MISMATCH');
  if (!baseline.valid || !final.valid) reasons.push('EXPERT_BLEND_PROBABILITY_CONTRACT_MISMATCH');
  if (malformedWeight) reasons.push('EXPERT_BLEND_WEIGHT_CONTRACT_MISMATCH');
  if (malformedEvidence) reasons.push('EXPERT_BLEND_EVIDENCE_CONTRACT_MISMATCH');
  if (raw.applied === true && !applied) reasons.push('EXPERT_BLEND_APPLIED_FORCED_FALSE');
  return {
    schemaVersion: 'bounded-demo-expert-blend-v1',
    contractVersion: 'bounded-demo-expert-blend-v1',
    timestamp: expected.timestamp.toISOString(),
    demoOnly: true,
    singleCoordinator: true,
    executionAuthority: false,
    applied,
    baseline: baseline.value,
    final: final.value,
    totalWeight: applied ? totalWeight : 0,
    effectiveExternalWeight: applied ? effectiveExternalWeight : 0,
    disagreement: Math.max(0, Math.min(1, finiteNumber(raw.disagreement) ?? 0)),
    changedAction: applied && raw.changedAction === true,
    abstain: raw.abstain === true,
    perHorizon: perHorizon.map((horizon) => ({
      ...horizon,
      totalWeight: applied ? horizon.totalWeight : 0,
      experts: horizon.experts.map((expert) => ({
        ...expert,
        effectiveWeight: applied ? expert.effectiveWeight : 0
      }))
    })),
    sourceModelVersions,
    reasons: [...new Set(reasons)].slice(0, 32)
  };
}

const unifiedFeatureSetHash = (): string => createHash('sha256')
  .update(JSON.stringify([...UNIFIED_MARKET_FEATURE_NAMES]))
  .digest('hex');

/** Compact, artifact-path-free status for the single Unified coordinator. */
export function buildUnifiedHybridPolicyStatus(
  policies: readonly RecordDocument[]
): Record<string, unknown> {
  const expectedFeatureNames = [...UNIFIED_MARKET_FEATURE_NAMES];
  const expectedHash = unifiedFeatureSetHash();
  const summaries = policies.map((policy) => {
    const training = recordValue(policy.trainingConfig);
    const featureNames = Array.isArray(training.featureNames)
      ? training.featureNames.filter((item): item is string => typeof item === 'string')
      : [];
    const featureCount = Math.max(0, Math.trunc(finiteNumber(training.featureCount) ?? featureNames.length));
    const featureHash = featureNames.length
      ? createHash('sha256').update(JSON.stringify(featureNames)).digest('hex')
      : null;
    const stateVersion = String(training.stateVersion ?? training.featureSetVersion ?? '');
    const metrics = recordValue(policy.evaluationMetrics);
    const qualityGate = recordValue(policy.qualityGate);
    const qualityGatePassed = qualityGate.passed === true
      || finiteNumber(metrics.quality_gate_passed) === 1;
    const status = String(policy.status ?? 'unavailable');
    const statusEligible = status === 'evaluated' || status === 'approved_for_research';
    const contractMatched = stateVersion === UNIFIED_MARKET_STATE_VERSION
      && featureCount === expectedFeatureNames.length
      && featureHash === expectedHash
      && training.temporalSplitContractVersion
        === rlTemporalSplitContractVersion;
    return {
      policyVersion: boundedRlIdentifier(policy.policyVersion),
      algorithm: ['ppo', 'dqn'].includes(String(policy.algorithm).toLowerCase())
        ? String(policy.algorithm).toLowerCase()
        : 'unknown',
      status,
      createdAt: policy.createdAt ?? null,
      symbol: boundedRlIdentifier(training.symbol, 24),
      timeframe: boundedRlIdentifier(training.timeframe, 12),
      stateVersion: stateVersion || null,
      featureCount,
      featureSetHash: featureHash,
      qualityGatePassed,
      contractMatched,
      compatible: statusEligible && qualityGatePassed && contractMatched,
      compatibilityReasons: [
        ...(!statusEligible ? ['RL_POLICY_STATUS_NOT_ELIGIBLE'] : []),
        ...(!qualityGatePassed ? ['RL_POLICY_QUALITY_GATE_FAILED'] : []),
        ...(stateVersion !== UNIFIED_MARKET_STATE_VERSION ? ['RL_POLICY_STATE_MISMATCH'] : []),
        ...(featureCount !== expectedFeatureNames.length || featureHash !== expectedHash
          ? ['RL_POLICY_FEATURE_CONTRACT_MISMATCH']
          : []),
        ...(training.temporalSplitContractVersion !== rlTemporalSplitContractVersion
          ? ['RL_POLICY_LOCKED_HOLDOUT_CONTRACT_MISMATCH']
          : [])
      ]
    };
  });
  const compatible = summaries.find((policy) => policy.compatible === true) ?? null;
  return {
    schemaVersion: 'unified-hybrid-policy-status-v1',
    architecture: 'unified-supervised-alpha-plus-rl-advisor-v1',
    singleCoordinator: true,
    coordinator: 'unified_market_inference',
    executionStrategy: 'unified_candidate',
    independentRlExecutor: false,
    rlRole: 'decision_advisory_only',
    influenceStage: 'shadow',
    advisoryOnly: true,
    executionAuthority: false,
    demoOnly: true,
    progressiveDemoInfluence: {
      enabledWhenCompatible: true,
      initialWeight: .05,
      maximumEffectiveWeight: .15,
      liveAllowed: false
    },
    expectedStateVersion: UNIFIED_MARKET_STATE_VERSION,
    expectedFeatureCount: expectedFeatureNames.length,
    expectedFeatureSetHash: expectedHash,
    latestPolicy: summaries[0] ?? null,
    compatiblePolicy: compatible
  };
}

const sanitizeAdaptiveRouter = (value: unknown): Record<string, unknown> => {
  const raw = recordValue(value);
  const horizons = ['5', '15', '30'] as const;
  const weights = recordValue(raw.weights);
  const baseWeights = recordValue(raw.baseWeights);
  const rawEvidence = recordValue(raw.evidence);
  const cleanWeights = (source: Record<string, unknown>) =>
    Object.fromEntries(horizons.map((horizon) => [
      horizon,
      Math.max(0, Math.min(1, finiteNumber(source[horizon]) ?? 0))
    ]));
  const evidence = Object.fromEntries(horizons.map((horizon) => {
    const source = recordValue(rawEvidence[horizon]);
    return [horizon, {
      activeSamples: Math.max(0, Math.trunc(finiteNumber(source.activeSamples) ?? 0)),
      reliability: Math.max(0, Math.min(1, finiteNumber(source.reliability) ?? 0)),
      utility: Math.max(-1, Math.min(1, finiteNumber(source.utility) ?? 0)),
      multiplier: Math.max(0, Math.min(10, finiteNumber(source.multiplier) ?? 1)),
      fresh: source.fresh === true,
      current: source.current === true,
      independentDecisions: Math.max(
        0,
        Math.trunc(finiteNumber(source.independentDecisions) ?? 0)
      ),
      independentDays: Math.max(
        0,
        Math.trunc(finiteNumber(source.independentDays) ?? 0)
      ),
      evidenceWindow: ['day_week_month_blend', 'lifetime', 'none'].includes(String(source.evidenceWindow))
        ? String(source.evidenceWindow)
        : 'none'
    }];
  }));
  return {
    schemaVersion: raw.schemaVersion === 'adaptive-horizon-router-v1'
      ? raw.schemaVersion
      : 'adaptive-horizon-router-v1',
    regime: ['trend', 'range', 'high_volatility', 'low_volatility', 'unknown'].includes(String(raw.regime))
      ? String(raw.regime)
      : 'unknown',
    weights: cleanWeights(weights),
    baseWeights: cleanWeights(baseWeights),
    evidence,
    adaptive: raw.adaptive === true,
    reason: raw.reason === 'ADAPTIVE_FEEDBACK_APPLIED'
      ? raw.reason
      : 'BASE_REGIME_WEIGHTS_ONLY'
  };
};

const sanitizeFactorCalibration = (value: unknown): Record<string, unknown> => {
  const raw = recordValue(value);
  const probability = (key: string) => Math.max(
    0,
    Math.min(1, finiteNumber(raw[key]) ?? 0)
  );
  const signed = (key: string) => Math.max(
    -1,
    Math.min(1, finiteNumber(raw[key]) ?? 0)
  );
  const allowedReasons = new Set([
    'CALIBRATION_APPLIED',
    'CALIBRATION_DISABLED',
    'SESSION_EVIDENCE_NOT_READY',
    'DIRECTIONAL_MASS_UNAVAILABLE',
    'NO_ELIGIBLE_FACTORS'
  ]);
  const contributions = Array.isArray(raw.contributions)
    ? raw.contributions.slice(0, 32).map((item) => {
        const source = recordValue(item);
        return {
          factor: String(source.factor ?? '')
            .replace(/[^A-Za-z0-9_.:-]/g, '')
            .slice(0, 80),
          buyValue: Math.max(-1, Math.min(1, finiteNumber(source.buyValue) ?? 0)),
          sellValue: Math.max(-1, Math.min(1, finiteNumber(source.sellValue) ?? 0)),
          evidenceScore: Math.max(-100, Math.min(100, finiteNumber(source.evidenceScore) ?? 0)),
          reliability: Math.max(0, Math.min(1, finiteNumber(source.reliability) ?? 0)),
          contribution: Math.max(-10, Math.min(10, finiteNumber(source.contribution) ?? 0))
        };
      }).filter((item) => item.factor.length > 0)
    : [];
  return {
    schemaVersion: 'adaptive-factor-calibrator-v1',
    applied: raw.applied === true,
    reason: allowedReasons.has(String(raw.reason))
      ? String(raw.reason)
      : 'CALIBRATION_DISABLED',
    session: String(raw.session ?? 'off_session')
      .replace(/[^A-Za-z0-9_.:-]/g, '')
      .slice(0, 40) || 'off_session',
    buyProbability: probability('buyProbability'),
    sellProbability: probability('sellProbability'),
    directionalMass: probability('directionalMass'),
    rawConditionalBuy: probability('rawConditionalBuy'),
    calibratedConditionalBuy: probability('calibratedConditionalBuy'),
    conditionalShift: signed('conditionalShift'),
    evidenceSamples: Math.max(0, Math.trunc(finiteNumber(raw.evidenceSamples) ?? 0)),
    independentDays: Math.max(0, Math.trunc(finiteNumber(raw.independentDays) ?? 0)),
    contributions
  };
};

const sanitizeNumericEventContext = (value: unknown): Record<string, unknown> => {
  const raw = recordValue(value);
  const history = recordValue(raw.historical);
  const numeric = (source: Record<string, unknown>, key: string, minimum = -1, maximum = 1) =>
    Math.max(minimum, Math.min(maximum, finiteNumber(source[key]) ?? 0));
  const eventTypeId = typeof raw.eventTypeId === 'string'
    ? raw.eventTypeId.trim().slice(0, 160)
    : '';
  return {
    schemaVersion: 'numeric-economic-event-v1',
    quality: typeof raw.quality === 'string' ? raw.quality.trim().slice(0, 40) : 'missing',
    eventTypeId: eventTypeId || null,
    phase: [
      'missing', 'pre_release_5m', 'pre_release_15m', 'pre_release_60m',
      'post_release_5m', 'post_release_15m', 'post_release_60m', 'quiet'
    ].includes(String(raw.phase)) ? String(raw.phase) : 'missing',
    blackout: raw.blackout === true,
    actualKnown: raw.actualKnown === true,
    minutesSinceReleaseNormalized: numeric(raw, 'minutesSinceReleaseNormalized', 0, 1),
    surpriseDirectional: numeric(raw, 'surpriseDirectional'),
    surpriseMagnitude: numeric(raw, 'surpriseMagnitude', 0, 1),
    revisionDirectional: numeric(raw, 'revisionDirectional'),
    actualRevisionDirectional: numeric(raw, 'actualRevisionDirectional'),
    importance: numeric(raw, 'importance', 0, 1),
    sourceConflict: raw.sourceConflict === true,
    dataQuality: numeric(raw, 'dataQuality', 0, 1),
    historical: {
      meanMove5m: numeric(history, 'meanMove5m'),
      hitRate5m: numeric(history, 'hitRate5m', 0, 1),
      absoluteMove5m: numeric(history, 'absoluteMove5m', 0, 1),
      sampleConfidence: numeric(history, 'sampleConfidence', 0, 1),
      meanMove15m: numeric(history, 'meanMove15m'),
      hitRate15m: numeric(history, 'hitRate15m', 0, 1)
    },
    directionalSupport: numeric(raw, 'directionalSupport')
  };
};
const normalizedUnifiedDecisionCore = (value: string): string =>
  value
    .replace(/^unified:/, '')
    .replace(/:(learning_canary|candidate_demo|candidate_paper|candidate_shadow|waiting)$/, '');
const feedbackEdgeReturn = (metadata: unknown): number => {
  if (!metadata || typeof metadata !== 'object') return 0;
  const values = metadata as Record<string, unknown>;
  return Math.max(
    0,
    finiteNumber(values.edgeReturn)
      ?? finiteNumber(values.estimatedTotalCostReturn)
      ?? finiteNumber(values.transactionCostReturn)
      ?? finiteNumber(values.transactionCost)
      ?? 0
  );
};
const cleanMetrics = (value: unknown): Record<string, number> => {
  if (!value || typeof value !== 'object') return {};
  return Object.fromEntries(Object.entries(value as Record<string, unknown>).filter((entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1])));
};
export const cleanPromotionGate = (value: unknown): Record<string, unknown> => {
  const gate = recordValue(value);
  const contractVersion = typeof gate.contractVersion === 'string'
    && /^[a-z0-9][a-z0-9._-]{0,119}$/i.test(gate.contractVersion)
    ? gate.contractVersion
    : null;
  const reasons = Array.isArray(gate.reasons)
    ? [...new Set(gate.reasons
      .filter((reason): reason is string => typeof reason === 'string')
      .map((reason) => reason.trim())
      .filter((reason) => /^[A-Z0-9_:-]{1,160}$/.test(reason)))]
      .slice(0, 64)
    : [];
  if (!contractVersion && !reasons.length && typeof gate.passed !== 'boolean') return {};
  return {
    ...(contractVersion ? { contractVersion } : {}),
    ...(typeof gate.passed === 'boolean' ? { passed: gate.passed } : {}),
    reasons,
    ...(typeof gate.requireHardPromotionEvidence === 'boolean'
      ? { requireHardPromotionEvidence: gate.requireHardPromotionEvidence }
      : {}),
    ...(typeof gate.accuracyOrAucCanGrantPromotion === 'boolean'
      ? { accuracyOrAucCanGrantPromotion: gate.accuracyOrAucCanGrantPromotion }
      : {})
  };
};
const compactStatusMetricKeys = new Set([
  'samples',
  'quality_gate_passed',
  'quality_gate_failure_count',
  'validation_net_return_proxy',
  'validation_sharpe_proxy',
  'validation_directional_hit_rate',
  'validation_active_trade_count',
  'validation_oos_net_return_proxy',
  'validation_oos_net_expectancy_proxy',
  'validation_oos_profit_factor_proxy',
  'validation_oos_sharpe_proxy',
  'validation_oos_max_drawdown_proxy',
  'validation_oos_directional_hit_rate',
  'validation_oos_active_trade_count',
  'test_net_return_proxy',
  'test_net_expectancy_proxy',
  'test_profit_factor_proxy',
  'test_sharpe_proxy',
  'test_roc_auc_ovr_macro',
  'test_balanced_accuracy',
  'test_directional_hit_rate',
  'test_max_drawdown_proxy',
  'test_active_trade_count',
  'stress_cost_net_return_proxy',
  'stress_cost_sharpe_proxy',
  'stress_cost_max_drawdown_proxy',
  'stress_cost_active_trade_count',
  'stress_test_net_return_proxy',
  'stress_test_net_expectancy_proxy',
  'stress_test_profit_factor_proxy',
  'stress_test_sharpe_proxy',
  'stress_test_max_drawdown_proxy',
  'stress_test_active_trade_count',
  'promotion_scope_evidence_available',
  'promotion_validation_oos_scope_passed',
  'promotion_locked_holdout_scope_passed',
  'promotion_stress_scope_passed',
  'promotion_validation_oos_failed_scope_count',
  'promotion_locked_holdout_failed_scope_count',
  'promotion_stress_failed_scope_count',
  'selection_trial_ledger_complete',
  'selection_trial_count',
  'selection_candidate_count',
  'selection_pbo_available',
  'selection_probability_of_backtest_overfitting',
  'selection_dsr_available',
  'selection_deflated_sharpe_probability',
  'selection_bias_gate_passed',
  'feature_stability_evidence_available',
  'feature_stability_record_count',
  'feature_ablation_telemetry_available',
  'feature_ablation_evaluated_count'
]);
export const cleanCompactStatusMetrics = (value: unknown): Record<string, number> => {
  const metrics = cleanMetrics(value);
  return Object.fromEntries(
    Object.entries(metrics).filter(([key]) => compactStatusMetricKeys.has(key))
  );
};
const cleanLineageIdentifier = (
  value: unknown,
  maximumLength: number
): string | null => {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  return normalized
    && normalized.length <= maximumLength
    && !/[\u0000-\u001f\u007f]/.test(normalized)
    ? normalized
    : null;
};
const publicParameterKey = (key: string): boolean =>
  !/(secret|token|password|credential|api.?key|artifact.?path|mongo|uri)/i.test(key);
const cleanPublicParameters = (value: unknown): Record<string, string | number | boolean> => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter(([key, item]) =>
        publicParameterKey(key)
        && (typeof item === 'string' || typeof item === 'boolean' || (typeof item === 'number' && Number.isFinite(item)))
      )
      .slice(0, 32) as Array<[string, string | number | boolean]>
  );
};
const publicInputContractKeys = new Set([
  'version',
  'kind',
  'layout',
  'sequenceLength',
  'sequence_length',
  'lookback',
  'contextLength',
  'context_length',
  'windowLength',
  'window_length',
  'featureCount',
  'feature_count',
  'baseFeatureCount',
  'base_feature_count',
  'flattenedFeatureCount',
  'flattened_feature_count',
  'channelCount',
  'channel_count',
  'channels',
  'stride',
  'cadenceSeconds',
  'cadence_seconds',
  'padding',
  'gapPolicy',
  'gap_policy',
  'dtype',
  'shape',
  'timeframes',
  'symbolLocal',
  'symbol_local',
  'windowLocal',
  'window_local',
  'normalization',
  'labelAlignment',
  'label_alignment',
  'overlapPolicy',
  'overlap_policy',
  'requiredPurgeBars',
  'required_purge_bars',
  'sourceRowCount',
  'source_row_count',
  'sequenceSampleCount',
  'sequence_sample_count',
  'droppedSourceRows',
  'dropped_source_rows',
  'gapResetCount',
  'gap_reset_count',
  'researchOnly',
  'research_only',
  'executionAllowed',
  'execution_allowed',
  'stateVersion',
  'state_version',
  'featureSetVersion',
  'feature_set_version'
]);
const cleanInputContract = (value: unknown): Record<string, unknown> => {
  const contract = recordValue(value);
  const entries: Array<[string, unknown]> = [];
  for (const [key, item] of Object.entries(contract)) {
    if (!publicInputContractKeys.has(key)) continue;
    if (typeof item === 'string' || typeof item === 'boolean' || (typeof item === 'number' && Number.isFinite(item))) {
      entries.push([key, item]);
      continue;
    }
    if (Array.isArray(item) && item.length <= 64 && item.every((entry) =>
      typeof entry === 'string' || (typeof entry === 'number' && Number.isFinite(entry))
    )) entries.push([key, item]);
  }
  return Object.fromEntries(entries);
};
const resolveInputContract = (value: RecordDocument): Record<string, unknown> => {
  const architecture = recordValue(value.architecture);
  const artifact = recordValue(value.artifactMetadata);
  const parameters = recordValue(value.parameters);
  for (const candidate of [
    value.inputContract,
    value.input_contract,
    architecture.inputContract,
    architecture.input_contract,
    artifact.inputContract,
    artifact.input_contract,
    parameters.inputContract,
    parameters.input_contract
  ]) {
    const contract = cleanInputContract(candidate);
    if (Object.keys(contract).length) return contract;
  }
  return {};
};
const sequenceLength = (value: RecordDocument, inputContract: Record<string, unknown>): number | null => {
  const architecture = recordValue(value.architecture);
  const hyperparameters = recordValue(value.hyperparameters);
  const parameters = recordValue(value.parameters);
  const runHyperparameters = recordValue(parameters.hyperparameters);
  const candidates = [
    value.sequenceLength,
    value.sequence_length,
    inputContract.sequenceLength,
    inputContract.sequence_length,
    inputContract.lookback,
    inputContract.contextLength,
    inputContract.context_length,
    inputContract.windowLength,
    inputContract.window_length,
    architecture.sequenceLength,
    architecture.sequence_length,
    hyperparameters.sequenceLength,
    hyperparameters.sequence_length,
    hyperparameters.lookback,
    hyperparameters.context_length,
    hyperparameters.window_size,
    runHyperparameters.sequenceLength,
    runHyperparameters.sequence_length,
    runHyperparameters.lookback,
    runHyperparameters.context_length,
    runHyperparameters.window_size,
    parameters.sequenceLength,
    parameters.sequence_length
  ];
  for (const candidate of candidates) {
    const numeric = finiteNumber(candidate);
    if (numeric !== null && numeric > 0) return Math.floor(numeric);
  }
  return null;
};
const epochCurveKey = (key: string): boolean =>
  /(^epoch$|loss|accuracy|balanced_accuracy|auc|brier|ece|calibration|learning_rate|(^|_)lr$)/i.test(key);
export const cleanEpochCurves = (value: unknown): Record<string, number[]> => {
  if (Array.isArray(value)) {
    const rows = value.slice(0, 500).map(recordValue);
    if (!rows.length || rows.some((row) => !Object.keys(row).length)) return {};
    const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))].filter(epochCurveKey).slice(0, 12);
    return Object.fromEntries(keys.flatMap((key) => {
      const series = rows.map((row) => row[key]);
      return series.every((item) => typeof item === 'number' && Number.isFinite(item))
        ? [[key, series as number[]] as [string, number[]]]
        : [];
    }));
  }
  const curves = recordValue(value);
  return Object.fromEntries(
    Object.entries(curves)
      .filter(([key, series]) =>
        epochCurveKey(key)
        && Array.isArray(series)
        && series.length > 0
        && series.slice(0, 500).every((item) => typeof item === 'number' && Number.isFinite(item))
      )
      .slice(0, 12)
      .map(([key, series]) => [key, (series as number[]).slice(0, 500)])
  );
};
const resolveEpochCurves = (value: RecordDocument): Record<string, number[]> => {
  const architecture = recordValue(value.architecture);
  const trainingMetrics = recordValue(value.trainingMetrics);
  const evaluation = recordValue(value.evaluation);
  for (const candidate of [
    value.epochCurves,
    value.epoch_curves,
    value.trainingCurves,
    value.training_curves,
    value.trainingHistory,
    value.training_history,
    architecture.epochCurves,
    architecture.epoch_curves,
    architecture.trainingCurves,
    architecture.training_curves,
    trainingMetrics.epochCurves,
    trainingMetrics.epoch_curves,
    evaluation.epochCurves,
    evaluation.epoch_curves,
    evaluation.trainingCurves
  ]) {
    const curves = cleanEpochCurves(candidate);
    if (Object.keys(curves).length) return curves;
  }
  return cleanEpochCurves({
    training_loss: value.trainLossHistory,
    validation_loss: value.validationLossHistory,
    loss: value.lossHistory
  });
};
const calibrationMetrics = (version: RecordDocument, validationMetrics: Record<string, number>): Record<string, number> => ({
  ...cleanMetrics(version.calibrationMetrics),
  ...Object.fromEntries(
    Object.entries(validationMetrics).filter(([key]) => /(calibration|brier|expected_calibration_error|(^|_)ece($|_)|log_loss)/i.test(key))
  )
});
const firstFinite = (...values: unknown[]): number | null => {
  for (const value of values) {
    const numeric = finiteNumber(value);
    if (numeric !== null) return numeric;
  }
  return null;
};
const modelParameterCount = (version: RecordDocument, validationMetrics: Record<string, number>): number | null => {
  const architecture = recordValue(version.architecture);
  const hyperparameters = recordValue(version.hyperparameters);
  const artifact = recordValue(version.artifactMetadata);
  const parameters = recordValue(version.parameters);
  const runHyperparameters = recordValue(parameters.hyperparameters);
  return firstFinite(
    version.parameterCount,
    version.parameter_count,
    architecture.parameterCount,
    architecture.parameter_count,
    architecture.parameters,
    hyperparameters.parameterCount,
    hyperparameters.parameter_count,
    hyperparameters.parameters,
    runHyperparameters.parameterCount,
    runHyperparameters.parameter_count,
    artifact.parameterCount,
    artifact.parameter_count,
    validationMetrics.parameter_count,
    validationMetrics.model_parameter_count
  );
};
const modelInferenceLatencyMs = (version: RecordDocument, validationMetrics: Record<string, number>): number | null => {
  const inference = recordValue(version.inferenceMetadata);
  const architecture = recordValue(version.architecture);
  const runtime = recordValue(version.runtimeMetadata);
  return firstFinite(
    version.inferenceLatencyMs,
    version.inference_latency_ms,
    version.latencyMs,
    inference.latencyMs,
    inference.latency_ms,
    architecture.inferenceLatencyMs,
    architecture.inference_latency_ms,
    runtime.inferenceLatencyMs,
    runtime.inference_latency_ms,
    validationMetrics.inference_latency_ms,
    validationMetrics.test_inference_latency_ms
  );
};
const cleanTrainingRun = (run: RecordDocument): Record<string, unknown> => {
  const algorithm = modelAlgorithm(run);
  const architecture = registryArchitecture(run);
  const neural = isNeuralChallengerModel(run);
  const parameters = recordValue(run.parameters);
  const metrics = cleanMetrics(run.metrics);
  const inputContract = resolveInputContract(run);
  const resolvedSequenceLength = sequenceLength(run, inputContract);
  const parameterCount = modelParameterCount(run, metrics);
  const inferenceLatencyMs = modelInferenceLatencyMs(run, metrics);
  const curves = resolveEpochCurves(run);
  const calibration = calibrationMetrics(run, metrics);
  const hyperparameters = cleanPublicParameters(parameters.hyperparameters);
  const seed = finiteNumber(parameters.seed);
  return {
    runId: run.runId,
    modelType: run.modelType,
    status: run.status,
    startedAt: run.startedAt ?? null,
    finishedAt: run.finishedAt ?? null,
    metrics,
    ...(algorithm ? { algorithm } : {}),
    ...(architecture ? { architecture } : {}),
    ...(Object.keys(inputContract).length ? { inputContract } : {}),
    ...(resolvedSequenceLength !== null ? { sequenceLength: resolvedSequenceLength } : {}),
    ...(parameterCount !== null ? { parameterCount } : {}),
    ...(inferenceLatencyMs !== null ? { inferenceLatencyMs } : {}),
    ...(Object.keys(curves).length ? { epochCurves: curves } : {}),
    ...(Object.keys(calibration).length ? { calibrationMetrics: calibration } : {}),
    ...(Object.keys(hyperparameters).length ? { hyperparameters } : {}),
    ...(seed !== null ? { seed } : {}),
    ...(neural ? {
      challenger: 'neural',
      stage: 'research_shadow',
      researchOnly: true,
      executionEligible: false
    } : {})
  };
};
const cleanCompactTrainingRun = (run: RecordDocument): Record<string, unknown> => {
  const algorithm = modelAlgorithm(run);
  const architecture = registryArchitecture(run);
  const neural = isNeuralChallengerModel(run);
  return {
    runId: run.runId,
    modelType: run.modelType,
    status: run.status,
    startedAt: run.startedAt ?? null,
    finishedAt: run.finishedAt ?? null,
    metrics: cleanCompactStatusMetrics(run.metrics),
    ...(algorithm ? { algorithm } : {}),
    ...(architecture ? { architecture } : {}),
    ...(neural ? {
      challenger: 'neural',
      stage: 'research_shadow',
      researchOnly: true,
      executionEligible: false
    } : {})
  };
};
const compactRlMetricKeys = new Set([
  'selection_validation_total_return',
  'selection_validation_mean_sharpe',
  'selection_validation_number_of_trades',
  'selection_validation_max_drawdown',
  'selection_walk_forward_mean_return',
  'selection_walk_forward_mean_sharpe',
  'selection_walk_forward_number_of_trades',
  'selection_walk_forward_max_drawdown',
  'locked_holdout_total_return',
  'locked_holdout_mean_sharpe',
  'locked_holdout_number_of_trades',
  'locked_holdout_max_drawdown',
  'locked_holdout_stress_total_return',
  'locked_holdout_stress_mean_sharpe',
  'locked_holdout_stress_number_of_trades',
  'locked_holdout_stress_max_drawdown',
  'locked_holdout_evaluated',
  // Kept only so clients can label old evidence as legacy. Current policy
  // selection below never ranks a model with these legacy-only metrics.
  'validation_total_return',
  'validation_sharpe',
  'validation_number_of_trades',
  'validation_max_drawdown',
  'stress_cost_total_return',
  'stress_cost_sharpe',
  'stress_cost_max_drawdown',
  'walk_forward_mean_return',
  'walk_forward_mean_sharpe',
  'walk_forward_number_of_folds'
]);
const cleanCompactRlMetrics = (value: unknown): Record<string, number> => {
  const metrics = cleanMetrics(value);
  return Object.fromEntries(
    Object.entries(metrics).filter(([key]) => compactRlMetricKeys.has(key))
  );
};
const cleanRecentTrainingRun = (run: RecordDocument): Record<string, unknown> => {
  const compact = cleanCompactTrainingRun(run);
  if (!isNeuralChallengerModel(run)) return compact;
  const parameters = recordValue(run.parameters);
  const metrics = cleanMetrics(run.metrics);
  const inputContract = resolveInputContract(run);
  const resolvedSequenceLength = sequenceLength(run, inputContract);
  const parameterCount = modelParameterCount(run, metrics);
  const inferenceLatencyMs = modelInferenceLatencyMs(run, metrics);
  const curves = resolveEpochCurves(run);
  const calibration = calibrationMetrics(run, metrics);
  const hyperparameters = cleanPublicParameters(parameters.hyperparameters);
  const seed = finiteNumber(parameters.seed);
  return {
    ...compact,
    ...(Object.keys(inputContract).length ? { inputContract } : {}),
    ...(resolvedSequenceLength !== null ? { sequenceLength: resolvedSequenceLength } : {}),
    ...(parameterCount !== null ? { parameterCount } : {}),
    ...(inferenceLatencyMs !== null ? { inferenceLatencyMs } : {}),
    ...(Object.keys(curves).length ? { epochCurves: curves } : {}),
    ...(Object.keys(calibration).length ? { calibrationMetrics: calibration } : {}),
    ...(Object.keys(hyperparameters).length ? { hyperparameters } : {}),
    ...(seed !== null ? { seed } : {})
  };
};
const labelContractFingerprint = (value: unknown): string => {
  const contract = value && typeof value === 'object' ? value as Record<string, unknown> : {};
  const identity = recordValue(contract.instrumentIdentityContract);
  return JSON.stringify({
    version: String(contract.version ?? ''),
    costModel: String(contract.costModel ?? ''),
    stopAtrMultiplier: finiteNumber(contract.stopAtrMultiplier),
    minimumRiskReward: finiteNumber(contract.minimumRiskReward),
    targetAtrMultiplier: finiteNumber(contract.targetAtrMultiplier),
    trainingSymbol: String(identity.trainingSymbol ?? '').trim().toUpperCase()
  });
};

export type UnifiedCandidateChampionScore = {
  worstStressNetReturn: number;
  worstTestNetReturn: number;
  worstTestSharpe: number;
  averageStressNetReturn: number;
  averageTestNetReturn: number;
  averageTestSharpe: number;
  newestAt: number;
};

const candidateMetric = (
  head: RecordDocument,
  names: readonly string[]
): number => {
  const sources = [
    cleanMetrics(head.validationMetrics),
    cleanMetrics(head.backtestMetrics),
    cleanMetrics(head.stressMetrics)
  ];
  for (const name of names) {
    for (const source of sources) {
      const value = source[name];
      if (typeof value === 'number' && Number.isFinite(value)) return value;
    }
  }
  return Number.NEGATIVE_INFINITY;
};

const finiteAverage = (values: readonly number[]): number =>
  values.every(Number.isFinite)
    ? values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length)
    : Number.NEGATIVE_INFINITY;

const candidateChampionScore = (
  heads: readonly RecordDocument[]
): UnifiedCandidateChampionScore => {
  const stress = heads.map((head) => candidateMetric(head, [
    'stress_test_net_return_proxy',
    'stress_net_return_proxy'
  ]));
  const testReturn = heads.map((head) => candidateMetric(head, [
    'locked_holdout_net_return_proxy',
    'locked_test_net_return_proxy',
    'test_net_return_proxy'
  ]));
  const testSharpe = heads.map((head) => candidateMetric(head, [
    'locked_holdout_sharpe_proxy',
    'locked_test_sharpe_proxy',
    'test_sharpe_proxy'
  ]));
  return {
    worstStressNetReturn: Math.min(...stress),
    worstTestNetReturn: Math.min(...testReturn),
    worstTestSharpe: Math.min(...testSharpe),
    averageStressNetReturn: finiteAverage(stress),
    averageTestNetReturn: finiteAverage(testReturn),
    averageTestSharpe: finiteAverage(testSharpe),
    newestAt: Math.max(...heads.map((head) => new Date(head.createdAt ?? 0).getTime()))
  };
};

const descendingMetric = (left: number, right: number): number => {
  if (left === right) return 0;
  return left > right ? -1 : 1;
};

const defaultCandidateContractCompatible = (
  heads: readonly RecordDocument[],
  requestedSymbol?: string
): boolean => {
  if (heads.length !== unifiedModelTypes.length) return false;
  if (heads.some((head) => isSequenceNeuralModel(head))) return false;
  const symbols = new Set(heads.map((head) => String(head.trainingSymbol ?? '').trim().toUpperCase()));
  if (symbols.size !== 1 || symbols.has('')) return false;
  const trainingSymbol = [...symbols][0]!;
  if (requestedSymbol?.trim() && trainingSymbol !== requestedSymbol.trim().toUpperCase()) return false;
  const algorithms = new Set(heads.map(modelAlgorithm).filter(Boolean));
  if (algorithms.size !== 1) return false;
  if (heads.some((head) => String(head.stateVersion ?? '') !== UNIFIED_MARKET_STATE_VERSION)) return false;
  const expectedFeatures = JSON.stringify([...UNIFIED_MARKET_FEATURE_NAMES]);
  if (heads.some((head) => JSON.stringify(head.featureSet ?? []) !== expectedFeatures)) return false;
  const contracts = heads.map((head) => recordValue(head.labelContract));
  if (contracts.some((contract) => !String(contract.version ?? '').trim() || !String(contract.costModel ?? '').trim())) return false;
  if (contracts.some((contract) => String(
    recordValue(contract.instrumentIdentityContract).trainingSymbol ?? ''
  ).trim().toUpperCase() !== trainingSymbol)) return false;
  return new Set(contracts.map(labelContractFingerprint)).size === 1;
};

/**
 * Diagnostic champion selector for the default flat-input Unified Candidate.
 *
 * It ranks complete compatible bundles lexicographically by their weakest
 * OOS evidence, so a newer flat/rejected run cannot replace a stronger prior
 * candidate merely because it finished later. Statuses are never changed.
 * Runtime serving intentionally remains on the existing selector until an
 * explicit deployment migration enables this policy.
 */
export function selectRankedUnifiedCandidateChampion(
  versions: RecordDocument[],
  statuses: readonly string[] = unifiedCandidateShadowStatuses,
  requestedSymbol?: string
): { bundleId: string; trainingSymbol: string; heads: RecordDocument[]; score: UnifiedCandidateChampionScore } | null {
  const allowed = new Set(statuses);
  const exactSymbol = requestedSymbol?.trim().toUpperCase() || null;
  const grouped = new Map<string, Map<string, RecordDocument>>();
  for (const version of versions) {
    const modelType = String(version.modelType ?? '');
    const bundleId = String(version.bundleId ?? '').trim();
    const trainingSymbol = String(version.trainingSymbol ?? '').trim().toUpperCase();
    if (!(unifiedModelTypes as readonly string[]).includes(modelType)
      || !bundleId
      || !trainingSymbol
      || (exactSymbol !== null && trainingSymbol !== exactSymbol)
      || !allowed.has(String(version.status ?? ''))) continue;
    const composite = `${trainingSymbol}\u001f${bundleId}`;
    const bundle = grouped.get(composite) ?? new Map<string, RecordDocument>();
    const previous = bundle.get(modelType);
    if (!previous || new Date(version.createdAt ?? 0).getTime() >= new Date(previous.createdAt ?? 0).getTime()) {
      bundle.set(modelType, version);
    }
    grouped.set(composite, bundle);
  }
  const candidates = [...grouped.values()].flatMap((byType) => {
    if (!unifiedModelTypes.every((modelType) => byType.has(modelType))) return [];
    const heads = unifiedModelTypes.map((modelType) => byType.get(modelType)!);
    if (!defaultCandidateContractCompatible(heads, exactSymbol ?? undefined)) return [];
    const trainingSymbol = String(heads[0]!.trainingSymbol).trim().toUpperCase();
    const bundleId = String(heads[0]!.bundleId).trim();
    return [{ bundleId, trainingSymbol, heads, score: candidateChampionScore(heads) }];
  });
  const scoreKeys: Array<keyof UnifiedCandidateChampionScore> = [
    'worstStressNetReturn',
    'worstTestNetReturn',
    'worstTestSharpe',
    'averageStressNetReturn',
    'averageTestNetReturn',
    'averageTestSharpe',
    'newestAt'
  ];
  candidates.sort((left, right) => {
    for (const key of scoreKeys) {
      const difference = descendingMetric(left.score[key], right.score[key]);
      if (difference !== 0) return difference;
    }
    return left.bundleId.localeCompare(right.bundleId);
  });
  return candidates[0] ?? null;
}
const fastScalpCandidatePolicy = () => ({
  maxDrawdown: Math.max(.001, Math.min(.2, Number.parseFloat(process.env.FAST_SCALP_DEMO_CANDIDATE_MAX_DRAWDOWN ?? '.03') || .03)),
  minimumTestTrades: Math.max(1, Number.parseInt(process.env.FAST_SCALP_DEMO_CANDIDATE_MIN_TEST_TRADES ?? '20', 10) || 20),
  minimumDirectionalHitRate: Math.max(0, Math.min(1, Number.parseFloat(process.env.FAST_SCALP_DEMO_CANDIDATE_MIN_HIT_RATE ?? '.40') || .40))
});

class RecordPredictionDto {
  @IsString() modelVersion!: string;
  @IsString() modelType!: string;
  @IsString() symbol!: string;
  @IsString() timeframe!: string;
  @IsISO8601() timestamp!: string;
  @IsString() horizon!: string;
  @IsIn([-1, 0, 1]) prediction!: -1 | 0 | 1;
  @IsNumber() @Min(0) @Max(1) probabilityUp!: number;
  @IsNumber() @Min(0) @Max(1) probabilityDown!: number;
  @IsNumber() @Min(0) @Max(1) probabilityNoTrade!: number;
  @IsNumber() @Min(0) @Max(1) confidence!: number;
  @IsOptional() @IsNumber() @Min(1) featuresUsed?: number;
  @IsOptional() @IsObject() metadata?: Record<string, unknown>;
}

class HistoricalPrequentialOpinionsDto {
  @IsString() @MaxLength(24) @Matches(/^[A-Za-z0-9._-]+$/) symbol!: string;
  @IsArray() @ArrayMinSize(1) @ArrayMaxSize(256)
  @IsISO8601({}, { each: true }) timestamps!: string[];
}

class RecordUnifiedDecisionDto {
  @IsOptional() @IsString() @MaxLength(256) @Matches(/^[A-Za-z0-9_.:+-]+$/) decisionKey?: string;
  @IsString() symbol!: string;
  @IsISO8601() timestamp!: string;
  @IsOptional() @IsString() bundleId?: string;
  @IsIn(['buy', 'sell', 'abstain', 'waiting', 'candidate_shadow', 'candidate_paper', 'candidate_demo', 'learning_canary']) decision!: 'buy' | 'sell' | 'abstain' | 'waiting' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'learning_canary';
  @IsIn(['buy', 'sell', 'no_trade', 'waiting']) action!: 'buy' | 'sell' | 'no_trade' | 'waiting';
  @IsOptional() @IsIn(['buy', 'sell']) dominantDirection?: 'buy' | 'sell';
  @IsNumber() @Min(0) @Max(1) confidence!: number;
  @IsNumber() edgeR!: number;
  @IsBoolean() newsBlackout!: boolean;
  @IsString() newsQuality!: string;
  @IsNumber() @Min(-1) @Max(1) newsScore!: number;
  @IsBoolean() newsConflict!: boolean;
  @IsString() calendarQuality!: string;
  @IsArray() heads!: unknown[];
  @IsArray() @IsString({ each: true }) reasons!: string[];
  @IsOptional() @IsString() paper?: string;
  @IsOptional() @IsString() demoExecution?: string;
  @IsOptional() @IsIn(['approved_shadow', 'candidate_shadow', 'candidate_paper', 'candidate_demo', 'learning_canary', 'waiting']) executionStage?: 'approved_shadow' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'learning_canary' | 'waiting';
  @IsOptional() @IsBoolean() executionEligible?: boolean;
  @IsOptional() @IsIn(['buy', 'sell', 'abstain', 'waiting']) shadowDecision?: 'buy' | 'sell' | 'abstain' | 'waiting';
  // Candidate-paper evidence is recorded with the decision so the same
  // telemetry reaches paper/open and the learning scorecard.  These fields
  // used to be emitted by the worker but rejected by the strict DTO.
  @IsOptional() @IsNumber() @Min(0) @Max(1) directionalMass?: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) conditionalConfidence?: number;
  @IsOptional() @IsIn(['unconditional_direction_probability']) confidenceBasis?: 'unconditional_direction_probability';
  @IsOptional() @IsObject() riskDecision?: Record<string, unknown>;
  @IsOptional() @IsObject() attribution?: Record<string, unknown>;
  @IsOptional() @IsArray() @ArrayMaxSize(64) gateChecks?: unknown[];
  @IsOptional() @IsObject() marketSnapshot?: Record<string, unknown>;
  @IsOptional() @IsObject() router?: Record<string, unknown>;
  @IsOptional() @IsObject() expertBlend?: Record<string, unknown>;
  @IsOptional() @IsObject() rlPolicyEvidence?: Record<string, unknown>;
  @IsOptional() @IsObject() factorCalibration?: Record<string, unknown>;
  @IsOptional() @IsObject() numericEvent?: Record<string, unknown>;
  @IsOptional() @IsArray() @ArrayMaxSize(512) @IsString({ each: true }) @MaxLength(96, { each: true }) @Matches(/^[a-zA-Z0-9_.:-]+$/, { each: true }) featureNames?: string[];
  @IsOptional() @IsArray() @ArrayMaxSize(512) @IsNumber({ allowInfinity: false, allowNaN: false }, { each: true }) @Min(-1_000_000, { each: true }) @Max(1_000_000, { each: true }) features?: number[];
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) featureVectorHash?: string;
  @IsOptional() @IsString() @MaxLength(32) trainingSymbol?: string;
  @IsOptional() @IsString() @MaxLength(200) coordinatorBundleId?: string;
  @IsOptional() @IsObject() sourceModelVersions?: Record<string, string>;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) sourceModelVersionsHash?: string;
  @IsOptional() @IsInt() @Min(1) @Max(512) featureCount?: number;
  @IsOptional() @IsIn(['single-symbol-supervised-v1']) trainingScopeContract?: 'single-symbol-supervised-v1';
  @IsOptional() @IsIn(['explicit_tagged_experience_only']) experienceUse?: 'explicit_tagged_experience_only';
  @IsOptional() @IsBoolean() explorationOnly?: boolean;
  @IsOptional() @IsBoolean() promotionEligible?: boolean;
  @IsOptional() @IsBoolean() approvedPerformanceEligible?: boolean;
  @IsOptional() @IsBoolean() automaticApprovalAllowed?: boolean;
  @IsOptional() @IsString() @MaxLength(160) @Matches(/^[A-Za-z0-9_.:-]+$/) signalId?: string;
  @IsOptional() @IsObject() executionSnapshot?: Record<string, unknown>;
  @IsString() stateVersion!: string;
  @IsString() labelContractVersion!: string;
}

class ApproveModelDto {
  @IsString() modelVersion!: string;
  @IsString() approvedBy!: string;
  @IsOptional() @IsString() note?: string;
}

export function buildUnifiedMarketAnalytics(decisions: RecordDocument[]): Record<string, unknown> {
  const chronological = [...decisions]
    .filter((item) => !Number.isNaN(new Date(String(item.timestamp ?? '')).getTime()))
    .sort((left, right) => new Date(String(left.timestamp)).getTime() - new Date(String(right.timestamp)).getTime());
  const blockerCounts = new Map<string, number>();
  let executableDecisions = 0;
  let tradeActions = 0;
  const compact = chronological.map((item) => {
    const reasons = Array.isArray(item.reasons)
      ? item.reasons.map(String).filter((reason) => reason.length > 0).slice(0, 20)
      : [];
    for (const reason of reasons) blockerCounts.set(reason, (blockerCounts.get(reason) ?? 0) + 1);
    const action = String(item.action ?? item.riskDecision?.proposedDecision ?? 'no_trade');
    const executionEligible = item.executionSnapshot?.accepted === true
      || item.riskDecision?.executionEligible === true;
    if (executionEligible) executableDecisions += 1;
    if (action === 'buy' || action === 'sell') tradeActions += 1;
    const rl = item.rlPolicyEvidence && typeof item.rlPolicyEvidence === 'object'
      ? item.rlPolicyEvidence as Record<string, unknown>
      : null;
    const shadow = rl?.shadowFeedback && typeof rl.shadowFeedback === 'object'
      ? rl.shadowFeedback as Record<string, unknown>
      : null;
    const probabilities = rl?.probabilities && typeof rl.probabilities === 'object'
      ? rl.probabilities as Record<string, unknown>
      : null;
    const probabilityValue = (key: string): number | null => finiteNumber(probabilities?.[key]);
    const expertBlend = (() => {
      const source = recordValue(item.expertBlend);
      if (
        source.contractVersion !== 'bounded-demo-expert-blend-v1'
        || source.schemaVersion !== 'bounded-demo-expert-blend-v1'
        || source.demoOnly !== true
        || source.singleCoordinator !== true
        || source.executionAuthority !== false
      ) return null;
      const snapshot = (value: unknown): Record<string, unknown> | null => {
        const raw = recordValue(value);
        const probabilities = recordValue(raw.probabilities);
        const buy = finiteNumber(probabilities.buy);
        const flat = finiteNumber(probabilities.flat);
        const sell = finiteNumber(probabilities.sell);
        if (buy === null || flat === null || sell === null) return null;
        return {
          probabilities: { buy, flat, sell },
          action: raw.action ?? null,
          edgeR: finiteNumber(raw.edgeR)
        };
      };
      const baseline = snapshot(source.baseline);
      const final = snapshot(source.final);
      if (!baseline || !final) return null;
      return {
        contractVersion: 'bounded-demo-expert-blend-v1',
        timestamp: isoTimestamp(source.timestamp),
        demoOnly: true,
        singleCoordinator: true,
        executionAuthority: false,
        applied: source.applied === true,
        baseline,
        final,
        totalWeight: finiteNumber(source.totalWeight),
        effectiveExternalWeight: finiteNumber(source.effectiveExternalWeight),
        disagreement: finiteNumber(source.disagreement),
        changedAction: source.changedAction === true,
        abstain: source.abstain === true,
        perHorizon: (Array.isArray(source.perHorizon) ? source.perHorizon : [])
          .map(recordValue)
          .map((horizon) => ({
            horizon: horizon.horizon ?? null,
            totalWeight: finiteNumber(horizon.totalWeight),
            experts: (Array.isArray(horizon.experts) ? horizon.experts : [])
              .map(recordValue)
              .map((expert) => ({
                expertId: expert.expertId ?? null,
                modelVersion: expert.modelVersion ?? null,
                algorithm: expert.algorithm ?? null,
                horizon: expert.horizon ?? horizon.horizon ?? null,
                rawProbabilities: recordValue(expert.rawProbabilities),
                routerWeight: finiteNumber(expert.routerWeight),
                effectiveWeight: finiteNumber(expert.effectiveWeight),
                evidence: recordValue(expert.evidence),
                reasons: Array.isArray(expert.reasons)
                  ? expert.reasons.map(String).slice(0, 16)
                  : []
              }))
          })),
        sourceModelVersions: Array.isArray(source.sourceModelVersions)
          ? source.sourceModelVersions.map(String).slice(0, 32)
          : [],
        reasons: Array.isArray(source.reasons) ? source.reasons.map(String).slice(0, 32) : []
      };
    })();
    return {
      symbol: String(item.symbol ?? ''),
      timestamp: new Date(String(item.timestamp)).toISOString(),
      action,
      executionEligible,
      executionStatus: item.executionSnapshot?.status ?? null,
      confidence: finiteNumber(item.confidence),
      edgeR: finiteNumber(item.edgeR),
      directionalMass: finiteNumber(item.directionalMass),
      conditionalConfidence: finiteNumber(item.conditionalConfidence),
      executionCostR: finiteNumber(item.marketSnapshot?.costR),
      heads: Array.isArray(item.heads) ? item.heads.map((head) => ({
        horizonMinutes: finiteNumber(head?.horizonMinutes),
        prediction: finiteNumber(head?.prediction),
        confidence: finiteNumber(head?.confidence),
        pUp: finiteNumber(head?.pUp),
        pFlat: finiteNumber(head?.pFlat),
        pDown: finiteNumber(head?.pDown),
        status: head?.status ?? null
      })).filter((head) => head.horizonMinutes !== null) : [],
      rl: rl ? {
        policyVersion: rl.policyVersion ?? null,
        status: rl.status ?? null,
        action: rl.action ?? null,
        alignment: rl.alignment ?? null,
        contractMatched: rl.contractMatched === true,
        qualityGatePassed: rl.qualityGatePassed === true,
        influenceStage: rl.influenceStage ?? 'shadow',
        requestedWeight: finiteNumber(rl.requestedWeight),
        effectiveWeight: finiteNumber(rl.effectiveWeight),
        maximumWeight: finiteNumber(rl.maximumWeight),
        probabilities: probabilities ? {
          hold: probabilityValue('hold'),
          targetLong: probabilityValue('target_long'),
          targetShort: probabilityValue('target_short'),
          targetFlat: probabilityValue('target_flat'),
          reduceHalf: probabilityValue('reduce_half')
        } : null,
        shadowFeedback: shadow ? {
          samples: finiteNumber(shadow.samples),
          meanPolicyReward: finiteNumber(shadow.meanPolicyReward),
          cumulativePolicyReward: finiteNumber(shadow.cumulativePolicyReward),
          meanAdvantage: finiteNumber(shadow.meanAdvantage),
          positiveAdvantageRate: finiteNumber(shadow.positiveAdvantageRate),
          maxDrawdown: finiteNumber(shadow.maxDrawdown)
        } : null,
        reasons: Array.isArray(rl.reasons) ? rl.reasons.map(String).slice(0, 20) : []
      } : null,
      expertBlend,
      reasons
    };
  });
  return {
    generatedAt: new Date().toISOString(),
    order: 'chronological',
    sampleCount: compact.length,
    executableDecisions,
    tradeActions,
    decisions: compact,
    blockerCounts: [...blockerCounts.entries()]
      .map(([reason, count]) => ({ reason, count }))
      .sort((left, right) => right.count - left.count || left.reason.localeCompare(right.reason))
  };
}

/**
 * Weight-scaled association between the bounded expert audit and closed Demo
 * outcomes. This is deliberately not named causal attribution: several
 * experts may participate in the same coordinator decision and there is no
 * counterfactual order proving incremental PnL for one expert.
 */
export function buildDemoExpertPnlAssociation(
  experiences: RecordDocument[],
  modelAvailable = true
): Record<string, unknown> {
  type Aggregate = {
    expertId: string;
    influencedTrades: number;
    realizedPnlSamples: number;
    rewardReturnSamples: number;
    wins: number;
    losses: number;
    breakeven: number;
    weightSum: number;
    weightedRealizedPnl: number;
    weightedRewardReturn: number;
    lastClosedAt: string | null;
  };
  const aggregates = new Map<string, Aggregate>();
  let contractRows = 0;
  let influencedRows = 0;

  for (const experience of experiences) {
    const blend = recordValue(experience.expertBlend);
    if (
      blend.contractVersion !== 'bounded-demo-expert-blend-v1'
      || blend.demoOnly !== true
      || blend.singleCoordinator !== true
      || blend.executionAuthority !== false
    ) continue;
    contractRows += 1;
    if (blend.applied !== true) continue;
    const perExpert = new Map<string, number>();
    for (const horizon of (Array.isArray(blend.perHorizon) ? blend.perHorizon : []).map(recordValue)) {
      for (const expert of (Array.isArray(horizon.experts) ? horizon.experts : []).map(recordValue)) {
        const expertId = String(expert.expertId ?? '').trim();
        const weight = finiteNumber(expert.effectiveWeight);
        if (!expertId || weight === null || weight <= 0 || weight > .15) continue;
        perExpert.set(expertId, Math.min(.15, (perExpert.get(expertId) ?? 0) + weight));
      }
    }
    if (!perExpert.size) continue;
    influencedRows += 1;
    const pnl = finiteNumber(experience.realizedPnl);
    const rewardReturn = finiteNumber(experience.rewardReturn);
    const closedAt = isoTimestamp(experience.closedAt);
    for (const [expertId, weight] of perExpert) {
      const aggregate = aggregates.get(expertId) ?? {
        expertId,
        influencedTrades: 0,
        realizedPnlSamples: 0,
        rewardReturnSamples: 0,
        wins: 0,
        losses: 0,
        breakeven: 0,
        weightSum: 0,
        weightedRealizedPnl: 0,
        weightedRewardReturn: 0,
        lastClosedAt: null
      };
      aggregate.influencedTrades += 1;
      aggregate.weightSum += weight;
      if (pnl !== null) {
        aggregate.realizedPnlSamples += 1;
        aggregate.weightedRealizedPnl += pnl * weight;
        if (pnl > 0) aggregate.wins += 1;
        else if (pnl < 0) aggregate.losses += 1;
        else aggregate.breakeven += 1;
      }
      if (rewardReturn !== null) {
        aggregate.rewardReturnSamples += 1;
        aggregate.weightedRewardReturn += rewardReturn * weight;
      }
      if (closedAt && (!aggregate.lastClosedAt || closedAt > aggregate.lastClosedAt)) {
        aggregate.lastClosedAt = closedAt;
      }
      aggregates.set(expertId, aggregate);
    }
  }

  const experts = [...aggregates.values()]
    .sort((left, right) => right.influencedTrades - left.influencedTrades || left.expertId.localeCompare(right.expertId))
    .map((item) => ({
      expertId: item.expertId,
      influencedTrades: item.influencedTrades,
      realizedPnlSamples: item.realizedPnlSamples,
      rewardReturnSamples: item.rewardReturnSamples,
      wins: item.wins,
      losses: item.losses,
      breakeven: item.breakeven,
      averageEffectiveWeight: item.influencedTrades > 0
        ? item.weightSum / item.influencedTrades
        : null,
      weightedRealizedPnl: item.realizedPnlSamples > 0
        ? item.weightedRealizedPnl
        : null,
      weightedRewardReturn: item.rewardReturnSamples > 0
        ? item.weightedRewardReturn
        : null,
      lastClosedAt: item.lastClosedAt
    }));
  const available = experts.length > 0;
  return {
    contractVersion: 'demo-expert-blend-pnl-association-v1',
    availability: available ? 'available' : 'unavailable',
    statusReason: available
      ? 'CLOSED_DEMO_EXPERIENCE_WITH_APPLIED_EXPERT_BLEND_AVAILABLE'
      : modelAvailable
        ? 'NO_CLOSED_DEMO_EXPERIENCE_WITH_APPLIED_EXPERT_BLEND'
        : 'DEMO_EXPERIENCE_MODEL_UNAVAILABLE',
    causalAttribution: false,
    interpretation: 'weight_scaled_association_not_incremental_causal_pnl',
    source: 'demo_experience_closed_unified_candidate',
    window: 'most_recent_5000_contract_rows',
    closedExperiencesWithContract: contractRows,
    influencedClosedExperiences: influencedRows,
    experts
  };
}

@Injectable()
export class ModelRegistryService {
  private unifiedProgressCache: { expiresAt: number; value: UnifiedTrainingProgress } | null = null;
  private feedbackSummaryCache: { expiresAt: number; value: Record<string, unknown> } | null = null;
  private feedbackCompactSummaryCache: {
    expiresAt: number;
    limit: number;
    value: Record<string, unknown>;
  } | null = null;
  private feedbackRoutingSummaryCache: {
    expiresAt: number;
    value: Record<string, unknown>;
  } | null = null;
  private fastProfitTelemetryCache: {
    expiresAt: number;
    value: FastProfitTelemetry;
  } | null = null;
  private expertPortfolioCache: {
    expiresAt: number;
    discardAt: number;
    value: Record<string, unknown>;
  } | null = null;
  private expertPortfolioRefresh: Promise<void> | null = null;
  private readonly coordinatorExpertRouterCache = new Map<string, {
    refreshAt: number;
    discardAt: number;
    value: Record<string, unknown>;
  }>();
  private readonly coordinatorExpertRouterRefreshes = new Map<string, Promise<void>>();
  private coordinatorExpertRouterRefreshTail: Promise<void> = Promise.resolve();
  private unifiedStatusCache = new Map<boolean, {
    expiresAt: number;
    value: Record<string, unknown>;
  }>();
  private unifiedStatusInFlight = new Map<boolean, Promise<Record<string, unknown>>>();

  constructor(
    @InjectModel('ModelVersion') private readonly versions: Model<RecordDocument>,
    @InjectModel('TrainingRun') private readonly runs: Model<RecordDocument>,
    @InjectModel('ModelPrediction') private readonly predictions: Model<RecordDocument>,
    @InjectModel('UnifiedDecision') private readonly unifiedDecisions: Model<RecordDocument>,
    @InjectModel('MarketCandle') private readonly candles: Model<RecordDocument>,
    @InjectModel('RlPolicy') private readonly policies: Model<RecordDocument>,
    @InjectModel('RlEpisode') private readonly episodes: Model<RecordDocument>,
    private readonly runtimeSettings: RuntimeSettingsService,
    @Optional() @InjectModel('DemoExperience') private readonly demoExperiences?: Model<RecordDocument>,
    @Optional() @InjectModel('SystemSetting') private readonly systemSettings?: Model<RecordDocument>
  ) {}

  async summary(): Promise<Record<string, unknown>> {
    const [versions, runs, predictions, policies, episodes, latestModel, latestNeuralChallenger, latestPolicy] = await Promise.all([
      this.versions.countDocuments(),
      this.runs.countDocuments(),
      this.predictions.countDocuments(),
      this.policies.countDocuments(),
      this.episodes.countDocuments(),
      this.versions.findOne().sort({ createdAt: -1 }).lean() as Promise<RecordDocument | null>,
      this.versions.findOne({
        $or: [
          { algorithm: { $in: [...tabmAlgorithms, ...causalTcnAlgorithms, ...causalSsmAlgorithms] } },
          { architecture: { $in: neuralArchitectureIds } },
          { 'architecture.id': { $in: neuralArchitectureIds } },
          { 'architecture.name': { $in: neuralArchitectureIds } },
          { 'architecture.type': { $in: neuralArchitectureIds } },
          { 'architecture.architecture': { $in: neuralArchitectureIds } }
        ]
      }).sort({ createdAt: -1 }).lean() as Promise<RecordDocument | null>,
      this.policies.findOne().sort({ createdAt: -1 }).lean() as Promise<RecordDocument | null>
    ]);
    return {
      versions,
      trainingRuns: runs,
      predictions,
      rlPolicies: policies,
      rlEpisodes: episodes,
      latestModel: latestModel ? this.cleanVersion(latestModel) : null,
      latestNeuralChallenger: latestNeuralChallenger ? this.cleanVersion(latestNeuralChallenger) : null,
      latestRlPolicy: latestPolicy ? this.cleanPolicy(latestPolicy) : null,
      deploymentPolicy: 'manual_approval_required'
    };
  }

  async latest(modelType: string, allowTrained: boolean, allowRejectedExploration = false): Promise<Record<string, unknown> | null> {
    const statuses = allowTrained ? [...modelStatuses] : ['approved', 'deployed'];
    const version = await this.versions.findOne({ modelType, status: { $in: statuses } }).sort({ createdAt: -1 }).lean() as RecordDocument | null;
    if (version) return this.cleanVersion(version);
    if (!allowRejectedExploration || modelType !== 'entry_decision_model') return null;
    const candidates = await this.versions.find({ modelType, status: 'rejected' }).sort({ createdAt: -1 }).limit(20).lean() as RecordDocument[];
    const selected = selectFastScalpDemoCandidate(candidates, fastScalpCandidatePolicy());
    return selected ? { ...this.cleanVersion(selected), explorationOnly: true, qualifiedForLive: false } : null;
  }

  async latestOpportunityShadowArtifact(
    rawSymbol: string,
    rawDecisionAt: string
  ): Promise<Record<string, unknown> | null> {
    const symbol = rawSymbol.trim().toUpperCase();
    const decisionAt = new Date(rawDecisionAt);
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) {
      throw new BadRequestException('OPPORTUNITY_SHADOW_ARTIFACT_SYMBOL_INVALID');
    }
    if (!Number.isFinite(decisionAt.getTime()) || decisionAt.toISOString() !== rawDecisionAt) {
      throw new BadRequestException('OPPORTUNITY_SHADOW_ARTIFACT_CLOCK_INVALID');
    }
    const version = await this.versions.findOne({
      modelType: 'unified_opportunity_5m',
      trainingSymbol: symbol,
      status: 'trained',
      createdAt: { $lte: decisionAt },
      'promotionGate.passed': true,
      artifactHash: { $type: 'string' }
    }).sort({ createdAt: -1 }).lean() as RecordDocument | null;
    if (!version) return null;
    const artifactHash = String(version.artifactHash ?? '').trim();
    const featureSet = Array.isArray(version.featureSet)
      ? version.featureSet.filter((value): value is string => typeof value === 'string')
      : [];
    if (!/^[a-f0-9]{64}$/.test(artifactHash) || featureSet.length !== 272) return null;
    return {
      contractVersion: 'opportunity-stage-a-exact-artifact-v1',
      modelVersion: version.modelVersion,
      modelType: version.modelType,
      trainingSymbol: version.trainingSymbol,
      algorithm: version.algorithm,
      artifactHash,
      artifactSchemaVersion: finiteNumber(version.artifactSchemaVersion),
      featureSet,
      stateVersion: version.stateVersion ?? null,
      featureSetVersion: version.featureSetVersion ?? null,
      labelContract: version.labelContract ?? {},
      promotionGate: cleanPromotionGate(version.promotionGate),
      createdAt: version.createdAt ?? null,
      pointInTimeSelection: true,
      researchOnly: true,
      executionAuthority: false
    };
  }

  async latestUnifiedBundle(trainingSymbol: string, allowTrained = false): Promise<Record<string, unknown> | null> {
    const symbol = trainingSymbol.trim().toUpperCase();
    if (!symbol) return null;
    const statuses = allowTrained ? [...modelStatuses] : ['approved', 'deployed'];
    const versions = await this.versions.find({ trainingSymbol: symbol, modelType: { $in: unifiedModelTypes }, status: { $in: statuses }, bundleId: { $exists: true, $ne: '' } }).sort({ createdAt: -1 }).limit(300).lean() as RecordDocument[];
    const selected = selectLatestUnifiedBundle(versions, statuses, symbol);
    return selected ? { bundleId: selected.bundleId, trainingSymbol: selected.trainingSymbol, heads: selected.heads.map((head) => this.cleanVersion(head)) } : null;
  }

  async latestUnifiedCandidateShadowBundle(trainingSymbol: string, algorithm?: string): Promise<Record<string, unknown> | null> {
    const symbol = trainingSymbol.trim().toUpperCase();
    if (!symbol) return null;
    const statuses = [...unifiedCandidateShadowStatuses];
    const requestedAlgorithm = algorithm?.trim().toLowerCase() || null;
    const versions = await this.versions.find({
      modelType: { $in: unifiedModelTypes },
      trainingSymbol: symbol,
      status: { $in: statuses },
      bundleId: { $exists: true, $ne: '' },
      ...(requestedAlgorithm ? { algorithm: requestedAlgorithm } : {})
    }).sort({ createdAt: -1 }).limit(300).lean() as RecordDocument[];
    const selected = selectLatestUnifiedBundle(versions, statuses, symbol);
    return selected ? {
      bundleId: selected.bundleId,
      trainingSymbol: selected.trainingSymbol,
      heads: selected.heads.map((head) => this.cleanVersion(head)),
      candidateShadow: true,
      executionEligible: false,
      requestedAlgorithm,
      allowedUse: 'research_inference_feedback_only'
    } : null;
  }

  async latestRlPolicy(
    allowEvaluated: boolean,
    allowRejectedExploration = false,
    symbol?: string,
    contract: RlPolicyContractFilter = {}
  ): Promise<Record<string, unknown> | null> {
    const statuses = allowEvaluated ? ['evaluated', 'approved_for_research'] : ['approved_for_research'];
    const exactContractQuery: Record<string, unknown> = {};
    for (const key of [
      'stateVersion',
      'timeframe',
      'featureCount',
      'featureSetHash',
      'labelContractVersion',
      'costModelVersion',
      'policyContractVersion',
      'actionContractVersion',
      'rewardContractVersion',
      'demoRewardDetailContractVersion',
      'temporalSplitContractVersion'
    ] as const) {
      const value = contract[key];
      if (value !== undefined) exactContractQuery[`trainingConfig.${key}`] = value;
    }
    const approvedQuery: Record<string, unknown> = {
      status: { $in: statuses },
      ...exactContractQuery
    };
    if (symbol) approvedQuery['trainingConfig.symbol'] = symbol.toUpperCase();
    const policy = await this.policies.findOne(approvedQuery).sort({ createdAt: -1 }).lean() as RecordDocument | null;
    if (policy) return this.cleanPolicy(policy);
    if (!allowRejectedExploration) return null;
    const query: Record<string, unknown> = {
      status: 'rejected',
      algorithm: 'ppo',
      ...exactContractQuery
    };
    if (symbol) query['trainingConfig.symbol'] = symbol.toUpperCase();
    const candidates = await this.policies.find(query).sort({ createdAt: -1 }).limit(20).lean() as RecordDocument[];
    const eligible = candidates.filter((candidate) => {
      const metrics = cleanMetrics(candidate.evaluationMetrics);
      return metrics.locked_holdout_evaluated === 1
        && Number.isFinite(metrics.selection_validation_total_return)
        && Number.isFinite(metrics.selection_walk_forward_mean_return)
        && Number.isFinite(metrics.locked_holdout_total_return)
        && Number.isFinite(metrics.locked_holdout_stress_total_return)
        && (metrics.selection_validation_max_drawdown ?? 1) <= .15
        && (metrics.selection_walk_forward_max_drawdown ?? 1) <= .15
        && (metrics.locked_holdout_max_drawdown ?? 1) <= .15
        && (metrics.locked_holdout_stress_max_drawdown ?? 1) <= .15;
    });
    const best = eligible.sort((left, right) => {
      const leftMetrics = cleanMetrics(left.evaluationMetrics); const rightMetrics = cleanMetrics(right.evaluationMetrics);
      const leftScore = Math.min(
        leftMetrics.selection_validation_total_return ?? -1,
        leftMetrics.selection_walk_forward_mean_return ?? -1,
        leftMetrics.locked_holdout_total_return ?? -1,
        leftMetrics.locked_holdout_stress_total_return ?? -1
      );
      const rightScore = Math.min(
        rightMetrics.selection_validation_total_return ?? -1,
        rightMetrics.selection_walk_forward_mean_return ?? -1,
        rightMetrics.locked_holdout_total_return ?? -1,
        rightMetrics.locked_holdout_stress_total_return ?? -1
      );
      return rightScore - leftScore;
    })[0];
    return best ? { ...this.cleanPolicy(best), explorationOnly: true, qualifiedForLive: false } : null;
  }

  async unifiedRlShadowFeedback(
    rawPolicyVersion: string | undefined,
    rawSymbol: string | undefined,
    limit: number
  ): Promise<Record<string, unknown>> {
    const requestedPolicyVersion = rawPolicyVersion?.trim() ?? '';
    const policyVersion = boundedRlIdentifier(requestedPolicyVersion);
    if (!policyVersion || policyVersion !== requestedPolicyVersion) {
      throw new BadRequestException('RL_SHADOW_FEEDBACK_POLICY_VERSION_INVALID');
    }
    const symbol = rawSymbol?.trim().toUpperCase() ?? '';
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) {
      throw new BadRequestException('RL_SHADOW_FEEDBACK_SYMBOL_INVALID');
    }
    if (!this.demoExperiences) {
      throw new BadRequestException('RL_SHADOW_FEEDBACK_EXPERIENCE_MODEL_UNAVAILABLE');
    }
    const windowLimit = Math.max(1, Math.min(1_000, Math.trunc(limit) || 250));
    const rows = await this.unifiedDecisions.aggregate<RecordDocument>([
      {
        $match: {
          symbol,
          'rlPolicyEvidence.policyVersion': policyVersion,
          'rlPolicyEvidence.action': { $in: [...unifiedRlActions] }
        }
      },
      { $sort: { timestamp: -1, _id: -1 } },
      { $limit: Math.min(2_000, windowLimit * 4) },
      {
        $lookup: {
          from: this.demoExperiences.collection.name,
          let: { requestedDecisionKey: '$decisionKey' },
          pipeline: [
            {
              $match: {
                $expr: { $eq: ['$decisionKey', '$$requestedDecisionKey'] },
                source: 'demo',
                strategy: 'unified_candidate',
                symbol,
                executionStatus: 'closed',
                maturity: 'mature',
                mature: true,
                trainingEligible: true
              }
            },
            { $sort: { maturedAt: -1, closedAt: -1, _id: -1 } },
            { $limit: 1 },
            {
              $project: {
                _id: 0,
                marketReturn: 1,
                actualCostReturn: 1,
                totalCostReturn: 1,
                rewardReturn: 1,
                maturedAt: 1,
                closedAt: 1
              }
            }
          ],
          as: 'experience'
        }
      },
      {
        $lookup: {
          from: this.predictions.collection.name,
          let: {
            requestedSymbol: '$symbol',
            requestedTimestamp: '$timestamp',
            requestedBundleId: '$bundleId'
          },
          pipeline: [
            {
              $match: {
                $expr: {
                  $and: [
                    { $eq: ['$symbol', '$$requestedSymbol'] },
                    { $eq: ['$timestamp', '$$requestedTimestamp'] },
                    { $eq: ['$metadata.bundleId', '$$requestedBundleId'] }
                  ]
                },
                timeframe: 'M1',
                horizon: '5m',
                modelType: 'unified_market_5m',
                'realizedOutcome.status': 'labeled'
              }
            },
            { $sort: { 'realizedOutcome.labeledAt': -1, _id: -1 } },
            { $limit: 1 },
            {
              $project: {
                _id: 0,
                marketReturn: '$realizedOutcome.rawReturn',
                transactionCostReturn: '$realizedOutcome.edgeReturn',
                maturedAt: {
                  $ifNull: [
                    '$realizedOutcome.labelEndTimestamp',
                    '$realizedOutcome.maturedAt'
                  ]
                }
              }
            }
          ],
          as: 'counterfactual'
        }
      },
      {
        $set: {
          experience: { $arrayElemAt: ['$experience', 0] },
          counterfactual: { $arrayElemAt: ['$counterfactual', 0] }
        }
      },
      {
        $project: {
          _id: 0,
          decisionKey: 1,
          policyVersion: '$rlPolicyEvidence.policyVersion',
          action: '$rlPolicyEvidence.action',
          baselineAction: '$action',
          session: '$attribution.context.session',
          decisionSymbol: '$symbol',
          experienceSymbol: '$symbol',
          marketReturn: {
            $ifNull: ['$experience.marketReturn', '$counterfactual.marketReturn']
          },
          actualCostReturn: {
            $ifNull: [
              '$experience.actualCostReturn',
              '$counterfactual.transactionCostReturn'
            ]
          },
          totalCostReturn: '$experience.totalCostReturn',
          baselineReward: '$experience.rewardReturn',
          maturedAt: {
            $ifNull: [
              '$experience.maturedAt',
              '$counterfactual.maturedAt'
            ]
          },
          closedAt: '$experience.closedAt',
          evidenceSource: {
            $cond: [
              { $ne: ['$experience', null] },
              'closed_demo_trade',
              'mature_counterfactual'
            ]
          }
        }
      },
      { $match: { marketReturn: { $type: 'number' }, maturedAt: { $ne: null } } },
      { $sort: { maturedAt: -1, decisionKey: 1 } },
      { $limit: Math.min(2_000, windowLimit * 2) }
    ]).exec() as RecordDocument[];
    return buildUnifiedRlShadowFeedback(rows, policyVersion, symbol, windowLimit);
  }

  async recent(limit: number, compact = false): Promise<Record<string, unknown>> {
    const [versions, runs, policies] = await Promise.all([
      this.versions.find().sort({ createdAt: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.runs.find().sort({ finishedAt: -1 }).limit(limit).lean() as Promise<RecordDocument[]>,
      this.policies.find().sort({ createdAt: -1 }).limit(limit).lean() as Promise<RecordDocument[]>
    ]);
    return {
      ...(compact ? { compact: true } : {}),
      models: versions.map((value) => compact
        ? this.cleanStatusVersion(value, true)
        : this.cleanVersion(value)),
      trainingRuns: runs.map((run) => compact
        ? cleanRecentTrainingRun(run)
        : cleanTrainingRun(run)),
      rlPolicies: policies.map((value) => compact
        ? this.cleanRecentPolicy(value)
        : this.cleanPolicy(value))
    };
  }

  async unifiedMarketProgress(limit: number): Promise<UnifiedTrainingProgress> {
    const boundedLimit = Math.max(1, Math.min(60, Math.floor(limit) || 24));
    const now = Date.now();
    if (this.unifiedProgressCache && this.unifiedProgressCache.expiresAt > now) {
      return limitUnifiedTrainingProgress(this.unifiedProgressCache.value, boundedLimit);
    }
    const modelTypes = [...unifiedModelTypes];
    const runs = await this.runs
      .find({ modelType: { $in: modelTypes }, 'parameters.bundleId': { $exists: true, $ne: '' } })
      .select({
        _id: 0,
        runId: 1,
        modelType: 1,
        algorithm: 1,
        status: 1,
        startedAt: 1,
        finishedAt: 1,
        'parameters.bundleId': 1,
        'parameters.algorithm': 1,
        'parameters.datasetVersion': 1,
        'parameters.sampleCount': 1,
        'metrics.samples': 1,
        'metrics.train_samples': 1,
        'metrics.validation_samples': 1,
        'metrics.test_samples': 1,
        'metrics.walk_forward_fold_count': 1,
        'metrics.walk_forward_seed_count': 1,
        'metrics.walk_forward_evaluation_count': 1,
        'metrics.stress_test_available': 1,
        'metrics.stress_test_cost_multiplier': 1,
        'metrics.quality_gate_passed': 1,
        'metrics.quality_gate_failure_count': 1,
        'metrics.test_net_return_proxy': 1,
        'metrics.test_sharpe_proxy': 1,
        'metrics.test_directional_hit_rate': 1,
        'metrics.test_balanced_accuracy': 1,
        'metrics.test_roc_auc_ovr_macro': 1,
        'metrics.test_max_drawdown_proxy': 1,
        'metrics.stress_test_net_return_proxy': 1
      })
      .sort({ finishedAt: 1, runId: 1 })
      .lean() as RecordDocument[];
    const bundleIds = [...new Set(runs.map((run) => String(run.parameters?.bundleId ?? '').trim()).filter(Boolean))];
    const [versions, shadowRows] = await Promise.all([
      bundleIds.length
        ? this.versions
          .find({ bundleId: { $in: bundleIds }, modelType: { $in: modelTypes } })
          .select({
            _id: 0,
            bundleId: 1,
            modelType: 1,
            modelVersion: 1,
            datasetVersion: 1,
            createdAt: 1,
            'trainingPeriod.start': 1,
            'trainingPeriod.end': 1
          })
          .lean() as Promise<RecordDocument[]>
        : Promise.resolve([]),
      bundleIds.length
        ? this.predictions.aggregate<RecordDocument>([
          {
            $match: {
              modelType: { $in: modelTypes },
              'metadata.bundleId': { $in: bundleIds }
            }
          },
          {
            $group: {
              _id: { bundleId: '$metadata.bundleId', modelType: '$modelType' },
              totalPredictions: { $sum: 1 },
              maturedPredictions: {
                $sum: { $cond: [{ $eq: ['$realizedOutcome.status', 'labeled'] }, 1, 0] }
              },
              excludedPredictions: {
                $sum: { $cond: [{ $eq: ['$realizedOutcome.status', 'excluded'] }, 1, 0] }
              },
              activePredictions: {
                $sum: {
                  $cond: [
                    {
                      $and: [
                        { $eq: ['$realizedOutcome.status', 'labeled'] },
                        { $ne: ['$prediction', 0] }
                      ]
                    },
                    1,
                    0
                  ]
                }
              },
              correctPredictions: {
                $sum: {
                  $cond: [
                    {
                      $and: [
                        { $eq: ['$realizedOutcome.status', 'labeled'] },
                        { $eq: ['$realizedOutcome.correct', true] }
                      ]
                    },
                    1,
                    0
                  ]
                }
              },
              activeCorrectPredictions: {
                $sum: {
                  $cond: [
                    {
                      $and: [
                        { $eq: ['$realizedOutcome.status', 'labeled'] },
                        { $ne: ['$prediction', 0] },
                        { $eq: ['$realizedOutcome.correct', true] }
                      ]
                    },
                    1,
                    0
                  ]
                }
              },
              confidenceSum: {
                $sum: {
                  $cond: [
                    { $eq: ['$realizedOutcome.status', 'labeled'] },
                    { $ifNull: ['$confidence', 0] },
                    0
                  ]
                }
              },
              netDirectionalReturn: {
                $sum: {
                  $cond: [
                    { $eq: ['$realizedOutcome.status', 'labeled'] },
                    { $ifNull: ['$realizedOutcome.directionalReturn', 0] },
                    0
                  ]
                }
              },
              firstPredictionAt: { $min: '$timestamp' },
              lastLabeledAt: { $max: '$realizedOutcome.labeledAt' }
            }
          }
        ]).exec()
        : Promise.resolve([])
    ]);
    const progress = buildUnifiedTrainingProgress({
      runs,
      versions,
      shadowRows,
      limit: 60
    });
    this.unifiedProgressCache = {
      expiresAt: now + unifiedProgressCacheTtlMs,
      value: progress
    };
    return limitUnifiedTrainingProgress(progress, boundedLimit);
  }

  async fastScalpStatus(): Promise<Record<string, unknown>> {
    const [versions, runs] = await Promise.all([
      this.versions.find({ modelType: 'entry_decision_model' }).sort({ createdAt: -1 }).limit(8).lean() as Promise<RecordDocument[]>,
      this.runs.find({ modelType: 'entry_decision_model' }).sort({ finishedAt: -1 }).limit(8).lean() as Promise<RecordDocument[]>
    ]);
    const selectedCandidate = selectFastScalpDemoCandidate(versions, fastScalpCandidatePolicy());
    const runtime = await this.runtimeSettings.values();
    return {
      strategy: 'fast_scalp', timeframe: 'M1', openingSeconds: Number.parseInt(process.env.FAST_SCALP_OPENING_SECONDS ?? '5', 10) || 5,
      latest: versions[0] ? this.cleanVersion(versions[0]) : null,
      selectedDemoCandidate: selectedCandidate ? this.cleanVersion(selectedCandidate) : null,
      demoExploration: {
        enabled: runtime.fastScalpDemoExplorationEnabled === true,
        rate: Number(runtime.fastScalpDemoExplorationRate),
        runtimeSource: 'effective_runtime_settings',
        qualifiedForLive: false,
        policy: fastScalpCandidatePolicy()
      },
      versions: versions.map((version) => this.cleanVersion(version)),
      trainingRuns: runs.map((run) => cleanTrainingRun(run))
    };
  }

  async unifiedMarketStatus(compact = false): Promise<Record<string, unknown>> {
    const now = Date.now();
    const cached = this.unifiedStatusCache.get(compact);
    if (cached && cached.expiresAt > now) return cached.value;
    const existing = this.unifiedStatusInFlight.get(compact);
    if (existing) return existing;
    const request = this.buildUnifiedMarketStatus(compact);
    this.unifiedStatusInFlight.set(compact, request);
    try {
      const value = await request;
      const ttlSeconds = Math.max(
        2,
        Math.min(
          30,
          Number.parseInt(process.env.UNIFIED_STATUS_CACHE_SECONDS ?? '5', 10) || 5
        )
      );
      this.unifiedStatusCache.set(compact, {
        expiresAt: Date.now() + ttlSeconds * 1_000,
        value
      });
      return value;
    } finally {
      this.unifiedStatusInFlight.delete(compact);
    }
  }

  private async buildUnifiedMarketStatus(compact: boolean): Promise<Record<string, unknown>> {
    const modelTypes = ['unified_market_5m', 'unified_market_15m', 'unified_market_30m'];
    const runtime = await this.runtimeSettings.values();
    const servingAlgorithm = String(
      process.env.UNIFIED_MARKET_TRAINING_ALGORITHM ?? 'lightgbm'
    ).trim().toLowerCase();
    const [headSnapshots, recentDecisions, approvedVersions, candidateVersions, rlPolicies] = await Promise.all([
      Promise.all(modelTypes.map(async (modelType) => {
        const [latest, run] = await Promise.all([
        this.versions.findOne({ modelType }, compact ? unifiedStatusVersionProjection : undefined).sort({ createdAt: -1 }).lean() as Promise<RecordDocument | null>,
        this.runs.findOne({ modelType }, compact ? unifiedStatusTrainingRunProjection : undefined).sort({ finishedAt: -1 }).lean() as Promise<RecordDocument | null>
        ]);
        return {
          modelType,
          horizonMinutes: Number.parseInt(modelType.match(/_(\d+)m$/)?.[1] ?? '0', 10),
          latest: latest ? this.cleanStatusVersion(latest, compact) : null,
          latestTrainingRun: run
            ? compact ? cleanCompactTrainingRun(run) : cleanTrainingRun(run)
            : null
        };
      })),
      this.unifiedDecisions.find({}, compact ? unifiedStatusDecisionProjection : undefined).sort({ timestamp: -1 }).limit(12).lean() as Promise<RecordDocument[]>,
      this.versions.find({ modelType: { $in: modelTypes }, status: { $in: ['approved', 'deployed'] }, bundleId: { $exists: true, $ne: '' } }, compact ? unifiedStatusVersionProjection : undefined).sort({ createdAt: -1 }).limit(300).lean() as Promise<RecordDocument[]>,
      this.versions.find({ modelType: { $in: modelTypes }, status: { $in: unifiedCandidateShadowStatuses }, bundleId: { $exists: true, $ne: '' } }, compact ? unifiedStatusVersionProjection : undefined).sort({ createdAt: -1 }).limit(300).lean() as Promise<RecordDocument[]>,
      this.policies.find({ algorithm: { $in: ['ppo', 'dqn'] } }, unifiedStatusPolicyProjection).sort({ createdAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>
    ]);
    const coherentBundle = selectLatestUnifiedBundle(approvedVersions, ['approved', 'deployed']);
    // Keep observability on the exact same flat-input serving lane used by the
    // worker. Sequence/neural challengers have a separate research runner and
    // must never make Dashboard/Telegram claim that TCN is the active flat
    // candidate merely because it was created more recently.
    const coherentCandidate = selectServingUnifiedCandidateBundle(
      candidateVersions,
      servingAlgorithm,
      unifiedCandidateShadowStatuses
    );
    const neuralCandidate = selectLatestUnifiedBundle(
      candidateVersions.filter((version) => isNeuralChallengerModel(version)),
      unifiedCandidateShadowStatuses
    );
    const trackedSymbols = [...new Set(
      (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD')
        .split(',').map((value) => value.trim().toUpperCase()).filter(Boolean)
    )];
    const perSymbol = Object.fromEntries(trackedSymbols.map((trainingSymbol) => {
      const approvedBundle = selectLatestUnifiedBundle(
        approvedVersions,
        ['approved', 'deployed'],
        trainingSymbol
      );
      const candidateBundle = selectServingUnifiedCandidateBundle(
        candidateVersions,
        servingAlgorithm,
        unifiedCandidateShadowStatuses,
        trainingSymbol
      );
      const neuralBundle = selectLatestUnifiedBundle(
        candidateVersions.filter((version) => isNeuralChallengerModel(version)),
        unifiedCandidateShadowStatuses,
        trainingSymbol
      );
      return [trainingSymbol, {
        trainingSymbol,
        approvedBundleId: approvedBundle?.bundleId ?? null,
        candidateBundleId: candidateBundle?.bundleId ?? null,
        neuralBundleId: neuralBundle?.bundleId ?? null,
        approvedHeads: approvedBundle?.heads.map((head) => this.cleanStatusVersion(head, compact)) ?? [],
        candidateHeads: candidateBundle?.heads.map((head) => this.cleanStatusVersion(head, compact)) ?? [],
        symbolLocalReady: approvedBundle !== null,
        legacyPooledArtifactsEligible: false
      }];
    }));
    const eligibleSymbols = trackedSymbols.filter((symbol) =>
      (perSymbol[symbol] as Record<string, unknown> | undefined)?.symbolLocalReady === true
    );
    const coherentHeads = new Map((coherentBundle?.heads ?? []).map((head) => [String(head.modelType), head]));
    const heads = headSnapshots.map((head) => ({
      ...head,
      approved: coherentHeads.has(head.modelType)
        ? this.cleanStatusVersion(coherentHeads.get(head.modelType)!, compact)
        : null
    }));
    const approved = coherentBundle?.heads ?? [];
    const expectedFeatureSet = JSON.stringify([...UNIFIED_MARKET_FEATURE_NAMES]);
    const fingerprints = new Set(approved.map((value) => JSON.stringify(value.featureSet ?? [])));
    const stateVersions = new Set(approved.map((value) => String(value.stateVersion ?? '')));
    const labelFingerprints = new Set(approved.map((value) => labelContractFingerprint(value.labelContract)));
    const featureContractReady = fingerprints.size === 1 && fingerprints.has(expectedFeatureSet);
    const bundleIdentityReady = coherentBundle !== null && approved.length === heads.length;
    const stateContractReady = stateVersions.size === 1 && stateVersions.has(UNIFIED_MARKET_STATE_VERSION);
    const stopAtrMultiplier = Math.max(.5, Number.parseFloat(process.env.UNIFIED_STOP_ATR_MULTIPLIER ?? '.75') || .75);
    const minimumRiskReward = Math.max(2, Number.parseFloat(process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2') || 2);
    const expectedLabelFingerprint = labelContractFingerprint({ version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3', costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1', stopAtrMultiplier, minimumRiskReward, targetAtrMultiplier: stopAtrMultiplier * minimumRiskReward });
    const labelContractReady = labelFingerprints.size === 1 && labelFingerprints.has(expectedLabelFingerprint);
    const bundleReady = bundleIdentityReady && featureContractReady && stateContractReady && labelContractReady;
    const paperEvaluationEnabled = (process.env.UNIFIED_MARKET_PAPER_ENABLED ?? 'true').toLowerCase() === 'true'
      && (process.env.PAPER_TRADING_ENABLED ?? 'true').toLowerCase() !== 'false';
    const candidatePaperEnabled = paperEvaluationEnabled
      && !bundleReady
      && coherentCandidate !== null
      && (process.env.UNIFIED_CANDIDATE_PAPER_ENABLED ?? 'false').toLowerCase() === 'true'
      && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
      && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
    const candidateDemoEnvironmentConfigured = !bundleReady
      && coherentCandidate !== null
      && (process.env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED ?? 'false').toLowerCase() === 'true'
      && runtime.unifiedCandidateDemoExecutionEnabled === true
      && (process.env.AUTO_TRADE_ENABLED ?? 'false').toLowerCase() === 'true'
      && (process.env.SIGNAL_ONLY_MODE ?? 'true').toLowerCase() === 'false'
      && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
      && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
    const candidateDemoQualityQualified = coherentCandidate !== null
      && coherentCandidate.heads.every(
        (head) => String(head.status ?? '') === 'trained'
      );
    // Kept in the response contract for old clients, but rejected models no
    // longer have execution authority at any layer. The legacy runtime value
    // is intentionally ignored.
    const candidateDemoRejectedExplorationConfigured = false;
    const candidateDemoQualityExecutionConfigured =
      candidateDemoEnvironmentConfigured && candidateDemoQualityQualified;
    const candidateDemoLaneConfigured = candidateDemoQualityExecutionConfigured
      || candidateDemoRejectedExplorationConfigured;
    const legacyExecutionLocked = (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true';
    const neuralCandidateAlgorithms = neuralCandidate
      ? [...new Set(neuralCandidate.heads.map((head) => modelAlgorithm(head)).filter(Boolean))]
      : [];
    const activeArchitectureHeads = bundleReady
      ? coherentBundle?.heads ?? []
      : coherentCandidate?.heads ?? [];
    return {
      compact,
      architecture: unifiedBundleArchitecture(activeArchitectureHeads),
      servingAlgorithm,
      symbolIsolationRequired: true,
      statusScope: 'symbol_local_bundles',
      perSymbol,
      eligibleSymbols,
      allTrackedSymbolsReady: trackedSymbols.length > 0
        && eligibleSymbols.length === trackedSymbols.length,
      trainingSymbol: coherentBundle?.trainingSymbol ?? coherentCandidate?.trainingSymbol ?? null,
      hybridPolicy: buildUnifiedHybridPolicyStatus(rlPolicies),
      bundleId: coherentBundle?.bundleId ?? null,
      inferenceMode: bundleReady ? 'approved_shadow' : candidateDemoLaneConfigured ? 'candidate_demo' : candidatePaperEnabled ? 'candidate_paper' : coherentCandidate ? 'candidate_shadow' : 'waiting',
      executionEligible: bundleReady,
      candidateShadowBundle: coherentCandidate ? {
        bundleId: coherentCandidate.bundleId,
        trainingSymbol: coherentCandidate.trainingSymbol,
        architecture: unifiedBundleArchitecture(coherentCandidate.heads),
        status: candidateDemoLaneConfigured ? 'candidate_demo' : candidatePaperEnabled ? 'candidate_paper' : 'candidate_shadow',
        stage: coherentCandidate.heads.some((head) => isNeuralChallengerModel(head))
          ? 'research_shadow'
          : candidateDemoRejectedExplorationConfigured
            ? 'candidate_demo_rejected_exploration'
          : candidateDemoQualityExecutionConfigured
            ? 'candidate_demo_direct'
            : candidatePaperEnabled
            ? 'candidate_paper'
            : 'candidate_shadow',
        executionEligible: false,
        allowedUse: candidateDemoRejectedExplorationConfigured
          ? 'controlled_rejected_model_demo_mt5_exploration_with_internal_audit'
          : candidateDemoQualityExecutionConfigured
          ? 'verified_demo_mt5_direct_with_internal_audit'
          : candidatePaperEnabled
            ? 'candidate_paper_exploration_only'
            : 'research_inference_feedback_only',
        qualityGatePassed: candidateDemoQualityQualified,
        rejectedExploration: candidateDemoRejectedExplorationConfigured,
        heads: coherentCandidate.heads.map((head) => this.cleanStatusVersion(head, compact))
      } : null,
      neuralChallenger: neuralCandidate ? {
        label: 'Neural Challenger',
        bundleId: neuralCandidate.bundleId,
        trainingSymbol: neuralCandidate.trainingSymbol,
        algorithm: neuralCandidateAlgorithms.length === 1 ? neuralCandidateAlgorithms[0] : 'mixed_neural',
        algorithms: neuralCandidateAlgorithms,
        architecture: unifiedBundleArchitecture(neuralCandidate.heads),
        status: 'research_shadow',
        stage: 'research_shadow',
        researchOnly: true,
        executionEligible: false,
        allowedUse: 'research_inference_feedback_only',
        heads: neuralCandidate.heads.map((head) => this.cleanStatusVersion(head, compact))
      } : null,
      stateVersion: UNIFIED_MARKET_STATE_VERSION,
      labelContract: {
        version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
        costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1',
        stopAtrMultiplier,
        minimumRiskReward,
        targetAtrMultiplier: stopAtrMultiplier * minimumRiskReward
      },
      state: [
        'M1 trigger',
        'M5 setup',
        'M15/H1 regime',
        'point-in-time calendar',
        'point-in-time structured news',
        'cost-adjusted minimum-2R labels'
      ],
      horizons: [5, 15, 30],
      minimumRiskReward,
      // `executionEligible` above remains the strict promotion result.  These
      // operational fields describe whether the isolated Demo lane can really
      // submit orders, including the separately opted-in rejected-model
      // exploration path.  Keeping them tied only to quality-passed heads made
      // the dashboard/Telegram claim execution was disabled while the worker
      // and broker boundary were in fact armed.
      executionEnabled: candidateDemoLaneConfigured,
      shadowOnly: !candidateDemoLaneConfigured,
      paperEvaluationEnabled,
      paperUsesTrainedHeads: candidatePaperEnabled,
      candidatePaperEnabled,
      candidateDemoDirectEnabled: candidateDemoLaneConfigured,
      candidateDemoExecutionConfigured: candidateDemoLaneConfigured,
      candidateDemoQualityExecutionConfigured,
      candidateDemoRejectedExplorationConfigured,
      candidateDemoEnvironmentConfigured,
      candidateDemoQualityQualified,
      candidateDemoBlockReasons: [
        ...(
          candidateDemoEnvironmentConfigured
          && !candidateDemoQualityQualified
          && !candidateDemoRejectedExplorationConfigured
            ? ['ALL_CANDIDATE_HEADS_MUST_PASS_QUALITY_GATE']
            : []
        )
      ],
      candidatePaperSafety: {
        executionEligible: false,
        directExecution: candidateDemoLaneConfigured,
        userFacingSignalOnly: false,
        paperRequired: false,
        riskGuardAllowed: candidateDemoLaneConfigured,
        mt5OrderAllowed: candidateDemoLaneConfigured,
        demoOnly: true,
        actualDemoAccountVerification: 'required_at_mt5_boundary'
      },
      legacyExecutionLocked,
      bundleReady,
      bundleBlockReasons: [
        ...(!bundleIdentityReady ? ['NO_COMPLETE_COHERENT_APPROVED_BUNDLE'] : []),
        ...(fingerprints.size > 1 || (approved.length > 0 && !featureContractReady) ? ['HEAD_FEATURE_CONTRACT_MISMATCH'] : []),
        ...(approved.length > 0 && !stateContractReady ? ['HEAD_STATE_CONTRACT_MISMATCH'] : []),
        ...(approved.length > 0 && !labelContractReady ? ['HEAD_LABEL_CONTRACT_MISMATCH'] : [])
      ],
      heads,
      recentDecisions: recentDecisions.map((item) => ({
        decisionKey: item.decisionKey,
        symbol: item.symbol,
        timestamp: item.timestamp,
        bundleId: item.bundleId ?? null,
        decision: item.decision,
        action: item.action ?? (
          item.riskDecision?.proposedDecision === 'buy' || item.riskDecision?.proposedDecision === 'sell'
            ? item.riskDecision.proposedDecision
            : item.riskDecision?.proposedDecision === 'waiting' ? 'waiting' : 'no_trade'
        ),
        dominantDirection: item.dominantDirection ?? item.attribution?.direction ?? null,
        executionStage: item.executionStage ?? null,
        executionEligible: item.riskDecision?.executionEligible === true,
        shadowDecision: item.riskDecision?.proposedDecision ?? null,
        confidence: finiteNumber(item.confidence) ?? 0,
        edgeR: finiteNumber(item.edgeR) ?? 0,
        newsBlackout: item.newsBlackout === true,
        newsQuality: item.newsQuality ?? 'missing',
        newsScore: finiteNumber(item.newsScore) ?? 0,
        newsConflict: item.newsConflict === true,
        calendarQuality: item.calendarQuality ?? 'missing',
        heads: Array.isArray(item.heads) ? item.heads : [],
        reasons: Array.isArray(item.reasons) ? item.reasons : [],
        paper: item.paper ?? null,
        demoExecution: item.demoExecution ?? null,
        factorSnapshot: item.attribution ?? null,
        gateChecks: Array.isArray(item.gateChecks) ? item.gateChecks : [],
        marketSnapshot: item.marketSnapshot ?? null,
        rlPolicyEvidence: item.rlPolicyEvidence ?? null,
        expertBlend: item.expertBlend ?? null,
        featureCount: Array.isArray(item.features) ? item.features.length : 0,
        featureVectorHash: item.featureVectorHash ?? null,
        signalId: item.signalId ?? null,
        executionSnapshot: item.executionSnapshot ?? null,
        stateVersion: item.stateVersion,
        labelContractVersion: item.labelContractVersion
      }))
    };
  }

  async unifiedMarketAnalytics(limit = 120): Promise<Record<string, unknown>> {
    const bounded = Math.max(12, Math.min(240, Math.trunc(limit) || 120));
    const [decisions, fastProfit, expertPortfolio, demoExpertRows] = await Promise.all([
      this.unifiedDecisions.find({}, {
        symbol: 1,
        timestamp: 1,
        action: 1,
        confidence: 1,
        edgeR: 1,
        directionalMass: 1,
        conditionalConfidence: 1,
        heads: 1,
        reasons: 1,
        riskDecision: 1,
        executionSnapshot: 1,
        marketSnapshot: 1,
        rlPolicyEvidence: 1,
        expertBlend: 1
      }).sort({ timestamp: -1 }).limit(bounded).lean() as Promise<RecordDocument[]>,
      this.fastProfitTelemetry(),
      this.expertPortfolio(),
      this.demoExperiences
        ? this.demoExperiences.find({
          source: 'demo',
          strategy: 'unified_candidate',
          executionStatus: 'closed',
          'expertBlend.contractVersion': 'bounded-demo-expert-blend-v1'
        }).select({
          expertBlend: 1,
          realizedPnl: 1,
          rewardReturn: 1,
          closedAt: 1
        }).sort({ closedAt: -1 }).limit(5_000).lean() as Promise<RecordDocument[]>
        : Promise.resolve([] as RecordDocument[])
    ]);
    return {
      ...buildUnifiedMarketAnalytics(decisions),
      fastProfit,
      expertPortfolio,
      expertPnlAssociation: buildDemoExpertPnlAssociation(
        demoExpertRows,
        Boolean(this.demoExperiences)
      )
    };
  }

  /**
   * Chart-ready, read-only algorithm inventory and Shadow evidence. Nothing in
   * this response grants order authority: the existing Unified coordinator is
   * still constrained by the independent runtime, broker and risk boundaries.
   */
  private unavailableExpertPortfolio(
    now: Date,
    statusReason: string
  ): Record<string, unknown> {
    return {
      ...buildExpertPortfolio({ now }),
      evidenceCoverage: {
        contractVersion: 'expert-router-evidence-window-v1',
        windowDays: expertRouterEvidenceWindowDays,
        windowStart: new Date(
          now.getTime() - expertRouterEvidenceWindowDays * 86_400_000
        ).toISOString(),
        windowEnd: now.toISOString(),
        rowsLoaded: 0,
        hardLimit: expertRouterEvidenceHardLimit,
        truncated: false,
        oldestMaturedAt: null,
        newestMaturedAt: null
      },
      materialization: {
        contractVersion: expertPortfolioMaterializationContract,
        generatedAt: now.toISOString(),
        complete: false,
        refreshInProgress: true,
        statusReason,
        rowsLoaded: 0,
        hardLimit: expertRouterEvidenceHardLimit,
        truncated: false
      }
    };
  }

  private validatedExpertPortfolioSnapshot(
    value: unknown,
    nowMs: number
  ): { value: Record<string, unknown>; generatedAt: number } | null {
    const snapshot = objectRecord(value);
    const materialization = objectRecord(snapshot.materialization);
    const routing = objectRecord(snapshot.routing);
    const scopes = Array.isArray(routing.scopes) ? routing.scopes : [];
    const generatedAt = new Date(String(materialization.generatedAt ?? '')).getTime();
    if (
      snapshot.contractVersion !== 'algorithm-expert-portfolio-v2'
      || materialization.contractVersion !== expertPortfolioMaterializationContract
      || !Number.isFinite(generatedAt)
      || generatedAt > nowMs + 60_000
      || nowMs - generatedAt > expertPortfolioMaximumStaleMs
      || (materialization.complete !== true && scopes.length > 0)
    ) return null;
    return { value: snapshot, generatedAt };
  }

  private async readStoredExpertPortfolio(
    nowMs: number
  ): Promise<{ value: Record<string, unknown>; generatedAt: number } | null> {
    if (!this.systemSettings) return null;
    const read = (this.systemSettings.findOne({ key: expertPortfolioSettingKey })
      .select({ _id: 0, value: 1 }).lean() as Promise<RecordDocument | null>)
      .then((stored) => this.validatedExpertPortfolioSnapshot(stored?.value, nowMs))
      .catch(() => null);
    // The analytics endpoint is polled by dashboards and agent status. A
    // degraded database must not turn this tiny durable lookup into another
    // order-loop-sized stall.
    return Promise.race([
      read,
      new Promise<null>((resolve) => setTimeout(() => resolve(null), 750))
    ]);
  }

  private expertPortfolioResponse(
    value: Record<string, unknown>,
    nowMs: number,
    refreshInProgress: boolean
  ): Record<string, unknown> {
    const materialization = objectRecord(value.materialization);
    const generatedAt = new Date(String(materialization.generatedAt ?? '')).getTime();
    const ageMs = Number.isFinite(generatedAt)
      ? Math.max(0, nowMs - generatedAt)
      : null;
    return {
      ...value,
      materialization: {
        ...materialization,
        servedAt: new Date(nowMs).toISOString(),
        ageSeconds: ageMs === null ? null : ageMs / 1_000,
        stale: ageMs === null || ageMs > expertPortfolioCacheTtlMs,
        refreshInProgress
      }
    };
  }

  private scheduleExpertPortfolioRefresh(): void {
    if (this.expertPortfolioRefresh) return;
    let refresh!: Promise<void>;
    refresh = Promise.resolve()
      .then(() => this.rebuildExpertPortfolio())
      .then(() => undefined)
      .catch((error: unknown) => {
        const now = Date.now();
        if (this.expertPortfolioCache?.discardAt && this.expertPortfolioCache.discardAt > now) {
          return;
        }
        const reason = String(error instanceof Error ? error.message : error)
          .replace(/[^A-Za-z0-9_.:-]/g, '_')
          .slice(0, 120);
        const value = this.unavailableExpertPortfolio(
          new Date(now),
          `EXPERT_PORTFOLIO_REFRESH_FAILED:${reason || 'UNKNOWN'}`
        );
        this.expertPortfolioCache = {
          expiresAt: now + 5_000,
          discardAt: now + 30_000,
          value
        };
      })
      .finally(() => {
        if (this.expertPortfolioRefresh === refresh) this.expertPortfolioRefresh = null;
      });
    this.expertPortfolioRefresh = refresh;
  }

  async expertPortfolio(): Promise<Record<string, unknown>> {
    const now = Date.now();
    const cached = this.expertPortfolioCache;
    if (cached && cached.discardAt > now) {
      if (cached.expiresAt <= now) this.scheduleExpertPortfolioRefresh();
      return this.expertPortfolioResponse(
        cached.value,
        now,
        cached.expiresAt <= now || this.expertPortfolioRefresh !== null
      );
    }
    if (cached) this.expertPortfolioCache = null;

    const stored = await this.readStoredExpertPortfolio(now);
    if (stored) {
      this.expertPortfolioCache = {
        expiresAt: stored.generatedAt + expertPortfolioCacheTtlMs,
        discardAt: stored.generatedAt + expertPortfolioMaximumStaleMs,
        value: stored.value
      };
      const stale = stored.generatedAt + expertPortfolioCacheTtlMs <= now;
      if (stale) this.scheduleExpertPortfolioRefresh();
      return this.expertPortfolioResponse(stored.value, now, stale);
    }

    this.scheduleExpertPortfolioRefresh();
    const unavailable = this.unavailableExpertPortfolio(
      new Date(now),
      'DURABLE_EXPERT_PORTFOLIO_NOT_READY_FAIL_CLOSED'
    );
    this.expertPortfolioCache = {
      expiresAt: now + 5_000,
      discardAt: now + 30_000,
      value: unavailable
    };
    return this.expertPortfolioResponse(unavailable, now, true);
  }

  private async rebuildExpertPortfolio(): Promise<Record<string, unknown>> {
    const now = Date.now();
    const evidenceWindow = expertRouterEvidenceWindow(now);
    const [
      predictions,
      recentArtifacts,
      policies,
      decisions,
      runtime,
      specialistSnapshot,
      foundationHistoricalSnapshot,
      unifiedStatusValue
    ] = await Promise.all([
      this.predictions.aggregate(
        expertRouterEvidenceAggregationPipeline(
          evidenceWindow.query,
          evidenceWindow.hardLimit
        ) as never[]
      ).allowDiskUse(true).option({ maxTimeMS: 120_000 }).exec() as Promise<RecordDocument[]>,
      this.versions.find({}).select({
        _id: 0,
        modelVersion: 1,
        modelType: 1,
        algorithm: 1,
        architecture: 1,
        status: 1,
        stateVersion: 1,
        featureSetVersion: 1,
        labelContract: 1,
        createdAt: 1
      }).sort({ createdAt: -1 }).limit(300).lean() as Promise<RecordDocument[]>,
      this.policies.find({}).select({
        _id: 0,
        policyVersion: 1,
        algorithm: 1,
        status: 1,
        createdAt: 1
      }).sort({ createdAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>,
      this.unifiedDecisions.find({}).select({
        _id: 0,
        timestamp: 1,
        newsQuality: 1,
        newsScore: 1,
        calendarQuality: 1,
        rlPolicyEvidence: 1
      }).sort({ timestamp: -1 }).limit(500).lean() as Promise<RecordDocument[]>,
      this.runtimeSettings.snapshot(),
      readSpecialistShadowSnapshot(),
      readFoundationHistoricalSnapshot(),
      // Reuse the canonical bundle/contract readiness calculation. If that
      // bounded status query fails, the portfolio must say "unavailable"
      // instead of inferring activity from old artifacts or predictions.
      this.unifiedMarketStatus(true).catch(() => null)
    ]);
    const boundedEvidence = boundedExpertRouterEvidenceRows(
      predictions,
      evidenceWindow.hardLimit
    );
    const evidenceTruncated = boundedEvidence.truncated;
    const evidencePredictions = boundedEvidence.rows;
    const knownVersions = new Set(
      recentArtifacts.map((artifact) => String(artifact.modelVersion ?? ''))
    );
    const missingVersionIds = [...new Set(evidencePredictions
      .map((prediction) => String(prediction.modelVersion ?? '').trim())
      .filter((version) => version && !knownVersions.has(version))
    )].slice(0, 500);
    const missingArtifacts = missingVersionIds.length
      ? await this.versions.find({ modelVersion: { $in: missingVersionIds } }).select({
          _id: 0,
          modelVersion: 1,
          modelType: 1,
          algorithm: 1,
          architecture: 1,
          status: 1,
          stateVersion: 1,
          featureSetVersion: 1,
          labelContract: 1,
          createdAt: 1
        }).lean() as RecordDocument[]
      : [];
    const coordinatorSetting = runtime.settings.find(
      (setting) => setting.key === 'unifiedCandidateDemoExecutionEnabled'
    );
    const unifiedStatus = unifiedStatusValue && typeof unifiedStatusValue === 'object'
      ? unifiedStatusValue as Record<string, unknown>
      : null;
    const currentBundleStatusObserved =
      typeof unifiedStatus?.bundleReady === 'boolean'
      && typeof unifiedStatus?.executionEligible === 'boolean';
    const built = buildExpertPortfolio({
      predictions: evidencePredictions,
      artifacts: [...recentArtifacts, ...missingArtifacts],
      policies,
      decisions,
      specialistSnapshot,
      foundationHistoricalSnapshot,
      now: new Date(now),
      runtime: {
        configuredMode: runtime.configuredMode,
        liveTradingEnabled: runtime.liveTradingEnabled,
        coordinatorExecutionConfigured:
          runtime.configuredMode === 'demo'
          && runtime.liveTradingEnabled === false
          && coordinatorSetting?.value === true,
        currentBundleStatusObserved,
        currentApprovedBundleAvailable:
          currentBundleStatusObserved && unifiedStatus?.bundleReady === true,
        currentExecutionEligible:
          currentBundleStatusObserved && unifiedStatus?.executionEligible === true,
        currentInferenceMode:
          currentBundleStatusObserved && typeof unifiedStatus?.inferenceMode === 'string'
            ? unifiedStatus.inferenceMode
            : null,
        currentBundleBlockReasons:
          currentBundleStatusObserved && Array.isArray(unifiedStatus?.bundleBlockReasons)
            ? unifiedStatus.bundleBlockReasons
              .map((reason) => String(reason ?? '').trim())
              .filter(Boolean)
              .slice(0, 16)
            : []
      }
    });
    const matureTimes = evidencePredictions
      .map((item) => new Date(String(item.realizedOutcome?.maturedAt ?? '')).getTime())
      .filter(Number.isFinite);
    const matureBounds = matureTimes.reduce(
      (bounds, value) => ({
        oldest: Math.min(bounds.oldest, value),
        newest: Math.max(bounds.newest, value)
      }),
      { oldest: Number.POSITIVE_INFINITY, newest: Number.NEGATIVE_INFINITY }
    );
    let value: Record<string, unknown> = {
      ...built,
      evidenceCoverage: {
        contractVersion: 'expert-router-evidence-window-v1',
        windowDays: evidenceWindow.windowDays,
        windowStart: evidenceWindow.windowStart.toISOString(),
        windowEnd: new Date(now).toISOString(),
        rowsLoaded: evidencePredictions.length,
        rowsAvailableAtBoundary: predictions.length,
        hardLimit: evidenceWindow.hardLimit,
        truncated: evidenceTruncated,
        samplingContract: expertRouterEvidenceSamplingContract,
        perScopeLineageLimit: expertRouterEvidencePerScopeLineageLimit,
        overlappingDecisionBucketsDeduplicated: true,
        oldestMaturedAt: matureTimes.length
          ? new Date(matureBounds.oldest).toISOString()
          : null,
        newestMaturedAt: matureTimes.length
          ? new Date(matureBounds.newest).toISOString()
          : null
      },
      materialization: {
        contractVersion: expertPortfolioMaterializationContract,
        generatedAt: new Date(now).toISOString(),
        complete: true,
        refreshInProgress: false,
        statusReason: evidenceTruncated
          ? 'COMPLETE_BOUNDED_SCOPE_LINEAGE_SAMPLE_GLOBAL_TRANSPORT_CAP_APPLIED'
          : 'COMPLETE_BOUNDED_SCOPE_LINEAGE_31_DAY_EVIDENCE_SAMPLE',
        rowsLoaded: evidencePredictions.length,
        rowsAvailableAtBoundary: predictions.length,
        hardLimit: evidenceWindow.hardLimit,
        truncated: evidenceTruncated,
        samplingContract: expertRouterEvidenceSamplingContract,
        perScopeLineageLimit: expertRouterEvidencePerScopeLineageLimit,
        overlappingDecisionBucketsDeduplicated: true
      }
    };
    if (Buffer.byteLength(JSON.stringify(value), 'utf8') > expertPortfolioMaximumStoredBytes) {
      value = this.unavailableExpertPortfolio(
        new Date(now),
        'MATERIALIZED_EXPERT_PORTFOLIO_TOO_LARGE_FAIL_CLOSED'
      );
    }
    if (this.systemSettings) {
      await this.systemSettings.findOneAndUpdate(
        { key: expertPortfolioSettingKey },
        { $set: { value } },
        { upsert: true, setDefaultsOnInsert: true }
      );
    }
    this.expertPortfolioCache = {
      // Normalization and causal history over tens of thousands of outcomes
      // is intentionally cached; exact current opinions are fetched through
      // their separate timestamp-bound endpoint.
      expiresAt: now + expertPortfolioCacheTtlMs,
      discardAt: now + expertPortfolioMaximumStaleMs,
      value
    };
    return value;
  }

  async expertRouter(filter: ExpertRouterFilter): Promise<Record<string, unknown>> {
    return selectExpertRouterView(await this.expertPortfolio(), filter);
  }

  private coordinatorRouterSettingKey(symbol: string): string {
    return `materializedCoordinatorExpertRouterV1:${symbol}`;
  }

  private validatedCoordinatorRouterSnapshot(
    value: unknown,
    symbol: string,
    nowMs: number
  ): { value: Record<string, unknown>; generatedAt: number } | null {
    const snapshot = objectRecord(value);
    const materialization = objectRecord(snapshot.materialization);
    const routing = objectRecord(snapshot.routing);
    const generatedAt = new Date(String(materialization.generatedAt ?? '')).getTime();
    const complete = materialization.complete === true;
    const scopes = Array.isArray(routing.scopes)
      ? routing.scopes.map(objectRecord)
      : [];
    if (
      snapshot.contractVersion !== 'algorithm-expert-portfolio-v2'
      || snapshot.executionAuthority !== 'existing_unified_coordinator_only'
      || routing.contractVersion !== 'bounded-demo-advisory-algorithm-moe-v2'
      || routing.executionAllowed !== false
      || materialization.contractVersion
        !== COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT
      || String(materialization.symbol ?? '').trim().toUpperCase() !== symbol
      || !Number.isFinite(generatedAt)
      || generatedAt > nowMs + 60_000
      || nowMs - generatedAt > coordinatorExpertRouterMaximumStaleMs
      || (complete
        && materialization.truncated === true
        && materialization.samplingContract !== expertRouterEvidenceSamplingContract)
      || (complete && ![true, false].includes(materialization.truncated))
      || (!complete && scopes.length > 0)
      || scopes.some((scope) => String(scope.symbol ?? '').trim().toUpperCase() !== symbol)
    ) return null;
    return { value: snapshot, generatedAt };
  }

  private cacheCoordinatorRouterSnapshot(
    symbol: string,
    snapshot: { value: Record<string, unknown>; generatedAt: number },
    nowMs: number
  ): void {
    this.coordinatorExpertRouterCache.set(symbol, {
      refreshAt: Math.min(
        snapshot.generatedAt + coordinatorExpertRouterCacheTtlMs,
        nowMs + coordinatorExpertRouterCacheTtlMs
      ),
      discardAt: snapshot.generatedAt + coordinatorExpertRouterMaximumStaleMs,
      value: snapshot.value
    });
  }

  private async readStoredCoordinatorRouter(
    symbol: string,
    nowMs: number
  ): Promise<{ value: Record<string, unknown>; generatedAt: number } | null> {
    if (!this.systemSettings) return null;
    try {
      const read = this.systemSettings.findOne({
        key: this.coordinatorRouterSettingKey(symbol)
      }).select({ _id: 0, value: 1 }).lean() as Promise<RecordDocument | null>;
      const stored = await Promise.race([
        read,
        new Promise<null>((resolve) => setTimeout(() => resolve(null), 750))
      ]);
      return this.validatedCoordinatorRouterSnapshot(stored?.value, symbol, nowMs);
    } catch {
      return null;
    }
  }

  private async storeCoordinatorRouter(value: Record<string, unknown>): Promise<void> {
    if (!this.systemSettings) return;
    const materialization = objectRecord(value.materialization);
    const symbol = String(materialization.symbol ?? '').trim().toUpperCase();
    if (!symbol) return;
    await this.systemSettings.findOneAndUpdate(
      { key: this.coordinatorRouterSettingKey(symbol) },
      { $set: { value } },
      { upsert: true, setDefaultsOnInsert: true }
    );
  }

  private coordinatorRouterFailureValue(input: {
    symbol: string;
    now: Date;
    statusReason: string;
    rowsLoaded?: number;
    hardLimit?: number;
    evidenceWindowStart?: Date;
  }): Record<string, unknown> {
    const value = unavailableCoordinatorExpertRouter({
      symbol: input.symbol,
      now: input.now,
      statusReason: input.statusReason
    });
    return {
      ...value,
      materialization: {
        ...objectRecord(value.materialization),
        complete: false,
        refreshInProgress: false,
        rowsLoaded: input.rowsLoaded ?? 0,
        hardLimit: input.hardLimit ?? expertRouterEvidenceHardLimit,
        truncated: (input.rowsLoaded ?? 0) > (input.hardLimit ?? expertRouterEvidenceHardLimit),
        evidenceWindowStart: input.evidenceWindowStart?.toISOString() ?? null,
        evidenceWindowEnd: input.now.toISOString()
      }
    };
  }

  private async rebuildCoordinatorRouter(symbol: string): Promise<void> {
    const nowMs = Date.now();
    const now = new Date(nowMs);
    const evidenceWindow = expertRouterEvidenceWindow(nowMs);
    const boundaryPredictions = await this.predictions.aggregate(
      expertRouterEvidenceAggregationPipeline({
        ...evidenceWindow.query,
        symbol,
        timeframe: 'M1',
        horizon: { $in: [...coordinatorExpertRouterHorizons] }
      }, evidenceWindow.hardLimit) as never[]
    ).allowDiskUse(true).option({ maxTimeMS: 120_000 }).exec() as RecordDocument[];
    const boundedEvidence = boundedExpertRouterEvidenceRows(
      boundaryPredictions,
      evidenceWindow.hardLimit
    );
    const evidenceTruncated = boundedEvidence.truncated;
    const predictions = boundedEvidence.rows;

    const modelVersions = [...new Set(predictions
      .map((prediction) => String(prediction.modelVersion ?? '').trim())
      .filter(Boolean))];
    const versionQueryBytes = Buffer.byteLength(JSON.stringify(modelVersions), 'utf8');
    if (versionQueryBytes > 1024 * 1024) {
      const value = this.coordinatorRouterFailureValue({
        symbol,
        now,
        statusReason: 'MODEL_LINEAGE_QUERY_TOO_LARGE_FAIL_CLOSED',
        rowsLoaded: predictions.length,
        hardLimit: evidenceWindow.hardLimit,
        evidenceWindowStart: evidenceWindow.windowStart
      });
      await this.storeCoordinatorRouter(value);
      this.cacheCoordinatorRouterSnapshot(
        symbol,
        { value, generatedAt: nowMs },
        nowMs
      );
      return;
    }
    const [artifacts, runtime] = await Promise.all([
      modelVersions.length
        ? this.versions.find({ modelVersion: { $in: modelVersions } }).select({
          _id: 0,
          modelVersion: 1,
          modelType: 1,
          algorithm: 1,
          architecture: 1,
          status: 1,
          stateVersion: 1,
          featureSetVersion: 1,
          labelContract: 1,
          createdAt: 1
        }).lean() as Promise<RecordDocument[]>
        : Promise.resolve([] as RecordDocument[]),
      this.runtimeSettings.snapshot()
    ]);
    const coordinatorSetting = runtime.settings.find(
      (setting) => setting.key === 'unifiedCandidateDemoExecutionEnabled'
    );
    const built = buildCoordinatorExpertRouter({
      predictions,
      artifacts,
      now,
      runtime: {
        configuredMode: runtime.configuredMode,
        liveTradingEnabled: runtime.liveTradingEnabled,
        coordinatorExecutionConfigured:
          runtime.configuredMode === 'demo'
          && runtime.liveTradingEnabled === false
          && coordinatorSetting?.value === true
      }
    });
    let value: Record<string, unknown> = {
      ...built,
      materialization: {
        contractVersion: COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT,
        symbol,
        generatedAt: now.toISOString(),
        complete: true,
        refreshInProgress: false,
        statusReason: evidenceTruncated
          ? 'COMPLETE_BOUNDED_SCOPE_LINEAGE_SAMPLE_GLOBAL_TRANSPORT_CAP_APPLIED'
          : 'COMPLETE_BOUNDED_SYMBOL_SCOPE_LINEAGE_31_DAY_EVIDENCE_SAMPLE',
        rowsLoaded: predictions.length,
        rowsAvailableAtBoundary: boundaryPredictions.length,
        hardLimit: evidenceWindow.hardLimit,
        truncated: evidenceTruncated,
        samplingContract: expertRouterEvidenceSamplingContract,
        perScopeLineageLimit: expertRouterEvidencePerScopeLineageLimit,
        overlappingDecisionBucketsDeduplicated: true,
        evidenceWindowStart: evidenceWindow.windowStart.toISOString(),
        evidenceWindowEnd: now.toISOString()
      }
    };
    if (Buffer.byteLength(JSON.stringify(value), 'utf8') > coordinatorExpertRouterMaximumStoredBytes) {
      value = this.coordinatorRouterFailureValue({
        symbol,
        now,
        statusReason: 'MATERIALIZED_ROUTER_TOO_LARGE_FAIL_CLOSED',
        rowsLoaded: predictions.length,
        hardLimit: evidenceWindow.hardLimit,
        evidenceWindowStart: evidenceWindow.windowStart
      });
    }
    await this.storeCoordinatorRouter(value);
    this.cacheCoordinatorRouterSnapshot(
      symbol,
      { value, generatedAt: nowMs },
      nowMs
    );
  }

  private scheduleCoordinatorRouterRefresh(symbol: string): void {
    if (this.coordinatorExpertRouterRefreshes.has(symbol)) return;
    let queued!: Promise<void>;
    queued = this.coordinatorExpertRouterRefreshTail
      .catch(() => undefined)
      .then(() => this.rebuildCoordinatorRouter(symbol))
      .catch((error: unknown) => {
        const now = new Date();
        const current = this.coordinatorExpertRouterCache.get(symbol);
        if (current && current.discardAt > now.getTime()) return;
        const reason = String(error instanceof Error ? error.message : error)
          .replace(/[^A-Za-z0-9_.:-]/g, '_')
          .slice(0, 120);
        const value = this.coordinatorRouterFailureValue({
          symbol,
          now,
          statusReason: `MATERIALIZATION_REFRESH_FAILED:${reason || 'UNKNOWN'}`
        });
        this.cacheCoordinatorRouterSnapshot(
          symbol,
          { value, generatedAt: now.getTime() },
          now.getTime()
        );
      })
      .finally(() => {
        if (this.coordinatorExpertRouterRefreshes.get(symbol) === queued) {
          this.coordinatorExpertRouterRefreshes.delete(symbol);
        }
      });
    this.coordinatorExpertRouterRefreshes.set(symbol, queued);
    // Serialize refreshes across symbols so a startup burst cannot launch
    // several 31-day scans against MongoDB at once.
    this.coordinatorExpertRouterRefreshTail = queued;
  }

  /**
   * Non-blocking order-loop read. A missing/expired snapshot immediately
   * returns a contract-valid zero-weight value while a serialized background
   * materialization is scheduled.
   */
  async coordinatorExpertRouter(symbol: string): Promise<Record<string, unknown>> {
    const normalizedSymbol = symbol.trim().toUpperCase();
    const nowMs = Date.now();
    const cached = this.coordinatorExpertRouterCache.get(normalizedSymbol);
    if (cached && cached.discardAt > nowMs) {
      if (cached.refreshAt <= nowMs) this.scheduleCoordinatorRouterRefresh(normalizedSymbol);
      return cached.value;
    }
    if (cached) this.coordinatorExpertRouterCache.delete(normalizedSymbol);

    const stored = await this.readStoredCoordinatorRouter(normalizedSymbol, nowMs);
    if (stored) {
      this.cacheCoordinatorRouterSnapshot(normalizedSymbol, stored, nowMs);
      if (stored.generatedAt + coordinatorExpertRouterCacheTtlMs <= nowMs) {
        this.scheduleCoordinatorRouterRefresh(normalizedSymbol);
      }
      return stored.value;
    }

    this.scheduleCoordinatorRouterRefresh(normalizedSymbol);
    const unavailable = unavailableCoordinatorExpertRouter({
      symbol: normalizedSymbol,
      now: new Date(nowMs),
      statusReason: 'MATERIALIZED_ROUTER_NOT_READY_FAIL_CLOSED'
    });
    this.coordinatorExpertRouterCache.set(normalizedSymbol, {
      refreshAt: nowMs + 5_000,
      discardAt: nowMs + 30_000,
      value: unavailable
    });
    return unavailable;
  }

  /**
   * Exact-event, internal-only Shadow opinions for the Unified coordinator.
   * The query is deliberately not a generic prediction search: callers cannot
   * select a source, timeframe, arbitrary horizon or stale timestamp window.
   */
  async coordinatorExpertOpinions(
    rawSymbol: string,
    rawTimestamp: string
  ): Promise<Record<string, unknown>> {
    const symbol = rawSymbol.trim().toUpperCase();
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) {
      throw new BadRequestException('COORDINATOR_EXPERT_SYMBOL_INVALID');
    }
    const timestamp = new Date(rawTimestamp);
    if (!Number.isFinite(timestamp.getTime()) || timestamp.toISOString() !== rawTimestamp) {
      throw new BadRequestException('COORDINATOR_EXPERT_TIMESTAMP_INVALID');
    }
    const rows = await this.predictions.find({
      symbol,
      timeframe: 'M1',
      timestamp,
      horizon: { $in: ['5m', '15m', '30m'] },
      'metadata.researchOnly': true,
      'metadata.feedbackEligible': true,
      'metadata.executionEligible': false
    }).select({
      _id: 0,
      modelVersion: 1,
      modelType: 1,
      symbol: 1,
      timeframe: 1,
      timestamp: 1,
      horizon: 1,
      prediction: 1,
      probabilityUp: 1,
      probabilityDown: 1,
      probabilityNoTrade: 1,
      'metadata.algorithm': 1,
      'metadata.architecture': 1,
      'metadata.stateVersion': 1,
      'metadata.featureSetVersion': 1,
      'metadata.labelContractVersion': 1,
      'metadata.fillPolicy': 1,
      'metadata.costModelVersion': 1,
      'metadata.bundleId': 1,
      'metadata.source': 1,
      'metadata.modelStatus': 1,
      'metadata.researchOnly': 1,
      'metadata.feedbackEligible': 1,
      'metadata.executionEligible': 1,
      'metadata.visionSharpDecisionEvidence': 1
    }).sort({ horizon: 1, modelVersion: 1 }).limit(32).lean() as RecordDocument[];
    const opinions = rows.flatMap((row) => {
      const metadata = recordValue(row.metadata);
      const required = (value: unknown, maximum = 240): string | null => {
        const text = String(value ?? '').trim();
        return text && text.length <= maximum && /^[A-Za-z0-9_.:+/-]+$/.test(text)
          ? text
          : null;
      };
      const algorithm = required(metadata.algorithm ?? metadata.source);
      const stateVersion = required(metadata.stateVersion);
      const featureSetVersion = required(metadata.featureSetVersion);
      const labelContractVersion = required(metadata.labelContractVersion);
      const fillPolicy = required(metadata.fillPolicy);
      const costModelVersion = required(metadata.costModelVersion);
      const modelVersion = required(row.modelVersion);
      const modelType = required(row.modelType);
      const horizon = required(row.horizon, 16);
      const prediction = finiteNumber(row.prediction);
      const down = finiteNumber(row.probabilityDown);
      const flat = finiteNumber(row.probabilityNoTrade);
      const up = finiteNumber(row.probabilityUp);
      const total = (down ?? 0) + (flat ?? 0) + (up ?? 0);
      if (
        !algorithm || !stateVersion || !featureSetVersion
        || !labelContractVersion || !fillPolicy
        || !costModelVersion || !modelVersion || !modelType
        || !['5m', '15m', '30m'].includes(horizon ?? '')
        || ![-1, 0, 1].includes(prediction ?? Number.NaN)
        || down === null || flat === null || up === null
        || down < 0 || flat < 0 || up < 0
        || down > 1 || flat > 1 || up > 1
        || !(total > 0) || Math.abs(total - 1) > .08
      ) return [];
      const architectureValue = metadata.architecture;
      const architecture = required(
        typeof architectureValue === 'string'
          ? architectureValue
          : recordValue(architectureValue).id
            ?? recordValue(architectureValue).name
      );
      return [{
        modelVersion,
        modelType,
        symbol,
        timeframe: 'M1',
        timestamp: timestamp.toISOString(),
        horizon,
        prediction,
        probabilityDown: down / total,
        probabilityNoTrade: flat / total,
        probabilityUp: up / total,
        probabilities: {
          '-1': down / total,
          '0': flat / total,
          '1': up / total
        },
        metadata: {
          algorithm,
          architecture,
          stateVersion,
          featureSetVersion,
          labelContractVersion,
          fillPolicy,
          costModelVersion,
          bundleId: required(metadata.bundleId),
          source: required(metadata.source),
          modelStatus: required(metadata.modelStatus),
          researchOnly: true,
          feedbackEligible: true,
          executionEligible: false
        }
      }];
    });
    return {
      contractVersion: 'exact-current-shadow-expert-opinions-v1',
      generatedAt: new Date().toISOString(),
      query: { symbol, timeframe: 'M1', timestamp: timestamp.toISOString() },
      executionAuthority: false,
      maximumOpinions: 32,
      opinions
    };
  }

  /**
   * Bounded historical join for causal research episodes.  These are only
   * immutable prequential Shadow predictions that were actually persisted in
   * the decision-processing window; this endpoint never reconstructs an old
   * model opinion or exposes its later realized outcome.
   */
  async historicalPrequentialShadowOpinions(
    rawSymbol: string,
    rawTimestamps: readonly string[]
  ): Promise<Record<string, unknown>> {
    const symbol = rawSymbol.trim().toUpperCase();
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) {
      throw new BadRequestException('HISTORICAL_PREQUENTIAL_SYMBOL_INVALID');
    }
    if (!Array.isArray(rawTimestamps) || rawTimestamps.length < 1 || rawTimestamps.length > 256) {
      throw new BadRequestException('HISTORICAL_PREQUENTIAL_TIMESTAMPS_INVALID');
    }
    const requested = [...new Set(rawTimestamps.map((value) => {
      const parsed = new Date(value);
      if (!Number.isFinite(parsed.getTime()) || parsed.toISOString() !== value) {
        throw new BadRequestException('HISTORICAL_PREQUENTIAL_TIMESTAMP_INVALID');
      }
      return parsed.toISOString();
    }))].sort();
    const requestedSet = new Set(requested);
    const hardLimit = 8_192;
    const rows = await this.predictions.find({
      symbol,
      timeframe: 'M1',
      timestamp: { $in: requested.map((value) => new Date(value)) },
      'metadata.feedbackEligible': true
    }).select({
      _id: 0,
      createdAt: 1,
      modelVersion: 1,
      modelType: 1,
      symbol: 1,
      timeframe: 1,
      timestamp: 1,
      horizon: 1,
      prediction: 1,
      probabilityUp: 1,
      probabilityDown: 1,
      probabilityNoTrade: 1,
      confidence: 1,
      'metadata.algorithm': 1,
      'metadata.architecture': 1,
      'metadata.stateVersion': 1,
      'metadata.featureSetVersion': 1,
      'metadata.labelContractVersion': 1,
      'metadata.fillPolicy': 1,
      'metadata.costModelVersion': 1,
      'metadata.bundleId': 1,
      'metadata.source': 1,
      'metadata.modelStatus': 1,
      'metadata.researchOnly': 1,
      'metadata.feedbackEligible': 1,
      'metadata.executionEligible': 1,
      'metadata.visionSharpDecisionEvidence': 1
    }).sort({ timestamp: 1, modelVersion: 1 }).limit(hardLimit + 1)
      .lean() as RecordDocument[];
    if (rows.length > hardLimit) {
      return {
        contractVersion: 'historical-prequential-shadow-opinions-v1',
        generatedAt: new Date().toISOString(),
        pointInTimeSafe: true,
        complete: false,
        reason: 'HISTORICAL_PREQUENTIAL_EVIDENCE_HARD_LIMIT',
        executionAuthority: false,
        query: { symbol, timeframe: 'M1', timestamps: requested },
        events: requested.map((decisionTimestamp) => ({
          decisionTimestamp, status: 'unavailable', opinions: []
        }))
      };
    }
    const required = (value: unknown, maximum = 240): string | null => {
      const text = String(value ?? '').trim();
      return text && text.length <= maximum && /^[A-Za-z0-9_.:+/-]+$/.test(text)
        ? text
        : null;
    };
    const grouped = new Map<string, Record<string, unknown>[]>();
    for (const row of rows) {
      const timestamp = isoTimestamp(row.timestamp);
      const availableAt = isoTimestamp(row.createdAt);
      if (!timestamp || !availableAt || !requestedSet.has(timestamp)) continue;
      const timestampMs = Date.parse(timestamp);
      const availableAtMs = Date.parse(availableAt);
      // The stored prediction may be written moments after the candle-close
      // decision clock.  One minute is the complete, versioned processing
      // allowance; later/replayed writes are not admitted as same-time input.
      if (availableAtMs < timestampMs || availableAtMs > timestampMs + 60_000) continue;
      const metadata = recordValue(row.metadata);
      const researchOnly = metadata.researchOnly === true;
      const executionEligible = metadata.executionEligible === true;
      const sourceRole = researchOnly && !executionEligible
        ? 'research_shadow'
        : !researchOnly
          ? 'coordinator_reference'
          : null;
      const algorithm = required(metadata.algorithm ?? metadata.source);
      const modelVersion = required(row.modelVersion);
      const modelType = required(row.modelType);
      const horizon = required(row.horizon, 16);
      const stateVersion = required(metadata.stateVersion);
      const featureSetVersion = required(metadata.featureSetVersion);
      const labelContractVersion = required(metadata.labelContractVersion);
      const fillPolicy = required(metadata.fillPolicy);
      const costModelVersion = required(metadata.costModelVersion);
      const prediction = finiteNumber(row.prediction);
      const down = finiteNumber(row.probabilityDown);
      const flat = finiteNumber(row.probabilityNoTrade);
      const up = finiteNumber(row.probabilityUp);
      const confidence = finiteNumber(row.confidence);
      const total = (down ?? 0) + (flat ?? 0) + (up ?? 0);
      if (
        !sourceRole || metadata.feedbackEligible !== true
        || !algorithm || !modelVersion || !modelType || !stateVersion || !featureSetVersion
        || !labelContractVersion || !fillPolicy || !costModelVersion
        || !['5m', '15m', '30m'].includes(horizon ?? '')
        || ![-1, 0, 1].includes(prediction ?? Number.NaN)
        || down === null || flat === null || up === null || confidence === null
        || down < 0 || flat < 0 || up < 0 || confidence < 0 || confidence > 1
        || !(total > 0) || Math.abs(total - 1) > .08
      ) continue;
      const architectureValue = metadata.architecture;
      const architecture = required(
        typeof architectureValue === 'string'
          ? architectureValue
          : recordValue(architectureValue).id ?? recordValue(architectureValue).name
      );
      const opinion = {
        availableAt,
        processingDelayMs: availableAtMs - timestampMs,
        sourceRole,
        modelVersion,
        modelType,
        algorithm,
        architecture,
        horizon,
        prediction,
        confidence,
        probabilities: { '-1': down / total, '0': flat / total, '1': up / total },
        lineage: {
          stateVersion,
          featureSetVersion,
          labelContractVersion,
          fillPolicy,
          costModelVersion,
          bundleId: required(metadata.bundleId),
          source: required(metadata.source),
          modelStatus: required(metadata.modelStatus)
        },
        visionSharpDecisionEvidence: recordValue(
          metadata.visionSharpDecisionEvidence
        ),
        researchOnly,
        feedbackEligible: true,
        executionEligible
      };
      const values = grouped.get(timestamp) ?? [];
      if (values.length < 32) values.push(opinion);
      grouped.set(timestamp, values);
    }
    const events = requested.map((decisionTimestamp) => {
      const opinions = grouped.get(decisionTimestamp) ?? [];
      return {
        decisionTimestamp,
        status: opinions.length ? 'available' : 'missing',
        opinions
      };
    });
    const allOpinions = events.flatMap((event) => event.opinions) as Array<Record<string, unknown>>;
    return {
      contractVersion: 'historical-prequential-shadow-opinions-v1',
      generatedAt: new Date().toISOString(),
      pointInTimeSafe: true,
      availabilityContract: 'persisted_created_at_within_60s_of_exact_decision_timestamp_v1',
      reconstructionAllowed: false,
      realizedOutcomeIncluded: false,
      complete: true,
      executionAuthority: false,
      maximumTimestamps: 256,
      maximumOpinionsPerTimestamp: 32,
      query: { symbol, timeframe: 'M1', timestamps: requested },
      coverage: {
        requestedEvents: requested.length,
        availableEvents: events.filter((item) => item.status === 'available').length,
        missingEvents: events.filter((item) => item.status === 'missing').length,
        opinions: allOpinions.length,
        researchShadow: allOpinions.filter((item) => item.sourceRole === 'research_shadow').length,
        coordinatorReference: allOpinions.filter(
          (item) => item.sourceRole === 'coordinator_reference'
        ).length,
        decisionAvailable: allOpinions.filter((item) => Number(item.processingDelayMs) <= 0).length,
        joinedAfterDecisionWithin60s: allOpinions.filter(
          (item) => Number(item.processingDelayMs) > 0
        ).length
      },
      events
    };
  }

  /**
   * Read-only, bounded telemetry. The selected prediction fields are small and
   * the fold/seed matrix is reduced on the API before it reaches the browser.
   * A short cache prevents a 30-second dashboard refresh from repeatedly
   * materializing the same historical evidence.
   */
  private async fastProfitTelemetry(): Promise<FastProfitTelemetry> {
    const now = Date.now();
    if (this.fastProfitTelemetryCache?.expiresAt && this.fastProfitTelemetryCache.expiresAt > now) {
      return this.fastProfitTelemetryCache.value;
    }
    const [predictions, runs] = await Promise.all([
      this.predictions.find({
        modelType: 'unified_market_5m',
        'realizedOutcome.status': 'labeled',
        'realizedOutcome.feedbackContractVersion': FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
      }).select({
        _id: 0,
        modelVersion: 1,
        modelType: 1,
        symbol: 1,
        timestamp: 1,
        prediction: 1,
        probabilityUp: 1,
        probabilityDown: 1,
        probabilities: 1,
        'metadata.bundleId': 1,
        'metadata.labelContractVersion': 1,
        'metadata.predictedBarsToTarget': 1,
        'metadata.predictedBarsTo1R': 1,
        'metadata.fastProfitPredictedBars': 1,
        'metadata.fastProfitPrediction': 1,
        'realizedOutcome.status': 1,
        'realizedOutcome.labelContractVersion': 1,
        'realizedOutcome.actualDirection': 1,
        'realizedOutcome.barrierOutcome': 1,
        'realizedOutcome.labelEndIndex': 1,
        'realizedOutcome.fastProfit': 1
      }).sort({ timestamp: -1 }).limit(6_000).lean() as Promise<RecordDocument[]>,
      this.runs.find({
        modelType: { $in: [...unifiedModelTypes, 'unified_opportunity_5m'] }
      }).select({
        _id: 0,
        runId: 1,
        modelType: 1,
        algorithm: 1,
        architecture: 1,
        status: 1,
        finishedAt: 1,
        createdAt: 1,
        'evaluation.stitched_oos_seed_results': 1,
        'evaluation.seed_results': 1,
        'evaluation.fold_results': 1
      }).sort({ finishedAt: -1, createdAt: -1 }).limit(18).lean() as Promise<RecordDocument[]>
    ]);
    const value = buildFastProfitTelemetry(predictions, runs, new Date(now));
    this.fastProfitTelemetryCache = { expiresAt: now + 60_000, value };
    return value;
  }

  async recordPrediction(dto: RecordPredictionDto): Promise<Record<string, unknown>> {
    const timestamp = new Date(dto.timestamp);
    const symbol = dto.symbol.trim().toUpperCase();
    if ((unifiedModelTypes as readonly string[]).includes(dto.modelType)) {
      const lineage = await this.versions.findOne(
        { modelVersion: dto.modelVersion },
        { modelVersion: 1, modelType: 1, trainingSymbol: 1 }
      ).lean() as RecordDocument | null;
      if (!lineage) throw new BadRequestException('UNIFIED_PREDICTION_MODEL_NOT_REGISTERED');
      if (String(lineage.modelType ?? '') !== dto.modelType) {
        throw new BadRequestException('UNIFIED_PREDICTION_MODEL_TYPE_MISMATCH');
      }
      if (!String(lineage.trainingSymbol ?? '').trim()) {
        throw new BadRequestException('UNIFIED_PREDICTION_LEGACY_POOLED_MODEL_FORBIDDEN');
      }
      if (String(lineage.trainingSymbol).trim().toUpperCase() !== symbol) {
        throw new BadRequestException('UNIFIED_PREDICTION_TRAINING_SYMBOL_MISMATCH');
      }
    }
    const predictionKey = `${dto.modelVersion}:${symbol}:${dto.timeframe}:${timestamp.toISOString()}`;
    let result: { upsertedCount?: number };
    try {
      result = await this.predictions.updateOne(
        { predictionKey },
        {
          // A prediction is prequential evidence. Once its identity exists it is
          // immutable: a retry must never rewrite probabilities or metadata
          // after the outcome label has matured.
          $setOnInsert: {
            predictionKey,
            modelVersion: dto.modelVersion,
            modelType: dto.modelType,
            symbol,
            timeframe: dto.timeframe,
            timestamp,
            horizon: dto.horizon,
            prediction: dto.prediction,
            probabilityUp: dto.probabilityUp,
            probabilityDown: dto.probabilityDown,
            probabilityNoTrade: dto.probabilityNoTrade,
            probabilities: { '-1': dto.probabilityDown, '0': dto.probabilityNoTrade, '1': dto.probabilityUp },
            confidence: dto.confidence,
            featuresUsed: dto.featuresUsed ?? 0,
            metadata: dto.metadata ?? {}
          }
        },
        { upsert: true }
      );
    } catch (error) {
      // Two identical inference retries can race on the unique predictionKey.
      // The loser is still an unchanged retry, not a failed new observation.
      if (Number(objectRecord(error).code) === 11_000) {
        return { predictionKey, recorded: false, created: false, unchanged: true };
      }
      throw error;
    }
    const created = result.upsertedCount === 1;
    return {
      predictionKey,
      recorded: created,
      created,
      unchanged: !created
    };
  }

  async recordUnifiedDecision(dto: RecordUnifiedDecisionDto): Promise<Record<string, unknown>> {
    const timestamp = new Date(dto.timestamp);
    const bundleId = dto.bundleId?.trim() || null;
    const symbol = dto.symbol.toUpperCase();
    const expectedCore = `${dto.stateVersion}:${bundleId ?? 'no-bundle'}:${symbol}:${timestamp.toISOString()}`;
    const requestedDecisionKey = dto.decisionKey?.trim();
    if (requestedDecisionKey && normalizedUnifiedDecisionCore(requestedDecisionKey) !== expectedCore) {
      throw new BadRequestException('UNIFIED_DECISION_KEY_IDENTITY_MISMATCH');
    }
    const decisionKey = requestedDecisionKey || expectedCore;
    const resolvedExecutionStage = dto.executionStage
      ?? (dto.decision === 'candidate_shadow'
        ? 'candidate_shadow'
        : dto.decision === 'candidate_paper'
          ? 'candidate_paper'
          : dto.decision === 'candidate_demo'
            ? 'candidate_demo'
            : dto.decision === 'learning_canary'
              ? 'learning_canary'
            : 'approved_shadow');
    const featureNames = dto.featureNames ?? [];
    const features = dto.features ?? [];
    if (featureNames.length !== features.length) {
      throw new BadRequestException('UNIFIED_DECISION_FEATURE_LENGTH_MISMATCH');
    }
    if (new Set(featureNames).size !== featureNames.length) {
      throw new BadRequestException('UNIFIED_DECISION_FEATURE_NAMES_DUPLICATED');
    }
    const computedFeatureVectorHash = featureNames.length
      ? createHash('sha256').update(JSON.stringify([featureNames, features])).digest('hex')
      : undefined;
    const computedFeatureSetHash = featureNames.length
      ? createHash('sha256').update(JSON.stringify(featureNames)).digest('hex')
      : null;
    if (dto.featureVectorHash && dto.featureVectorHash !== computedFeatureVectorHash) {
      throw new BadRequestException('UNIFIED_DECISION_FEATURE_HASH_MISMATCH');
    }
    const learningCanary = resolvedExecutionStage === 'learning_canary';
    const canonicalSourceVersions = Object.fromEntries(
      Object.entries(dto.sourceModelVersions ?? {})
        .map(([key, value]) => [key, String(value).trim()])
        .sort(([left], [right]) => left.localeCompare(right))
    );
    const sourceKeys = Object.keys(canonicalSourceVersions);
    const computedSourceVersionsHash = sourceKeys.length
      ? createHash('sha256').update(JSON.stringify(canonicalSourceVersions)).digest('hex')
      : undefined;
    if (learningCanary && (
      symbol !== String(dto.trainingSymbol ?? '').trim().toUpperCase()
      || bundleId !== String(dto.coordinatorBundleId ?? '').trim()
      || sourceKeys.join('\u001f') !== ['unified15m', 'unified30m', 'unified5m'].join('\u001f')
      || sourceKeys.some((key) => !canonicalSourceVersions[key])
      || dto.sourceModelVersionsHash !== computedSourceVersionsHash
      || dto.stateVersion !== 'unified-market-v7'
      || dto.featureCount !== 242
      || featureNames.length !== 242
      || dto.trainingScopeContract !== 'single-symbol-supervised-v1'
      || dto.experienceUse !== 'explicit_tagged_experience_only'
      || dto.explorationOnly !== true
      || dto.promotionEligible !== false
      || dto.approvedPerformanceEligible !== false
      || dto.automaticApprovalAllowed !== false
    )) throw new BadRequestException('UNIFIED_LEARNING_CANARY_LINEAGE_INVALID');
    const attributionDirection = dto.attribution?.direction === 'sell' ? 'sell' : 'buy';
    const attribution = sanitizeTradeFactorSnapshot(dto.attribution, attributionDirection);
    const gateChecks = sanitizeDecisionGateChecks(dto.gateChecks);
    const marketSnapshot = sanitizeDecisionSnapshot(dto.marketSnapshot, [
      'price', 'atr', 'riskDistance', 'targetDistance', 'spreadPoints',
      'transactionCost', 'costR', 'grossTargetR', 'netRewardR', 'netLossR',
      'buyProbability', 'flatProbability', 'sellProbability'
    ]);
    const router = dto.router ? sanitizeAdaptiveRouter(dto.router) : undefined;
    const factorCalibration = dto.factorCalibration
      ? sanitizeFactorCalibration(dto.factorCalibration)
      : undefined;
    const rlPolicyEvidence = sanitizeUnifiedRlPolicyEvidence(dto.rlPolicyEvidence, {
      stateVersion: dto.stateVersion,
      featureCount: featureNames.length,
      featureSetHash: computedFeatureSetHash,
      demoInfluenceAllowed: ['candidate_demo', 'learning_canary'].includes(resolvedExecutionStage)
        && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
        && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true'
    });
    const expertBlend = sanitizeExpertBlend(dto.expertBlend, {
      timestamp,
      demoInfluenceAllowed: ['candidate_demo', 'learning_canary'].includes(resolvedExecutionStage)
        && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
        && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true'
    });
    const numericEvent = dto.numericEvent
      ? sanitizeNumericEventContext(dto.numericEvent)
      : undefined;
    const rawExecutionSnapshot = recordValue(dto.executionSnapshot);
    const incomingExecutionStatus = normalizedUnifiedExecutionStatus(
      rawExecutionSnapshot.status
    );
    if (
      rawExecutionSnapshot.status !== undefined
      && rawExecutionSnapshot.status !== null
      && (
        typeof rawExecutionSnapshot.status !== 'string'
        || !knownUnifiedExecutionStatuses.has(incomingExecutionStatus)
      )
    ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    const nestedSignalId = unifiedExecutionSignalId(rawExecutionSnapshot.signalId);
    if (
      rawExecutionSnapshot.signalId !== undefined
      && rawExecutionSnapshot.signalId !== null
      && (
        typeof rawExecutionSnapshot.signalId !== 'string'
        || !nestedSignalId
        || nestedSignalId.length > 160
        || !/^[A-Za-z0-9_.:-]+$/.test(nestedSignalId)
      )
    ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    const topSignalId = unifiedExecutionSignalId(dto.signalId);
    if (
      dto.signalId !== undefined
      && (
        !topSignalId
        || topSignalId.length > 160
        || !/^[A-Za-z0-9_.:-]+$/.test(topSignalId)
      )
    ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    for (const field of ['accepted', 'blocked'] as const) {
      if (
        rawExecutionSnapshot[field] !== undefined
        && rawExecutionSnapshot[field] !== null
        && typeof rawExecutionSnapshot[field] !== 'boolean'
      ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    }
    for (const field of ['source', 'accountMode'] as const) {
      if (
        rawExecutionSnapshot[field] !== undefined
        && rawExecutionSnapshot[field] !== null
        && typeof rawExecutionSnapshot[field] !== 'string'
      ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    }
    const executionSnapshot = definedDecisionFields({
      status: incomingExecutionStatus || undefined,
      signalId: nestedSignalId,
      accepted: typeof rawExecutionSnapshot.accepted === 'boolean'
        ? rawExecutionSnapshot.accepted
        : undefined,
      blocked: typeof rawExecutionSnapshot.blocked === 'boolean'
        ? rawExecutionSnapshot.blocked
        : undefined,
      source: typeof rawExecutionSnapshot.source === 'string'
        ? rawExecutionSnapshot.source.trim().slice(0, 160) || undefined
        : undefined,
      accountMode: typeof rawExecutionSnapshot.accountMode === 'string'
        ? rawExecutionSnapshot.accountMode.trim().slice(0, 160) || undefined
        : undefined
    });
    const demoExecution = dto.demoExecution?.trim().slice(0, 500);
    const demoExecutionStatus = normalizedUnifiedExecutionStatus(
      demoExecution?.split(':', 1)[0]
    );
    if (
      (topSignalId || nestedSignalId || demoExecution !== undefined)
      && !incomingExecutionStatus
    ) throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    if (demoExecution !== undefined && demoExecutionStatus !== incomingExecutionStatus) {
      throw new BadRequestException('UNIFIED_DECISION_EXECUTION_TELEMETRY_CONFLICT');
    }
    const incomingTelemetry: UnifiedDecisionExecutionTelemetry = {
      ...(topSignalId ? { signalId: topSignalId } : {}),
      ...(demoExecution !== undefined ? { demoExecution } : {}),
      ...(Object.keys(executionSnapshot).length > 0 ? { executionSnapshot } : {})
    };
    const initialTelemetry = mergeUnifiedDecisionExecutionTelemetry(
      null,
      incomingTelemetry
    );
    if (initialTelemetry.conflict) {
      throw new BadRequestException('UNIFIED_DECISION_SIGNAL_ID_CONFLICT');
    }
    // The first accepted POST owns the immutable decision core. Final/replay
    // POSTs may only advance execution telemetry; they cannot rewrite inputs,
    // gates, lineage, probabilities or the original action.
    const immutableDecisionCore = definedDecisionFields({
      decisionKey,
      decisionSchemaVersion: 'unified-decision-journal-v1',
      bundleId,
      symbol,
      timestamp,
      decision: dto.decision,
      action: dto.action,
      dominantDirection: dto.dominantDirection,
      confidence: dto.confidence,
      edgeR: dto.edgeR,
      newsBlackout: dto.newsBlackout,
      newsQuality: dto.newsQuality,
      newsScore: dto.newsScore,
      newsConflict: dto.newsConflict,
      calendarQuality: dto.calendarQuality,
      heads: dto.heads.slice(0, 3),
      reasons: [...new Set(dto.reasons)].slice(0, 24),
      paper: dto.paper?.slice(0, 240),
      executionStage: resolvedExecutionStage,
      riskDecision: {
        ...(dto.riskDecision ?? {}),
        executionEligible: dto.executionEligible === true,
        ...(dto.shadowDecision ? { proposedDecision: dto.shadowDecision } : {})
      },
      gateChecks,
      marketSnapshot,
      router,
      expertBlend,
      rlPolicyEvidence,
      factorCalibration,
      numericEvent,
      featureNames,
      features,
      featureVectorHash: computedFeatureVectorHash,
      trainingSymbol: learningCanary ? symbol : dto.trainingSymbol,
      coordinatorBundleId: dto.coordinatorBundleId,
      modelVersionSemantics: learningCanary ? 'coordinator_bundle_alias' : undefined,
      sourceModelVersions: learningCanary ? canonicalSourceVersions : dto.sourceModelVersions,
      sourceModelVersionsHash: learningCanary ? computedSourceVersionsHash : dto.sourceModelVersionsHash,
      featureCount: dto.featureCount ?? featureNames.length,
      trainingScopeContract: dto.trainingScopeContract,
      experienceUse: dto.experienceUse,
      explorationOnly: learningCanary,
      promotionEligible: learningCanary ? false : dto.promotionEligible,
      approvedPerformanceEligible: learningCanary ? false : dto.approvedPerformanceEligible,
      automaticApprovalAllowed: learningCanary ? false : dto.automaticApprovalAllowed,
      directionalMass: dto.directionalMass,
      conditionalConfidence: dto.conditionalConfidence,
      confidenceBasis: dto.confidenceBasis,
      attribution,
      stateVersion: dto.stateVersion,
      labelContractVersion: dto.labelContractVersion,
      immutable: true
    });
    for (let attempt = 0; attempt < 8; attempt += 1) {
      const existing = await this.unifiedDecisions.findOne(
        { decisionKey },
        {
          _id: 1,
          updatedAt: 1,
          signalId: 1,
          demoExecution: 1,
          executionSnapshot: 1
        }
      ).lean() as Record<string, unknown> | null;
      if (!existing) {
        const now = new Date();
        const insertDocument = definedDecisionFields({
          ...immutableDecisionCore,
          signalId: initialTelemetry.signalId,
          demoExecution: initialTelemetry.demoExecution,
          executionSnapshot: initialTelemetry.executionSnapshot,
          createdAt: now,
          updatedAt: now
        });
        try {
          const inserted = await this.unifiedDecisions.updateOne(
            { decisionKey },
            { $setOnInsert: insertDocument },
            { upsert: true, timestamps: false }
          );
          if (inserted.upsertedCount === 1) {
            return {
              decisionKey,
              recorded: true,
              created: true,
              featureCount: features.length,
              featureVectorHash: computedFeatureVectorHash ?? null
            };
          }
          // A concurrent insert matched after our read. `$setOnInsert` and
          // disabled timestamps guarantee this branch performed no mutation.
          continue;
        } catch (error) {
          if (mongoDuplicateKey(error)) continue;
          throw error;
        }
      }
      const mergedTelemetry = mergeUnifiedDecisionExecutionTelemetry(
        existing,
        incomingTelemetry
      );
      if (mergedTelemetry.conflict) {
        throw new BadRequestException('UNIFIED_DECISION_SIGNAL_ID_CONFLICT');
      }
      const telemetrySet: Record<string, unknown> = {};
      if (
        mergedTelemetry.signalId !== undefined
        && !isDeepStrictEqual(existing.signalId, mergedTelemetry.signalId)
      ) telemetrySet.signalId = mergedTelemetry.signalId;
      if (
        mergedTelemetry.demoExecution !== undefined
        && !isDeepStrictEqual(existing.demoExecution, mergedTelemetry.demoExecution)
      ) telemetrySet.demoExecution = mergedTelemetry.demoExecution;
      if (
        mergedTelemetry.executionSnapshot !== undefined
        && !isDeepStrictEqual(existing.executionSnapshot, mergedTelemetry.executionSnapshot)
      ) telemetrySet.executionSnapshot = mergedTelemetry.executionSnapshot;
      if (Object.keys(telemetrySet).length === 0) {
        return {
          decisionKey,
          recorded: true,
          created: false,
          featureCount: features.length,
          featureVectorHash: computedFeatureVectorHash ?? null
        };
      }
      const previousUpdatedAt = new Date(String(existing.updatedAt ?? '')).getTime();
      telemetrySet.updatedAt = new Date(Math.max(
        Date.now(),
        Number.isFinite(previousUpdatedAt) ? previousUpdatedAt + 1 : Date.now()
      ));
      const advanced = await this.unifiedDecisions.updateOne(
        unifiedDecisionJournalCasFilter(decisionKey, existing),
        { $set: telemetrySet },
        { timestamps: false }
      );
      if (advanced.matchedCount === 1) {
        return {
          decisionKey,
          recorded: true,
          created: false,
          featureCount: features.length,
          featureVectorHash: computedFeatureVectorHash ?? null
        };
      }
    }
    throw new BadRequestException('UNIFIED_DECISION_CONCURRENT_UPDATE_RETRY_EXHAUSTED');
  }

  async approveModel(dto: ApproveModelDto): Promise<Record<string, unknown>> {
    const version = await this.versions.findOne({ modelVersion: dto.modelVersion }).lean() as RecordDocument | null;
    if (!version) return { approved: false, reasons: ['MODEL_VERSION_NOT_FOUND'] };
    if (version.status === 'rejected') return { approved: false, reasons: ['MODEL_VERSION_REJECTED'] };
    if ((unifiedModelTypes as readonly string[]).includes(String(version.modelType ?? ''))) {
      const trainingSymbol = String(version.trainingSymbol ?? '').trim().toUpperCase();
      const promotionGate = recordValue(version.promotionGate);
      if (!trainingSymbol) return { approved: false, reasons: ['UNIFIED_TRAINING_SYMBOL_REQUIRED'] };
      if (promotionGate.passed !== true) return { approved: false, reasons: ['UNIFIED_HARD_PROMOTION_GATE_REQUIRED'] };
      const declaredSymbols = Array.isArray(version.trainingPeriod?.symbols)
        ? version.trainingPeriod.symbols.map((value: unknown) => String(value).trim().toUpperCase()).filter(Boolean)
        : [];
      if (declaredSymbols.length !== 1 || declaredSymbols[0] !== trainingSymbol) {
        return { approved: false, reasons: ['UNIFIED_SINGLE_SYMBOL_LINEAGE_REQUIRED'] };
      }
    }
    const metrics = cleanMetrics(version.validationMetrics);
    const checks: Array<[string, boolean]> = [
      ['VALIDATION_RETURN_NOT_POSITIVE', (metrics.validation_net_return_proxy ?? 0) > 0],
      ['TEST_RETURN_NOT_POSITIVE', (metrics.test_net_return_proxy ?? 0) > 0],
      ['TEST_SHARPE_NOT_POSITIVE', (metrics.test_sharpe_proxy ?? 0) > 0],
      ['TEST_AUC_TOO_LOW', (metrics.test_roc_auc_ovr_macro ?? 0) >= .55],
      ['TEST_ACTIVE_TRADES_TOO_LOW', (metrics.test_active_trade_count ?? 0) >= 40]
    ];
    const reasons = checks.filter(([, passed]) => !passed).map(([reason]) => reason);
    if (reasons.length) return { approved: false, reasons };
    await this.versions.updateOne(
      { modelVersion: dto.modelVersion, status: { $ne: 'rejected' } },
      { $set: { status: 'approved', approvedBy: dto.approvedBy, approvalNote: dto.note ?? 'Manual owner approval after offline quality gate', approvedAt: new Date() } }
    );
    const approved = await this.versions.findOne({ modelVersion: dto.modelVersion }).lean() as RecordDocument | null;
    return { approved: approved?.status === 'approved', model: approved ? this.cleanVersion(approved) : null, reasons: [] };
  }

  async labelMaturePredictions(limit: number): Promise<Record<string, unknown>> {
    const now = new Date();
    const candidates = await this.predictions.find({
      timestamp: { $lte: now },
      'realizedOutcome.maturedAt': { $exists: false },
      $or: [
        { feedbackNextAttemptAt: { $exists: false } },
        { feedbackNextAttemptAt: { $lte: now } }
      ]
    // Rotate recoverable failures instead of letting the same oldest missing
    // candles permanently starve every newer prediction in the feedback queue.
    }).sort({ feedbackAttemptedAt: 1, timestamp: 1, _id: 1 }).limit(limit).lean() as RecordDocument[];
    const result = {
      scanned: candidates.length,
      mature: 0,
      labeled: 0,
      excluded: 0,
      notMature: 0,
      missingEntryCandle: 0,
      missingExitCandle: 0,
      missingFirstPassageContract: 0,
      incompleteFirstPassagePath: 0,
      deferredForRetry: 0,
      terminalMissingCandle: 0,
      concurrentOrAlreadyLabeled: 0
    };
    const deferForRetry = async (
      prediction: RecordDocument,
      notBefore?: Date
    ): Promise<void> => {
      const previousAttempts = Math.max(
        0,
        Math.trunc(finiteNumber(prediction.feedbackAttemptCount) ?? 0)
      );
      const exponentialMinutes = Math.min(
        24 * 60,
        5 * (2 ** Math.min(8, previousAttempts))
      );
      const exponentialAt = new Date(
        now.getTime() + exponentialMinutes * 60_000
      );
      const nextAttemptAt = notBefore && notBefore.getTime() > exponentialAt.getTime()
        ? notBefore
        : exponentialAt;
      const deferred = await this.predictions.updateOne(
        { _id: prediction._id, 'realizedOutcome.maturedAt': { $exists: false } },
        {
          $set: { feedbackAttemptedAt: now, feedbackNextAttemptAt: nextAttemptAt },
          $inc: { feedbackAttemptCount: 1 }
        }
      );
      if (deferred.modifiedCount === 1) result.deferredForRetry += 1;
    };
    const terminalizeMissingPath = async (
      prediction: RecordDocument,
      maturityMs: number,
      reason: string
    ): Promise<boolean> => {
      const attempts = Math.max(
        0,
        Math.trunc(finiteNumber(prediction.feedbackAttemptCount) ?? 0)
      );
      const retryWindowElapsed = now.getTime() - maturityMs >= 7 * 86_400_000;
      if (attempts < 24 || !retryWindowElapsed) return false;
      const excluded = await this.predictions.updateOne(
        { _id: prediction._id, 'realizedOutcome.maturedAt': { $exists: false } },
        {
          $set: {
            feedbackAttemptedAt: now,
            realizedOutcome: {
              status: 'excluded',
              reason,
              maturedAt: new Date(maturityMs),
              labeledAt: now,
              feedbackRetryAttempts: attempts,
              feedbackRetryWindowDays: 7
            }
          },
          $unset: { feedbackNextAttemptAt: 1 }
        }
      );
      if (excluded.modifiedCount === 1) {
        result.excluded += 1;
        result.terminalMissingCandle += 1;
        return true;
      }
      result.concurrentOrAlreadyLabeled += 1;
      return true;
    };

    for (const prediction of candidates) {
      const predictionAt = new Date(prediction.timestamp);
      const predictionMs = predictionAt.getTime();
      const horizonMs = durationMs(prediction.horizon);
      const timeframeMs = durationMs(prediction.timeframe);
      const metadata = prediction.metadata && typeof prediction.metadata === 'object'
        ? prediction.metadata as Record<string, unknown>
        : {};
      const fastScalpPrediction = metadata.strategy === 'fast_scalp'
        || (prediction.modelType === 'entry_decision_model' && prediction.timeframe === 'M1');
      const nextOpenPrediction = metadata.fillPolicy === 'next_m1_open_after_decision_v1'
        || String(metadata.labelContractVersion ?? '').startsWith('cost_adjusted_first_passage_next_open_');
      const excludeReason = !Number.isFinite(predictionMs)
        ? 'INVALID_PREDICTION_TIMESTAMP'
        : horizonMs === null
          ? 'INVALID_PREDICTION_HORIZON'
          : timeframeMs === null
            ? 'INVALID_PREDICTION_TIMEFRAME'
            : horizonMs < timeframeMs && !fastScalpPrediction
              ? 'HORIZON_SHORTER_THAN_TIMEFRAME'
              : metadata.source === 'amazon_chronos_bolt_tiny' && metadata.timestampSemantics !== 'completed_candle_close'
                ? 'LEGACY_AMBIGUOUS_FOUNDATION_TIMESTAMP'
                : null;
      if (excludeReason) {
        const excluded = await this.predictions.updateOne(
          { _id: prediction._id, 'realizedOutcome.maturedAt': { $exists: false } },
          { $set: { realizedOutcome: { status: 'excluded', reason: excludeReason, maturedAt: now, labeledAt: now } } }
        );
        if (excluded.modifiedCount === 1) result.excluded += 1;
        else result.concurrentOrAlreadyLabeled += 1;
        continue;
      }

      const maturityMs = predictionMs + horizonMs!;
      if (now.getTime() < maturityMs) {
        result.notMature += 1;
        await deferForRetry(prediction, new Date(maturityMs));
        continue;
      }
      result.mature += 1;
      if (nextOpenPrediction && !fastScalpPrediction) {
        const horizonBars = horizonMs! / timeframeMs!;
        const riskDistance = finiteNumber(metadata.riskDistance);
        const minimumRiskReward =
          finiteNumber(metadata.minimumRiskReward) ?? 2;
        if (
          !Number.isInteger(horizonBars)
          || horizonBars <= 0
          || riskDistance === null
          || !(riskDistance > 0)
        ) {
          const excluded = await this.predictions.updateOne(
            {
              _id: prediction._id,
              'realizedOutcome.maturedAt': { $exists: false }
            },
            {
              $set: {
                realizedOutcome: {
                  status: 'excluded',
                  reason: 'INVALID_FIRST_PASSAGE_CONTRACT',
                  maturedAt: new Date(maturityMs),
                  labeledAt: now
                }
              }
            }
          );
          result.missingFirstPassageContract += 1;
          if (excluded.modifiedCount === 1) result.excluded += 1;
          else result.concurrentOrAlreadyLabeled += 1;
          continue;
        }

        const futureBars = await this.candles.find({
          symbol: prediction.symbol,
          timeframe: prediction.timeframe,
          timestamp: {
            $gte: new Date(predictionMs),
            $lt: new Date(maturityMs)
          }
        }).sort({ timestamp: 1 }).limit(horizonBars).lean() as RecordDocument[];
        const firstOpen = finiteNumber(futureBars[0]?.open);
        const decisionPrice =
          finiteNumber(metadata.decisionPrice)
          ?? firstOpen
          ?? 0;
        const normalizedPrediction: -1 | 0 | 1 =
          finiteNumber(prediction.prediction) === 1
            ? 1
            : finiteNumber(prediction.prediction) === -1
              ? -1
              : 0;
        const evaluated = evaluateFirstPassageFeedback({
          predictionTimestampMs: predictionMs,
          timeframeMs: timeframeMs!,
          horizonBars,
          decisionPrice,
          riskDistance,
          transactionCostReturn: feedbackEdgeReturn(metadata),
          minimumRiskReward,
          symbol: String(prediction.symbol ?? ''),
          predictedDirection: normalizedPrediction,
          futureBars
        });
        if (!evaluated.ok) {
          result.incompleteFirstPassagePath += 1;
          if (evaluated.reason === 'INVALID_FIRST_PASSAGE_CONTRACT') {
            result.missingFirstPassageContract += 1;
          } else if (
            evaluated.reason === 'INCOMPLETE_FUTURE_PATH'
            || evaluated.reason === 'NON_CONTIGUOUS_FUTURE_PATH'
          ) {
            result.missingExitCandle += 1;
          }
          // Candle history can be backfilled after maturity. Keep the
          // prediction pending rather than manufacturing a close-to-close
          // label. Persist exponential backoff, then terminally exclude only
          // after a full seven-day repair window and many failed attempts so
          // permanent weekend/session holes cannot monopolize this queue.
          if (await terminalizeMissingPath(
            prediction,
            maturityMs,
            `UNRECOVERABLE_${evaluated.reason}_AFTER_RETRY_WINDOW`
          )) continue;
          await deferForRetry(prediction);
          continue;
        }

        const feedback = evaluated.value;
        const outcome = {
          status: 'labeled',
          feedbackContractVersion: feedback.feedbackContractVersion,
          labelContractVersion:
            String(metadata.labelContractVersion ?? ''),
          fillPolicy: String(metadata.fillPolicy ?? ''),
          entryTimestamp: new Date(predictionMs),
          exitTimestamp:
            feedback.labelEndTimestamp ?? new Date(maturityMs),
          horizonTimestamp: new Date(maturityMs),
          labelEndTimestamp: feedback.labelEndTimestamp,
          labelEndIndex: feedback.labelEndIndex,
          entryPrice: feedback.entryPrice,
          exitPrice: feedback.exitPrice,
          rawReturn: feedback.rawReturn,
          edgeReturn: feedback.transactionCostReturn,
          actualDirection: feedback.actualDirection,
          predictedDirection: feedback.predictedDirection,
          correct:
            feedback.predictedDirection === feedback.actualDirection,
          activePrediction: feedback.predictedDirection !== 0,
          directionalReturn: feedback.directionalReturn,
          barrierOutcome: feedback.barrierOutcome,
          labelQuality: feedback.labelQuality,
          riskDistance: feedback.riskDistance,
          targetDistance: feedback.targetDistance,
          minimumRiskReward: feedback.minimumRiskReward,
          fastProfit: feedback.fastProfit,
          maturedAt: new Date(maturityMs),
          labeledAt: now
        };
        const labeled = await this.predictions.updateOne(
          {
            _id: prediction._id,
            'realizedOutcome.maturedAt': { $exists: false }
          },
          { $set: { realizedOutcome: outcome, feedbackAttemptedAt: now } }
        );
        if (labeled.modifiedCount === 1) result.labeled += 1;
        else result.concurrentOrAlreadyLabeled += 1;
        continue;
      }

      // Standard predictions are timestamped at the decision candle close.
      // Fast-scalp predictions are timestamped at the target M1 open; their
      // entry price comes from the five-second tick observation and the same
      // candle supplies the close outcome.
      const entryCandleAt = fastScalpPrediction
        ? new Date(Math.floor(predictionMs / timeframeMs!) * timeframeMs!)
        : nextOpenPrediction
          ? new Date(predictionMs)
          : new Date(predictionMs - timeframeMs!);
      const exitCandleAt = fastScalpPrediction
        ? entryCandleAt
        : new Date(maturityMs - timeframeMs!);
      const [entryCandle, exitCandle] = await Promise.all([
        this.candles.findOne({ symbol: prediction.symbol, timeframe: prediction.timeframe, timestamp: entryCandleAt }).lean() as Promise<RecordDocument | null>,
        this.candles.findOne({ symbol: prediction.symbol, timeframe: prediction.timeframe, timestamp: exitCandleAt }).lean() as Promise<RecordDocument | null>
      ]);
      if (!entryCandle || finiteNumber(entryCandle.close) === null || finiteNumber(entryCandle.close)! <= 0) {
        result.missingEntryCandle += 1;
        if (await terminalizeMissingPath(
          prediction,
          maturityMs,
          'UNRECOVERABLE_MISSING_ENTRY_CANDLE_AFTER_RETRY_WINDOW'
        )) continue;
        await deferForRetry(prediction);
        continue;
      }
      if (!exitCandle || finiteNumber(exitCandle.close) === null || finiteNumber(exitCandle.close)! <= 0) {
        result.missingExitCandle += 1;
        if (await terminalizeMissingPath(
          prediction,
          maturityMs,
          'UNRECOVERABLE_MISSING_EXIT_CANDLE_AFTER_RETRY_WINDOW'
        )) continue;
        await deferForRetry(prediction);
        continue;
      }

      const entryPrice = fastScalpPrediction
        ? (finiteNumber(metadata.entryPrice) ?? finiteNumber(entryCandle.close)!)
        : nextOpenPrediction
          ? finiteNumber(entryCandle.open) ?? finiteNumber(entryCandle.close)!
          : finiteNumber(entryCandle.close)!;
      const exitPrice = finiteNumber(exitCandle.close)!;
      const rawReturn = (exitPrice / entryPrice) - 1;
      const edgeReturn = feedbackEdgeReturn(metadata);
      const actualDirection: -1 | 0 | 1 = rawReturn > edgeReturn ? 1 : rawReturn < -edgeReturn ? -1 : 0;
      const predictedDirection = finiteNumber(prediction.prediction);
      const normalizedPrediction: -1 | 0 | 1 = predictedDirection === 1 ? 1 : predictedDirection === -1 ? -1 : 0;
      const directionalReturn = normalizedPrediction === 0 ? 0 : (normalizedPrediction * rawReturn) - edgeReturn;
      const outcome = {
        status: 'labeled',
        feedbackContractVersion: CLOSE_TO_CLOSE_FEEDBACK_CONTRACT_VERSION,
        labelContractVersion: String(metadata.labelContractVersion ?? ''),
        fillPolicy: String(metadata.fillPolicy ?? 'close_to_close_v1'),
        entryTimestamp: entryCandleAt,
        exitTimestamp: exitCandleAt,
        entryPrice,
        exitPrice,
        rawReturn,
        edgeReturn,
        actualDirection,
        predictedDirection: normalizedPrediction,
        correct: normalizedPrediction === actualDirection,
        activePrediction: normalizedPrediction !== 0,
        directionalReturn,
        maturedAt: new Date(maturityMs),
        labeledAt: now
      };
      const labeled = await this.predictions.updateOne(
        { _id: prediction._id, 'realizedOutcome.maturedAt': { $exists: false } },
        { $set: { realizedOutcome: outcome, feedbackAttemptedAt: now } }
      );
      if (labeled.modifiedCount === 1) result.labeled += 1;
      else result.concurrentOrAlreadyLabeled += 1;
    }

    const feedbackChanged = result.labeled > 0 || result.excluded > 0;
    if (feedbackChanged) {
      this.feedbackSummaryCache = null;
      this.fastProfitTelemetryCache = null;
      // Router/portfolio materializations intentionally remain valid until
      // their bounded TTL. Invalidating a 31-day aggregation after every
      // minute's small label batch caused dashboard polling to launch the
      // same high-allocation rebuild continuously.
    }
    return {
      ...result,
      generatedAt: now.toISOString(),
      // Never run a collection-wide aggregation in the mutation request.
      // It caused the caller to time out after writes had already committed,
      // which then duplicated expensive work. A possibly cached snapshot is
      // safe for operational logs; read endpoints refresh it independently.
      summary: this.feedbackCompactSummaryCache?.value ?? null,
      summaryDeferred: true
    };
  }

  async routingFeedbackSummary(bypassCache = false): Promise<Record<string, unknown>> {
    if (
      !bypassCache
      && this.feedbackRoutingSummaryCache
      && this.feedbackRoutingSummaryCache.expiresAt > Date.now()
    ) return this.feedbackRoutingSummaryCache.value;
    // The complete report contains the exact causal, non-overlapping
    // day/week/month evidence required by the adaptive horizon router. Keep
    // that computation centralized, then expose only the small expert output
    // to the high-frequency inference worker.
    const full = await this.feedbackSummary();
    const experts = (Array.isArray(full.experts) ? full.experts : []).map((item) => {
      const expert = recordValue(item);
      const windows = recordValue(expert.windows);
      const compactWindow = (key: 'day' | 'week' | 'month') => {
        const window = recordValue(windows[key]);
        return {
          labeledPredictions: finiteNumber(window.labeledPredictions) ?? 0,
          activePredictions: finiteNumber(window.activePredictions) ?? 0,
          coverage: finiteNumber(window.coverage) ?? 0,
          activeHitRate: finiteNumber(window.activeHitRate) ?? 0,
          netDirectionalReturn: finiteNumber(window.netDirectionalReturn) ?? 0,
          averageDirectionalReturn: finiteNumber(window.averageDirectionalReturn) ?? 0,
          independentDecisions: finiteNumber(window.independentDecisions) ?? 0,
          independentDays: finiteNumber(window.independentDays) ?? 0
        };
      };
      return {
        expertKey: expert.expertKey ?? null,
        modelType: expert.modelType ?? null,
        algorithm: expert.algorithm ?? null,
        stateVersion: expert.stateVersion ?? null,
        labelContractVersion: expert.labelContractVersion ?? null,
        labeledPredictions: finiteNumber(expert.labeledPredictions) ?? 0,
        activePredictions: finiteNumber(expert.activePredictions) ?? 0,
        activeHitRate: finiteNumber(expert.activeHitRate) ?? 0,
        netDirectionalReturn: finiteNumber(expert.netDirectionalReturn) ?? 0,
        averageDirectionalReturn: finiteNumber(expert.averageDirectionalReturn) ?? 0,
        lastLabeledAt: expert.lastLabeledAt ?? null,
        lastEvidenceAt: expert.lastEvidenceAt ?? null,
        windows: {
          day: compactWindow('day'),
          week: compactWindow('week'),
          month: compactWindow('month')
        }
      };
    });
    // Per-symbol serving weights must follow one exact artifact lineage.
    // Stable algorithm experts deliberately aggregate versions and therefore
    // cannot safely tune a symbol-local serving head.
    const models = (Array.isArray(full.models) ? full.models : []).map((item) => {
      const model = recordValue(item);
      const windows = recordValue(model.windows);
      const compactWindow = (key: 'day' | 'week' | 'month') => {
        const window = recordValue(windows[key]);
        return {
          labeledPredictions: finiteNumber(window.labeledPredictions) ?? 0,
          activePredictions: finiteNumber(window.activePredictions) ?? 0,
          coverage: finiteNumber(window.coverage) ?? 0,
          activeHitRate: finiteNumber(window.activeHitRate) ?? 0,
          netDirectionalReturn: finiteNumber(window.netDirectionalReturn) ?? 0,
          averageDirectionalReturn: finiteNumber(window.averageDirectionalReturn) ?? 0,
          independentDecisions: finiteNumber(window.independentDecisions) ?? 0,
          independentDays: finiteNumber(window.independentDays) ?? 0
        };
      };
      return {
        modelVersion: model.modelVersion ?? null,
        modelType: model.modelType ?? null,
        labeledPredictions: finiteNumber(model.labeledPredictions) ?? 0,
        activePredictions: finiteNumber(model.activePredictions) ?? 0,
        activeHitRate: finiteNumber(model.activeHitRate) ?? 0,
        netDirectionalReturn: finiteNumber(model.netDirectionalReturn) ?? 0,
        averageDirectionalReturn: finiteNumber(model.averageDirectionalReturn) ?? 0,
        lastLabeledAt: model.lastLabeledAt ?? null,
        lastEvidenceAt: model.lastEvidenceAt ?? null,
        windows: {
          day: compactWindow('day'),
          week: compactWindow('week'),
          month: compactWindow('month')
        }
      };
    });
    const value = {
      generatedAt: full.generatedAt ?? new Date().toISOString(),
      routing: true,
      overall: full.overall ?? {},
      models,
      experts,
      use: 'adaptive_horizon_routing_only',
      autoApprovalAllowed: false
    };
    const cacheSeconds = Math.max(
      30,
      Math.min(
        900,
        Number.parseInt(process.env.MODEL_FEEDBACK_ROUTING_CACHE_SECONDS ?? '300', 10) || 300
      )
    );
    this.feedbackRoutingSummaryCache = {
      expiresAt: Date.now() + cacheSeconds * 1_000,
      value
    };
    return value;
  }

  async compactFeedbackSummary(
    modelVersion?: string,
    modelType?: string,
    limit = 24,
    bypassCache = false
  ): Promise<Record<string, unknown>> {
    const boundedLimit = Math.max(1, Math.min(100, Math.trunc(limit) || 24));
    const cacheable = !modelVersion && !modelType;
    if (
      cacheable
      && !bypassCache
      && this.feedbackCompactSummaryCache
      && this.feedbackCompactSummaryCache.limit === boundedLimit
      && this.feedbackCompactSummaryCache.expiresAt > Date.now()
    ) return this.feedbackCompactSummaryCache.value;
    const match: Record<string, unknown> = { 'realizedOutcome.status': 'labeled' };
    if (modelVersion) match.modelVersion = modelVersion;
    if (modelType) match.modelType = modelType;
    const generatedAt = new Date();
    const result = await this.predictions.aggregate<RecordDocument>([
      { $match: match },
      {
        $group: {
          _id: { modelVersion: '$modelVersion', modelType: '$modelType' },
          labeledPredictions: { $sum: 1 },
          activePredictions: {
            $sum: { $cond: [{ $ne: ['$prediction', 0] }, 1, 0] }
          },
          correctPredictions: {
            $sum: { $cond: ['$realizedOutcome.correct', 1, 0] }
          },
          activeCorrectPredictions: {
            $sum: {
              $cond: [
                {
                  $and: [
                    { $ne: ['$prediction', 0] },
                    '$realizedOutcome.correct'
                  ]
                },
                1,
                0
              ]
            }
          },
          confidenceSum: { $sum: { $ifNull: ['$confidence', 0] } },
          netDirectionalReturn: {
            $sum: { $ifNull: ['$realizedOutcome.directionalReturn', 0] }
          },
          lastLabeledAt: { $max: '$realizedOutcome.labeledAt' }
        }
      },
      {
        $facet: {
          overall: [{
            $group: {
              _id: null,
              models: { $sum: 1 },
              labeledPredictions: { $sum: '$labeledPredictions' },
              activePredictions: { $sum: '$activePredictions' },
              correctPredictions: { $sum: '$correctPredictions' },
              activeCorrectPredictions: { $sum: '$activeCorrectPredictions' },
              confidenceSum: { $sum: '$confidenceSum' },
              netDirectionalReturn: { $sum: '$netDirectionalReturn' }
            }
          }],
          models: [
            { $sort: { lastLabeledAt: -1, '_id.modelVersion': 1 } },
            { $limit: boundedLimit }
          ]
        }
      }
    ]).exec();
    const facet = result[0] ?? {};
    const totals = Array.isArray(facet.overall) ? facet.overall[0] ?? {} : {};
    const rows = Array.isArray(facet.models) ? facet.models : [];
    const labeledPredictions = finiteNumber(totals.labeledPredictions) ?? 0;
    const activePredictions = finiteNumber(totals.activePredictions) ?? 0;
    const correctPredictions = finiteNumber(totals.correctPredictions) ?? 0;
    const activeCorrectPredictions = finiteNumber(totals.activeCorrectPredictions) ?? 0;
    const confidenceSum = finiteNumber(totals.confidenceSum) ?? 0;
    const netDirectionalReturn = finiteNumber(totals.netDirectionalReturn) ?? 0;
    const summary = {
      generatedAt: generatedAt.toISOString(),
      compact: true,
      filters: { modelVersion: modelVersion ?? null, modelType: modelType ?? null },
      overall: {
        labeledPredictions,
        activePredictions,
        noTradePredictions: labeledPredictions - activePredictions,
        coverage: labeledPredictions > 0 ? activePredictions / labeledPredictions : 0,
        hitRate: labeledPredictions > 0 ? correctPredictions / labeledPredictions : 0,
        activeHitRate: activePredictions > 0 ? activeCorrectPredictions / activePredictions : 0,
        averageConfidence: labeledPredictions > 0 ? confidenceSum / labeledPredictions : 0,
        netDirectionalReturn,
        averageDirectionalReturn: labeledPredictions > 0
          ? netDirectionalReturn / labeledPredictions
          : 0
      },
      models: rows.map((row) => {
        const labeled = finiteNumber(row.labeledPredictions) ?? 0;
        const active = finiteNumber(row.activePredictions) ?? 0;
        const correct = finiteNumber(row.correctPredictions) ?? 0;
        const activeCorrect = finiteNumber(row.activeCorrectPredictions) ?? 0;
        const confidence = finiteNumber(row.confidenceSum) ?? 0;
        const netReturn = finiteNumber(row.netDirectionalReturn) ?? 0;
        return {
          modelVersion: row._id?.modelVersion,
          modelType: row._id?.modelType,
          labeledPredictions: labeled,
          activePredictions: active,
          noTradePredictions: labeled - active,
          coverage: labeled > 0 ? active / labeled : 0,
          hitRate: labeled > 0 ? correct / labeled : 0,
          activeHitRate: active > 0 ? activeCorrect / active : 0,
          averageConfidence: labeled > 0 ? confidence / labeled : 0,
          netDirectionalReturn: netReturn,
          averageDirectionalReturn: active > 0 ? netReturn / active : 0,
          lastLabeledAt: row.lastLabeledAt ?? null
        };
      }),
      modelsTotal: finiteNumber(totals.models) ?? 0,
      modelsReturned: rows.length,
      experts: [],
      use: 'dashboard_observability_only',
      autoApprovalAllowed: false
    };
    if (cacheable) {
      const cacheSeconds = Math.max(
        5,
        Math.min(
          300,
          Number.parseInt(process.env.MODEL_FEEDBACK_COMPACT_CACHE_SECONDS ?? '30', 10) || 30
        )
      );
      this.feedbackCompactSummaryCache = {
        expiresAt: Date.now() + cacheSeconds * 1_000,
        limit: boundedLimit,
        value: summary
      };
    }
    return summary;
  }

  async feedbackSummary(
    modelVersion?: string,
    modelType?: string,
    bypassCache = false
  ): Promise<Record<string, unknown>> {
    const cacheable = !modelVersion && !modelType;
    if (
      cacheable
      && !bypassCache
      && this.feedbackSummaryCache
      && this.feedbackSummaryCache.expiresAt > Date.now()
    ) return this.feedbackSummaryCache.value;
    const match: Record<string, unknown> = { 'realizedOutcome.status': 'labeled' };
    if (modelVersion) match.modelVersion = modelVersion;
    if (modelType) match.modelType = modelType;
    const generatedAt = new Date();
    const windowSpecs = [
      { key: 'day', since: new Date(generatedAt.getTime() - 24 * 60 * 60 * 1_000) },
      { key: 'week', since: new Date(generatedAt.getTime() - 7 * 24 * 60 * 60 * 1_000) },
      { key: 'month', since: new Date(generatedAt.getTime() - 30 * 24 * 60 * 60 * 1_000) }
    ] as const;
    const horizonBucketMs = {
      $switch: {
        branches: [
          { case: { $eq: ['$modelType', 'unified_market_5m'] }, then: 5 * 60 * 1_000 },
          { case: { $eq: ['$modelType', 'unified_market_15m'] }, then: 15 * 60 * 1_000 },
          { case: { $eq: ['$modelType', 'unified_market_30m'] }, then: 30 * 60 * 1_000 }
        ],
        default: 5 * 60 * 1_000
      }
    };
    // One independent cohort is one symbol in one non-overlapping forecast
    // horizon. Minute-by-minute overlapping forecasts must not masquerade as
    // independent evidence merely because they are separate documents.
    const independentDecisionKey = {
      $concat: [
        { $toUpper: { $ifNull: ['$symbol', 'UNKNOWN'] } },
        ':',
        {
          $toString: {
            $multiply: [
              {
                $floor: {
                  $divide: [{ $toLong: '$timestamp' }, horizonBucketMs]
                }
              },
              horizonBucketMs
            ]
          }
        }
      ]
    };
    const independentDayKey = {
      $dateToString: {
        date: '$timestamp',
        format: '%Y-%m-%d',
        timezone: 'UTC'
      }
    };
    const causalOutcomeAt = {
      $convert: {
        input: {
          $ifNull: [
            '$realizedOutcome.labelEndTimestamp',
            { $ifNull: ['$realizedOutcome.exitTimestamp', '$timestamp'] }
          ]
        },
        to: 'date',
        onError: '$timestamp',
        onNull: '$timestamp'
      }
    };
    const windowGroupFields = Object.fromEntries(
      windowSpecs.flatMap(({ key, since }) => {
        // Attribute performance to when the forecast was made, not when a
        // delayed labeling job happened to process it. Otherwise an old
        // backlog can masquerade as today's regime evidence.
        const recent = { $gte: ['$timestamp', since] };
        const recentActive = {
          $and: [recent, { $ne: ['$prediction', 0] }]
        };
        return [
          [`${key}LabeledPredictions`, { $sum: { $cond: [recent, 1, 0] } }],
          [`${key}ActivePredictions`, { $sum: { $cond: [recentActive, 1, 0] } }],
          [`${key}ActiveCorrectPredictions`, {
            $sum: {
              $cond: [
                {
                  $and: [
                    recent,
                    { $ne: ['$prediction', 0] },
                    '$realizedOutcome.correct'
                  ]
                },
                1,
                0
              ]
            }
          }],
          [`${key}NetDirectionalReturn`, {
            $sum: {
              $cond: [
                recent,
                { $ifNull: ['$realizedOutcome.directionalReturn', 0] },
                0
              ]
            }
          }],
          [`${key}IndependentDecisionKeys`, {
            $addToSet: {
              $cond: [recentActive, independentDecisionKey, null]
            }
          }],
          [`${key}IndependentDayKeys`, {
            $addToSet: {
              $cond: [recentActive, independentDayKey, null]
            }
          }]
        ];
      })
    );
    const feedbackGroupStage = {
      _id: { modelVersion: '$modelVersion', modelType: '$modelType' },
      labeledPredictions: { $sum: 1 },
      activePredictions: {
        $sum: { $cond: [{ $ne: ['$prediction', 0] }, 1, 0] }
      },
      correctPredictions: {
        $sum: { $cond: ['$realizedOutcome.correct', 1, 0] }
      },
      activeCorrectPredictions: {
        $sum: {
          $cond: [
            {
              $and: [
                { $ne: ['$prediction', 0] },
                '$realizedOutcome.correct'
              ]
            },
            1,
            0
          ]
        }
      },
      confidenceSum: { $sum: { $ifNull: ['$confidence', 0] } },
      netDirectionalReturn: {
        $sum: { $ifNull: ['$realizedOutcome.directionalReturn', 0] }
      },
      // Keep processing time for diagnostics only. Routing freshness uses the
      // causal forecast/outcome clock below and never this field.
      lastLabeledAt: { $max: '$realizedOutcome.labeledAt' },
      lastForecastAt: { $max: '$timestamp' },
      lastOutcomeAt: { $max: causalOutcomeAt },
      lastEvidenceAt: { $max: causalOutcomeAt },
      ...windowGroupFields
    };
    const aggregateFeedback = (criteria: Record<string, unknown>) =>
      this.predictions.aggregate<RecordDocument>([
        { $match: criteria },
        { $group: feedbackGroupStage },
        { $sort: { lastLabeledAt: -1 } }
      ]).exec();
    const compatibleExpertMatch: Record<string, unknown> = {
      ...match,
      modelType: modelType ?? { $in: unifiedModelTypes },
      'realizedOutcome.feedbackContractVersion':
        FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
    };
    const [grouped, compatibleExpertGrouped] = await Promise.all([
      aggregateFeedback(match),
      aggregateFeedback(compatibleExpertMatch)
    ]);
    const feedbackVersionIds = [...grouped, ...compatibleExpertGrouped]
      .map((row) => String(row._id?.modelVersion ?? '').trim())
      .filter(Boolean);
    const feedbackVersions = feedbackVersionIds.length > 0
      ? await this.versions.find({
          modelVersion: { $in: feedbackVersionIds }
        }).lean() as RecordDocument[]
      : [];
    const feedbackVersionById = new Map(
      feedbackVersions.map((version) => [
        String(version.modelVersion ?? ''),
        version
      ])
    );
    const uniqueStrings = (value: unknown): string[] => [
      ...new Set(
        (Array.isArray(value) ? value : [])
          .map((item) => String(item ?? '').trim())
          .filter(Boolean)
      )
    ];
    const windowSummary = (
      row: RecordDocument,
      key: 'day' | 'week' | 'month',
      includeEvidenceKeys = false
    ): Record<string, unknown> => {
      const labeledPredictions =
        finiteNumber(row[`${key}LabeledPredictions`]) ?? 0;
      const activePredictions =
        finiteNumber(row[`${key}ActivePredictions`]) ?? 0;
      const activeCorrectPredictions = finiteNumber(
        row[`${key}ActiveCorrectPredictions`]
      ) ?? 0;
      const netDirectionalReturn = finiteNumber(
        row[`${key}NetDirectionalReturn`]
      ) ?? 0;
      const independentDecisionKeys = uniqueStrings(
        row[`${key}IndependentDecisionKeys`]
      );
      const independentDayKeys = uniqueStrings(
        row[`${key}IndependentDayKeys`]
      );
      return {
        labeledPredictions,
        activePredictions,
        coverage: labeledPredictions > 0
          ? activePredictions / labeledPredictions
          : 0,
        activeHitRate: activePredictions > 0
          ? activeCorrectPredictions / activePredictions
          : 0,
        netDirectionalReturn,
        averageDirectionalReturn: activePredictions > 0
          ? netDirectionalReturn / activePredictions
          : 0,
        independentDecisions: independentDecisionKeys.length,
        independentDays: independentDayKeys.length,
        ...(includeEvidenceKeys ? {
          independentDecisionKeys,
          independentDayKeys
        } : {})
      };
    };
    const buildFeedbackModels = (
      rows: RecordDocument[],
      includeEvidenceKeys = false
    ) => rows.map((row) => {
      const version = feedbackVersionById.get(
        String(row._id.modelVersion ?? '')
      );
      const labelContract = recordValue(version?.labelContract);
      return {
        modelVersion: row._id.modelVersion,
        modelType: row._id.modelType,
        algorithm: modelAlgorithm(version ?? {}) || null,
        stateVersion:
          String(version?.stateVersion ?? '').trim() || null,
        labelContractVersion:
          String(labelContract.version ?? '').trim() || null,
        trainingSymbol:
          String(version?.trainingSymbol ?? '').trim().toUpperCase() || null,
        labeledPredictions: row.labeledPredictions,
        activePredictions: row.activePredictions,
        noTradePredictions: row.labeledPredictions - row.activePredictions,
        coverage: row.labeledPredictions > 0 ? row.activePredictions / row.labeledPredictions : 0,
        hitRate: row.labeledPredictions > 0 ? row.correctPredictions / row.labeledPredictions : 0,
        activeHitRate: row.activePredictions > 0 ? row.activeCorrectPredictions / row.activePredictions : 0,
        averageConfidence: row.labeledPredictions > 0 ? row.confidenceSum / row.labeledPredictions : 0,
        netDirectionalReturn: row.netDirectionalReturn,
        averageDirectionalReturn: row.activePredictions > 0 ? row.netDirectionalReturn / row.activePredictions : 0,
        windows: {
          day: windowSummary(row, 'day', includeEvidenceKeys),
          week: windowSummary(row, 'week', includeEvidenceKeys),
          month: windowSummary(row, 'month', includeEvidenceKeys)
        },
        lastLabeledAt: row.lastLabeledAt,
        lastForecastAt: row.lastForecastAt,
        lastOutcomeAt: row.lastOutcomeAt,
        lastEvidenceAt: row.lastEvidenceAt
      };
    });
    const models = buildFeedbackModels(grouped);
    const experts = aggregateStableFeedbackExperts(
      buildFeedbackModels(compatibleExpertGrouped, true)
    );
    const totals = grouped.reduce((aggregate, row) => ({
      labeledPredictions: aggregate.labeledPredictions + row.labeledPredictions,
      activePredictions: aggregate.activePredictions + row.activePredictions,
      correctPredictions: aggregate.correctPredictions + row.correctPredictions,
      activeCorrectPredictions: aggregate.activeCorrectPredictions + row.activeCorrectPredictions,
      confidenceSum: aggregate.confidenceSum + row.confidenceSum,
      netDirectionalReturn: aggregate.netDirectionalReturn + row.netDirectionalReturn
    }), { labeledPredictions: 0, activePredictions: 0, correctPredictions: 0, activeCorrectPredictions: 0, confidenceSum: 0, netDirectionalReturn: 0 });
    const summary = {
      generatedAt: generatedAt.toISOString(),
      filters: { modelVersion: modelVersion ?? null, modelType: modelType ?? null },
      overall: {
        labeledPredictions: totals.labeledPredictions,
        activePredictions: totals.activePredictions,
        noTradePredictions: totals.labeledPredictions - totals.activePredictions,
        coverage: totals.labeledPredictions > 0 ? totals.activePredictions / totals.labeledPredictions : 0,
        hitRate: totals.labeledPredictions > 0 ? totals.correctPredictions / totals.labeledPredictions : 0,
        activeHitRate: totals.activePredictions > 0 ? totals.activeCorrectPredictions / totals.activePredictions : 0,
        averageConfidence: totals.labeledPredictions > 0 ? totals.confidenceSum / totals.labeledPredictions : 0,
        netDirectionalReturn: totals.netDirectionalReturn,
        averageDirectionalReturn: totals.labeledPredictions > 0 ? totals.netDirectionalReturn / totals.labeledPredictions : 0
      },
      models,
      experts,
      use: 'shadow_feedback_only',
      autoApprovalAllowed: false
    };
    if (cacheable) {
      const cacheSeconds = Math.max(
        60,
        Math.min(
          3_600,
          Number.parseInt(process.env.MODEL_FEEDBACK_SUMMARY_CACHE_SECONDS ?? '900', 10) || 900
        )
      );
      this.feedbackSummaryCache = {
        expiresAt: Date.now() + cacheSeconds * 1_000,
        value: summary
      };
    }
    return summary;
  }

  private cleanStatusVersion(
    version: RecordDocument,
    compact: boolean
  ): Record<string, unknown> {
    if (!compact) return this.cleanVersion(version);
    const architecture = registryArchitecture(version);
    const neural = isNeuralChallengerModel(version);
    const promotionGate = cleanPromotionGate(version.promotionGate);
    return {
      modelVersion: version.modelVersion,
      modelType: version.modelType,
      trainingSymbol: version.trainingSymbol ?? null,
      algorithm: version.algorithm ?? modelAlgorithm(version),
      ...(architecture ? { architecture } : {}),
      bundleId: version.bundleId ?? null,
      stateVersion: version.stateVersion ?? null,
      featureSetVersion: version.featureSetVersion ?? null,
      labelContract: version.labelContract ?? {},
      validationMetrics: cleanCompactStatusMetrics(version.validationMetrics),
      ...(Object.keys(promotionGate).length ? {
        promotionGate,
        qualityGateReasons: promotionGate.reasons
      } : {}),
      backtestMetrics: cleanCompactStatusMetrics(version.backtestMetrics),
      shadowTestMetrics: cleanCompactStatusMetrics(version.shadowTestMetrics),
      ...(neural ? {
        displayName: 'Neural Challenger',
        challenger: 'neural',
        stage: 'research_shadow',
        displayStatus: 'research_shadow',
        researchOnly: true,
        executionEligible: false
      } : {}),
      status: version.status,
      createdAt: version.createdAt ?? null
    };
  }

  private cleanVersion(version: RecordDocument): Record<string, unknown> {
    const validationMetrics = cleanMetrics(version.validationMetrics);
    const calibration = calibrationMetrics(version, validationMetrics);
    const hyperparameters = cleanPublicParameters(version.hyperparameters);
    const architecture = registryArchitecture(version);
    const inputContract = resolveInputContract(version);
    const resolvedSequenceLength = sequenceLength(version, inputContract);
    const curves = resolveEpochCurves(version);
    const parameterCount = modelParameterCount(version, validationMetrics);
    const inferenceLatencyMs = modelInferenceLatencyMs(version, validationMetrics);
    const seed = finiteNumber(version.seed);
    const neural = isNeuralChallengerModel(version);
    const promotionGate = cleanPromotionGate(version.promotionGate);
    return {
      modelVersion: version.modelVersion,
      modelType: version.modelType,
      trainingSymbol: version.trainingSymbol ?? null,
      algorithm: version.algorithm ?? modelAlgorithm(version),
      ...(architecture ? { architecture } : {}),
      featureSet: version.featureSet ?? [],
      bundleId: version.bundleId ?? null,
      stateVersion: version.stateVersion ?? null,
      featureSetVersion: version.featureSetVersion ?? null,
      datasetVersion: cleanLineageIdentifier(version.datasetVersion, 240),
      datasetManifestId: cleanLineageIdentifier(
        version.datasetManifestId,
        160
      ),
      labelContract: version.labelContract ?? {},
      trainingPeriod: version.trainingPeriod ?? {},
      validationMetrics,
      ...(Object.keys(promotionGate).length ? {
        promotionGate,
        qualityGateReasons: promotionGate.reasons
      } : {}),
      backtestMetrics: cleanMetrics(version.backtestMetrics),
      shadowTestMetrics: cleanMetrics(version.shadowTestMetrics),
      ...(Object.keys(calibration).length ? { calibrationMetrics: calibration } : {}),
      ...(Object.keys(hyperparameters).length ? { hyperparameters } : {}),
      ...(Object.keys(inputContract).length ? { inputContract } : {}),
      ...(resolvedSequenceLength !== null ? { sequenceLength: resolvedSequenceLength } : {}),
      ...(Object.keys(curves).length ? { epochCurves: curves } : {}),
      ...(parameterCount !== null ? { parameterCount } : {}),
      ...(inferenceLatencyMs !== null ? { inferenceLatencyMs } : {}),
      ...(seed !== null ? { seed } : {}),
      ...(neural ? {
        displayName: 'Neural Challenger',
        challenger: 'neural',
        stage: 'research_shadow',
        displayStatus: 'research_shadow',
        researchOnly: true,
        executionEligible: false
      } : {}),
      status: version.status,
      createdAt: version.createdAt ?? null
    };
  }

  private cleanPolicy(policy: RecordDocument): Record<string, unknown> {
    return {
      policyVersion: policy.policyVersion,
      algorithm: policy.algorithm,
      trainingConfig: policy.trainingConfig ?? {},
      evaluationMetrics: cleanMetrics(policy.evaluationMetrics),
      status: policy.status,
      autoDeployAllowed: policy.autoDeployAllowed === true,
      createdAt: policy.createdAt ?? null,
      researchOnly: true
    };
  }

  private cleanRecentPolicy(policy: RecordDocument): Record<string, unknown> {
    const trainingConfig = recordValue(policy.trainingConfig);
    return {
      policyVersion: policy.policyVersion,
      algorithm: policy.algorithm,
      trainingConfig: {
        ...(typeof trainingConfig.symbol === 'string' ? { symbol: trainingConfig.symbol } : {}),
        ...(typeof trainingConfig.timeframe === 'string' ? { timeframe: trainingConfig.timeframe } : {}),
        ...(typeof trainingConfig.stateVersion === 'string' ? { stateVersion: trainingConfig.stateVersion } : {}),
        ...(finiteNumber(trainingConfig.featureCount) !== null
          ? { featureCount: finiteNumber(trainingConfig.featureCount) }
          : {})
      },
      evaluationMetrics: cleanCompactRlMetrics(policy.evaluationMetrics),
      status: policy.status,
      autoDeployAllowed: policy.autoDeployAllowed === true,
      createdAt: policy.createdAt ?? null,
      researchOnly: true
    };
  }
}

@Controller('models')
export class ModelRegistryController {
  constructor(private readonly registry: ModelRegistryService, private readonly config: ConfigService) {}

  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }

  @Get('status') status(): Promise<Record<string, unknown>> { return this.registry.summary(); }
  @Get('fast-scalp/status') fastScalpStatus(): Promise<Record<string, unknown>> { return this.registry.fastScalpStatus(); }
  @Get('unified-market/status') unifiedMarketStatus(@Query('compact') compact?: string): Promise<Record<string, unknown>> {
    return this.registry.unifiedMarketStatus(compact === 'true');
  }
  @Get('unified-market/analytics') unifiedMarketAnalytics(@Query('limit') raw?: string): Promise<Record<string, unknown>> {
    return this.registry.unifiedMarketAnalytics(Math.max(12, Math.min(240, Number.parseInt(raw ?? '', 10) || 120)));
  }
  @Get('experts/portfolio') expertPortfolio(): Promise<Record<string, unknown>> {
    return this.registry.expertPortfolio();
  }
  @Get('experts/router') expertRouter(
    @Query('task') rawTask?: string,
    @Query('symbol') rawSymbol?: string,
    @Query('horizon') rawHorizon?: string,
    @Query('regime') rawRegime?: string,
    @Query('outcomeContract') rawOutcomeContract?: string
  ): Promise<Record<string, unknown>> {
    const task = rawTask?.trim() || undefined;
    const symbol = rawSymbol?.trim().toUpperCase() || undefined;
    const horizon = rawHorizon?.trim().toLowerCase() || undefined;
    const regime = rawRegime?.trim().toLowerCase() || undefined;
    const outcomeContract = rawOutcomeContract?.trim() || undefined;
    if (task && task !== 'directional_entry') {
      throw new BadRequestException('EXPERT_ROUTER_TASK_INVALID');
    }
    if (symbol && (symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol))) {
      throw new BadRequestException('EXPERT_ROUTER_SYMBOL_INVALID');
    }
    if (horizon && !/^\d+[mhd]$/.test(horizon)) {
      throw new BadRequestException('EXPERT_ROUTER_HORIZON_INVALID');
    }
    if (regime && ![
      'asia', 'london', 'london_new_york_overlap', 'new_york', 'off_session'
    ].includes(regime)) {
      throw new BadRequestException('EXPERT_ROUTER_REGIME_INVALID');
    }
    if (
      outcomeContract
      && (outcomeContract.length > 800 || !/^[A-Za-z0-9_.:+/-]+$/.test(outcomeContract))
    ) throw new BadRequestException('EXPERT_ROUTER_OUTCOME_CONTRACT_INVALID');
    return this.registry.expertRouter({ task, symbol, horizon, regime, outcomeContract });
  }
  @Get('experts/coordinator-router') coordinatorExpertRouter(
    @Headers('x-internal-secret') internalSecret: string | undefined,
    @Query('symbol') rawSymbol?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(internalSecret);
    const symbol = rawSymbol?.trim().toUpperCase() ?? '';
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) {
      throw new BadRequestException('COORDINATOR_EXPERT_ROUTER_SYMBOL_INVALID');
    }
    return this.registry.coordinatorExpertRouter(symbol);
  }
  @Get('predictions/coordinator-opinions') coordinatorExpertOpinions(
    @Query('symbol') symbol: string | undefined,
    @Query('timestamp') timestamp: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.coordinatorExpertOpinions(symbol ?? '', timestamp ?? '');
  }
  @Post('predictions/historical-prequential-opinions') historicalPrequentialShadowOpinions(
    @Body() dto: HistoricalPrequentialOpinionsDto,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.historicalPrequentialShadowOpinions(dto.symbol, dto.timestamps);
  }
  @Get('unified-market/progress') unifiedMarketProgress(@Query('limit') raw?: string): Promise<UnifiedTrainingProgress> {
    return this.registry.unifiedMarketProgress(Math.max(1, Math.min(60, Number.parseInt(raw ?? '', 10) || 24)));
  }
  @Get('recent') recent(@Query('limit') raw?: string, @Query('compact') compact?: string): Promise<Record<string, unknown>> {
    return this.registry.recent(
      Math.max(1, Math.min(50, Number.parseInt(raw ?? '', 10) || 10)),
      compact === 'true'
    );
  }
  @Get('latest') latest(
    @Query('modelType') modelType = 'technical_direction_model',
    @Query('allowTrained') allowTrained?: string,
    @Query('allowRejectedExploration') allowRejectedExploration?: string,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown> | null> {
    const rejectedRequested = allowRejectedExploration === 'true';
    if (rejectedRequested) this.assertInternal(secret);
    return this.registry.latest(modelType, allowTrained === 'true', rejectedRequested);
  }
  @Get('opportunity-stage-a/latest-exact-artifact') latestOpportunityShadowArtifact(
    @Query('symbol') symbol: string | undefined,
    @Query('decisionAt') decisionAt: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown> | null> {
    this.assertInternal(secret);
    return this.registry.latestOpportunityShadowArtifact(
      symbol ?? '',
      decisionAt ?? ''
    );
  }
  @Get('unified-market/latest-bundle') latestUnifiedBundle(@Query('symbol') rawSymbol?: string, @Query('allowTrained') allowTrained?: string, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown> | null> {
    const trainedRequested = allowTrained === 'true';
    if (trainedRequested) this.assertInternal(secret);
    const symbol = rawSymbol?.trim().toUpperCase() ?? '';
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) throw new BadRequestException('UNIFIED_TRAINING_SYMBOL_REQUIRED');
    return this.registry.latestUnifiedBundle(symbol, trainedRequested);
  }
  @Get('unified-market/latest-candidate-shadow-bundle') latestUnifiedCandidateShadowBundle(
    @Query('algorithm') algorithm?: string,
    @Query('symbol') rawSymbol?: string,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown> | null> {
    this.assertInternal(secret);
    const symbol = rawSymbol?.trim().toUpperCase() ?? '';
    if (!symbol || symbol.length > 24 || !/^[A-Z0-9._-]+$/.test(symbol)) throw new BadRequestException('UNIFIED_TRAINING_SYMBOL_REQUIRED');
    return this.registry.latestUnifiedCandidateShadowBundle(symbol, algorithm);
  }
  @Get('rl/latest') latestRl(
    @Query('allowEvaluated') allowEvaluated?: string,
    @Query('allowRejectedExploration') allowRejectedExploration?: string,
    @Query('symbol') symbol?: string,
    @Query('stateVersion') stateVersion?: string,
    @Query('timeframe') timeframe?: string,
    @Query('featureCount') rawFeatureCount?: string,
    @Query('featureSetHash') featureSetHash?: string,
    @Query('labelContractVersion') labelContractVersion?: string,
    @Query('costModelVersion') costModelVersion?: string,
    @Query('policyContractVersion') policyContractVersion?: string,
    @Query('actionContractVersion') actionContractVersion?: string,
    @Query('rewardContractVersion') rewardContractVersion?: string,
    @Query('demoRewardDetailContractVersion') demoRewardDetailContractVersion?: string,
    @Query('temporalSplitContractVersion') temporalSplitContractVersion?: string
  ): Promise<Record<string, unknown> | null> {
    const clean = (value: string | undefined, name: string): string | undefined => {
      const text = value?.trim();
      if (!text) return undefined;
      if (text.length > 200 || !/^[A-Za-z0-9_.:+/-]+$/.test(text)) {
        throw new BadRequestException(`RL_POLICY_${name}_INVALID`);
      }
      return text;
    };
    if (rawFeatureCount !== undefined && !/^\d+$/.test(rawFeatureCount.trim())) {
      throw new BadRequestException('RL_POLICY_FEATURE_COUNT_INVALID');
    }
    const parsedFeatureCount = rawFeatureCount === undefined
      ? undefined
      : Number.parseInt(rawFeatureCount, 10);
    if (
      parsedFeatureCount !== undefined
      && (!Number.isInteger(parsedFeatureCount) || parsedFeatureCount < 1 || parsedFeatureCount > 512)
    ) throw new BadRequestException('RL_POLICY_FEATURE_COUNT_INVALID');
    const normalizedHash = featureSetHash?.trim().toLowerCase() || undefined;
    if (normalizedHash && !/^[a-f0-9]{64}$/.test(normalizedHash)) {
      throw new BadRequestException('RL_POLICY_FEATURE_SET_HASH_INVALID');
    }
    const normalizedTimeframe = clean(timeframe, 'TIMEFRAME')?.toUpperCase();
    if (normalizedTimeframe && normalizedTimeframe !== 'M1') {
      throw new BadRequestException('RL_POLICY_TIMEFRAME_UNSUPPORTED');
    }
    return this.registry.latestRlPolicy(
      allowEvaluated === 'true',
      allowRejectedExploration === 'true',
      symbol,
      {
        stateVersion: clean(stateVersion, 'STATE_VERSION'),
        timeframe: normalizedTimeframe,
        featureCount: parsedFeatureCount,
        featureSetHash: normalizedHash,
        labelContractVersion: clean(labelContractVersion, 'LABEL_CONTRACT'),
        costModelVersion: clean(costModelVersion, 'COST_MODEL'),
        policyContractVersion: clean(policyContractVersion, 'POLICY_CONTRACT'),
        actionContractVersion: clean(actionContractVersion, 'ACTION_CONTRACT'),
        rewardContractVersion: clean(rewardContractVersion, 'REWARD_CONTRACT'),
        demoRewardDetailContractVersion: clean(
          demoRewardDetailContractVersion,
          'DEMO_REWARD_DETAIL_CONTRACT'
        ),
        temporalSplitContractVersion: clean(
          temporalSplitContractVersion,
          'TEMPORAL_SPLIT_CONTRACT'
        )
      }
    );
  }
  @Get('rl/shadow-feedback') rlShadowFeedback(
    @Query('policyVersion') policyVersion: string | undefined,
    @Query('symbol') symbol: string | undefined,
    @Query('limit') rawLimit: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    const limit = Math.max(1, Math.min(1_000, Number.parseInt(rawLimit ?? '', 10) || 250));
    return this.registry.unifiedRlShadowFeedback(policyVersion, symbol, limit);
  }
  @Post('predictions') prediction(@Body() dto: RecordPredictionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.recordPrediction(dto);
  }
  @Post('unified-market/decisions') unifiedDecision(@Body() dto: RecordUnifiedDecisionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.recordUnifiedDecision(dto);
  }
  @Post('approve') approve(@Body() dto: ApproveModelDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.approveModel(dto);
  }
  @Post('feedback/label') labelFeedback(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.registry.labelMaturePredictions(Math.max(1, Math.min(1_000, Number.parseInt(raw ?? '', 10) || 250)));
  }
  @Get('feedback') feedback(
    @Query('modelVersion') modelVersion: string | undefined,
    @Query('modelType') modelType: string | undefined,
    @Query('compact') compact: string | undefined,
    @Query('limit') rawLimit: string | undefined,
    @Query('routing') routing: string | undefined
  ): Promise<Record<string, unknown>> {
    const normalizedVersion = modelVersion?.trim() || undefined;
    const normalizedType = modelType?.trim() || undefined;
    if (compact === 'router' || routing === 'true') {
      return this.registry.routingFeedbackSummary();
    }
    if (compact === 'true') {
      const limit = Math.max(1, Math.min(100, Number.parseInt(rawLimit ?? '', 10) || 24));
      return this.registry.compactFeedbackSummary(normalizedVersion, normalizedType, limit);
    }
    return this.registry.feedbackSummary(normalizedVersion, normalizedType);
  }
}

@Module({ imports: [ModelsModule, RuntimeSettingsModule], controllers: [ModelRegistryController], providers: [ModelRegistryService], exports: [ModelRegistryService] })
export class ModelRegistryModule {}
