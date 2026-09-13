import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  STAGE_A_SHADOW_PREDICTION_CONTRACT,
  stageAExactShadowLogPath
} from './stage-a-exact-shadow';
import {
  analyzeLearningCanaryExperiences,
  fetchLearningCanaryEntryReplays,
  fetchLearningCanaryExperiences,
  persistLearningCanaryAnalysis,
  type LearningCanaryAnalysis
} from './learning-canary-analysis';
import {
  buildTradePathQualityShadow,
  persistTradePathQualityShadow,
  type TradePathQualityShadowSnapshot
} from './trade-path-quality-shadow';
import {
  buildPastTradeMemoryShadow,
  persistPastTradeMemoryShadow,
  type PastTradeMemoryShadowSnapshot
} from './past-trade-memory-shadow';
import {
  runTradePathClassifierShadowSuite,
  type TradePathClassifierSuiteResult
} from './trade-path-classifier-shadow';

export const ENTRY_QUALITY_SHADOW_CONTRACT_VERSION =
  'entry-quality-shadow-challenger-v1' as const;

export const ENTRY_QUALITY_SHADOW_POLICY = Object.freeze({
  minimumPairedTrades: 300,
  minimumIndependentDays: 20,
  minimumSelectionPairedTrades: 240,
  minimumSelectionIndependentDays: 16,
  minimumLockedPairedTrades: 60,
  minimumLockedIndependentDays: 4,
  confidenceLevel: .95,
  minimumProfitFactor: 1.10,
  minimumCoverage: .70,
  maximumMedianTransactionCostR: .25,
  minimumMedianStopToSpreadRatio: 4,
  minimumCostGeometryCoverage: .70,
  bootstrapResamples: 2_000,
  confidenceIntervalMethod: 'paired_decision_day_block_bootstrap_2000_p95_v1'
} as const);

export const ENTRY_QUALITY_DURABLE_RETENTION_POLICY = Object.freeze({
  contractVersion: 'entry-quality-durable-retention-v1',
  maximumDiscoveryDecisionsPerScope: 180,
  maximumValidationDecisionsPerScope: 60,
  maximumLockedDecisionsPerScope: 2_000,
  maximumDurableDecisionsGlobal: 20_000,
  method: 'required_frozen_keys_plus_day_round_robin_sha256_reservoir_v1'
} as const);

export const ENTRY_QUALITY_ARM_IDS = [
  'market_now',
  'wait_one_closed_M1',
  'directional_confirm_next_open',
  'pullback_structure_within_3'
] as const;
const ENTRY_QUALITY_ALTERNATIVE_ARM_IDS = [
  'wait_one_closed_M1',
  'directional_confirm_next_open',
  'pullback_structure_within_3'
] as const;

export type EntryQualityArmId = typeof ENTRY_QUALITY_ARM_IDS[number];
export type EntryQualitySession =
  | 'asia'
  | 'london'
  | 'london_new_york_overlap'
  | 'new_york'
  | 'off_session';

type Direction = 'buy' | 'sell';
type ConfidenceInterval = { lower: number; upper: number; method: typeof ENTRY_QUALITY_SHADOW_POLICY.confidenceIntervalMethod };

type NormalizedExperience = {
  experienceId: string;
  signalId: string;
  decisionKey: string;
  symbol: string;
  direction: Direction;
  decisionTimestamp: string;
  stateTimestamp: string;
  decisionDay: string;
  session: EntryQualitySession;
  featureVectorHash: string;
};

type VariantObservation = {
  id: string;
  status: 'evaluated' | 'no_trigger' | 'ambiguous' | 'insufficient_path' | 'excluded';
  triggered: boolean;
  filled: boolean;
  rMultipleNet: number | null;
  triggerAt: string | null;
  fillAt: string | null;
  pricingStatus: 'original_fill_priced' | 'fill_specific_priced' | 'research_unpriced';
  fillSpecificCost: NormalizedFillSpecificCost | null;
  controlPathEvidence: NormalizedControlPathEvidence | null;
  offlineDiagnosticNetR: number | null;
};

type NormalizedFillSpecificCost = {
  contractVersion: 'entry-replay-fill-specific-cost-v1';
  evidenceClass: 'materialized_at_decision' | 'retrospective_immutable';
  costModelVersion: string;
  observedAt: string;
  quoteEventAt: string;
  quoteAvailableAt: string;
  quoteProcessingAt: string;
  symbol: string;
  brokerSymbol: string;
  spreadPrice: number;
  unchangedOriginalRiskDistancePrice: number;
  slippageEstimatePrice: number;
  estimatedFrictionPrice: number;
  transactionCostR: number;
  sourceChecksum: string;
  normalizedEvidenceChecksum: string;
};

type NormalizedControlPathEvidence = {
  contractVersion: 'entry-replay-hybrid-control-path-v1';
  openedAt: string;
  horizonAt: string;
  lastAvailableAt: string;
  lastProcessingAt: string;
  symbol: string;
  brokerSymbol: string;
  sourceChecksum: string;
  normalizedEvidenceChecksum: string;
};

type NormalizedTickReplayEvidence = {
  contractVersion: 'bounded-indexed-replay-tick-ranges-v1';
  symbol: string;
  brokerSymbol: string;
  requiredIntervals: number;
  suppliedTicks: number;
  normalizedEvidenceChecksum: string;
};

type NormalizedCostGeometry = {
  contractVersion: 'entry-quality-stop-spread-geometry-evidence-v1';
  sourceContractVersion: 'market-structure-geometry-v2';
  sourceVersion: string;
  availableAt: string;
  entryPrice: number;
  stopLoss: number;
  riskDistancePrice: number;
  spreadPrice: number;
  stopToSpreadRatio: number;
  normalizedEvidenceChecksum: string;
};

type NormalizedReplay = {
  experienceId: string;
  signalId: string;
  symbol: string;
  direction: Direction;
  decisionTimestamp: string;
  stateTimestamp: string;
  openedAt: string;
  arms: Record<EntryQualityArmId, VariantObservation | null>;
  transactionCostR: number | null;
  stopToSpreadRatio: number | null;
  costGeometry: NormalizedCostGeometry | null;
  tickReplayEvidence: NormalizedTickReplayEvidence;
  derivationNotes: string[];
};

type ExactEvidence = {
  contractVersion: 'impulse-precursor-decision-evidence-v1'
    | 'candlestick-vision-decision-evidence-v1';
  decisionKey: string;
  symbol: string;
  direction: Direction;
  decisionTimestamp: string;
  stateTimestamp: string;
  availableAt: string;
  featureVectorHash: string;
  sourceRole: 'stage_a_prequential_shadow' | 'candlestick_vision_prequential_shadow';
  modelVersion: string;
  modelChecksum: string;
  sourceEvidenceChecksum: string;
  evidenceChecksum: string;
  values: Record<string, number>;
};

export type VisionSharpTelemetry = {
  symbol: string;
  rows: number;
  independentDays: number;
  periodStart: string;
  periodEnd: string;
  continuationRate: number;
  reversalRate: number;
  trapRate: number;
  stalledRate: number;
  contextChecksum: string;
  status: 'association_only_not_decision_paired';
  pointInTimeSafe: true;
  usedInRanking: false;
  executionAuthority: false;
};

export type EntryQualityArmAnalysis = {
  armId: EntryQualityArmId;
  observations: number;
  netEvaluated: number;
  independentDays: number;
  coverage: number;
  meanR: number | null;
  winRate: number | null;
  profitFactor: number | null;
  meanRConfidenceInterval95: ConfidenceInterval | null;
  pairedWithMarketNow: number;
  pairedDeltaMeanR: number | null;
  pairedDeltaConfidenceInterval95: ConfidenceInterval | null;
  evidenceSemantics: {
    status: 'exact_arm_contract' | 'sweep_reclaim_proxy_within_3' | 'mixed_exact_and_proxy' | 'unavailable';
    canonicalObservations: number;
    legacyProxyObservations: number;
    structuralPullbackClaimed: false;
  };
  pricingSemantics: {
    originalFillPriced: number;
    fillSpecificPriced: number;
    researchUnpriced: number;
    copiedOriginalCostAcceptedForDelayedArm: false;
  };
  lockedGate: {
    evaluationPartition: 'selection' | 'locked_holdout';
    minimumEvaluatedSamples: number;
    minimumIndependentDays: number;
    evaluatedSamples: number;
    independentDays: number;
    coverage: number;
    profitFactor: number | null;
    meanRLower95: number | null;
    pairedDeltaLower95: number | null;
    passed: boolean;
    blockers: string[];
  };
};

export type EntryQualityScopeAnalysis = {
  scopeKey: string;
  symbol: string;
  session: EntryQualitySession;
  decisions: number;
  independentDays: number;
  directionCounts: Record<Direction, number>;
  directionImmutable: true;
  replayMatchedDecisions: number;
  temporalSplit: {
    method: 'strict_chronological_decision_day_60_20_20_v1';
    manifestStatus: 'frozen' | 'awaiting_minimum_freeze_evidence';
    boundaryHash: string | null;
    discovery: { decisions: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    validation: { decisions: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    lockedHoldout: { decisions: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    dayOverlap: false;
    lockedHoldoutUsedForSelection: false;
  };
  selection: {
    status: 'awaiting_one_time_eligible_selection' | 'immutable_selection_frozen';
    selectedArmId: Exclude<EntryQualityArmId, 'market_now'> | null;
    eligibleArmIds: Array<Exclude<EntryQualityArmId, 'market_now'>>;
    sourcePartitions: 'discovery_plus_validation_only';
    lockedHoldoutUntouched: true;
    blockersByArm: Record<Exclude<EntryQualityArmId, 'market_now'>, string[]>;
  };
  costGeometry: {
    partition: 'locked_holdout';
    costSamples: number;
    stopToSpreadSamples: number;
    coverage: number;
    meanTransactionCostR: number | null;
    medianTransactionCostR: number | null;
    medianStopToSpreadRatio: number | null;
    gatePassed: boolean;
    blockers: string[];
    usedInResearchRanking: true;
    executionAuthority: false;
  };
  exactEvidence: {
    stageA: { joined: number; coverage: number; meanImpulseProbability: number | null };
    vision: {
      joined: number;
      coverage: number;
      meanSharpProbability: number | null;
      meanTrapProbability: number | null;
    };
  };
  visionSharpTelemetry: VisionSharpTelemetry | null;
  offlineDiagnosticAnalyses: Record<EntryQualityArmId, {
    observations: number;
    meanNetR: number | null;
    profitFactor: number | null;
    hypothesisOnly: true;
    usedInSelection: false;
    usedInProspectiveGate: false;
    executionAuthority: false;
  }>;
  arms: Record<EntryQualityArmId, EntryQualityArmAnalysis>;
  researchRanking: Array<{
    rank: number;
    armId: EntryQualityArmId;
    meanR: number;
    profitFactor: number;
    coverage: number;
    evidenceOnly: true;
    executionAuthority: false;
  }>;
  status: 'locked_evidence_gate_passed' | 'accumulating_locked_evidence';
};

export type EntryQualityShadowSnapshot = {
  schemaVersion: typeof ENTRY_QUALITY_SHADOW_CONTRACT_VERSION;
  generatedAt: string;
  stage: 'research_shadow';
  stateVersion: 'unified-market-v7';
  featureCount: 242;
  sourceContracts: {
    experiences: 'canary-experience-feed-v2';
    entryReplay: 'canary-entry-timing-replay-v1';
    stageAExact: 'impulse-precursor-decision-evidence-v1';
    visionExact: 'candlestick-vision-decision-evidence-v1';
    visionAggregate: 'candlestick-vision-sharp-context-v1';
  };
  lockedPolicy: typeof ENTRY_QUALITY_SHADOW_POLICY;
  authority: {
    researchOnly: true;
    shadowOnly: true;
    executionAllowed: false;
    orderAuthority: false;
    riskAuthority: false;
    directionAuthority: false;
    promotionAuthority: false;
    automaticWeightMutation: false;
    demoTradeReductionAllowed: false;
  };
  invariant: {
    directionNeverFlipped: true;
    marketNowIsReplayControl: true;
    existingOrderBehaviorUnchanged: true;
    highFrequencyExperienceLaneUnchanged: true;
  };
  sources: {
    entryReplay: SourceDiagnostics & { matched: number; fetchLimit: number | null };
    stageAExact: SourceDiagnostics & { joined: number };
    visionExact: SourceDiagnostics & { joined: number };
    visionAggregate: {
      status: 'available_association_only' | 'unavailable' | 'invalid';
      supplied: number;
      accepted: number;
      usedInRanking: false;
      missingReason: string | null;
    };
  };
  acceptedDecisions: number;
  excludedExperiences: number;
  excludedReplays: number;
  exclusionReasonCounts: Record<string, number>;
  missingEvidence: string[];
  splitManifest: EntryQualitySplitManifest;
  scopes: EntryQualityScopeAnalysis[];
  qualifiedScopes: number;
  researchRanking: Array<{
    scopeKey: string;
    rank: number;
    armId: EntryQualityArmId;
    meanR: number;
    profitFactor: number;
    coverage: number;
    evidenceOnly: true;
    executionAuthority: false;
  }>;
};

export type EntryQualitySplitManifestScope = {
  scopeKey: string;
  symbol: string;
  session: EntryQualitySession;
  frozenAt: string;
  discoveryDecisionKeys: string[];
  validationDecisionKeys: string[];
  lockedStartDay: string;
  selectedArmId: Exclude<EntryQualityArmId, 'market_now'> | null;
  selectionFrozenAt: string | null;
  decisionsAtFreeze: number;
  independentDaysAtFreeze: number;
  boundaryHash: string;
  durableEvidenceContractVersion: 'entry-quality-durable-normalized-evidence-v1';
  durableEvidenceHash: string;
  durableObservations: DurableDecisionObservation[];
  durableRetention: {
    contractVersion: typeof ENTRY_QUALITY_DURABLE_RETENTION_POLICY.contractVersion;
    method: typeof ENTRY_QUALITY_DURABLE_RETENTION_POLICY.method;
    maximumLockedDecisions: number;
    retainedFrozenSelection: number;
    retainedLocked: number;
    droppedLocked: number;
    droppedLockedSemantics: 'current_materialization_candidate_excess_not_cumulative';
  };
};

export type EntryQualitySplitManifest = {
  contractVersion: 'entry-quality-longitudinal-split-manifest-v2';
  generatedAt: string;
  manifestId: string;
  evidenceSnapshotHash: string;
  evidenceRevision: number;
  method: 'frozen_keys_plus_durable_normalized_evidence_v2';
  durableRetention: {
    contractVersion: 'entry-quality-global-durable-retention-v1';
    maximumDecisions: number;
    retainedDecisions: number;
    maximumSerializedBytes: number;
    maximumLockedDecisionsPerScope: number;
  };
  scopes: EntryQualitySplitManifestScope[];
  researchOnly: true;
  executionAuthority: false;
  automaticMutationAuthority: false;
};

type SourceDiagnostics = {
  status: 'available' | 'unavailable' | 'invalid' | 'available_no_exact_matches';
  supplied: number;
  accepted: number;
  coverage: number;
  missingReason: string | null;
};

export type BuildEntryQualityShadowOptions = {
  generatedAt?: string;
  replayFeedAvailable?: boolean;
  entryReplayFetchLimit?: number | null;
  stageAExactEvidence?: unknown[];
  stageAFeedAvailable?: boolean;
  stageAFeedMissingReason?: string | null;
  visionExactEvidence?: unknown[];
  visionExactFeedAvailable?: boolean;
  visionExactFeedMissingReason?: string | null;
  visionAggregateTelemetry?: unknown[];
  visionAggregateFeedStatus?: 'available' | 'unavailable' | 'invalid';
  splitManifest?: EntryQualitySplitManifest | null;
};

const PROJECT_ROOT = path.resolve(__dirname, '../../..');
const STATE_VERSION = 'unified-market-v7';
const FEATURE_COUNT = 242;
const MINUTE_MS = 60_000;
const REPLAY_PATH_CONTRACT = 'fixed_original_risk_and_reward_distances_first_passage_v1';

const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);
const rounded = (value: number, digits = 6): number => Number(value.toFixed(digits));
const rate = (numerator: number, denominator: number): number =>
  denominator > 0 ? rounded(numerator / denominator) : 0;
const timestamp = (value: unknown): number => {
  const parsed = Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};
const iso = (value: number): string => new Date(value).toISOString();

function increment(counts: Record<string, number>, reason: string, amount = 1): void {
  counts[reason] = (counts[reason] ?? 0) + amount;
}

function sessionFromFeatures(names: string[], values: number[]): EntryQualitySession | null {
  const indices = new Map(names.map((name, index) => [name, index]));
  const required = ['session_asia', 'session_london', 'session_new_york', 'session_overlap'];
  if (required.some((name) => indices.get(name) === undefined)) return null;
  const flags = Object.fromEntries(required.map((name) => {
    const value = values[indices.get(name)!];
    return [name, finite(value) && value >= .5];
  })) as Record<string, boolean>;
  if (flags.session_overlap) return 'london_new_york_overlap';
  const active = [
    ['asia', flags.session_asia],
    ['london', flags.session_london],
    ['new_york', flags.session_new_york]
  ].filter(([, enabled]) => enabled) as Array<[EntryQualitySession, boolean]>;
  if (active.length > 1) return null;
  return active[0]?.[0] ?? 'off_session';
}

function normalizeExperience(value: unknown): { row: NormalizedExperience | null; reason: string | null } {
  const item = record(value);
  const featureNames = Array.isArray(item.featureNames)
    ? item.featureNames.filter((name): name is string => typeof name === 'string')
    : [];
  const features = Array.isArray(item.features)
    ? item.features.filter((number): number is number => finite(number))
    : [];
  const symbol = typeof item.symbol === 'string' ? item.symbol.trim().toUpperCase() : '';
  const trainingSymbol = typeof item.trainingSymbol === 'string'
    ? item.trainingSymbol.trim().toUpperCase()
    : '';
  const direction: Direction | null = item.direction === 'buy' || item.direction === 'sell'
    ? item.direction
    : null;
  const decisionAt = timestamp(item.decisionTimestamp);
  const stateAt = timestamp(item.stateTimestamp);
  const closedAt = timestamp(item.closedAt);
  if (
    typeof item.experienceId !== 'string' || !item.experienceId.trim()
    || typeof item.signalId !== 'string' || !item.signalId.trim()
    || typeof item.decisionKey !== 'string' || !item.decisionKey.trim()
    || !symbol || trainingSymbol !== symbol || !direction
  ) return { row: null, reason: 'EXPERIENCE_IDENTITY_OR_SCOPE_INVALID' };
  if (
    item.stateVersion !== STATE_VERSION
    || item.featureCount !== FEATURE_COUNT
    || item.trainingScopeContract !== 'single-symbol-supervised-v1'
    || featureNames.length !== FEATURE_COUNT
    || features.length !== FEATURE_COUNT
    || new Set(featureNames).size !== FEATURE_COUNT
  ) return { row: null, reason: 'EXPERIENCE_V7_242_STATE_INVALID' };
  if (
    !Number.isFinite(decisionAt) || !Number.isFinite(stateAt)
    || stateAt > decisionAt || decisionAt - stateAt > 5 * MINUTE_MS
    || !Number.isFinite(closedAt) || closedAt < decisionAt
  ) return { row: null, reason: 'EXPERIENCE_CAUSAL_CLOCK_INVALID' };
  const expectedHash = createHash('sha256')
    .update(JSON.stringify([featureNames, features]))
    .digest('hex');
  if (
    item.featureVectorHash !== expectedHash
    || !/^[a-f0-9]{64}$/.test(String(item.sourceModelVersionsHash ?? ''))
    || typeof item.coordinatorBundleId !== 'string'
    || !item.coordinatorBundleId.trim()
  ) return { row: null, reason: 'EXPERIENCE_LINEAGE_INVALID' };
  if (
    item.executedAction !== undefined
    && item.executedAction !== null
    && item.executedAction !== (direction === 'buy' ? 1 : -1)
  ) return { row: null, reason: 'EXPERIENCE_DIRECTION_ACTION_MISMATCH' };
  const session = sessionFromFeatures(featureNames, features);
  if (!session) return { row: null, reason: 'EXPERIENCE_SESSION_STATE_INVALID' };
  return {
    row: {
      experienceId: item.experienceId.trim(),
      signalId: item.signalId.trim(),
      decisionKey: item.decisionKey.trim(),
      symbol,
      direction,
      decisionTimestamp: iso(decisionAt),
      stateTimestamp: iso(stateAt),
      decisionDay: iso(decisionAt).slice(0, 10),
      session,
      featureVectorHash: expectedHash
    },
    reason: null
  };
}

const VARIANT_STATUSES = new Set([
  'evaluated', 'no_trigger', 'ambiguous', 'insufficient_path', 'excluded'
]);

function normalizedAuditChecksum(value: Record<string, unknown>): string {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

function normalizedFillSpecificCost(
  value: unknown,
  fillAt: string | null
): NormalizedFillSpecificCost | null {
  const item = record(value);
  const observedAt = timestamp(item.observedAt);
  const quoteEventAt = timestamp(item.quoteEventAt);
  const quoteAvailableAt = timestamp(item.quoteAvailableAt);
  const quoteProcessingAt = timestamp(item.quoteProcessingAt);
  const materialized = item.status === 'priced'
    && item.pointInTimeSafe === true && item.materializedAtDecision === true
    && item.evidenceMode === 'materialized_at_synthetic_fill'
    && item.promotionEligible === true && item.onlinePrequential === true;
  const retrospective = item.status === 'retrospective_diagnostic_only'
    && item.pointInTimeSafe === false && item.materializedAtDecision === false
    && item.evidenceMode === 'retrospective_immutable_broker_event'
    && item.promotionEligible === false && item.onlinePrequential === false;
  if (
    !fillAt || item.contractVersion !== 'entry-replay-fill-specific-cost-v1'
    || (!materialized && !retrospective) || item.eventTimeCausal !== true
    || item.usedAsDecisionTimeFeature !== false || item.originalEntryCostReused !== false
    || item.researchOnly !== true || item.executionAuthority !== false
    || observedAt !== timestamp(fillAt)
    || ![quoteEventAt, quoteAvailableAt, quoteProcessingAt].every(Number.isFinite)
    || quoteEventAt > quoteAvailableAt || quoteAvailableAt > quoteProcessingAt
    || (materialized && quoteProcessingAt > observedAt)
    || quoteEventAt > observedAt || observedAt - quoteEventAt > 2_000
    || item.costModelVersion
      !== 'quote-spread-plus-max-quarter-spread-or-three-percent-risk-v1'
    || typeof item.symbol !== 'string' || !item.symbol
    || typeof item.brokerSymbol !== 'string' || !item.brokerSymbol
    || !finite(item.spreadPrice) || item.spreadPrice <= 0
    || !finite(item.unchangedOriginalRiskDistancePrice)
    || item.unchangedOriginalRiskDistancePrice <= 0
    || !finite(item.slippageEstimatePrice) || item.slippageEstimatePrice < 0
    || !finite(item.estimatedFrictionPrice) || item.estimatedFrictionPrice <= 0
    || !finite(item.transactionCostR) || item.transactionCostR < 0
    || Math.abs(item.slippageEstimatePrice - Math.max(
      .25 * item.spreadPrice,
      .03 * item.unchangedOriginalRiskDistancePrice
    )) > 1e-5
    || Math.abs(item.estimatedFrictionPrice
      - item.spreadPrice - item.slippageEstimatePrice) > 1e-5
    || Math.abs(
      item.transactionCostR
        - item.estimatedFrictionPrice / item.unchangedOriginalRiskDistancePrice
    ) > 1e-5
    || !/^[a-f0-9]{64}$/.test(String(item.sourceChecksum ?? ''))
  ) return null;
  const core: Omit<NormalizedFillSpecificCost, 'normalizedEvidenceChecksum'> = {
    contractVersion: 'entry-replay-fill-specific-cost-v1',
    evidenceClass: materialized ? 'materialized_at_decision' : 'retrospective_immutable',
    costModelVersion: item.costModelVersion,
    observedAt: iso(observedAt),
    quoteEventAt: iso(quoteEventAt),
    quoteAvailableAt: iso(quoteAvailableAt),
    quoteProcessingAt: iso(quoteProcessingAt),
    symbol: String(item.symbol).toUpperCase(),
    brokerSymbol: String(item.brokerSymbol),
    spreadPrice: item.spreadPrice,
    unchangedOriginalRiskDistancePrice: item.unchangedOriginalRiskDistancePrice,
    slippageEstimatePrice: item.slippageEstimatePrice,
    estimatedFrictionPrice: item.estimatedFrictionPrice,
    transactionCostR: item.transactionCostR,
    sourceChecksum: String(item.sourceChecksum)
  };
  return { ...core, normalizedEvidenceChecksum: normalizedAuditChecksum(core) };
}

function normalizedControlPathEvidence(value: unknown): NormalizedControlPathEvidence | null {
  const item = record(value);
  const openedAt = timestamp(item.openedAt);
  const horizonAt = timestamp(item.horizonAt);
  const lastAvailableAt = timestamp(item.lastAvailableAt);
  const lastProcessingAt = timestamp(item.lastProcessingAt);
  if (
    item.contractVersion !== 'entry-replay-hybrid-control-path-v1'
    || item.status !== 'exact_materialized' || item.pointInTimeSafe !== true
    || item.materializedAtDecision !== false || item.materializedByEvaluationHorizon !== true
    || item.promotionEligible !== true || item.onlinePrequential !== true
    || item.eventTimeCausal !== true || item.evidenceMode !== 'materialized_by_control_horizon'
    || item.usedAsDecisionTimeFeature !== false || item.coverageComplete !== true
    || item.pathStartsStrictlyAtOriginalFill !== true || item.preFillTicksUsed !== false
    || item.closedBarAmbiguityPolicy !== 'fail_closed_non_rankable'
    || item.ambiguousBarsFailedClosed !== 0
    || item.terminalPriceSource !== 'terminal_partial_exact_broker_tick'
    || item.researchOnly !== true || item.executionAuthority !== false
    || !Number.isFinite(openedAt) || !Number.isFinite(horizonAt)
    || horizonAt <= openedAt || item.horizonDurationMs !== horizonAt - openedAt
    || !Number.isFinite(lastAvailableAt) || lastAvailableAt > horizonAt
    || !Number.isFinite(lastProcessingAt) || lastProcessingAt > horizonAt
    || typeof item.symbol !== 'string' || !item.symbol
    || typeof item.brokerSymbol !== 'string' || !item.brokerSymbol
    || !/^[a-f0-9]{64}$/.test(String(item.sourceChecksum ?? ''))
  ) return null;
  const core: Omit<NormalizedControlPathEvidence, 'normalizedEvidenceChecksum'> = {
    contractVersion: 'entry-replay-hybrid-control-path-v1',
    openedAt: iso(openedAt), horizonAt: iso(horizonAt),
    lastAvailableAt: iso(lastAvailableAt), lastProcessingAt: iso(lastProcessingAt),
    symbol: String(item.symbol).toUpperCase(),
    brokerSymbol: String(item.brokerSymbol),
    sourceChecksum: String(item.sourceChecksum)
  };
  return { ...core, normalizedEvidenceChecksum: normalizedAuditChecksum(core) };
}

function normalizedTickReplayEvidence(value: unknown): NormalizedTickReplayEvidence | null {
  const item = record(value);
  const requiredIntervals = finite(item.requiredIntervals) ? item.requiredIntervals : -1;
  const suppliedTicks = finite(item.suppliedTicks) ? item.suppliedTicks : -1;
  if (
    item.contractVersion !== 'bounded-indexed-replay-tick-ranges-v1'
    || item.researchOnly !== true || item.executionAuthority !== false
    || item.retrospectiveSourceEventsAreDecisionFeatures !== false
    || typeof item.symbol !== 'string' || !item.symbol.trim()
    || typeof item.brokerSymbol !== 'string' || !item.brokerSymbol.trim()
    || !Number.isInteger(requiredIntervals) || requiredIntervals < 0
    || !Number.isInteger(suppliedTicks) || suppliedTicks < 0
  ) return null;
  const core: Omit<NormalizedTickReplayEvidence, 'normalizedEvidenceChecksum'> = {
    contractVersion: 'bounded-indexed-replay-tick-ranges-v1',
    symbol: item.symbol.trim().toUpperCase(),
    brokerSymbol: item.brokerSymbol.trim(),
    requiredIntervals,
    suppliedTicks
  };
  return { ...core, normalizedEvidenceChecksum: normalizedAuditChecksum(core) };
}

function normalizeVariant(value: unknown): VariantObservation | null {
  const item = record(value);
  const id = typeof item.id === 'string' ? item.id : '';
  const status = typeof item.status === 'string' && VARIANT_STATUSES.has(item.status)
    ? item.status as VariantObservation['status']
    : null;
  if (!id || !status || typeof item.triggered !== 'boolean' || typeof item.filled !== 'boolean') return null;
  if (item.pathContract !== REPLAY_PATH_CONTRACT) return null;
  const triggerAt = item.triggerAt === null || item.triggerAt === undefined
    ? null
    : Number.isFinite(timestamp(item.triggerAt)) ? iso(timestamp(item.triggerAt)) : null;
  const fillAt = item.fillAt === null || item.fillAt === undefined
    ? null
    : Number.isFinite(timestamp(item.fillAt)) ? iso(timestamp(item.fillAt)) : null;
  if ((item.triggerAt !== null && item.triggerAt !== undefined && !triggerAt)
    || (item.fillAt !== null && item.fillAt !== undefined && !fillAt)) return null;
  const net = finite(item.rMultipleNet) ? item.rMultipleNet : null;
  if (
    status === 'evaluated'
    && (
      !item.triggered || !item.filled || !triggerAt || !fillAt
      || (item.costStatus !== 'known_bounded_entry_factor' && item.costStatus !== 'unavailable')
      || (item.costStatus === 'known_bounded_entry_factor' && net === null)
      || (item.costStatus === 'unavailable' && item.rMultipleNet !== null)
    )
  ) return null;
  if (status !== 'evaluated' && item.rMultipleNet !== null) return null;
  if (triggerAt && fillAt && timestamp(fillAt) < timestamp(triggerAt)) return null;
  const originalFillArm = id === 'immediate' || id === 'market_now';
  const normalizedFillCost = normalizedFillSpecificCost(item.fillSpecificCost, fillAt);
  const fillSpecificPriced = !originalFillArm
    && status === 'evaluated'
    && normalizedFillCost?.evidenceClass === 'materialized_at_decision'
    && finite(item.costR)
    && item.costR === normalizedFillCost.transactionCostR;
  const pricingStatus: VariantObservation['pricingStatus'] = originalFillArm
    && status === 'evaluated' && net !== null
    ? 'original_fill_priced'
    : fillSpecificPriced ? 'fill_specific_priced' : 'research_unpriced';
  return {
    id, status, triggered: item.triggered, filled: item.filled,
    // A delayed counterfactual cannot borrow the original fill's spread/cost.
    // It remains visible as unpriced research telemetry but cannot rank until
    // the exact fill-specific cost contract is supplied.
    rMultipleNet: pricingStatus === 'research_unpriced' ? null : net,
    triggerAt,
    fillAt,
    pricingStatus,
    fillSpecificCost: normalizedFillCost,
    controlPathEvidence: originalFillArm
      ? normalizedControlPathEvidence(item.controlPathEvidence)
      : null,
    offlineDiagnosticNetR: normalizedFillCost?.evidenceClass === 'retrospective_immutable'
      && status === 'evaluated' && finite(item.rMultipleGross)
      ? rounded(item.rMultipleGross - normalizedFillCost.transactionCostR)
      : null
  };
}

const ARM_ALIASES: Record<EntryQualityArmId, readonly string[]> = {
  market_now: ['market_now', 'immediate'],
  wait_one_closed_M1: ['wait_one_closed_M1', 'wait_one_closed_bar'],
  directional_confirm_next_open: [
    'directional_confirm_next_open',
    'directional_confirmation_then_next_open'
  ],
  pullback_structure_within_3: [
    'pullback_structure_within_3',
    'adverse_sweep_reclaim_then_next_open'
  ]
};

function normalizeReplay(value: unknown): { row: NormalizedReplay | null; reason: string | null } {
  const item = record(value);
  const symbol = typeof item.symbol === 'string' ? item.symbol.trim().toUpperCase() : '';
  const trainingSymbol = typeof item.trainingSymbol === 'string'
    ? item.trainingSymbol.trim().toUpperCase()
    : '';
  const direction: Direction | null = item.direction === 'buy' || item.direction === 'sell'
    ? item.direction
    : null;
  const tickReplayEvidence = normalizedTickReplayEvidence(item.tickReplayEvidence);
  const openedAt = timestamp(item.openedAt);
  const decisionAt = timestamp(item.decisionTimestamp);
  const stateAt = timestamp(item.stateTimestamp);
  const replayRiskDistance = finite(item.riskDistance) && item.riskDistance > 0
    ? item.riskDistance
    : null;
  const transactionCostR = item.costStatus === 'known_bounded_entry_factor'
    && finite(item.transactionCostR) && item.transactionCostR >= 0 && item.transactionCostR <= 10
    ? item.transactionCostR
    : null;
  const geometry = record(item.marketStructureGeometryV2);
  let stopToSpreadRatio: number | null = null;
  let costGeometry: NormalizedCostGeometry | null = null;
  if (Object.keys(geometry).length > 0) {
    const diagnostics = record(geometry.diagnostics);
    const executable = record(geometry.currentExecutableGeometry);
    const observationBoundary = record(geometry.observationBoundary);
    const entry = finite(executable.entryPrice) ? executable.entryPrice : null;
    const stop = finite(executable.stopLoss) ? executable.stopLoss : null;
    const spread = finite(diagnostics.spreadPrice) && diagnostics.spreadPrice > 0
      ? diagnostics.spreadPrice
      : null;
    if (
      geometry.contractVersion !== 'market-structure-geometry-v2'
      || geometry.symbol !== symbol || geometry.trainingSymbol !== symbol
      || geometry.direction !== direction || geometry.researchOnly !== true
      || geometry.executionAuthority !== false || geometry.automaticOrderMutation !== false
      || executable.preservedUnchanged !== true
      || timestamp(geometry.decisionAt) !== openedAt
      || (finite(geometry.transactionCostR) ? geometry.transactionCostR : null) !== transactionCostR
    ) return { row: null, reason: 'REPLAY_COST_GEOMETRY_CONTRACT_INVALID' };
    if (geometry.snapshotStatus === 'evaluated') {
      const lastAvailableAt = timestamp(observationBoundary.lastAvailableAt);
      if (
        entry === null || stop === null || spread === null || Math.abs(entry - stop) <= 0
        || replayRiskDistance === null
        || Math.abs(Math.abs(entry - stop) - replayRiskDistance) > 1e-9
        || !Number.isFinite(lastAvailableAt) || lastAvailableAt > openedAt
        || observationBoundary.featureCandlesAfterDecision !== 0
      ) {
        return { row: null, reason: 'REPLAY_COST_GEOMETRY_VALUE_INVALID' };
      }
      stopToSpreadRatio = Math.abs(entry - stop) / spread;
      const core: Omit<NormalizedCostGeometry, 'normalizedEvidenceChecksum'> = {
        contractVersion: 'entry-quality-stop-spread-geometry-evidence-v1',
        sourceContractVersion: 'market-structure-geometry-v2',
        sourceVersion: typeof geometry.definitionVersion === 'string'
          ? geometry.definitionVersion
          : 'market-structure-geometry-v2',
        availableAt: iso(lastAvailableAt),
        entryPrice: entry,
        stopLoss: stop,
        riskDistancePrice: Math.abs(entry - stop),
        spreadPrice: spread,
        stopToSpreadRatio
      };
      costGeometry = {
        ...core,
        normalizedEvidenceChecksum: normalizedAuditChecksum(core)
      };
    }
  }
  if (
    item.contractVersion !== 'canary-entry-timing-replay-v1'
    || item.researchOnly !== true || item.executionAuthority !== false
    || item.promotionEligible !== false || item.maturity !== 'mature'
    || !Array.isArray(item.exclusionReasons) || item.exclusionReasons.length > 0
    || typeof item.experienceId !== 'string' || !item.experienceId.trim()
    || typeof item.signalId !== 'string' || !item.signalId.trim()
    || !symbol || trainingSymbol !== symbol || !direction
    || replayRiskDistance === null
    || !tickReplayEvidence || tickReplayEvidence.symbol !== symbol
    || !Number.isFinite(decisionAt) || !Number.isFinite(stateAt)
    || stateAt > decisionAt || !Number.isFinite(openedAt) || openedAt < decisionAt
    || !Array.isArray(item.variants)
  ) return { row: null, reason: 'REPLAY_CONTRACT_OR_SCOPE_INVALID' };
  const variants = item.variants.map(normalizeVariant);
  if (variants.some((variant) => variant === null)) {
    return { row: null, reason: 'REPLAY_VARIANT_INVALID' };
  }
  const parsed = variants as VariantObservation[];
  if (parsed.some((variant) => variant.fillSpecificCost && (
    variant.fillSpecificCost.symbol !== symbol
    || variant.fillSpecificCost.brokerSymbol !== tickReplayEvidence.brokerSymbol
    || Math.abs(
      variant.fillSpecificCost.unchangedOriginalRiskDistancePrice
        - replayRiskDistance
    ) > 1e-9
    || (costGeometry !== null && Math.abs(
      variant.fillSpecificCost.unchangedOriginalRiskDistancePrice
        - costGeometry.riskDistancePrice
    ) > 1e-9)
  ))) return { row: null, reason: 'REPLAY_FILL_COST_SCOPE_OR_RISK_INVALID' };
  if (parsed.some((variant) => variant.controlPathEvidence && (
    variant.controlPathEvidence.symbol !== symbol
    || variant.controlPathEvidence.brokerSymbol !== tickReplayEvidence.brokerSymbol
  ))) return { row: null, reason: 'REPLAY_CONTROL_PATH_BROKER_SCOPE_INVALID' };
  if (new Set(parsed.map((variant) => variant.id)).size !== parsed.length) {
    return { row: null, reason: 'REPLAY_VARIANT_ID_DUPLICATED' };
  }
  const recognized = new Set(Object.values(ARM_ALIASES).flat());
  if (parsed.some((variant) => !recognized.has(variant.id))) {
    return { row: null, reason: 'REPLAY_VARIANT_ID_UNKNOWN' };
  }
  const byId = new Map(parsed.map((variant) => [variant.id, variant]));
  const arms = {} as Record<EntryQualityArmId, VariantObservation | null>;
  const derivationNotes: string[] = [];
  for (const armId of ENTRY_QUALITY_ARM_IDS) {
    const matches = ARM_ALIASES[armId].flatMap((alias) => {
      const match = byId.get(alias);
      return match ? [match] : [];
    });
    if (matches.length > 1) {
      return { row: null, reason: `REPLAY_ALIAS_CONFLICT_${armId}` };
    }
    let selected = matches[0] ?? null;
    if (
      armId === 'pullback_structure_within_3'
      && selected?.id === 'adverse_sweep_reclaim_then_next_open'
      && selected.triggerAt
    ) {
      const firstClosedM1 = Math.ceil(openedAt / MINUTE_MS) * MINUTE_MS;
      const trigger = timestamp(selected.triggerAt);
      if (trigger < firstClosedM1 || trigger > firstClosedM1 + 2 * MINUTE_MS) {
        selected = {
          ...selected,
          status: 'no_trigger',
          triggered: false,
          filled: false,
          rMultipleNet: null,
          triggerAt: null,
          fillAt: null
        };
        derivationNotes.push('LEGACY_PULLBACK_TRIGGER_OUTSIDE_FIRST_THREE_CLOSED_M1_BARS');
      } else {
        derivationNotes.push('LEGACY_SWEEP_RECLAIM_BOUNDED_TO_FIRST_THREE_CLOSED_M1_BARS');
      }
    }
    arms[armId] = selected;
  }
  if (!arms.market_now) return { row: null, reason: 'REPLAY_MARKET_NOW_CONTROL_MISSING' };
  const marketNow = arms.market_now;
  const exactOriginalPath = marketNow.status === 'evaluated'
    && timestamp(marketNow.triggerAt) === openedAt
    && timestamp(marketNow.fillAt) === openedAt
    && marketNow.pricingStatus === 'original_fill_priced'
    && (
      // Minute-aligned fills are evaluated from the exact contiguous M1 path.
      openedAt % MINUTE_MS === 0
      // Intra-minute fills require the exact online hybrid tick/M1 sidecar.
      || (
        validNormalizedControlPath(marketNow.controlPathEvidence, iso(openedAt))
        && marketNow.controlPathEvidence!.symbol === symbol
      )
    );
  if (!exactOriginalPath) {
    arms.market_now = {
      ...marketNow,
      status: 'insufficient_path',
      rMultipleNet: null,
      pricingStatus: 'research_unpriced'
    };
    derivationNotes.push('MARKET_NOW_EXACT_ORIGINAL_ENTRY_PATH_UNAVAILABLE');
  }
  return {
    row: {
      experienceId: item.experienceId.trim(),
      signalId: item.signalId.trim(),
      symbol,
      direction,
      decisionTimestamp: iso(decisionAt),
      stateTimestamp: iso(stateAt),
      openedAt: iso(openedAt),
      arms,
      transactionCostR,
      stopToSpreadRatio,
      costGeometry,
      tickReplayEvidence,
      derivationNotes
    },
    reason: null
  };
}

function normalizeExactEvidence(
  value: unknown,
  kind: 'stageA' | 'vision'
): { row: ExactEvidence | null; reason: string | null } {
  const item = record(value);
  const expectedContract = kind === 'stageA'
    ? 'impulse-precursor-decision-evidence-v1'
    : 'candlestick-vision-decision-evidence-v1';
  const symbol = typeof item.symbol === 'string' ? item.symbol.trim().toUpperCase() : '';
  const direction: Direction | null = item.direction === 'buy' || item.direction === 'sell'
    ? item.direction
    : null;
  const decisionAt = timestamp(item.decisionTimestamp);
  const stateAt = timestamp(item.stateTimestamp);
  const availableAt = timestamp(item.availableAt);
  if (
    item.contractVersion !== expectedContract || item.pointInTimeSafe !== true
    || item.researchOnly !== true || item.executionAuthority !== false
    || item.stateVersion !== STATE_VERSION
    || typeof item.decisionKey !== 'string' || !item.decisionKey.trim()
    || !symbol || !direction || !Number.isFinite(decisionAt)
    || !Number.isFinite(stateAt) || stateAt > decisionAt
    || !Number.isFinite(availableAt) || availableAt > decisionAt || availableAt < stateAt
    || !/^[a-f0-9]{64}$/.test(String(item.featureVectorHash ?? ''))
    || item.sourceRole !== (kind === 'stageA'
      ? 'stage_a_prequential_shadow'
      : 'candlestick_vision_prequential_shadow')
    || typeof item.modelVersion !== 'string' || !item.modelVersion
    || !/^[a-f0-9]{64}$/.test(String(item.modelChecksum ?? ''))
    || !/^[a-f0-9]{64}$/.test(String(item.sourceEvidenceChecksum ?? ''))
    || item.evidenceChecksum !== checksumWithoutField(item, 'evidenceChecksum')
  ) return { row: null, reason: `${kind.toUpperCase()}_EXACT_CAUSAL_CONTRACT_INVALID` };
  const values: Record<string, number> = {};
  if (kind === 'stageA') {
    if (!finite(item.impulseProbability) || item.impulseProbability < 0 || item.impulseProbability > 1) {
      return { row: null, reason: 'STAGEA_EXACT_VALUE_INVALID' };
    }
    values.impulseProbability = item.impulseProbability;
  } else {
    if (
      !finite(item.sharpProbability) || item.sharpProbability < 0 || item.sharpProbability > 1
      || !finite(item.trapProbability) || item.trapProbability < 0 || item.trapProbability > 1
    ) return { row: null, reason: 'VISION_EXACT_VALUE_INVALID' };
    values.sharpProbability = item.sharpProbability;
    values.trapProbability = item.trapProbability;
  }
  const core: Omit<ExactEvidence, 'evidenceChecksum'> = {
    contractVersion: expectedContract,
    decisionKey: item.decisionKey.trim(), symbol, direction,
    decisionTimestamp: iso(decisionAt),
    stateTimestamp: iso(stateAt),
    availableAt: iso(availableAt),
    featureVectorHash: String(item.featureVectorHash),
    sourceRole: item.sourceRole as ExactEvidence['sourceRole'],
    modelVersion: item.modelVersion,
    modelChecksum: String(item.modelChecksum),
    sourceEvidenceChecksum: String(item.sourceEvidenceChecksum),
    values
  };
  return {
    row: {
      ...core,
      evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
    },
    reason: null
  };
}

export function extractVisionSharpTelemetry(value: unknown): VisionSharpTelemetry[] {
  const snapshot = record(value);
  if (
    snapshot.schemaVersion !== 'specialist-shadow-snapshot-v1'
    || snapshot.stage !== 'research_shadow'
    || snapshot.executionAllowed !== false
    || !Array.isArray(snapshot.outputs)
  ) return [];
  const output: VisionSharpTelemetry[] = [];
  for (const raw of snapshot.outputs) {
    const specialist = record(raw);
    const inputContract = record(specialist.inputContract);
    const trainingEvidence = record(specialist.trainingEvidence);
    const context = record(trainingEvidence.sharpMoveContext);
    const outcomes = record(context.outcomes);
    const associations = record(context.researchAssociations);
    const symbol = typeof specialist.symbol === 'string'
      ? specialist.symbol.trim().toUpperCase()
      : '';
    const rows = Number.isSafeInteger(context.rows) ? Number(context.rows) : 0;
    const continuation = Number.isSafeInteger(outcomes.continuation) ? Number(outcomes.continuation) : -1;
    const reversal = Number.isSafeInteger(outcomes.reversal) ? Number(outcomes.reversal) : -1;
    const trap = Number.isSafeInteger(outcomes.trap) ? Number(outcomes.trap) : -1;
    const stalled = Number.isSafeInteger(outcomes.stalled) ? Number(outcomes.stalled) : -1;
    const periodStart = timestamp(context.periodStart);
    const periodEnd = timestamp(context.periodEnd);
    const independentDays = Number.isSafeInteger(associations.distinctDays)
      ? Number(associations.distinctDays)
      : 0;
    if (
      specialist.algorithm !== 'candlestick_vision'
      || specialist.researchOnly !== true || specialist.shadowOnly !== true
      || specialist.executionAllowed !== false || specialist.effectiveDecisionWeight !== 0
      || inputContract.pointInTimeSafe !== true
      || context.contractVersion !== 'candlestick-vision-sharp-context-v1'
      || context.definitionVersion !== 'causal-atr20-sharp-sequence-outcome-5m-v1'
      || !symbol || rows <= 0 || continuation < 0 || reversal < 0 || trap < 0 || stalled < 0
      || continuation + reversal + trap + stalled !== rows
      || !Number.isFinite(periodStart) || !Number.isFinite(periodEnd) || periodEnd < periodStart
      || !/^[a-f0-9]{64}$/.test(String(context.contextChecksum ?? ''))
      || associations.contractVersion !== 'candlestick-sharp-context-association-v1'
      || associations.observationalOnly !== true
      || associations.causalEffectClaimed !== false
      || associations.executionAuthority !== false
    ) continue;
    output.push({
      symbol, rows, independentDays,
      periodStart: iso(periodStart), periodEnd: iso(periodEnd),
      continuationRate: rate(continuation, rows),
      reversalRate: rate(reversal, rows),
      trapRate: rate(trap, rows),
      stalledRate: rate(stalled, rows),
      contextChecksum: String(context.contextChecksum),
      status: 'association_only_not_decision_paired',
      pointInTimeSafe: true,
      usedInRanking: false,
      executionAuthority: false
    });
  }
  const latest = new Map<string, VisionSharpTelemetry>();
  for (const telemetry of output) {
    const prior = latest.get(telemetry.symbol);
    if (!prior || timestamp(telemetry.periodEnd) > timestamp(prior.periodEnd)) {
      latest.set(telemetry.symbol, telemetry);
    }
  }
  return [...latest.values()].sort((left, right) => left.symbol.localeCompare(right.symbol));
}

function mean(values: number[]): number | null {
  return values.length ? rounded(values.reduce((sum, value) => sum + value, 0) / values.length) : null;
}

function median(values: number[]): number | null {
  if (!values.length) return null;
  const ordered = [...values].sort((left, right) => left - right);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? rounded(ordered[middle]!)
    : rounded((ordered[middle - 1]! + ordered[middle]!) / 2);
}

function profitFactor(values: number[]): number | null {
  const gains = values.filter((value) => value > 0).reduce((sum, value) => sum + value, 0);
  const losses = Math.abs(values.filter((value) => value < 0).reduce((sum, value) => sum + value, 0));
  return gains > 0 && losses > 0 ? rounded(gains / losses) : null;
}

function deterministicSeed(key: string): number {
  return Number.parseInt(createHash('sha256').update(key).digest('hex').slice(0, 8), 16) >>> 0;
}

function confidenceInterval(rows: Array<{ day: string; value: number }>, key: string): ConfidenceInterval | null {
  const days = [...new Set(rows.map((row) => row.day))].sort();
  if (!rows.length || !days.length) return null;
  const byDay = new Map(days.map((day) => [day, rows.filter((row) => row.day === day).map((row) => row.value)]));
  let state = deterministicSeed(key) || 0x9e3779b9;
  const random = (): number => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4_294_967_296;
  };
  const estimates: number[] = [];
  for (let iteration = 0; iteration < ENTRY_QUALITY_SHADOW_POLICY.bootstrapResamples; iteration += 1) {
    let total = 0;
    let count = 0;
    for (let index = 0; index < days.length; index += 1) {
      const sampled = byDay.get(days[Math.min(days.length - 1, Math.floor(random() * days.length))]!)!;
      total += sampled.reduce((sum, value) => sum + value, 0);
      count += sampled.length;
    }
    estimates.push(total / count);
  }
  estimates.sort((left, right) => left - right);
  const lower = estimates[Math.floor(.025 * (estimates.length - 1))]!;
  const upper = estimates[Math.ceil(.975 * (estimates.length - 1))]!;
  return {
    lower: rounded(lower), upper: rounded(upper),
    method: ENTRY_QUALITY_SHADOW_POLICY.confidenceIntervalMethod
  };
}

type DecisionObservation = {
  experience: NormalizedExperience;
  replay: NormalizedReplay | null;
  stageA: ExactEvidence | null;
  vision: ExactEvidence | null;
};

type DurableDecisionObservation = {
  experience: NormalizedExperience;
  replay: NormalizedReplay;
  stageA: ExactEvidence | null;
  vision: ExactEvidence | null;
};

const ENTRY_QUALITY_SESSIONS = new Set<EntryQualitySession>([
  'asia', 'london', 'london_new_york_overlap', 'new_york', 'off_session'
]);

type SplitBoundaryInput = Omit<
  EntryQualitySplitManifestScope,
  'boundaryHash' | 'selectedArmId' | 'selectionFrozenAt'
    | 'durableEvidenceContractVersion' | 'durableEvidenceHash' | 'durableObservations'
    | 'durableRetention'
>;

function splitBoundaryHash(input: SplitBoundaryInput): string {
  return createHash('sha256').update(JSON.stringify(input)).digest('hex');
}

function splitManifestId(scopes: EntryQualitySplitManifestScope[]): string {
  return createHash('sha256').update(JSON.stringify(scopes.map((scope) => ({
    scopeKey: scope.scopeKey,
    boundaryHash: scope.boundaryHash,
    selectedArmId: scope.selectedArmId,
    selectionFrozenAt: scope.selectionFrozenAt
  })).sort((left, right) => left.scopeKey.localeCompare(right.scopeKey)))).digest('hex');
}

function splitEvidenceSnapshotHash(scopes: EntryQualitySplitManifestScope[]): string {
  return createHash('sha256').update(JSON.stringify(scopes.map((scope) => ({
    scopeKey: scope.scopeKey,
    durableEvidenceHash: scope.durableEvidenceHash,
    retainedLocked: scope.durableRetention.retainedLocked
  })).sort((left, right) => left.scopeKey.localeCompare(right.scopeKey)))).digest('hex');
}

function durableEvidenceHash(rows: readonly DurableDecisionObservation[]): string {
  return createHash('sha256').update(JSON.stringify([...rows].sort((left, right) =>
    left.experience.decisionKey.localeCompare(right.experience.decisionKey)))).digest('hex');
}

function deterministicDayReservoir<T extends { experience: NormalizedExperience }>(
  rows: readonly T[],
  maximum: number
): T[] {
  const byDay = new Map<string, T[]>();
  for (const row of rows) {
    const values = byDay.get(row.experience.decisionDay) ?? [];
    values.push(row);
    byDay.set(row.experience.decisionDay, values);
  }
  const days = [...byDay.keys()].sort();
  for (const day of days) byDay.get(day)!.sort((left, right) =>
    createHash('sha256').update(left.experience.decisionKey).digest('hex')
      .localeCompare(createHash('sha256').update(right.experience.decisionKey).digest('hex')));
  const selected: T[] = [];
  for (let index = 0; selected.length < maximum; index += 1) {
    let added = false;
    for (const day of days) {
      const row = byDay.get(day)?.[index];
      if (!row) continue;
      selected.push(row);
      added = true;
      if (selected.length >= maximum) break;
    }
    if (!added) break;
  }
  return selected.sort((left, right) =>
    timestamp(left.experience.decisionTimestamp) - timestamp(right.experience.decisionTimestamp));
}

function boundedDurableObservations(
  scope: Pick<EntryQualitySplitManifestScope,
    'discoveryDecisionKeys' | 'validationDecisionKeys' | 'lockedStartDay'>,
  rows: readonly DurableDecisionObservation[],
  maximumLockedDecisions: number = ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumLockedDecisionsPerScope
): { rows: DurableDecisionObservation[]; retainedFrozenSelection: number; retainedLocked: number; droppedLocked: number } {
  const required = new Set([
    ...scope.discoveryDecisionKeys,
    ...scope.validationDecisionKeys
  ]);
  const frozen = rows.filter((row) => required.has(row.experience.decisionKey));
  const lockedCandidates = rows.filter((row) =>
    !required.has(row.experience.decisionKey)
    && row.experience.decisionDay >= scope.lockedStartDay);
  const locked = deterministicDayReservoir(
    lockedCandidates,
    maximumLockedDecisions
  );
  return {
    rows: [...frozen, ...locked].sort((left, right) =>
      timestamp(left.experience.decisionTimestamp) - timestamp(right.experience.decisionTimestamp)),
    retainedFrozenSelection: frozen.length,
    retainedLocked: locked.length,
    droppedLocked: Math.max(0, lockedCandidates.length - locked.length)
  };
}

function validNormalizedFillCost(
  value: NormalizedFillSpecificCost | null,
  fillAt: string | null
): boolean {
  if (!value || !fillAt || value.observedAt !== fillAt
    || value.contractVersion !== 'entry-replay-fill-specific-cost-v1'
    || !['materialized_at_decision', 'retrospective_immutable'].includes(value.evidenceClass)
    || !/^[a-f0-9]{64}$/.test(value.sourceChecksum)
    || value.costModelVersion
      !== 'quote-spread-plus-max-quarter-spread-or-three-percent-risk-v1'
    || value.transactionCostR < 0 || value.spreadPrice <= 0
    || value.unchangedOriginalRiskDistancePrice <= 0
    || Math.abs(value.slippageEstimatePrice - Math.max(
      .25 * value.spreadPrice,
      .03 * value.unchangedOriginalRiskDistancePrice
    )) > 1e-5
    || Math.abs(value.estimatedFrictionPrice
      - value.spreadPrice - value.slippageEstimatePrice) > 1e-5
    || Math.abs(value.transactionCostR
      - value.estimatedFrictionPrice / value.unchangedOriginalRiskDistancePrice) > 1e-5) return false;
  return value.normalizedEvidenceChecksum === checksumWithoutField(
    value as unknown as Record<string, unknown>,
    'normalizedEvidenceChecksum'
  );
}

function validNormalizedControlPath(
  value: NormalizedControlPathEvidence | null,
  openedAt: string
): boolean {
  if (!value || value.contractVersion !== 'entry-replay-hybrid-control-path-v1'
    || value.openedAt !== openedAt || timestamp(value.horizonAt) <= timestamp(openedAt)
    || timestamp(value.lastAvailableAt) > timestamp(value.horizonAt)
    || timestamp(value.lastProcessingAt) > timestamp(value.horizonAt)
    || !/^[a-f0-9]{64}$/.test(value.sourceChecksum)) return false;
  return value.normalizedEvidenceChecksum === checksumWithoutField(
    value as unknown as Record<string, unknown>,
    'normalizedEvidenceChecksum'
  );
}

function validNormalizedCostGeometry(value: NormalizedCostGeometry | null): boolean {
  if (!value || value.contractVersion !== 'entry-quality-stop-spread-geometry-evidence-v1'
    || value.sourceContractVersion !== 'market-structure-geometry-v2'
    || !Number.isFinite(timestamp(value.availableAt))
    || value.riskDistancePrice <= 0 || value.spreadPrice <= 0
    || Math.abs(value.riskDistancePrice - Math.abs(value.entryPrice - value.stopLoss)) > 1e-9
    || Math.abs(value.stopToSpreadRatio
      - value.riskDistancePrice / value.spreadPrice) > 1e-9) return false;
  return value.normalizedEvidenceChecksum === checksumWithoutField(
    value as unknown as Record<string, unknown>,
    'normalizedEvidenceChecksum'
  );
}

function validNormalizedTickReplayEvidence(
  value: NormalizedTickReplayEvidence | null | undefined
): value is NormalizedTickReplayEvidence {
  if (!value
    || value.contractVersion !== 'bounded-indexed-replay-tick-ranges-v1'
    || !value.symbol || value.symbol !== value.symbol.toUpperCase()
    || !value.brokerSymbol
    || !Number.isInteger(value.requiredIntervals) || value.requiredIntervals < 0
    || !Number.isInteger(value.suppliedTicks) || value.suppliedTicks < 0) return false;
  return value.normalizedEvidenceChecksum === checksumWithoutField(
    value as unknown as Record<string, unknown>,
    'normalizedEvidenceChecksum'
  );
}

function validDurableEvidence(
  rows: unknown,
  scope: Pick<EntryQualitySplitManifestScope, 'symbol' | 'session' | 'lockedStartDay'>
): DurableDecisionObservation[] | null {
  if (!Array.isArray(rows)) return null;
  const accepted: DurableDecisionObservation[] = [];
  for (const value of rows) {
    const item = record(value);
    const experience = record(item.experience) as unknown as NormalizedExperience;
    const replay = record(item.replay) as unknown as NormalizedReplay;
    if (
      typeof experience.decisionKey !== 'string' || !experience.decisionKey
      || typeof experience.experienceId !== 'string' || !experience.experienceId
      || typeof experience.signalId !== 'string' || !experience.signalId
      || experience.symbol !== scope.symbol || experience.session !== scope.session
      || (experience.direction !== 'buy' && experience.direction !== 'sell')
      || !Number.isFinite(timestamp(experience.decisionTimestamp))
      || !Number.isFinite(timestamp(experience.stateTimestamp))
      || timestamp(experience.stateTimestamp) > timestamp(experience.decisionTimestamp)
      || experience.decisionDay !== experience.decisionTimestamp.slice(0, 10)
      || !/^[a-f0-9]{64}$/.test(experience.featureVectorHash)
      || replay.experienceId !== experience.experienceId
      || replay.signalId !== experience.signalId || replay.symbol !== experience.symbol
      || replay.direction !== experience.direction
      || replay.decisionTimestamp !== experience.decisionTimestamp
      || replay.stateTimestamp !== experience.stateTimestamp
      || timestamp(replay.openedAt) < timestamp(experience.decisionTimestamp)
      || !Number.isFinite(timestamp(replay.openedAt))
      || !validNormalizedTickReplayEvidence(replay.tickReplayEvidence)
      || replay.tickReplayEvidence.symbol !== replay.symbol
      || !replay.arms || typeof replay.arms !== 'object'
      || !ENTRY_QUALITY_ARM_IDS.every((armId) => {
        const variant = replay.arms[armId];
        return variant === null || (
          typeof variant.id === 'string'
          && VARIANT_STATUSES.has(variant.status)
          && typeof variant.triggered === 'boolean'
          && typeof variant.filled === 'boolean'
          && (variant.rMultipleNet === null || finite(variant.rMultipleNet))
          && ['original_fill_priced', 'fill_specific_priced', 'research_unpriced']
            .includes(variant.pricingStatus)
          && (variant.pricingStatus === 'fill_specific_priced'
            ? variant.fillSpecificCost?.evidenceClass === 'materialized_at_decision'
              && validNormalizedFillCost(variant.fillSpecificCost, variant.fillAt)
              && variant.fillSpecificCost.brokerSymbol
                === replay.tickReplayEvidence.brokerSymbol
            : variant.fillSpecificCost === null
              || variant.fillSpecificCost.evidenceClass === 'retrospective_immutable'
                && validNormalizedFillCost(variant.fillSpecificCost, variant.fillAt)
                && variant.fillSpecificCost.brokerSymbol
                  === replay.tickReplayEvidence.brokerSymbol)
          && (variant.offlineDiagnosticNetR === null
            || finite(variant.offlineDiagnosticNetR)
              && variant.fillSpecificCost?.evidenceClass === 'retrospective_immutable'
              && variant.pricingStatus === 'research_unpriced')
          && (variant.pricingStatus !== 'original_fill_priced'
            || timestamp(replay.openedAt) % MINUTE_MS === 0
            || validNormalizedControlPath(variant.controlPathEvidence, replay.openedAt)
              && variant.controlPathEvidence!.brokerSymbol
                === replay.tickReplayEvidence.brokerSymbol)
        );
      })
      || (replay.stopToSpreadRatio === null
        ? replay.costGeometry !== null
        : !validNormalizedCostGeometry(replay.costGeometry)
          || Math.abs(replay.stopToSpreadRatio - replay.costGeometry!.stopToSpreadRatio) > 1e-9)
    ) return null;
    const stageA = item.stageA === null ? null : item.stageA as ExactEvidence;
    const vision = item.vision === null ? null : item.vision as ExactEvidence;
    for (const [kind, evidence] of [['stageA', stageA], ['vision', vision]] as const) {
      if (evidence && (
        evidence.contractVersion !== (kind === 'stageA'
          ? 'impulse-precursor-decision-evidence-v1'
          : 'candlestick-vision-decision-evidence-v1')
        || evidence.decisionKey !== experience.decisionKey
        || evidence.symbol !== experience.symbol || evidence.direction !== experience.direction
        || evidence.decisionTimestamp !== experience.decisionTimestamp
        || evidence.stateTimestamp !== experience.stateTimestamp
        || !Number.isFinite(timestamp(evidence.availableAt))
        || timestamp(evidence.availableAt) < timestamp(experience.stateTimestamp)
        || timestamp(evidence.availableAt) > timestamp(experience.decisionTimestamp)
        || evidence.featureVectorHash !== experience.featureVectorHash
        || evidence.sourceRole !== (kind === 'stageA'
          ? 'stage_a_prequential_shadow'
          : 'candlestick_vision_prequential_shadow')
        || typeof evidence.modelVersion !== 'string' || !evidence.modelVersion
        || !/^[a-f0-9]{64}$/.test(evidence.modelChecksum)
        || !/^[a-f0-9]{64}$/.test(evidence.sourceEvidenceChecksum)
        || evidence.evidenceChecksum !== checksumWithoutField(
          evidence as unknown as Record<string, unknown>,
          'evidenceChecksum'
        )
        || (kind === 'stageA'
          ? !finite(evidence.values?.impulseProbability)
            || evidence.values.impulseProbability < 0
            || evidence.values.impulseProbability > 1
          : !finite(evidence.values?.sharpProbability)
            || evidence.values.sharpProbability < 0
            || evidence.values.sharpProbability > 1
            || !finite(evidence.values?.trapProbability)
            || evidence.values.trapProbability < 0
            || evidence.values.trapProbability > 1)
      )) return null;
    }
    accepted.push({ experience, replay, stageA, vision });
  }
  if (new Set(accepted.map((row) => row.experience.decisionKey)).size !== accepted.length
    || new Set(accepted.map((row) => row.experience.experienceId)).size !== accepted.length) return null;
  return accepted.sort((left, right) =>
    timestamp(left.experience.decisionTimestamp) - timestamp(right.experience.decisionTimestamp));
}

function mergeVariant(
  prior: VariantObservation | null,
  current: VariantObservation | null
): VariantObservation | null | undefined {
  if (!prior) return current;
  if (!current) return prior;
  const stable = ['id', 'triggered', 'filled', 'triggerAt', 'fillAt'] as const;
  if (stable.some((key) => prior[key] !== current[key])) return undefined;
  const exactControlUpgrade = prior.status === 'insufficient_path'
    && prior.pricingStatus === 'research_unpriced'
    && prior.rMultipleNet === null
    && current.status === 'evaluated'
    && current.pricingStatus === 'original_fill_priced'
    && current.rMultipleNet !== null
    && validNormalizedControlPath(current.controlPathEvidence, current.fillAt ?? '');
  if (prior.status !== current.status && !exactControlUpgrade) return undefined;
  if (prior.rMultipleNet !== null && prior.rMultipleNet !== current.rMultipleNet) return undefined;
  if (prior.pricingStatus !== current.pricingStatus
    && !(prior.pricingStatus === 'research_unpriced'
      && current.pricingStatus === 'fill_specific_priced'
      && prior.rMultipleNet === null && current.rMultipleNet !== null
      && validNormalizedFillCost(current.fillSpecificCost, current.fillAt))) return undefined;
  return current.rMultipleNet !== null ? current : prior;
}

function mergeDurableObservation(
  prior: DurableDecisionObservation,
  current: DurableDecisionObservation
): DurableDecisionObservation | null {
  if (JSON.stringify(prior.experience) !== JSON.stringify(current.experience)) return null;
  const priorReplay = prior.replay;
  const currentReplay = current.replay;
  if (
    priorReplay.experienceId !== currentReplay.experienceId
    || priorReplay.signalId !== currentReplay.signalId
    || priorReplay.symbol !== currentReplay.symbol
    || priorReplay.direction !== currentReplay.direction
    || priorReplay.decisionTimestamp !== currentReplay.decisionTimestamp
    || priorReplay.stateTimestamp !== currentReplay.stateTimestamp
    || priorReplay.openedAt !== currentReplay.openedAt
  ) return null;
  const transactionCostR = priorReplay.transactionCostR ?? currentReplay.transactionCostR;
  const stopToSpreadRatio = priorReplay.stopToSpreadRatio ?? currentReplay.stopToSpreadRatio;
  if ((priorReplay.transactionCostR !== null && currentReplay.transactionCostR !== null
      && priorReplay.transactionCostR !== currentReplay.transactionCostR)
    || (priorReplay.stopToSpreadRatio !== null && currentReplay.stopToSpreadRatio !== null
      && priorReplay.stopToSpreadRatio !== currentReplay.stopToSpreadRatio)) return null;
  const costGeometry = priorReplay.costGeometry ?? currentReplay.costGeometry;
  if (priorReplay.costGeometry && currentReplay.costGeometry
    && JSON.stringify(priorReplay.costGeometry) !== JSON.stringify(currentReplay.costGeometry)) return null;
  if (prior.stageA && current.stageA && JSON.stringify(prior.stageA) !== JSON.stringify(current.stageA)) return null;
  if (prior.vision && current.vision && JSON.stringify(prior.vision) !== JSON.stringify(current.vision)) return null;
  const arms = {} as Record<EntryQualityArmId, VariantObservation | null>;
  for (const armId of ENTRY_QUALITY_ARM_IDS) {
    const merged = mergeVariant(priorReplay.arms[armId], currentReplay.arms[armId]);
    if (merged === undefined) return null;
    arms[armId] = merged;
  }
  return {
    experience: prior.experience,
    replay: {
      ...priorReplay,
      arms,
      transactionCostR,
      stopToSpreadRatio,
      costGeometry,
      derivationNotes: [...new Set([
        ...priorReplay.derivationNotes,
        ...currentReplay.derivationNotes
      ])]
    },
    stageA: prior.stageA ?? current.stageA,
    vision: prior.vision ?? current.vision
  };
}

function normalizedSplitManifest(value: EntryQualitySplitManifest | null | undefined): EntryQualitySplitManifest | null {
  if (!value
    || value.contractVersion !== 'entry-quality-longitudinal-split-manifest-v2'
    || value.method !== 'frozen_keys_plus_durable_normalized_evidence_v2'
    || value.researchOnly !== true || value.executionAuthority !== false
    || value.automaticMutationAuthority !== false
    || !/^[a-f0-9]{64}$/.test(value.evidenceSnapshotHash)
    || !Number.isSafeInteger(value.evidenceRevision) || value.evidenceRevision < 0
    || !Number.isFinite(timestamp(value.generatedAt))
    || !Array.isArray(value.scopes)
    || value.durableRetention?.contractVersion !== 'entry-quality-global-durable-retention-v1'
    || value.durableRetention.maximumDecisions
      !== ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal
    || value.durableRetention.maximumSerializedBytes !== 64 * 1024 * 1024
    || !Number.isSafeInteger(value.durableRetention.maximumLockedDecisionsPerScope)
    || value.durableRetention.maximumLockedDecisionsPerScope
      < ENTRY_QUALITY_SHADOW_POLICY.minimumLockedPairedTrades
    || value.durableRetention.maximumLockedDecisionsPerScope
      > ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumLockedDecisionsPerScope) return null;
  const scopes: EntryQualitySplitManifestScope[] = [];
  for (const scope of value.scopes) {
    if (
      !scope || typeof scope !== 'object'
      || typeof scope.scopeKey !== 'string' || !scope.scopeKey
      || typeof scope.symbol !== 'string' || !scope.symbol
      || !ENTRY_QUALITY_SESSIONS.has(scope.session)
      || scope.scopeKey !== `${scope.symbol}|${scope.session}`
      || !Number.isFinite(timestamp(scope.frozenAt))
      || !/^\d{4}-\d{2}-\d{2}$/.test(scope.lockedStartDay)
      || (scope.selectedArmId !== null
        && !ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.includes(scope.selectedArmId))
      || (scope.selectedArmId === null
        ? scope.selectionFrozenAt !== null
        : !Number.isFinite(timestamp(scope.selectionFrozenAt)))
      || !Number.isSafeInteger(scope.decisionsAtFreeze) || scope.decisionsAtFreeze < 1
      || !Number.isSafeInteger(scope.independentDaysAtFreeze) || scope.independentDaysAtFreeze < 1
      || !Array.isArray(scope.discoveryDecisionKeys)
      || !Array.isArray(scope.validationDecisionKeys)
      || !scope.discoveryDecisionKeys.every((key) => typeof key === 'string' && key.length > 0)
      || !scope.validationDecisionKeys.every((key) => typeof key === 'string' && key.length > 0)
      || scope.durableEvidenceContractVersion !== 'entry-quality-durable-normalized-evidence-v1'
      || !/^[a-f0-9]{64}$/.test(scope.durableEvidenceHash)
      || !scope.durableRetention
      || scope.durableRetention.contractVersion !== ENTRY_QUALITY_DURABLE_RETENTION_POLICY.contractVersion
      || scope.durableRetention.method !== ENTRY_QUALITY_DURABLE_RETENTION_POLICY.method
      || scope.durableRetention.maximumLockedDecisions
        > ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumLockedDecisionsPerScope
      || scope.durableRetention.maximumLockedDecisions
        < ENTRY_QUALITY_SHADOW_POLICY.minimumLockedPairedTrades
      || !Number.isSafeInteger(scope.durableRetention.retainedFrozenSelection)
      || !Number.isSafeInteger(scope.durableRetention.retainedLocked)
      || !Number.isSafeInteger(scope.durableRetention.droppedLocked)
      || scope.durableRetention.droppedLockedSemantics
        !== 'current_materialization_candidate_excess_not_cumulative'
    ) return null;
    const keys = [...scope.discoveryDecisionKeys, ...scope.validationDecisionKeys];
    if (new Set(keys).size !== keys.length) return null;
    const boundaryInput: SplitBoundaryInput = {
      scopeKey: scope.scopeKey,
      symbol: scope.symbol,
      session: scope.session,
      frozenAt: scope.frozenAt,
      discoveryDecisionKeys: scope.discoveryDecisionKeys,
      validationDecisionKeys: scope.validationDecisionKeys,
      lockedStartDay: scope.lockedStartDay,
      decisionsAtFreeze: scope.decisionsAtFreeze,
      independentDaysAtFreeze: scope.independentDaysAtFreeze
    };
    if (scope.boundaryHash !== splitBoundaryHash(boundaryInput)) return null;
    const durableObservations = validDurableEvidence(scope.durableObservations, scope);
    if (!durableObservations
      || durableEvidenceHash(durableObservations) !== scope.durableEvidenceHash
      || durableObservations.length
        > scope.discoveryDecisionKeys.length + scope.validationDecisionKeys.length
          + scope.durableRetention.maximumLockedDecisions
      || scope.durableRetention.retainedFrozenSelection
        !== scope.discoveryDecisionKeys.length + scope.validationDecisionKeys.length
      || scope.durableRetention.retainedLocked
        !== durableObservations.length - scope.durableRetention.retainedFrozenSelection
      || [...scope.discoveryDecisionKeys, ...scope.validationDecisionKeys].some((key) =>
        !durableObservations.some((row) => row.experience.decisionKey === key))) return null;
    scopes.push({
      ...boundaryInput,
      selectedArmId: scope.selectedArmId,
      selectionFrozenAt: scope.selectionFrozenAt,
      boundaryHash: scope.boundaryHash,
      durableEvidenceContractVersion: 'entry-quality-durable-normalized-evidence-v1',
      durableEvidenceHash: scope.durableEvidenceHash,
      durableObservations,
      durableRetention: scope.durableRetention
    });
  }
  const sorted = scopes.sort((left, right) => left.scopeKey.localeCompare(right.scopeKey));
  if (new Set(sorted.map((scope) => scope.scopeKey)).size !== sorted.length) return null;
  const retainedDecisions = sorted.reduce(
    (total, scope) => total + scope.durableObservations.length,
    0
  );
  if (retainedDecisions > ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal
    || value.durableRetention.retainedDecisions !== retainedDecisions) return null;
  if (value.manifestId !== splitManifestId(sorted)) return null;
  if (value.evidenceSnapshotHash !== splitEvidenceSnapshotHash(sorted)) return null;
  return { ...value, scopes: sorted };
}

function freezeSplitScope(
  scopeKey: string,
  rows: DecisionObservation[],
  split: ReturnType<typeof chronologicalDaySplit>,
  frozenAt: string,
  selectedArmId: Exclude<EntryQualityArmId, 'market_now'> | null,
  maximumLockedDecisions: number
): EntryQualitySplitManifestScope {
  const first = rows[0]!;
  const pairedRows = rows.filter(hasReplayPair);
  const discoveryPairs = split.discovery.filter(hasReplayPair);
  const validationPairs = split.validation.filter(hasReplayPair);
  let discoveryLimit = Math.min(
    discoveryPairs.length,
    ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDiscoveryDecisionsPerScope
  );
  let validationLimit = Math.min(
    validationPairs.length,
    ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumValidationDecisionsPerScope
  );
  let selectionDeficit = ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionPairedTrades
    - discoveryLimit - validationLimit;
  if (selectionDeficit > 0) {
    const extraDiscovery = Math.min(
      selectionDeficit,
      discoveryPairs.length - discoveryLimit
    );
    discoveryLimit += extraDiscovery;
    selectionDeficit -= extraDiscovery;
  }
  if (selectionDeficit > 0) {
    const extraValidation = Math.min(
      selectionDeficit,
      validationPairs.length - validationLimit
    );
    validationLimit += extraValidation;
    selectionDeficit -= extraValidation;
  }
  const boundedDiscovery = deterministicDayReservoir(discoveryPairs, discoveryLimit);
  const boundedValidation = deterministicDayReservoir(validationPairs, validationLimit);
  const retainedSelection = [...boundedDiscovery, ...boundedValidation];
  if (
    retainedSelection.length < ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionPairedTrades
    || new Set(retainedSelection.map((row) => row.experience.decisionDay)).size
      < ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionIndependentDays
  ) throw new Error('ENTRY_QUALITY_DURABLE_SELECTION_RETENTION_GATE_NOT_MET');
  const boundaryInput: SplitBoundaryInput = {
    scopeKey,
    symbol: first.experience.symbol,
    session: first.experience.session,
    frozenAt,
    discoveryDecisionKeys: boundedDiscovery.map((row) => row.experience.decisionKey).sort(),
    validationDecisionKeys: boundedValidation.map((row) => row.experience.decisionKey).sort(),
    lockedStartDay: split.lockedHoldout.map((row) => row.experience.decisionDay).sort()[0]!,
    decisionsAtFreeze: pairedRows.length,
    independentDaysAtFreeze: new Set(
      pairedRows.map((row) => row.experience.decisionDay)
    ).size
  };
  const allDurable = rows.flatMap((row): DurableDecisionObservation[] =>
    row.replay ? [{ ...row, replay: row.replay }] : []);
  const bounded = boundedDurableObservations(
    boundaryInput,
    allDurable,
    maximumLockedDecisions
  );
  const durableObservations = bounded.rows;
  return {
    ...boundaryInput,
    selectedArmId,
    selectionFrozenAt: selectedArmId ? frozenAt : null,
    boundaryHash: splitBoundaryHash(boundaryInput),
    durableEvidenceContractVersion: 'entry-quality-durable-normalized-evidence-v1',
    durableEvidenceHash: durableEvidenceHash(durableObservations),
    durableObservations,
    durableRetention: {
      contractVersion: ENTRY_QUALITY_DURABLE_RETENTION_POLICY.contractVersion,
      method: ENTRY_QUALITY_DURABLE_RETENTION_POLICY.method,
      maximumLockedDecisions,
      retainedFrozenSelection: bounded.retainedFrozenSelection,
      retainedLocked: bounded.retainedLocked,
      droppedLocked: bounded.droppedLocked,
      droppedLockedSemantics: 'current_materialization_candidate_excess_not_cumulative'
    }
  };
}

function applyFrozenSplit(
  rows: DecisionObservation[],
  manifest: EntryQualitySplitManifestScope
): ReturnType<typeof chronologicalDaySplit> & { excludedLatePreBoundary: number } {
  const discoveryKeys = new Set(manifest.discoveryDecisionKeys);
  const validationKeys = new Set(manifest.validationDecisionKeys);
  const eligibleRows = rows.filter(hasReplayControl);
  const discovery = eligibleRows.filter((row) => discoveryKeys.has(row.experience.decisionKey));
  const validation = eligibleRows.filter((row) => validationKeys.has(row.experience.decisionKey));
  const lockedHoldout = eligibleRows.filter((row) =>
    !discoveryKeys.has(row.experience.decisionKey)
    && !validationKeys.has(row.experience.decisionKey)
    && row.experience.decisionDay >= manifest.lockedStartDay);
  return {
    discovery,
    validation,
    lockedHoldout,
    excludedLatePreBoundary: eligibleRows.length - discovery.length - validation.length - lockedHoldout.length
  };
}

function chronologicalDaySplit(rows: DecisionObservation[]): {
  discovery: DecisionObservation[];
  validation: DecisionObservation[];
  lockedHoldout: DecisionObservation[];
} {
  const days = [...new Set(rows.map((row) => row.experience.decisionDay))].sort();
  if (days.length < 3) return {
    discovery: days.length ? rows.filter((row) => row.experience.decisionDay === days[0]) : [],
    validation: days.length > 1 ? rows.filter((row) => row.experience.decisionDay === days[1]) : [],
    lockedHoldout: []
  };
  const discoveryEnd = Math.max(1, Math.min(days.length - 2, Math.floor(days.length * .6)));
  const validationEnd = Math.max(
    discoveryEnd + 1,
    Math.min(days.length - 1, Math.floor(days.length * .8))
  );
  const discoveryDays = new Set(days.slice(0, discoveryEnd));
  const validationDays = new Set(days.slice(discoveryEnd, validationEnd));
  const lockedDays = new Set(days.slice(validationEnd));
  return {
    discovery: rows.filter((row) => discoveryDays.has(row.experience.decisionDay)),
    validation: rows.filter((row) => validationDays.has(row.experience.decisionDay)),
    lockedHoldout: rows.filter((row) => lockedDays.has(row.experience.decisionDay))
  };
}

function hasPricedMarketPair(row: DecisionObservation): boolean {
  const control = row.replay?.arms.market_now?.rMultipleNet;
  return control !== null && control !== undefined
    && ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.some((armId) => {
      const candidate = row.replay?.arms[armId]?.rMultipleNet;
      return candidate !== null && candidate !== undefined;
    });
}

function hasReplayControl(row: DecisionObservation): boolean {
  return row.replay?.arms.market_now !== null
    && row.replay?.arms.market_now !== undefined;
}

function hasExactReplayControl(row: DecisionObservation): boolean {
  const control = row.replay?.arms.market_now?.rMultipleNet;
  return control !== null && control !== undefined;
}

function hasReplayPair(row: DecisionObservation): boolean {
  return hasExactReplayControl(row) && ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.some((armId) => {
    const candidate = row.replay?.arms[armId];
    return candidate?.status === 'evaluated'
      && candidate.triggered === true && candidate.filled === true;
  });
}

function partitionSummary(rows: DecisionObservation[]): {
  decisions: number;
  independentDays: number;
  periodStart: string | null;
  periodEnd: string | null;
} {
  const timestamps = rows.map((row) => row.experience.decisionTimestamp).sort();
  return {
    decisions: rows.length,
    independentDays: new Set(rows.map((row) => row.experience.decisionDay)).size,
    periodStart: timestamps[0] ?? null,
    periodEnd: timestamps.at(-1) ?? null
  };
}

type CostGeometryGate = EntryQualityScopeAnalysis['costGeometry'];

function costGeometryGate(rows: DecisionObservation[]): CostGeometryGate {
  const costs = rows.flatMap((row) => row.replay?.transactionCostR !== null
    && row.replay?.transactionCostR !== undefined ? [row.replay.transactionCostR] : []);
  const ratios = rows.flatMap((row) => row.replay?.stopToSpreadRatio !== null
    && row.replay?.stopToSpreadRatio !== undefined ? [row.replay.stopToSpreadRatio] : []);
  const fullyObserved = rows.filter((row) =>
    row.replay?.transactionCostR !== null && row.replay?.transactionCostR !== undefined
    && row.replay.stopToSpreadRatio !== null).length;
  const coverage = rate(fullyObserved, rows.length);
  const medianCost = median(costs);
  const medianRatio = median(ratios);
  const blockers: string[] = [];
  if (coverage < ENTRY_QUALITY_SHADOW_POLICY.minimumCostGeometryCoverage) {
    blockers.push('MINIMUM_COST_GEOMETRY_COVERAGE_NOT_MET');
  }
  if (
    medianCost === null
    || medianCost > ENTRY_QUALITY_SHADOW_POLICY.maximumMedianTransactionCostR
  ) blockers.push('MAXIMUM_MEDIAN_TRANSACTION_COST_R_EXCEEDED_OR_UNAVAILABLE');
  if (
    medianRatio === null
    || medianRatio < ENTRY_QUALITY_SHADOW_POLICY.minimumMedianStopToSpreadRatio
  ) blockers.push('MINIMUM_MEDIAN_STOP_TO_SPREAD_RATIO_NOT_MET');
  return {
    partition: 'locked_holdout',
    costSamples: costs.length,
    stopToSpreadSamples: ratios.length,
    coverage,
    meanTransactionCostR: mean(costs),
    medianTransactionCostR: medianCost,
    medianStopToSpreadRatio: medianRatio,
    gatePassed: blockers.length === 0,
    blockers,
    usedInResearchRanking: true,
    executionAuthority: false
  };
}

function armAnalysis(
  rows: DecisionObservation[],
  armId: EntryQualityArmId,
  scopeKey: string,
  costGate: CostGeometryGate,
  evaluationPartition: 'selection' | 'locked_holdout'
): EntryQualityArmAnalysis {
  const observations = rows.flatMap((row) => {
    const variant = row.replay?.arms[armId];
    return variant ? [{ row, variant }] : [];
  });
  const evaluated = observations.filter((item) => item.variant.rMultipleNet !== null);
  const values = evaluated.map((item) => item.variant.rMultipleNet!);
  const datedValues = evaluated.map((item) => ({
    day: item.row.experience.decisionDay,
    value: item.variant.rMultipleNet!
  }));
  const paired = rows.flatMap((row) => {
    const control = row.replay?.arms.market_now?.rMultipleNet;
    const candidate = row.replay?.arms[armId]?.rMultipleNet;
    return control !== null && control !== undefined && candidate !== null && candidate !== undefined
      ? [{ row, control, candidate, delta: candidate - control }]
      : [];
  });
  const gateRows = armId === 'market_now'
    ? evaluated.map((item) => ({ day: item.row.experience.decisionDay, value: item.variant.rMultipleNet! }))
    : paired.map((item) => ({ day: item.row.experience.decisionDay, value: item.candidate }));
  const gateValues = gateRows.map((row) => row.value);
  const gateDays = new Set(gateRows.map((row) => row.day)).size;
  const coverage = rate(evaluated.length, rows.length);
  const meanCi = confidenceInterval(gateRows, `${scopeKey}:${armId}:mean`);
  const deltaRows = armId === 'market_now'
    ? []
    : paired.map((item) => ({ day: item.row.experience.decisionDay, value: item.delta }));
  const deltaCi = armId === 'market_now'
    ? null
    : confidenceInterval(deltaRows, `${scopeKey}:${armId}:delta`);
  const pf = profitFactor(gateValues);
  const minimumEvaluatedSamples = evaluationPartition === 'selection'
    ? ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionPairedTrades
    : ENTRY_QUALITY_SHADOW_POLICY.minimumLockedPairedTrades;
  const minimumIndependentDays = evaluationPartition === 'selection'
    ? ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionIndependentDays
    : ENTRY_QUALITY_SHADOW_POLICY.minimumLockedIndependentDays;
  const canonicalObservations = observations.filter((item) => item.variant.id === armId).length;
  const legacyProxyObservations = armId === 'pullback_structure_within_3'
    ? observations.filter((item) => item.variant.id === 'adverse_sweep_reclaim_then_next_open').length
    : 0;
  const originalFillPriced = observations.filter((item) =>
    item.variant.pricingStatus === 'original_fill_priced').length;
  const fillSpecificPriced = observations.filter((item) =>
    item.variant.pricingStatus === 'fill_specific_priced').length;
  const researchUnpriced = observations.filter((item) =>
    item.variant.status === 'evaluated'
    && item.variant.pricingStatus === 'research_unpriced').length;
  const blockers: string[] = [];
  if (gateRows.length < minimumEvaluatedSamples) blockers.push(
    evaluationPartition === 'selection'
      ? 'MINIMUM_SELECTION_PAIRED_TRADES_NOT_MET'
      : 'MINIMUM_LOCKED_PAIRED_TRADES_NOT_MET'
  );
  if (gateDays < minimumIndependentDays) blockers.push(
    evaluationPartition === 'selection'
      ? 'MINIMUM_SELECTION_INDEPENDENT_DAYS_NOT_MET'
      : 'MINIMUM_LOCKED_INDEPENDENT_DAYS_NOT_MET'
  );
  if (coverage < ENTRY_QUALITY_SHADOW_POLICY.minimumCoverage) blockers.push('MINIMUM_COVERAGE_NOT_MET');
  if (pf === null || pf < ENTRY_QUALITY_SHADOW_POLICY.minimumProfitFactor) blockers.push('MINIMUM_PROFIT_FACTOR_NOT_MET');
  if (meanCi === null || meanCi.lower <= 0) blockers.push('POSITIVE_MEAN_R_LOWER_95_NOT_MET');
  if (armId !== 'market_now' && (deltaCi === null || deltaCi.lower <= 0)) {
    blockers.push('POSITIVE_PAIRED_DELTA_LOWER_95_NOT_MET');
  }
  if (armId === 'pullback_structure_within_3' && legacyProxyObservations > 0) {
    blockers.push('STRUCTURAL_PULLBACK_EXACT_LEVEL_TRIGGER_UNAVAILABLE_PROXY_ONLY');
  }
  if (armId !== 'market_now' && researchUnpriced > 0) {
    blockers.push('FILL_SPECIFIC_DELAYED_ENTRY_COST_UNAVAILABLE_RESEARCH_UNPRICED');
  }
  if (
    armId === 'market_now'
    && observations.some((item) => item.variant.status === 'insufficient_path')
  ) blockers.push('MARKET_NOW_EXACT_ORIGINAL_ENTRY_PATH_UNAVAILABLE');
  blockers.push(...costGate.blockers);
  return {
    armId,
    observations: observations.length,
    netEvaluated: evaluated.length,
    independentDays: new Set(evaluated.map((item) => item.row.experience.decisionDay)).size,
    coverage,
    meanR: mean(values),
    winRate: values.length ? rate(values.filter((value) => value > 0).length, values.length) : null,
    profitFactor: profitFactor(values),
    meanRConfidenceInterval95: meanCi,
    pairedWithMarketNow: armId === 'market_now' ? evaluated.length : paired.length,
    pairedDeltaMeanR: armId === 'market_now'
      ? null
      : mean(paired.map((item) => 'delta' in item ? item.delta : 0)),
    pairedDeltaConfidenceInterval95: deltaCi,
    evidenceSemantics: {
      status: canonicalObservations > 0 && legacyProxyObservations > 0
        ? 'mixed_exact_and_proxy'
        : legacyProxyObservations > 0
          ? 'sweep_reclaim_proxy_within_3'
          : canonicalObservations > 0 ? 'exact_arm_contract' : 'unavailable',
      canonicalObservations,
      legacyProxyObservations,
      structuralPullbackClaimed: false
    },
    pricingSemantics: {
      originalFillPriced,
      fillSpecificPriced,
      researchUnpriced,
      copiedOriginalCostAcceptedForDelayedArm: false
    },
    lockedGate: {
      evaluationPartition,
      minimumEvaluatedSamples,
      minimumIndependentDays,
      evaluatedSamples: gateRows.length,
      independentDays: gateDays,
      coverage,
      profitFactor: pf,
      meanRLower95: meanCi?.lower ?? null,
      pairedDeltaLower95: armId === 'market_now' ? null : deltaCi?.lower ?? null,
      passed: blockers.length === 0,
      blockers
    }
  };
}

function exactEvidenceMap(
  values: unknown[],
  kind: 'stageA' | 'vision',
  decisions: Map<string, NormalizedExperience>,
  exclusions: Record<string, number>
): { accepted: ExactEvidence[]; joined: Map<string, ExactEvidence>; excluded: number } {
  const parsed = values.map((value) => normalizeExactEvidence(value, kind));
  for (const result of parsed) if (result.reason) increment(exclusions, result.reason);
  const rows = parsed.flatMap((result) => result.row ? [result.row] : []);
  const counts = new Map<string, number>();
  for (const row of rows) counts.set(row.decisionKey, (counts.get(row.decisionKey) ?? 0) + 1);
  const accepted = rows.filter((row) => {
    if ((counts.get(row.decisionKey) ?? 0) > 1) {
      increment(exclusions, `${kind.toUpperCase()}_EXACT_DECISION_KEY_DUPLICATED`);
      return false;
    }
    return true;
  });
  const joined = new Map<string, ExactEvidence>();
  for (const evidence of accepted) {
    const decision = decisions.get(evidence.decisionKey);
    if (!decision) continue;
    if (
      evidence.symbol !== decision.symbol || evidence.direction !== decision.direction
      || evidence.decisionTimestamp !== decision.decisionTimestamp
      || evidence.featureVectorHash !== decision.featureVectorHash
    ) {
      increment(exclusions, `${kind.toUpperCase()}_EXACT_DECISION_JOIN_MISMATCH`);
      continue;
    }
    joined.set(evidence.decisionKey, evidence);
  }
  return { accepted, joined, excluded: values.length - accepted.length };
}

export function buildEntryQualityShadowChallenger(
  experienceValues: unknown[],
  replayValues: unknown[],
  options: BuildEntryQualityShadowOptions = {}
): EntryQualityShadowSnapshot {
  const generatedAtValue = timestamp(options.generatedAt ?? new Date().toISOString());
  if (!Number.isFinite(generatedAtValue)) throw new Error('ENTRY_QUALITY_GENERATED_AT_INVALID');
  const exclusions: Record<string, number> = {};
  const parsedExperiences = experienceValues.map(normalizeExperience);
  for (const parsed of parsedExperiences) if (parsed.reason) increment(exclusions, parsed.reason);
  const initiallyValid = parsedExperiences.flatMap((parsed) => parsed.row ? [parsed.row] : []);
  const experienceIds = new Map<string, number>();
  const decisionKeys = new Map<string, number>();
  for (const row of initiallyValid) {
    experienceIds.set(row.experienceId, (experienceIds.get(row.experienceId) ?? 0) + 1);
    decisionKeys.set(row.decisionKey, (decisionKeys.get(row.decisionKey) ?? 0) + 1);
  }
  const experiences = initiallyValid.filter((row) => {
    const duplicateExperience = (experienceIds.get(row.experienceId) ?? 0) > 1;
    const duplicateDecision = (decisionKeys.get(row.decisionKey) ?? 0) > 1;
    if (duplicateExperience) increment(exclusions, 'EXPERIENCE_ID_DUPLICATED');
    if (duplicateDecision) increment(exclusions, 'DECISION_KEY_DUPLICATED');
    return !duplicateExperience && !duplicateDecision;
  });
  const decisions = new Map(experiences.map((row) => [row.decisionKey, row]));

  const parsedReplays = replayValues.map(normalizeReplay);
  for (const parsed of parsedReplays) if (parsed.reason) increment(exclusions, parsed.reason);
  const initiallyValidReplays = parsedReplays.flatMap((parsed) => parsed.row ? [parsed.row] : []);
  const replayCounts = new Map<string, number>();
  for (const replay of initiallyValidReplays) {
    replayCounts.set(replay.experienceId, (replayCounts.get(replay.experienceId) ?? 0) + 1);
  }
  const validReplays = initiallyValidReplays.filter((replay) => {
    if ((replayCounts.get(replay.experienceId) ?? 0) <= 1) return true;
    increment(exclusions, 'REPLAY_EXPERIENCE_ID_DUPLICATED');
    return false;
  });
  const replayByExperience = new Map(validReplays.map((replay) => [replay.experienceId, replay]));

  const stageAValues = options.stageAExactEvidence ?? [];
  const visionValues = options.visionExactEvidence ?? [];
  const stageA = exactEvidenceMap(stageAValues, 'stageA', decisions, exclusions);
  const vision = exactEvidenceMap(visionValues, 'vision', decisions, exclusions);
  const telemetry = (options.visionAggregateTelemetry ?? [])
    .filter((item): item is VisionSharpTelemetry => {
      const row = record(item);
      return row.status === 'association_only_not_decision_paired'
        && row.pointInTimeSafe === true && row.usedInRanking === false
        && row.executionAuthority === false && typeof row.symbol === 'string'
        && finite(row.rows) && finite(row.trapRate);
    });
  const telemetryBySymbol = new Map(telemetry.map((item) => [item.symbol, item]));

  const observations: DecisionObservation[] = experiences.map((experience) => {
    const candidate = replayByExperience.get(experience.experienceId) ?? null;
    const replay = candidate
      && candidate.signalId === experience.signalId
      && candidate.symbol === experience.symbol
      && candidate.direction === experience.direction
      && candidate.decisionTimestamp === experience.decisionTimestamp
      && candidate.stateTimestamp === experience.stateTimestamp
      && timestamp(candidate.openedAt) >= timestamp(experience.decisionTimestamp)
      ? candidate
      : null;
    if (candidate && !replay) increment(exclusions, 'REPLAY_DECISION_JOIN_MISMATCH');
    return {
      experience,
      replay,
      stageA: stageA.joined.get(experience.decisionKey) ?? null,
      vision: vision.joined.get(experience.decisionKey) ?? null
    };
  });
  const replayMatched = observations.filter((row) => row.replay !== null).length;
  const suppliedManifest = normalizedSplitManifest(options.splitManifest);
  if (options.splitManifest && !suppliedManifest) increment(exclusions, 'LONGITUDINAL_SPLIT_MANIFEST_INVALID');
  const manifestScopes = new Map((suppliedManifest?.scopes ?? []).map((scope) => [
    scope.scopeKey,
    scope
  ]));
  const scopeKeys = [...new Set([
    ...observations.map((row) => `${row.experience.symbol}|${row.experience.session}`),
    ...manifestScopes.keys()
  ])].sort();
  const reservedFrozenSelection = scopeKeys.length
    * ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionPairedTrades;
  if (reservedFrozenSelection > ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal) {
    throw new Error('ENTRY_QUALITY_GLOBAL_DURABLE_SELECTION_BUDGET_EXCEEDED');
  }
  const maximumLockedDecisionsPerScope = Math.max(
    ENTRY_QUALITY_SHADOW_POLICY.minimumLockedPairedTrades,
    Math.min(
      ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumLockedDecisionsPerScope,
      Math.floor(
        (ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal
          - reservedFrozenSelection) / Math.max(1, scopeKeys.length)
      )
    )
  );
  const generatedAt = iso(generatedAtValue);
  const scopes = scopeKeys.map((scopeKey): EntryQualityScopeAnalysis => {
    const freshRows = observations.filter((row) =>
      `${row.experience.symbol}|${row.experience.session}` === scopeKey);
    let manifestScope = manifestScopes.get(scopeKey) ?? null;
    const durableByKey = new Map((manifestScope?.durableObservations ?? []).map((row) => [
      row.experience.decisionKey,
      row
    ]));
    const nonDurableFresh: DecisionObservation[] = [];
    for (const row of freshRows) {
      if (!row.replay) {
        if (!durableByKey.has(row.experience.decisionKey)) nonDurableFresh.push(row);
        continue;
      }
      const candidate: DurableDecisionObservation = { ...row, replay: row.replay };
      const prior = durableByKey.get(row.experience.decisionKey);
      if (!prior) durableByKey.set(row.experience.decisionKey, candidate);
      else {
        const merged = mergeDurableObservation(prior, candidate);
        if (merged) durableByKey.set(row.experience.decisionKey, merged);
        else increment(exclusions, 'DURABLE_NORMALIZED_EVIDENCE_CONFLICT');
      }
    }
    if (manifestScope) {
      const bounded = boundedDurableObservations(
        manifestScope,
        [...durableByKey.values()],
        maximumLockedDecisionsPerScope
      );
      const durableObservations = bounded.rows;
      manifestScope = {
        ...manifestScope,
        durableEvidenceHash: durableEvidenceHash(durableObservations),
        durableObservations,
        durableRetention: {
          contractVersion: ENTRY_QUALITY_DURABLE_RETENTION_POLICY.contractVersion,
          method: ENTRY_QUALITY_DURABLE_RETENTION_POLICY.method,
          maximumLockedDecisions: maximumLockedDecisionsPerScope,
          retainedFrozenSelection: bounded.retainedFrozenSelection,
          retainedLocked: bounded.retainedLocked,
          // Current materialization only; replaying the same rejected keys on
          // later polls must not masquerade as new unique drops.
          droppedLocked: bounded.droppedLocked,
          droppedLockedSemantics: 'current_materialization_candidate_excess_not_cumulative'
        }
      };
      manifestScopes.set(scopeKey, manifestScope);
      durableByKey.clear();
      for (const row of durableObservations) {
        durableByKey.set(row.experience.decisionKey, row);
      }
    }
    const durableRows: DecisionObservation[] = [...durableByKey.values()];
    const rows = [...durableRows, ...nonDurableFresh].sort((left, right) =>
      timestamp(left.experience.decisionTimestamp) - timestamp(right.experience.decisionTimestamp));
    if (!rows.length) throw new Error('ENTRY_QUALITY_SCOPE_WITHOUT_DURABLE_OR_FRESH_ROWS');
    const first = rows[0]!;
    const provisionalSplit = chronologicalDaySplit(rows.filter(hasReplayControl));
    let split = manifestScope
      ? applyFrozenSplit(rows, manifestScope)
      : { ...provisionalSplit, excludedLatePreBoundary: 0 };
    if (split.excludedLatePreBoundary > 0) {
      increment(exclusions, 'POST_FREEZE_LATE_PRE_BOUNDARY_DECISION_EXCLUDED', split.excludedLatePreBoundary);
    }
    let selectionRows = [...split.discovery, ...split.validation];
    let selectionCostGeometry = costGeometryGate(selectionRows);
    let selectionAnalyses = Object.fromEntries(
      ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.map((armId) => [
        armId,
        armAnalysis(
          selectionRows,
          armId,
          `${scopeKey}:selection`,
          selectionCostGeometry,
          'selection'
        )
      ])
    ) as Record<typeof ENTRY_QUALITY_ALTERNATIVE_ARM_IDS[number], EntryQualityArmAnalysis>;
    let provisionalSelectionEligible = ENTRY_QUALITY_ALTERNATIVE_ARM_IDS
      .filter((armId) => selectionAnalyses[armId].lockedGate.passed)
      .sort((left, right) =>
        (selectionAnalyses[right].pairedDeltaMeanR ?? Number.NEGATIVE_INFINITY)
          - (selectionAnalyses[left].pairedDeltaMeanR ?? Number.NEGATIVE_INFINITY));
    if (!manifestScope) {
      const pairedRows = rows.filter(hasReplayPair);
      const selectionPairedRows = selectionRows.filter(hasReplayPair);
      const lockedPairedRows = split.lockedHoldout.filter(hasReplayPair);
      const canFreeze = pairedRows.length >= ENTRY_QUALITY_SHADOW_POLICY.minimumPairedTrades
        && new Set(pairedRows.map((row) => row.experience.decisionDay)).size
          >= ENTRY_QUALITY_SHADOW_POLICY.minimumIndependentDays
        && selectionPairedRows.length >= ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionPairedTrades
        && new Set(selectionPairedRows.map((row) => row.experience.decisionDay)).size
          >= ENTRY_QUALITY_SHADOW_POLICY.minimumSelectionIndependentDays
        && lockedPairedRows.length >= ENTRY_QUALITY_SHADOW_POLICY.minimumLockedPairedTrades
        && new Set(lockedPairedRows.map((row) => row.experience.decisionDay)).size
          >= ENTRY_QUALITY_SHADOW_POLICY.minimumLockedIndependentDays;
      if (canFreeze) {
        manifestScope = freezeSplitScope(
          scopeKey,
          rows,
          provisionalSplit,
          generatedAt,
          null,
          maximumLockedDecisionsPerScope
        );
        manifestScopes.set(scopeKey, manifestScope);
        split = { ...applyFrozenSplit(rows, manifestScope) };
        // Selection is frozen only after all analyses are recomputed on the
        // exact retained key set. Rows discarded by retention cannot select
        // an arm in this same call.
        selectionRows = [...split.discovery, ...split.validation];
        selectionCostGeometry = costGeometryGate(selectionRows);
        selectionAnalyses = Object.fromEntries(
          ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.map((armId) => [
            armId,
            armAnalysis(
              selectionRows,
              armId,
              `${scopeKey}:selection`,
              selectionCostGeometry,
              'selection'
            )
          ])
        ) as Record<typeof ENTRY_QUALITY_ALTERNATIVE_ARM_IDS[number], EntryQualityArmAnalysis>;
        provisionalSelectionEligible = ENTRY_QUALITY_ALTERNATIVE_ARM_IDS
          .filter((armId) => selectionAnalyses[armId].lockedGate.passed)
          .sort((left, right) =>
            (selectionAnalyses[right].pairedDeltaMeanR ?? Number.NEGATIVE_INFINITY)
              - (selectionAnalyses[left].pairedDeltaMeanR ?? Number.NEGATIVE_INFINITY));
      }
    }
    if (
      manifestScope
      && manifestScope.selectedArmId === null
      && provisionalSelectionEligible[0]
    ) {
      manifestScope = {
        ...manifestScope,
        selectedArmId: provisionalSelectionEligible[0],
        selectionFrozenAt: generatedAt
      };
      manifestScopes.set(scopeKey, manifestScope);
    }
    const manifestFrozen = manifestScope !== null;
    const selectedArmId = manifestScope?.selectedArmId ?? null;
    const selectionEligible = selectedArmId ? [selectedArmId] : [];
    const costGeometry = costGeometryGate(split.lockedHoldout);
    const arms = Object.fromEntries(ENTRY_QUALITY_ARM_IDS.map((armId) => [
      armId,
      armAnalysis(
        split.lockedHoldout,
        armId,
        `${scopeKey}:locked`,
        costGeometry,
        'locked_holdout'
      )
    ])) as Record<EntryQualityArmId, EntryQualityArmAnalysis>;
    if (!manifestFrozen) {
      for (const arm of Object.values(arms)) {
        arm.lockedGate.blockers.push('LONGITUDINAL_SPLIT_MANIFEST_NOT_FROZEN');
        arm.lockedGate.passed = false;
      }
    }
    const qualified = selectedArmId
      && arms[selectedArmId].lockedGate.passed
      && arms[selectedArmId].meanR !== null
      && arms[selectedArmId].profitFactor !== null
      ? [arms[selectedArmId]]
      : [];
    const stageARows = rows.flatMap((row) => row.stageA ? [row.stageA] : []);
    const visionRows = rows.flatMap((row) => row.vision ? [row.vision] : []);
    const offlineDiagnosticAnalyses = Object.fromEntries(
      ENTRY_QUALITY_ARM_IDS.map((armId) => {
        const values = split.lockedHoldout.flatMap((row) => {
          const value = row.replay?.arms[armId]?.offlineDiagnosticNetR;
          return value !== null && value !== undefined ? [value] : [];
        });
        return [armId, {
          observations: values.length,
          meanNetR: mean(values),
          profitFactor: profitFactor(values),
          hypothesisOnly: true as const,
          usedInSelection: false as const,
          usedInProspectiveGate: false as const,
          executionAuthority: false as const
        }];
      })
    ) as EntryQualityScopeAnalysis['offlineDiagnosticAnalyses'];
    return {
      scopeKey,
      symbol: first.experience.symbol,
      session: first.experience.session,
      decisions: rows.length,
      independentDays: new Set(rows.map((row) => row.experience.decisionDay)).size,
      directionCounts: {
        buy: rows.filter((row) => row.experience.direction === 'buy').length,
        sell: rows.filter((row) => row.experience.direction === 'sell').length
      },
      directionImmutable: true,
      replayMatchedDecisions: rows.filter((row) => row.replay).length,
      temporalSplit: {
        method: 'strict_chronological_decision_day_60_20_20_v1',
        manifestStatus: manifestFrozen ? 'frozen' : 'awaiting_minimum_freeze_evidence',
        boundaryHash: manifestScope?.boundaryHash ?? null,
        discovery: partitionSummary(split.discovery),
        validation: partitionSummary(split.validation),
        lockedHoldout: partitionSummary(split.lockedHoldout),
        dayOverlap: false,
        lockedHoldoutUsedForSelection: false
      },
      selection: {
        status: selectedArmId
          ? 'immutable_selection_frozen'
          : 'awaiting_one_time_eligible_selection',
        selectedArmId,
        eligibleArmIds: selectionEligible,
        sourcePartitions: 'discovery_plus_validation_only',
        lockedHoldoutUntouched: true,
        blockersByArm: Object.fromEntries(ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.map((armId) => [
          armId,
          [
            ...selectionAnalyses[armId].lockedGate.blockers,
            ...(!manifestFrozen ? ['LONGITUDINAL_SPLIT_MANIFEST_NOT_FROZEN'] : [])
          ]
        ])) as Record<typeof ENTRY_QUALITY_ALTERNATIVE_ARM_IDS[number], string[]>
      },
      costGeometry,
      exactEvidence: {
        stageA: {
          joined: stageARows.length,
          coverage: rate(stageARows.length, rows.length),
          meanImpulseProbability: mean(stageARows.map((row) => row.values.impulseProbability!))
        },
        vision: {
          joined: visionRows.length,
          coverage: rate(visionRows.length, rows.length),
          meanSharpProbability: mean(visionRows.map((row) => row.values.sharpProbability!)),
          meanTrapProbability: mean(visionRows.map((row) => row.values.trapProbability!))
        }
      },
      visionSharpTelemetry: telemetryBySymbol.get(first.experience.symbol) ?? null,
      offlineDiagnosticAnalyses,
      arms,
      researchRanking: qualified.map((arm, index) => ({
        rank: index + 1,
        armId: arm.armId,
        meanR: arm.meanR!,
        profitFactor: arm.profitFactor!,
        coverage: arm.coverage,
        evidenceOnly: true,
        executionAuthority: false
      })),
      status: qualified.length
        ? 'locked_evidence_gate_passed'
        : 'accumulating_locked_evidence'
    };
  });
  const frozenScopes = [...manifestScopes.values()]
    .sort((left, right) => left.scopeKey.localeCompare(right.scopeKey));
  const retainedDurableDecisions = frozenScopes.reduce(
    (total, scope) => total + scope.durableObservations.length,
    0
  );
  if (retainedDurableDecisions
    > ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal) {
    throw new Error('ENTRY_QUALITY_GLOBAL_DURABLE_DECISION_CAP_EXCEEDED');
  }
  const splitManifest: EntryQualitySplitManifest = {
    contractVersion: 'entry-quality-longitudinal-split-manifest-v2',
    generatedAt: suppliedManifest?.generatedAt ?? generatedAt,
    manifestId: splitManifestId(frozenScopes),
    evidenceSnapshotHash: splitEvidenceSnapshotHash(frozenScopes),
    evidenceRevision: suppliedManifest
      && suppliedManifest.evidenceSnapshotHash === splitEvidenceSnapshotHash(frozenScopes)
      ? suppliedManifest.evidenceRevision
      : (suppliedManifest?.evidenceRevision ?? 0) + 1,
    method: 'frozen_keys_plus_durable_normalized_evidence_v2',
    durableRetention: {
      contractVersion: 'entry-quality-global-durable-retention-v1',
      maximumDecisions: ENTRY_QUALITY_DURABLE_RETENTION_POLICY.maximumDurableDecisionsGlobal,
      retainedDecisions: retainedDurableDecisions,
      maximumSerializedBytes: 64 * 1024 * 1024,
      maximumLockedDecisionsPerScope
    },
    scopes: frozenScopes,
    researchOnly: true,
    executionAuthority: false,
    automaticMutationAuthority: false
  };
  const replayFeedAvailable = options.replayFeedAvailable ?? replayValues.length > 0;
  const stageAFeedAvailable = options.stageAFeedAvailable ?? stageAValues.length > 0;
  const visionFeedAvailable = options.visionExactFeedAvailable ?? visionValues.length > 0;
  const aggregateStatus = options.visionAggregateFeedStatus
    ?? (telemetry.length ? 'available' : 'unavailable');
  const missingEvidence = [
    ...(!replayFeedAvailable ? ['ENTRY_REPLAY_FEED_UNAVAILABLE'] : []),
    ...(replayMatched < experiences.length ? ['ENTRY_REPLAY_NOT_EXACTLY_PAIRED_FOR_ALL_DECISIONS'] : []),
    ...(!stageAFeedAvailable ? [options.stageAFeedMissingReason
      ?? 'EXACT_DECISION_KEY_STAGE_A_EVIDENCE_NOT_AVAILABLE'] : []),
    ...(stageAFeedAvailable && stageA.joined.size < experiences.length ? ['EXACT_STAGE_A_COVERAGE_INCOMPLETE'] : []),
    ...(!visionFeedAvailable ? [options.visionExactFeedMissingReason
      ?? 'EXACT_DECISION_KEY_VISION_EVIDENCE_NOT_AVAILABLE'] : []),
    ...(visionFeedAvailable && vision.joined.size < experiences.length ? ['EXACT_VISION_COVERAGE_INCOMPLETE'] : []),
    ...(aggregateStatus === 'available'
      ? ['VISION_SHARP_TRAP_TELEMETRY_IS_ASSOCIATION_ONLY_NOT_DECISION_PAIRED']
      : ['VISION_SHARP_TRAP_TELEMETRY_UNAVAILABLE']),
    ...(scopes.some((scope) => scope.temporalSplit.manifestStatus !== 'frozen')
      ? ['LONGITUDINAL_SPLIT_MANIFEST_AWAITING_MINIMUM_FREEZE_EVIDENCE']
      : []),
    ...(scopes.some((scope) =>
      scope.temporalSplit.manifestStatus === 'frozen'
      && scope.selection.selectedArmId === null
    ) ? ['FROZEN_BOUNDARY_AWAITING_ONE_TIME_ELIGIBLE_SELECTION'] : []),
    ...(scopes.some((scope) => scope.arms.market_now.lockedGate.blockers.includes(
      'MARKET_NOW_EXACT_ORIGINAL_ENTRY_PATH_UNAVAILABLE'
    )) ? ['MARKET_NOW_EXACT_ORIGINAL_ENTRY_PATH_INCOMPLETE'] : []),
    ...(scopes.some((scope) => ENTRY_QUALITY_ALTERNATIVE_ARM_IDS.some((armId) =>
      scope.arms[armId].pricingSemantics.researchUnpriced > 0
    )) ? ['DELAYED_ARM_FILL_SPECIFIC_COST_EVIDENCE_INCOMPLETE'] : []),
    ...(options.entryReplayFetchLimit !== null
      && options.entryReplayFetchLimit !== undefined
      && options.entryReplayFetchLimit < ENTRY_QUALITY_SHADOW_POLICY.minimumPairedTrades
      ? ['ENTRY_REPLAY_FETCH_LIMIT_BELOW_LOCKED_MINIMUM_PAIRED_TRADES']
      : [])
  ];
  const researchRanking = scopes.flatMap((scope) => scope.researchRanking.map((ranked) => ({
    scopeKey: scope.scopeKey,
    ...ranked
  })));
  return {
    schemaVersion: ENTRY_QUALITY_SHADOW_CONTRACT_VERSION,
    generatedAt,
    stage: 'research_shadow',
    stateVersion: STATE_VERSION,
    featureCount: FEATURE_COUNT,
    sourceContracts: {
      experiences: 'canary-experience-feed-v2',
      entryReplay: 'canary-entry-timing-replay-v1',
      stageAExact: 'impulse-precursor-decision-evidence-v1',
      visionExact: 'candlestick-vision-decision-evidence-v1',
      visionAggregate: 'candlestick-vision-sharp-context-v1'
    },
    lockedPolicy: ENTRY_QUALITY_SHADOW_POLICY,
    authority: {
      researchOnly: true, shadowOnly: true, executionAllowed: false,
      orderAuthority: false, riskAuthority: false, directionAuthority: false,
      promotionAuthority: false, automaticWeightMutation: false,
      demoTradeReductionAllowed: false
    },
    invariant: {
      directionNeverFlipped: true,
      marketNowIsReplayControl: true,
      existingOrderBehaviorUnchanged: true,
      highFrequencyExperienceLaneUnchanged: true
    },
    sources: {
      entryReplay: {
        status: !replayFeedAvailable ? 'unavailable' : replayMatched ? 'available' : 'available_no_exact_matches',
        supplied: replayValues.length,
        accepted: validReplays.length,
        matched: replayMatched,
        coverage: rate(replayMatched, experiences.length),
        fetchLimit: options.entryReplayFetchLimit ?? null,
        missingReason: !replayFeedAvailable
          ? 'ENTRY_REPLAY_FEED_UNAVAILABLE'
          : replayMatched < experiences.length ? 'ENTRY_REPLAY_EXACT_PAIRING_INCOMPLETE' : null
      },
      stageAExact: {
        status: !stageAFeedAvailable ? 'unavailable' : stageA.joined.size ? 'available' : 'available_no_exact_matches',
        supplied: stageAValues.length,
        accepted: stageA.accepted.length,
        joined: stageA.joined.size,
        coverage: rate(stageA.joined.size, experiences.length),
        missingReason: !stageAFeedAvailable
          ? options.stageAFeedMissingReason
            ?? 'EXACT_DECISION_KEY_STAGE_A_EVIDENCE_NOT_AVAILABLE'
          : stageA.joined.size < experiences.length ? 'EXACT_STAGE_A_COVERAGE_INCOMPLETE' : null
      },
      visionExact: {
        status: !visionFeedAvailable ? 'unavailable' : vision.joined.size ? 'available' : 'available_no_exact_matches',
        supplied: visionValues.length,
        accepted: vision.accepted.length,
        joined: vision.joined.size,
        coverage: rate(vision.joined.size, experiences.length),
        missingReason: !visionFeedAvailable
          ? options.visionExactFeedMissingReason
            ?? 'EXACT_DECISION_KEY_VISION_EVIDENCE_NOT_AVAILABLE'
          : vision.joined.size < experiences.length ? 'EXACT_VISION_COVERAGE_INCOMPLETE' : null
      },
      visionAggregate: {
        status: aggregateStatus === 'available'
          ? 'available_association_only'
          : aggregateStatus,
        supplied: options.visionAggregateTelemetry?.length ?? 0,
        accepted: telemetry.length,
        usedInRanking: false,
        missingReason: aggregateStatus === 'available'
          ? 'ASSOCIATION_ONLY_NOT_DECISION_PAIRED'
          : aggregateStatus === 'invalid' ? 'VISION_AGGREGATE_CONTRACT_INVALID' : 'VISION_AGGREGATE_UNAVAILABLE'
      }
    },
    acceptedDecisions: experiences.length,
    excludedExperiences: experienceValues.length - experiences.length,
    excludedReplays: replayValues.length - validReplays.length,
    exclusionReasonCounts: exclusions,
    missingEvidence: [...new Set(missingEvidence)],
    splitManifest,
    scopes,
    qualifiedScopes: scopes.filter((scope) => scope.researchRanking.length > 0).length,
    researchRanking
  };
}

export const entryQualityShadowPath = (
  configured = process.env.ENTRY_QUALITY_SHADOW_CHALLENGER_PATH
    ?? './storage/runtime/entry-quality-shadow-challenger.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

export async function persistEntryQualityShadowSnapshot(
  snapshot: EntryQualityShadowSnapshot
): Promise<void> {
  const target = entryQualityShadowPath();
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  // Compact encoding reserves materially more headroom below the loader guard
  // while retaining the same normalized audit evidence.
  const serialized = `${JSON.stringify(snapshot)}\n`;
  if (Buffer.byteLength(serialized, 'utf8') > 64 * 1024 * 1024) {
    throw new Error('ENTRY_QUALITY_SNAPSHOT_ATOMIC_BYTE_CAP_EXCEEDED');
  }
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(temporary, serialized, { encoding: 'utf8', flag: 'wx' });
  try {
    await rename(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

async function loadVisionSharpTelemetry(): Promise<{
  status: 'available' | 'unavailable' | 'invalid';
  telemetry: VisionSharpTelemetry[];
}> {
  const configured = process.env.SPECIALIST_SHADOW_STATUS_PATH
    ?? './storage/runtime/specialist-shadow-status.json';
  const target = path.isAbsolute(configured)
    ? path.resolve(configured)
    : path.resolve(PROJECT_ROOT, configured);
  try {
    const raw = await readFile(target, 'utf8');
    if (raw.length > 16 * 1024 * 1024) return { status: 'invalid', telemetry: [] };
    const telemetry = extractVisionSharpTelemetry(JSON.parse(raw) as unknown);
    return telemetry.length
      ? { status: 'available', telemetry }
      : { status: 'invalid', telemetry: [] };
  } catch (error) {
    return {
      status: (error as NodeJS.ErrnoException).code === 'ENOENT' ? 'unavailable' : 'invalid',
      telemetry: []
    };
  }
}

type ExactFeedLoadResult = {
  status: 'available' | 'unavailable' | 'invalid';
  evidence: unknown[];
  missingReason: string | null;
  rejectedAfterDecision: number;
};

function checksumWithoutField(value: Record<string, unknown>, field: string): string {
  const core = Object.fromEntries(Object.entries(value).filter(([key]) => key !== field));
  return createHash('sha256').update(JSON.stringify(core)).digest('hex');
}

function stageAProducerChecksum(value: Record<string, unknown>): string {
  const core = Object.fromEntries(Object.entries(value).filter(([key]) =>
    key !== 'evidenceChecksum' && key !== 'storageRetention'));
  return createHash('sha256').update(JSON.stringify(core)).digest('hex');
}

async function loadStageAExactEvidence(
  experienceValues: unknown[]
): Promise<ExactFeedLoadResult> {
  const experiences = experienceValues.map(normalizeExperience)
    .flatMap((item) => item.row ? [item.row] : []);
  const decisions = new Map(experiences.map((item) => [item.decisionKey, item]));
  let raw: string;
  try {
    raw = await readFile(stageAExactShadowLogPath(), 'utf8');
  } catch (error) {
    const hybridAvailable = experienceValues.some((value) => {
      const item = record(value);
      return Array.isArray(item.marketStructureFeatures)
        && item.marketStructureFeatures.length === 30;
    });
    return {
      status: (error as NodeJS.ErrnoException).code === 'ENOENT' ? 'unavailable' : 'invalid',
      evidence: [],
      missingReason: hybridAvailable
        ? 'STAGEA_PREQUENTIAL_PRODUCER_EVIDENCE_UNAVAILABLE'
        : 'STAGEA_EXACT_HYBRID_INPUT_UNAVAILABLE',
      rejectedAfterDecision: 0
    };
  }
  if (raw.length > 64 * 1024 * 1024) return {
    status: 'invalid', evidence: [],
    missingReason: 'STAGEA_EXACT_PRODUCER_LOG_TOO_LARGE', rejectedAfterDecision: 0
  };
  const latest = new Map<string, Record<string, unknown>>();
  let rejectedAfterDecision = 0;
  for (const line of raw.split(/\r?\n/).filter(Boolean)) {
    let item: Record<string, unknown>;
    try { item = record(JSON.parse(line) as unknown); } catch { continue; }
    const decision = decisions.get(String(item.decisionKey ?? ''));
    if (!decision || item.contractVersion !== STAGE_A_SHADOW_PREDICTION_CONTRACT
      || item.status !== 'predicted') continue;
    const availableAt = timestamp(item.availableAt);
    const decisionAt = timestamp(item.decisionTimestamp);
    if (!Number.isFinite(availableAt) || !Number.isFinite(decisionAt)
      || availableAt > decisionAt || item.predictionAvailableBeforeDecision !== true) {
      rejectedAfterDecision += 1;
      continue;
    }
    if (
      item.pointInTimeSafeInputs !== true || item.researchOnly !== true
      || item.executionAuthority !== false || item.usedInRanking !== false
      || item.stateVersion !== STATE_VERSION
      || item.symbol !== decision.symbol || item.trainingSymbol !== decision.symbol
      || item.direction !== decision.direction
      || item.decisionTimestamp !== decision.decisionTimestamp
      || item.stateTimestamp !== decision.stateTimestamp
      || item.featureVectorHash !== decision.featureVectorHash
      || !finite(item.impulseProbability) || item.impulseProbability < 0
      || item.impulseProbability > 1
      || !/^[a-f0-9]{64}$/.test(String(item.artifactChecksum ?? ''))
      || item.evidenceChecksum !== stageAProducerChecksum(item)
    ) continue;
    const prior = latest.get(decision.decisionKey);
    if (!prior || timestamp(prior.availableAt) < availableAt) latest.set(decision.decisionKey, item);
  }
  const evidence = [...latest.values()].map((item) => {
    const core = {
      contractVersion: 'impulse-precursor-decision-evidence-v1',
      decisionKey: item.decisionKey,
      symbol: item.symbol,
      direction: item.direction,
      decisionTimestamp: item.decisionTimestamp,
      stateTimestamp: item.stateTimestamp,
      availableAt: item.availableAt,
      stateVersion: STATE_VERSION,
      featureVectorHash: item.featureVectorHash,
      impulseProbability: item.impulseProbability,
      sourceRole: 'stage_a_prequential_shadow',
      modelVersion: item.modelVersion,
      modelChecksum: item.artifactChecksum,
      sourceEvidenceChecksum: item.evidenceChecksum,
      pointInTimeSafe: true,
      researchOnly: true,
      executionAuthority: false
    };
    return {
      ...core,
      evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
    };
  });
  return {
    status: 'available', evidence,
    missingReason: evidence.length
      ? null
      : rejectedAfterDecision
        ? 'STAGEA_PREDICTIONS_AVAILABLE_ONLY_AFTER_DECISION'
        : 'STAGEA_EXACT_DECISION_MATCH_UNAVAILABLE',
    rejectedAfterDecision
  };
}

async function loadVisionExactEvidence(
  experienceValues: unknown[]
): Promise<ExactFeedLoadResult> {
  const experiences = experienceValues.map(normalizeExperience)
    .flatMap((item) => item.row ? [item.row] : []);
  const bySymbol = new Map<string, NormalizedExperience[]>();
  for (const experience of experiences) {
    const rows = bySymbol.get(experience.symbol) ?? [];
    rows.push(experience);
    bySymbol.set(experience.symbol, rows);
  }
  const requests = [...bySymbol].flatMap(([symbol, rows]) => {
    const timestamps = [...new Set(rows.map((row) => row.stateTimestamp))].sort();
    const chunks: string[][] = [];
    for (let index = 0; index < timestamps.length; index += 256) {
      chunks.push(timestamps.slice(index, index + 256));
    }
    return chunks.map(async (chunk) => {
      const response = await fetch(
        `${(process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '')}/v1/models/predictions/historical-prequential-opinions`,
        {
          method: 'POST',
          headers: {
            'content-type': 'application/json',
            'x-internal-secret': process.env.API_INTERNAL_SECRET
              ?? 'change_me_internal_secret_please_change'
          },
          body: JSON.stringify({ symbol, timestamps: chunk }),
          signal: AbortSignal.timeout(30_000)
        }
      );
      const envelope = record(await response.json().catch(() => null));
      if (!response.ok || envelope.success === false) throw new Error('VISION_EXACT_FEED_HTTP_FAILED');
      return { symbol, payload: record(envelope.data ?? envelope) };
    });
  });
  if (!requests.length) return {
    status: 'unavailable', evidence: [],
    missingReason: 'VISION_EXACT_DECISIONS_UNAVAILABLE', rejectedAfterDecision: 0
  };
  const settled = await Promise.allSettled(requests);
  if (settled.every((item) => item.status === 'rejected')) return {
    status: 'invalid', evidence: [],
    missingReason: 'VISION_EXACT_FEED_FETCH_FAILED', rejectedAfterDecision: 0
  };
  const decisions = new Map(experiences.map((item) => [
    `${item.symbol}|${item.stateTimestamp}`,
    item
  ]));
  const selected = new Map<string, { evidence: unknown; availableAt: number; modelVersion: string }>();
  let rejectedAfterDecision = 0;
  for (const result of settled) {
    if (result.status !== 'fulfilled') continue;
    const payload = result.value.payload;
    if (
      payload.contractVersion !== 'historical-prequential-shadow-opinions-v1'
      || payload.pointInTimeSafe !== true || payload.reconstructionAllowed !== false
      || payload.realizedOutcomeIncluded !== false || payload.executionAuthority !== false
      || payload.complete !== true || !Array.isArray(payload.events)
    ) continue;
    for (const rawEvent of payload.events) {
      const event = record(rawEvent);
      const eventAt = timestamp(event.decisionTimestamp);
      if (!Number.isFinite(eventAt)) continue;
      const decisionTimestamp = iso(eventAt);
      const decision = decisions.get(`${result.value.symbol}|${decisionTimestamp}`);
      if (!decision || !Array.isArray(event.opinions)) continue;
      for (const rawOpinion of event.opinions) {
        const opinion = record(rawOpinion);
        if (opinion.algorithm !== 'candlestick_vision'
          || opinion.sourceRole !== 'research_shadow'
          || opinion.researchOnly !== true || opinion.executionEligible !== false) continue;
        const availableAt = timestamp(opinion.availableAt);
        if (!Number.isFinite(availableAt) || availableAt > timestamp(decision.decisionTimestamp)) {
          rejectedAfterDecision += 1;
          continue;
        }
        const vision = record(opinion.visionSharpDecisionEvidence);
        if (
          vision.contractVersion !== 'candlestick-vision-sharp-decision-probability-v1'
          || vision.decisionTimestamp !== decision.stateTimestamp
          || vision.modelVersion !== opinion.modelVersion
          || vision.pointInTimeSafe !== true || vision.researchOnly !== true
          || vision.executionAuthority !== false || vision.usedInRanking !== false
          || vision.sharpProbabilityDefinition
            !== 'conditional_active_episode_non_stalled_probability_v1'
          || !finite(vision.sharpProbability) || vision.sharpProbability < 0
          || vision.sharpProbability > 1
          || !finite(vision.trapProbability) || vision.trapProbability < 0
          || vision.trapProbability > 1
          || !/^[a-f0-9]{64}$/.test(String(vision.modelChecksum ?? ''))
          || vision.evidenceChecksum !== checksumWithoutField(vision, 'evidenceChecksum')
        ) continue;
        const evidenceCore = {
            contractVersion: 'candlestick-vision-decision-evidence-v1',
            decisionKey: decision.decisionKey,
            symbol: decision.symbol,
            direction: decision.direction,
            decisionTimestamp: decision.decisionTimestamp,
            stateTimestamp: decision.stateTimestamp,
            availableAt: opinion.availableAt,
            stateVersion: STATE_VERSION,
            featureVectorHash: decision.featureVectorHash,
            sharpProbability: vision.sharpProbability,
            trapProbability: vision.trapProbability,
            sourceRole: 'candlestick_vision_prequential_shadow',
            modelVersion: opinion.modelVersion,
            modelChecksum: vision.modelChecksum,
            sourceEvidenceChecksum: vision.evidenceChecksum,
            pointInTimeSafe: true,
            researchOnly: true,
            executionAuthority: false
          };
        const candidate = {
          evidence: {
            ...evidenceCore,
            evidenceChecksum: createHash('sha256')
              .update(JSON.stringify(evidenceCore)).digest('hex')
          },
          availableAt,
          modelVersion: String(opinion.modelVersion ?? '')
        };
        const prior = selected.get(decision.decisionKey);
        if (!prior || candidate.availableAt > prior.availableAt
          || (candidate.availableAt === prior.availableAt
            && candidate.modelVersion > prior.modelVersion)) {
          selected.set(decision.decisionKey, candidate);
        }
      }
    }
  }
  const evidence = [...selected.values()].map((item) => item.evidence);
  return {
    status: settled.some((item) => item.status === 'fulfilled') ? 'available' : 'invalid',
    evidence,
    missingReason: evidence.length
      ? null
      : rejectedAfterDecision
        ? 'VISION_PREDICTIONS_AVAILABLE_ONLY_AFTER_DECISION'
        : 'VISION_EXACT_ACTIVE_EPISODE_DECISION_MATCH_UNAVAILABLE',
    rejectedAfterDecision
  };
}

export function isEmptyLegacyEntryQualitySnapshot(value: unknown): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const snapshot = value as Record<string, unknown>;
  const split = snapshot.splitManifest && typeof snapshot.splitManifest === 'object'
    && !Array.isArray(snapshot.splitManifest)
    ? snapshot.splitManifest as Record<string, unknown>
    : null;
  return snapshot.schemaVersion === ENTRY_QUALITY_SHADOW_CONTRACT_VERSION
    && snapshot.acceptedDecisions === 0
    && snapshot.qualifiedScopes === 0
    && Array.isArray(snapshot.scopes) && snapshot.scopes.length === 0
    && Array.isArray(snapshot.researchRanking) && snapshot.researchRanking.length === 0
    && split?.contractVersion === 'entry-quality-longitudinal-split-manifest-v1'
    && Array.isArray(split.scopes) && split.scopes.length === 0;
}

async function loadPersistedSplitManifest(): Promise<EntryQualitySplitManifest | null> {
  try {
    const raw = await readFile(entryQualityShadowPath(), 'utf8');
    if (Buffer.byteLength(raw, 'utf8') > 64 * 1024 * 1024) {
      throw new Error('ENTRY_QUALITY_SNAPSHOT_TOO_LARGE');
    }
    const snapshot = JSON.parse(raw) as Record<string, unknown>;
    if (snapshot.schemaVersion !== ENTRY_QUALITY_SHADOW_CONTRACT_VERSION) {
      throw new Error('ENTRY_QUALITY_SNAPSHOT_CONTRACT_INVALID');
    }
    const manifest = normalizedSplitManifest(
      snapshot.splitManifest as EntryQualitySplitManifest | undefined
    );
    // v1 could persist an empty pre-evidence snapshot.  It contains no frozen
    // keys, rankings or observations to preserve, so treating only that exact
    // shape as a clean bootstrap is a lossless contract migration. Any legacy
    // snapshot carrying evidence remains fail-closed.
    if (!manifest && isEmptyLegacyEntryQualitySnapshot(snapshot)) return null;
    if (!manifest) throw new Error('ENTRY_QUALITY_SPLIT_MANIFEST_INVALID');
    return manifest;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
}

export type EntryQualityShadowSuiteResult = {
  learningCanary: LearningCanaryAnalysis;
  entryQualityShadow: EntryQualityShadowSnapshot;
  tradePathQuality: TradePathQualityShadowSnapshot;
  pastTradeMemory: PastTradeMemoryShadowSnapshot;
  tradePathClassifier: TradePathClassifierSuiteResult | null;
  tradePathClassifierError: string | null;
};

/**
 * Shares the expensive experience/replay fetch with the existing analysis.
 * This runner only persists research snapshots and cannot alter a decision,
 * order, risk limit, model weight, or Demo exploration frequency.
 */
export async function runEntryQualityShadowAnalysisSuite(): Promise<EntryQualityShadowSuiteResult> {
  const configuredReplayLimit = Number.parseInt(
    process.env.ENTRY_QUALITY_SHADOW_REPLAY_LIMIT ?? '2000',
    10
  );
  const replayFetchLimit = Math.max(
    300,
    Math.min(2_000, Number.isFinite(configuredReplayLimit) ? configuredReplayLimit : 2_000)
  );
  const [experienceResult, replayResult, manifestResult] = await Promise.allSettled([
    fetchLearningCanaryExperiences(),
    fetchLearningCanaryEntryReplays(replayFetchLimit),
    loadPersistedSplitManifest()
  ]);
  if (experienceResult.status === 'rejected') throw experienceResult.reason;
  if (manifestResult.status === 'rejected') throw manifestResult.reason;
  const generatedAt = new Date().toISOString();
  const replayAvailable = replayResult.status === 'fulfilled';
  const replayValues = replayAvailable ? replayResult.value : [];
  const learningCanary = analyzeLearningCanaryExperiences(
    experienceResult.value,
    generatedAt,
    replayValues,
    replayAvailable
  );
  const [stageAResult, visionExactResult, visionAggregateResult] = await Promise.allSettled([
    loadStageAExactEvidence(experienceResult.value),
    loadVisionExactEvidence(experienceResult.value),
    loadVisionSharpTelemetry()
  ]);
  const stageA = stageAResult.status === 'fulfilled'
    ? stageAResult.value
    : {
        status: 'invalid' as const, evidence: [],
        missingReason: 'STAGEA_EXACT_PRODUCER_LOAD_FAILED', rejectedAfterDecision: 0
      };
  const visionExact = visionExactResult.status === 'fulfilled'
    ? visionExactResult.value
    : {
        status: 'invalid' as const, evidence: [],
        missingReason: 'VISION_EXACT_FEED_LOAD_FAILED', rejectedAfterDecision: 0
      };
  const vision = visionAggregateResult.status === 'fulfilled'
    ? visionAggregateResult.value
    : { status: 'invalid' as const, telemetry: [] };
  const entryQualityShadow = buildEntryQualityShadowChallenger(
    experienceResult.value,
    replayValues,
    {
      generatedAt,
      replayFeedAvailable: replayAvailable,
      entryReplayFetchLimit: replayFetchLimit,
      stageAExactEvidence: stageA.evidence,
      stageAFeedAvailable: stageA.status === 'available',
      stageAFeedMissingReason: stageA.missingReason,
      visionExactEvidence: visionExact.evidence,
      visionExactFeedAvailable: visionExact.status === 'available',
      visionExactFeedMissingReason: visionExact.missingReason,
      visionAggregateTelemetry: vision.telemetry,
      visionAggregateFeedStatus: vision.status,
      splitManifest: manifestResult.value
    }
  );
  const tradePathQuality = buildTradePathQualityShadow(
    experienceResult.value,
    { generatedAt }
  );
  const pastTradeMemory = buildPastTradeMemoryShadow(
    experienceResult.value,
    { generatedAt }
  );
  const classifierOutcome = await runTradePathClassifierShadowSuite(
    experienceResult.value,
    { generatedAt }
  ).then((result) => ({ result, error: null as string | null }))
    .catch((error: unknown) => ({
      result: null,
      error: error instanceof Error
        ? error.message : 'TRADE_PATH_CLASSIFIER_SHADOW_FAILED'
    }));
  await Promise.all([
    persistLearningCanaryAnalysis(learningCanary),
    persistEntryQualityShadowSnapshot(entryQualityShadow),
    persistTradePathQualityShadow(tradePathQuality),
    persistPastTradeMemoryShadow(pastTradeMemory)
  ]);
  return {
    learningCanary,
    entryQualityShadow,
    tradePathQuality,
    pastTradeMemory,
    tradePathClassifier: classifierOutcome.result,
    tradePathClassifierError: classifierOutcome.error
  };
}
