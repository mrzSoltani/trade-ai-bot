import { createHash } from 'node:crypto';
import { mkdir, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fetchLearningCanaryExperiences } from './learning-canary-analysis';

export const TRADE_PATH_QUALITY_SHADOW_CONTRACT =
  'trade-path-quality-shadow-v1' as const;
export const TRADE_PATH_TELEMETRY_CONTRACT =
  'trade-path-telemetry-v2' as const;

export const TRADE_PATH_QUALITY_POLICY = Object.freeze({
  directionOpportunityMfeR: .50,
  directionFailureMaximumMfeR: .25,
  directionFailureMaeR: -.80,
  cleanEntryMaximumHalfRSeconds: 15 * 60,
  cleanEntryMaximumUnderWaterRatio: .35,
  cleanEntryMinimumFavorableEfficiency: .55,
  minimumGrindDurationSeconds: 15 * 60,
  minimumGrindHalfRSeconds: 10 * 60,
  minimumGrindFrictionSignals: 2,
  grindUnderWaterRatio: .50,
  grindOscillationRate: .35,
  grindStagnationRatio: .35,
  grindMaximumNetPathEfficiency: .30,
  minimumPathCoverageRatio: .60,
  minimumScopeSamplesForOfflineExperiment: 200,
  minimumScopeIndependentDaysForOfflineExperiment: 20,
  minimumClassSamplesForOfflineExperiment: 30,
  minimumLockedSamplesForOfflineExperiment: 40,
  minimumLockedIndependentDaysForOfflineExperiment: 4,
  maximumReportedFeatureAssociationsPerHead: 12,
  temporalSplit: 'strict_chronological_decision_day_60_20_20_v1'
} as const);

export type TradePathSession =
  | 'asia'
  | 'london'
  | 'london_new_york_overlap'
  | 'new_york'
  | 'off_session';
export type TradePathDirection = 'buy' | 'sell';

export type DirectionQualityLabel =
  | 'direction_opportunity'
  | 'direction_failure'
  | 'direction_inconclusive';

export type EntryTimingLabel =
  | 'clean_entry_path'
  | 'adverse_before_recovery'
  | 'mixed_entry_path'
  | 'not_applicable_direction_unresolved';

export type HoldingFrictionLabel =
  | 'directionally_valid_grind'
  | 'productive_slow_path'
  | 'efficient_or_normal_path'
  | 'not_applicable_direction_unresolved';

type PathTelemetry = {
  schemaVersion: typeof TRADE_PATH_TELEMETRY_CONTRACT;
  provenance: 'persisted_exit_learning_observations';
  observationCount: number;
  durationSeconds: number;
  timeToFirstPositiveSeconds: number | null;
  timeTo025RSeconds: number | null;
  timeTo05RSeconds: number | null;
  timeTo1RSeconds: number | null;
  timeUnderWaterSeconds: number;
  adverseBeforeRecovery: boolean | null;
  pathCoverageRatio: number;
  timeUnderWaterRatio: number;
  timePositiveRatio: number;
  timeToObservedPeakSeconds: number | null;
  totalVariationR: number | null;
  favorablePathEfficiency: number | null;
  netPathEfficiency: number | null;
  materialDirectionChanges: number;
  oscillationRate: number | null;
  stagnationRatio: number;
  medianObservationCadenceSeconds: number;
  observationGapsOver90Seconds: number;
  pathQualityStatus: 'usable';
};

type NormalizedTradePath = {
  experienceId: string;
  signalId: string;
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  stateTimestamp: string;
  decisionTimestamp: string;
  decisionDay: string;
  labelAvailableAt: string;
  closedAt: string;
  featureNames: string[];
  features: number[];
  featureSetHash: string;
  maxFavorableR: number;
  maxAdverseR: number;
  realizedR: number;
  barsHeld: number;
  path: PathTelemetry;
  directionQuality: DirectionQualityLabel;
  entryTiming: EntryTimingLabel;
  holdingFriction: HoldingFrictionLabel;
};

/**
 * Ephemeral, causally validated research input for downstream Shadow learners.
 * This dataset is deliberately never written by this module. It contains only
 * the immutable entry vector, its decision clock/scope, and mature labels; no
 * trade identity, realized result, extrema, exit field, or path value escapes
 * the label builder.
 */
export type TradePathQualityTrainingExample = {
  symbol: string;
  session: TradePathSession;
  direction: TradePathDirection;
  stateTimestamp: string;
  decisionTimestamp: string;
  decisionDay: string;
  labelAvailableAt: string;
  featureNames: string[];
  features: number[];
  featureSetHash: string;
  featureVectorHash: string;
  directionQuality: DirectionQualityLabel;
  entryTiming: EntryTimingLabel;
  holdingFriction: HoldingFrictionLabel;
};

export type TradePathQualityTrainingDataset = {
  contractVersion: 'trade-path-quality-training-dataset-v1';
  generatedAt: string;
  sourceContract: typeof TRADE_PATH_QUALITY_SHADOW_CONTRACT;
  suppliedRows: number;
  acceptedRows: number;
  excludedRows: number;
  exclusionReasonCounts: Record<string, number>;
  causalContract: {
    immutableEntryFeaturesOnly: true;
    matureLabelsOnly: true;
    postTradeValuesExcludedFromExamples: true;
    aggregateExtremaNeverUsedToInferEventOrder: true;
    persistenceAllowed: false;
  };
  examples: TradePathQualityTrainingExample[];
};

export type TradePathFeatureAssociation = {
  feature: string;
  positiveLabel: string;
  negativeLabel: string;
  samples: number;
  positiveSamples: number;
  negativeSamples: number;
  standardizedMeanDifference: number;
  absoluteRank: number;
  status: 'selection_partition_association_only';
  executionAuthority: false;
};

type HeadReadiness = {
  head: 'direction_quality' | 'entry_timing' | 'holding_friction';
  selectionSamples: number;
  positiveSamples: number;
  negativeSamples: number;
  associations: TradePathFeatureAssociation[];
  offlineExperimentReady: boolean;
  blockers: string[];
  modelFitted: false;
  lockedHoldoutEvaluated: false;
  executionAuthority: false;
};

export type TradePathQualityScope = {
  scopeKey: string;
  symbol: string;
  session: TradePathSession;
  samples: number;
  independentDecisionDays: number;
  periodStart: string;
  periodEnd: string;
  pathExtrema: {
    highestFavorableR: number;
    worstAdverseR: number;
    largestAdverseExcursionR: number;
    longestDurationSeconds: number;
    medianFavorableR: number;
    medianAdverseR: number;
    medianTimeUnderWaterRatio: number;
    medianTimeToHalfRSeconds: number | null;
  };
  pathMetricCoverage: {
    usableCorePaths: number;
    timeToHalfR: number;
    favorablePathEfficiency: number;
    netPathEfficiency: number;
    oscillationRate: number;
    nullMetricsNeverImputed: true;
  };
  labels: {
    directionQuality: Record<DirectionQualityLabel, number>;
    entryTiming: Record<EntryTimingLabel, number>;
    holdingFriction: Record<HoldingFrictionLabel, number>;
    directionallyValidGrindRate: number | null;
    adverseEntryRateAmongDirectionalOpportunities: number | null;
  };
  temporalSplit: {
    method: typeof TRADE_PATH_QUALITY_POLICY.temporalSplit;
    discovery: { samples: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    validation: { samples: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    lockedHoldout: { samples: number; independentDays: number; periodStart: string | null; periodEnd: string | null };
    dayOverlap: false;
    lockedHoldoutUsedForFeatureSelection: false;
    lockedHoldoutEvaluated: false;
  };
  featureContract: {
    stateVersion: 'unified-market-v7';
    featureCount: 242;
    featureSetHash: string | null;
    homogeneous: boolean;
    entryStateOnly: true;
    postTradeTargetsExcludedFromInputs: true;
  };
  classifierResearch: {
    directionQuality: HeadReadiness;
    entryTiming: HeadReadiness;
    holdingFriction: HeadReadiness;
    fittedModel: null;
    predictionOutput: null;
    retrospectiveOnly: true;
    automaticActivationAllowed: false;
    executionAuthority: false;
  };
};

export type TradePathQualityShadowSnapshot = {
  contractVersion: typeof TRADE_PATH_QUALITY_SHADOW_CONTRACT;
  generatedAt: string;
  stage: 'research_shadow';
  sourceContracts: {
    experienceFeed: 'canary-experience-feed-v2';
    tradeOutcome: 'causal-trade-outcome-v1';
    pathTelemetry: typeof TRADE_PATH_TELEMETRY_CONTRACT;
    state: 'unified-market-v7';
  };
  authority: {
    researchOnly: true;
    shadowOnly: true;
    executionAllowed: false;
    orderAuthority: false;
    riskAuthority: false;
    directionAuthority: false;
    exitAuthority: false;
    modelPromotionAuthority: false;
    automaticWeightMutation: false;
    demoTradeReductionAllowed: false;
  };
  causalContract: {
    featureClock: 'immutable_entry_state_at_or_before_decision';
    labelClock: 'mature_closed_trade_only';
    sessionSource: 'immutable_242_feature_session_flags';
    extremaSource: 'immutable_closed_trade_mfe_mae';
    pathSource: 'persisted_exit_learning_observations_only';
    aggregateExtremaNeverUsedToInferEventOrder: true;
    postTradeFieldsNeverUsedAsFeatures: true;
    unknownOrSparsePathFailsClosed: true;
  };
  labelContract: {
    version: 'trade-path-quality-labels-v1';
    directionQuality: string;
    entryTiming: string;
    holdingFriction: string;
    exitQualityExcluded: true;
  };
  policy: typeof TRADE_PATH_QUALITY_POLICY;
  summary: {
    suppliedRows: number;
    acceptedRows: number;
    excludedRows: number;
    scopes: number;
    highestFavorableR: number | null;
    worstAdverseR: number | null;
    largestAdverseExcursionR: number | null;
    directionOpportunities: number;
    directionFailures: number;
    adverseEntryPaths: number;
    directionallyValidGrinds: number;
  };
  exclusionReasonCounts: Record<string, number>;
  scopes: TradePathQualityScope[];
};

export type TradePathQualityBuildOptions = { generatedAt?: string };

const PROJECT_ROOT = path.resolve(__dirname, '../../..');
const MINUTE_MS = 60_000;
const FEATURE_COUNT = 242;
const STATE_VERSION = 'unified-market-v7';
const forbiddenFeatureName = /(^|[_.:-])(mfe|mae|realized_pnl|realized_r|r_multiple|exit_price|closed_at|bars_held|outcome_label|path_telemetry)([_.:-]|$)/i;

const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
const has = (value: Record<string, unknown>, key: string): boolean =>
  Object.prototype.hasOwnProperty.call(value, key);
const timestamp = (value: unknown): number => {
  const parsed = Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};
const rounded = (value: number, digits = 6): number =>
  Number(value.toFixed(digits));
const nullableFinite = (value: unknown): number | null | undefined =>
  value === null ? null : finite(value) ? value : undefined;
const boundedRatio = (value: unknown): value is number =>
  finite(value) && value >= 0 && value <= 1;
const median = (values: number[]): number => {
  const ordered = [...values].sort((left, right) => left - right);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[middle]!
    : (ordered[middle - 1]! + ordered[middle]!) / 2;
};
const rate = (numerator: number, denominator: number): number | null =>
  denominator > 0 ? rounded(numerator / denominator) : null;
const increment = (counts: Record<string, number>, reason: string): void => {
  counts[reason] = (counts[reason] ?? 0) + 1;
};

function sessionFromFeatures(
  names: string[],
  values: number[]
): TradePathSession | null {
  const indices = new Map(names.map((name, index) => [name, index]));
  const required = [
    'session_asia', 'session_london', 'session_new_york', 'session_overlap'
  ];
  if (required.some((name) => indices.get(name) === undefined)) return null;
  const enabled = (name: string): boolean => values[indices.get(name)!]! >= .5;
  if (enabled('session_overlap')) return 'london_new_york_overlap';
  const active = [
    ['asia', enabled('session_asia')],
    ['london', enabled('session_london')],
    ['new_york', enabled('session_new_york')]
  ].filter(([, on]) => on) as Array<[TradePathSession, boolean]>;
  return active.length > 1 ? null : active[0]?.[0] ?? 'off_session';
}

function normalizeNullableDuration(
  telemetry: Record<string, unknown>,
  key: string,
  durationSeconds: number
): number | null | undefined {
  if (!has(telemetry, key)) return undefined;
  const value = nullableFinite(telemetry[key]);
  if (value === undefined || (value !== null && (value < 0 || value > durationSeconds + 1))) {
    return undefined;
  }
  return value;
}

function normalizePathTelemetry(
  value: unknown,
  expectedDurationSeconds: number
): PathTelemetry | null {
  const item = record(value);
  const requiredKeys = [
    'schemaVersion', 'provenance', 'observationCount', 'durationSeconds',
    'timeToFirstPositiveSeconds', 'timeTo025RSeconds', 'timeTo05RSeconds',
    'timeTo1RSeconds', 'timeUnderWaterSeconds', 'adverseBeforeRecovery',
    'pathCoverageRatio', 'timeUnderWaterRatio', 'timePositiveRatio',
    'timeToObservedPeakSeconds', 'totalVariationR', 'favorablePathEfficiency',
    'netPathEfficiency', 'materialDirectionChanges', 'oscillationRate',
    'stagnationRatio', 'medianObservationCadenceSeconds',
    'observationGapsOver90Seconds', 'pathQualityStatus'
  ];
  if (requiredKeys.some((key) => !has(item, key))) return null;
  const durationSeconds = finite(item.durationSeconds) ? item.durationSeconds : Number.NaN;
  const timeToFirstPositiveSeconds = normalizeNullableDuration(
    item, 'timeToFirstPositiveSeconds', durationSeconds
  );
  const timeTo025RSeconds = normalizeNullableDuration(item, 'timeTo025RSeconds', durationSeconds);
  const timeTo05RSeconds = normalizeNullableDuration(item, 'timeTo05RSeconds', durationSeconds);
  const timeTo1RSeconds = normalizeNullableDuration(item, 'timeTo1RSeconds', durationSeconds);
  const timeToObservedPeakSeconds = normalizeNullableDuration(
    item, 'timeToObservedPeakSeconds', durationSeconds
  );
  const totalVariationR = nullableFinite(item.totalVariationR);
  const favorablePathEfficiency = nullableFinite(item.favorablePathEfficiency);
  const netPathEfficiency = nullableFinite(item.netPathEfficiency);
  const oscillationRate = nullableFinite(item.oscillationRate);
  if (
    item.schemaVersion !== TRADE_PATH_TELEMETRY_CONTRACT
    || item.provenance !== 'persisted_exit_learning_observations'
    || item.pathQualityStatus !== 'usable'
    || !Number.isSafeInteger(item.observationCount) || Number(item.observationCount) < 3
    || !finite(durationSeconds) || durationSeconds <= 0
    || Math.abs(durationSeconds - expectedDurationSeconds) > 1
    || timeToFirstPositiveSeconds === undefined
    || timeTo025RSeconds === undefined
    || timeTo05RSeconds === undefined
    || timeTo1RSeconds === undefined
    || timeToObservedPeakSeconds === undefined
    || !finite(item.timeUnderWaterSeconds)
    || item.timeUnderWaterSeconds < 0
    || item.timeUnderWaterSeconds > durationSeconds + 1
    || (item.adverseBeforeRecovery !== null
      && typeof item.adverseBeforeRecovery !== 'boolean')
    || !boundedRatio(item.pathCoverageRatio)
    || item.pathCoverageRatio < TRADE_PATH_QUALITY_POLICY.minimumPathCoverageRatio
    || !boundedRatio(item.timeUnderWaterRatio)
    || !boundedRatio(item.timePositiveRatio)
    || item.timeUnderWaterRatio + item.timePositiveRatio > 1.001
    || totalVariationR === undefined || (totalVariationR !== null && totalVariationR < 0)
    || favorablePathEfficiency === undefined
    || (favorablePathEfficiency !== null && !boundedRatio(favorablePathEfficiency))
    || netPathEfficiency === undefined
    || (netPathEfficiency !== null && !boundedRatio(netPathEfficiency))
    || !Number.isSafeInteger(item.materialDirectionChanges)
    || Number(item.materialDirectionChanges) < 0
    || oscillationRate === undefined
    || (oscillationRate !== null && !boundedRatio(oscillationRate))
    || !boundedRatio(item.stagnationRatio)
    || !finite(item.medianObservationCadenceSeconds)
    || item.medianObservationCadenceSeconds <= 0
    || !Number.isSafeInteger(item.observationGapsOver90Seconds)
    || Number(item.observationGapsOver90Seconds) < 0
  ) return null;
  return {
    schemaVersion: TRADE_PATH_TELEMETRY_CONTRACT,
    provenance: 'persisted_exit_learning_observations',
    observationCount: Number(item.observationCount),
    durationSeconds,
    timeToFirstPositiveSeconds,
    timeTo025RSeconds,
    timeTo05RSeconds,
    timeTo1RSeconds,
    timeUnderWaterSeconds: item.timeUnderWaterSeconds,
    adverseBeforeRecovery: item.adverseBeforeRecovery as boolean | null,
    pathCoverageRatio: item.pathCoverageRatio,
    timeUnderWaterRatio: item.timeUnderWaterRatio,
    timePositiveRatio: item.timePositiveRatio,
    timeToObservedPeakSeconds,
    totalVariationR,
    favorablePathEfficiency,
    netPathEfficiency,
    materialDirectionChanges: Number(item.materialDirectionChanges),
    oscillationRate,
    stagnationRatio: item.stagnationRatio,
    medianObservationCadenceSeconds: item.medianObservationCadenceSeconds,
    observationGapsOver90Seconds: Number(item.observationGapsOver90Seconds),
    pathQualityStatus: 'usable'
  };
}

function directionQuality(maxFavorableR: number, maxAdverseR: number): DirectionQualityLabel {
  if (maxFavorableR >= TRADE_PATH_QUALITY_POLICY.directionOpportunityMfeR) {
    return 'direction_opportunity';
  }
  if (
    maxFavorableR < TRADE_PATH_QUALITY_POLICY.directionFailureMaximumMfeR
    && maxAdverseR <= TRADE_PATH_QUALITY_POLICY.directionFailureMaeR
  ) return 'direction_failure';
  return 'direction_inconclusive';
}

function entryTimingLabel(
  direction: DirectionQualityLabel,
  pathTelemetry: PathTelemetry
): EntryTimingLabel {
  if (direction !== 'direction_opportunity') {
    return 'not_applicable_direction_unresolved';
  }
  if (pathTelemetry.adverseBeforeRecovery === true) {
    return 'adverse_before_recovery';
  }
  const reachedHalfRPromptly = pathTelemetry.timeTo05RSeconds !== null
    && pathTelemetry.timeTo05RSeconds
      <= TRADE_PATH_QUALITY_POLICY.cleanEntryMaximumHalfRSeconds;
  const lowUnderWater = pathTelemetry.timeUnderWaterRatio
    <= TRADE_PATH_QUALITY_POLICY.cleanEntryMaximumUnderWaterRatio;
  const efficientFavorablePath = pathTelemetry.favorablePathEfficiency !== null
    && pathTelemetry.favorablePathEfficiency
      >= TRADE_PATH_QUALITY_POLICY.cleanEntryMinimumFavorableEfficiency;
  if (
    pathTelemetry.adverseBeforeRecovery === false
    && reachedHalfRPromptly
    && lowUnderWater
  ) return 'clean_entry_path';
  if (
    pathTelemetry.adverseBeforeRecovery === null
    && reachedHalfRPromptly
    && lowUnderWater
    && efficientFavorablePath
  ) return 'clean_entry_path';
  return 'mixed_entry_path';
}

function holdingFrictionLabel(
  direction: DirectionQualityLabel,
  pathTelemetry: PathTelemetry
): HoldingFrictionLabel {
  if (direction !== 'direction_opportunity') {
    return 'not_applicable_direction_unresolved';
  }
  const longEnough = pathTelemetry.durationSeconds
    >= TRADE_PATH_QUALITY_POLICY.minimumGrindDurationSeconds;
  const halfRWasSlow = pathTelemetry.timeTo05RSeconds !== null
    && pathTelemetry.timeTo05RSeconds
      >= TRADE_PATH_QUALITY_POLICY.minimumGrindHalfRSeconds;
  const frictionSignals = [
    pathTelemetry.timeUnderWaterRatio
      >= TRADE_PATH_QUALITY_POLICY.grindUnderWaterRatio,
    pathTelemetry.oscillationRate !== null
      && pathTelemetry.oscillationRate
        >= TRADE_PATH_QUALITY_POLICY.grindOscillationRate,
    pathTelemetry.stagnationRatio
      >= TRADE_PATH_QUALITY_POLICY.grindStagnationRatio,
    pathTelemetry.netPathEfficiency !== null
      && pathTelemetry.netPathEfficiency
        <= TRADE_PATH_QUALITY_POLICY.grindMaximumNetPathEfficiency
  ].filter(Boolean).length;
  if (
    longEnough
    && halfRWasSlow
    && frictionSignals >= TRADE_PATH_QUALITY_POLICY.minimumGrindFrictionSignals
  ) return 'directionally_valid_grind';
  if (longEnough) return 'productive_slow_path';
  return 'efficient_or_normal_path';
}

function normalizeExperience(
  value: unknown,
  generatedAt: number
): { row: NormalizedTradePath | null; reason: string | null } {
  const item = record(value);
  if (
    item.source !== 'demo'
    || item.strategy !== 'unified_learning_canary'
    || item.executionStatus !== 'closed'
    || item.maturity !== 'mature'
    || item.mature !== true
  ) return { row: null, reason: 'EXPERIENCE_NOT_IMMUTABLY_MATURE' };
  const experienceId = typeof item.experienceId === 'string'
    ? item.experienceId.trim()
    : '';
  const signalId = typeof item.signalId === 'string' ? item.signalId.trim() : '';
  const symbol = typeof item.symbol === 'string' ? item.symbol.trim().toUpperCase() : '';
  const trainingSymbol = typeof item.trainingSymbol === 'string'
    ? item.trainingSymbol.trim().toUpperCase()
    : '';
  if (
    !experienceId || !signalId || !/^[A-Z0-9._-]{1,24}$/.test(symbol)
    || trainingSymbol !== symbol
  ) return { row: null, reason: 'EXPERIENCE_IDENTITY_OR_SYMBOL_SCOPE_INVALID' };
  const featureNames = Array.isArray(item.featureNames)
    ? item.featureNames.filter((name): name is string => typeof name === 'string')
    : [];
  const features = Array.isArray(item.features)
    ? item.features.filter((feature): feature is number => finite(feature))
    : [];
  if (
    item.stateVersion !== STATE_VERSION
    || item.featureCount !== FEATURE_COUNT
    || item.trainingScopeContract !== 'single-symbol-supervised-v1'
    || featureNames.length !== FEATURE_COUNT
    || features.length !== FEATURE_COUNT
    || new Set(featureNames).size !== FEATURE_COUNT
    || featureNames.some((name) => forbiddenFeatureName.test(name))
  ) return { row: null, reason: 'ENTRY_FEATURE_CONTRACT_INVALID_OR_LEAKY' };
  const computedVectorHash = createHash('sha256')
    .update(JSON.stringify([featureNames, features]))
    .digest('hex');
  if (
    item.featureVectorHash !== computedVectorHash
    || !/^[a-f0-9]{64}$/.test(String(item.sourceModelVersionsHash ?? ''))
    || typeof item.coordinatorBundleId !== 'string'
    || !item.coordinatorBundleId.trim()
  ) return { row: null, reason: 'ENTRY_FEATURE_LINEAGE_INVALID' };
  const stateAt = timestamp(item.stateTimestamp ?? item.timestamp);
  const decisionAt = timestamp(item.decisionTimestamp);
  const openedAt = timestamp(item.openedAt);
  const closedAt = timestamp(item.closedAt);
  const labelAvailableAt = timestamp(item.labelAvailableAt);
  if (
    !Number.isFinite(stateAt) || !Number.isFinite(decisionAt)
    || !Number.isFinite(openedAt) || !Number.isFinite(closedAt)
    || !Number.isFinite(labelAvailableAt)
    || stateAt > decisionAt || decisionAt - stateAt > 5 * MINUTE_MS
    || decisionAt > openedAt || openedAt > closedAt
    || closedAt > labelAvailableAt || labelAvailableAt > generatedAt
    || (item.decisionClockSource !== 'experience_decision_timestamp'
      && item.decisionClockSource !== 'signal_created_at_fallback_v1')
  ) return { row: null, reason: 'CAUSAL_ENTRY_OR_LABEL_CLOCK_INVALID' };
  if (
    item.direction !== 'buy' && item.direction !== 'sell'
  ) return { row: null, reason: 'TRADE_DIRECTION_INVALID' };
  if (item.executedAction !== (item.direction === 'buy' ? 1 : -1)) {
    return { row: null, reason: 'TRADE_DIRECTION_ACTION_MISMATCH' };
  }
  const outcome = record(item.outcomeContract);
  const maxFavorableR = finite(item.maxFavorableR) ? item.maxFavorableR : Number.NaN;
  const maxAdverseR = finite(item.maxAdverseR) ? item.maxAdverseR : Number.NaN;
  const realizedR = finite(item.realizedR)
    ? item.realizedR
    : finite(item.rMultiple) ? item.rMultiple : Number.NaN;
  const barsHeld = finite(item.barsHeld) ? Math.trunc(item.barsHeld) : Number.NaN;
  const same = (left: number, right: unknown): boolean =>
    finite(right) && Math.abs(left - right) <= 1e-6;
  if (
    outcome.schemaVersion !== 'causal-trade-outcome-v1'
    || !finite(maxFavorableR) || maxFavorableR < 0 || maxFavorableR > 1_000
    || !finite(maxAdverseR) || maxAdverseR > 0 || maxAdverseR < -1_000
    || !finite(realizedR) || realizedR < -1_000 || realizedR > 1_000
    || !Number.isSafeInteger(barsHeld) || barsHeld < 0
    || realizedR > maxFavorableR + 1e-6
    || realizedR < maxAdverseR - 1e-6
    || !same(maxFavorableR, outcome.maxFavorableR)
    || !same(maxAdverseR, outcome.maxAdverseR)
    || !same(realizedR, outcome.realizedR)
  ) return { row: null, reason: 'IMMUTABLE_TRADE_EXTREMA_OR_OUTCOME_INVALID' };
  const expectedDurationSeconds = (closedAt - openedAt) / 1_000;
  const pathTelemetry = normalizePathTelemetry(
    item.pathTelemetry,
    expectedDurationSeconds
  );
  if (!pathTelemetry) {
    return { row: null, reason: 'PATH_TELEMETRY_V2_UNAVAILABLE_OR_SPARSE' };
  }
  const session = sessionFromFeatures(featureNames, features);
  if (!session) return { row: null, reason: 'ENTRY_SESSION_FEATURES_INVALID' };
  const direction = directionQuality(maxFavorableR, maxAdverseR);
  return {
    row: {
      experienceId,
      signalId,
      symbol,
      session,
      direction: item.direction,
      stateTimestamp: new Date(stateAt).toISOString(),
      decisionTimestamp: new Date(decisionAt).toISOString(),
      decisionDay: new Date(decisionAt).toISOString().slice(0, 10),
      labelAvailableAt: new Date(labelAvailableAt).toISOString(),
      closedAt: new Date(closedAt).toISOString(),
      featureNames,
      features,
      featureSetHash: createHash('sha256')
        .update(JSON.stringify(featureNames))
        .digest('hex'),
      maxFavorableR,
      maxAdverseR,
      realizedR,
      barsHeld,
      path: pathTelemetry,
      directionQuality: direction,
      entryTiming: entryTimingLabel(direction, pathTelemetry),
      holdingFriction: holdingFrictionLabel(direction, pathTelemetry)
    },
    reason: null
  };
}

type Partition = {
  discovery: NormalizedTradePath[];
  validation: NormalizedTradePath[];
  lockedHoldout: NormalizedTradePath[];
};

function temporalPartition(rows: NormalizedTradePath[]): Partition {
  const days = [...new Set(rows.map((row) => row.decisionDay))].sort();
  const discoveryEnd = Math.floor(days.length * .60);
  const validationEnd = Math.floor(days.length * .80);
  const discoveryDays = new Set(days.slice(0, discoveryEnd));
  const validationDays = new Set(days.slice(discoveryEnd, validationEnd));
  const lockedDays = new Set(days.slice(validationEnd));
  return {
    discovery: rows.filter((row) => discoveryDays.has(row.decisionDay)),
    validation: rows.filter((row) => validationDays.has(row.decisionDay)),
    lockedHoldout: rows.filter((row) => lockedDays.has(row.decisionDay))
  };
}

function partitionSummary(rows: NormalizedTradePath[]): {
  samples: number;
  independentDays: number;
  periodStart: string | null;
  periodEnd: string | null;
} {
  const ordered = [...rows].sort((left, right) =>
    left.decisionTimestamp.localeCompare(right.decisionTimestamp)
  );
  return {
    samples: ordered.length,
    independentDays: new Set(ordered.map((row) => row.decisionDay)).size,
    periodStart: ordered[0]?.decisionTimestamp ?? null,
    periodEnd: ordered.at(-1)?.decisionTimestamp ?? null
  };
}

type BinaryTarget = { row: NormalizedTradePath; positive: boolean };

function standardizedDifference(positive: number[], negative: number[]): number {
  const mean = (values: number[]): number =>
    values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance = (values: number[], average: number): number =>
    values.length > 1
      ? values.reduce((sum, value) => sum + ((value - average) ** 2), 0)
        / (values.length - 1)
      : 0;
  const positiveMean = mean(positive);
  const negativeMean = mean(negative);
  const pooled = Math.sqrt(
    ((positive.length - 1) * variance(positive, positiveMean)
      + (negative.length - 1) * variance(negative, negativeMean))
      / Math.max(1, positive.length + negative.length - 2)
  );
  return pooled > Number.EPSILON
    ? Math.max(-10, Math.min(10, (positiveMean - negativeMean) / pooled))
    : 0;
}

function associations(
  targets: BinaryTarget[],
  positiveLabel: string,
  negativeLabel: string,
  featureSetHomogeneous: boolean
): TradePathFeatureAssociation[] {
  const positive = targets.filter((target) => target.positive);
  const negative = targets.filter((target) => !target.positive);
  if (
    !featureSetHomogeneous
    || targets.length < 20
    || positive.length < 5
    || negative.length < 5
  ) return [];
  const featureNames = targets[0]!.row.featureNames;
  return featureNames.map((feature, featureIndex) => {
    const effect = standardizedDifference(
      positive.map((target) => target.row.features[featureIndex]!),
      negative.map((target) => target.row.features[featureIndex]!)
    );
    return { feature, effect };
  }).sort((left, right) =>
    Math.abs(right.effect) - Math.abs(left.effect) || left.feature.localeCompare(right.feature)
  ).slice(0, TRADE_PATH_QUALITY_POLICY.maximumReportedFeatureAssociationsPerHead)
    .map((item, index) => ({
      feature: item.feature,
      positiveLabel,
      negativeLabel,
      samples: targets.length,
      positiveSamples: positive.length,
      negativeSamples: negative.length,
      standardizedMeanDifference: rounded(item.effect),
      absoluteRank: index + 1,
      status: 'selection_partition_association_only',
      executionAuthority: false
    }));
}

function headReadiness(
  head: HeadReadiness['head'],
  selectionRows: NormalizedTradePath[],
  lockedRows: NormalizedTradePath[],
  allIndependentDays: number,
  featureSetHomogeneous: boolean,
  targets: BinaryTarget[],
  positiveLabel: string,
  negativeLabel: string
): HeadReadiness {
  const positiveSamples = targets.filter((target) => target.positive).length;
  const negativeSamples = targets.length - positiveSamples;
  const lockedIndependentDays = new Set(lockedRows.map((row) => row.decisionDay)).size;
  const blockers: string[] = [];
  if (!featureSetHomogeneous) blockers.push('MIXED_FEATURE_SET_IN_SCOPE');
  if (selectionRows.length < TRADE_PATH_QUALITY_POLICY.minimumScopeSamplesForOfflineExperiment) {
    blockers.push('MINIMUM_SELECTION_SCOPE_SAMPLES_NOT_MET');
  }
  if (allIndependentDays < TRADE_PATH_QUALITY_POLICY.minimumScopeIndependentDaysForOfflineExperiment) {
    blockers.push('MINIMUM_INDEPENDENT_DAYS_NOT_MET');
  }
  if (
    positiveSamples < TRADE_PATH_QUALITY_POLICY.minimumClassSamplesForOfflineExperiment
    || negativeSamples < TRADE_PATH_QUALITY_POLICY.minimumClassSamplesForOfflineExperiment
  ) blockers.push('MINIMUM_BINARY_CLASS_SAMPLES_NOT_MET');
  if (lockedRows.length < TRADE_PATH_QUALITY_POLICY.minimumLockedSamplesForOfflineExperiment) {
    blockers.push('MINIMUM_LOCKED_SAMPLES_NOT_MET');
  }
  if (lockedIndependentDays < TRADE_PATH_QUALITY_POLICY.minimumLockedIndependentDaysForOfflineExperiment) {
    blockers.push('MINIMUM_LOCKED_INDEPENDENT_DAYS_NOT_MET');
  }
  return {
    head,
    selectionSamples: targets.length,
    positiveSamples,
    negativeSamples,
    associations: associations(
      targets, positiveLabel, negativeLabel, featureSetHomogeneous
    ),
    offlineExperimentReady: blockers.length === 0,
    blockers,
    modelFitted: false,
    lockedHoldoutEvaluated: false,
    executionAuthority: false
  };
}

function labelCounts<T extends string>(
  rows: NormalizedTradePath[],
  values: readonly T[],
  select: (row: NormalizedTradePath) => T
): Record<T, number> {
  const output = Object.fromEntries(values.map((value) => [value, 0])) as Record<T, number>;
  for (const row of rows) output[select(row)] += 1;
  return output;
}

function scopeAnalysis(rows: NormalizedTradePath[]): TradePathQualityScope {
  const ordered = [...rows].sort((left, right) =>
    left.decisionTimestamp.localeCompare(right.decisionTimestamp)
  );
  const symbol = ordered[0]!.symbol;
  const session = ordered[0]!.session;
  const partition = temporalPartition(ordered);
  const selectionRows = [...partition.discovery, ...partition.validation];
  const featureSetHashes = [...new Set(ordered.map((row) => row.featureSetHash))];
  const homogeneous = featureSetHashes.length === 1;
  const directionTargets: BinaryTarget[] = selectionRows.flatMap((row): BinaryTarget[] =>
    row.directionQuality === 'direction_opportunity'
      ? [{ row, positive: true }]
      : row.directionQuality === 'direction_failure'
        ? [{ row, positive: false }]
        : []
  );
  const timingTargets: BinaryTarget[] = selectionRows.flatMap((row): BinaryTarget[] =>
    row.entryTiming === 'adverse_before_recovery'
      ? [{ row, positive: true }]
      : row.entryTiming === 'clean_entry_path'
        ? [{ row, positive: false }]
        : []
  );
  const frictionTargets: BinaryTarget[] = selectionRows.flatMap((row): BinaryTarget[] =>
    row.holdingFriction === 'directionally_valid_grind'
      ? [{ row, positive: true }]
      : row.holdingFriction === 'productive_slow_path'
        || row.holdingFriction === 'efficient_or_normal_path'
        ? [{ row, positive: false }]
        : []
  );
  const independentDays = new Set(ordered.map((row) => row.decisionDay)).size;
  const directionLabels = labelCounts(ordered, [
    'direction_opportunity', 'direction_failure', 'direction_inconclusive'
  ] as const, (row) => row.directionQuality);
  const entryLabels = labelCounts(ordered, [
    'clean_entry_path', 'adverse_before_recovery', 'mixed_entry_path',
    'not_applicable_direction_unresolved'
  ] as const, (row) => row.entryTiming);
  const frictionLabels = labelCounts(ordered, [
    'directionally_valid_grind', 'productive_slow_path',
    'efficient_or_normal_path', 'not_applicable_direction_unresolved'
  ] as const, (row) => row.holdingFriction);
  const halfRTimes = ordered.flatMap((row) =>
    row.path.timeTo05RSeconds === null ? [] : [row.path.timeTo05RSeconds]
  );
  const scopeKey = `${symbol}:${session}`;
  return {
    scopeKey,
    symbol,
    session,
    samples: ordered.length,
    independentDecisionDays: independentDays,
    periodStart: ordered[0]!.decisionTimestamp,
    periodEnd: ordered.at(-1)!.decisionTimestamp,
    pathExtrema: {
      highestFavorableR: rounded(Math.max(...ordered.map((row) => row.maxFavorableR))),
      worstAdverseR: rounded(Math.min(...ordered.map((row) => row.maxAdverseR))),
      largestAdverseExcursionR: rounded(Math.max(...ordered.map((row) => -row.maxAdverseR))),
      longestDurationSeconds: rounded(Math.max(...ordered.map((row) => row.path.durationSeconds))),
      medianFavorableR: rounded(median(ordered.map((row) => row.maxFavorableR))),
      medianAdverseR: rounded(median(ordered.map((row) => row.maxAdverseR))),
      medianTimeUnderWaterRatio: rounded(median(
        ordered.map((row) => row.path.timeUnderWaterRatio)
      )),
      medianTimeToHalfRSeconds: halfRTimes.length
        ? rounded(median(halfRTimes))
        : null
    },
    pathMetricCoverage: {
      usableCorePaths: ordered.length,
      timeToHalfR: halfRTimes.length,
      favorablePathEfficiency: ordered.filter((row) =>
        row.path.favorablePathEfficiency !== null
      ).length,
      netPathEfficiency: ordered.filter((row) =>
        row.path.netPathEfficiency !== null
      ).length,
      oscillationRate: ordered.filter((row) =>
        row.path.oscillationRate !== null
      ).length,
      nullMetricsNeverImputed: true
    },
    labels: {
      directionQuality: directionLabels,
      entryTiming: entryLabels,
      holdingFriction: frictionLabels,
      directionallyValidGrindRate: rate(
        frictionLabels.directionally_valid_grind,
        directionLabels.direction_opportunity
      ),
      adverseEntryRateAmongDirectionalOpportunities: rate(
        entryLabels.adverse_before_recovery,
        directionLabels.direction_opportunity
      )
    },
    temporalSplit: {
      method: TRADE_PATH_QUALITY_POLICY.temporalSplit,
      discovery: partitionSummary(partition.discovery),
      validation: partitionSummary(partition.validation),
      lockedHoldout: partitionSummary(partition.lockedHoldout),
      dayOverlap: false,
      lockedHoldoutUsedForFeatureSelection: false,
      lockedHoldoutEvaluated: false
    },
    featureContract: {
      stateVersion: STATE_VERSION,
      featureCount: FEATURE_COUNT,
      featureSetHash: homogeneous ? featureSetHashes[0]! : null,
      homogeneous,
      entryStateOnly: true,
      postTradeTargetsExcludedFromInputs: true
    },
    classifierResearch: {
      directionQuality: headReadiness(
        'direction_quality', selectionRows, partition.lockedHoldout,
        independentDays, homogeneous, directionTargets,
        'direction_opportunity', 'direction_failure'
      ),
      entryTiming: headReadiness(
        'entry_timing', selectionRows, partition.lockedHoldout,
        independentDays, homogeneous, timingTargets,
        'adverse_before_recovery', 'clean_entry_path'
      ),
      holdingFriction: headReadiness(
        'holding_friction', selectionRows, partition.lockedHoldout,
        independentDays, homogeneous, frictionTargets,
        'directionally_valid_grind', 'non_grind_directional_path'
      ),
      fittedModel: null,
      predictionOutput: null,
      retrospectiveOnly: true,
      automaticActivationAllowed: false,
      executionAuthority: false
    }
  };
}

type NormalizedExperienceBatch = {
  generatedAtMs: number;
  accepted: NormalizedTradePath[];
  exclusionReasonCounts: Record<string, number>;
};

function normalizeExperienceBatch(
  experiences: unknown[],
  options: TradePathQualityBuildOptions
): NormalizedExperienceBatch {
  if (!Array.isArray(experiences)) {
    throw new Error('TRADE_PATH_QUALITY_EXPERIENCES_INVALID');
  }
  const generatedAt = options.generatedAt ?? new Date().toISOString();
  const generatedAtMs = timestamp(generatedAt);
  if (!Number.isFinite(generatedAtMs)) {
    throw new Error('TRADE_PATH_QUALITY_GENERATED_AT_INVALID');
  }
  const exclusionReasonCounts: Record<string, number> = {};
  const accepted: NormalizedTradePath[] = [];
  const seenExperiences = new Set<string>();
  const seenSignals = new Set<string>();
  for (const value of experiences) {
    const normalized = normalizeExperience(value, generatedAtMs);
    if (!normalized.row) {
      increment(exclusionReasonCounts, normalized.reason ?? 'ROW_INVALID');
      continue;
    }
    if (
      seenExperiences.has(normalized.row.experienceId)
      || seenSignals.has(normalized.row.signalId)
    ) {
      increment(exclusionReasonCounts, 'DUPLICATE_IMMUTABLE_TRADE_IDENTITY');
      continue;
    }
    seenExperiences.add(normalized.row.experienceId);
    seenSignals.add(normalized.row.signalId);
    accepted.push(normalized.row);
  }
  return { generatedAtMs, accepted, exclusionReasonCounts };
}

export function buildTradePathQualityTrainingDataset(
  experiences: unknown[],
  options: TradePathQualityBuildOptions = {}
): TradePathQualityTrainingDataset {
  const normalized = normalizeExperienceBatch(experiences, options);
  return {
    contractVersion: 'trade-path-quality-training-dataset-v1',
    generatedAt: new Date(normalized.generatedAtMs).toISOString(),
    sourceContract: TRADE_PATH_QUALITY_SHADOW_CONTRACT,
    suppliedRows: experiences.length,
    acceptedRows: normalized.accepted.length,
    excludedRows: experiences.length - normalized.accepted.length,
    exclusionReasonCounts: { ...normalized.exclusionReasonCounts },
    causalContract: {
      immutableEntryFeaturesOnly: true,
      matureLabelsOnly: true,
      postTradeValuesExcludedFromExamples: true,
      aggregateExtremaNeverUsedToInferEventOrder: true,
      persistenceAllowed: false
    },
    examples: normalized.accepted.map((row) => ({
      symbol: row.symbol,
      session: row.session,
      direction: row.direction,
      stateTimestamp: row.stateTimestamp,
      decisionTimestamp: row.decisionTimestamp,
      decisionDay: row.decisionDay,
      labelAvailableAt: row.labelAvailableAt,
      featureNames: [...row.featureNames],
      features: [...row.features],
      featureSetHash: row.featureSetHash,
      featureVectorHash: createHash('sha256')
        .update(JSON.stringify([row.featureNames, row.features]))
        .digest('hex'),
      directionQuality: row.directionQuality,
      entryTiming: row.entryTiming,
      holdingFriction: row.holdingFriction
    }))
  };
}

export function buildTradePathQualityShadow(
  experiences: unknown[],
  options: TradePathQualityBuildOptions = {}
): TradePathQualityShadowSnapshot {
  const normalized = normalizeExperienceBatch(experiences, options);
  const { generatedAtMs, accepted, exclusionReasonCounts } = normalized;
  const byScope = new Map<string, NormalizedTradePath[]>();
  for (const row of accepted) {
    const key = `${row.symbol}:${row.session}`;
    const group = byScope.get(key) ?? [];
    group.push(row);
    byScope.set(key, group);
  }
  const scopes = [...byScope.values()].map(scopeAnalysis)
    .sort((left, right) => left.scopeKey.localeCompare(right.scopeKey));
  return {
    contractVersion: TRADE_PATH_QUALITY_SHADOW_CONTRACT,
    generatedAt: new Date(generatedAtMs).toISOString(),
    stage: 'research_shadow',
    sourceContracts: {
      experienceFeed: 'canary-experience-feed-v2',
      tradeOutcome: 'causal-trade-outcome-v1',
      pathTelemetry: TRADE_PATH_TELEMETRY_CONTRACT,
      state: STATE_VERSION
    },
    authority: {
      researchOnly: true,
      shadowOnly: true,
      executionAllowed: false,
      orderAuthority: false,
      riskAuthority: false,
      directionAuthority: false,
      exitAuthority: false,
      modelPromotionAuthority: false,
      automaticWeightMutation: false,
      demoTradeReductionAllowed: false
    },
    causalContract: {
      featureClock: 'immutable_entry_state_at_or_before_decision',
      labelClock: 'mature_closed_trade_only',
      sessionSource: 'immutable_242_feature_session_flags',
      extremaSource: 'immutable_closed_trade_mfe_mae',
      pathSource: 'persisted_exit_learning_observations_only',
      aggregateExtremaNeverUsedToInferEventOrder: true,
      postTradeFieldsNeverUsedAsFeatures: true,
      unknownOrSparsePathFailsClosed: true
    },
    labelContract: {
      version: 'trade-path-quality-labels-v1',
      directionQuality: 'mfe_mae_only_without_exit_result',
      entryTiming: 'ordered_persisted_path_only_conditioned_on_direction_opportunity',
      holdingFriction: 'time_to_half_r_plus_underwater_oscillation_stagnation_efficiency_conditioned_on_direction_opportunity',
      exitQualityExcluded: true
    },
    policy: TRADE_PATH_QUALITY_POLICY,
    summary: {
      suppliedRows: experiences.length,
      acceptedRows: accepted.length,
      excludedRows: experiences.length - accepted.length,
      scopes: scopes.length,
      highestFavorableR: accepted.length
        ? rounded(Math.max(...accepted.map((row) => row.maxFavorableR)))
        : null,
      worstAdverseR: accepted.length
        ? rounded(Math.min(...accepted.map((row) => row.maxAdverseR)))
        : null,
      largestAdverseExcursionR: accepted.length
        ? rounded(Math.max(...accepted.map((row) => -row.maxAdverseR)))
        : null,
      directionOpportunities: accepted.filter((row) =>
        row.directionQuality === 'direction_opportunity'
      ).length,
      directionFailures: accepted.filter((row) =>
        row.directionQuality === 'direction_failure'
      ).length,
      adverseEntryPaths: accepted.filter((row) =>
        row.entryTiming === 'adverse_before_recovery'
      ).length,
      directionallyValidGrinds: accepted.filter((row) =>
        row.holdingFriction === 'directionally_valid_grind'
      ).length
    },
    exclusionReasonCounts,
    scopes
  };
}

export const tradePathQualityShadowPath = (
  configured = process.env.TRADE_PATH_QUALITY_SHADOW_PATH
    ?? './storage/runtime/trade-path-quality-shadow.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

export async function persistTradePathQualityShadow(
  snapshot: TradePathQualityShadowSnapshot,
  configuredPath?: string
): Promise<string> {
  if (
    snapshot.contractVersion !== TRADE_PATH_QUALITY_SHADOW_CONTRACT
    || snapshot.authority.researchOnly !== true
    || snapshot.authority.executionAllowed !== false
    || snapshot.authority.orderAuthority !== false
    || snapshot.authority.riskAuthority !== false
    || snapshot.authority.directionAuthority !== false
    || snapshot.authority.exitAuthority !== false
  ) throw new Error('TRADE_PATH_QUALITY_SNAPSHOT_AUTHORITY_INVALID');
  const target = tradePathQualityShadowPath(configuredPath);
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.tmp`;
  await writeFile(temporary, JSON.stringify(snapshot, null, 2), 'utf8');
  await rename(temporary, target);
  return target;
}

export async function runTradePathQualityShadow(): Promise<TradePathQualityShadowSnapshot> {
  const experiences = await fetchLearningCanaryExperiences(2_000);
  const snapshot = buildTradePathQualityShadow(experiences);
  await persistTradePathQualityShadow(snapshot);
  return snapshot;
}
