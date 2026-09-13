import { createHash, randomUUID } from 'node:crypto';
import { mkdir, rename, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';

export const PAST_TRADE_MEMORY_SHADOW_VERSION = 'past-trade-memory-shadow-v1' as const;
export const PAST_TRADE_PATH_TELEMETRY_VERSION = 'trade-path-telemetry-v2' as const;

const PROJECT_ROOT = path.resolve(__dirname, '../../..');
const MAX_ABSOLUTE_R = 20;
const HARD_MAX_INPUT_ROWS = 20_000;
const HARD_MAX_ROWS_PER_SCOPE = 1_000;
const HARD_MAX_SCOPES = 128;
const SNAPSHOT_BYTE_CAP = 2 * 1024 * 1024;
const SESSION_FEATURES = [
  'session_asia',
  'session_london',
  'session_new_york',
  'session_overlap'
] as const;

export type PastTradeMemorySession =
  | 'asia'
  | 'london'
  | 'london_new_york_overlap'
  | 'new_york'
  | 'off_session';

export type PastTradeMemoryOptions = {
  generatedAt?: string | Date;
  maxInputRows?: number;
  maxRowsPerScope?: number;
  minimumOutcomeSamples?: number;
  minimumOutcomeDays?: number;
  minimumUsablePathSamples?: number;
  minimumUsablePathDays?: number;
};

type NormalizedPath = {
  durationSeconds: number;
  timeToObservedPeakSeconds: number;
  timeUnderWaterSeconds: number;
  pathCoverageRatio: number;
  timeUnderWaterRatio: number;
  timePositiveRatio: number;
  totalVariationR: number;
  favorablePathEfficiency: number | null;
  netPathEfficiency: number | null;
  materialDirectionChanges: number;
  oscillationRate: number | null;
  stagnationRatio: number;
};

type NormalizedExperience = {
  experienceId: string;
  symbol: string;
  session: PastTradeMemorySession;
  direction: 'buy' | 'sell';
  decisionAt: number;
  closedAt: number;
  labelAvailableAt: number;
  realizedR: number;
  maxFavorableR: number;
  maxAdverseR: number;
  peakUnrealizedPnl: number | null;
  troughUnrealizedPnl: number | null;
  timeToExactMfeSeconds: number | null;
  timeToExactMaeSeconds: number | null;
  path: NormalizedPath | null;
  pathStatus: 'usable' | 'missing' | 'sparse' | 'invalid';
};

export type PastTradeMemoryScope = {
  scopeKey: string;
  symbol: string;
  session: PastTradeMemorySession;
  direction: 'buy' | 'sell';
  outcomeStatus: 'research_ready' | 'insufficient_evidence';
  pathStatus: 'research_ready' | 'insufficient_evidence';
  executionAllowed: false;
  evidence: {
    suppliedSamples: number;
    retainedSamples: number;
    independentOutcomeDays: number;
    usablePathSamples: number;
    independentUsablePathDays: number;
    usablePathCoverage: number;
    pathMetricSamples: {
      timeToObservedPeak: number;
      timeUnderWater: number;
      totalVariation: number;
      favorablePathEfficiency: number;
      netPathEfficiency: number;
      oscillation: number;
      stagnation: number;
    };
    periodStart: string | null;
    periodEnd: string | null;
    truncatedByScopeCap: number;
  };
  excursionMemory: {
    observedHighestFavorableR: number | null;
    observedDeepestAdverseR: number | null;
    medianFavorableR: number | null;
    p90FavorableR: number | null;
    medianAdverseMagnitudeR: number | null;
    p90AdverseMagnitudeR: number | null;
    medianRealizedR: number | null;
    winRate: number | null;
    profitFactor: number | null;
    exactPeakUnrealizedSamples: number;
    exactTroughUnrealizedSamples: number;
    observedHighestUnrealizedPnl: number | null;
    observedDeepestUnrealizedPnl: number | null;
    medianTimeToExactMfeSeconds: number | null;
    medianTimeToExactMaeSeconds: number | null;
  };
  pathMemory: {
    medianTimeToObservedPeakSeconds: number | null;
    p90TimeToObservedPeakSeconds: number | null;
    medianTimeUnderWaterSeconds: number | null;
    medianTimeUnderWaterRatio: number | null;
    p90TimeUnderWaterRatio: number | null;
    medianTimePositiveRatio: number | null;
    medianTotalVariationR: number | null;
    medianFavorablePathEfficiency: number | null;
    medianNetPathEfficiency: number | null;
    medianMaterialDirectionChanges: number | null;
    medianOscillationRate: number | null;
    medianStagnationRatio: number | null;
  };
  allowedUse: 'offline_hypothesis_generation_then_frozen_forward_evaluation';
};

export type PastTradeMemoryShadowSnapshot = {
  schemaVersion: typeof PAST_TRADE_MEMORY_SHADOW_VERSION;
  generatedAt: string;
  researchOnly: true;
  executionAllowed: false;
  promotionAuthority: false;
  automaticWeightMutation: false;
  rawExperienceRetention: false;
  sourceContract: {
    outcome: 'causal-trade-outcome-v1';
    path: typeof PAST_TRADE_PATH_TELEMETRY_VERSION;
    state: 'unified-market-v7-242-exact-decision-state';
    maturity: 'closed_demo_label_available_before_snapshot';
  };
  retention: {
    maxInputRows: number;
    maxRowsPerScope: number;
    maxScopes: typeof HARD_MAX_SCOPES;
  };
  gates: {
    minimumOutcomeSamples: number;
    minimumOutcomeDays: number;
    minimumUsablePathSamples: number;
    minimumUsablePathDays: number;
    pathRowsMustBeUsableV2: true;
  };
  suppliedRows: number;
  acceptedRows: number;
  excludedRows: number;
  exclusionReasonCounts: Record<string, number>;
  pathNonrankingReasonCounts: Record<string, number>;
  extremaNonrankingReasonCounts: Record<string, number>;
  scopes: PastTradeMemoryScope[];
  researchReadyOutcomeScopes: number;
  researchReadyPathScopes: number;
  evidenceChecksum: string;
};

const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};

const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

const timestamp = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

const boundedInteger = (
  value: unknown,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = finite(value) ? Math.trunc(value) : fallback;
  return Math.max(minimum, Math.min(maximum, parsed));
};

const rounded = (value: number, digits = 6): number =>
  Number(value.toFixed(digits));

const increment = (counts: Record<string, number>, reason: string, amount = 1): void => {
  counts[reason] = (counts[reason] ?? 0) + amount;
};

const median = (values: readonly number[]): number | null => quantile(values, .5);

function quantile(values: readonly number[], probability: number): number | null {
  if (!values.length) return null;
  const ordered = [...values].sort((left, right) => left - right);
  if (ordered.length === 1) return rounded(ordered[0]!);
  const index = Math.max(0, Math.min(1, probability)) * (ordered.length - 1);
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  if (lower === upper) return rounded(ordered[lower]!);
  const weight = index - lower;
  return rounded(ordered[lower]! * (1 - weight) + ordered[upper]! * weight);
}

function exactSession(featureNames: unknown, features: unknown): PastTradeMemorySession | null {
  if (!Array.isArray(featureNames) || !Array.isArray(features)) return null;
  if (
    featureNames.length !== 242
    || features.length !== 242
    || featureNames.some((name) => typeof name !== 'string')
    || features.some((value) => !finite(value))
    || new Set(featureNames).size !== 242
  ) return null;
  const indices = new Map((featureNames as string[]).map((name, index) => [name, index]));
  if (SESSION_FEATURES.some((name) => indices.get(name) === undefined)) return null;
  const enabled = Object.fromEntries(SESSION_FEATURES.map((name) => [
    name,
    (features as number[])[indices.get(name)!]! >= .5
  ])) as Record<(typeof SESSION_FEATURES)[number], boolean>;
  if (enabled.session_overlap) return 'london_new_york_overlap';
  const active = [
    ['asia', enabled.session_asia],
    ['london', enabled.session_london],
    ['new_york', enabled.session_new_york]
  ].filter(([, isEnabled]) => isEnabled) as Array<[PastTradeMemorySession, boolean]>;
  return active.length <= 1 ? active[0]?.[0] ?? 'off_session' : null;
}

function exactFeatureHash(row: Record<string, unknown>): boolean {
  if (!Array.isArray(row.featureNames) || !Array.isArray(row.features)) return false;
  const expected = createHash('sha256')
    .update(JSON.stringify([row.featureNames, row.features]))
    .digest('hex');
  return typeof row.featureVectorHash === 'string'
    && /^[a-f0-9]{64}$/.test(row.featureVectorHash)
    && row.featureVectorHash === expected;
}

function numberInRange(value: unknown, minimum: number, maximum: number): value is number {
  return finite(value) && value >= minimum && value <= maximum;
}

function nullableNumberInRange(value: unknown, minimum: number, maximum: number): boolean {
  return value === null || numberInRange(value, minimum, maximum);
}

function normalizePath(
  value: unknown,
  holdingDurationSeconds: number
): { path: NormalizedPath | null; status: NormalizedExperience['pathStatus'] } {
  if (value === undefined || value === null) return { path: null, status: 'missing' };
  const item = record(value);
  if (
    item.schemaVersion !== PAST_TRADE_PATH_TELEMETRY_VERSION
    || item.provenance !== 'persisted_exit_learning_observations'
  ) return { path: null, status: 'invalid' };
  if (item.pathQualityStatus === 'sparse') return { path: null, status: 'sparse' };
  if (item.pathQualityStatus !== 'usable') return { path: null, status: 'invalid' };

  const observationCount = item.observationCount;
  const durationSeconds = item.durationSeconds;
  const timeToObservedPeakSeconds = item.timeToObservedPeakSeconds;
  const timeUnderWaterSeconds = item.timeUnderWaterSeconds;
  const pathCoverageRatio = item.pathCoverageRatio;
  const timeUnderWaterRatio = item.timeUnderWaterRatio;
  const timePositiveRatio = item.timePositiveRatio;
  const totalVariationR = item.totalVariationR;
  const favorablePathEfficiency = item.favorablePathEfficiency;
  const netPathEfficiency = item.netPathEfficiency;
  const materialDirectionChanges = item.materialDirectionChanges;
  const oscillationRate = item.oscillationRate;
  const stagnationRatio = item.stagnationRatio;
  const durationToleranceSeconds = 90;
  if (
    !Number.isInteger(observationCount) || (observationCount as number) < 3
    || !numberInRange(durationSeconds, Number.EPSILON, 7 * 24 * 60 * 60)
    || durationSeconds > holdingDurationSeconds + durationToleranceSeconds
    || !numberInRange(timeToObservedPeakSeconds, 0, durationSeconds)
    || !numberInRange(timeUnderWaterSeconds, 0, durationSeconds + durationToleranceSeconds)
    || !numberInRange(pathCoverageRatio, .60, 1)
    || !numberInRange(timeUnderWaterRatio, 0, 1)
    || !numberInRange(timePositiveRatio, 0, 1)
    || timeUnderWaterRatio + timePositiveRatio > 1.000001
    || !numberInRange(totalVariationR, 0, 1_000)
    || !nullableNumberInRange(favorablePathEfficiency, 0, 1)
    || !nullableNumberInRange(netPathEfficiency, 0, 1)
    || !Number.isInteger(materialDirectionChanges)
    || (materialDirectionChanges as number) < 0
    || (materialDirectionChanges as number) > (observationCount as number) - 2
    || !nullableNumberInRange(oscillationRate, 0, 1)
    || !numberInRange(stagnationRatio, 0, 1)
  ) return { path: null, status: 'invalid' };
  return {
    status: 'usable',
    path: {
      durationSeconds,
      timeToObservedPeakSeconds,
      timeUnderWaterSeconds,
      pathCoverageRatio,
      timeUnderWaterRatio,
      timePositiveRatio,
      totalVariationR,
      favorablePathEfficiency: favorablePathEfficiency as number | null,
      netPathEfficiency: netPathEfficiency as number | null,
      materialDirectionChanges: materialDirectionChanges as number,
      oscillationRate: oscillationRate as number | null,
      stagnationRatio
    }
  };
}

function normalizeTimedExtremum(input: {
  value: unknown;
  occurredAt: unknown;
  openedAt: number;
  closedAt: number;
  kind: 'favorable' | 'adverse';
}): { value: number | null; secondsFromOpen: number | null; status: 'usable' | 'missing' | 'invalid' } {
  const amountMissing = input.value === null || input.value === undefined;
  const timeMissing = input.occurredAt === null || input.occurredAt === undefined;
  if (amountMissing && timeMissing) {
    return { value: null, secondsFromOpen: null, status: 'missing' };
  }
  const occurredAt = timestamp(input.occurredAt);
  const amountValid = input.kind === 'favorable'
    ? numberInRange(input.value, 0, 1_000_000_000)
    : numberInRange(input.value, -1_000_000_000, 0);
  if (
    !amountValid
    || !Number.isFinite(occurredAt)
    || occurredAt < input.openedAt
    || occurredAt > input.closedAt
  ) return { value: null, secondsFromOpen: null, status: 'invalid' };
  return {
    value: input.value as number,
    secondsFromOpen: Math.max(0, (occurredAt - input.openedAt) / 1_000),
    status: 'usable'
  };
}

function normalizeExperience(
  value: unknown,
  generatedAt: number
): {
  row: NormalizedExperience | null;
  reason: string;
  pathReason?: string;
  extremaReasons?: string[];
} {
  const item = record(value);
  const experienceId = typeof item.experienceId === 'string'
    ? item.experienceId.trim().slice(0, 200)
    : '';
  const signalId = typeof item.signalId === 'string'
    ? item.signalId.trim().slice(0, 200)
    : '';
  const decisionKey = typeof item.decisionKey === 'string'
    ? item.decisionKey.trim().slice(0, 200)
    : '';
  const symbol = typeof item.symbol === 'string'
    ? item.symbol.trim().toUpperCase().slice(0, 24)
    : '';
  const trainingSymbol = typeof item.trainingSymbol === 'string'
    ? item.trainingSymbol.trim().toUpperCase().slice(0, 24)
    : '';
  const direction = item.direction === 'buy' || item.direction === 'sell'
    ? item.direction
    : null;
  if (
    !experienceId
    || !signalId
    || !decisionKey
    || !/^[A-Z0-9._-]{2,24}$/.test(symbol)
    || trainingSymbol !== symbol
    || item.source !== 'demo'
    || item.strategy !== 'unified_learning_canary'
    || item.executionStatus !== 'closed'
    || item.maturity !== 'mature'
  ) return { row: null, reason: 'IDENTITY_SCOPE_OR_MATURITY_INVALID' };
  if (
    direction === null
    || item.executedAction !== (direction === 'buy' ? 1 : -1)
  ) return { row: null, reason: 'DIRECTION_ACTION_MISMATCH' };
  if (
    item.stateVersion !== 'unified-market-v7'
    || item.featureCount !== 242
    || item.trainingScopeContract !== 'single-symbol-supervised-v1'
    || typeof item.coordinatorBundleId !== 'string'
    || !item.coordinatorBundleId.trim()
    || typeof item.sourceModelVersionsHash !== 'string'
    || !/^[a-f0-9]{64}$/.test(item.sourceModelVersionsHash)
    || (item.decisionClockSource !== 'experience_decision_timestamp'
      && item.decisionClockSource !== 'signal_created_at_fallback_v1')
    || !exactFeatureHash(item)
  ) return { row: null, reason: 'DECISION_STATE_LINEAGE_INVALID' };
  const session = exactSession(item.featureNames, item.features);
  if (!session) return { row: null, reason: 'DECISION_SESSION_INVALID' };

  const stateAt = timestamp(item.stateTimestamp ?? item.timestamp);
  const decisionAt = timestamp(item.decisionTimestamp);
  const openedAt = timestamp(item.openedAt);
  const closedAt = timestamp(item.closedAt);
  const labelAvailableAt = timestamp(item.labelAvailableAt ?? item.maturedAt);
  if (
    !Number.isFinite(stateAt)
    || !Number.isFinite(decisionAt)
    || !Number.isFinite(openedAt)
    || !Number.isFinite(closedAt)
    || !Number.isFinite(labelAvailableAt)
    || stateAt > decisionAt
    || decisionAt - stateAt > 5 * 60_000
    || decisionAt > openedAt
    || openedAt > closedAt
    || closedAt > labelAvailableAt
    || labelAvailableAt > generatedAt
  ) return { row: null, reason: 'CAUSAL_CLOCK_INVALID' };

  const outcome = record(item.outcomeContract);
  const realizedR = finite(outcome.realizedR) ? outcome.realizedR : item.realizedR;
  const maxFavorableR = finite(outcome.maxFavorableR)
    ? outcome.maxFavorableR
    : item.maxFavorableR;
  const maxAdverseR = finite(outcome.maxAdverseR)
    ? outcome.maxAdverseR
    : item.maxAdverseR;
  if (
    outcome.schemaVersion !== 'causal-trade-outcome-v1'
    || timestamp(outcome.openedAt) !== openedAt
    || timestamp(outcome.closedAt) !== closedAt
    || !numberInRange(realizedR, -MAX_ABSOLUTE_R, MAX_ABSOLUTE_R)
    || !numberInRange(maxFavorableR, 0, MAX_ABSOLUTE_R)
    || !numberInRange(maxAdverseR, -MAX_ABSOLUTE_R, 0)
  ) return { row: null, reason: 'CAUSAL_OUTCOME_INVALID' };

  const holdingDurationSeconds = (closedAt - openedAt) / 1_000;
  const normalizedPath = normalizePath(item.pathTelemetry, holdingDurationSeconds);
  const favorableExtremum = normalizeTimedExtremum({
    value: item.peakUnrealizedPnl,
    occurredAt: item.maxFavorableAt,
    openedAt,
    closedAt,
    kind: 'favorable'
  });
  const adverseExtremum = normalizeTimedExtremum({
    value: item.troughUnrealizedPnl,
    occurredAt: item.maxAdverseAt,
    openedAt,
    closedAt,
    kind: 'adverse'
  });
  const extremaReasons = [
    favorableExtremum.status === 'missing'
      ? 'FAVORABLE_EXTREMUM_MISSING_NONRANKING'
      : favorableExtremum.status === 'invalid'
        ? 'FAVORABLE_EXTREMUM_INVALID_NONRANKING'
        : '',
    adverseExtremum.status === 'missing'
      ? 'ADVERSE_EXTREMUM_MISSING_NONRANKING'
      : adverseExtremum.status === 'invalid'
        ? 'ADVERSE_EXTREMUM_INVALID_NONRANKING'
        : ''
  ].filter(Boolean);
  return {
    reason: '',
    pathReason: normalizedPath.status === 'invalid'
      ? 'PATH_TELEMETRY_INVALID_NONRANKING'
      : normalizedPath.status === 'sparse'
        ? 'PATH_TELEMETRY_SPARSE_NONRANKING'
        : normalizedPath.status === 'missing'
          ? 'PATH_TELEMETRY_MISSING_NONRANKING'
          : '',
    extremaReasons,
    row: {
      experienceId,
      symbol,
      session,
      direction,
      decisionAt,
      closedAt,
      labelAvailableAt,
      realizedR,
      maxFavorableR,
      maxAdverseR,
      peakUnrealizedPnl: favorableExtremum.value,
      troughUnrealizedPnl: adverseExtremum.value,
      timeToExactMfeSeconds: favorableExtremum.secondsFromOpen,
      timeToExactMaeSeconds: adverseExtremum.secondsFromOpen,
      path: normalizedPath.path,
      pathStatus: normalizedPath.status
    }
  };
}

function nullableRounded(value: number | null): number | null {
  return value === null ? null : rounded(value);
}

function scopeSummary(
  scopeKey: string,
  suppliedRows: NormalizedExperience[],
  options: Required<Omit<PastTradeMemoryOptions, 'generatedAt' | 'maxInputRows'>>
): PastTradeMemoryScope {
  const retained = [...suppliedRows]
    .sort((left, right) =>
      left.labelAvailableAt - right.labelAvailableAt
      || left.experienceId.localeCompare(right.experienceId))
    .slice(-options.maxRowsPerScope);
  const first = retained[0]!;
  const outcomeDays = new Set(retained.map((row) =>
    new Date(row.labelAvailableAt).toISOString().slice(0, 10)));
  const pathRows = retained.filter((row): row is NormalizedExperience & { path: NormalizedPath } =>
    row.pathStatus === 'usable' && row.path !== null);
  const pathDays = new Set(pathRows.map((row) =>
    new Date(row.labelAvailableAt).toISOString().slice(0, 10)));
  const favorable = retained.map((row) => row.maxFavorableR);
  const adverse = retained.map((row) => Math.abs(row.maxAdverseR));
  const realized = retained.map((row) => row.realizedR);
  const exactPeaks = retained.flatMap((row) => finite(row.peakUnrealizedPnl)
    ? [row.peakUnrealizedPnl]
    : []);
  const exactTroughs = retained.flatMap((row) => finite(row.troughUnrealizedPnl)
    ? [row.troughUnrealizedPnl]
    : []);
  const exactMfeTimes = retained.flatMap((row) => finite(row.timeToExactMfeSeconds)
    ? [row.timeToExactMfeSeconds]
    : []);
  const exactMaeTimes = retained.flatMap((row) => finite(row.timeToExactMaeSeconds)
    ? [row.timeToExactMaeSeconds]
    : []);
  const grossProfit = realized.filter((value) => value > 0)
    .reduce((sum, value) => sum + value, 0);
  const grossLoss = Math.abs(realized.filter((value) => value < 0)
    .reduce((sum, value) => sum + value, 0));
  const pathValues = <K extends keyof NormalizedPath>(key: K): number[] =>
    pathRows.flatMap((row) => {
      const value = row.path[key];
      return finite(value) ? [value] : [];
    });
  const outcomeStatus = retained.length >= options.minimumOutcomeSamples
    && outcomeDays.size >= options.minimumOutcomeDays
    ? 'research_ready'
    : 'insufficient_evidence';
  const pathStatus = pathRows.length >= options.minimumUsablePathSamples
    && pathDays.size >= options.minimumUsablePathDays
    ? 'research_ready'
    : 'insufficient_evidence';
  return {
    scopeKey,
    symbol: first.symbol,
    session: first.session,
    direction: first.direction,
    outcomeStatus,
    pathStatus,
    executionAllowed: false,
    evidence: {
      suppliedSamples: suppliedRows.length,
      retainedSamples: retained.length,
      independentOutcomeDays: outcomeDays.size,
      usablePathSamples: pathRows.length,
      independentUsablePathDays: pathDays.size,
      usablePathCoverage: retained.length ? rounded(pathRows.length / retained.length) : 0,
      pathMetricSamples: {
        timeToObservedPeak: pathValues('timeToObservedPeakSeconds').length,
        timeUnderWater: pathValues('timeUnderWaterRatio').length,
        totalVariation: pathValues('totalVariationR').length,
        favorablePathEfficiency: pathValues('favorablePathEfficiency').length,
        netPathEfficiency: pathValues('netPathEfficiency').length,
        oscillation: pathValues('oscillationRate').length,
        stagnation: pathValues('stagnationRatio').length
      },
      periodStart: retained.length ? new Date(retained[0]!.labelAvailableAt).toISOString() : null,
      periodEnd: retained.length ? new Date(retained.at(-1)!.labelAvailableAt).toISOString() : null,
      truncatedByScopeCap: Math.max(0, suppliedRows.length - retained.length)
    },
    excursionMemory: {
      observedHighestFavorableR: favorable.length ? rounded(Math.max(...favorable)) : null,
      observedDeepestAdverseR: adverse.length ? rounded(-Math.max(...adverse)) : null,
      medianFavorableR: nullableRounded(median(favorable)),
      p90FavorableR: nullableRounded(quantile(favorable, .90)),
      medianAdverseMagnitudeR: nullableRounded(median(adverse)),
      p90AdverseMagnitudeR: nullableRounded(quantile(adverse, .90)),
      medianRealizedR: nullableRounded(median(realized)),
      winRate: realized.length
        ? rounded(realized.filter((value) => value > 0).length / realized.length)
        : null,
      profitFactor: grossLoss > Number.EPSILON ? rounded(grossProfit / grossLoss) : null,
      exactPeakUnrealizedSamples: exactPeaks.length,
      exactTroughUnrealizedSamples: exactTroughs.length,
      observedHighestUnrealizedPnl: exactPeaks.length ? rounded(Math.max(...exactPeaks)) : null,
      observedDeepestUnrealizedPnl: exactTroughs.length ? rounded(Math.min(...exactTroughs)) : null,
      medianTimeToExactMfeSeconds: nullableRounded(median(exactMfeTimes)),
      medianTimeToExactMaeSeconds: nullableRounded(median(exactMaeTimes))
    },
    pathMemory: {
      medianTimeToObservedPeakSeconds: nullableRounded(median(pathValues('timeToObservedPeakSeconds'))),
      p90TimeToObservedPeakSeconds: nullableRounded(quantile(pathValues('timeToObservedPeakSeconds'), .90)),
      medianTimeUnderWaterSeconds: nullableRounded(median(pathValues('timeUnderWaterSeconds'))),
      medianTimeUnderWaterRatio: nullableRounded(median(pathValues('timeUnderWaterRatio'))),
      p90TimeUnderWaterRatio: nullableRounded(quantile(pathValues('timeUnderWaterRatio'), .90)),
      medianTimePositiveRatio: nullableRounded(median(pathValues('timePositiveRatio'))),
      medianTotalVariationR: nullableRounded(median(pathValues('totalVariationR'))),
      medianFavorablePathEfficiency: nullableRounded(median(pathValues('favorablePathEfficiency'))),
      medianNetPathEfficiency: nullableRounded(median(pathValues('netPathEfficiency'))),
      medianMaterialDirectionChanges: nullableRounded(median(pathValues('materialDirectionChanges'))),
      medianOscillationRate: nullableRounded(median(pathValues('oscillationRate'))),
      medianStagnationRatio: nullableRounded(median(pathValues('stagnationRatio')))
    },
    allowedUse: 'offline_hypothesis_generation_then_frozen_forward_evaluation'
  };
}

/**
 * Build a compact memory of the robot's own causally-mature Demo outcomes.
 *
 * The snapshot deliberately contains no feature vectors, prices, trade IDs or
 * row-level outcomes. It cannot change a signal, order, risk limit or model
 * weight. A later challenger may consume a research-ready scope only through
 * its own frozen chronological evaluation.
 */
export function buildPastTradeMemoryShadow(
  experiences: readonly unknown[],
  options: PastTradeMemoryOptions = {}
): PastTradeMemoryShadowSnapshot {
  const generatedAt = timestamp(options.generatedAt ?? new Date());
  if (!Number.isFinite(generatedAt)) {
    throw new Error('PAST_TRADE_MEMORY_GENERATED_AT_INVALID');
  }
  const maxInputRows = boundedInteger(options.maxInputRows, 5_000, 1, HARD_MAX_INPUT_ROWS);
  const normalizedOptions = {
    maxRowsPerScope: boundedInteger(
      options.maxRowsPerScope,
      400,
      1,
      HARD_MAX_ROWS_PER_SCOPE
    ),
    minimumOutcomeSamples: boundedInteger(options.minimumOutcomeSamples, 30, 1, 1_000),
    minimumOutcomeDays: boundedInteger(options.minimumOutcomeDays, 5, 1, 365),
    minimumUsablePathSamples: boundedInteger(options.minimumUsablePathSamples, 20, 1, 1_000),
    minimumUsablePathDays: boundedInteger(options.minimumUsablePathDays, 4, 1, 365)
  };
  const exclusionReasonCounts: Record<string, number> = {};
  const pathNonrankingReasonCounts: Record<string, number> = {};
  const extremaNonrankingReasonCounts: Record<string, number> = {};
  const normalized: NormalizedExperience[] = [];

  if (experiences.length > maxInputRows) {
    increment(exclusionReasonCounts, 'INPUT_ROW_CAP_EXCEEDED', experiences.length);
  } else {
    for (const value of experiences) {
      const parsed = normalizeExperience(value, generatedAt);
      if (!parsed.row) {
        increment(exclusionReasonCounts, parsed.reason);
        continue;
      }
      if (parsed.pathReason) increment(pathNonrankingReasonCounts, parsed.pathReason);
      for (const reason of parsed.extremaReasons ?? []) {
        increment(extremaNonrankingReasonCounts, reason);
      }
      normalized.push(parsed.row);
    }
  }

  const byIdentity = new Map<string, NormalizedExperience[]>();
  for (const row of normalized) {
    const group = byIdentity.get(row.experienceId) ?? [];
    group.push(row);
    byIdentity.set(row.experienceId, group);
  }
  const uniqueRows: NormalizedExperience[] = [];
  for (const group of byIdentity.values()) {
    if (group.length !== 1) {
      increment(exclusionReasonCounts, 'DUPLICATE_EXPERIENCE_ID', group.length);
      continue;
    }
    uniqueRows.push(group[0]!);
  }

  const groups = new Map<string, NormalizedExperience[]>();
  for (const row of uniqueRows) {
    const scopeKey = `${row.symbol}|${row.session}|${row.direction}`;
    const group = groups.get(scopeKey) ?? [];
    group.push(row);
    groups.set(scopeKey, group);
  }
  const scopeEntries = [...groups.entries()].sort(([left], [right]) =>
    left.localeCompare(right));
  if (scopeEntries.length > HARD_MAX_SCOPES) {
    increment(exclusionReasonCounts, 'SCOPE_CAP_EXCEEDED', uniqueRows.length);
  }
  const scopes = scopeEntries.length > HARD_MAX_SCOPES
    ? []
    : scopeEntries.map(([scopeKey, rows]) =>
        scopeSummary(scopeKey, rows, normalizedOptions));
  const acceptedRows = scopeEntries.length > HARD_MAX_SCOPES ? 0 : uniqueRows.length;
  const checksumPayload = {
    sourceContract: {
      outcome: 'causal-trade-outcome-v1',
      path: PAST_TRADE_PATH_TELEMETRY_VERSION,
      state: 'unified-market-v7-242-exact-decision-state'
    },
    gates: normalizedOptions,
    acceptedRows,
    scopes
  };
  return {
    schemaVersion: PAST_TRADE_MEMORY_SHADOW_VERSION,
    generatedAt: new Date(generatedAt).toISOString(),
    researchOnly: true,
    executionAllowed: false,
    promotionAuthority: false,
    automaticWeightMutation: false,
    rawExperienceRetention: false,
    sourceContract: {
      outcome: 'causal-trade-outcome-v1',
      path: PAST_TRADE_PATH_TELEMETRY_VERSION,
      state: 'unified-market-v7-242-exact-decision-state',
      maturity: 'closed_demo_label_available_before_snapshot'
    },
    retention: {
      maxInputRows,
      maxRowsPerScope: normalizedOptions.maxRowsPerScope,
      maxScopes: HARD_MAX_SCOPES
    },
    gates: {
      minimumOutcomeSamples: normalizedOptions.minimumOutcomeSamples,
      minimumOutcomeDays: normalizedOptions.minimumOutcomeDays,
      minimumUsablePathSamples: normalizedOptions.minimumUsablePathSamples,
      minimumUsablePathDays: normalizedOptions.minimumUsablePathDays,
      pathRowsMustBeUsableV2: true
    },
    suppliedRows: experiences.length,
    acceptedRows,
    excludedRows: experiences.length - acceptedRows,
    exclusionReasonCounts,
    pathNonrankingReasonCounts,
    extremaNonrankingReasonCounts,
    scopes,
    researchReadyOutcomeScopes: scopes.filter((scope) =>
      scope.outcomeStatus === 'research_ready').length,
    researchReadyPathScopes: scopes.filter((scope) =>
      scope.pathStatus === 'research_ready').length,
    evidenceChecksum: createHash('sha256')
      .update(JSON.stringify(checksumPayload))
      .digest('hex')
  };
}

export const pastTradeMemoryShadowPath = (
  configured = process.env.PAST_TRADE_MEMORY_SHADOW_PATH
    ?? './storage/runtime/past-trade-memory-shadow.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

export async function persistPastTradeMemoryShadow(
  snapshot: PastTradeMemoryShadowSnapshot,
  configuredPath?: string
): Promise<void> {
  if (
    snapshot.schemaVersion !== PAST_TRADE_MEMORY_SHADOW_VERSION
    || snapshot.researchOnly !== true
    || snapshot.executionAllowed !== false
    || snapshot.promotionAuthority !== false
    || snapshot.automaticWeightMutation !== false
    || snapshot.rawExperienceRetention !== false
  ) throw new Error('PAST_TRADE_MEMORY_SHADOW_CONTRACT_INVALID');
  const target = pastTradeMemoryShadowPath(configuredPath);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  const serialized = `${JSON.stringify(snapshot)}\n`;
  if (Buffer.byteLength(serialized, 'utf8') > SNAPSHOT_BYTE_CAP) {
    throw new Error('PAST_TRADE_MEMORY_SHADOW_BYTE_CAP_EXCEEDED');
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
