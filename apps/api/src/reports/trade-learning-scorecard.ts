import { EXIT_PATH_LABEL_CONTRACT_VERSION } from '../execution/exit-path-labeling';
import { DEMO_PROFIT_PROTECTION_POLICY_VERSION } from '../execution/demo-position-learning';

type RecordDocument = Record<string, any>;

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const average = (values: number[]): number =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
const median = (values: number[]): number | null => {
  const ordered = values.filter(Number.isFinite).sort((left, right) => left - right);
  if (!ordered.length) return null;
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[middle]!
    : (ordered[middle - 1]! + ordered[middle]!) / 2;
};
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, Number.isFinite(value) ? value : 0));
const rounded = (value: number, digits = 6): number =>
  Number.isFinite(value) ? Number(value.toFixed(digits)) : 0;
const asMillis = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : new Date(String(value ?? '')).getTime();
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

export const TRADE_FACTOR_SNAPSHOT_VERSION = 'trade-factor-snapshot-v4';
const LEGACY_TRADE_FACTOR_SNAPSHOT_VERSIONS = new Set([
  'trade-factor-snapshot-v1',
  'trade-factor-snapshot-v2',
  'trade-factor-snapshot-v3'
]);
export const EXIT_LEARNING_POLICY_VERSION = 'exit-shadow-v1';

export const tradeFactorNames = [
  'trendSupport',
  'momentumSupport',
  'momentumAccelerationSupport',
  'volumeConfirmation',
  'volumeDivergenceRisk',
  'm1VolumeIntensity',
  'm5VolumeIntensity',
  'm15VolumeIntensity',
  'h1VolumeIntensity',
  'h4VolumeIntensity',
  'd1VolumeIntensity',
  'rangeImpulseSupport',
  'crossMarketConfirmation',
  'crossMarketCoverage',
  'crossMarketDispersion',
  'spreadStress',
  'newsSupport',
  'numericEventSupport',
  'horizonAgreement',
  'volatilityLevel',
  'liquidityCostR',
  'calendarRisk',
  'confidence',
  'edgeR',
  'directionalMass',
  'conditionalConfidence',
  'triggerWeight',
  'setupWeight',
  'regimeWeight',
  'regimeTransitionRisk',
  'regimeDirectionalShift',
  'regimeVolatilityShift',
  'regimeLiquidityShift',
  'liquiditySweepSupport',
  'liquiditySweepRisk',
  'liquidityPoolSupport',
  'displacementSupport',
  'imbalanceSupport',
  'fastMovePrecursorSupport',
  'entryTimingQuality',
  'marketStructureQuality',
  'evidenceReliability',
  'evidenceConflictRisk',
  'marketTrapRiskProxy'
] as const;

type TradeFactorName = typeof tradeFactorNames[number];
const directionalFactors = new Set<TradeFactorName>([
  'trendSupport',
  'momentumSupport',
  'momentumAccelerationSupport',
  'volumeConfirmation',
  'rangeImpulseSupport',
  'crossMarketConfirmation',
  'newsSupport',
  'numericEventSupport',
  'horizonAgreement',
  'regimeDirectionalShift',
  'liquiditySweepSupport',
  'liquidityPoolSupport',
  'displacementSupport',
  'imbalanceSupport',
  'fastMovePrecursorSupport',
  'entryTimingQuality'
]);

export type TradeFactorSnapshot = {
  schemaVersion: typeof TRADE_FACTOR_SNAPSHOT_VERSION;
  direction: 'buy' | 'sell';
  factors: Partial<Record<TradeFactorName, number>>;
  policy: Record<string, number>;
  context: {
    session: string;
    newsQuality: string;
    calendarQuality: string;
    newsBlackout: boolean;
    routerRegime?: string;
    routerAdaptive?: boolean;
    economicEventPhase?: string;
    economicEventTypeId?: string | null;
    economicActualKnown?: boolean;
    regimeTransitionLevel?: string;
    regimeTransitionStatus?: string;
    marketStructureVersion?: string;
    untrustedEvidenceVersion?: string;
    evidenceStatus?: string;
    evidenceMissingInputs?: string[];
    evidenceInterpretation?: string;
  };
  contract: {
    stateVersion: string;
    labelContractVersion: string;
    bundleId: string | null;
  };
};

const safeText = (value: unknown, maximum = 120): string =>
  typeof value === 'string' ? value.trim().slice(0, maximum) : '';

/**
 * Internal requests are still treated as untrusted input. Only the small,
 * documented factor contract is persisted with a paper trade; arbitrary
 * nested objects or non-finite numbers are discarded.
 */
export function sanitizeTradeFactorSnapshot(
  value: unknown,
  direction: 'buy' | 'sell'
): TradeFactorSnapshot | null {
  if (!value || typeof value !== 'object') return null;
  const raw = value as Record<string, any>;
  if (
    raw.schemaVersion !== TRADE_FACTOR_SNAPSHOT_VERSION
    && !LEGACY_TRADE_FACTOR_SNAPSHOT_VERSIONS.has(String(raw.schemaVersion))
  ) return null;
  const rawFactors = raw.factors && typeof raw.factors === 'object' ? raw.factors : {};
  const rawPolicy = raw.policy && typeof raw.policy === 'object' ? raw.policy : {};
  const factors: Partial<Record<TradeFactorName, number>> = {};
  for (const name of tradeFactorNames) {
    const numeric = Number(rawFactors[name]);
    if (Number.isFinite(numeric)) factors[name] = Math.max(-1_000, Math.min(1_000, numeric));
  }
  if (!Object.keys(factors).length) return null;

  const policy: Record<string, number> = {};
  for (const key of [
    'minProbability',
    'minEdgeR',
    'stopAtrMultiplier',
    'minimumRiskReward',
    'candidateMassThreshold',
    'candidateConditionalThreshold',
    'candidateMarginThreshold'
  ]) {
    const numeric = Number(rawPolicy[key]);
    if (Number.isFinite(numeric)) policy[key] = Math.max(-1_000, Math.min(1_000, numeric));
  }
  const context = raw.context && typeof raw.context === 'object' ? raw.context : {};
  const contract = raw.contract && typeof raw.contract === 'object' ? raw.contract : {};
  return {
    schemaVersion: TRADE_FACTOR_SNAPSHOT_VERSION,
    direction,
    factors,
    policy,
    context: {
      session: safeText(context.session, 32) || 'unknown',
      newsQuality: safeText(context.newsQuality, 40) || 'missing',
      calendarQuality: safeText(context.calendarQuality, 40) || 'missing',
      newsBlackout: context.newsBlackout === true,
      routerRegime: safeText(context.routerRegime, 40) || 'unknown',
      routerAdaptive: context.routerAdaptive === true,
      economicEventPhase: safeText(context.economicEventPhase, 40) || 'missing',
      economicEventTypeId: safeText(context.economicEventTypeId, 160) || null,
      economicActualKnown: context.economicActualKnown === true,
      regimeTransitionLevel: safeText(context.regimeTransitionLevel, 40) || 'unknown',
      regimeTransitionStatus: safeText(context.regimeTransitionStatus, 40) || 'insufficient_history',
      marketStructureVersion: safeText(context.marketStructureVersion, 80) || 'missing',
      untrustedEvidenceVersion: safeText(context.untrustedEvidenceVersion, 80) || 'missing',
      evidenceStatus: safeText(context.evidenceStatus, 40) || 'insufficient',
      evidenceMissingInputs: Array.isArray(context.evidenceMissingInputs)
        ? context.evidenceMissingInputs
          .map((item: unknown) => safeText(item, 80))
          .filter(Boolean)
          .slice(0, 12)
        : [],
      evidenceInterpretation: safeText(context.evidenceInterpretation, 120)
        || 'observable_market_evidence_proxy_not_participant_intent'
    },
    contract: {
      stateVersion: safeText(contract.stateVersion, 80) || 'unknown',
      labelContractVersion: safeText(contract.labelContractVersion, 160) || 'unknown',
      bundleId: safeText(contract.bundleId, 180) || null
    }
  };
}

type FactorPoint = {
  value: number;
  /** Robust target selected for this factor family. */
  r: number | null;
  realizedR: number;
  directionR: number;
  timingR: number | null;
};
type ScoredFactorPoint = FactorPoint & { r: number };

export type TradePathTelemetry = {
  schemaVersion: 'trade-path-telemetry-v2';
  provenance: 'persisted_exit_learning_observations';
  observationCount: number;
  durationSeconds: number | null;
  timeToFirstPositiveSeconds: number | null;
  timeTo025RSeconds: number | null;
  timeTo05RSeconds: number | null;
  timeTo1RSeconds: number | null;
  timeUnderWaterSeconds: number | null;
  adverseBeforeRecovery: boolean | null;
  pathCoverageRatio: number | null;
  timeUnderWaterRatio: number | null;
  timePositiveRatio: number | null;
  timeToObservedPeakSeconds: number | null;
  totalVariationR: number | null;
  favorablePathEfficiency: number | null;
  netPathEfficiency: number | null;
  materialDirectionChanges: number | null;
  oscillationRate: number | null;
  stagnationRatio: number | null;
  medianObservationCadenceSeconds: number | null;
  observationGapsOver90Seconds: number;
  pathQualityStatus: 'usable' | 'sparse';
};

const asRecord = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordDocument
    : {};

/**
 * Join already-persisted minute observations to their closed trade. Nothing
 * is interpolated: a missing threshold remains null instead of becoming zero.
 */
export function enrichTradesWithPathTelemetry(
  trades: RecordDocument[],
  observations: RecordDocument[]
): RecordDocument[] {
  const byPosition = new Map<string, RecordDocument[]>();
  for (const observation of observations) {
    const positionId = safeText(observation.positionId, 200);
    if (!positionId) continue;
    const group = byPosition.get(positionId) ?? [];
    group.push(observation);
    byPosition.set(positionId, group);
  }
  return trades.map((trade) => {
    const positionId = safeText(trade.positionId, 200);
    const openedAt = asMillis(trade.openedAt);
    const closedAt = asMillis(trade.closedAt);
    const rows = (byPosition.get(positionId) ?? [])
      .flatMap((row) => {
        const observedAt = asMillis(row.observedAt);
        const currentR = typeof row.currentR === 'number' && Number.isFinite(row.currentR)
          ? row.currentR
          : null;
        return Number.isFinite(observedAt) && currentR !== null
          ? [{ observedAt, currentR }]
          : [];
      })
      .filter((row) => !Number.isFinite(openedAt) || row.observedAt >= openedAt)
      .filter((row) => !Number.isFinite(closedAt) || row.observedAt <= closedAt)
      .sort((left, right) => left.observedAt - right.observedAt);
    const durationSeconds = Number.isFinite(openedAt) && Number.isFinite(closedAt)
      ? Math.max(0, (closedAt - openedAt) / 1_000)
      : null;
    const firstHit = (threshold: number): number | null => {
      if (!Number.isFinite(openedAt)) return null;
      const row = rows.find((item) => item.currentR >= threshold);
      return row ? Math.max(0, (row.observedAt - openedAt) / 1_000) : null;
    };
    let timeUnderWaterSeconds: number | null = rows.length ? 0 : null;
    let timePositiveSeconds: number | null = rows.length ? 0 : null;
    let observedPathSeconds = 0;
    let stagnantSeconds = 0;
    let observationGapsOver90Seconds = 0;
    const cadenceSeconds: number[] = [];
    for (let index = 0; index < rows.length; index += 1) {
      const current = rows[index]!;
      const nextAt = rows[index + 1]?.observedAt
        ?? (Number.isFinite(closedAt) ? closedAt : current.observedAt);
      const rawIntervalSeconds = Math.max(0, (nextAt - current.observedAt) / 1_000);
      if (index + 1 < rows.length && rawIntervalSeconds > 0) {
        cadenceSeconds.push(rawIntervalSeconds);
      }
      if (rawIntervalSeconds > 90) observationGapsOver90Seconds += 1;
      // A missing monitor interval is unknown, not evidence that the last mark
      // persisted through the entire gap. Count at most 90 seconds per sample
      // so path coverage and time-under-water cannot be fabricated by outages.
      const knownIntervalSeconds = Math.min(90, rawIntervalSeconds);
      observedPathSeconds += knownIntervalSeconds;
      if (current.currentR <= 0 && timeUnderWaterSeconds !== null) {
        timeUnderWaterSeconds += knownIntervalSeconds;
      }
      if (current.currentR > 0 && timePositiveSeconds !== null) {
        timePositiveSeconds += knownIntervalSeconds;
      }
      const next = rows[index + 1];
      if (next && Math.abs(next.currentR - current.currentR) < .03) {
        stagnantSeconds += knownIntervalSeconds;
      }
    }
    const moves = rows.slice(1).map((row, index) => row.currentR - rows[index]!.currentR);
    const totalVariationR = moves.length
      ? moves.reduce((sum, value) => sum + Math.abs(value), 0)
      : null;
    const materialMoves = moves.filter((value) => Math.abs(value) >= .02);
    let materialDirectionChanges = 0;
    for (let index = 1; index < materialMoves.length; index += 1) {
      if (Math.sign(materialMoves[index]!) !== Math.sign(materialMoves[index - 1]!)) {
        materialDirectionChanges += 1;
      }
    }
    const peak = rows.reduce<{ observedAt: number; currentR: number } | null>(
      (best, row) => !best || row.currentR > best.currentR ? row : best,
      null
    );
    const peakIndex = peak ? rows.indexOf(peak) : -1;
    const variationToPeak = peakIndex > 0
      ? rows.slice(1, peakIndex + 1).reduce(
        (sum, row, index) => sum + Math.abs(row.currentR - rows[index]!.currentR),
        0
      )
      : null;
    const firstObservedR = rows[0]?.currentR ?? null;
    const lastObservedR = rows.at(-1)?.currentR ?? null;
    const pathCoverageRatio = durationSeconds !== null && durationSeconds > 0
      ? Math.max(0, Math.min(1, observedPathSeconds / durationSeconds))
      : null;
    const timeUnderWaterRatio = timeUnderWaterSeconds !== null && observedPathSeconds > 0
      ? Math.max(0, Math.min(1, timeUnderWaterSeconds / observedPathSeconds))
      : null;
    const timePositiveRatio = timePositiveSeconds !== null && observedPathSeconds > 0
      ? Math.max(0, Math.min(1, timePositiveSeconds / observedPathSeconds))
      : null;
    const favorablePathEfficiency = peak !== null
      && firstObservedR !== null
      && variationToPeak !== null
      && variationToPeak > Number.EPSILON
      ? Math.max(0, Math.min(1, (peak.currentR - firstObservedR) / variationToPeak))
      : null;
    const netPathEfficiency = firstObservedR !== null
      && lastObservedR !== null
      && totalVariationR !== null
      && totalVariationR > Number.EPSILON
      ? Math.max(0, Math.min(1, Math.abs(lastObservedR - firstObservedR) / totalVariationR))
      : null;
    const pathQualityStatus = rows.length >= 3
      && pathCoverageRatio !== null
      && pathCoverageRatio >= .60
      ? 'usable'
      : 'sparse';
    const firstAdverse = rows.find((item) => item.currentR <= -.25)?.observedAt;
    const firstRecovery = rows.find((item) => item.currentR >= .50)?.observedAt;
    const pathTelemetry: TradePathTelemetry = {
      schemaVersion: 'trade-path-telemetry-v2',
      provenance: 'persisted_exit_learning_observations',
      observationCount: rows.length,
      durationSeconds,
      timeToFirstPositiveSeconds: firstHit(Number.EPSILON),
      timeTo025RSeconds: firstHit(.25),
      timeTo05RSeconds: firstHit(.50),
      timeTo1RSeconds: firstHit(1),
      timeUnderWaterSeconds,
      adverseBeforeRecovery: firstAdverse === undefined || firstRecovery === undefined
        ? null
        : firstAdverse < firstRecovery,
      pathCoverageRatio: pathCoverageRatio === null ? null : rounded(pathCoverageRatio),
      timeUnderWaterRatio: timeUnderWaterRatio === null ? null : rounded(timeUnderWaterRatio),
      timePositiveRatio: timePositiveRatio === null ? null : rounded(timePositiveRatio),
      timeToObservedPeakSeconds: peak && Number.isFinite(openedAt)
        ? Math.max(0, (peak.observedAt - openedAt) / 1_000)
        : null,
      totalVariationR: totalVariationR === null ? null : rounded(totalVariationR),
      favorablePathEfficiency: favorablePathEfficiency === null
        ? null
        : rounded(favorablePathEfficiency),
      netPathEfficiency: netPathEfficiency === null ? null : rounded(netPathEfficiency),
      materialDirectionChanges: rows.length >= 2 ? materialDirectionChanges : null,
      oscillationRate: materialMoves.length >= 2
        ? rounded(materialDirectionChanges / (materialMoves.length - 1))
        : null,
      stagnationRatio: observedPathSeconds > 0
        ? rounded(Math.max(0, Math.min(1, stagnantSeconds / observedPathSeconds)))
        : null,
      medianObservationCadenceSeconds: median(cadenceSeconds),
      observationGapsOver90Seconds,
      pathQualityStatus
    };
    return { ...trade, pathTelemetry };
  });
}

type OutcomeTargets = {
  realizedR: number;
  directionR: number;
  timingR: number | null;
};

function outcomeTargets(trade: RecordDocument): OutcomeTargets {
  // Winsorization prevents one broker anomaly or oversized loss from
  // dominating a small sample. Raw R is still reported separately.
  const realizedR = clip(finite(trade.rMultiple), -2, 4);
  const mfeAvailable = typeof trade.maxFavorableR === 'number'
    && Number.isFinite(trade.maxFavorableR);
  const maeAvailable = typeof trade.maxAdverseR === 'number'
    && Number.isFinite(trade.maxAdverseR);
  const mfe = mfeAvailable ? Math.max(0, trade.maxFavorableR) : null;
  const adverse = maeAvailable ? Math.max(0, -trade.maxAdverseR) : null;
  const giveback = typeof trade.peakToExitGivebackR === 'number'
    && Number.isFinite(trade.peakToExitGivebackR)
    ? Math.max(0, trade.peakToExitGivebackR)
    : mfe !== null
      ? Math.max(0, mfe - realizedR)
      : null;
  const path = asRecord(trade.pathTelemetry);
  const durationSeconds = typeof path.durationSeconds === 'number'
    ? Math.max(0, path.durationSeconds)
    : Number.isFinite(asMillis(trade.openedAt)) && Number.isFinite(asMillis(trade.closedAt))
      ? Math.max(0, (asMillis(trade.closedAt) - asMillis(trade.openedAt)) / 1_000)
      : null;
  const durationMinutes = durationSeconds === null ? null : durationSeconds / 60;
  // Direction receives credit when the position produced a meaningful
  // favorable excursion even if later exit management gave it back.
  const directionR = mfe !== null && mfe >= .50
    ? clip(mfe, 0, 3)
    : realizedR > 0
      ? realizedR
      : -clip(Math.max(adverse ?? 0, Math.abs(realizedR)), 0, 2);
  const speedMultiplier = durationMinutes === null
    ? 1
    : 1 / (1 + Math.max(0, durationMinutes - 3) / 15);
  const adverseBeforeRecoveryPenalty = path.adverseBeforeRecovery === true ? .25 : 0;
  const timingR = mfe === null || adverse === null || giveback === null
    ? null
    : clip(
      (mfe * speedMultiplier)
        - (.65 * adverse)
        - (.35 * giveback)
        - adverseBeforeRecoveryPenalty,
      -2,
      3
    );
  return { realizedR, directionR, timingR };
}

const timingFactors = new Set<TradeFactorName>([
  'liquiditySweepSupport',
  'liquiditySweepRisk',
  'liquidityPoolSupport',
  'displacementSupport',
  'imbalanceSupport',
  'fastMovePrecursorSupport',
  'entryTimingQuality',
  'spreadStress',
  'liquidityCostR',
  'evidenceConflictRisk',
  'marketTrapRiskProxy'
]);

function factorPoint(
  trade: RecordDocument,
  name: TradeFactorName,
  value: number
): FactorPoint {
  const targets = outcomeTargets(trade);
  return {
    value,
    realizedR: targets.realizedR,
    directionR: targets.directionR,
    timingR: targets.timingR,
    r: timingFactors.has(name)
      ? targets.timingR
      : directionalFactors.has(name)
        ? targets.directionR
        : targets.realizedR
  };
}

function pearson(points: ScoredFactorPoint[]): number | null {
  if (points.length < 2) return null;
  const xMean = average(points.map((point) => point.value));
  const yMean = average(points.map((point) => point.r));
  const numerator = points.reduce(
    (sum, point) => sum + ((point.value - xMean) * (point.r - yMean)),
    0
  );
  const xSquare = points.reduce((sum, point) => sum + ((point.value - xMean) ** 2), 0);
  const ySquare = points.reduce((sum, point) => sum + ((point.r - yMean) ** 2), 0);
  const denominator = Math.sqrt(xSquare * ySquare);
  return denominator > Number.EPSILON ? numerator / denominator : null;
}

function sampleStatus(samples: number): 'insufficient' | 'preliminary' | 'reviewable' {
  if (samples < 30) return 'insufficient';
  if (samples < 100) return 'preliminary';
  return 'reviewable';
}

function factorScore(
  name: TradeFactorName,
  points: FactorPoint[]
): Record<string, unknown> {
  const usable = points.filter((point) =>
    Number.isFinite(point.value)
    && typeof point.r === 'number'
    && Number.isFinite(point.r)
  ) as ScoredFactorPoint[];
  const reliability = usable.length / (usable.length + 50);
  const targetMode = timingFactors.has(name)
    ? 'entry_timing_quality'
    : directionalFactors.has(name)
      ? 'direction_opportunity'
      : 'realized_net_r';
  if (directionalFactors.has(name)) {
    const denominator = usable.reduce((sum, point) => sum + Math.abs(point.value), 0);
    const association = denominator > Number.EPSILON
      ? usable.reduce((sum, point) => sum + (point.value * point.r), 0) / denominator
      : null;
    const aligned = usable.filter((point) => point.value > 0).map((point) => point.r);
    const opposed = usable.filter((point) => point.value < 0).map((point) => point.r);
    return {
      factor: name,
      mode: 'directional_support',
      targetMode,
      samples: usable.length,
      status: sampleStatus(usable.length),
      reliability: rounded(reliability),
      uncertainty: rounded(1 - reliability),
      associationR: nullableRounded(association),
      score: association === null ? null : rounded(association * reliability),
      realizedAssociationR: nullableRounded(weightedAssociation(usable, 'realizedR')),
      directionAssociationR: nullableRounded(weightedAssociation(usable, 'directionR')),
      timingAssociationR: nullableRounded(weightedAssociation(usable, 'timingR')),
      alignedMeanR: aligned.length ? rounded(average(aligned)) : null,
      opposedMeanR: opposed.length ? rounded(average(opposed)) : null,
      liftR: aligned.length && opposed.length
        ? rounded(average(aligned) - average(opposed))
        : null
    };
  }

  const ordered = [...usable].sort((left, right) => left.value - right.value);
  const median = ordered.length ? ordered[Math.floor((ordered.length - 1) / 2)]!.value : null;
  const low = median === null
    ? []
    : usable.filter((point) => point.value <= median).map((point) => point.r);
  const high = median === null
    ? []
    : usable.filter((point) => point.value > median).map((point) => point.r);
  const correlation = pearson(usable);
  return {
    factor: name,
    mode: 'regime_association',
    targetMode,
    samples: usable.length,
    status: sampleStatus(usable.length),
    reliability: rounded(reliability),
    uncertainty: rounded(1 - reliability),
    association: nullableRounded(correlation),
    score: correlation === null ? null : rounded(correlation * reliability),
    realizedAssociation: nullableRounded(pearson(usable.map((point) => ({ ...point, r: point.realizedR })))),
    directionAssociation: nullableRounded(pearson(usable.map((point) => ({ ...point, r: point.directionR })))),
    timingAssociation: targetCorrelation(usable, 'timingR'),
    median: nullableRounded(median),
    lowMeanR: low.length ? rounded(average(low)) : null,
    highMeanR: high.length ? rounded(average(high)) : null,
    liftR: low.length && high.length ? rounded(average(high) - average(low)) : null
  };
}

function weightedAssociation(
  points: FactorPoint[],
  target: 'realizedR' | 'directionR' | 'timingR'
): number | null {
  const usable = points.filter((point) =>
    typeof point[target] === 'number' && Number.isFinite(point[target]));
  const denominator = usable.reduce((sum, point) => sum + Math.abs(point.value), 0);
  return denominator > Number.EPSILON
    ? usable.reduce((sum, point) => sum + (point.value * Number(point[target])), 0) / denominator
    : null;
}

function nullableRounded(value: number | null): number | null {
  return value === null ? null : rounded(value);
}

function targetCorrelation(
  points: FactorPoint[],
  target: 'realizedR' | 'directionR' | 'timingR'
): number | null {
  const usable = points.flatMap((point) => {
    const value = point[target];
    return typeof value === 'number' && Number.isFinite(value)
      ? [{ ...point, r: value }]
      : [];
  });
  return usable.length >= 2 ? nullableRounded(pearson(usable)) : null;
}

function cleanSnapshot(trade: RecordDocument): TradeFactorSnapshot | null {
  const snapshot = trade.auditLineage?.factorSnapshot;
  if (!snapshot) return null;
  const sanitized = sanitizeTradeFactorSnapshot(
    snapshot,
    trade.direction === 'sell' ? 'sell' : 'buy'
  );
  if (!sanitized) return null;

  // The worker has to persist a finite numeric placeholder in its vector when
  // market-structure telemetry is absent. That placeholder is not evidence of
  // "zero trap risk". Omit it from outcome analytics so missing telemetry can
  // neither look reassuring in reports nor influence later timing weights.
  if (sanitized.context.evidenceMissingInputs?.includes('market_structure')) {
    delete sanitized.factors.marketTrapRiskProxy;
  }

  return sanitized;
}

export function buildTradeOutcomeReview(trade: RecordDocument): Record<string, unknown> {
  const snapshot = cleanSnapshot(trade);
  const path = asRecord(trade.pathTelemetry);
  const targets = outcomeTargets(trade);
  const mfe = typeof trade.maxFavorableR === 'number' && Number.isFinite(trade.maxFavorableR)
    ? Math.max(0, trade.maxFavorableR)
    : null;
  const mae = typeof trade.maxAdverseR === 'number' && Number.isFinite(trade.maxAdverseR)
    ? Math.min(0, trade.maxAdverseR)
    : null;
  const giveback = typeof trade.peakToExitGivebackR === 'number'
    && Number.isFinite(trade.peakToExitGivebackR)
    ? Math.max(0, trade.peakToExitGivebackR)
    : null;
  const durationSeconds = typeof path.durationSeconds === 'number'
    ? path.durationSeconds
    : Number.isFinite(asMillis(trade.openedAt)) && Number.isFinite(asMillis(trade.closedAt))
      ? Math.max(0, (asMillis(trade.closedAt) - asMillis(trade.openedAt)) / 1_000)
      : null;
  const timeTo05RSeconds = typeof path.timeTo05RSeconds === 'number'
    ? path.timeTo05RSeconds
    : null;
  const speedClass = timeTo05RSeconds === null
    ? mfe !== null && mfe < .50 ? 'target_not_reached' : 'unavailable'
    : timeTo05RSeconds <= 3 * 60
      ? 'fast'
      : timeTo05RSeconds <= 15 * 60
        ? 'normal'
        : 'slow';
  const directionOutcome = targets.directionR >= .25
    ? 'direction_opportunity_confirmed'
    : targets.directionR <= -.25
      ? 'direction_failed'
      : 'direction_inconclusive';
  const timingOutcome = targets.timingR === null
    ? 'entry_timing_unavailable'
    : targets.timingR >= .25
      ? 'entry_timing_efficient'
      : targets.timingR <= -.25
        ? 'entry_timing_adverse'
        : 'entry_timing_mixed';
  const exitOutcome = mfe !== null && giveback !== null && mfe >= .50 && giveback >= .30
    ? 'exit_giveback_failure'
    : mfe !== null && mfe > 0 && finite(trade.rMultiple) >= .50 * mfe
      ? 'profit_capture_effective'
      : 'no_conclusive_exit_label';
  const factors = snapshot?.factors ?? {};
  const topEntryFactors = Object.entries(factors)
    .flatMap(([factor, value]) => typeof value === 'number' && Number.isFinite(value)
      ? [{ factor, value: rounded(value) }]
      : [])
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value))
    .slice(0, 8);
  const realizedR = typeof trade.rMultiple === 'number' && Number.isFinite(trade.rMultiple)
    ? trade.rMultiple
    : null;
  return {
    tradeId: safeText(trade.tradeId, 200) || null,
    positionId: safeText(trade.positionId, 200) || null,
    symbol: safeText(trade.symbol, 24) || null,
    direction: trade.direction === 'sell' ? 'sell' : trade.direction === 'buy' ? 'buy' : null,
    source: safeText(trade.source, 20) || null,
    openedAt: Number.isFinite(asMillis(trade.openedAt)) ? new Date(asMillis(trade.openedAt)).toISOString() : null,
    closedAt: Number.isFinite(asMillis(trade.closedAt)) ? new Date(asMillis(trade.closedAt)).toISOString() : null,
    durationSeconds,
    barsHeld: typeof trade.barsHeld === 'number' && Number.isFinite(trade.barsHeld) ? trade.barsHeld : null,
    realizedR,
    robustRealizedR: targets.realizedR,
    maxFavorableR: mfe,
    maxAdverseR: mae,
    givebackR: giveback,
    profitVelocityRPerMinute: realizedR !== null && durationSeconds !== null && durationSeconds > 0
      ? rounded(realizedR / (durationSeconds / 60))
      : null,
    timeToFirstPositiveSeconds: typeof path.timeToFirstPositiveSeconds === 'number' ? path.timeToFirstPositiveSeconds : null,
    timeTo025RSeconds: typeof path.timeTo025RSeconds === 'number' ? path.timeTo025RSeconds : null,
    timeTo05RSeconds,
    timeTo1RSeconds: typeof path.timeTo1RSeconds === 'number' ? path.timeTo1RSeconds : null,
    timeUnderWaterSeconds: typeof path.timeUnderWaterSeconds === 'number' ? path.timeUnderWaterSeconds : null,
    pathCoverageRatio: typeof path.pathCoverageRatio === 'number' ? path.pathCoverageRatio : null,
    timeUnderWaterRatio: typeof path.timeUnderWaterRatio === 'number' ? path.timeUnderWaterRatio : null,
    timePositiveRatio: typeof path.timePositiveRatio === 'number' ? path.timePositiveRatio : null,
    timeToObservedPeakSeconds: typeof path.timeToObservedPeakSeconds === 'number'
      ? path.timeToObservedPeakSeconds
      : null,
    totalVariationR: typeof path.totalVariationR === 'number' ? path.totalVariationR : null,
    favorablePathEfficiency: typeof path.favorablePathEfficiency === 'number'
      ? path.favorablePathEfficiency
      : null,
    netPathEfficiency: typeof path.netPathEfficiency === 'number'
      ? path.netPathEfficiency
      : null,
    materialDirectionChanges: typeof path.materialDirectionChanges === 'number'
      ? path.materialDirectionChanges
      : null,
    oscillationRate: typeof path.oscillationRate === 'number' ? path.oscillationRate : null,
    stagnationRatio: typeof path.stagnationRatio === 'number' ? path.stagnationRatio : null,
    pathQualityStatus: path.pathQualityStatus === 'usable' ? 'usable' : 'sparse',
    speedClass,
    directionOutcome,
    timingOutcome,
    exitOutcome,
    adverseBeforeRecovery: typeof path.adverseBeforeRecovery === 'boolean'
      ? path.adverseBeforeRecovery
      : null,
    directionOpportunityScore: rounded(targets.directionR),
    entryTimingScore: targets.timingR === null ? null : rounded(targets.timingR),
    exitReason: safeText(trade.reason, 160) || null,
    liquidityContext: {
      sweepSupport: typeof factors.liquiditySweepSupport === 'number' ? rounded(factors.liquiditySweepSupport) : null,
      sweepRisk: typeof factors.liquiditySweepRisk === 'number' ? rounded(factors.liquiditySweepRisk) : null,
      poolSupport: typeof factors.liquidityPoolSupport === 'number' ? rounded(factors.liquidityPoolSupport) : null,
      displacementSupport: typeof factors.displacementSupport === 'number' ? rounded(factors.displacementSupport) : null,
      imbalanceSupport: typeof factors.imbalanceSupport === 'number' ? rounded(factors.imbalanceSupport) : null,
      fastMovePrecursorSupport: typeof factors.fastMovePrecursorSupport === 'number' ? rounded(factors.fastMovePrecursorSupport) : null,
      quality: typeof factors.marketStructureQuality === 'number' ? rounded(factors.marketStructureQuality) : null,
      interpretation: 'observable_liquidity_proxy_not_bank_intent'
    },
    untrustedEvidence: {
      reliability: typeof factors.evidenceReliability === 'number'
        ? rounded(factors.evidenceReliability)
        : null,
      conflictRisk: typeof factors.evidenceConflictRisk === 'number'
        ? rounded(factors.evidenceConflictRisk)
        : null,
      marketTrapRiskProxy: typeof factors.marketTrapRiskProxy === 'number'
        ? rounded(factors.marketTrapRiskProxy)
        : null,
      status: snapshot?.context.evidenceStatus ?? 'unavailable',
      missingInputs: snapshot?.context.evidenceMissingInputs ?? [],
      interpretation: snapshot?.context.evidenceInterpretation
        ?? 'observable_market_evidence_proxy_not_participant_intent'
    },
    topEntryFactors,
    evidence: {
      factorSnapshot: snapshot ? 'recorded' : 'unavailable',
      path: Number(path.observationCount ?? 0) > 0 ? 'derived_from_persisted_observations' : 'unavailable',
      pathObservations: typeof path.observationCount === 'number' ? path.observationCount : 0,
      pathContractVersion: safeText(path.schemaVersion, 80) || null
    }
  };
}

function cohortPerformance(
  key: string,
  trades: RecordDocument[]
): Record<string, unknown> {
  const rawReturns = trades.flatMap((trade) =>
    typeof trade.rMultiple === 'number' && Number.isFinite(trade.rMultiple)
      ? [trade.rMultiple]
      : []);
  const wins = rawReturns.filter((value) => value > 0);
  const losses = rawReturns.filter((value) => value < 0);
  const grossProfit = wins.reduce((sum, value) => sum + value, 0);
  const grossLoss = Math.abs(losses.reduce((sum, value) => sum + value, 0));
  return {
    key,
    samples: rawReturns.length,
    meanR: rawReturns.length ? rounded(average(rawReturns)) : null,
    medianR: median(rawReturns) === null ? null : rounded(median(rawReturns)!),
    winRate: rawReturns.length ? rounded(wins.length / rawReturns.length) : null,
    profitFactor: grossLoss > Number.EPSILON ? rounded(grossProfit / grossLoss) : null
  };
}

function outcomeSummary(trades: RecordDocument[]): Record<string, unknown> {
  const reviews = trades.map(buildTradeOutcomeReview);
  const countBy = (field: string): Record<string, number> => reviews.reduce<Record<string, number>>((output, review) => {
    const key = safeText(review[field], 80) || 'unavailable';
    output[key] = (output[key] ?? 0) + 1;
    return output;
  }, {});
  const numeric = (field: string): number[] => reviews.flatMap((review) =>
    typeof review[field] === 'number' && Number.isFinite(review[field])
      ? [review[field] as number]
      : []);
  const durationValues = numeric('durationSeconds');
  const timeTo05Values = numeric('timeTo05RSeconds');
  const velocities = numeric('profitVelocityRPerMinute');
  return {
    source: 'closed_demo_and_paper_trades_plus_persisted_path_observations',
    samples: reviews.length,
    directionOutcomes: countBy('directionOutcome'),
    timingOutcomes: countBy('timingOutcome'),
    exitOutcomes: countBy('exitOutcome'),
    speedClasses: countBy('speedClass'),
    adverseBeforeRecovery: reviews.filter((review) => review.adverseBeforeRecovery === true).length,
    medianDurationSeconds: median(durationValues) === null ? null : rounded(median(durationValues)!),
    medianTimeTo05RSeconds: median(timeTo05Values) === null ? null : rounded(median(timeTo05Values)!),
    meanProfitVelocityRPerMinute: velocities.length ? rounded(average(velocities)) : null
  };
}

function cohortSummary(trades: RecordDocument[], field: 'lane' | 'symbol' | 'bundle' | 'session'): Record<string, unknown>[] {
  const groups = new Map<string, number[]>();
  for (const trade of trades) {
    const snapshot = cleanSnapshot(trade);
    if (!snapshot) continue;
    const key = field === 'lane'
      ? safeText(trade.auditLineage?.lane, 80) || 'unknown'
      : field === 'session'
        ? snapshot.context.session || 'unknown'
      : field === 'bundle'
        ? snapshot.contract.bundleId ?? 'no_bundle'
        : safeText(trade.symbol, 24) || 'unknown';
    const values = groups.get(key) ?? [];
    values.push(finite(trade.rMultiple));
    groups.set(key, values);
  }
  return [...groups.entries()]
    .map(([key, values]) => ({
      key,
      samples: values.length,
      meanR: rounded(average(values)),
      winRate: rounded(values.filter((value) => value > 0).length / Math.max(1, values.length))
    }))
    .sort((left, right) => right.samples - left.samples)
    .slice(0, 12);
}

function sessionFactorScorecards(trades: RecordDocument[]): Record<string, unknown>[] {
  const groups = new Map<string, RecordDocument[]>();
  for (const trade of trades) {
    const snapshot = cleanSnapshot(trade);
    if (!snapshot) continue;
    const key = snapshot.context.session || 'unknown';
    const values = groups.get(key) ?? [];
    values.push(trade);
    groups.set(key, values);
  }
  return [...groups.entries()].map(([session, values]) => ({
    session,
    samples: values.length,
    independentDays: new Set(values.flatMap((trade) => {
      const timestamp = asMillis(trade.closedAt);
      return Number.isFinite(timestamp)
        ? [new Date(timestamp).toISOString().slice(0, 10)]
        : [];
    })).size,
    status: sampleStatus(values.length),
    // These are bounded, shrinkage-adjusted associations. They are evidence
    // for review/calibration, not permission to mutate execution thresholds.
    factors: tradeFactorNames.map((name) => factorScore(
      name,
      values.flatMap((trade) => {
        const snapshot = cleanSnapshot(trade);
        const value = snapshot?.factors[name];
        return typeof value === 'number'
          ? [factorPoint(trade, name, value)]
          : [];
      })
    )).sort((left, right) =>
      Math.abs(finite(right.score)) - Math.abs(finite(left.score))
    )
  })).sort((left, right) => right.samples - left.samples);
}

function symbolSessionFactorScorecards(
  trades: RecordDocument[]
): Record<string, unknown>[] {
  const groups = new Map<string, RecordDocument[]>();
  for (const trade of trades) {
    const snapshot = cleanSnapshot(trade);
    const symbol = safeText(trade.symbol, 24).toUpperCase();
    if (!snapshot || !symbol) continue;
    const session = snapshot.context.session || 'unknown';
    const key = `${symbol}\u001f${session}`;
    const values = groups.get(key) ?? [];
    values.push(trade);
    groups.set(key, values);
  }
  return [...groups.entries()].map(([key, values]) => {
    const [symbol, session] = key.split('\u001f');
    return {
      symbol,
      session,
      samples: values.length,
      independentDays: new Set(values.flatMap((trade) => {
        const timestamp = asMillis(trade.closedAt);
        return Number.isFinite(timestamp)
          ? [new Date(timestamp).toISOString().slice(0, 10)]
          : [];
      })).size,
      status: sampleStatus(values.length),
      factors: tradeFactorNames.map((name) => factorScore(
        name,
        values.flatMap((trade) => {
          const snapshot = cleanSnapshot(trade);
          const value = snapshot?.factors[name];
          return typeof value === 'number'
            ? [factorPoint(trade, name, value)]
            : [];
        })
      )).sort((left, right) =>
        Math.abs(finite(right.score)) - Math.abs(finite(left.score))
      )
    };
  }).sort((left, right) => right.samples - left.samples);
}

function scoreWindow(
  key: 'daily' | 'weekly' | 'monthly',
  hours: number,
  trades: RecordDocument[],
  now: Date
): Record<string, unknown> {
  const cutoff = now.getTime() - (hours * 60 * 60 * 1_000);
  const inWindow = trades.filter((trade) => {
    const closedAt = asMillis(trade.closedAt);
    return Number.isFinite(closedAt) && closedAt >= cutoff && closedAt <= now.getTime();
  });
  const snapshotEligible = inWindow.filter((trade) => cleanSnapshot(trade));
  const eligible = snapshotEligible.filter((trade) =>
    typeof trade.rMultiple === 'number' && Number.isFinite(trade.rMultiple));
  const returns = eligible.map((trade) => finite(trade.rMultiple));
  const factors = tradeFactorNames
    .map((name) => factorScore(name, eligible.flatMap((trade) => {
      const snapshot = cleanSnapshot(trade);
      const value = snapshot?.factors[name];
      return typeof value === 'number'
        ? [factorPoint(trade, name, value)]
        : [];
    })))
    .sort((left, right) =>
      Math.abs(finite(right.score)) - Math.abs(finite(left.score))
    );
  return {
    key,
    hours,
    from: new Date(cutoff).toISOString(),
    to: now.toISOString(),
    closedTrades: inWindow.length,
    eligibleTrades: eligible.length,
    excludedWithoutSnapshot: inWindow.length - snapshotEligible.length,
    excludedWithoutUsableOutcome: snapshotEligible.length - eligible.length,
    status: sampleStatus(eligible.length),
    meanR: returns.length ? rounded(average(returns)) : null,
    winRate: returns.length
      ? rounded(returns.filter((value) => value > 0).length / returns.length)
      : null,
    factors
  };
}

export function buildTradeLearningScorecards(
  trades: RecordDocument[],
  now = new Date()
): Record<string, unknown> {
  const validNow = Number.isFinite(now.getTime()) ? now : new Date();
  const snapshotEligibleTrades = trades.filter((trade) => cleanSnapshot(trade));
  const eligibleTrades = snapshotEligibleTrades.filter((trade) =>
    typeof trade.rMultiple === 'number' && Number.isFinite(trade.rMultiple));
  const monthlyCutoff = validNow.getTime() - (30 * 24 * 60 * 60 * 1_000);
  const monthly = eligibleTrades.filter((trade) => asMillis(trade.closedAt) >= monthlyCutoff);
  const holdingBuckets = new Map<string, RecordDocument[]>();
  const exitReasons = new Map<string, RecordDocument[]>();
  for (const trade of monthly) {
    const bars = typeof trade.barsHeld === 'number' && Number.isFinite(trade.barsHeld)
      ? Math.max(0, Math.trunc(trade.barsHeld))
      : null;
    const holdingKey = bars === null
      ? 'unavailable'
      : bars <= 3
        ? '0_3_bars'
        : bars <= 15
          ? '4_15_bars'
          : bars <= 30
            ? '16_30_bars'
            : 'over_30_bars';
    const holdingRows = holdingBuckets.get(holdingKey) ?? [];
    holdingRows.push(trade);
    holdingBuckets.set(holdingKey, holdingRows);
    const exitKey = safeText(trade.reason, 80) || 'unavailable';
    const exitRows = exitReasons.get(exitKey) ?? [];
    exitRows.push(trade);
    exitReasons.set(exitKey, exitRows);
  }
  return {
    schemaVersion: 'trade-learning-scorecards-v4',
    generatedAt: validNow.toISOString(),
    method: 'prequential_robust_association_not_causal',
    automationPolicy: 'threshold_mutation_disabled_bounded_probability_calibration_after_evidence_gate',
    robustPolicy: {
      realizedRWinsorization: { minimum: -2, maximum: 4 },
      directionAndExitSeparated: true,
      timingFactorsUseEntryTimingTarget: true,
      singleTradeCannotBypassCalibrationCaps: true
    },
    calibrationPolicy: {
      minimumTradesPerSession: 100,
      minimumIndependentDays: 5,
      adaptiveShare: .10,
      maximumConditionalProbabilityShift: .04,
      directionalMassPreserved: true
    },
    eligibleTrades: eligibleTrades.length,
    excludedWithoutSnapshot: trades.length - snapshotEligibleTrades.length,
    excludedWithoutUsableOutcome: snapshotEligibleTrades.length - eligibleTrades.length,
    minimumSamples: { preliminary: 30, reviewable: 100 },
    windows: {
      daily: scoreWindow('daily', 24, trades, validNow),
      weekly: scoreWindow('weekly', 7 * 24, trades, validNow),
      monthly: scoreWindow('monthly', 30 * 24, trades, validNow)
    },
    monthlyCohorts: {
      lanes: cohortSummary(monthly, 'lane'),
      symbols: cohortSummary(monthly, 'symbol'),
      bundles: cohortSummary(monthly, 'bundle'),
      sessions: cohortSummary(monthly, 'session'),
      holdingBuckets: [...holdingBuckets.entries()]
        .map(([key, rows]) => cohortPerformance(key, rows))
        .sort((left, right) => finite(right.samples) - finite(left.samples)),
      exitReasons: [...exitReasons.entries()]
        .map(([key, rows]) => cohortPerformance(key, rows))
        .sort((left, right) => finite(right.samples) - finite(left.samples))
    },
    monthlySessionFactors: sessionFactorScorecards(monthly),
    monthlySymbolSessionFactors: symbolSessionFactorScorecards(monthly),
    outcomeAttribution: outcomeSummary(eligibleTrades),
    recentTradeReviews: eligibleTrades.slice(-12).reverse().map(buildTradeOutcomeReview)
  };
}

export function buildExitLearningSummary(
  observations: RecordDocument[]
): Record<string, unknown> {
  const policyVersion = (row: RecordDocument): string =>
    typeof row.policyVersion === 'string' && row.policyVersion.trim()
      ? row.policyVersion.trim()
      : 'unversioned';
  const policyCohorts = [...new Set(observations.map(policyVersion))]
    .sort()
    .map((version) => {
      const cohort = observations.filter((row) => policyVersion(row) === version);
      const matured = cohort.filter((row) =>
        row.maturity === 'matured'
        && row.labelContractVersion === EXIT_PATH_LABEL_CONTRACT_VERSION);
      return {
        policyVersion: version,
        active: version === DEMO_PROFIT_PROTECTION_POLICY_VERSION,
        observations: cohort.length,
        pendingObservations: cohort.filter((row) => row.maturity === 'pending').length,
        maturedObservations: matured.length,
        distinctMaturedPositions: new Set(matured
          .map((row) => String(row.positionId ?? ''))
          .filter(Boolean)).size,
        shadowRecommendations: matured.filter((row) => row.recommendation !== 'hold').length
      };
    });
  const activeObservations = observations.filter((row) =>
    policyVersion(row) === DEMO_PROFIT_PROTECTION_POLICY_VERSION);
  const pending = activeObservations.filter((row) => row.maturity === 'pending');
  const matured = activeObservations.filter((row) =>
    row.maturity === 'matured'
    && row.labelContractVersion === EXIT_PATH_LABEL_CONTRACT_VERSION);
  const legacyMatured = activeObservations.filter((row) =>
    row.maturity === 'matured'
    && row.labelContractVersion !== EXIT_PATH_LABEL_CONTRACT_VERSION);
  const recommendations = matured.filter((row) => row.recommendation !== 'hold');
  const exitNow = recommendations.filter((row) => row.label === 'exit_now');
  const harmful = recommendations.filter((row) => row.label === 'hold');
  const distinctPositions = new Set(matured.map((row) => String(row.positionId ?? '')).filter(Boolean));
  const labelCounts = {
    exitNow: matured.filter((row) => row.label === 'exit_now').length,
    hold: matured.filter((row) => row.label === 'hold').length,
    indifferent: matured.filter((row) => row.label === 'indifferent').length
  };
  const advantages = recommendations
    .map((row) => finite(row.exitAdvantageR, Number.NaN))
    .filter(Number.isFinite);
  // Raw replay volume is not training readiness. Match the v5 dataset's
  // cost-complete profit-protection cohort so a large historical backfill
  // cannot make the UI claim readiness while most positions never reached a
  // state where trailing/profit protection was applicable.
  const trainingCohort = matured.filter((row) => {
    if (!['demo', 'historical_paper_replay'].includes(String(row.source))) return false;
    if (row.transactionCostEstimateComplete !== true) return false;
    const exitNowNetR = finite(row.hypotheticalExitR, finite(row.currentR));
    const executionBufferR = Math.max(0, finite(row.executionCostR)) + .05;
    return finite(row.maxFavorableR) >= .75 && exitNowNetR > executionBufferR;
  });
  const trainingPositions = new Set(trainingCohort
    .map((row) => String(row.positionId ?? ''))
    .filter(Boolean));
  const trainingAvailabilityMinuteGroups = new Set(trainingCohort.map((row) => {
    const available = row.maturedAt instanceof Date
      ? row.maturedAt
      : new Date(String(row.maturedAt ?? ''));
    return Number.isFinite(available.getTime())
      ? available.toISOString().slice(0, 16)
      : 'invalid';
  })).size;
  const trainingExitNow = trainingCohort.filter((row) => row.label === 'exit_now').length;
  const trainingDefer = trainingCohort.length - trainingExitNow;
  const trainingReady = trainingCohort.length >= 1_000
    && trainingPositions.size >= 100
    && trainingAvailabilityMinuteGroups >= 80
    && trainingExitNow >= 50
    && trainingDefer >= 50;
  return {
    schemaVersion: 'exit-learning-summary-v3',
    policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION,
    cohortPolicy: 'exact_policy_version_no_cross_policy_aggregation',
    policyCohorts,
    differentPolicyObservationsExcluded: observations.length - activeObservations.length,
    labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
    mode: 'shadow_recommendation_only',
    pendingObservations: pending.length,
    maturedObservations: matured.length,
    legacyMaturedObservationsExcluded: legacyMatured.length,
    distinctMaturedPositions: distinctPositions.size,
    shadowRecommendations: recommendations.length,
    recommendationPrecision: recommendations.length
      ? rounded(exitNow.length / recommendations.length)
      : null,
    harmfulRecommendationRate: recommendations.length
      ? rounded(harmful.length / recommendations.length)
      : null,
    meanExitAdvantageR: advantages.length ? rounded(average(advantages)) : null,
    labels: labelCounts,
    historicalReplayObservations: matured.filter((row) =>
      row.source === 'historical_paper_replay').length,
    trainingEligibleObservations: trainingCohort.length,
    trainingEligiblePositions: trainingPositions.size,
    trainingAvailabilityMinuteGroups,
    trainingEligibleLabels: {
      exitNow: trainingExitNow,
      defer: trainingDefer
    },
    trainingReady,
    trainingRequirements: {
      eligibleObservations: 1_000,
      distinctPositions: 100,
      availabilityMinuteGroups: 80,
      exitNowLabels: 50,
      deferLabels: 50
    },
    deploymentPolicy: 'purged_walk_forward_and_cost_aware_baseline_required_before_activation'
  };
}
