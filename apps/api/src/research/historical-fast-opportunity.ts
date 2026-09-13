import {
  classifyFastImpulse,
  costAwareImpulseDistance,
  FAST_IMPULSE_LABEL_CONTRACT_VERSION,
  labelFirstPassage,
  type FastImpulseResult
} from './execution-labels';

export const FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION =
  'historical-fast-opportunity-census-pit-v1' as const;
export const FAST_OPPORTUNITY_HORIZON_BARS = 5 as const;
export const FAST_OPPORTUNITY_M1_WARMUP_BARS = 60 as const;
export const FAST_OPPORTUNITY_M5_ATR_BARS = 14 as const;

export type HistoricalFastCandle = {
  timestamp: Date | string;
  availableTime?: Date | string | null;
  open: number;
  high: number;
  low: number;
  close: number;
  spread?: number | null;
  tickVolume?: number | null;
};

export type HistoricalBrokerPointVintage = {
  availableTime: Date | string;
  point: number;
  metadataVersion?: string | null;
};

export type FastOpportunitySession =
  | 'asia'
  | 'london'
  | 'new_york'
  | 'london_new_york_overlap'
  | 'off_hours';

export type FastOpportunityRegime =
  | 'trend'
  | 'range'
  | 'high_volatility'
  | 'low_volatility';

export type DirectionalBarrierAudit = {
  direction: -1 | 1;
  barsTo1R: number | null;
  barsTo1p5R: number | null;
  barsTo2R: number | null;
  stopBar: number | null;
  ambiguousBar: number | null;
  targetBeforeStop: {
    oneR: boolean;
    onePointFiveR: boolean;
    twoR: boolean;
  };
  maxFavorableMovePrice: number;
  maxAdverseMovePrice: number;
  maxFavorableMoveR: number;
  maxAdverseMoveR: number;
};

export type FastOpportunityHardNegativeReason =
  | 'none'
  | 'same_bar_ambiguous'
  | 'directional_tie'
  | 'stop_before_1R'
  | 'near_miss_0p75R'
  | 'quiet';

export type HistoricalFastOpportunityRow = {
  contractVersion: typeof FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION;
  impulseDefinitionVersion: typeof FAST_IMPULSE_LABEL_CONTRACT_VERSION;
  symbol: string;
  candleTimestamp: string;
  decisionAt: string;
  entryAt: string;
  labelMaturityAt: string;
  entryPrice: number;
  decisionPrice: number;
  riskDistance: number;
  riskAtr: number;
  riskAtrTimeframe: 'M5';
  point: number;
  brokerMetadataVersion: string;
  spreadPoints: number;
  transactionCostReturn: number;
  session: FastOpportunitySession;
  regime: FastOpportunityRegime;
  regimeDiagnostics: {
    atrToBaseline: number;
    efficiencyRatio: number;
    volatilityToPrice: number;
  };
  label: 0 | 1;
  direction: -1 | 0 | 1;
  tier: FastImpulseResult['tier'];
  strength: FastImpulseResult['strength'];
  barsTo1R: number | null;
  barsTo1p5R: number | null;
  barsTo2R: number | null;
  fastProfitBucket: FastImpulseResult['fastProfitBucket'];
  targetBeforeStop: {
    oneR: boolean;
    onePointFiveR: boolean;
    twoR: boolean;
  };
  maxFavorableMove5mPrice: number;
  maxAdverseMove5mPrice: number;
  maxFavorableMove5mR: number;
  maxAdverseMove5mR: number;
  xauSixDollarLabel: 0 | 1 | null;
  xauSixDollarDirection: -1 | 0 | 1 | null;
  xauSixDollarBarsToTarget: number | null;
  directionalPaths: {
    long: DirectionalBarrierAudit;
    short: DirectionalBarrierAudit;
  };
  hardNegative: boolean;
  hardNegativeReason: FastOpportunityHardNegativeReason;
  pit: {
    pointInTimeSafe: true;
    featureCutoff: string;
    maxMarketFeatureAvailableAt: string;
    brokerMetadataAvailableAt: string | null;
    futureBarsUsedOnlyForLabel: 5;
    labelWasMatureAtAsOf: true;
  };
};

export type FastOpportunitySkipReason =
  | 'CANDIDATE_NOT_FOUND'
  | 'CANDIDATE_INVALID'
  | 'CANDIDATE_NOT_AVAILABLE_AT_DECISION'
  | 'M1_WARMUP_INSUFFICIENT'
  | 'M1_HISTORY_NOT_PIT_SAFE'
  | 'FUTURE_M1_INCOMPLETE_OR_NON_CONTIGUOUS'
  | 'LABEL_NOT_MATURE_AT_AS_OF'
  | 'M5_ATR_CONTEXT_INSUFFICIENT';

export type HistoricalFastOpportunityPage = {
  rows: HistoricalFastOpportunityRow[];
  scannedCandidates: number;
  skippedByReason: Partial<Record<FastOpportunitySkipReason, number>>;
};

export type FastOpportunityCohortSummary = {
  rows: number;
  positives: number;
  positiveRate: number;
  exceptional: number;
  hardNegatives: number;
};

export type FastOpportunityCensusSummary = {
  rows: number;
  positives: number;
  positiveRate: number;
  tierCounts: Record<FastImpulseResult['tier'], number>;
  barsTo1R: Record<'1' | '2' | '3' | '4' | '5' | 'none', number>;
  targetBeforeStop: { oneR: number; onePointFiveR: number; twoR: number };
  hardNegativeCounts: Record<FastOpportunityHardNegativeReason, number>;
  xauSixDollar: { eligible: number; positives: number; positiveRate: number };
  bySession: Partial<Record<FastOpportunitySession, FastOpportunityCohortSummary>>;
  byRegime: Partial<Record<FastOpportunityRegime, FastOpportunityCohortSummary>>;
};

export type MineHistoricalFastOpportunityInput = {
  symbol: string;
  m1Candles: readonly HistoricalFastCandle[];
  m5Candles: readonly HistoricalFastCandle[];
  candidateTimestamps: readonly (Date | string)[];
  brokerPointTimeline?: readonly HistoricalBrokerPointVintage[];
  asOf: Date | string;
  fallbackPoint: number;
  stopAtrMultiplier?: number;
  minimumRiskReward?: number;
};

const MINUTE_MS = 60_000;
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const safeRatio = (numerator: number, denominator: number): number =>
  denominator > Number.EPSILON ? numerator / denominator : 0;
const mean = (values: readonly number[]): number =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
const median = (values: readonly number[]): number => {
  if (!values.length) return 0;
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]!
    : (sorted[middle - 1]! + sorted[middle]!) / 2;
};
const timestampMs = (value: Date | string | null | undefined): number =>
  value === null || value === undefined ? Number.NaN : new Date(value).getTime();
const candleAvailableMs = (candle: HistoricalFastCandle, timeframeMinutes: number): number => {
  const explicit = timestampMs(candle.availableTime);
  return Number.isFinite(explicit)
    ? explicit
    : timestampMs(candle.timestamp) + timeframeMinutes * MINUTE_MS;
};
const validCandle = (candle: HistoricalFastCandle | undefined): candle is HistoricalFastCandle =>
  Boolean(candle)
  && [candle!.open, candle!.high, candle!.low, candle!.close]
    .every((value) => Number.isFinite(value) && value > 0)
  && candle!.high >= Math.max(candle!.open, candle!.close)
  && candle!.low <= Math.min(candle!.open, candle!.close);

export function fastOpportunitySessionAt(value: Date | string): FastOpportunitySession {
  const date = new Date(value);
  const hour = date.getUTCHours();
  if (hour >= 12 && hour < 16) return 'london_new_york_overlap';
  if (hour >= 7 && hour < 16) return 'london';
  if (hour >= 12 && hour < 21) return 'new_york';
  if (hour >= 0 && hour < 8) return 'asia';
  return 'off_hours';
}

const trueRanges = (candles: readonly HistoricalFastCandle[]): number[] =>
  candles.map((candle, index) => {
    const previousClose = index > 0 ? finite(candles[index - 1]?.close, candle.close) : candle.close;
    return Math.max(
      0,
      candle.high - candle.low,
      Math.abs(candle.high - previousClose),
      Math.abs(candle.low - previousClose)
    );
  });

const classifyRegime = (
  visibleM1: readonly HistoricalFastCandle[]
): { regime: FastOpportunityRegime; diagnostics: HistoricalFastOpportunityRow['regimeDiagnostics'] } => {
  const window = visibleM1.slice(-FAST_OPPORTUNITY_M1_WARMUP_BARS);
  const ranges = trueRanges(window);
  const recentAtr = mean(ranges.slice(-14));
  const baselineAtr = median(ranges.slice(-60));
  const closes = window.map((candle) => candle.close);
  const path = closes.slice(1).reduce(
    (sum, close, index) => sum + Math.abs(close - closes[index]!),
    0
  );
  const efficiencyRatio = safeRatio(
    Math.abs((closes.at(-1) ?? 0) - (closes[0] ?? 0)),
    path
  );
  const atrToBaseline = safeRatio(recentAtr, baselineAtr);
  const volatilityToPrice = safeRatio(recentAtr, closes.at(-1) ?? 0);
  const regime: FastOpportunityRegime = atrToBaseline >= 1.5
    ? 'high_volatility'
    : atrToBaseline <= .65
      ? 'low_volatility'
      : efficiencyRatio >= .45
        ? 'trend'
        : 'range';
  return { regime, diagnostics: { atrToBaseline, efficiencyRatio, volatilityToPrice } };
};

const visibleCandlesAt = (
  candles: readonly HistoricalFastCandle[],
  decisionMs: number,
  timeframeMinutes: number
): HistoricalFastCandle[] => candles.filter((candle) =>
  timestampMs(candle.timestamp) < decisionMs
  && candleAvailableMs(candle, timeframeMinutes) <= decisionMs
);

const directionalAudit = (
  entry: number,
  riskDistance: number,
  future: readonly HistoricalFastCandle[],
  transactionCostReturn: number,
  direction: -1 | 1
): DirectionalBarrierAudit => {
  const stop = entry - direction * riskDistance;
  const targets = [
    { key: 'barsTo1R' as const, rr: 1 },
    { key: 'barsTo1p5R' as const, rr: 1.5 },
    { key: 'barsTo2R' as const, rr: 2 }
  ];
  const hits: Pick<DirectionalBarrierAudit, 'barsTo1R' | 'barsTo1p5R' | 'barsTo2R'> = {
    barsTo1R: null,
    barsTo1p5R: null,
    barsTo2R: null
  };
  let stopBar: number | null = null;
  let ambiguousBar: number | null = null;
  let maxFavorableMovePrice = 0;
  let maxAdverseMovePrice = 0;
  for (let index = 0; index < Math.min(FAST_OPPORTUNITY_HORIZON_BARS, future.length); index += 1) {
    const bar = future[index]!;
    const open = finite(bar.open, entry);
    const gapThroughStop = direction === 1 ? open <= stop : open >= stop;
    if (gapThroughStop) {
      stopBar = index + 1;
      break;
    }
    const stopTouched = direction === 1 ? bar.low <= stop : bar.high >= stop;
    const favorableMove = Math.max(0, direction === 1 ? bar.high - entry : entry - bar.low);
    const adverseMove = Math.max(0, direction === 1 ? entry - bar.low : bar.high - entry);
    maxAdverseMovePrice = Math.max(maxAdverseMovePrice, Math.min(adverseMove, riskDistance));
    const touchedTargets = targets.filter(({ rr }) => {
      const distance = costAwareImpulseDistance(entry, riskDistance, transactionCostReturn, rr);
      const target = entry + direction * distance;
      return direction === 1 ? bar.high >= target : bar.low <= target;
    });
    if (stopTouched && touchedTargets.some(({ key }) => hits[key] === null)) {
      ambiguousBar ??= index + 1;
    }
    if (!stopTouched) {
      maxFavorableMovePrice = Math.max(maxFavorableMovePrice, favorableMove);
      for (const { key } of touchedTargets) hits[key] ??= index + 1;
    }
    if (stopTouched) {
      stopBar = index + 1;
      break;
    }
  }
  return {
    direction,
    ...hits,
    stopBar,
    ambiguousBar,
    targetBeforeStop: {
      oneR: hits.barsTo1R !== null,
      onePointFiveR: hits.barsTo1p5R !== null,
      twoR: hits.barsTo2R !== null
    },
    maxFavorableMovePrice,
    maxAdverseMovePrice,
    maxFavorableMoveR: safeRatio(maxFavorableMovePrice, riskDistance),
    maxAdverseMoveR: safeRatio(maxAdverseMovePrice, riskDistance)
  };
};

const brokerPointAsOf = (
  timeline: readonly HistoricalBrokerPointVintage[],
  decisionMs: number,
  fallbackPoint: number
): { point: number; metadataVersion: string; availableTime: string | null } => {
  const eligible = timeline
    .map((vintage) => ({ vintage, availableMs: timestampMs(vintage.availableTime) }))
    .filter(({ vintage, availableMs }) =>
      Number.isFinite(availableMs) && availableMs <= decisionMs && vintage.point > 0)
    .sort((left, right) => left.availableMs - right.availableMs)
    .at(-1);
  return eligible
    ? {
        point: eligible.vintage.point,
        metadataVersion: eligible.vintage.metadataVersion ?? 'unknown',
        availableTime: new Date(eligible.availableMs).toISOString()
      }
    : {
        point: fallbackPoint,
        metadataVersion: 'fallback-symbol-convention-v1',
        availableTime: null
      };
};

const addSkip = (
  skipped: Partial<Record<FastOpportunitySkipReason, number>>,
  reason: FastOpportunitySkipReason
): void => { skipped[reason] = (skipped[reason] ?? 0) + 1; };

export function mineHistoricalFastOpportunityPage(
  input: MineHistoricalFastOpportunityInput
): HistoricalFastOpportunityPage {
  const asOfMs = timestampMs(input.asOf);
  if (!Number.isFinite(asOfMs)) throw new Error('FAST_OPPORTUNITY_AS_OF_INVALID');
  const stopAtrMultiplier = Math.max(.5, finite(input.stopAtrMultiplier, .75));
  const minimumRiskReward = Math.max(2, finite(input.minimumRiskReward, 2));
  const allOrderedM1 = [...input.m1Candles]
    .sort((left, right) => timestampMs(left.timestamp) - timestampMs(right.timestamp));
  const orderedM1 = allOrderedM1.filter(validCandle);
  const orderedM5 = [...input.m5Candles]
    .filter(validCandle)
    .sort((left, right) => timestampMs(left.timestamp) - timestampMs(right.timestamp));
  // Keep invalid source bars in the candidate lookup so coverage diagnostics
  // distinguish a malformed bar from a genuinely missing cursor timestamp.
  const byM1Timestamp = new Map(allOrderedM1.map((candle) => [timestampMs(candle.timestamp), candle]));
  const rows: HistoricalFastOpportunityRow[] = [];
  const skippedByReason: Partial<Record<FastOpportunitySkipReason, number>> = {};

  for (const candidateValue of input.candidateTimestamps) {
    const candidateMs = timestampMs(candidateValue);
    const current = byM1Timestamp.get(candidateMs);
    if (!current) { addSkip(skippedByReason, 'CANDIDATE_NOT_FOUND'); continue; }
    if (!validCandle(current)) { addSkip(skippedByReason, 'CANDIDATE_INVALID'); continue; }
    const decisionMs = candidateMs + MINUTE_MS;
    if (candleAvailableMs(current, 1) > decisionMs) {
      addSkip(skippedByReason, 'CANDIDATE_NOT_AVAILABLE_AT_DECISION');
      continue;
    }
    const visibleM1 = visibleCandlesAt(orderedM1, decisionMs, 1);
    if (visibleM1.length < FAST_OPPORTUNITY_M1_WARMUP_BARS) {
      addSkip(skippedByReason, 'M1_WARMUP_INSUFFICIENT');
      continue;
    }
    if (visibleM1.some((candle) => candleAvailableMs(candle, 1) > decisionMs)) {
      addSkip(skippedByReason, 'M1_HISTORY_NOT_PIT_SAFE');
      continue;
    }
    const future = Array.from({ length: FAST_OPPORTUNITY_HORIZON_BARS }, (_, offset) =>
      byM1Timestamp.get(candidateMs + (offset + 1) * MINUTE_MS));
    if (future.some((candle) => !validCandle(candle))) {
      addSkip(skippedByReason, 'FUTURE_M1_INCOMPLETE_OR_NON_CONTIGUOUS');
      continue;
    }
    const completeFuture = future as HistoricalFastCandle[];
    const labelMaturityMs = Math.max(
      candidateMs + (FAST_OPPORTUNITY_HORIZON_BARS + 1) * MINUTE_MS,
      ...completeFuture.map((candle) => candleAvailableMs(candle, 1))
    );
    if (labelMaturityMs > asOfMs) {
      addSkip(skippedByReason, 'LABEL_NOT_MATURE_AT_AS_OF');
      continue;
    }
    const visibleM5 = visibleCandlesAt(orderedM5, decisionMs, 5);
    if (visibleM5.length < FAST_OPPORTUNITY_M5_ATR_BARS) {
      addSkip(skippedByReason, 'M5_ATR_CONTEXT_INSUFFICIENT');
      continue;
    }
    const riskAtr = mean(trueRanges(visibleM5.slice(-(FAST_OPPORTUNITY_M5_ATR_BARS + 1))).slice(-FAST_OPPORTUNITY_M5_ATR_BARS));
    if (!(riskAtr > 0)) {
      addSkip(skippedByReason, 'M5_ATR_CONTEXT_INSUFFICIENT');
      continue;
    }
    const pointVintage = brokerPointAsOf(
      input.brokerPointTimeline ?? [],
      decisionMs,
      input.fallbackPoint
    );
    const decisionPrice = current.close;
    const spreadPoints = Math.max(0, finite(current.spread));
    const spreadPrice = spreadPoints * pointVintage.point;
    const riskDistance = Math.max(
      riskAtr * stopAtrMultiplier,
      spreadPrice * 2,
      decisionPrice * .00001
    );
    const spreadCostReturn = safeRatio(spreadPrice, decisionPrice);
    const slippageReturn = Math.max(
      spreadCostReturn * .25,
      safeRatio(riskDistance, decisionPrice) * .03
    );
    const transactionCostReturn = spreadCostReturn + slippageReturn;
    const firstPassage = labelFirstPassage(
      decisionPrice,
      riskDistance,
      completeFuture,
      FAST_OPPORTUNITY_HORIZON_BARS,
      transactionCostReturn,
      minimumRiskReward
    );
    const impulse = classifyFastImpulse(
      firstPassage,
      completeFuture,
      transactionCostReturn,
      input.symbol
    );
    const long = directionalAudit(
      firstPassage.entryPrice,
      riskDistance,
      completeFuture,
      transactionCostReturn,
      1
    );
    const short = directionalAudit(
      firstPassage.entryPrice,
      riskDistance,
      completeFuture,
      transactionCostReturn,
      -1
    );
    const selectedPath = impulse.direction === 1
      ? long
      : impulse.direction === -1
        ? short
        : long.maxFavorableMoveR > short.maxFavorableMoveR
          ? long
          : short;
    const directionalTie = impulse.label === 0
      && long.barsTo1R !== null
      && short.barsTo1R !== null
      && long.barsTo1R === short.barsTo1R;
    const ambiguous = long.ambiguousBar !== null || short.ambiguousBar !== null;
    const stoppedFirst = (long.stopBar !== null && long.barsTo1R === null)
      || (short.stopBar !== null && short.barsTo1R === null);
    const nearMiss = Math.max(long.maxFavorableMoveR, short.maxFavorableMoveR) >= .75;
    const hardNegativeReason: FastOpportunityHardNegativeReason = impulse.label === 1
      ? 'none'
      : ambiguous
        ? 'same_bar_ambiguous'
        : directionalTie
          ? 'directional_tie'
          : stoppedFirst
            ? 'stop_before_1R'
            : nearMiss
              ? 'near_miss_0p75R'
              : 'quiet';
    const regime = classifyRegime(visibleM1);
    const marketFeatureAvailableTimes = [
      ...visibleM1.slice(-FAST_OPPORTUNITY_M1_WARMUP_BARS).map((candle) => candleAvailableMs(candle, 1)),
      ...visibleM5.slice(-FAST_OPPORTUNITY_M5_ATR_BARS).map((candle) => candleAvailableMs(candle, 5))
    ];
    const maxMarketFeatureAvailableMs = Math.max(...marketFeatureAvailableTimes);
    rows.push({
      contractVersion: FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION,
      impulseDefinitionVersion: FAST_IMPULSE_LABEL_CONTRACT_VERSION,
      symbol: input.symbol,
      candleTimestamp: new Date(candidateMs).toISOString(),
      decisionAt: new Date(decisionMs).toISOString(),
      entryAt: new Date(timestampMs(completeFuture[0]!.timestamp)).toISOString(),
      labelMaturityAt: new Date(labelMaturityMs).toISOString(),
      entryPrice: firstPassage.entryPrice,
      decisionPrice,
      riskDistance,
      riskAtr,
      riskAtrTimeframe: 'M5',
      point: pointVintage.point,
      brokerMetadataVersion: pointVintage.metadataVersion,
      spreadPoints,
      transactionCostReturn,
      session: fastOpportunitySessionAt(new Date(decisionMs)),
      regime: regime.regime,
      regimeDiagnostics: regime.diagnostics,
      label: impulse.label,
      direction: impulse.direction,
      tier: impulse.tier,
      strength: impulse.strength,
      barsTo1R: impulse.barsTo1R,
      barsTo1p5R: impulse.barsTo1p5R,
      barsTo2R: impulse.barsTo2R,
      fastProfitBucket: impulse.fastProfitBucket,
      targetBeforeStop: selectedPath.targetBeforeStop,
      maxFavorableMove5mPrice: impulse.maxFavorableMove5mPrice,
      maxAdverseMove5mPrice: impulse.maxAdverseMove5mPrice,
      maxFavorableMove5mR: impulse.maxFavorableMove5mR,
      maxAdverseMove5mR: impulse.maxAdverseMove5mR,
      xauSixDollarLabel: impulse.xauSixDollarLabel,
      xauSixDollarDirection: impulse.xauSixDollarDirection,
      xauSixDollarBarsToTarget: impulse.xauSixDollarBarsToTarget,
      directionalPaths: { long, short },
      hardNegative: impulse.label === 0 && hardNegativeReason !== 'quiet',
      hardNegativeReason,
      pit: {
        pointInTimeSafe: true,
        featureCutoff: new Date(decisionMs).toISOString(),
        maxMarketFeatureAvailableAt: new Date(maxMarketFeatureAvailableMs).toISOString(),
        brokerMetadataAvailableAt: pointVintage.availableTime,
        futureBarsUsedOnlyForLabel: FAST_OPPORTUNITY_HORIZON_BARS,
        labelWasMatureAtAsOf: true
      }
    });
  }
  return { rows, scannedCandidates: input.candidateTimestamps.length, skippedByReason };
}

const cohortSummary = (rows: readonly HistoricalFastOpportunityRow[]): FastOpportunityCohortSummary => {
  const positives = rows.filter((row) => row.label === 1).length;
  return {
    rows: rows.length,
    positives,
    positiveRate: safeRatio(positives, rows.length),
    exceptional: rows.filter((row) => row.tier === 'exceptional').length,
    hardNegatives: rows.filter((row) => row.hardNegative).length
  };
};

export function summarizeFastOpportunityCensus(
  rows: readonly HistoricalFastOpportunityRow[]
): FastOpportunityCensusSummary {
  const positives = rows.filter((row) => row.label === 1).length;
  const bySession: FastOpportunityCensusSummary['bySession'] = {};
  const byRegime: FastOpportunityCensusSummary['byRegime'] = {};
  for (const session of [...new Set(rows.map((row) => row.session))]) {
    bySession[session] = cohortSummary(rows.filter((row) => row.session === session));
  }
  for (const regime of [...new Set(rows.map((row) => row.regime))]) {
    byRegime[regime] = cohortSummary(rows.filter((row) => row.regime === regime));
  }
  const xauRows = rows.filter((row) => row.xauSixDollarLabel !== null);
  const xauPositives = xauRows.filter((row) => row.xauSixDollarLabel === 1).length;
  return {
    rows: rows.length,
    positives,
    positiveRate: safeRatio(positives, rows.length),
    tierCounts: {
      quiet: rows.filter((row) => row.tier === 'quiet').length,
      medium: rows.filter((row) => row.tier === 'medium').length,
      strong: rows.filter((row) => row.tier === 'strong').length,
      exceptional: rows.filter((row) => row.tier === 'exceptional').length
    },
    barsTo1R: {
      '1': rows.filter((row) => row.barsTo1R === 1).length,
      '2': rows.filter((row) => row.barsTo1R === 2).length,
      '3': rows.filter((row) => row.barsTo1R === 3).length,
      '4': rows.filter((row) => row.barsTo1R === 4).length,
      '5': rows.filter((row) => row.barsTo1R === 5).length,
      none: rows.filter((row) => row.barsTo1R === null).length
    },
    targetBeforeStop: {
      oneR: rows.filter((row) => row.targetBeforeStop.oneR).length,
      onePointFiveR: rows.filter((row) => row.targetBeforeStop.onePointFiveR).length,
      twoR: rows.filter((row) => row.targetBeforeStop.twoR).length
    },
    hardNegativeCounts: {
      none: rows.filter((row) => row.hardNegativeReason === 'none').length,
      same_bar_ambiguous: rows.filter((row) => row.hardNegativeReason === 'same_bar_ambiguous').length,
      directional_tie: rows.filter((row) => row.hardNegativeReason === 'directional_tie').length,
      stop_before_1R: rows.filter((row) => row.hardNegativeReason === 'stop_before_1R').length,
      near_miss_0p75R: rows.filter((row) => row.hardNegativeReason === 'near_miss_0p75R').length,
      quiet: rows.filter((row) => row.hardNegativeReason === 'quiet').length
    },
    xauSixDollar: {
      eligible: xauRows.length,
      positives: xauPositives,
      positiveRate: safeRatio(xauPositives, xauRows.length)
    },
    bySession,
    byRegime
  };
}
