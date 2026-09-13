export const TRADE_CHANNEL_TECHNICAL_VERSION =
  'entry-technical-snapshot-v1' as const;

export type TradeChannelTechnicalState =
  | 'aligned'
  | 'neutral'
  | 'opposed'
  | 'unavailable';

export type TradeChannelVolatilityState =
  | 'quiet'
  | 'normal'
  | 'elevated'
  | 'unavailable';

export type TradeChannelConfluenceState =
  | 'strong_aligned'
  | 'aligned'
  | 'mixed'
  | 'opposed'
  | 'unavailable';

export type TradeChannelTechnicalAnalysis = {
  version: typeof TRADE_CHANNEL_TECHNICAL_VERSION;
  basis: 'entry_time_only';
  status: 'available' | 'partial' | 'unavailable';
  provenance:
    | 'decision_snapshot_plus_pre_entry_closed_candles'
    | 'immutable_decision_snapshot'
    | 'bounded_pre_entry_closed_candles'
    | 'unavailable';
  asOf: string;
  trend: TradeChannelTechnicalState;
  momentum: TradeChannelTechnicalState;
  volatility: TradeChannelVolatilityState;
  support: number | null;
  resistance: number | null;
  session: 'asia' | 'london' | 'new_york' | 'overlap' | 'off_session' | 'unavailable';
  confluence: TradeChannelConfluenceState;
  confluenceScore: number | null;
  evidenceCount: number;
  candleCount: number;
};

export type TradeChannelTechnicalCandle = {
  timestamp: Date | string;
  open: number;
  high: number;
  low: number;
  close: number;
};

type TechnicalInput = {
  direction: 'buy' | 'sell';
  entryPrice: number;
  openedAt: Date;
  auditLineage: unknown;
  candles: TradeChannelTechnicalCandle[];
};

export function unavailableTradeChannelEntryTechnicalAnalysis(
  openedAt: Date
): TradeChannelTechnicalAnalysis {
  return {
    version: TRADE_CHANNEL_TECHNICAL_VERSION,
    basis: 'entry_time_only',
    status: 'unavailable',
    provenance: 'unavailable',
    asOf: openedAt.toISOString(),
    trend: 'unavailable',
    momentum: 'unavailable',
    volatility: 'unavailable',
    support: null,
    resistance: null,
    session: 'unavailable',
    confluence: 'unavailable',
    confluenceScore: null,
    evidenceCount: 0,
    candleCount: 0
  };
}

type RecordValue = Record<string, unknown>;

const record = (value: unknown): RecordValue | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordValue
    : null;
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const clip = (value: number, minimum = -1, maximum = 1): number =>
  Math.max(minimum, Math.min(maximum, value));

function median(values: number[]): number | null {
  const ordered = values.filter(Number.isFinite).sort((left, right) => left - right);
  if (ordered.length === 0) return null;
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2 === 1
    ? ordered[middle]!
    : (ordered[middle - 1]! + ordered[middle]!) / 2;
}

function mean(values: number[]): number | null {
  return values.length > 0
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : null;
}

function technicalState(score: number | null): TradeChannelTechnicalState {
  if (score === null) return 'unavailable';
  if (score > .10) return 'aligned';
  if (score < -.10) return 'opposed';
  return 'neutral';
}

function utcSession(value: Date): TradeChannelTechnicalAnalysis['session'] {
  const hour = value.getUTCHours();
  if (hour < 7) return 'asia';
  if (hour < 12) return 'london';
  if (hour < 16) return 'overlap';
  if (hour < 21) return 'new_york';
  return 'off_session';
}

const validSessions = new Set<TradeChannelTechnicalAnalysis['session']>([
  'asia',
  'london',
  'new_york',
  'overlap',
  'off_session',
  'unavailable'
]);

const validTechnicalStates = new Set<TradeChannelTechnicalState>([
  'aligned', 'neutral', 'opposed', 'unavailable'
]);
const validVolatilityStates = new Set<TradeChannelVolatilityState>([
  'quiet', 'normal', 'elevated', 'unavailable'
]);
const validConfluenceStates = new Set<TradeChannelConfluenceState>([
  'strong_aligned', 'aligned', 'mixed', 'opposed', 'unavailable'
]);
const validStatuses = new Set<TradeChannelTechnicalAnalysis['status']>([
  'available', 'partial', 'unavailable'
]);
const validProvenances = new Set<TradeChannelTechnicalAnalysis['provenance']>([
  'decision_snapshot_plus_pre_entry_closed_candles',
  'immutable_decision_snapshot',
  'bounded_pre_entry_closed_candles',
  'unavailable'
]);

/** Validate the bounded Mixed-schema value before reusing it on an exit. */
export function persistedTradeChannelEntryTechnicalAnalysis(
  value: unknown,
  openedAt: Date
): TradeChannelTechnicalAnalysis | null {
  const item = record(value);
  const openedMs = openedAt.getTime();
  const asOf = new Date(String(item?.asOf ?? ''));
  const support = item?.support === null ? null : finite(item?.support);
  const resistance = item?.resistance === null ? null : finite(item?.resistance);
  const confluenceScore = item?.confluenceScore === null
    ? null
    : finite(item?.confluenceScore);
  const evidenceCount = finite(item?.evidenceCount);
  const candleCount = finite(item?.candleCount);
  if (
    item?.version !== TRADE_CHANNEL_TECHNICAL_VERSION
    || item.basis !== 'entry_time_only'
    || !Number.isFinite(openedMs)
    || asOf.getTime() !== openedMs
    || !validStatuses.has(item.status as TradeChannelTechnicalAnalysis['status'])
    || !validProvenances.has(item.provenance as TradeChannelTechnicalAnalysis['provenance'])
    || !validTechnicalStates.has(item.trend as TradeChannelTechnicalState)
    || !validTechnicalStates.has(item.momentum as TradeChannelTechnicalState)
    || !validVolatilityStates.has(item.volatility as TradeChannelVolatilityState)
    || !validSessions.has(item.session as TradeChannelTechnicalAnalysis['session'])
    || !validConfluenceStates.has(item.confluence as TradeChannelConfluenceState)
    || (item.support !== null && (support === null || support <= 0))
    || (item.resistance !== null && (resistance === null || resistance <= 0))
    || (support !== null && resistance !== null && support > resistance)
    || (item.confluenceScore !== null
      && (confluenceScore === null || confluenceScore < -1 || confluenceScore > 1))
    || evidenceCount === null
    || !Number.isSafeInteger(evidenceCount)
    || evidenceCount < 0
    || evidenceCount > 16
    || candleCount === null
    || !Number.isSafeInteger(candleCount)
    || candleCount < 0
    || candleCount > 80
    || (item.status === 'unavailable' && item.provenance !== 'unavailable')
  ) return null;
  return {
    version: TRADE_CHANNEL_TECHNICAL_VERSION,
    basis: 'entry_time_only',
    status: item.status as TradeChannelTechnicalAnalysis['status'],
    provenance: item.provenance as TradeChannelTechnicalAnalysis['provenance'],
    asOf: asOf.toISOString(),
    trend: item.trend as TradeChannelTechnicalState,
    momentum: item.momentum as TradeChannelTechnicalState,
    volatility: item.volatility as TradeChannelVolatilityState,
    support,
    resistance,
    session: item.session as TradeChannelTechnicalAnalysis['session'],
    confluence: item.confluence as TradeChannelConfluenceState,
    confluenceScore,
    evidenceCount,
    candleCount
  };
}

function decisionSnapshot(
  auditLineage: unknown,
  direction: 'buy' | 'sell'
): { factors: RecordValue; session: TradeChannelTechnicalAnalysis['session'] | null } | null {
  const lineage = record(auditLineage);
  const snapshot = record(lineage?.factorSnapshot);
  const factors = record(snapshot?.factors);
  const context = record(snapshot?.context);
  const schemaVersion = String(snapshot?.schemaVersion ?? '');
  const decisionKey = String(lineage?.decisionKey ?? '').trim();
  if (
    !/^trade-factor-snapshot-v[1-4]$/.test(schemaVersion)
    || snapshot?.direction !== direction
    || decisionKey.length === 0
    || decisionKey.length > 256
    || factors === null
  ) return null;
  const rawSession = String(context?.session ?? '').trim().toLowerCase();
  return {
    factors,
    session: validSessions.has(rawSession as TradeChannelTechnicalAnalysis['session'])
      ? rawSession as TradeChannelTechnicalAnalysis['session']
      : null
  };
}

function causalCandles(
  candles: TradeChannelTechnicalCandle[],
  openedAt: Date
): Array<TradeChannelTechnicalCandle & { timestamp: Date }> {
  // MarketCandle timestamps are candle-open times. The strict minute bucket
  // bound excludes the still-forming entry candle and every later candle.
  const entryBucket = Math.floor(openedAt.getTime() / 60_000) * 60_000;
  const boundedStart = entryBucket - (120 * 60_000);
  const valid = candles.flatMap((candle) => {
    const timestamp = candle.timestamp instanceof Date
      ? candle.timestamp
      : new Date(candle.timestamp);
    if (
      !Number.isFinite(timestamp.getTime())
      || timestamp.getTime() >= entryBucket
      || timestamp.getTime() < boundedStart
      || ![candle.open, candle.high, candle.low, candle.close]
        .every((value) => Number.isFinite(value) && value > 0)
      || candle.high < Math.max(candle.open, candle.close)
      || candle.low > Math.min(candle.open, candle.close)
    ) return [];
    return [{ ...candle, timestamp }];
  }).sort((left, right) => left.timestamp.getTime() - right.timestamp.getTime())
    .slice(-80);
  const latest = valid.at(-1)?.timestamp.getTime();
  const recentCoverage = valid.filter((candle) =>
    candle.timestamp.getTime() >= entryBucket - (30 * 60_000)).length;
  // Stale or sparse context must never be presented as current analysis. A
  // factor snapshot can still be shown on its own, while candle-derived
  // volatility and local levels become explicit N/A.
  return latest === entryBucket - 60_000 && recentCoverage >= 10 ? valid : [];
}

function candleMetrics(
  candles: Array<TradeChannelTechnicalCandle & { timestamp: Date }>,
  direction: 'buy' | 'sell'
): {
  trendScore: number | null;
  momentumScore: number | null;
  volatility: TradeChannelVolatilityState;
  support: number | null;
  resistance: number | null;
} {
  if (candles.length < 5) {
    return {
      trendScore: null,
      momentumScore: null,
      volatility: 'unavailable',
      support: null,
      resistance: null
    };
  }
  const side = direction === 'buy' ? 1 : -1;
  const ranges = candles.map((candle, index) => {
    const previousClose = candles[index - 1]?.close ?? candle.open;
    return Math.max(
      candle.high - candle.low,
      Math.abs(candle.high - previousClose),
      Math.abs(candle.low - previousClose)
    );
  });
  const averageRange = Math.max(mean(ranges.slice(-20)) ?? 0, Number.EPSILON);
  const trendWindow = candles.slice(-24);
  const segment = Math.max(2, Math.floor(trendWindow.length / 3));
  const early = mean(trendWindow.slice(0, segment).map((candle) => candle.close));
  const recent = mean(trendWindow.slice(-segment).map((candle) => candle.close));
  const trendScore = early === null || recent === null
    ? null
    : clip(Math.tanh(side * (recent - early) / (2 * averageRange)));
  const momentumAnchor = candles[Math.max(0, candles.length - 4)]?.close;
  const latest = candles.at(-1)?.close;
  const momentumScore = momentumAnchor === undefined || latest === undefined
    ? null
    : clip(Math.tanh(side * (latest - momentumAnchor) / (2 * averageRange)));
  const local = candles.slice(-20);
  const support = Math.min(...local.map((candle) => candle.low));
  const resistance = Math.max(...local.map((candle) => candle.high));
  const baselineRange = median(ranges.slice(-40));
  const recentRange = mean(ranges.slice(-8));
  const ratio = baselineRange !== null && baselineRange > Number.EPSILON && recentRange !== null
    ? recentRange / baselineRange
    : null;
  const volatility: TradeChannelVolatilityState = ratio === null
    ? 'unavailable'
    : ratio >= 1.35
      ? 'elevated'
      : ratio <= .75
        ? 'quiet'
        : 'normal';
  return { trendScore, momentumScore, volatility, support, resistance };
}

function factorScore(factors: RecordValue | null, name: string): number | null {
  const value = factors ? finite(factors[name]) : null;
  return value === null ? null : clip(value);
}

/**
 * Builds a public, causal snapshot of what was knowable at entry. Exit posts
 * call the same function with the original openedAt and audit lineage, so the
 * entry thesis is never recomputed from the realized path.
 */
export function buildTradeChannelEntryTechnicalAnalysis(
  input: TechnicalInput
): TradeChannelTechnicalAnalysis {
  const snapshot = decisionSnapshot(input.auditLineage, input.direction);
  const candles = causalCandles(input.candles, input.openedAt);
  const candle = candleMetrics(candles, input.direction);
  const snapshotTrend = factorScore(snapshot?.factors ?? null, 'trendSupport');
  const snapshotMomentum = factorScore(snapshot?.factors ?? null, 'momentumSupport');
  const trendScore = snapshotTrend ?? candle.trendScore;
  const momentumScore = snapshotMomentum ?? candle.momentumScore;
  const confluenceEvidence = snapshot
    ? [
        'trendSupport',
        'momentumSupport',
        'horizonAgreement',
        'volumeConfirmation',
        'crossMarketConfirmation',
        'liquiditySweepSupport',
        'entryTimingQuality'
      ].map((name) => factorScore(snapshot.factors, name)).filter((value): value is number => value !== null)
    : [trendScore, momentumScore].filter((value): value is number => value !== null);
  const confluenceScore = mean(confluenceEvidence);
  const confluence: TradeChannelConfluenceState = confluenceScore === null
    ? 'unavailable'
    : confluenceScore >= .35
      ? 'strong_aligned'
      : confluenceScore >= .08
        ? 'aligned'
        : confluenceScore <= -.20
          ? 'opposed'
          : 'mixed';
  const support = Number.isFinite(input.entryPrice) && input.entryPrice > 0
    ? candle.support
    : null;
  const resistance = Number.isFinite(input.entryPrice) && input.entryPrice > 0
    ? candle.resistance
    : null;
  const evidenceCount = [
    trendScore,
    momentumScore,
    candle.volatility === 'unavailable' ? null : 1,
    support,
    resistance,
    confluenceScore
  ].filter((value) => value !== null).length;
  const status = evidenceCount >= 6
    ? 'available'
    : evidenceCount > 0 || snapshot !== null
      ? 'partial'
      : 'unavailable';
  const provenance = snapshot && candles.length >= 5
    ? 'decision_snapshot_plus_pre_entry_closed_candles'
    : snapshot
      ? 'immutable_decision_snapshot'
      : candles.length >= 5
        ? 'bounded_pre_entry_closed_candles'
        : 'unavailable';
  return {
    version: TRADE_CHANNEL_TECHNICAL_VERSION,
    basis: 'entry_time_only',
    status,
    provenance,
    asOf: input.openedAt.toISOString(),
    trend: technicalState(trendScore),
    momentum: technicalState(momentumScore),
    volatility: candle.volatility,
    support,
    resistance,
    session: snapshot?.session ?? utcSession(input.openedAt),
    confluence,
    confluenceScore: confluenceScore === null ? null : Number(confluenceScore.toFixed(4)),
    evidenceCount,
    candleCount: candles.length
  };
}
