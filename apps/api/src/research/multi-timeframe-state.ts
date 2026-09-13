import { CALENDAR_SNAPSHOT_FEATURE_NAMES, type CalendarSnapshot } from './calendar-snapshot';
import { NEWS_BLOCKING_POLICY, NEWS_SNAPSHOT_FEATURE_NAMES, type NewsSnapshot } from './news-snapshot';

export type UnifiedCandle = {
  timestamp: Date | string;
  /** First instant this observation was available to the strategy. */
  availableTime?: Date | string;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume?: number;
  /** Executable spread converted from broker points into price units. */
  spreadPrice?: number;
  /** Raw broker points retained only for diagnostics. */
  spread?: number;
};

export const UNIFIED_TIMEFRAMES = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'] as const;
export type UnifiedTimeframe = typeof UNIFIED_TIMEFRAMES[number];
/** Bump whenever the shared vector or its causal semantics change. */
// v7 appends an explicit, stable instrument identity contract.  This prevents
// pooled normalized states from making (for example) XAUUSD and EURUSD
// indistinguishable to the estimator.  The values come only from the requested
// market symbol; they contain no broker/account identifiers or mutable broker
// metadata.  v6 artifacts are therefore shape/semantics incompatible and must
// never be mixed with this vector.
export const UNIFIED_MARKET_STATE_VERSION = 'unified-market-v7';

export const UNIFIED_KNOWN_SYMBOLS = [
  'EURUSD',
  'GBPUSD',
  'USDJPY',
  'XAUUSD',
  'DJIUSD'
] as const;

export const UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES = [
  'symbol_eurusd',
  'symbol_gbpusd',
  'symbol_usdjpy',
  'symbol_xauusd',
  'symbol_djiusd',
  'symbol_other',
  'asset_class_fx',
  'asset_class_metal',
  'asset_class_equity_index',
  'asset_class_other'
] as const;

export type UnifiedAssetClass = 'fx' | 'metal' | 'equity_index' | 'other';

export type UnifiedInstrumentIdentity = {
  symbol: string;
  knownSymbol: boolean;
  assetClass: UnifiedAssetClass;
  features: number[];
};

/** Stable one-hot identity used by training and inference under state v7. */
export function buildUnifiedInstrumentIdentity(symbol: string): UnifiedInstrumentIdentity {
  const normalized = symbol.trim().toUpperCase();
  if (!normalized) throw new Error('UNIFIED_SYMBOL_REQUIRED');
  const symbolIndex = UNIFIED_KNOWN_SYMBOLS.indexOf(
    normalized as typeof UNIFIED_KNOWN_SYMBOLS[number]
  );
  const assetClass: UnifiedAssetClass = symbolIndex >= 0 && symbolIndex <= 2
    ? 'fx'
    : normalized === 'XAUUSD'
      ? 'metal'
      : normalized === 'DJIUSD'
        ? 'equity_index'
        : 'other';
  const assetClassIndex = (['fx', 'metal', 'equity_index', 'other'] as const)
    .indexOf(assetClass);
  return {
    symbol: normalized,
    knownSymbol: symbolIndex >= 0,
    assetClass,
    features: [
      ...Array.from(
        { length: UNIFIED_KNOWN_SYMBOLS.length + 1 },
        (_, index) => index === (symbolIndex >= 0 ? symbolIndex : UNIFIED_KNOWN_SYMBOLS.length) ? 1 : 0
      ),
      ...Array.from(
        { length: 4 },
        (_, index) => index === assetClassIndex ? 1 : 0
      )
    ]
  };
}

const timeframeMinutes: Record<UnifiedTimeframe, number> = { M1: 1, M5: 5, M15: 15, H1: 60, H4: 240, D1: 1_440 };
const perTimeframeNames = [
  'age_minutes_norm', 'valid_history', 'return_1', 'return_3', 'return_12',
  'atr_pct', 'body_atr', 'range_atr', 'close_location', 'ema_spread_atr',
  'realized_volatility', 'parkinson_volatility', 'garman_klass_volatility',
  'return_skewness', 'return_kurtosis', 'autocorrelation_1',
  'volume_zscore', 'volume_missing', 'spread_pct', 'spread_missing',
  'trend_direction', 'gap_atr',
  'volatility_compression_5_20', 'range_compression_5_20',
  'range_acceleration_1_5', 'volume_acceleration_3_20',
  'spread_acceleration_1_20', 'directional_efficiency_5',
  'breakout_position_20', 'return_acceleration_3_6'
] as const;

export const UNIFIED_MARKET_FEATURE_NAMES = [
  ...UNIFIED_TIMEFRAMES.flatMap((timeframe) => perTimeframeNames.map((name) => `${timeframe.toLowerCase()}_${name}`)),
  'session_asia', 'session_london', 'session_new_york', 'session_overlap',
  'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos',
  'calendar_group_missing', 'news_group_missing',
  ...CALENDAR_SNAPSHOT_FEATURE_NAMES,
  ...NEWS_SNAPSHOT_FEATURE_NAMES,
  ...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES
] as const;

export type UnifiedMarketState = {
  decisionAt: string;
  featureNames: readonly string[];
  features: number[];
  validTimeframes: UnifiedTimeframe[];
  instrument: Omit<UnifiedInstrumentIdentity, 'features'>;
  /**
   * Causal, interpretable market-structure telemetry.  This sidecar is kept
   * outside the v7 model vector so existing approved/candidate artifacts do
   * not silently change contract.  It is persisted with each decision and is
   * allowed to influence the bounded factor calibrator only after its normal
   * sample/day gates pass.
   */
  marketStructure: UnifiedMarketStructureContext;
  calendar: CalendarSnapshot;
  news: NewsSnapshot;
};

export type UnifiedMarketStructureFrame = {
  quality: number;
  referenceBars: number;
  priorHighDistanceAtr: number;
  priorLowDistanceAtr: number;
  equalHighPoolStrength: number;
  equalLowPoolStrength: number;
  upperSweepReclaimAtr: number;
  lowerSweepReclaimAtr: number;
  upperRejectionWickAtr: number;
  lowerRejectionWickAtr: number;
  bullishDisplacement: number;
  bearishDisplacement: number;
  bullishImbalanceAtr: number;
  bearishImbalanceAtr: number;
  compressionBeforeMove: number;
  tickActivityExpansion: number;
};

export type UnifiedMarketStructureContext = {
  schemaVersion: 'unified-liquidity-structure-sidecar-v1';
  provenance: 'closed_ohlc_and_mt5_tick_volume';
  interpretation: 'observable_liquidity_proxy_not_participant_intent';
  timeframes: Partial<Record<UnifiedTimeframe, UnifiedMarketStructureFrame>>;
};

const structureFeatureKeys = [
  'quality',
  'priorHighDistanceAtr',
  'priorLowDistanceAtr',
  'equalHighPoolStrength',
  'equalLowPoolStrength',
  'upperSweepReclaimAtr',
  'lowerSweepReclaimAtr',
  'upperRejectionWickAtr',
  'lowerRejectionWickAtr',
  'bullishDisplacement',
  'bearishDisplacement',
  'bullishImbalanceAtr',
  'bearishImbalanceAtr',
  'compressionBeforeMove',
  'tickActivityExpansion'
] as const;

export const UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES = (['M1', 'M5'] as const)
  .flatMap((timeframe) => structureFeatureKeys.map((key) =>
    `${timeframe.toLowerCase()}_liquidity_${key}`));

/** Compact M1/M5 sidecar used by the research-only fast-opportunity learner. */
export function flattenUnifiedMarketStructure(
  context: UnifiedMarketStructureContext
): number[] {
  return (['M1', 'M5'] as const).flatMap((timeframe) => {
    const frame = context.timeframes[timeframe] ?? emptyMarketStructureFrame();
    return structureFeatureKeys.map((key) => {
      const value = frame[key];
      return typeof value === 'number' && Number.isFinite(value) ? value : 0;
    });
  });
}

const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const asMs = (value: Date | string): number => value instanceof Date ? value.getTime() : new Date(value).getTime();
const logReturn = (current: number, previous: number): number => current > 0 && previous > 0 ? Math.log(current / previous) : 0;
const average = (values: number[]): number => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
const deviation = (values: number[]): number => {
  if (values.length < 2) return 0;
  const mean = average(values);
  return Math.sqrt(average(values.map((value) => (value - mean) ** 2)));
};
const standardizedMoment = (values: number[], order: 3 | 4): number => {
  if (values.length < order + 1) return 0;
  const mean = average(values);
  const standardDeviation = deviation(values);
  if (standardDeviation <= Number.EPSILON) return 0;
  const moment = average(values.map((value) => ((value - mean) / standardDeviation) ** order));
  return order === 4 ? moment - 3 : moment;
};
const autocorrelation = (values: number[]): number => {
  if (values.length < 3) return 0;
  const left = values.slice(0, -1);
  const right = values.slice(1);
  const leftMean = average(left); const rightMean = average(right);
  const numerator = average(left.map((value, index) => (value - leftMean) * (right[index] - rightMean)));
  const denominator = Math.sqrt(
    average(left.map((value) => (value - leftMean) ** 2))
    * average(right.map((value) => (value - rightMean) ** 2))
  );
  return denominator > Number.EPSILON ? numerator / denominator : 0;
};
const ema = (values: number[], period: number): number => {
  if (!values.length) return 0;
  const alpha = 2 / (period + 1);
  let value = values[0];
  for (const item of values.slice(1)) value = (item * alpha) + (value * (1 - alpha));
  return value;
};

const availableAtMs = (candle: UnifiedCandle, timeframe: UnifiedTimeframe): number => {
  const explicit = candle.availableTime === undefined ? Number.NaN : asMs(candle.availableTime);
  return Number.isFinite(explicit)
    ? explicit
    : asMs(candle.timestamp) + timeframeMinutes[timeframe] * 60_000;
};
const normalizedOrdered = (candles: UnifiedCandle[]): UnifiedCandle[] => candles
  .filter((candle) => Number.isFinite(asMs(candle.timestamp))
    && finite(candle.close) > 0)
  .map((candle) => ({ ...candle, timestamp: new Date(asMs(candle.timestamp)) }))
  .sort((left, right) => asMs(left.timestamp) - asMs(right.timestamp));

const ordered = (candles: UnifiedCandle[], timeframe: UnifiedTimeframe, decisionMs: number): UnifiedCandle[] =>
  normalizedOrdered(candles)
    .filter((candle) => availableAtMs(candle, timeframe) <= decisionMs);

/**
 * Normalize and sort an entire shared series once for batch dataset builds.
 * Point-in-time visibility is still enforced inside timeframeVector, so a
 * delayed historical observation cannot leak into an earlier decision.
 */
export function prepareUnifiedMarketSeries(
  series: Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>
): Partial<Record<UnifiedTimeframe, UnifiedCandle[]>> {
  return Object.fromEntries(
    UNIFIED_TIMEFRAMES.map((timeframe) => [
      timeframe,
      normalizedOrdered(series[timeframe] ?? [])
    ])
  ) as Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>;
}

/** Return only bars whose close is observable at decisionAt. */
export function closedCandleIndex(candles: UnifiedCandle[], decisionAt: Date, timeframe: UnifiedTimeframe): number {
  const closeBefore = decisionAt.getTime() - timeframeMinutes[timeframe] * 60_000;
  let low = 0; let high = candles.length - 1; let answer = -1;
  while (low <= high) {
    const middle = Math.floor((low + high) / 2);
    if (asMs(candles[middle].timestamp) <= closeBefore) { answer = middle; low = middle + 1; }
    else high = middle - 1;
  }
  while (answer >= 0 && availableAtMs(candles[answer], timeframe) > decisionAt.getTime()) answer -= 1;
  return answer;
}

const emptyMarketStructureFrame = (): UnifiedMarketStructureFrame => ({
  quality: 0,
  referenceBars: 0,
  priorHighDistanceAtr: 0,
  priorLowDistanceAtr: 0,
  equalHighPoolStrength: 0,
  equalLowPoolStrength: 0,
  upperSweepReclaimAtr: 0,
  lowerSweepReclaimAtr: 0,
  upperRejectionWickAtr: 0,
  lowerRejectionWickAtr: 0,
  bullishDisplacement: 0,
  bearishDisplacement: 0,
  bullishImbalanceAtr: 0,
  bearishImbalanceAtr: 0,
  compressionBeforeMove: 0,
  tickActivityExpansion: 0
});

function timeframeVector(candles: UnifiedCandle[], index: number, timeframe: UnifiedTimeframe, decisionMs: number): { vector: number[]; valid: boolean; structure: UnifiedMarketStructureFrame } {
  if (index < 0 || !candles[index]) return { vector: new Array(perTimeframeNames.length).fill(0), valid: false, structure: emptyMarketStructureFrame() };
  const visibleHistory: UnifiedCandle[] = [];
  for (let cursor = index; cursor >= 0 && visibleHistory.length < 81; cursor -= 1) {
    const candle = candles[cursor];
    if (availableAtMs(candle, timeframe) <= decisionMs) visibleHistory.push(candle);
  }
  visibleHistory.reverse();
  if (!visibleHistory.length) return { vector: new Array(perTimeframeNames.length).fill(0), valid: false, structure: emptyMarketStructureFrame() };

  const visibleIndex = visibleHistory.length - 1;
  const current = visibleHistory[visibleIndex];
  const previousCandle = visibleHistory[Math.max(0, visibleIndex - 1)];
  const closes = visibleHistory.map((candle) => finite(candle.close));
  const recentCandles = visibleHistory.slice(-20);
  const rangeCandles = visibleHistory.slice(-21);
  const ranges = rangeCandles.map((candle, offset) => {
    const previous = rangeCandles[offset - 1];
    const previousClose = previous ? finite(previous.close, finite(candle.close)) : finite(candle.close);
    return Math.max(0, finite(candle.high) - finite(candle.low), Math.abs(finite(candle.high) - previousClose), Math.abs(finite(candle.low) - previousClose));
  });
  const atr = average(ranges.slice(-14));
  const returns = closes.slice(1).map((close, offset) => logReturn(close, closes[offset]));
  const recentReturns = returns.slice(-20);
  const volumeValues = visibleHistory.slice(-21).map((candle) => Math.max(0, finite(candle.tickVolume)));
  const volumeMean = average(volumeValues); const volumeStd = deviation(volumeValues);
  const volumeMissing = !(typeof current.tickVolume === 'number' && Number.isFinite(current.tickVolume));
  const spreadMissing = !(typeof current.spreadPrice === 'number' && Number.isFinite(current.spreadPrice));
  const price = finite(current.close);
  const range = Math.max(0, finite(current.high) - finite(current.low));
  const body = finite(current.close) - finite(current.open);
  const fast = ema(closes.slice(-30), 8); const slow = ema(closes.slice(-30), 21);
  const shortVolatility = deviation(recentReturns.slice(-5));
  const longVolatility = deviation(recentReturns);
  const previousRanges = ranges.slice(0, -1);
  const shortRange = average(previousRanges.slice(-5));
  const longRange = average(previousRanges.slice(-20));
  const currentTrueRange = ranges.at(-1) ?? 0;
  const shortVolume = average(volumeValues.slice(-3));
  const longVolume = average(volumeValues.slice(-20));
  const spreadValues = visibleHistory
    .slice(-21)
    .flatMap((candle) => (
      typeof candle.spreadPrice === 'number' && Number.isFinite(candle.spreadPrice)
        ? [Math.max(0, candle.spreadPrice)]
        : []
    ));
  const previousSpreadMean = average(spreadValues.slice(0, -1).slice(-20));
  const currentSpread = Math.max(0, finite(current.spreadPrice));
  const efficiencyCloses = closes.slice(-6);
  const efficiencyPath = efficiencyCloses
    .slice(1)
    .reduce(
      (sum, close, offset) => sum + Math.abs(close - efficiencyCloses[offset]),
      0
    );
  const efficiencyMove = efficiencyCloses.length >= 2
    ? efficiencyCloses.at(-1)! - efficiencyCloses[0]
    : 0;
  const breakoutHistory = visibleHistory.slice(-21, -1);
  const breakoutHigh = breakoutHistory.length
    ? Math.max(...breakoutHistory.map((candle) => finite(candle.high)))
    : price;
  const breakoutLow = breakoutHistory.length
    ? Math.min(...breakoutHistory.map((candle) => finite(candle.low)))
    : price;
  const breakoutRange = breakoutHigh - breakoutLow;
  const recentThreeReturn = average(recentReturns.slice(-3));
  const previousThreeReturn = average(recentReturns.slice(-6, -3));
  const parkinsonVariance = average(recentCandles.map((candle) => {
    const high = finite(candle.high); const low = finite(candle.low);
    return high > 0 && low > 0 && high >= low ? Math.log(high / low) ** 2 / (4 * Math.log(2)) : 0;
  }));
  const garmanKlassVariance = average(recentCandles.map((candle) => {
    const high = finite(candle.high); const low = finite(candle.low);
    const open = finite(candle.open); const close = finite(candle.close);
    if (!(high > 0 && low > 0 && open > 0 && close > 0 && high >= low)) return 0;
    return .5 * Math.log(high / low) ** 2 - (2 * Math.log(2) - 1) * Math.log(close / open) ** 2;
  }));
  const closeTime = asMs(current.timestamp) + timeframeMinutes[timeframe] * 60_000;
  const ageMinutes = Math.max(0, (decisionMs - closeTime) / 60_000);
  const valid = visibleHistory.length >= 21 && atr > Number.EPSILON && price > 0;
  // Reference levels exclude the current completed candle.  Consequently a
  // sweep is knowable at decisionAt but cannot peek into the next bar.  The
  // tolerance combines prior volatility and the executable spread so tiny
  // floating-point breaches are not mislabeled as liquidity events.
  const reference = visibleHistory.slice(-21, -1);
  const priorRanges = reference.map((candle, offset) => {
    const prior = reference[offset - 1];
    const priorClose = prior ? finite(prior.close, finite(candle.close)) : finite(candle.close);
    return Math.max(
      0,
      finite(candle.high) - finite(candle.low),
      Math.abs(finite(candle.high) - priorClose),
      Math.abs(finite(candle.low) - priorClose)
    );
  });
  const priorAtr = average(priorRanges.slice(-14));
  const structureScale = Math.max(priorAtr, Number.EPSILON);
  const tolerance = Math.max(.05 * priorAtr, 2 * currentSpread);
  const priorHigh = reference.length
    ? Math.max(...reference.map((candle) => finite(candle.high)))
    : price;
  const priorLow = reference.length
    ? Math.min(...reference.map((candle) => finite(candle.low)))
    : price;
  const equalHighTouches = reference.filter((candle) =>
    Math.abs(finite(candle.high) - priorHigh) <= tolerance).length;
  const equalLowTouches = reference.filter((candle) =>
    Math.abs(finite(candle.low) - priorLow) <= tolerance).length;
  const bodyTop = Math.max(finite(current.open), price);
  const bodyBottom = Math.min(finite(current.open), price);
  const upperWick = Math.max(0, finite(current.high) - bodyTop);
  const lowerWick = Math.max(0, bodyBottom - finite(current.low));
  const upperSweep = finite(current.high) > priorHigh + tolerance
    && price < priorHigh
    ? (finite(current.high) - priorHigh) / structureScale
    : 0;
  const lowerSweep = finite(current.low) < priorLow - tolerance
    && price > priorLow
    ? (priorLow - finite(current.low)) / structureScale
    : 0;
  const bodyFraction = range > Number.EPSILON
    ? Math.abs(body) / range
    : 0;
  const signedDisplacement = body / structureScale
    * bodyFraction
    * Math.max(1, currentTrueRange / Math.max(shortRange, Number.EPSILON));
  const twoBarsBack = visibleHistory.at(-3);
  const bullishGap = twoBarsBack
    && finite(current.low) > finite(twoBarsBack.high) + tolerance
    ? (finite(current.low) - finite(twoBarsBack.high)) / structureScale
    : 0;
  const bearishGap = twoBarsBack
    && finite(current.high) < finite(twoBarsBack.low) - tolerance
    ? (finite(twoBarsBack.low) - finite(current.high)) / structureScale
    : 0;
  const previousShortRange = average(priorRanges.slice(-5));
  const previousLongRange = average(priorRanges.slice(-20));
  const compressionBeforeMove = previousLongRange > Number.EPSILON
    ? clip(1 - (previousShortRange / previousLongRange), -2, 1)
    : 0;
  const referenceVolumes = reference
    .map((candle) => finite(candle.tickVolume, Number.NaN))
    .filter((value) => Number.isFinite(value) && value >= 0);
  const referenceVolumeMean = average(referenceVolumes);
  const currentVolumeAvailable = typeof current.tickVolume === 'number'
    && Number.isFinite(current.tickVolume)
    && current.tickVolume >= 0;
  const structure: UnifiedMarketStructureFrame = valid && priorAtr > Number.EPSILON
    ? {
        quality: clip(
          .70 * (reference.length / 20)
            + .30 * (currentVolumeAvailable ? referenceVolumes.length / 20 : 0),
          0,
          1
        ),
        referenceBars: reference.length,
        priorHighDistanceAtr: clip((priorHigh - price) / structureScale, -10, 10),
        priorLowDistanceAtr: clip((price - priorLow) / structureScale, -10, 10),
        // A pool requires at least two independent touches.  A single swing
        // extreme is not presented to the user as an equal-high/low pool.
        equalHighPoolStrength: equalHighTouches >= 2
          ? clip(equalHighTouches / Math.max(2, reference.length), 0, 1)
          : 0,
        equalLowPoolStrength: equalLowTouches >= 2
          ? clip(equalLowTouches / Math.max(2, reference.length), 0, 1)
          : 0,
        upperSweepReclaimAtr: clip(upperSweep, 0, 10),
        lowerSweepReclaimAtr: clip(lowerSweep, 0, 10),
        upperRejectionWickAtr: clip(upperWick / structureScale, 0, 10),
        lowerRejectionWickAtr: clip(lowerWick / structureScale, 0, 10),
        bullishDisplacement: clip(Math.max(0, signedDisplacement), 0, 10),
        bearishDisplacement: clip(Math.max(0, -signedDisplacement), 0, 10),
        bullishImbalanceAtr: clip(bullishGap, 0, 10),
        bearishImbalanceAtr: clip(bearishGap, 0, 10),
        compressionBeforeMove,
        tickActivityExpansion: currentVolumeAvailable && referenceVolumeMean > Number.EPSILON
          ? clip(current.tickVolume! / referenceVolumeMean, 0, 10)
          : 0
      }
    : emptyMarketStructureFrame();
  const vector = [
    clip(ageMinutes / Math.max(1, timeframeMinutes[timeframe] * 4), 0, 1), valid ? 1 : 0,
    logReturn(price, finite(previousCandle?.close, price)),
    logReturn(price, finite(visibleHistory[Math.max(0, visibleIndex - 3)]?.close, price)),
    logReturn(price, finite(visibleHistory[Math.max(0, visibleIndex - 12)]?.close, price)),
    clip(atr / price, -1, 1),
    clip(body / Math.max(atr, Number.EPSILON), -10, 10),
    clip(range / Math.max(atr, Number.EPSILON), 0, 10),
    range > Number.EPSILON ? clip((price - finite(current.low)) / range, 0, 1) : .5,
    clip((fast - slow) / Math.max(atr, Number.EPSILON), -10, 10),
    clip(deviation(recentReturns), 0, 1),
    clip(Math.sqrt(Math.max(0, parkinsonVariance)), 0, 1),
    clip(Math.sqrt(Math.max(0, garmanKlassVariance)), 0, 1),
    clip(standardizedMoment(recentReturns, 3), -10, 10),
    clip(standardizedMoment(recentReturns, 4), -10, 10),
    clip(autocorrelation(recentReturns), -1, 1),
    volumeStd > Number.EPSILON ? clip((finite(current.tickVolume) - volumeMean) / volumeStd, -10, 10) : 0,
    volumeMissing ? 1 : 0,
    clip(Math.max(0, finite(current.spreadPrice)) / Math.max(price, Number.EPSILON), 0, 1),
    spreadMissing ? 1 : 0,
    Math.sign(fast - slow),
    clip((finite(current.open) - finite(previousCandle?.close, finite(current.open))) / Math.max(atr, Number.EPSILON), -10, 10),
    longVolatility > Number.EPSILON
      ? clip(shortVolatility / longVolatility, 0, 10)
      : 0,
    longRange > Number.EPSILON ? clip(shortRange / longRange, 0, 10) : 0,
    shortRange > Number.EPSILON
      ? clip(currentTrueRange / shortRange, 0, 10)
      : 0,
    longVolume > Number.EPSILON
      ? clip(shortVolume / longVolume, 0, 10)
      : 0,
    !spreadMissing && previousSpreadMean > Number.EPSILON
      ? clip(currentSpread / previousSpreadMean, 0, 10)
      : 0,
    efficiencyPath > Number.EPSILON
      ? clip(efficiencyMove / efficiencyPath, -1, 1)
      : 0,
    breakoutRange > Number.EPSILON
      ? clip((2 * ((price - breakoutLow) / breakoutRange)) - 1, -2, 2)
      : 0,
    longVolatility > Number.EPSILON
      ? clip((recentThreeReturn - previousThreeReturn) / longVolatility, -10, 10)
      : 0
  ];
  return { vector: vector.map((value) => Number.isFinite(value) ? value : 0), valid, structure };
}

/**
 * Build the one causal feature contract used by all horizon heads.  M1 is the
 * trigger context, M5 the setup context, and M15/H1/H4/D1 the regime context;
 * none of them can read a still-forming candle.
 */
export function buildUnifiedMarketState(
  symbol: string,
  decisionAt: Date,
  series: Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>,
  calendar: CalendarSnapshot,
  news: NewsSnapshot = {
    features: new Array(NEWS_SNAPSHOT_FEATURE_NAMES.length).fill(0),
    relevantClusterCount: 0,
    latestObservedAt: null,
    quality: 'missing',
    directionalScore: 0,
    confidence: 0,
    highImpact: 0,
    recentHighImpact: false,
    conflicting: false,
    blockingConflict: false,
    blockingRecentHighImpact: false,
    actionableDirectionalScore: 0,
    actionableConfidence: 0,
    conflictPolicy: {
      ...NEWS_BLOCKING_POLICY,
      observedConflictCount: 0,
      symbolDirectionalConflictCount: 0,
      actionableDirectionalCount: 0,
      blockingConflictCount: 0,
      strongestActionableWeight: 0
    },
    sourceCount: 0,
    ageMinutes: null
  },
  options: { seriesPrepared?: boolean } = {}
): UnifiedMarketState {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_UNIFIED_DECISION_TIMESTAMP');
  const instrument = buildUnifiedInstrumentIdentity(symbol);
  const features: number[] = [];
  const validTimeframes: UnifiedTimeframe[] = [];
  const marketStructure: UnifiedMarketStructureContext = {
    schemaVersion: 'unified-liquidity-structure-sidecar-v1',
    provenance: 'closed_ohlc_and_mt5_tick_volume',
    interpretation: 'observable_liquidity_proxy_not_participant_intent',
    timeframes: {}
  };
  for (const timeframe of UNIFIED_TIMEFRAMES) {
    const candles = options.seriesPrepared
      ? series[timeframe] ?? []
      : ordered(series[timeframe] ?? [], timeframe, decisionMs);
    const index = closedCandleIndex(candles, decisionAt, timeframe);
    const result = timeframeVector(candles, index, timeframe, decisionMs);
    features.push(...result.vector);
    marketStructure.timeframes[timeframe] = result.structure;
    if (result.valid) validTimeframes.push(timeframe);
  }
  const hour = decisionAt.getUTCHours() + decisionAt.getUTCMinutes() / 60;
  const weekday = decisionAt.getUTCDay();
  features.push(
    hour < 8 ? 1 : 0,
    hour >= 7 && hour < 16 ? 1 : 0,
    hour >= 13 && hour < 22 ? 1 : 0,
    hour >= 13 && hour < 16 ? 1 : 0,
    Math.sin(2 * Math.PI * hour / 24),
    Math.cos(2 * Math.PI * hour / 24),
    Math.sin(2 * Math.PI * weekday / 7),
    Math.cos(2 * Math.PI * weekday / 7),
    calendar.quality === 'missing' ? 1 : 0,
    news.quality === 'missing' ? 1 : 0,
    ...calendar.features,
    ...news.features,
    ...instrument.features
  );
  return {
    decisionAt: decisionAt.toISOString(),
    featureNames: UNIFIED_MARKET_FEATURE_NAMES,
    features,
    validTimeframes,
    instrument: {
      symbol: instrument.symbol,
      knownSymbol: instrument.knownSymbol,
      assetClass: instrument.assetClass
    },
    marketStructure,
    calendar,
    news
  };
}
