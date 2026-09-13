export const H1_MILLISECONDS = 60 * 60 * 1000;

export const H1_CONTEXT_FEATURE_NAMES = [
  'h1_rsi_centered',
  'h1_atr_pct',
  'h1_close_ema_fast_atr',
  'h1_close_ema_slow_atr',
  'h1_ema_spread_atr',
  'h1_macd_histogram_atr',
  'h1_realized_volatility_20',
  'h1_trend_strength_clipped',
  'h1_log_return_1',
  'h1_log_return_4',
  'h1_regime_trend',
  'h1_regime_range',
  'h1_regime_high_volatility',
  'h1_regime_low_volatility'
] as const;

type SourceRow = Record<string, unknown>;

export type H1ContextPoint = {
  openTimestampMs: number;
  close: number;
  feature: SourceRow;
};

export type H1Context = {
  features: number[];
  candleTimestamp: string;
  closedAt: string;
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;

const safeRatio = (numerator: number, denominator: number): number =>
  denominator > Number.EPSILON ? numerator / denominator : 0;

const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));

const timestamp = (value: unknown): number => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  const time = parsed.getTime();
  return Number.isFinite(time) ? time : Number.NaN;
};

/**
 * Joins H1 candles and technical rows at the same candle-open timestamp.
 * The result is sorted once so every M15 row can resolve its context with a
 * binary search instead of repeatedly scanning the H1 history.
 */
export function createH1ContextSeries(candles: SourceRow[], features: SourceRow[]): H1ContextPoint[] {
  const featureByTimestamp = new Map<number, SourceRow>();
  for (const feature of features) {
    const openTimestampMs = timestamp(feature.timestamp);
    if (Number.isFinite(openTimestampMs)) featureByTimestamp.set(openTimestampMs, feature);
  }

  const points: H1ContextPoint[] = [];
  for (const candle of candles) {
    const openTimestampMs = timestamp(candle.timestamp);
    const feature = featureByTimestamp.get(openTimestampMs);
    const close = finite(candle.close);
    if (!Number.isFinite(openTimestampMs) || !feature || close <= 0) continue;
    points.push({ openTimestampMs, close, feature });
  }
  points.sort((left, right) => left.openTimestampMs - right.openTimestampMs);
  return points;
}

/**
 * Returns context from the newest H1 candle whose close time is no later than
 * the M15 decision time. In particular, at 14:15 the 14:00 H1 candle is still
 * forming, so the newest admissible H1 candle is the one opened at 13:00.
 */
export function buildH1ContextFeatures(decisionAt: Date, series: readonly H1ContextPoint[]): H1Context | null {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_H1_CONTEXT_TIMESTAMP');

  let low = 0;
  let high = series.length - 1;
  let selectedIndex = -1;
  while (low <= high) {
    const middle = Math.floor((low + high) / 2);
    if (series[middle].openTimestampMs + H1_MILLISECONDS <= decisionMs) {
      selectedIndex = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  if (selectedIndex < 0) return null;

  const selected = series[selectedIndex];
  const feature = selected.feature;
  const atr = finite(feature.atr);
  if (atr <= Number.EPSILON) return null;

  const previousClose = series[selectedIndex - 1]?.close ?? selected.close;
  const fourthPreviousClose = series[selectedIndex - 4]?.close ?? selected.close;
  const logReturn = (reference: number): number => reference > 0 ? Math.log(selected.close / reference) : 0;
  const regime = String(feature.regime ?? '');
  const emaFast = finite(feature.emaFast);
  const emaSlow = finite(feature.emaSlow);
  const features = [
    (finite(feature.rsi) - 50) / 50,
    safeRatio(atr, selected.close),
    safeRatio(selected.close - emaFast, atr),
    safeRatio(selected.close - emaSlow, atr),
    safeRatio(emaFast - emaSlow, atr),
    safeRatio(finite(feature.macd) - finite(feature.macdSignal), atr),
    finite(feature.volatility),
    clip(finite(feature.trendStrength), 0, 10),
    logReturn(previousClose),
    logReturn(fourthPreviousClose),
    regime === 'trend' ? 1 : 0,
    regime === 'range' ? 1 : 0,
    regime === 'high_volatility' ? 1 : 0,
    regime === 'low_volatility' ? 1 : 0
  ];
  if (features.some((value) => !Number.isFinite(value))) return null;

  return {
    features,
    candleTimestamp: new Date(selected.openTimestampMs).toISOString(),
    closedAt: new Date(selected.openTimestampMs + H1_MILLISECONDS).toISOString()
  };
}
