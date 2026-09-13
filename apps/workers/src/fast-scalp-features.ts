export type FastCandle = {
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume?: number;
  spread?: number;
};

export type OpeningObservation = {
  available?: boolean;
  observationSeconds?: number;
  firstMid?: number | null;
  lastMid?: number | null;
  highMid?: number | null;
  lowMid?: number | null;
  meanSpreadPrice?: number | null;
  maxSpreadPrice?: number | null;
  tickCount?: number;
  upTicks?: number;
  downTicks?: number;
  observedAt?: string;
};

export type FastScalpSample = {
  timestamp: number | string;
  candle: FastCandle;
  opening?: OpeningObservation;
};

export type FastFeatureRow = {
  timestamp: string;
  decisionTimestamp: string;
  symbol: string;
  price: number;
  atr: number;
  spreadPoints: number;
  features: number[];
  labelDirection?: -1 | 0 | 1;
  rawReturn?: number;
  estimatedTotalCostReturn?: number;
  candle: FastCandle;
};

// Names are intentionally stable: the model artifact stores and validates the
// order, while the trend baseline in model-training uses several of these names.
export const FAST_SCALP_FEATURE_NAMES = [
  'rsi_centered',
  'atr_pct',
  'close_ema_fast_atr',
  'close_ema_slow_atr',
  'ema_spread_atr',
  'ema_fast_slope_4_atr',
  'macd_histogram_atr',
  'bollinger_position',
  'realized_volatility_10',
  'realized_volatility_30',
  'log_return_1',
  'log_return_3',
  'log_return_5',
  'log_return_16',
  'candle_body_atr',
  'candle_range_atr',
  'upper_wick_atr',
  'lower_wick_atr',
  'close_location',
  'volume_zscore_20',
  'volume_ratio_20',
  'spread_atr',
  'spread_pct',
  'opening_gap_atr',
  'opening_move_atr',
  'opening_range_atr',
  'opening_tick_imbalance',
  'opening_tick_count_log',
  'opening_spread_atr',
  'opening_max_spread_atr',
  'hour_sin',
  'hour_cos',
  'session_london',
  'session_new_york',
  'session_london_new_york_overlap',
  'regime_trend',
  'regime_range',
  'regime_high_volatility',
  'atr_change_4'
] as const;

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clamp = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, value));
const mean = (values: number[]): number =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
const std = (values: number[]): number => {
  if (values.length < 2) return 0;
  const center = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - center) ** 2)));
};
const timestampSeconds = (value: number | string): number => {
  const numeric = typeof value === 'number' ? value : Number(value);
  if (Number.isFinite(numeric)) return numeric > 2_000_000_000_000 ? numeric / 1000 : numeric;
  const parsed = new Date(String(value)).getTime();
  return Number.isFinite(parsed) ? parsed / 1000 : Number.NaN;
};
const pointSize = (symbol: string): number =>
  symbol.toUpperCase().endsWith('JPY') ? .001 : ['XAUUSD', 'DJIUSD'].includes(symbol.toUpperCase()) ? .01 : .00001;
const labelCostBuffer = (): number => Math.max(0, Math.min(2, Number.parseFloat(process.env.FAST_SCALP_LABEL_COST_BUFFER ?? '.25') || 0));
const labelEdgeAtr = (): number => Math.max(0, Math.min(1, Number.parseFloat(process.env.FAST_SCALP_LABEL_EDGE_ATR ?? '.03') || 0));
const safeRatio = (numerator: number, denominator: number): number =>
  Math.abs(denominator) > Number.EPSILON ? numerator / denominator : 0;
const logReturn = (current: number, previous: number): number =>
  current > 0 && previous > 0 ? Math.log(current / previous) : 0;
const rolling = (values: number[], end: number, length: number): number[] =>
  values.slice(Math.max(0, end - length + 1), end + 1);
const emaAt = (values: number[], end: number, period: number): number => {
  const start = Math.max(0, end - (period * 4));
  const alpha = 2 / (period + 1);
  let result = values[start] ?? 0;
  for (let index = start + 1; index <= end; index += 1) result = (values[index] * alpha) + (result * (1 - alpha));
  return result;
};

function atrAt(candles: FastCandle[], end: number, period = 14): number {
  const ranges: number[] = [];
  for (let index = Math.max(0, end - period + 1); index <= end; index += 1) {
    const current = candles[index];
    const previousClose = index > 0 ? candles[index - 1].close : current.close;
    ranges.push(Math.max(current.high - current.low, Math.abs(current.high - previousClose), Math.abs(current.low - previousClose)));
  }
  return mean(ranges);
}

function rsiAt(closes: number[], end: number, period = 14): number {
  const gains: number[] = [];
  const losses: number[] = [];
  for (let index = Math.max(1, end - period + 1); index <= end; index += 1) {
    const change = closes[index] - closes[index - 1];
    gains.push(Math.max(0, change));
    losses.push(Math.max(0, -change));
  }
  const averageGain = mean(gains);
  const averageLoss = mean(losses);
  return averageLoss <= Number.EPSILON ? 50 : 100 - (100 / (1 + (averageGain / averageLoss)));
}

function openingValues(sample: FastScalpSample, fallbackPrice: number): {
  entry: number;
  first: number;
  last: number;
  high: number;
  low: number;
  spread: number;
  maxSpread: number;
  tickCount: number;
  imbalance: number;
} | null {
  const opening = sample.opening ?? {};
  if (opening.available !== true) return null;
  const entry = finite(opening.lastMid, fallbackPrice);
  const first = finite(opening.firstMid, entry);
  const high = finite(opening.highMid, entry);
  const low = finite(opening.lowMid, entry);
  const spread = Math.max(0, finite(opening.meanSpreadPrice));
  const maxSpread = Math.max(spread, finite(opening.maxSpreadPrice, spread));
  const up = Math.max(0, finite(opening.upTicks));
  const down = Math.max(0, finite(opening.downTicks));
  const totalMoves = up + down;
  return {
    entry: entry > 0 ? entry : fallbackPrice,
    first: first > 0 ? first : fallbackPrice,
    last: entry > 0 ? entry : fallbackPrice,
    high: high > 0 ? high : fallbackPrice,
    low: low > 0 ? low : fallbackPrice,
    spread,
    maxSpread,
    tickCount: Math.max(0, finite(opening.tickCount)),
    imbalance: totalMoves > 0 ? (up - down) / totalMoves : 0
  };
}

/** Build an inference/training vector for the target M1 candle. */
export function buildFastScalpFeature(
  samples: FastScalpSample[],
  index: number,
  symbol: string,
  openingSeconds = 5,
): FastFeatureRow | null {
  if (index < 60 || index >= samples.length) return null;
  const target = samples[index];
  const targetTimestamp = timestampSeconds(target.timestamp);
  if (!Number.isFinite(targetTimestamp)) return null;
  const candles = samples.map((sample) => ({
    open: finite(sample.candle.open),
    high: finite(sample.candle.high),
    low: finite(sample.candle.low),
    close: finite(sample.candle.close),
    tickVolume: Math.max(0, finite(sample.candle.tickVolume)),
    spread: Math.max(0, finite(sample.candle.spread))
  }));
  const current = candles[index];
  const previous = candles[index - 1];
  if (!current || !previous || current.open <= 0 || previous.close <= 0) return null;
  const opening = openingValues(target, current.open);
  if (!opening) return null;
  const historyEnd = index - 1;
  const historyCloses = candles.slice(0, index).map((candle) => candle.close);
  const atr = atrAt(candles, historyEnd, 14);
  if (!(atr > Number.EPSILON)) return null;
  const emaFast = emaAt(historyCloses, historyEnd, 5);
  const emaSlow = emaAt(historyCloses, historyEnd, 20);
  const emaLong = emaAt(historyCloses, historyEnd, 50);
  const emaFastPrevious = emaAt(historyCloses, Math.max(0, historyEnd - 4), 5);
  const macdFast = emaAt(historyCloses, historyEnd, 12);
  const macdSlow = emaAt(historyCloses, historyEnd, 26);
  const macdPreviousFast = emaAt(historyCloses, Math.max(0, historyEnd - 4), 12);
  const macdPreviousSlow = emaAt(historyCloses, Math.max(0, historyEnd - 4), 26);
  const macdHistogram = (macdFast - macdSlow) - (macdPreviousFast - macdPreviousSlow);
  const closeWindow = rolling(historyCloses, historyEnd, 20);
  const middle = mean(closeWindow);
  const deviation = std(closeWindow);
  // Build returns strictly from completed bars.  The previous implementation
  // used the first value in the sliced array as its own predecessor, which
  // silently inserted a zero return and biased the volatility features.
  const returnStart = Math.max(1, historyEnd - 30);
  const returns = historyCloses.slice(returnStart, historyEnd + 1)
    .map((close, offset) => logReturn(close, historyCloses[returnStart + offset - 1]));
  const returnAt = (bars: number): number => logReturn(historyCloses[historyEnd], historyCloses[Math.max(0, historyEnd - bars)]);
  const shortVol = std(returns.slice(-10));
  const longVol = std(returns.slice(-30));
  // The target candle is still forming at decision time.  Candle-shape
  // features therefore come from the last completed candle, never from the
  // target's future high/low/close.
  const featureCandle = previous;
  const range = Math.max(0, featureCandle.high - featureCandle.low);
  const bodyTop = Math.max(featureCandle.open, featureCandle.close);
  const bodyBottom = Math.min(featureCandle.open, featureCandle.close);
  const volumeWindow = rolling(candles.map((candle) => candle.tickVolume ?? 0), historyEnd, 20);
  const volumeMean = mean(volumeWindow);
  const volumeDeviation = std(volumeWindow);
  const volume = Math.max(0, previous.tickVolume ?? 0);
  const spreadPriceFromBar = Math.max(0, finite(previous.spread)) * pointSize(symbol);
  const spreadPrice = opening.spread > 0 ? opening.spread : spreadPriceFromBar;
  const spreadPoints = safeRatio(spreadPrice, pointSize(symbol));
  const regimeStrength = safeRatio(Math.abs(emaFast - emaLong), atr);
  const hour = new Date(targetTimestamp * 1000).getUTCHours() + (new Date(targetTimestamp * 1000).getUTCMinutes() / 60);
  const hourRadians = 2 * Math.PI * hour / 24;
  const london = hour >= 7 && hour < 16 ? 1 : 0;
  const newYork = hour >= 12 && hour < 21 ? 1 : 0;
  const overlap = hour >= 12 && hour < 16 ? 1 : 0;
  const openingMove = safeRatio(opening.last - opening.first, atr);
  const openingRange = safeRatio(opening.high - opening.low, atr);
  const features = [
    clamp((rsiAt(historyCloses, historyEnd) - 50) / 50, -2, 2),
    safeRatio(atr, opening.entry),
    safeRatio(opening.entry - emaFast, atr),
    safeRatio(opening.entry - emaSlow, atr),
    safeRatio(emaFast - emaSlow, atr),
    safeRatio(emaFast - emaFastPrevious, atr),
    safeRatio(macdHistogram, atr),
    deviation > Number.EPSILON ? clamp((opening.entry - (middle - (2 * deviation))) / (4 * deviation), -2, 3) : .5,
    shortVol,
    longVol,
    returnAt(1),
    returnAt(3),
    returnAt(5),
    returnAt(16),
    safeRatio(bodyTop - bodyBottom, atr),
    safeRatio(range, atr),
    safeRatio(featureCandle.high - bodyTop, atr),
    safeRatio(bodyBottom - featureCandle.low, atr),
    range > Number.EPSILON ? ((featureCandle.close - featureCandle.low) / range) * 2 - 1 : 0,
    volumeDeviation > Number.EPSILON ? (volume - volumeMean) / volumeDeviation : 0,
    volumeMean > Number.EPSILON ? volume / volumeMean : 1,
    safeRatio(spreadPrice, atr),
    safeRatio(spreadPrice, opening.entry),
    safeRatio(current.open - previous.close, atr),
    openingMove,
    openingRange,
    opening.imbalance,
    Math.log1p(opening.tickCount),
    safeRatio(opening.spread, atr),
    safeRatio(opening.maxSpread, atr),
    Math.sin(hourRadians),
    Math.cos(hourRadians),
    london,
    newYork,
    overlap,
    regimeStrength > 1 ? 1 : 0,
    regimeStrength <= 1 ? 1 : 0,
    longVol > .0015 ? 1 : 0,
    safeRatio(atr - atrAt(candles, Math.max(0, historyEnd - 4), 14), atr)
  ].map((value) => Number.isFinite(value) ? clamp(value, -20, 20) : 0);
  if (features.length !== FAST_SCALP_FEATURE_NAMES.length) return null;
  const decisionAt = new Date((targetTimestamp + openingSeconds) * 1000);
  const rawReturn = safeRatio(current.close - opening.entry, opening.entry);
  const slippagePrice = Math.max(opening.spread * .15, atr * .01);
  const totalCost = safeRatio(opening.spread + slippagePrice, opening.entry);
  return {
    timestamp: new Date(targetTimestamp * 1000).toISOString(),
    decisionTimestamp: decisionAt.toISOString(),
    symbol,
    price: opening.entry,
    atr,
    spreadPoints,
    features,
    rawReturn,
    estimatedTotalCostReturn: totalCost,
    candle: current
  };
}

export function buildFastScalpTrainingRows(
  samples: FastScalpSample[],
  symbol: string,
  openingSeconds = 5,
): FastFeatureRow[] {
  const rows: FastFeatureRow[] = [];
  for (let index = 60; index < samples.length; index += 1) {
    const timestamp = timestampSeconds(samples[index].timestamp);
    const previousTimestamp = timestampSeconds(samples[index - 1]?.timestamp);
    if (!Number.isFinite(timestamp) || !Number.isFinite(previousTimestamp) || timestamp - previousTimestamp !== 60) continue;
    const row = buildFastScalpFeature(samples, index, symbol, openingSeconds);
    if (!row || !Number.isFinite(row.rawReturn) || !Number.isFinite(row.estimatedTotalCostReturn)) continue;
    const rawReturn = row.rawReturn;
    const costReturn = row.estimatedTotalCostReturn;
    if (rawReturn === undefined || costReturn === undefined) continue;
    // The edge buffer is a training hyper-parameter, not an execution bypass:
    // the execution gate always subtracts the observed spread and slippage.
    const minimumEdge = Math.max(costReturn * labelCostBuffer(), safeRatio(row.atr, row.price) * labelEdgeAtr());
    const netLong = rawReturn - costReturn;
    const netShort = -rawReturn - costReturn;
    row.labelDirection = netLong > minimumEdge ? 1 : netShort > minimumEdge ? -1 : 0;
    rows.push(row);
  }
  return rows;
}
