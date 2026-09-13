type RecordDocument = Record<string, any>;

export const MARKET_STRUCTURE_GEOMETRY_VERSION = 'market-structure-geometry-v2' as const;
export const MARKET_STRUCTURE_LEVEL_VERSION = 'market-structure-level-v2' as const;
export const MARKET_STRUCTURE_PROBABILITY_REPLAY_VERSION = 'market-structure-probability-replay-v2' as const;

const MINUTE_MS = 60_000;
const MIN_CORE_BARS = 20;
const MAX_STRUCTURE_BARS = 240;
const DEFAULT_REPLAY_BARS = 30;
const MIN_NET_REWARD_TO_RISK = 2;
const MAX_NET_REWARD_TO_RISK = 8;

type Direction = 'buy' | 'sell';

export type MarketStructureLevelKind =
  | 'swing_high'
  | 'swing_low'
  | 'sweep_extreme'
  | 'sweep_reclaim'
  | 'equal_high_pool'
  | 'equal_low_pool'
  | 'fvg_upper_boundary'
  | 'fvg_lower_boundary'
  | 'fvg_fill'
  | 'session_high'
  | 'session_low'
  | 'previous_day_high'
  | 'previous_day_low'
  | 'bos_proxy'
  | 'choch_proxy';

export type MarketStructureLevelV2 = {
  schemaVersion: typeof MARKET_STRUCTURE_LEVEL_VERSION;
  id: string;
  kind: MarketStructureLevelKind;
  side: 'above' | 'below';
  price: number;
  eventTime: string;
  availableAt: string;
  quality: number;
  source: string;
  status: 'active' | 'broken' | 'filled' | 'reclaimed';
  causalConfirmationBars: number;
};

export type MarketStructureGeometryInput = {
  experienceId?: unknown;
  symbol: unknown;
  trainingSymbol: unknown;
  direction: unknown;
  decisionAt: unknown;
  entryPrice: unknown;
  currentStopLoss: unknown;
  currentTakeProfit: unknown;
  transactionCostR: unknown;
  brokerMinimumDistancePrice?: unknown;
  candles: unknown[];
  replayHorizonBars?: unknown;
};

type Candle = {
  timestamp: number;
  availableAt: number;
  open: number;
  high: number;
  low: number;
  close: number;
  spreadPrice: number;
  spreadSource: 'observed_spread_price' | 'derived_symbol_point_size';
};

type Pivot = {
  index: number;
  kind: 'high' | 'low';
  price: number;
  eventTime: number;
  availableAt: number;
  quality: number;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const positive = (value: unknown): number | null => {
  const number = finite(value);
  return number !== null && number > 0 ? number : null;
};

const nonNegative = (value: unknown): number | null => {
  const number = finite(value);
  return number !== null && number >= 0 ? number : null;
};

const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as RecordDocument : {};

const instant = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

const iso = (milliseconds: number): string => new Date(milliseconds).toISOString();
const rounded = (value: number, digits = 6): number => Number(value.toFixed(digits));
const clipped = (value: number, low = 0, high = 1): number => Math.max(low, Math.min(high, value));

function pointSize(symbol: string): number | null {
  if (/^(XAU|XAG)/.test(symbol)) return .01;
  if (/^(BTC|ETH|SOL)/.test(symbol)) return .01;
  if (symbol.includes('JPY')) return .001;
  if (/^[A-Z]{6}$/.test(symbol)) return .00001;
  if (/^(US|DE|UK|JP|HK|AUS)[A-Z0-9]*/.test(symbol)) return .01;
  return null;
}

function validCandle(value: unknown, symbol: string): Candle | null {
  const candle = record(value);
  const candleSymbol = typeof candle.symbol === 'string' ? candle.symbol.trim().toUpperCase() : '';
  const timeframe = typeof candle.timeframe === 'string' ? candle.timeframe.trim().toUpperCase() : '';
  const timestamp = instant(candle.timestamp);
  const eventTime = instant(candle.eventTime);
  const availableAt = instant(candle.availableTime ?? candle.availableAt);
  const open = positive(candle.open);
  const high = positive(candle.high);
  const low = positive(candle.low);
  const close = positive(candle.close);
  const spreadPoints = nonNegative(candle.spread ?? candle.spreadPoints);
  const explicitSpreadPrice = nonNegative(candle.spreadPrice);
  const point = pointSize(symbol);
  const spreadPrice = explicitSpreadPrice ?? (
    spreadPoints !== null && point !== null ? spreadPoints * point : null
  );
  if (
    !Number.isFinite(timestamp)
    || (candleSymbol !== '' && candleSymbol !== symbol)
    || (timeframe !== '' && timeframe !== 'M1')
    || eventTime !== timestamp
    || availableAt < timestamp + MINUTE_MS
    || availableAt > timestamp + MINUTE_MS + 1_000
    || candle.isClosed !== true
    || candle.schemaVersion !== 'market-observation-v2'
    || candle.source !== 'MT5'
    || open === null || high === null || low === null || close === null
    || high < Math.max(open, close)
    || low > Math.min(open, close)
    || high < low
    || spreadPrice === null
  ) return null;
  return {
    timestamp, availableAt, open, high, low, close,
    spreadPrice,
    spreadSource: explicitSpreadPrice === null ? 'derived_symbol_point_size' : 'observed_spread_price'
  };
}

function normalizedCandles(values: unknown[], symbol: string): { candles: Candle[]; duplicate: boolean } {
  const candles = values.map((value) => validCandle(value, symbol))
    .filter((value): value is Candle => value !== null)
    .sort((left, right) => left.timestamp - right.timestamp);
  for (let index = 1; index < candles.length; index += 1) {
    if (candles[index]!.timestamp === candles[index - 1]!.timestamp) return { candles: [], duplicate: true };
  }
  return { candles, duplicate: false };
}

function contiguousSuffix(values: Candle[], maximumBars: number): Candle[] {
  if (!values.length) return [];
  let start = values.length - 1;
  while (
    start > 0
    && values[start]!.timestamp - values[start - 1]!.timestamp === MINUTE_MS
    && values.length - start < maximumBars
  ) start -= 1;
  return values.slice(start);
}

function quantile(values: number[], probability: number): number {
  if (!values.length) return 0;
  const ordered = [...values].sort((left, right) => left - right);
  const position = clipped(probability) * (ordered.length - 1);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return ordered[lower]!;
  return ordered[lower]! + (ordered[upper]! - ordered[lower]!) * (position - lower);
}

function trueRanges(candles: Candle[]): number[] {
  return candles.map((candle, index) => {
    const previousClose = candles[index - 1]?.close ?? candle.open;
    return Math.max(
      candle.high - candle.low,
      Math.abs(candle.high - previousClose),
      Math.abs(candle.low - previousClose)
    );
  });
}

function level(input: Omit<MarketStructureLevelV2, 'schemaVersion' | 'id' | 'price' | 'quality'> & {
  price: number;
  quality: number;
}): MarketStructureLevelV2 {
  const price = rounded(input.price);
  return {
    schemaVersion: MARKET_STRUCTURE_LEVEL_VERSION,
    id: `${input.kind}:${input.eventTime}:${price}`,
    ...input,
    price,
    quality: rounded(clipped(input.quality), 4)
  };
}

function laterStatus(
  candles: Candle[],
  from: number,
  kind: MarketStructureLevelKind,
  price: number,
  side: 'above' | 'below'
): MarketStructureLevelV2['status'] {
  const later = candles.slice(from + 1);
  if (kind === 'sweep_extreme' || kind === 'sweep_reclaim') return 'reclaimed';
  if (kind === 'fvg_upper_boundary' || kind === 'fvg_lower_boundary') {
    const filled = side === 'below'
      ? later.some((candle) => candle.low <= price)
      : later.some((candle) => candle.high >= price);
    return filled ? 'filled' : 'active';
  }
  const broken = side === 'above'
    ? later.some((candle) => candle.close > price)
    : later.some((candle) => candle.close < price);
  return broken ? 'broken' : 'active';
}

function pivots(candles: Candle[], atr: number): Pivot[] {
  const output: Pivot[] = [];
  for (let index = 2; index < candles.length - 2; index += 1) {
    const candle = candles[index]!;
    const neighbors = [candles[index - 2]!, candles[index - 1]!, candles[index + 1]!, candles[index + 2]!];
    const maxNeighbor = Math.max(...neighbors.map((item) => item.high));
    const minNeighbor = Math.min(...neighbors.map((item) => item.low));
    if (candle.high > maxNeighbor) {
      output.push({
        index, kind: 'high', price: candle.high, eventTime: candle.timestamp,
        availableAt: candles[index + 2]!.availableAt,
        quality: clipped(.5 + (candle.high - maxNeighbor) / Math.max(atr * 2, Number.EPSILON))
      });
    }
    if (candle.low < minNeighbor) {
      output.push({
        index, kind: 'low', price: candle.low, eventTime: candle.timestamp,
        availableAt: candles[index + 2]!.availableAt,
        quality: clipped(.5 + (minNeighbor - candle.low) / Math.max(atr * 2, Number.EPSILON))
      });
    }
  }
  return output;
}

function swingLevels(candles: Candle[], found: Pivot[]): MarketStructureLevelV2[] {
  return found.map((pivot) => {
    const side = pivot.kind === 'high' ? 'above' : 'below';
    const kind = pivot.kind === 'high' ? 'swing_high' : 'swing_low';
    return level({
      kind, side, price: pivot.price, eventTime: iso(pivot.eventTime), availableAt: iso(pivot.availableAt),
      quality: pivot.quality, source: 'closed_mt5_m1_fractal_2x2',
      status: laterStatus(candles, pivot.index, kind, pivot.price, side), causalConfirmationBars: 2
    });
  });
}

function equalPoolLevels(candles: Candle[], found: Pivot[], atr: number, spreadPrice: number): MarketStructureLevelV2[] {
  const output: MarketStructureLevelV2[] = [];
  const tolerance = Math.max(atr * .05, spreadPrice * 2, Number.EPSILON * 16);
  for (const kind of ['high', 'low'] as const) {
    const candidates = found.filter((pivot) => pivot.kind === kind);
    for (let index = candidates.length - 1; index > 0; index -= 1) {
      const current = candidates[index]!;
      const prior = [...candidates.slice(0, index)].reverse()
        .find((pivot) => Math.abs(pivot.price - current.price) <= tolerance);
      if (!prior) continue;
      const price = (prior.price + current.price) / 2;
      const side = kind === 'high' ? 'above' : 'below';
      const levelKind = kind === 'high' ? 'equal_high_pool' : 'equal_low_pool';
      output.push(level({
        kind: levelKind, side, price, eventTime: iso(current.eventTime), availableAt: iso(current.availableAt),
        quality: clipped(.6 + .2 * (1 - Math.abs(prior.price - current.price) / tolerance)),
        source: 'closed_mt5_m1_confirmed_fractal_pair',
        status: laterStatus(candles, current.index, levelKind, price, side), causalConfirmationBars: 2
      }));
      break;
    }
  }
  return output;
}

function sweepLevels(candles: Candle[], atr: number): MarketStructureLevelV2[] {
  const output: MarketStructureLevelV2[] = [];
  for (let index = 5; index < candles.length; index += 1) {
    const candle = candles[index]!;
    const history = candles.slice(Math.max(0, index - 20), index);
    if (history.length < 5) continue;
    const priorHigh = Math.max(...history.map((item) => item.high));
    const priorLow = Math.min(...history.map((item) => item.low));
    const highSweep = candle.high > priorHigh && candle.close < priorHigh;
    const lowSweep = candle.low < priorLow && candle.close > priorLow;
    if (!highSweep && !lowSweep) continue;
    const side = highSweep ? 'above' : 'below';
    const extreme = highSweep ? candle.high : candle.low;
    const reclaim = highSweep ? priorHigh : priorLow;
    const excursion = Math.abs(extreme - reclaim);
    const quality = clipped(.55 + excursion / Math.max(atr * 2, Number.EPSILON));
    output.push(level({
      kind: 'sweep_extreme', side, price: extreme, eventTime: iso(candle.timestamp),
      availableAt: iso(candle.availableAt), quality, source: 'closed_mt5_m1_prior_20_bar_sweep',
      status: 'reclaimed', causalConfirmationBars: 0
    }));
    output.push(level({
      kind: 'sweep_reclaim', side, price: reclaim, eventTime: iso(candle.timestamp),
      availableAt: iso(candle.availableAt), quality, source: 'closed_mt5_m1_close_back_inside_extreme',
      status: 'reclaimed', causalConfirmationBars: 0
    }));
  }
  return output.slice(-8);
}

function fvgLevels(candles: Candle[], atr: number): MarketStructureLevelV2[] {
  const output: MarketStructureLevelV2[] = [];
  for (let index = 2; index < candles.length; index += 1) {
    const first = candles[index - 2]!;
    const third = candles[index]!;
    const bullishGap = third.low > first.high;
    const bearishGap = third.high < first.low;
    if (!bullishGap && !bearishGap) continue;
    const lower = bullishGap ? first.high : third.high;
    const upper = bullishGap ? third.low : first.low;
    const quality = clipped(.45 + (upper - lower) / Math.max(atr * 2, Number.EPSILON));
    const later = candles.slice(index + 1);
    const lowerFilled = bullishGap
      ? later.some((candle) => candle.low <= lower)
      : later.some((candle) => candle.high >= lower);
    const upperFilled = bullishGap
      ? later.some((candle) => candle.low <= upper)
      : later.some((candle) => candle.high >= upper);
    const fullFill = bullishGap
      ? later.find((candle) => candle.low <= lower) ?? null
      : later.find((candle) => candle.high >= upper) ?? null;
    output.push(level({
      kind: 'fvg_lower_boundary', side: 'below', price: lower, eventTime: iso(third.timestamp),
      availableAt: iso(third.availableAt), quality, source: 'closed_mt5_m1_three_bar_imbalance',
      status: lowerFilled ? 'filled' : 'active', causalConfirmationBars: 0
    }));
    output.push(level({
      kind: 'fvg_upper_boundary', side: 'above', price: upper, eventTime: iso(third.timestamp),
      availableAt: iso(third.availableAt), quality, source: 'closed_mt5_m1_three_bar_imbalance',
      status: upperFilled ? 'filled' : 'active', causalConfirmationBars: 0
    }));
    if (fullFill) output.push(level({
      kind: 'fvg_fill', side: bullishGap ? 'below' : 'above',
      price: bullishGap ? lower : upper, eventTime: iso(fullFill.timestamp),
      availableAt: iso(fullFill.availableAt), quality,
      source: 'closed_mt5_m1_three_bar_imbalance_full_fill',
      status: 'filled', causalConfirmationBars: 0
    }));
  }
  return output.slice(-18);
}

function utcSession(timestamp: number): { id: string; start: number; end: number } {
  const date = new Date(timestamp);
  const midnight = Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate());
  const hour = date.getUTCHours();
  if (hour < 7) return { id: 'asia', start: midnight, end: midnight + 7 * 60 * MINUTE_MS };
  if (hour < 13) return { id: 'london', start: midnight + 7 * 60 * MINUTE_MS, end: midnight + 13 * 60 * MINUTE_MS };
  if (hour < 21) return { id: 'new_york', start: midnight + 13 * 60 * MINUTE_MS, end: midnight + 21 * 60 * MINUTE_MS };
  return { id: 'off_hours', start: midnight + 21 * 60 * MINUTE_MS, end: midnight + 24 * 60 * MINUTE_MS };
}

function extremeLevel(
  candles: Candle[],
  kind: 'session_high' | 'session_low' | 'previous_day_high' | 'previous_day_low',
  source: string
): MarketStructureLevelV2 | null {
  if (!candles.length) return null;
  const high = kind.endsWith('_high');
  const selected = candles.reduce((best, candle) => {
    if (high ? candle.high > best.high : candle.low < best.low) return candle;
    return best;
  });
  return level({
    kind, side: high ? 'above' : 'below', price: high ? selected.high : selected.low,
    eventTime: iso(selected.timestamp), availableAt: iso(selected.availableAt), quality: .7,
    source, status: 'active', causalConfirmationBars: 0
  });
}

function sessionLevels(allVisible: Candle[], decisionAt: number): MarketStructureLevelV2[] {
  const session = utcSession(decisionAt);
  const current = allVisible.filter((candle) => candle.timestamp >= session.start && candle.timestamp < session.end);
  const expectedLastClosedOpen = Math.floor(decisionAt / MINUTE_MS) * MINUTE_MS - MINUTE_MS;
  if (
    !current.length
    || current[0]!.timestamp !== session.start
    || current.at(-1)!.timestamp !== expectedLastClosedOpen
    || contiguousSuffix(current, current.length).length !== current.length
  ) return [];
  return [
    extremeLevel(current, 'session_high', `closed_mt5_m1_utc_${session.id}_to_decision`),
    extremeLevel(current, 'session_low', `closed_mt5_m1_utc_${session.id}_to_decision`)
  ].filter((item): item is MarketStructureLevelV2 => item !== null);
}

function previousDayLevels(allVisible: Candle[], decisionAt: number): MarketStructureLevelV2[] {
  const date = new Date(decisionAt);
  const todayStart = Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate());
  const previousStart = todayStart - 24 * 60 * MINUTE_MS;
  const previous = allVisible.filter((candle) => candle.timestamp >= previousStart && candle.timestamp < todayStart);
  if (previous.length !== 1_440) return [];
  for (let index = 1; index < previous.length; index += 1) {
    if (previous[index]!.timestamp - previous[index - 1]!.timestamp !== MINUTE_MS) return [];
  }
  if (previous[0]!.timestamp !== previousStart || previous.at(-1)!.timestamp !== todayStart - MINUTE_MS) return [];
  const currentDay = allVisible.filter((candle) => candle.timestamp >= todayStart);
  return [
    extremeLevel(previous, 'previous_day_high', 'complete_closed_mt5_m1_previous_utc_day'),
    extremeLevel(previous, 'previous_day_low', 'complete_closed_mt5_m1_previous_utc_day')
  ].filter((item): item is MarketStructureLevelV2 => item !== null)
    .map((item) => ({
      ...item,
      availableAt: iso(todayStart),
      status: item.side === 'above'
        ? currentDay.some((candle) => candle.close > item.price) ? 'broken' as const : 'active' as const
        : currentDay.some((candle) => candle.close < item.price) ? 'broken' as const : 'active' as const
    }));
}

function structureBreakLevels(candles: Candle[], found: Pivot[], atr: number): MarketStructureLevelV2[] {
  const output: MarketStructureLevelV2[] = [];
  for (let index = 0; index < candles.length; index += 1) {
    const candle = candles[index]!;
    const known = found.filter((pivot) => pivot.index < index && pivot.availableAt <= candle.availableAt);
    const highs = known.filter((pivot) => pivot.kind === 'high');
    const lows = known.filter((pivot) => pivot.kind === 'low');
    const lastHigh = highs.at(-1);
    const lastLow = lows.at(-1);
    if (!lastHigh || !lastLow) continue;
    const previousHigh = highs.at(-2);
    const previousLow = lows.at(-2);
    const priorBias: 'bullish' | 'bearish' | 'neutral' = previousHigh && previousLow
      ? lastHigh.price > previousHigh.price && lastLow.price > previousLow.price
        ? 'bullish'
        : lastHigh.price < previousHigh.price && lastLow.price < previousLow.price
          ? 'bearish'
          : 'neutral'
      : 'neutral';
    const breaksHigh = candle.close > lastHigh.price
      && (candles[index - 1]?.close ?? Number.NEGATIVE_INFINITY) <= lastHigh.price;
    const breaksLow = candle.close < lastLow.price
      && (candles[index - 1]?.close ?? Number.POSITIVE_INFINITY) >= lastLow.price;
    if (!breaksHigh && !breaksLow) continue;
    const breakDirection = breaksHigh ? 'bullish' : 'bearish';
    const kind = priorBias !== 'neutral' && priorBias !== breakDirection ? 'choch_proxy' : 'bos_proxy';
    const broken = breaksHigh ? lastHigh : lastLow;
    output.push(level({
      kind, side: breaksHigh ? 'above' : 'below', price: broken.price,
      eventTime: iso(candle.timestamp), availableAt: iso(candle.availableAt),
      quality: clipped(.55 + Math.abs(candle.close - broken.price) / Math.max(atr * 2, Number.EPSILON)),
      source: 'closed_mt5_m1_confirmed_swing_close_break_proxy', status: 'broken', causalConfirmationBars: 0
    }));
  }
  return output.slice(-6);
}

function deduplicatedLevels(levels: MarketStructureLevelV2[]): MarketStructureLevelV2[] {
  const unique = new Map<string, MarketStructureLevelV2>();
  for (const item of levels) unique.set(item.id, item);
  return [...unique.values()].sort((left, right) => {
    const time = Date.parse(left.availableAt) - Date.parse(right.availableAt);
    return time || left.price - right.price || left.kind.localeCompare(right.kind);
  });
}

function exactFutureBars(candles: Candle[], decisionAt: number, bars: number): Candle[] | null {
  const startAt = Math.ceil(decisionAt / MINUTE_MS) * MINUTE_MS;
  const byTimestamp = new Map(candles.map((candle) => [candle.timestamp, candle]));
  const output: Candle[] = [];
  for (let index = 0; index < bars; index += 1) {
    const candle = byTimestamp.get(startAt + index * MINUTE_MS);
    if (!candle) return null;
    output.push(candle);
  }
  return output;
}

function probabilityReplay(input: {
  candles: Candle[];
  decisionAt: number;
  direction: Direction;
  stop: number | null;
  target: number | null;
  eligible: boolean;
  horizonBars: number;
  exclusions: string[];
}): Record<string, unknown> {
  const base = {
    contractVersion: MARKET_STRUCTURE_PROBABILITY_REPLAY_VERSION,
    estimand: 'P(TP_before_SL_given_market_structure_geometry_v2)',
    datasetUse: 'shadow_supervised_probability_label_only',
    featureSnapshotContractVersion: MARKET_STRUCTURE_GEOMETRY_VERSION,
    targetDefinition: 'first_unambiguous_passage_of_shadow_tp_before_shadow_sl_within_fixed_m1_horizon',
    labelLeakageGuard: 'features_available_at_or_before_decision_label_strictly_after_decision',
    featureObservedAt: Number.isFinite(input.decisionAt) ? iso(input.decisionAt) : null,
    probability: null,
    probabilityStatus: 'requires_out_of_sample_model_fit',
    tpBeforeSl: null,
    outcome: 'excluded',
    labelAvailableAt: null,
    barsEvaluated: 0,
    horizonBars: input.horizonBars,
    sameBarOrderingPolicy: 'ambiguous_excluded',
    rowEligibleForProbabilityTraining: false,
    exclusionReasons: [...new Set(input.exclusions)],
    executionAuthority: false,
    automaticOrderMutation: false
  };
  if (!input.eligible || input.stop === null || input.target === null) return base;
  const path = exactFutureBars(input.candles, input.decisionAt, input.horizonBars);
  if (!path) return { ...base, outcome: 'insufficient_path', exclusionReasons: ['FUTURE_PATH_GAP'] };
  for (let index = 0; index < path.length; index += 1) {
    const candle = path[index]!;
    const stopHit = input.direction === 'buy' ? candle.low <= input.stop : candle.high >= input.stop;
    const targetHit = input.direction === 'buy' ? candle.high >= input.target : candle.low <= input.target;
    if (stopHit && targetHit) return {
      ...base, outcome: 'ambiguous', labelAvailableAt: iso(candle.availableAt), barsEvaluated: index + 1,
      exclusionReasons: ['SAME_BAR_FIRST_PASSAGE_AMBIGUOUS']
    };
    if (stopHit || targetHit) return {
      ...base,
      tpBeforeSl: targetHit ? 1 : 0,
      outcome: targetHit ? 'tp_before_sl' : 'sl_before_tp',
      labelAvailableAt: iso(candle.availableAt),
      barsEvaluated: index + 1,
      rowEligibleForProbabilityTraining: true,
      exclusionReasons: []
    };
  }
  return {
    ...base, outcome: 'right_censored_horizon', labelAvailableAt: iso(path.at(-1)!.availableAt),
    barsEvaluated: path.length, exclusionReasons: ['RIGHT_CENSORED_HORIZON']
  };
}

function excludedOutput(input: {
  experienceId: string;
  symbol: string;
  trainingSymbol: string;
  direction: Direction | null;
  decisionAt: number;
  entry: number | null;
  stop: number | null;
  target: number | null;
  costR: number | null;
  reasons: string[];
  candles: Candle[];
  horizonBars: number;
}): Record<string, unknown> {
  return {
    contractVersion: MARKET_STRUCTURE_GEOMETRY_VERSION,
    levelContractVersion: MARKET_STRUCTURE_LEVEL_VERSION,
    experienceId: input.experienceId,
    symbol: input.symbol,
    trainingSymbol: input.trainingSymbol,
    direction: input.direction,
    decisionAt: Number.isFinite(input.decisionAt) ? iso(input.decisionAt) : null,
    snapshotStatus: 'excluded',
    exclusionReasons: [...new Set(input.reasons)],
    levels: [],
    currentExecutableGeometry: {
      entryPrice: input.entry, stopLoss: input.stop, takeProfit: input.target,
      preservedUnchanged: true
    },
    shadowCandidate: {
      status: 'no_quality_geometry', action: 'no_quality', stopLoss: null, takeProfit: null,
      netRewardToRisk: null, wouldWidenExecutableStop: null,
      neverWidenRule: true, existingOrderMutation: 'forbidden'
    },
    probabilityReplay: probabilityReplay({
      candles: input.candles, decisionAt: input.decisionAt, direction: input.direction ?? 'buy', stop: null, target: null,
      eligible: false, horizonBars: input.horizonBars, exclusions: input.reasons
    }),
    transactionCostR: input.costR,
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: false,
    automaticOrderMutation: false
  };
}

/**
 * Produces a point-in-time market-structure snapshot and a labelled Shadow row.
 * The candidate geometry is never an order instruction and is never allowed to
 * widen or mutate the executable stop/target supplied by the caller.
 */
export function buildMarketStructureGeometryV2(input: MarketStructureGeometryInput): Record<string, unknown> {
  const experienceId = typeof input.experienceId === 'string' ? input.experienceId.slice(0, 200) : '';
  const symbol = typeof input.symbol === 'string' ? input.symbol.trim().toUpperCase() : '';
  const trainingSymbol = typeof input.trainingSymbol === 'string' ? input.trainingSymbol.trim().toUpperCase() : '';
  const direction: Direction | null = input.direction === 'buy' || input.direction === 'sell' ? input.direction : null;
  const decisionAt = instant(input.decisionAt);
  const entry = positive(input.entryPrice);
  const currentStop = positive(input.currentStopLoss);
  const currentTarget = positive(input.currentTakeProfit);
  const costRValue = finite(input.transactionCostR);
  const costR = costRValue !== null && costRValue >= 0 && costRValue <= 10 ? costRValue : null;
  const brokerMinimum = nonNegative(input.brokerMinimumDistancePrice);
  const horizonValue = finite(input.replayHorizonBars);
  const horizonBars = horizonValue === null
    ? DEFAULT_REPLAY_BARS
    : Math.max(5, Math.min(120, Math.trunc(horizonValue)));
  const parsed = normalizedCandles(Array.isArray(input.candles) ? input.candles : [], symbol);
  const exclusions: string[] = [];
  if (!symbol || trainingSymbol !== symbol) exclusions.push('SYMBOL_SCOPE_INVALID');
  if (!direction) exclusions.push('DIRECTION_INVALID');
  if (!Number.isFinite(decisionAt)) exclusions.push('DECISION_CLOCK_INVALID');
  if (entry === null || currentStop === null || currentTarget === null) exclusions.push('EXECUTABLE_GEOMETRY_INVALID');
  if (direction && entry !== null && currentStop !== null && currentTarget !== null) {
    const valid = direction === 'buy'
      ? currentStop < entry && entry < currentTarget
      : currentTarget < entry && entry < currentStop;
    if (!valid) exclusions.push('EXECUTABLE_GEOMETRY_INVALID');
  }
  if (parsed.duplicate) exclusions.push('DUPLICATE_CANDLE_CLOCK');
  const visible = Number.isFinite(decisionAt)
    ? parsed.candles.filter((candle) => candle.availableAt <= decisionAt)
    : [];
  const structureBars = contiguousSuffix(visible, MAX_STRUCTURE_BARS);
  if (structureBars.length < MIN_CORE_BARS) exclusions.push('INSUFFICIENT_CONTIGUOUS_PIT_HISTORY');
  const expectedLastClosedOpen = Number.isFinite(decisionAt)
    ? Math.floor(decisionAt / MINUTE_MS) * MINUTE_MS - MINUTE_MS
    : Number.NaN;
  if (structureBars.at(-1)?.timestamp !== expectedLastClosedOpen) exclusions.push('PIT_HISTORY_NOT_CURRENT_TO_DECISION');
  if (exclusions.length || !direction || entry === null || currentStop === null || currentTarget === null) {
    return excludedOutput({
      experienceId, symbol, trainingSymbol, direction, decisionAt, entry, stop: currentStop,
      target: currentTarget, costR, reasons: exclusions, candles: parsed.candles, horizonBars
    });
  }

  const ranges = trueRanges(structureBars);
  const atrWindow = ranges.slice(-Math.min(14, ranges.length));
  const atr = atrWindow.reduce((sum, value) => sum + value, 0) / atrWindow.length;
  const noiseSamples = structureBars.slice(1).map((candle, index) =>
    Math.abs(candle.close - structureBars[index]!.close)
  );
  const noiseQuantile = quantile(noiseSamples, .8);
  const lastVisible = structureBars.at(-1)!;
  const foundPivots = pivots(structureBars, atr);
  const levels = deduplicatedLevels([
    ...swingLevels(structureBars, foundPivots),
    ...equalPoolLevels(structureBars, foundPivots, atr, lastVisible.spreadPrice),
    ...sweepLevels(structureBars, atr),
    ...fvgLevels(structureBars, atr),
    ...sessionLevels(visible, decisionAt),
    ...previousDayLevels(visible, decisionAt),
    ...structureBreakLevels(structureBars, foundPivots, atr)
  ]);

  const spreadPrice = lastVisible.spreadPrice;
  // A missing broker minimum is not zero.  Without it the buffered stop
  // cannot be called executable geometry, so we may still report causal
  // levels but must withhold the candidate and its training label.
  const brokerPlusSpread = brokerMinimum === null ? null : brokerMinimum + spreadPrice;
  const atrBuffer = atr * .1;
  const buffer = brokerPlusSpread === null
    ? null
    : Math.max(brokerPlusSpread, noiseQuantile, atrBuffer);
  const originalRisk = Math.abs(entry - currentStop);
  const maxStructureDistance = Math.min(originalRisk, Math.max(atr * 2.5, noiseQuantile * 4));
  const invalidationKinds = new Set<MarketStructureLevelKind>(direction === 'buy'
    ? ['swing_low', 'sweep_extreme', 'sweep_reclaim', 'equal_low_pool', 'fvg_lower_boundary',
      'session_low', 'previous_day_low']
    : ['swing_high', 'sweep_extreme', 'sweep_reclaim', 'equal_high_pool', 'fvg_upper_boundary',
      'session_high', 'previous_day_high']);
  const invalidations = levels.filter((item) =>
    invalidationKinds.has(item.kind)
    && (item.kind !== 'sweep_extreme' && item.kind !== 'sweep_reclaim'
      ? true
      : item.side === (direction === 'buy' ? 'below' : 'above'))
    && item.quality >= .35
    && (item.status === 'active'
      || ((item.kind === 'sweep_extreme' || item.kind === 'sweep_reclaim') && item.status === 'reclaimed'))
    && (direction === 'buy' ? item.price < entry : item.price > entry)
  ).sort((left, right) => Math.abs(left.price - entry) - Math.abs(right.price - entry));
  const invalidation = invalidations[0] ?? null;
  const rawStop = invalidation === null || buffer === null
    ? null
    : direction === 'buy' ? invalidation.price - buffer : invalidation.price + buffer;
  const stopValid = rawStop !== null && (direction === 'buy' ? rawStop < entry : rawStop > entry);
  const wouldWiden = stopValid
    ? direction === 'buy' ? rawStop! < currentStop : rawStop! > currentStop
    : null;
  const tooDistant = stopValid ? Math.abs(entry - rawStop!) > maxStructureDistance : null;
  const shadowStop = stopValid && wouldWiden === false && tooDistant === false ? rawStop : null;
  const candidateRisk = shadowStop === null ? null : Math.abs(entry - shadowStop);
  const costPrice = costR === null ? null : costR * originalRisk;

  const targetKinds = new Set<MarketStructureLevelKind>(direction === 'buy'
    ? ['swing_high', 'sweep_extreme', 'sweep_reclaim', 'equal_high_pool', 'fvg_upper_boundary',
      'session_high', 'previous_day_high']
    : ['swing_low', 'sweep_extreme', 'sweep_reclaim', 'equal_low_pool', 'fvg_lower_boundary',
      'session_low', 'previous_day_low']);
  const targetCandidates = candidateRisk === null || costPrice === null
    ? []
    : levels.filter((item) =>
      targetKinds.has(item.kind)
      && (item.kind !== 'sweep_extreme' && item.kind !== 'sweep_reclaim'
        ? true
        : item.side === (direction === 'buy' ? 'above' : 'below'))
      && item.quality >= .35
      && item.status === 'active'
      && (direction === 'buy' ? item.price > entry : item.price < entry)
    ).map((item) => {
      const reward = Math.abs(item.price - entry);
      const netRewardToRisk = (reward - costPrice) / (candidateRisk + costPrice);
      return { item, reward, netRewardToRisk };
    }).sort((left, right) => left.reward - right.reward);
  const qualifiedTarget = targetCandidates.find((item) =>
    item.netRewardToRisk >= MIN_NET_REWARD_TO_RISK
    && item.netRewardToRisk <= MAX_NET_REWARD_TO_RISK
  ) ?? null;
  const shadowTarget = qualifiedTarget?.item.price ?? null;

  const candidateReasons: string[] = [];
  if (!invalidation) candidateReasons.push('NO_CAUSAL_INVALIDATION_LEVEL');
  if (rawStop !== null && !stopValid) candidateReasons.push('BUFFERED_STOP_INVALID');
  if (wouldWiden) candidateReasons.push('STRUCTURE_STOP_WOULD_WIDEN_EXECUTABLE_STOP');
  if (tooDistant) candidateReasons.push('STRUCTURE_STOP_TOO_DISTANT');
  if (brokerMinimum === null) candidateReasons.push('BROKER_MINIMUM_DISTANCE_UNAVAILABLE');
  if (costR === null) candidateReasons.push('TRANSACTION_COST_UNAVAILABLE');
  if (candidateRisk !== null && costR !== null && !qualifiedTarget) {
    candidateReasons.push('NO_OPPOSING_LIQUIDITY_WITH_NET_RR_2_TO_8');
  }
  const ready = shadowStop !== null && shadowTarget !== null && costR !== null && brokerMinimum !== null;
  const action = ready
    ? 'eligible_shadow_replay'
    : wouldWiden || tooDistant || (candidateRisk !== null && !qualifiedTarget)
      ? 'wait_for_pullback'
      : 'no_quality';
  const status = ready
    ? 'ready_shadow'
    : action === 'wait_for_pullback' ? 'wait_for_pullback' : 'no_quality_geometry';
  const replay = probabilityReplay({
    candles: parsed.candles, decisionAt, direction, stop: shadowStop, target: shadowTarget,
    eligible: ready, horizonBars, exclusions: candidateReasons
  });

  return {
    contractVersion: MARKET_STRUCTURE_GEOMETRY_VERSION,
    levelContractVersion: MARKET_STRUCTURE_LEVEL_VERSION,
    experienceId,
    symbol,
    trainingSymbol,
    direction,
    decisionAt: iso(decisionAt),
    snapshotStatus: 'evaluated',
    exclusionReasons: [],
    observationBoundary: {
      lastEventTime: iso(lastVisible.timestamp),
      lastAvailableAt: iso(lastVisible.availableAt),
      observedBars: structureBars.length,
      featureCandlesAfterDecision: 0,
      source: 'strict_closed_mt5_m1_point_in_time'
    },
    levels,
    diagnostics: {
      atr: rounded(atr),
      empiricalNoiseQuantileP80: rounded(noiseQuantile),
      spreadPrice: rounded(spreadPrice),
      spreadSource: lastVisible.spreadSource,
      brokerMinimumDistancePrice: brokerMinimum,
      brokerMinimumStatus: brokerMinimum === null ? 'unavailable_zero_not_assumed_as_observed' : 'provided',
      buffer: buffer === null ? null : rounded(buffer),
      bufferRule: 'max(broker_minimum_plus_spread,empirical_noise_p80,atr_times_0_10)',
      previousDayLevelsStatus: levels.some((item) => item.kind === 'previous_day_high')
        ? 'complete_previous_utc_day'
        : 'unavailable_without_complete_previous_utc_day'
    },
    currentExecutableGeometry: {
      entryPrice: rounded(entry), stopLoss: rounded(currentStop), takeProfit: rounded(currentTarget),
      preservedUnchanged: true
    },
    shadowCandidate: {
      status,
      action,
      invalidationLevelId: invalidation?.id ?? null,
      opposingLiquidityLevelId: qualifiedTarget?.item.id ?? null,
      rawBufferedStopLoss: rawStop === null ? null : rounded(rawStop),
      stopLoss: shadowStop === null ? null : rounded(shadowStop),
      takeProfit: shadowTarget === null ? null : rounded(shadowTarget),
      riskDistance: candidateRisk === null ? null : rounded(candidateRisk),
      netRewardToRisk: qualifiedTarget === null ? null : rounded(qualifiedTarget.netRewardToRisk),
      minimumNetRewardToRisk: MIN_NET_REWARD_TO_RISK,
      maximumNetRewardToRisk: MAX_NET_REWARD_TO_RISK,
      transactionCostPrice: costPrice === null ? null : rounded(costPrice),
      wouldWidenExecutableStop: wouldWiden,
      tooDistant,
      reasons: candidateReasons,
      neverWidenRule: true,
      existingOrderMutation: 'forbidden'
    },
    probabilityReplay: replay,
    transactionCostR: costR,
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: false,
    automaticOrderMutation: false,
    participantIntentClaim: false
  };
}
