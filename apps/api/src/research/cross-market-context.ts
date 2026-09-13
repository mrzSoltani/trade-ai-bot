import {
  closedCandleIndex,
  type UnifiedCandle,
  type UnifiedTimeframe
} from './multi-timeframe-state';

const CROSS_TIMEFRAMES = ['M5', 'M15', 'H1'] as const;
type CrossTimeframe = typeof CROSS_TIMEFRAMES[number];

const timeframeMilliseconds: Record<CrossTimeframe, number> = {
  M5: 5 * 60_000,
  M15: 15 * 60_000,
  H1: 60 * 60_000
};

// Positive exposure means the quoted price normally rises with broad USD
// strength. Gold is intentionally down-weighted because it is not a currency
// pair and its USD relationship is regime dependent.
const contributorUsdExposure: Readonly<Record<string, number>> = {
  EURUSD: -1,
  GBPUSD: -1,
  USDJPY: 1,
  XAUUSD: -.5
};

// DJIUSD is a target that benefits from cross-market regime context, but it
// is not a clean USD-strength proxy. Keep its directional mapping neutral so
// the model can learn the relationship from outcomes instead of receiving a
// fabricated FX sign.
const targetUsdExposure: Readonly<Record<string, number>> = {
  ...contributorUsdExposure,
  DJIUSD: 0
};

export type CrossMarketContext = {
  schemaVersion: 'cross-market-context-v1';
  targetSymbol: string;
  targetDirectionalSupport: number;
  usdStrength: number;
  coverage: number;
  dispersion: number;
  contributorCount: number;
  timeframeUsdStrength: Record<CrossTimeframe, number>;
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, finite(value)));
const average = (values: number[]): number =>
  values.length
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : 0;
const deviation = (values: number[]): number => {
  if (values.length < 2) return 0;
  const mean = average(values);
  return Math.sqrt(average(values.map((value) => (value - mean) ** 2)));
};
const asMs = (value: Date | string): number =>
  value instanceof Date ? value.getTime() : new Date(value).getTime();

function availableAt(
  candle: UnifiedCandle,
  timeframe: CrossTimeframe
): number {
  const explicit = candle.availableTime === undefined
    ? Number.NaN
    : asMs(candle.availableTime);
  return Number.isFinite(explicit)
    ? explicit
    : asMs(candle.timestamp) + timeframeMilliseconds[timeframe];
}

function normalizedReturnScore(
  candles: UnifiedCandle[],
  decisionAt: Date,
  timeframe: CrossTimeframe
): number | null {
  const index = closedCandleIndex(candles, decisionAt, timeframe);
  if (index < 0) return null;
  const visible: UnifiedCandle[] = [];
  for (let cursor = index; cursor >= 0 && visible.length < 24; cursor -= 1) {
    const candle = candles[cursor];
    if (
      availableAt(candle, timeframe) <= decisionAt.getTime()
      && finite(candle.close) > 0
    ) visible.push(candle);
  }
  visible.reverse();
  if (visible.length < 21) return null;
  const closes = visible.map((candle) => finite(candle.close));
  const returns = closes.slice(1).map((close, offset) =>
    Math.log(close / closes[offset]));
  const baseline = returns.slice(-20, -1);
  const sigma = deviation(baseline);
  const current = closes.at(-1)!;
  const threeBarsAgo = closes.at(-4)!;
  if (!(sigma > Number.EPSILON) || !(threeBarsAgo > 0)) return null;
  return clip(
    Math.log(current / threeBarsAgo) / (sigma * Math.sqrt(3)),
    -5,
    5
  ) / 5;
}

/**
 * Build a causal cross-market sidecar from other instruments only.
 *
 * This is deliberately metadata rather than a new Unified-v7 feature. It can
 * be scored against completed Demo trades and influence the bounded factor
 * calibrator only after independent evidence accumulates, while existing v6
 * model/RL artifacts remain valid.
 */
export function buildCrossMarketContext(
  targetSymbolInput: string,
  decisionAt: Date,
  seriesBySymbol: ReadonlyMap<
    string,
    Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>
  >
): CrossMarketContext {
  const targetSymbol = targetSymbolInput.toUpperCase();
  const timeframeUsdStrength: Record<CrossTimeframe, number> = {
    M5: 0,
    M15: 0,
    H1: 0
  };
  const allContributions: number[] = [];
  const targetIsContributor = Object.hasOwn(contributorUsdExposure, targetSymbol);
  const expectedContributors = Math.max(
    1,
    (Object.keys(contributorUsdExposure).length - (targetIsContributor ? 1 : 0)) * CROSS_TIMEFRAMES.length
  );

  for (const timeframe of CROSS_TIMEFRAMES) {
    const contributions: number[] = [];
    for (const [symbol, exposure] of Object.entries(contributorUsdExposure)) {
      if (symbol === targetSymbol) continue;
      const candles = seriesBySymbol.get(symbol)?.[timeframe] ?? [];
      const returnScore = normalizedReturnScore(candles, decisionAt, timeframe);
      if (returnScore === null) continue;
      const contribution = clip(exposure * returnScore, -1, 1);
      contributions.push(contribution);
      allContributions.push(contribution);
    }
    timeframeUsdStrength[timeframe] = average(contributions);
  }

  const coverage = clip(allContributions.length / expectedContributors, 0, 1);
  const weights: Record<CrossTimeframe, number> = { M5: .5, M15: .3, H1: .2 };
  const weightedStrength = CROSS_TIMEFRAMES.reduce(
    (sum, timeframe) => sum + (weights[timeframe] * timeframeUsdStrength[timeframe]),
    0
  );
  // Missing instruments shrink the score toward neutral instead of silently
  // increasing the authority of whichever feed happened to remain online.
  const usdStrength = clip(weightedStrength * coverage, -1, 1);
  const targetDirectionalSupport = clip(
    (targetUsdExposure[targetSymbol] ?? 0) * usdStrength,
    -1,
    1
  );
  return {
    schemaVersion: 'cross-market-context-v1',
    targetSymbol,
    targetDirectionalSupport,
    usdStrength,
    coverage,
    dispersion: clip(deviation(allContributions), 0, 1),
    contributorCount: allContributions.length,
    timeframeUsdStrength
  };
}
