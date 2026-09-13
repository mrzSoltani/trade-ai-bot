export type RegimeTransitionInputRow = {
  timestamp?: unknown;
  features?: unknown;
};

export type OnlineRegimeTransition = {
  schemaVersion: 'causal-regime-transition-shadow-v1';
  status: 'observed' | 'insufficient_history' | 'feature_contract_missing';
  shadowOnly: true;
  samples: number;
  baselineWindow: number;
  recentWindow: number;
  riskScore: number;
  directionalShiftZ: number;
  volatilityRatio: number;
  spreadRatio: number;
  rangeAccelerationRatio: number;
  level: 'unknown' | 'stable' | 'watch' | 'high';
  observedAt: string | null;
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, finite(value)));
const mean = (values: readonly number[]): number => values.length
  ? values.reduce((sum, value) => sum + value, 0) / values.length
  : 0;
const deviation = (values: readonly number[]): number => {
  if (values.length < 2) return 0;
  const center = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - center) ** 2)));
};
const ratio = (recent: readonly number[], baseline: readonly number[]): number => {
  const left = mean(recent.map(Math.abs));
  const right = mean(baseline.map(Math.abs));
  return right > Number.EPSILON ? clip(left / right, 0, 20) : left > 0 ? 20 : 1;
};
const timestamp = (value: unknown): number => new Date(String(value ?? '')).getTime();

/**
 * A causal, bounded transition detector inspired by online changepoint work.
 * It compares the latest closed M1 distribution with the immediately
 * preceding baseline. It is telemetry only: evidence is attached to each
 * decision/trade and must prove prequential value before it may change order
 * authority or thresholds.
 */
export function detectOnlineRegimeTransition(
  inputRows: readonly RegimeTransitionInputRow[],
  featureNames: readonly string[],
  baselineWindow = 24,
  recentWindow = 12
): OnlineRegimeTransition {
  const boundedBaseline = Math.max(12, Math.min(60, Math.trunc(baselineWindow)));
  const boundedRecent = Math.max(6, Math.min(30, Math.trunc(recentWindow)));
  const base = (
    status: OnlineRegimeTransition['status'],
    samples: number,
    observedAt: string | null
  ): OnlineRegimeTransition => ({
    schemaVersion: 'causal-regime-transition-shadow-v1',
    status,
    shadowOnly: true,
    samples,
    baselineWindow: boundedBaseline,
    recentWindow: boundedRecent,
    riskScore: 0,
    directionalShiftZ: 0,
    volatilityRatio: 1,
    spreadRatio: 1,
    rangeAccelerationRatio: 1,
    level: 'unknown',
    observedAt
  });
  const indexes = {
    returns: featureNames.indexOf('m1_return_1'),
    volatility: featureNames.indexOf('m1_realized_volatility'),
    spread: featureNames.indexOf('m1_spread_pct'),
    rangeAcceleration: featureNames.indexOf('m1_range_acceleration_1_5')
  };
  if (Object.values(indexes).some((index) => index < 0)) {
    return base('feature_contract_missing', 0, null);
  }
  const rows = inputRows
    .filter((row) => Array.isArray(row.features) && Number.isFinite(timestamp(row.timestamp)))
    .sort((left, right) => timestamp(left.timestamp) - timestamp(right.timestamp));
  const required = boundedBaseline + boundedRecent;
  const observedAt = rows.length ? new Date(timestamp(rows.at(-1)?.timestamp)).toISOString() : null;
  if (rows.length < required) return base('insufficient_history', rows.length, observedAt);
  const selected = rows.slice(-required);
  const values = (index: number): number[] => selected.map((row) =>
    finite((row.features as unknown[])[index]));
  const split = (items: number[]): [number[], number[]] => [
    items.slice(0, boundedBaseline),
    items.slice(boundedBaseline)
  ];
  const [baselineReturns, recentReturns] = split(values(indexes.returns));
  const [baselineVolatility, recentVolatility] = split(values(indexes.volatility));
  const [baselineSpread, recentSpread] = split(values(indexes.spread));
  const [baselineRange, recentRange] = split(values(indexes.rangeAcceleration));
  const returnScale = Math.max(deviation(baselineReturns), 1e-8);
  const directionalShiftZ = clip(
    (mean(recentReturns) - mean(baselineReturns))
      / (returnScale / Math.sqrt(boundedRecent)),
    -8,
    8
  );
  const volatilityRatio = ratio(recentVolatility, baselineVolatility);
  const spreadRatio = ratio(recentSpread, baselineSpread);
  const rangeAccelerationRatio = ratio(recentRange, baselineRange);
  const logShift = (value: number): number => clip(Math.abs(Math.log(Math.max(value, 1e-6))) / Math.log(4), 0, 1);
  const rawRisk = (
    .45 * clip(Math.abs(directionalShiftZ) / 4, 0, 1)
    + .30 * logShift(volatilityRatio)
    + .15 * logShift(spreadRatio)
    + .10 * logShift(rangeAccelerationRatio)
  );
  const riskScore = clip((rawRisk - .10) / .90, 0, 1);
  return {
    ...base('observed', selected.length, observedAt),
    riskScore,
    directionalShiftZ,
    volatilityRatio,
    spreadRatio,
    rangeAccelerationRatio,
    level: riskScore >= .65 ? 'high' : riskScore >= .35 ? 'watch' : 'stable'
  };
}
