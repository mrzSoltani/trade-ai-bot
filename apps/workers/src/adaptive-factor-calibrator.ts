export type FactorMetric = {
  factor?: unknown;
  samples?: unknown;
  status?: unknown;
  reliability?: unknown;
  score?: unknown;
};

export type SessionFactorEvidence = {
  symbol?: unknown;
  session?: unknown;
  samples?: unknown;
  independentDays?: unknown;
  factors?: unknown;
};

export type FactorCalibrationResult = {
  schemaVersion: 'adaptive-factor-calibrator-v1';
  applied: boolean;
  reason:
    | 'CALIBRATION_APPLIED'
    | 'CALIBRATION_DISABLED'
    | 'SESSION_EVIDENCE_NOT_READY'
    | 'DIRECTIONAL_MASS_UNAVAILABLE'
    | 'NO_ELIGIBLE_FACTORS';
  session: string;
  symbol: string;
  buyProbability: number;
  sellProbability: number;
  directionalMass: number;
  rawConditionalBuy: number;
  calibratedConditionalBuy: number;
  conditionalShift: number;
  evidenceSamples: number;
  independentDays: number;
  contributions: Array<{
    factor: string;
    buyValue: number;
    sellValue: number;
    evidenceScore: number;
    reliability: number;
    contribution: number;
  }>;
};

const directionalFactors = new Set([
  'trendSupport',
  'momentumSupport',
  'momentumAccelerationSupport',
  'volumeConfirmation',
  'rangeImpulseSupport',
  'crossMarketConfirmation',
  'newsSupport',
  'numericEventSupport',
  'horizonAgreement',
  'liquiditySweepSupport',
  'liquidityPoolSupport',
  'displacementSupport',
  'imbalanceSupport',
  'fastMovePrecursorSupport',
  'entryTimingQuality',
  // These are direction-relative timing risks. They may affect only the
  // bounded buy/sell split after the same 100-trade / five-day evidence gate;
  // source reliability itself is deliberately not calibratable.
  'evidenceConflictRisk',
  'marketTrapRiskProxy'
]);
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const optionalFinite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const clip = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, finite(value, minimum)));
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};

/**
 * Apply a small prequential calibration to the relative buy/sell split.
 *
 * The total directional mass is preserved, so this layer cannot fabricate an
 * opportunity when all three heads prefer no-trade. Evidence must contain at
 * least 100 completed trades over five independent UTC days in the same
 * market session. Fixed-share (90% base) and a hard conditional-probability
 * cap prevent one temporarily lucky factor from taking over the coordinator.
 */
export function applySessionFactorCalibration(input: {
  enabled: boolean;
  symbol: string;
  session: string;
  buyProbability: number;
  sellProbability: number;
  buySnapshot: unknown;
  sellSnapshot: unknown;
  sessions: readonly SessionFactorEvidence[];
  minimumSamples?: number;
  minimumIndependentDays?: number;
  maximumConditionalShift?: number;
}): FactorCalibrationResult {
  const buyProbability = clip(input.buyProbability, 0, 1);
  const symbol = input.symbol.trim().toUpperCase();
  const sellProbability = clip(input.sellProbability, 0, 1);
  const directionalMass = clip(buyProbability + sellProbability, 0, 1);
  const rawConditionalBuy = directionalMass > Number.EPSILON
    ? buyProbability / directionalMass
    : .5;
  const base = (
    applied: boolean,
    reason: FactorCalibrationResult['reason'],
    calibratedBuy = rawConditionalBuy,
    contributions: FactorCalibrationResult['contributions'] = [],
    evidenceSamples = 0,
    independentDays = 0
  ): FactorCalibrationResult => ({
    schemaVersion: 'adaptive-factor-calibrator-v1',
    applied,
    reason,
    session: input.session,
    symbol,
    buyProbability: directionalMass * calibratedBuy,
    sellProbability: directionalMass * (1 - calibratedBuy),
    directionalMass,
    rawConditionalBuy,
    calibratedConditionalBuy: calibratedBuy,
    conditionalShift: calibratedBuy - rawConditionalBuy,
    evidenceSamples,
    independentDays,
    contributions
  });
  if (!input.enabled) return base(false, 'CALIBRATION_DISABLED');
  if (directionalMass <= Number.EPSILON) {
    return base(false, 'DIRECTIONAL_MASS_UNAVAILABLE');
  }
  const evidence = input.sessions.find((item) =>
    String(item.symbol ?? '').trim().toUpperCase() === symbol
    && String(item.session ?? '') === input.session);
  const evidenceSamples = Math.max(0, Math.trunc(finite(evidence?.samples)));
  const independentDays = Math.max(
    0,
    Math.trunc(finite(evidence?.independentDays))
  );
  if (
    evidenceSamples < Math.max(100, input.minimumSamples ?? 100)
    || independentDays < Math.max(5, input.minimumIndependentDays ?? 5)
    || !Array.isArray(evidence?.factors)
  ) {
    return base(
      false,
      'SESSION_EVIDENCE_NOT_READY',
      rawConditionalBuy,
      [],
      evidenceSamples,
      independentDays
    );
  }
  const buyFactors = record(record(input.buySnapshot).factors);
  const sellFactors = record(record(input.sellSnapshot).factors);
  const contributions = (evidence.factors as FactorMetric[]).flatMap((item) => {
    const factor = String(item.factor ?? '');
    const reliability = clip(finite(item.reliability), 0, 1);
    const samples = Math.max(0, Math.trunc(finite(item.samples)));
    const evidenceScore = optionalFinite(item.score);
    const buyRawValue = optionalFinite(buyFactors[factor]);
    const sellRawValue = optionalFinite(sellFactors[factor]);
    if (
      !directionalFactors.has(factor)
      || String(item.status ?? '') !== 'reviewable'
      || samples < 100
      || reliability < .50
      || evidenceScore === null
      || buyRawValue === null
      || sellRawValue === null
    ) return [];
    const buyValue = clip(buyRawValue, -1, 1);
    const sellValue = clip(sellRawValue, -1, 1);
    const contribution = Math.tanh(evidenceScore / .25)
      * (buyValue - sellValue)
      * reliability;
    return [{
      factor,
      buyValue,
      sellValue,
      evidenceScore,
      reliability,
      contribution
    }];
  });
  if (!contributions.length) {
    return base(
      false,
      'NO_ELIGIBLE_FACTORS',
      rawConditionalBuy,
      [],
      evidenceSamples,
      independentDays
    );
  }
  const denominator = contributions.reduce(
    (sum, item) => sum + item.reliability,
    0
  );
  const support = denominator > Number.EPSILON
    ? contributions.reduce((sum, item) => sum + item.contribution, 0)
      / denominator
    : 0;
  const maximumShift = clip(input.maximumConditionalShift ?? .04, 0, .10);
  // Ten percent adaptive share leaves ninety percent of the three-head
  // conditional probability untouched even after the evidence gate passes.
  const shift = clip(.10 * support, -maximumShift, maximumShift);
  const calibratedBuy = clip(rawConditionalBuy + shift, .01, .99);
  return base(
    Math.abs(calibratedBuy - rawConditionalBuy) > 1e-9,
    'CALIBRATION_APPLIED',
    calibratedBuy,
    contributions,
    evidenceSamples,
    independentDays
  );
}
