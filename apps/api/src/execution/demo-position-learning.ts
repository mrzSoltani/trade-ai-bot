export type BrokerPositionLearningInput = {
  initialRisk?: unknown;
  maxFavorableR?: unknown;
  maxAdverseR?: unknown;
  peakUnrealizedPnl?: unknown;
  troughUnrealizedPnl?: unknown;
};

export type BrokerPositionLearning = {
  currentR: number;
  maxFavorableR: number;
  maxAdverseR: number;
  peakUnrealizedPnl: number;
  troughUnrealizedPnl: number;
  givebackR: number;
};

export type BrokerExitMomentumInput = {
  currentR?: unknown;
  lastObservedR?: unknown;
  consecutiveWeakBars?: unknown;
  momentumEwmaR?: unknown;
  weakMoveThresholdR?: unknown;
  newObservation: boolean;
};

export type BrokerExitMomentum = {
  directionalDeltaR: number;
  consecutiveWeakBars: number;
  momentumEwmaR: number;
};

export type ExitMicrostructureCandle = {
  open?: unknown;
  high?: unknown;
  low?: unknown;
  close?: unknown;
  tickVolume?: unknown;
};

export type ExitMicrostructure = {
  directionalBodyR: number;
  directionalCloseDeltaR: number;
  rangeR: number;
  momentumAccelerationR: number;
  directionalCloseLocation: number;
  volumeZscore: number;
  volumeAcceleration: number;
  rangeAcceleration: number;
  directionalVolumeImpulse: number;
  liquiditySweepAgainstPosition: number;
  liquiditySweepWithPosition: number;
  volumeMomentumDivergence: number;
  weaknessScore: number;
  featureQuality: number;
};

export const DEMO_PROFIT_PROTECTION_POLICY_VERSION =
  'broker-demo-staged-trailing-v4';

export type ProfitProtectionInput = {
  direction?: unknown;
  entryPrice?: unknown;
  currentPrice?: unknown;
  initialStopLoss?: unknown;
  currentStopLoss?: unknown;
  currentR?: unknown;
  maxFavorableR?: unknown;
  givebackR?: unknown;
  weakBars?: unknown;
  executionCostR?: unknown;
  transactionCostEstimateComplete?: unknown;
  microstructureWeaknessScore?: unknown;
  liquiditySweepAgainstPosition?: unknown;
  volumeMomentumDivergence?: unknown;
  microstructureFeatureQuality?: unknown;
};

export type ProfitProtectionOptions = {
  enabled?: boolean;
  activationR?: number;
  fullActivationR?: number;
  breakevenBufferR?: number;
  minimumTrailGivebackR?: number;
  trailGivebackFraction?: number;
  marketExitGivebackR?: number;
  minimumMarketExitProfitR?: number;
  minimumWeakBars?: number;
  minimumStopImprovementR?: number;
  earlyWarningActivationR?: number;
  earlyCriticalGivebackR?: number;
};

export type ProfitProtectionDecision = {
  action: 'hold' | 'tighten_stop' | 'close_profit';
  policyVersion: typeof DEMO_PROFIT_PROTECTION_POLICY_VERSION;
  desiredStopLoss: number | null;
  lockedR: number;
  currentStopR: number;
  trailGivebackAllowanceR: number;
  grossStopFloorR: number;
  executionCostR: number;
  reasons: string[];
};

const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const bounded = (value: number): number =>
  Math.max(-1_000_000, Math.min(1_000_000, finite(value)));
const clamp = (value: number, minimum: number, maximum: number): number =>
  Math.max(minimum, Math.min(maximum, finite(value, minimum)));
const average = (values: number[]): number =>
  values.length
    ? values.reduce((sum, value) => sum + value, 0) / values.length
    : 0;
const deviation = (values: number[]): number => {
  if (values.length < 2) return 0;
  const mean = average(values);
  return Math.sqrt(average(values.map((value) => (value - mean) ** 2)));
};

/**
 * Derive causal, direction-aware M1 evidence for Demo exit learning.
 *
 * MT5 tick volume is quote/tick activity, not centralized FX volume.  It is
 * therefore normalized against the preceding closed candles and always
 * accompanied by a feature-quality score.  A liquidity sweep is described
 * only as observable price behaviour (breach of a prior extreme followed by
 * a close back inside); no claim about a bank's intent is made.
 */
export function buildExitMicrostructure(
  rawCandles: readonly ExitMicrostructureCandle[],
  direction: 'buy' | 'sell',
  initialRiskPrice: number
): ExitMicrostructure {
  const empty: ExitMicrostructure = {
    directionalBodyR: 0,
    directionalCloseDeltaR: 0,
    rangeR: 0,
    momentumAccelerationR: 0,
    directionalCloseLocation: 0,
    volumeZscore: 0,
    volumeAcceleration: 0,
    rangeAcceleration: 0,
    directionalVolumeImpulse: 0,
    liquiditySweepAgainstPosition: 0,
    liquiditySweepWithPosition: 0,
    volumeMomentumDivergence: 0,
    weaknessScore: 0,
    featureQuality: 0
  };
  const risk = Math.abs(finite(initialRiskPrice));
  const candles = rawCandles.flatMap((item) => {
    const open = finite(item.open, Number.NaN);
    const high = finite(item.high, Number.NaN);
    const low = finite(item.low, Number.NaN);
    const close = finite(item.close, Number.NaN);
    if (
      ![open, high, low, close].every(Number.isFinite)
      || open <= 0
      || close <= 0
      || high < Math.max(open, close)
      || low > Math.min(open, close)
      || high < low
    ) return [];
    const tickVolume = finite(item.tickVolume, Number.NaN);
    return [{ open, high, low, close, tickVolume }];
  });
  if (risk <= Number.EPSILON || candles.length < 3) return empty;

  const current = candles.at(-1)!;
  const previous = candles.at(-2)!;
  const beforePrevious = candles.at(-3)!;
  const history = candles.slice(Math.max(0, candles.length - 21), -1);
  const side = direction === 'buy' ? 1 : -1;
  const range = Math.max(0, current.high - current.low);
  const previousRange = Math.max(0, previous.high - previous.low);
  const directionalBodyR = side * (current.close - current.open) / risk;
  const directionalCloseDeltaR = side * (current.close - previous.close) / risk;
  const previousDirectionalDeltaR = side
    * (previous.close - beforePrevious.close) / risk;
  const momentumAccelerationR = directionalCloseDeltaR
    - previousDirectionalDeltaR;
  const closeLocation = range > Number.EPSILON
    ? (current.close - current.low) / range
    : .5;
  const directionalCloseLocation = side * ((2 * closeLocation) - 1);

  const historicalVolumes = history
    .map((candle) => candle.tickVolume)
    .filter((value) => Number.isFinite(value) && value >= 0);
  const currentVolumeAvailable = Number.isFinite(current.tickVolume)
    && current.tickVolume >= 0;
  const volumeMean = average(historicalVolumes);
  const volumeDeviation = deviation(historicalVolumes);
  const volumeZscore = currentVolumeAvailable
    && volumeDeviation > Number.EPSILON
    ? clamp((current.tickVolume - volumeMean) / volumeDeviation, -10, 10)
    : 0;
  const volumeAcceleration = currentVolumeAvailable
    && volumeMean > Number.EPSILON
    ? clamp(current.tickVolume / volumeMean, 0, 10)
    : 0;
  const historicalRanges = history.map((candle) =>
    Math.max(0, candle.high - candle.low));
  const rangeMean = average(historicalRanges);
  const rangeAcceleration = rangeMean > Number.EPSILON
    ? clamp(range / rangeMean, 0, 10)
    : previousRange > Number.EPSILON
      ? clamp(range / previousRange, 0, 10)
      : 0;
  const directionalVolumeImpulse = clamp(
    directionalBodyR * Math.max(1, volumeAcceleration),
    -10,
    10
  );

  const priorHigh = history.length
    ? Math.max(...history.map((candle) => candle.high))
    : previous.high;
  const priorLow = history.length
    ? Math.min(...history.map((candle) => candle.low))
    : previous.low;
  const upperSweep = current.high > priorHigh && current.close < priorHigh
    ? clamp((current.high - priorHigh) / risk, 0, 10)
    : 0;
  const lowerSweep = current.low < priorLow && current.close > priorLow
    ? clamp((priorLow - current.low) / risk, 0, 10)
    : 0;
  const liquiditySweepAgainstPosition = direction === 'buy'
    ? upperSweep
    : lowerSweep;
  const liquiditySweepWithPosition = direction === 'buy'
    ? lowerSweep
    : upperSweep;
  const volumeMomentumDivergence = currentVolumeAvailable
    && volumeAcceleration >= 1.15
    && (directionalCloseDeltaR < 0 || directionalBodyR < 0)
    ? clamp(
        Math.max(volumeAcceleration - 1, 0)
          * Math.max(-directionalCloseDeltaR, -directionalBodyR, 0),
        0,
        10
      )
    : 0;
  const weaknessScore = [
    directionalBodyR <= -.03,
    directionalCloseDeltaR <= -.03,
    momentumAccelerationR <= -.03,
    directionalCloseLocation <= -.20,
    liquiditySweepAgainstPosition > 0,
    volumeMomentumDivergence > 0
  ].filter(Boolean).length;
  const priceHistoryQuality = clamp(history.length / 20, 0, 1);
  const volumeHistoryQuality = currentVolumeAvailable
    ? clamp(historicalVolumes.length / 20, 0, 1)
    : 0;
  return {
    directionalBodyR: bounded(directionalBodyR),
    directionalCloseDeltaR: bounded(directionalCloseDeltaR),
    rangeR: bounded(range / risk),
    momentumAccelerationR: bounded(momentumAccelerationR),
    directionalCloseLocation: clamp(directionalCloseLocation, -1, 1),
    volumeZscore,
    volumeAcceleration,
    rangeAcceleration,
    directionalVolumeImpulse,
    liquiditySweepAgainstPosition,
    liquiditySweepWithPosition,
    volumeMomentumDivergence,
    weaknessScore,
    featureQuality: clamp(
      (.65 * priceHistoryQuality) + (.35 * volumeHistoryQuality),
      0,
      1
    )
  };
}

/**
 * Updates the minute-level momentum state used by the critical-profit exit.
 *
 * Broker marks arrive every few seconds, while an exit-learning observation
 * is intentionally sampled once per closed minute. Comparing a new minute
 * with the immediately preceding broker mark would measure only a few seconds
 * of movement and make multi-minute weakness almost impossible to confirm.
 * `lastObservedR` is therefore a separate, persisted minute anchor.
 */
export function updateBrokerExitMomentum(
  input: BrokerExitMomentumInput
): BrokerExitMomentum {
  const previousWeakBars = Math.max(
    0,
    Math.trunc(finite(input.consecutiveWeakBars))
  );
  const previousMomentum = bounded(finite(input.momentumEwmaR));
  if (!input.newObservation) {
    return {
      directionalDeltaR: 0,
      consecutiveWeakBars: previousWeakBars,
      momentumEwmaR: previousMomentum
    };
  }
  const currentR = bounded(finite(input.currentR));
  const lastObservedR = bounded(finite(input.lastObservedR, currentR));
  const directionalDeltaR = bounded(currentR - lastObservedR);
  const weakMoveThresholdR = Math.max(
    .005,
    Math.abs(finite(input.weakMoveThresholdR, .03))
  );
  return {
    directionalDeltaR,
    consecutiveWeakBars: directionalDeltaR <= -weakMoveThresholdR
      ? previousWeakBars + 1
      : 0,
    momentumEwmaR: bounded(
      (.35 * directionalDeltaR) + (.65 * previousMomentum)
    )
  };
}

/**
 * A deterministic, one-way profit guard for managed MT5 Demo positions.
 *
 * It is deliberately separate from the learned exit challenger:
 * - the guard may only tighten a stop or close a still-profitable position;
 * - it can never widen the broker stop;
 * - a learned policy may later tighten this floor after passing OOS gates,
 *   but it may never weaken it.
 *
 * Distances are expressed in the trade's original R so the same policy works
 * across symbols and volatility levels.  Since the original stop distance is
 * ATR-derived at entry, this is also volatility normalized.
 */
export function evaluateAdaptiveProfitProtection(
  input: ProfitProtectionInput,
  options: ProfitProtectionOptions = {}
): ProfitProtectionDecision {
  const result = (
    action: ProfitProtectionDecision['action'],
    desiredStopLoss: number | null,
    lockedR: number,
    currentStopR: number,
    trailGivebackAllowanceR: number,
    grossStopFloorR: number,
    executionCostR: number,
    reasons: string[]
  ): ProfitProtectionDecision => ({
    action,
    policyVersion: DEMO_PROFIT_PROTECTION_POLICY_VERSION,
    desiredStopLoss,
    lockedR,
    currentStopR,
    trailGivebackAllowanceR,
    grossStopFloorR,
    executionCostR,
    reasons
  });
  if (options.enabled === false) {
    return result('hold', null, 0, 0, 0, 0, 0, ['PROFIT_PROTECTION_DISABLED']);
  }
  const direction = input.direction === 'sell'
    ? 'sell'
    : input.direction === 'buy'
      ? 'buy'
      : null;
  const entryPrice = finite(input.entryPrice);
  const currentPrice = finite(input.currentPrice);
  const initialStopLoss = finite(input.initialStopLoss);
  if (
    direction === null
    || entryPrice <= 0
    || currentPrice <= 0
    || initialStopLoss <= 0
  ) {
    return result('hold', null, 0, 0, 0, 0, 0, ['PROFIT_PROTECTION_INPUT_INCOMPLETE']);
  }
  const side = direction === 'buy' ? 1 : -1;
  const originalRiskDistance = Math.abs(entryPrice - initialStopLoss);
  if (originalRiskDistance <= Number.EPSILON) {
    return result('hold', null, 0, 0, 0, 0, 0, ['ORIGINAL_PRICE_RISK_UNAVAILABLE']);
  }
  const activationR = clamp(options.activationR ?? .75, .25, 5);
  const fullActivationR = Math.max(
    activationR,
    clamp(options.fullActivationR ?? 1, .25, 10)
  );
  const breakevenBufferR = clamp(options.breakevenBufferR ?? .05, 0, .5);
  const minimumTrailGivebackR = clamp(
    options.minimumTrailGivebackR ?? .45,
    .1,
    5
  );
  const trailGivebackFraction = clamp(
    options.trailGivebackFraction ?? .35,
    .1,
    .9
  );
  const marketExitGivebackR = clamp(
    options.marketExitGivebackR ?? .55,
    .1,
    10
  );
  const minimumMarketExitProfitR = clamp(
    options.minimumMarketExitProfitR ?? .10,
    0,
    2
  );
  const minimumWeakBars = Math.max(
    1,
    Math.min(10, Math.trunc(finite(options.minimumWeakBars, 2)))
  );
  const minimumStopImprovementR = clamp(
    options.minimumStopImprovementR ?? .05,
    .01,
    .5
  );
  const earlyWarningActivationR = Math.min(
    activationR,
    clamp(options.earlyWarningActivationR ?? .50, .25, 5)
  );
  const earlyCriticalGivebackR = clamp(
    options.earlyCriticalGivebackR ?? .30,
    .10,
    5
  );
  const executionCostR = clamp(finite(input.executionCostR), 0, 5);
  const currentR = bounded(finite(input.currentR));
  const maxFavorableR = Math.max(
    0,
    bounded(finite(input.maxFavorableR)),
    currentR
  );
  const givebackR = Math.max(
    0,
    bounded(finite(input.givebackR)),
    maxFavorableR - currentR
  );
  const currentStopLoss = finite(input.currentStopLoss, initialStopLoss);
  const currentStopR = side * (currentStopLoss - entryPrice)
    / originalRiskDistance;
  const weakBars = Math.max(0, Math.trunc(finite(input.weakBars)));
  const microstructureFeatureQuality = clamp(
    finite(input.microstructureFeatureQuality),
    0,
    1
  );
  const microstructureWeaknessScore = Math.max(
    0,
    Math.trunc(finite(input.microstructureWeaknessScore))
  );
  const liquiditySweepAgainstPosition = Math.max(
    0,
    finite(input.liquiditySweepAgainstPosition)
  );
  const volumeMomentumDivergence = Math.max(
    0,
    finite(input.volumeMomentumDivergence)
  );
  const microstructureConfirmed = microstructureFeatureQuality >= .70
    && microstructureWeaknessScore >= 2
    && (
      liquiditySweepAgainstPosition > 0
      || volumeMomentumDivergence > 0
    );
  const weaknessConfirmed = weakBars >= minimumWeakBars
    || microstructureConfirmed;

  // A trade can peak just below the normal trailing activation and then give
  // the whole move back.  This branch is intentionally narrow: it requires a
  // meaningful MFE, a large giveback, two confirmed weak minute observations,
  // complete execution-cost evidence and a still-positive executable exit.
  // It does not react to a single noisy tick and never widens the stop.
  if (
    maxFavorableR >= earlyWarningActivationR
    && maxFavorableR < activationR
    && currentR >= minimumMarketExitProfitR
    && givebackR >= earlyCriticalGivebackR
    && weaknessConfirmed
    && input.transactionCostEstimateComplete !== false
  ) {
    const lockedR = Math.max(.01, breakevenBufferR);
    const grossStopFloorR = lockedR + executionCostR;
    const desiredStopLoss = entryPrice
      + (side * grossStopFloorR * originalRiskDistance);
    return result(
      'close_profit',
      desiredStopLoss,
      lockedR,
      currentStopR,
      earlyCriticalGivebackR,
      grossStopFloorR,
      executionCostR,
      [
        'EARLY_MFE_GIVEBACK_CRITICAL',
        microstructureConfirmed
          ? 'M1_MICROSTRUCTURE_WEAKNESS_CONFIRMED'
          : 'MULTI_MINUTE_WEAKNESS_CONFIRMED',
        'POSITION_STILL_PROFITABLE'
      ]
    );
  }
  if (maxFavorableR < activationR) {
    return result(
      'hold',
      null,
      0,
      currentStopR,
      0,
      0,
      executionCostR,
      ['PROFIT_PROTECTION_NOT_ACTIVATED']
    );
  }

  // From 0.75R, first remove the possibility of a normal full loss.  Once
  // the path reaches 1R, trail behind running MFE by the larger of a fixed
  // noise allowance or a fraction of the achieved move.
  const trailGivebackAllowanceR = maxFavorableR >= fullActivationR
    ? Math.max(minimumTrailGivebackR, maxFavorableR * trailGivebackFraction)
    : Math.max(0, maxFavorableR - breakevenBufferR);
  const lockedR = maxFavorableR >= fullActivationR
    ? Math.max(breakevenBufferR, maxFavorableR - trailGivebackAllowanceR)
    : breakevenBufferR;
  // `lockedR` is a net floor. Add known/estimated friction before converting
  // it back to a price so a positive SL does not become a net loss.
  const grossStopFloorR = lockedR + executionCostR;
  const desiredStopLoss = entryPrice
    + (side * grossStopFloorR * originalRiskDistance);
  const marketExitThresholdR = Math.max(
    marketExitGivebackR,
    maxFavorableR * .45
  );

  if (
    currentR >= minimumMarketExitProfitR
    && givebackR >= marketExitThresholdR
    && weaknessConfirmed
    && input.transactionCostEstimateComplete !== false
  ) {
    return result(
      'close_profit',
      desiredStopLoss,
      lockedR,
      currentStopR,
      trailGivebackAllowanceR,
      grossStopFloorR,
      executionCostR,
      [
        'MFE_GIVEBACK_ABOVE_MARKET_EXIT_THRESHOLD',
        microstructureConfirmed
          ? 'M1_MICROSTRUCTURE_WEAKNESS_CONFIRMED'
          : 'MULTI_MINUTE_WEAKNESS_CONFIRMED',
        'POSITION_STILL_PROFITABLE'
      ]
    );
  }
  if (grossStopFloorR > currentStopR + minimumStopImprovementR) {
    return result(
      'tighten_stop',
      desiredStopLoss,
      lockedR,
      currentStopR,
      trailGivebackAllowanceR,
      grossStopFloorR,
      executionCostR,
      [
        maxFavorableR >= fullActivationR
          ? 'ADAPTIVE_MFE_TRAIL_ACTIVATED'
          : 'BREAKEVEN_PROTECTION_ACTIVATED',
        'STOP_ONLY_MOVES_TOWARD_PROFIT'
      ]
    );
  }
  return result(
    'hold',
    null,
    lockedR,
    currentStopR,
    trailGivebackAllowanceR,
    grossStopFloorR,
    executionCostR,
    ['EXISTING_STOP_ALREADY_AT_OR_ABOVE_PROTECTION_FLOOR']
  );
}

/**
 * Updates the path-dependent outcome for an MT5 Demo position. PnL and risk
 * are both account-currency values, so R remains comparable across symbols.
 * This is telemetry for supervised/Shadow exit learning; it does not issue an
 * exit command.
 */
export function updateBrokerPositionLearning(
  previous: BrokerPositionLearningInput,
  unrealizedPnl: unknown
): BrokerPositionLearning {
  const pnl = bounded(finite(unrealizedPnl));
  const initialRisk = Math.abs(finite(previous.initialRisk));
  const currentR = initialRisk > Number.EPSILON
    ? bounded(pnl / initialRisk)
    : 0;
  const maxFavorableR = Math.max(
    0,
    bounded(finite(previous.maxFavorableR)),
    currentR
  );
  const maxAdverseR = Math.min(
    0,
    bounded(finite(previous.maxAdverseR)),
    currentR
  );
  const peakUnrealizedPnl = Math.max(
    0,
    bounded(finite(previous.peakUnrealizedPnl)),
    pnl
  );
  const troughUnrealizedPnl = Math.min(
    0,
    bounded(finite(previous.troughUnrealizedPnl)),
    pnl
  );
  return {
    currentR,
    maxFavorableR,
    maxAdverseR,
    peakUnrealizedPnl,
    troughUnrealizedPnl,
    givebackR: Math.max(0, maxFavorableR - currentR)
  };
}
