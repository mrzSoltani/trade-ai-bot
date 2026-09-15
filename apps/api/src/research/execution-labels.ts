export type FirstPassageLabel = -1 | 0 | 1;

export type FirstPassageResult = {
  label: FirstPassageLabel;
  labelEndIndex: number | null;
  /** First executable open-to-horizon return after estimated costs. */
  returnAtHorizon: number;
  /** Conservative M1 proxy for the first fill after the decision. */
  entryPrice: number;
  /** Executable, direction-signed gross return before per-row costs. */
  executableReturn: number;
  /** Same executable return after the supplied cost estimate. */
  executableReturnNet: number;
  /** Direction-specific gross returns used by the event-driven evaluator. */
  executableLongReturn: number;
  executableShortReturn: number;
  executableLongReturnNet: number;
  executableShortReturnNet: number;
  riskDistance: number;
  targetDistance: number;
  quality: 'm1_ohlc_worst_case' | 'incomplete' | 'ambiguous';
  outcome: 'long_target' | 'long_stop' | 'short_target' | 'short_stop' | 'horizon' | 'ambiguous';
};

export const FAST_IMPULSE_LABEL_CONTRACT_VERSION =
  'fast_profit_0p5R_1R_1p5R_2R_speed_and_xau6_within_5_m1_bars_v5' as const;

/**
 * Gold is quoted in USD per troy ounce. This is an auxiliary historical
 * target for the user's XAUUSD fast-scalp question: did an executable path
 * travel at least six quote-price dollars within five closed M1 candles?
 * It never replaces the cross-instrument R-normalized target.
 */
export const XAU_FAST_MOVE_USD_THRESHOLD = 6 as const;

export type FastImpulseTier =
  | 'quiet'
  | 'medium'
  | 'strong'
  | 'exceptional';

export type FastImpulseResult = {
  /** Binary event target: 1 means an executable >=1R impulse arrived in <= 5 M1 bars. */
  label: 0 | 1;
  direction: FirstPassageLabel;
  barsToTarget: number | null;
  targetRPerBar: number;
  targetRiskReward: 0 | 1 | 1.5 | 2;
  /** First unambiguous arrival time for each cost-aware profit barrier. */
  barsTo0p5R: number | null;
  barsTo1R: number | null;
  barsTo1p5R: number | null;
  barsTo2R: number | null;
  /** Time-to-first-profit class. Derived from barsTo1R, never an input feature. */
  fastProfitBucket: 'no_fast_profit' | 'immediate_1_2' | 'fast_3' | 'late_4_5';
  /** Conservative favorable/adverse excursion before the configured stop. */
  maxFavorableMove5mPrice: number;
  maxAdverseMove5mPrice: number;
  maxFavorableMove5mR: number;
  maxAdverseMove5mR: number;
  /** XAUUSD-only auxiliary target. `null` for every other instrument. */
  xauSixDollarLabel: 0 | 1 | null;
  xauSixDollarDirection: FirstPassageLabel | null;
  xauSixDollarBarsToTarget: number | null;
  xauSixDollarThresholdPrice: typeof XAU_FAST_MOVE_USD_THRESHOLD | null;
  /** Speed tier, not a second direction label. */
  tier: FastImpulseTier;
  /** Ordered audit value used only for bounded sample weighting. */
  strength: 0 | 1 | 2 | 3;
  definitionVersion: typeof FAST_IMPULSE_LABEL_CONTRACT_VERSION;
};

type FutureBar = { open: number; high: number; low: number; close: number; timestamp?: Date | string };
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;

/**
 * Widen the gross target so the reward/risk ratio remains at least the
 * requested value after round-trip friction.  If C is the estimated cost,
 * net reward is `target - C` and net risk is `stop + C`.
 */
export function costAwareTargetDistance(entry: number, riskDistance: number, transactionCostReturn = 0, targetRiskReward = 2): number {
  const boundedRiskReward = Math.max(2, Number.isFinite(targetRiskReward) ? targetRiskReward : 2);
  if (!(entry > 0) || !(riskDistance > 0)) return Math.max(0, riskDistance) * boundedRiskReward;
  const costDistance = entry * Math.max(0, finite(transactionCostReturn));
  return (boundedRiskReward * (riskDistance + costDistance)) + costDistance;
}

/** Cost-aware auxiliary barrier; unlike the execution target it may be 1R. */
export function costAwareImpulseDistance(
  entry: number,
  riskDistance: number,
  transactionCostReturn = 0,
  targetRiskReward = 1
): number {
  const boundedRiskReward = Math.max(
    .5,
    Math.min(2, Number.isFinite(targetRiskReward) ? targetRiskReward : 1)
  );
  if (!(entry > 0) || !(riskDistance > 0)) {
    return Math.max(0, riskDistance) * boundedRiskReward;
  }
  const costDistance = entry * Math.max(0, finite(transactionCostReturn));
  return (boundedRiskReward * (riskDistance + costDistance)) + costDistance;
}

type DirectionalImpulseCandidate = {
  direction: -1 | 1;
  strength: 0 | 1 | 2 | 3;
  barsToTarget: number | null;
  targetRiskReward: 0 | 1 | 1.5 | 2;
  barsTo0p5R: number | null;
  barsTo1R: number | null;
  barsTo1p5R: number | null;
  barsTo2R: number | null;
  maxFavorableMove: number;
  maxAdverseMove: number;
};

const directionalImpulseCandidate = (
  entry: number,
  riskDistance: number,
  futureBars: FutureBar[],
  transactionCostReturn: number,
  direction: -1 | 1
): DirectionalImpulseCandidate => {
  const tiers = [
    { strength: 1 as const, targetRiskReward: 1 as const },
    { strength: 2 as const, targetRiskReward: 1.5 as const },
    { strength: 3 as const, targetRiskReward: 2 as const }
  ];
  const stop = entry - (direction * riskDistance);
  let strength: DirectionalImpulseCandidate['strength'] = 0;
  let barsToTarget: number | null = null;
  let targetRiskReward: DirectionalImpulseCandidate['targetRiskReward'] = 0;
  let barsTo0p5R: number | null = null;
  let barsTo1R: number | null = null;
  let barsTo1p5R: number | null = null;
  let barsTo2R: number | null = null;
  let maxFavorableMove = 0;
  let maxAdverseMove = 0;
  for (let index = 0; index < Math.min(5, futureBars.length); index += 1) {
    const bar = futureBars[index]!;
    const open = finite(bar.open, entry);
    const high = finite(bar.high, open);
    const low = finite(bar.low, open);
    const gapThroughStop = direction === 1 ? open <= stop : open >= stop;
    if (gapThroughStop) break;
    const stopTouched = direction === 1 ? low <= stop : high >= stop;
    const halfRDistance = costAwareImpulseDistance(
      entry,
      riskDistance,
      transactionCostReturn,
      .5
    );
    const halfRTarget = entry + (direction * halfRDistance);
    const halfRTouched = direction === 1
      ? high >= halfRTarget
      : low <= halfRTarget;
    const favorableMove = Math.max(
      0,
      direction === 1 ? high - entry : entry - low
    );
    const adverseMove = Math.max(
      0,
      direction === 1 ? entry - low : high - entry
    );
    maxAdverseMove = Math.max(
      maxAdverseMove,
      Math.min(adverseMove, riskDistance)
    );
    let touchedStrength: DirectionalImpulseCandidate['strength'] = strength;
    let touchedRiskReward: DirectionalImpulseCandidate['targetRiskReward'] = targetRiskReward;
    for (const tier of tiers) {
      const distance = costAwareImpulseDistance(
        entry,
        riskDistance,
        transactionCostReturn,
        tier.targetRiskReward
      );
      const target = entry + (direction * distance);
      const touched = direction === 1 ? high >= target : low <= target;
      if (touched && tier.strength > touchedStrength) {
        touchedStrength = tier.strength;
        touchedRiskReward = tier.targetRiskReward;
      }
    }
    // OHLC cannot reveal whether a new target or the stop happened first.
    // Keep a tier already achieved on an earlier bar, but never upgrade it
    // using an ambiguous same-bar path.
    if (stopTouched && (touchedStrength > strength || (halfRTouched && barsTo0p5R === null))) break;
    // A bar that also touches the stop has unknown intrabar ordering. Do not
    // let its favorable extreme become invented captured profit.
    if (!stopTouched) {
      maxFavorableMove = Math.max(maxFavorableMove, favorableMove);
    }
    if (touchedStrength > strength) {
      strength = touchedStrength;
      targetRiskReward = touchedRiskReward;
      barsToTarget = index + 1;
    }
    if (halfRTouched && barsTo0p5R === null) barsTo0p5R = index + 1;
    if (touchedStrength >= 1 && barsTo1R === null) barsTo1R = index + 1;
    if (touchedStrength >= 2 && barsTo1p5R === null) barsTo1p5R = index + 1;
    if (touchedStrength >= 3 && barsTo2R === null) barsTo2R = index + 1;
    // Keep scanning after the first 2R arrival so the audit excursion really
    // covers the full five-bar opportunity window. The first-passage clocks
    // above remain frozen at their earliest causal hit; only a later stop
    // ends the conservative excursion path.
    if (stopTouched) break;
  }
  return {
    direction,
    strength,
    barsToTarget,
    targetRiskReward,
    barsTo0p5R,
    barsTo1R,
    barsTo1p5R,
    barsTo2R,
    maxFavorableMove,
    maxAdverseMove
  };
};

type AbsoluteMoveCandidate = {
  direction: -1 | 1;
  label: 0 | 1;
  barsToTarget: number | null;
  maxFavorableMove: number;
};

const directionalAbsoluteMoveCandidate = (
  entry: number,
  riskDistance: number,
  futureBars: FutureBar[],
  direction: -1 | 1,
  targetDistance: number
): AbsoluteMoveCandidate => {
  const stop = entry - (direction * riskDistance);
  const target = entry + (direction * targetDistance);
  let maxFavorableMove = 0;
  for (let index = 0; index < Math.min(5, futureBars.length); index += 1) {
    const bar = futureBars[index]!;
    const open = finite(bar.open, entry);
    const high = finite(bar.high, open);
    const low = finite(bar.low, open);
    const gapThroughStop = direction === 1 ? open <= stop : open >= stop;
    if (gapThroughStop) break;
    const stopTouched = direction === 1 ? low <= stop : high >= stop;
    const targetTouched = direction === 1 ? high >= target : low <= target;
    // With M1 OHLC the order is unknowable. A target and stop in one candle
    // is deliberately not called a six-dollar opportunity.
    if (stopTouched && targetTouched) break;
    if (!stopTouched) {
      maxFavorableMove = Math.max(
        maxFavorableMove,
        direction === 1 ? high - entry : entry - low
      );
    }
    if (targetTouched) {
      return {
        direction,
        label: 1,
        barsToTarget: index + 1,
        maxFavorableMove
      };
    }
    if (stopTouched) break;
  }
  return { direction, label: 0, barsToTarget: null, maxFavorableMove };
};

const isXauUsdSymbol = (symbol: string | undefined): boolean =>
  (symbol ?? '').trim().toUpperCase() === 'XAUUSD';

/**
 * Auxiliary event label for the precursor model.  It never supplies trade
 * direction to the execution coordinator: it only asks whether the existing
 * a conservative cost-aware move arrived within five fully future M1 bars:
 * medium=1R, strong=1.5R and exceptional=2R. Stops, horizon outcomes and
 * ambiguous same-bar OHLC paths are quiet/non-impulse observations.
 *
 * Keeping the 1R/1.5R/2R hierarchy cost-normalized makes the label comparable
 * across FX, gold and the index. A raw pip/point threshold would silently give
 * each instrument and volatility regime a different target.
 */
export function classifyFastImpulse(
  result: FirstPassageResult,
  futureBars: FutureBar[],
  transactionCostReturn = 0,
  symbol?: string
): FastImpulseResult {
  const complete = result.entryPrice > 0
    && result.riskDistance > 0
    && futureBars.length >= 5;
  const long = complete
    ? directionalImpulseCandidate(
        result.entryPrice,
        result.riskDistance,
        futureBars,
        transactionCostReturn,
        1
      )
    : null;
  const short = complete
    ? directionalImpulseCandidate(
        result.entryPrice,
        result.riskDistance,
        futureBars,
        transactionCostReturn,
        -1
      )
    : null;
  const selected = !long || !short
    ? null
    : long.strength > short.strength
      ? long
      : short.strength > long.strength
        ? short
        : long.strength === 0
          ? null
          : (long.barsToTarget ?? Infinity) < (short.barsToTarget ?? Infinity)
            ? long
            : (short.barsToTarget ?? Infinity) < (long.barsToTarget ?? Infinity)
              ? short
              : null;
  // The 0.5R clock is an evaluation-only tradeability target. It can be
  // reached without the executable >=1R impulse label becoming positive, so
  // it must not inherit the >=1R `selected` candidate. Preserve the same
  // conservative direction rule: one-sided or strictly earlier arrival is
  // usable; an equal-bar two-sided OHLC touch is ambiguous and remains null.
  const halfRSelected = !long || !short
    ? null
    : long.barsTo0p5R !== null && short.barsTo0p5R === null
      ? long
      : short.barsTo0p5R !== null && long.barsTo0p5R === null
        ? short
        : long.barsTo0p5R === null || short.barsTo0p5R === null
          ? null
          : long.barsTo0p5R < short.barsTo0p5R
            ? long
            : short.barsTo0p5R < long.barsTo0p5R
              ? short
              : null;
  const strength: FastImpulseResult['strength'] = selected?.strength ?? 0;
  const barsToTarget = selected?.barsToTarget ?? null;
  const impulse = strength > 0 && barsToTarget !== null;
  const tier: FastImpulseTier = strength === 3
    ? 'exceptional'
    : strength === 2
      ? 'strong'
      : strength === 1
        ? 'medium'
        : 'quiet';
  const barsTo1R = selected?.barsTo1R ?? null;
  const fastProfitBucket: FastImpulseResult['fastProfitBucket'] = barsTo1R === null
    ? 'no_fast_profit'
    : barsTo1R <= 2
      ? 'immediate_1_2'
      : barsTo1R === 3
        ? 'fast_3'
        : 'late_4_5';
  const xauEligible = complete && isXauUsdSymbol(symbol);
  const xauLong = xauEligible
    ? directionalAbsoluteMoveCandidate(
        result.entryPrice,
        result.riskDistance,
        futureBars,
        1,
        XAU_FAST_MOVE_USD_THRESHOLD
      )
    : null;
  const xauShort = xauEligible
    ? directionalAbsoluteMoveCandidate(
        result.entryPrice,
        result.riskDistance,
        futureBars,
        -1,
        XAU_FAST_MOVE_USD_THRESHOLD
      )
    : null;
  const xauSelected = !xauLong || !xauShort
    ? null
    : xauLong.label > xauShort.label
      ? xauLong
      : xauShort.label > xauLong.label
        ? xauShort
        : xauLong.label === 0
          ? null
          : (xauLong.barsToTarget ?? Infinity) < (xauShort.barsToTarget ?? Infinity)
            ? xauLong
            : (xauShort.barsToTarget ?? Infinity) < (xauLong.barsToTarget ?? Infinity)
              ? xauShort
              : null;
  const excursionSelected = selected
    ?? (!long || !short
      ? null
      : long.maxFavorableMove > short.maxFavorableMove
        ? long
        : short.maxFavorableMove > long.maxFavorableMove
          ? short
          : long.maxAdverseMove <= short.maxAdverseMove
            ? long
            : short);
  const excursionFavorable = excursionSelected?.maxFavorableMove ?? 0;
  const excursionAdverse = excursionSelected?.maxAdverseMove ?? 0;
  return {
    label: impulse ? 1 : 0,
    direction: impulse ? selected!.direction : 0,
    barsToTarget: impulse ? barsToTarget : null,
    targetRPerBar: impulse
      ? selected!.targetRiskReward / Math.max(1, barsToTarget)
      : 0,
    targetRiskReward: impulse ? selected!.targetRiskReward : 0,
    barsTo0p5R: halfRSelected?.barsTo0p5R ?? null,
    barsTo1R,
    barsTo1p5R: selected?.barsTo1p5R ?? null,
    barsTo2R: selected?.barsTo2R ?? null,
    fastProfitBucket,
    maxFavorableMove5mPrice: excursionFavorable,
    maxAdverseMove5mPrice: excursionAdverse,
    maxFavorableMove5mR: excursionFavorable / Math.max(
      result.riskDistance,
      Number.EPSILON
    ),
    maxAdverseMove5mR: excursionAdverse / Math.max(
      result.riskDistance,
      Number.EPSILON
    ),
    xauSixDollarLabel: xauEligible ? (xauSelected ? 1 : 0) : null,
    xauSixDollarDirection: xauEligible ? (xauSelected?.direction ?? 0) : null,
    xauSixDollarBarsToTarget: xauSelected?.barsToTarget ?? null,
    xauSixDollarThresholdPrice: xauEligible
      ? XAU_FAST_MOVE_USD_THRESHOLD
      : null,
    tier,
    strength,
    definitionVersion: FAST_IMPULSE_LABEL_CONTRACT_VERSION
  };
}

/**
 * Cost-aware first-passage label matching the executable 1R/2R plan.  OHLC
 * cannot reveal the tick order inside one candle; if both barriers are hit in
 * one bar we take the conservative ambiguous path instead of inventing a win.
 */
export function labelFirstPassage(
  decisionPrice: number,
  riskDistance: number,
  futureBars: FutureBar[],
  horizonBars: number,
  transactionCostReturn = 0,
  targetRiskReward = 2
): FirstPassageResult {
  const boundedRiskReward = Math.max(2, Number.isFinite(targetRiskReward) ? targetRiskReward : 2);
  const cost = Math.max(0, finite(transactionCostReturn));
  const firstExecutableOpen = finite(futureBars[0]?.open);
  const entry = firstExecutableOpen > 0 ? firstExecutableOpen : decisionPrice;
  const targetDistance = costAwareTargetDistance(entry, riskDistance, cost, boundedRiskReward);
  if (!(decisionPrice > 0) || !(firstExecutableOpen > 0) || !(riskDistance > 0) || futureBars.length < horizonBars) {
    return {
      label: 0, labelEndIndex: null, returnAtHorizon: 0, executableReturn: 0, executableReturnNet: 0,
      executableLongReturn: 0, executableShortReturn: 0, executableLongReturnNet: 0, executableShortReturnNet: 0,
      entryPrice: entry, riskDistance, targetDistance, quality: 'incomplete', outcome: 'horizon'
    };
  }
  const longTarget = entry + targetDistance; const longStop = entry - riskDistance;
  const shortTarget = entry - targetDistance; const shortStop = entry + riskDistance;
  let longOutcome: 'target' | 'stop' | 'horizon' | 'ambiguous' = 'horizon';
  let shortOutcome: 'target' | 'stop' | 'horizon' | 'ambiguous' = 'horizon';
  let longOutcomeIndex: number | null = null;
  let shortOutcomeIndex: number | null = null;
  let longExecutableReturn: number | null = null;
  let shortExecutableReturn: number | null = null;
  for (let index = 0; index < horizonBars; index += 1) {
    const bar = futureBars[index];
    const open = finite(bar.open, entry); const high = finite(bar.high); const low = finite(bar.low);
    if (!(high > 0) || !(low > 0) || high < low) {
      // A non-finite high/low would fall back to 0, which reads as "price
      // touched zero": the long stop and the short target both appear hit, so
      // a data hole would be labelled a winning short. Fail the label closed
      // instead of inventing a trade. The online feedback path already
      // validates OHLC this way.
      return {
        label: 0, labelEndIndex: null, returnAtHorizon: 0, executableReturn: 0, executableReturnNet: 0,
        executableLongReturn: 0, executableShortReturn: 0, executableLongReturnNet: 0, executableShortReturnNet: 0,
        entryPrice: entry, riskDistance, targetDistance, quality: 'incomplete', outcome: 'horizon'
      };
    }
    const longHitTarget = high >= longTarget; const longHitStop = low <= longStop;
    const shortHitTarget = low <= shortTarget; const shortHitStop = high >= shortStop;
    if (longOutcome === 'horizon' && open <= longStop) {
      longOutcomeIndex = index;
      longOutcome = 'stop';
      // A gap through the stop is filled at the adverse open, not at the
      // configured stop price.
      longExecutableReturn = open / entry - 1;
    } else if (longOutcome === 'horizon' && open >= longTarget) {
      longOutcomeIndex = index; longOutcome = 'target';
      // Cap favorable gaps at the planned target to avoid optimistic labels.
      longExecutableReturn = targetDistance / entry;
    } else if (longOutcome === 'horizon' && (longHitTarget || longHitStop)) {
      longOutcomeIndex = index;
      longOutcome = longHitTarget && longHitStop ? 'ambiguous' : longHitTarget ? 'target' : 'stop';
      longExecutableReturn = longOutcome === 'target' ? targetDistance / entry : -riskDistance / entry;
    }
    if (shortOutcome === 'horizon' && open >= shortStop) {
      shortOutcomeIndex = index;
      shortOutcome = 'stop';
      shortExecutableReturn = 1 - (open / entry);
    } else if (shortOutcome === 'horizon' && open <= shortTarget) {
      shortOutcomeIndex = index; shortOutcome = 'target';
      shortExecutableReturn = targetDistance / entry;
    } else if (shortOutcome === 'horizon' && (shortHitTarget || shortHitStop)) {
      shortOutcomeIndex = index;
      shortOutcome = shortHitTarget && shortHitStop ? 'ambiguous' : shortHitTarget ? 'target' : 'stop';
      shortExecutableReturn = shortOutcome === 'target' ? targetDistance / entry : -riskDistance / entry;
    }
  }
  const horizonClose = finite(futureBars[horizonBars - 1]?.close, entry);
  const rawReturn = horizonClose / entry - 1;
  const longGross = longOutcome === 'ambiguous' ? -riskDistance / entry : longExecutableReturn ?? rawReturn;
  const shortGross = shortOutcome === 'ambiguous' ? -riskDistance / entry : shortExecutableReturn ?? (1 - (horizonClose / entry));
  let label: FirstPassageLabel = 0;
  let labelEndIndex: number | null = null;
  let outcome: FirstPassageResult['outcome'] = 'horizon';
  const longWin = longOutcome === 'target';
  const shortWin = shortOutcome === 'target';
  if (longWin && shortWin && longOutcomeIndex === shortOutcomeIndex) {
    outcome = 'ambiguous';
    labelEndIndex = longOutcomeIndex;
  } else if (longWin && (!shortWin || (longOutcomeIndex ?? Infinity) < (shortOutcomeIndex ?? Infinity))) {
    label = 1; labelEndIndex = longOutcomeIndex; outcome = 'long_target';
  } else if (shortWin && (!longWin || (shortOutcomeIndex ?? Infinity) < (longOutcomeIndex ?? Infinity))) {
    label = -1; labelEndIndex = shortOutcomeIndex; outcome = 'short_target';
  } else if (longOutcome === 'ambiguous' || shortOutcome === 'ambiguous') {
    outcome = 'ambiguous';
    labelEndIndex = Math.min(longOutcomeIndex ?? Infinity, shortOutcomeIndex ?? Infinity);
    if (!Number.isFinite(labelEndIndex)) labelEndIndex = null;
  } else if (longOutcome === 'stop' && (shortOutcome === 'horizon' || (longOutcomeIndex ?? Infinity) <= (shortOutcomeIndex ?? Infinity))) {
    outcome = 'long_stop'; labelEndIndex = longOutcomeIndex;
  } else if (shortOutcome === 'stop') {
    outcome = 'short_stop'; labelEndIndex = shortOutcomeIndex;
  }
  // The signed executable return is expressed from a long-trade perspective;
  // the training service multiplies it by the predicted direction.  For a
  // conservative ambiguous/no-trade bar, use zero rather than inventing an
  // intrabar path.
  const executableReturn = label === 1
      ? longGross
      : label === -1
        ? -shortGross
        : rawReturn;
  return {
    label,
    labelEndIndex,
    returnAtHorizon: rawReturn - cost,
    executableReturn,
    executableReturnNet: executableReturn - cost,
    executableLongReturn: longGross,
    executableShortReturn: shortGross,
    executableLongReturnNet: longGross - cost,
    executableShortReturnNet: shortGross - cost,
    entryPrice: entry,
    riskDistance,
    targetDistance,
    // Keep the historical quality value stable for API consumers; the more
    // precise barrier classification is exposed separately as `outcome`.
    quality: 'm1_ohlc_worst_case',
    outcome
  };
}
