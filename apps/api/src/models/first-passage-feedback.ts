import {
  FAST_IMPULSE_LABEL_CONTRACT_VERSION,
  classifyFastImpulse,
  labelFirstPassage,
  type FirstPassageLabel
} from '../research/execution-labels';

export const FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION =
  'cost_adjusted_first_passage_feedback_v1';
/**
 * Explicit outcome contract for the legacy/auxiliary close-to-close labeler.
 * Keeping this value on every matured outcome lets downstream routers reject
 * missing or incompatible evidence instead of guessing from model metadata.
 */
export const CLOSE_TO_CLOSE_FEEDBACK_CONTRACT_VERSION =
  'close_to_close_directional_feedback_v1';
export const FAST_PROFIT_FEEDBACK_CONTRACT_VERSION =
  'fast_profit_feedback_5bar_v1';

export type FeedbackFutureBar = {
  timestamp?: Date | string;
  open?: unknown;
  high?: unknown;
  low?: unknown;
  close?: unknown;
};

export type FirstPassageFeedbackResult = {
  actualDirection: FirstPassageLabel;
  predictedDirection: FirstPassageLabel;
  directionalReturn: number;
  rawReturn: number;
  entryPrice: number;
  exitPrice: number;
  labelEndIndex: number | null;
  labelEndTimestamp: Date | null;
  barrierOutcome:
    | 'long_target'
    | 'long_stop'
    | 'short_target'
    | 'short_stop'
    | 'horizon'
    | 'ambiguous';
  labelQuality: 'm1_ohlc_worst_case';
  riskDistance: number;
  targetDistance: number;
  transactionCostReturn: number;
  minimumRiskReward: number;
  fastProfit: {
    label: 0 | 1;
    direction: FirstPassageLabel;
    barsTo1R: number | null;
    barsTo1p5R: number | null;
    barsTo2R: number | null;
    bucket: 'no_fast_profit' | 'immediate_1_2' | 'fast_3' | 'late_4_5';
    maxFavorableMoveR: number;
    maxAdverseMoveR: number;
    xauSixDollarLabel: 0 | 1 | null;
    xauSixDollarBarsToTarget: number | null;
    labelContractVersion: typeof FAST_IMPULSE_LABEL_CONTRACT_VERSION;
    feedbackContractVersion: typeof FAST_PROFIT_FEEDBACK_CONTRACT_VERSION;
  };
  feedbackContractVersion: typeof FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION;
};

export type FirstPassageFeedbackFailure =
  | 'INVALID_FIRST_PASSAGE_CONTRACT'
  | 'INCOMPLETE_FUTURE_PATH'
  | 'NON_CONTIGUOUS_FUTURE_PATH'
  | 'INVALID_FUTURE_OHLC';

export type FirstPassageFeedbackEvaluation =
  | { ok: true; value: FirstPassageFeedbackResult }
  | { ok: false; reason: FirstPassageFeedbackFailure };

const finiteNumber = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const timestampMilliseconds = (value: unknown): number | null => {
  const milliseconds = value instanceof Date
    ? value.getTime()
    : typeof value === 'string'
      ? new Date(value).getTime()
      : Number.NaN;
  return Number.isFinite(milliseconds) ? milliseconds : null;
};

/**
 * Evaluates online feedback with the exact event-driven target used by the
 * unified training dataset: next-bar executable open, cost-aware 1R/2R
 * barriers and conservative handling when both barriers occur in one OHLC
 * candle. Invalid or incomplete paths fail closed instead of silently
 * becoming close-to-close labels.
 */
export function evaluateFirstPassageFeedback(input: {
  predictionTimestampMs: number;
  timeframeMs: number;
  horizonBars: number;
  decisionPrice: number;
  riskDistance: number;
  transactionCostReturn: number;
  minimumRiskReward: number;
  predictedDirection: FirstPassageLabel;
  symbol?: string;
  futureBars: FeedbackFutureBar[];
}): FirstPassageFeedbackEvaluation {
  const {
    predictionTimestampMs,
    timeframeMs,
    horizonBars,
    decisionPrice,
    riskDistance,
    predictedDirection
  } = input;
  const transactionCostReturn = Math.max(0, input.transactionCostReturn);
  const minimumRiskReward = Math.max(2, input.minimumRiskReward);

  if (
    !Number.isFinite(predictionTimestampMs)
    || !(timeframeMs > 0)
    || !Number.isInteger(horizonBars)
    || horizonBars <= 0
    || !(decisionPrice > 0)
    || !(riskDistance > 0)
    || !Number.isFinite(transactionCostReturn)
    || !Number.isFinite(minimumRiskReward)
  ) {
    return { ok: false, reason: 'INVALID_FIRST_PASSAGE_CONTRACT' };
  }
  if (input.futureBars.length !== horizonBars) {
    return { ok: false, reason: 'INCOMPLETE_FUTURE_PATH' };
  }

  const futureBars = input.futureBars.map((bar, index) => {
    const timestampMs = timestampMilliseconds(bar.timestamp);
    if (timestampMs !== predictionTimestampMs + (index * timeframeMs)) {
      return null;
    }
    const open = finiteNumber(bar.open);
    const high = finiteNumber(bar.high);
    const low = finiteNumber(bar.low);
    const close = finiteNumber(bar.close);
    if (
      open === null || high === null || low === null || close === null
      || !(open > 0) || !(high > 0) || !(low > 0) || !(close > 0)
      || high < Math.max(open, close, low)
      || low > Math.min(open, close, high)
    ) {
      return undefined;
    }
    return {
      timestamp: new Date(timestampMs),
      open,
      high,
      low,
      close
    };
  });
  if (futureBars.some((bar) => bar === null)) {
    return { ok: false, reason: 'NON_CONTIGUOUS_FUTURE_PATH' };
  }
  if (futureBars.some((bar) => bar === undefined)) {
    return { ok: false, reason: 'INVALID_FUTURE_OHLC' };
  }

  const validBars = futureBars as Array<{
    timestamp: Date;
    open: number;
    high: number;
    low: number;
    close: number;
  }>;
  const label = labelFirstPassage(
    decisionPrice,
    riskDistance,
    validBars,
    horizonBars,
    transactionCostReturn,
    minimumRiskReward
  );
  if (label.quality !== 'm1_ohlc_worst_case') {
    return { ok: false, reason: 'INCOMPLETE_FUTURE_PATH' };
  }
  const fastProfit = classifyFastImpulse(
    label,
    validBars,
    transactionCostReturn,
    input.symbol
  );

  const exitPrice = validBars[horizonBars - 1].close;
  const predictedReturn = predictedDirection === 1
    ? label.executableLongReturnNet
    : predictedDirection === -1
      ? label.executableShortReturnNet
      : 0;
  const labelEndTimestamp = label.labelEndIndex === null
    ? null
    : new Date(
        validBars[label.labelEndIndex].timestamp.getTime() + timeframeMs
      );

  return {
    ok: true,
    value: {
      actualDirection: label.label,
      predictedDirection,
      directionalReturn: predictedReturn,
      rawReturn: (exitPrice / label.entryPrice) - 1,
      entryPrice: label.entryPrice,
      exitPrice,
      labelEndIndex: label.labelEndIndex,
      labelEndTimestamp,
      barrierOutcome: label.outcome,
      labelQuality: label.quality,
      riskDistance,
      targetDistance: label.targetDistance,
      transactionCostReturn,
      minimumRiskReward,
      fastProfit: {
        label: fastProfit.label,
        direction: fastProfit.direction,
        barsTo1R: fastProfit.barsTo1R,
        barsTo1p5R: fastProfit.barsTo1p5R,
        barsTo2R: fastProfit.barsTo2R,
        bucket: fastProfit.fastProfitBucket,
        maxFavorableMoveR: fastProfit.maxFavorableMove5mR,
        maxAdverseMoveR: fastProfit.maxAdverseMove5mR,
        xauSixDollarLabel: fastProfit.xauSixDollarLabel,
        xauSixDollarBarsToTarget: fastProfit.xauSixDollarBarsToTarget,
        labelContractVersion: fastProfit.definitionVersion,
        feedbackContractVersion: FAST_PROFIT_FEEDBACK_CONTRACT_VERSION
      },
      feedbackContractVersion: FIRST_PASSAGE_FEEDBACK_CONTRACT_VERSION
    }
  };
}
