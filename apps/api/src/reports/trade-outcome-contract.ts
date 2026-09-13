import {
  classifyImmutableStopLossGeometry,
  isManagedStrategyExitReason
} from '../execution/trade-channel-events';

type RecordDocument = Record<string, any>;

export const CAUSAL_TRADE_OUTCOME_VERSION = 'causal-trade-outcome-v1' as const;

export const CAUSAL_EXIT_REASON_CATEGORIES = [
  'full_take_profit',
  'initial_stop_loss',
  'trailing_stop_loss',
  'manual_exit',
  'strategy_exit',
  'breakeven',
  'other'
] as const;

export type CausalExitReasonCategory = typeof CAUSAL_EXIT_REASON_CATEGORIES[number];
export type ExitOutcomeClass =
  | 'full_take_profit'
  | 'initial_stop_loss'
  | 'trailing_stop_profit_strong'
  | 'trailing_stop_profit_small'
  | 'trailing_stop_breakeven'
  | 'trailing_stop_loss'
  | 'manual_profit'
  | 'manual_breakeven'
  | 'manual_loss'
  | 'strategy_profit'
  | 'strategy_breakeven'
  | 'strategy_loss'
  | 'other_profit'
  | 'other_breakeven'
  | 'other_loss';
export type TrailingCaptureClass =
  | 'strong_profit'
  | 'small_profit'
  | 'breakeven'
  | 'loss'
  | 'not_trailing';

export type CausalTradeOutcome = {
  schemaVersion: typeof CAUSAL_TRADE_OUTCOME_VERSION;
  derivation: 'retroactive_read_time_from_immutable_trade_record';
  provenance: {
    brokerReasonSource: 'mt5_immutable_exit_deal_history' | 'unavailable';
    brokerReasonSchemaVersion: 'mt5-public-exit-reason-v1' | null;
    reasonCodes: number[];
    lastReasonCode: number | null;
    requestedReason: string | null;
    requestedReasonSource: 'internal_close_request' | 'unavailable';
    categoryEvidence: 'broker_reason_and_stop_geometry_validated_at_close' | 'unavailable';
    persistedExitReasonCategory: CausalExitReasonCategory | null;
    categoryDerivation: 'immutable_broker_deal_and_stop_geometry' | 'fail_closed';
  };
  exitReasonCategory: CausalExitReasonCategory;
  exitOutcomeClass: ExitOutcomeClass;
  trailingCaptureClass: TrailingCaptureClass;
  netResultClass: 'profit' | 'breakeven' | 'loss';
  realizedR: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  givebackR: number | null;
  profitCaptureRatio: number | null;
  givebackRatio: number | null;
  barsHeld: number | null;
  holdingTimeClass: 'fast' | 'normal' | 'slow' | 'unavailable';
  entryPrice: number | null;
  initialStopLoss: number | null;
  takeProfit: number | null;
  exitPrice: number | null;
  plannedRewardR: number | null;
  openedAt: string | null;
  closedAt: string | null;
  counterfactualEntryTiming: {
    status: 'requires_ordered_post_close_candles';
    allowedUse: 'matured_research_label_only';
    requiredInputs: ['entryPrice', 'initialStopLoss', 'takeProfit', 'exitPrice', 'openedAt', 'closedAt'];
  };
};

const finiteOrNull = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const positiveOrNull = (value: unknown): number | null => {
  const numeric = finiteOrNull(value);
  return numeric !== null && numeric > 0 ? numeric : null;
};
const boundedText = (value: unknown, maximum = 160): string | null => {
  if (typeof value !== 'string') return null;
  const clean = value.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, maximum);
  return clean || null;
};
const isoOrNull = (value: unknown): string | null => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};
const rounded = (value: number, digits = 6): number => Number(value.toFixed(digits));
const asRecord = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as RecordDocument : {};

type BrokerReasonProjection = {
  reasonCodes: number[];
  lastReasonCode: number;
  initialStopLoss: number | null;
  finalStopLoss: number | null;
};

/**
 * Validate the bounded projection written when MT5 close history was mature.
 * Raw request text is intentionally not accepted as broker proof.
 */
function brokerReasonProjection(value: unknown): BrokerReasonProjection | null {
  const evidence = asRecord(value);
  if (
    evidence.schemaVersion !== 'mt5-public-exit-reason-v1'
    || evidence.source !== 'mt5_immutable_exit_deal_history'
    || !Array.isArray(evidence.reasonCodes)
    || evidence.reasonCodes.length < 1
    || evidence.reasonCodes.length > 11
    || !Number.isSafeInteger(evidence.lastReasonCode)
  ) return null;
  const codes = evidence.reasonCodes.filter((item: unknown): item is number =>
    typeof item === 'number'
    && Number.isSafeInteger(item)
    && item >= 0
    && item <= 10);
  if (
    codes.length !== evidence.reasonCodes.length
    || new Set(codes).size !== codes.length
    || !codes.includes(evidence.lastReasonCode)
  ) return null;
  return {
    reasonCodes: [...codes].sort((left, right) => left - right),
    lastReasonCode: evidence.lastReasonCode,
    initialStopLoss: positiveOrNull(evidence.initialStopLoss),
    finalStopLoss: positiveOrNull(evidence.finalStopLoss)
  };
}

const onlyCode = (projection: BrokerReasonProjection | null, code: number): boolean =>
  projection?.reasonCodes.length === 1 && projection.reasonCodes[0] === code;

function firstPositive(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = positiveOrNull(value);
    if (numeric !== null) return numeric;
  }
  return null;
}

function firstFinite(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = finiteOrNull(value);
    if (numeric !== null) return numeric;
  }
  return null;
}

function priceTolerance(entryPrice: number, initialStopLoss: number): number {
  return Math.max(
    Number.EPSILON * 16,
    Math.abs(entryPrice) * 1e-7,
    Math.abs(entryPrice - initialStopLoss) * 1e-4
  );
}

function derivedStopCategory(
  trade: RecordDocument,
  projection: BrokerReasonProjection
): CausalExitReasonCategory {
  if (!onlyCode(projection, 4)) return 'other';
  const entryPrice = positiveOrNull(trade.entryPrice);
  const exitPrice = positiveOrNull(trade.exitPrice);
  const recordedInitialStop = firstPositive(trade.stopLoss, trade.initialStopLoss);
  const evidenceInitialStop = projection.initialStopLoss;
  const evidenceFinalStop = projection.finalStopLoss;
  if (
    entryPrice === null
    || exitPrice === null
    || recordedInitialStop === null
    || evidenceInitialStop === null
    || evidenceFinalStop === null
  ) return 'other';
  const tolerance = priceTolerance(entryPrice, recordedInitialStop);
  if (Math.abs(evidenceInitialStop - recordedInitialStop) > tolerance) return 'other';
  const inferredDirection = trade.direction === 'buy' || trade.direction === 'sell'
    ? trade.direction
    : recordedInitialStop < entryPrice
      ? 'buy'
      : recordedInitialStop > entryPrice
        ? 'sell'
        : null;
  return classifyImmutableStopLossGeometry({
    direction: inferredDirection,
    entryPrice,
    exitPrice,
    initialStopLoss: evidenceInitialStop,
    finalStopLoss: evidenceFinalStop
  });
}

function validatedBreakeven(trade: RecordDocument, projection: BrokerReasonProjection): boolean {
  const supportedReason = projection.reasonCodes.every((code) => code === 0 || code === 1 || code === 2)
    || onlyCode(projection, 3);
  const entryPrice = positiveOrNull(trade.entryPrice);
  const exitPrice = positiveOrNull(trade.exitPrice);
  const initialStopLoss = firstPositive(trade.stopLoss, trade.initialStopLoss, projection.initialStopLoss);
  const realized = firstFinite(trade.pnl, trade.realizedPnl, trade.rMultiple);
  return supportedReason
    && entryPrice !== null
    && exitPrice !== null
    && initialStopLoss !== null
    && realized !== null
    && Math.abs(realized) <= 1e-9
    && Math.abs(exitPrice - entryPrice) <= priceTolerance(entryPrice, initialStopLoss);
}

function validatedCategory(
  rawCategory: unknown,
  projection: BrokerReasonProjection | null,
  trade: RecordDocument
): CausalExitReasonCategory {
  if (!projection) return 'other';
  if (onlyCode(projection, 5)) return 'full_take_profit';
  if (onlyCode(projection, 4)) return derivedStopCategory(trade, projection);
  if (validatedBreakeven(trade, projection)) return 'breakeven';
  if (projection.reasonCodes.every((code) => code === 0 || code === 1 || code === 2)) {
    return 'manual_exit';
  }
  if (onlyCode(projection, 3) && isManagedStrategyExitReason(trade.reason)) {
    return 'strategy_exit';
  }
  // Persisted text/category is retained as lineage but never promoted to
  // broker proof. Unknown and mixed immutable reason codes fail closed.
  void rawCategory;
  return 'other';
}

function netResultClass(trade: RecordDocument, realizedR: number | null): 'profit' | 'breakeven' | 'loss' {
  const pnl = firstFinite(trade.pnl, trade.realizedPnl);
  if (pnl !== null) return pnl > 0 ? 'profit' : pnl < 0 ? 'loss' : 'breakeven';
  if (realizedR !== null) return realizedR > 0 ? 'profit' : realizedR < 0 ? 'loss' : 'breakeven';
  return trade.result === 'win' ? 'profit' : trade.result === 'loss' ? 'loss' : 'breakeven';
}

function exitOutcomeClass(
  category: CausalExitReasonCategory,
  result: 'profit' | 'breakeven' | 'loss',
  realizedR: number | null
): ExitOutcomeClass {
  if (category === 'full_take_profit') return 'full_take_profit';
  if (category === 'initial_stop_loss') return 'initial_stop_loss';
  if (category === 'trailing_stop_loss') {
    if (result === 'loss') return 'trailing_stop_loss';
    if (result === 'breakeven') return 'trailing_stop_breakeven';
    return realizedR !== null && realizedR >= .5
      ? 'trailing_stop_profit_strong'
      : 'trailing_stop_profit_small';
  }
  const prefix = category === 'manual_exit'
    ? 'manual'
    : category === 'strategy_exit'
      ? 'strategy'
      : 'other';
  return `${prefix}_${result}` as ExitOutcomeClass;
}

function holdingTimeClass(barsHeld: number | null): CausalTradeOutcome['holdingTimeClass'] {
  if (barsHeld === null) return 'unavailable';
  if (barsHeld <= 5) return 'fast';
  if (barsHeld <= 20) return 'normal';
  return 'slow';
}

function plannedRewardR(trade: RecordDocument): number | null {
  const entry = positiveOrNull(trade.entryPrice);
  const stop = firstPositive(trade.stopLoss, trade.initialStopLoss);
  const target = positiveOrNull(trade.takeProfit);
  if (entry === null || stop === null || target === null) return null;
  const risk = Math.abs(entry - stop);
  const reward = Math.abs(target - entry);
  return risk > Number.EPSILON && reward > 0 ? rounded(reward / risk) : null;
}

/**
 * Derive a mutually-exclusive outcome from a closed Trade row. The derivation
 * is read-time and therefore retroactive for historical rows; it never mutates
 * the immutable close reason or uses future candles as entry-time evidence.
 */
export function deriveCausalTradeOutcome(trade: RecordDocument): CausalTradeOutcome {
  const projection = brokerReasonProjection(trade.exitReasonEvidence);
  const exitReasonCategory = validatedCategory(trade.exitReasonCategory, projection, trade);
  const realizedR = finiteOrNull(trade.rMultiple);
  const maxFavorableR = finiteOrNull(trade.maxFavorableR);
  const maxAdverseR = finiteOrNull(trade.maxAdverseR);
  const givebackR = finiteOrNull(trade.peakToExitGivebackR);
  const result = netResultClass(trade, realizedR);
  const outcome = exitOutcomeClass(exitReasonCategory, result, realizedR);
  const barsRaw = finiteOrNull(trade.barsHeld);
  const barsHeld = barsRaw === null ? null : Math.max(0, Math.trunc(barsRaw));
  const positiveMfe = maxFavorableR !== null && maxFavorableR > 0 ? maxFavorableR : null;
  const captureRatio = positiveMfe !== null && realizedR !== null
    ? rounded(Math.max(0, Math.min(10, realizedR / positiveMfe)))
    : null;
  const givebackRatio = positiveMfe !== null && givebackR !== null
    ? rounded(Math.max(0, Math.min(10, givebackR / positiveMfe)))
    : null;
  const requestedReason = boundedText(trade.reason);
  const persistedExitReasonCategory = (
    CAUSAL_EXIT_REASON_CATEGORIES as readonly unknown[]
  ).includes(trade.exitReasonCategory)
    ? trade.exitReasonCategory as CausalExitReasonCategory
    : null;
  return {
    schemaVersion: CAUSAL_TRADE_OUTCOME_VERSION,
    derivation: 'retroactive_read_time_from_immutable_trade_record',
    provenance: {
      brokerReasonSource: projection ? 'mt5_immutable_exit_deal_history' : 'unavailable',
      brokerReasonSchemaVersion: projection ? 'mt5-public-exit-reason-v1' : null,
      reasonCodes: projection?.reasonCodes ?? [],
      lastReasonCode: projection?.lastReasonCode ?? null,
      requestedReason,
      requestedReasonSource: requestedReason ? 'internal_close_request' : 'unavailable',
      categoryEvidence: projection && exitReasonCategory !== 'other'
        ? 'broker_reason_and_stop_geometry_validated_at_close'
        : 'unavailable',
      persistedExitReasonCategory,
      categoryDerivation: projection && exitReasonCategory !== 'other'
        ? 'immutable_broker_deal_and_stop_geometry'
        : 'fail_closed'
    },
    exitReasonCategory,
    exitOutcomeClass: outcome,
    trailingCaptureClass: exitReasonCategory !== 'trailing_stop_loss'
      ? 'not_trailing'
      : result === 'profit'
        ? realizedR !== null && realizedR >= .5 ? 'strong_profit' : 'small_profit'
        : result,
    netResultClass: result,
    realizedR,
    maxFavorableR,
    maxAdverseR,
    givebackR,
    profitCaptureRatio: captureRatio,
    givebackRatio,
    barsHeld,
    holdingTimeClass: holdingTimeClass(barsHeld),
    entryPrice: positiveOrNull(trade.entryPrice),
    initialStopLoss: firstPositive(trade.stopLoss, trade.initialStopLoss),
    takeProfit: positiveOrNull(trade.takeProfit),
    exitPrice: positiveOrNull(trade.exitPrice),
    plannedRewardR: plannedRewardR(trade),
    openedAt: isoOrNull(trade.openedAt),
    closedAt: isoOrNull(trade.closedAt),
    counterfactualEntryTiming: {
      status: 'requires_ordered_post_close_candles',
      allowedUse: 'matured_research_label_only',
      requiredInputs: ['entryPrice', 'initialStopLoss', 'takeProfit', 'exitPrice', 'openedAt', 'closedAt']
    }
  };
}

export function causalTradeOutcomeProjection(trade: RecordDocument): Record<string, unknown> {
  const outcomeContract = deriveCausalTradeOutcome(trade);
  return {
    outcomeContract,
    exitOutcomeClass: outcomeContract.exitOutcomeClass,
    trailingCaptureClass: outcomeContract.trailingCaptureClass,
    exitReasonCategory: outcomeContract.exitReasonCategory,
    realizedR: outcomeContract.realizedR,
    maxFavorableR: outcomeContract.maxFavorableR,
    maxAdverseR: outcomeContract.maxAdverseR,
    givebackR: outcomeContract.givebackR,
    profitCaptureRatio: outcomeContract.profitCaptureRatio,
    givebackRatio: outcomeContract.givebackRatio,
    holdingTimeClass: outcomeContract.holdingTimeClass,
    barsHeld: outcomeContract.barsHeld
  };
}
