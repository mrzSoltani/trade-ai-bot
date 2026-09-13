export const TRADE_CHANNEL_CONTRACT_VERSION = 'mt5-trade-channel-v1' as const;

export type TradeChannelSource = 'demo' | 'live';
export type TradeChannelDirection = 'buy' | 'sell';
export type TradeChartTimeframe = 'M1' | 'M5' | 'M15' | 'H1';

/**
 * Public exit wording is deliberately smaller than the internal strategy
 * reason vocabulary.  A category is emitted only from broker/history evidence
 * described by `normalizeTradeChannelExitReason`; raw worker reason strings
 * must never be copied into a public Telegram caption.
 */
export const TRADE_CHANNEL_EXIT_REASONS = [
  'full_take_profit',
  'initial_stop_loss',
  'trailing_stop_loss',
  'manual_exit',
  'strategy_exit',
  'breakeven',
  'other'
] as const;

export type TradeChannelExitReason = typeof TRADE_CHANNEL_EXIT_REASONS[number];

export type TradeChannelExitReasonInput = {
  mt5Outcome: unknown;
  requestedReason: unknown;
  direction: unknown;
  entryPrice: unknown;
  exitPrice: unknown;
  initialStopLoss: unknown;
  finalStopLoss: unknown;
  realizedPnl: unknown;
};

// DEAL_REASON_CLIENT/MOBILE/WEB are the only terminal-origin reasons that can
// support a human/manual public label. DEAL_REASON_EXPERT alone is not enough:
// a bounded internal request reason must also prove which managed exit asked
// MT5 to close the position.
const MT5_MANUAL_EXIT_REASON_CODES = new Set([0, 1, 2]);
const MT5_EXPERT_EXIT_REASON_CODE = 3;
const MT5_STOP_LOSS_REASON_CODE = 4;
const MT5_TAKE_PROFIT_REASON_CODE = 5;
const MAX_KNOWN_MT5_DEAL_REASON_CODE = 10;

const MANAGED_STRATEGY_EXIT_REASONS = new Set([
  'protect_profit_exit',
  'momentum_giveback_exit',
  'unified_candidate_adaptive_profit_protection_exit',
  'unified_learning_canary_adaptive_profit_protection_exit',
  'fast_scalp_adaptive_profit_protection_exit',
  'unified_candidate_max_hold_exit',
  'unified_learning_canary_max_hold_exit',
  'fast_scalp_max_hold_exit',
  'rl_demo_max_hold_exit',
  'rl_demo_reduce_min_lot_to_flat',
  'rl_demo_policy_flat',
  'rl_demo_policy_reversal'
]);

export function isManagedStrategyExitReason(value: unknown): boolean {
  return typeof value === 'string'
    && MANAGED_STRATEGY_EXIT_REASONS.has(value.trim());
}

export type TradeChannelGeometry = {
  direction: TradeChannelDirection;
  entryPrice: number;
  initialStopLoss: number;
  takeProfit: number;
};

export type TradeChannelDelivery = {
  channelId: string;
  messageId: number;
  threadId: number | null;
};

export type TradeChannelSignalDisclosure =
  | {
      signalTiming: 'real_time_condition_confirmed';
      planType: 'runtime_same_cycle_decision';
      durablePlanCreatedAt: null;
    }
  | {
      signalTiming: 'durable_pre_entry_plan';
      planType: 'durable_conditional_pre_entry_plan';
      durablePlanCreatedAt: string;
    };

export type ClosedAtProvenance =
  | 'mt5_exit_deal_time_msc'
  | 'mt5_exit_deal_time'
  | 'api_receipt_after_verified_history_clock_missing';

export type BrokerPositionClosedAt =
  | {
      status: 'available';
      closedAt: Date;
      provenance: Extract<ClosedAtProvenance, 'mt5_exit_deal_time_msc' | 'mt5_exit_deal_time'>;
    }
  | {
      status: 'missing' | 'invalid';
      closedAt: null;
      provenance: null;
    };

const timeframeMinutes: Record<TradeChartTimeframe, number> = {
  M1: 1,
  M5: 5,
  M15: 15,
  H1: 60
};

export function parseTradeChannelSources(value: unknown): TradeChannelSource[] {
  if (typeof value !== 'string') return ['demo'];
  const sources = [...new Set(value
    .split(',')
    .map((item) => item.trim().toLowerCase())
    .filter((item): item is TradeChannelSource => item === 'demo' || item === 'live'))];
  return sources.length > 0 ? sources : ['demo'];
}

export function isTradeChannelSource(value: unknown): value is TradeChannelSource {
  return value === 'demo' || value === 'live';
}

export function isManagedTradeChannelStrategy(value: unknown): boolean {
  // Publication reports a broker-confirmed trade lifecycle; it does not grant
  // promotion/performance authority. The public renderer never exposes this
  // internal strategy identifier, so bounded Demo learning trades can be
  // reported without presenting their research lineage as a public claim.
  return value === 'standard'
    || value === 'fast_scalp'
    || value === 'rl_demo'
    || value === 'unified_candidate'
    || value === 'unified_learning_canary';
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function positive(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : null;
}

function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function brokerExitReasonEvidence(value: unknown): {
  reasonCodes: number[];
  lastReasonCode: number;
} | null {
  const mt5 = record(value);
  const rawCodes = mt5?.exit_reason_codes ?? mt5?.exitReasonCodes;
  const rawLast = mt5?.last_exit_reason_code ?? mt5?.lastExitReasonCode;
  const dealCount = mt5?.exit_deal_count ?? mt5?.exitDealCount;
  if (
    !mt5
    || !realizedPnlHistoryAvailable(mt5)
    || !Array.isArray(rawCodes)
    || rawCodes.length === 0
    || rawCodes.length > MAX_KNOWN_MT5_DEAL_REASON_CODE + 1
    || typeof rawLast !== 'number'
    || !Number.isSafeInteger(rawLast)
    || rawLast < 0
    || rawLast > MAX_KNOWN_MT5_DEAL_REASON_CODE
    || typeof dealCount !== 'number'
    || !Number.isSafeInteger(dealCount)
    || dealCount < 1
  ) return null;
  const reasonCodes = rawCodes.filter((code): code is number => (
    typeof code === 'number'
    && Number.isSafeInteger(code)
    && code >= 0
    && code <= MAX_KNOWN_MT5_DEAL_REASON_CODE
  ));
  if (
    reasonCodes.length !== rawCodes.length
    || new Set(reasonCodes).size !== reasonCodes.length
    || !reasonCodes.includes(rawLast)
  ) return null;
  return { reasonCodes: [...reasonCodes].sort((left, right) => left - right), lastReasonCode: rawLast };
}

function onlyReasonCode(codes: number[], expected: number): boolean {
  return codes.length === 1 && codes[0] === expected;
}

function priceTolerance(entryPrice: number, initialStopLoss: number): number {
  return Math.max(
    Number.EPSILON * 16,
    Math.abs(entryPrice) * 1e-7,
    Math.abs(entryPrice - initialStopLoss) * 1e-4
  );
}

/**
 * Classify an immutable MT5 stop exit without pretending that a stop order is
 * filled at its exact trigger price.  The exit deal may be worse than the
 * final broker stop because of a gap/slippage, while a small favourable price
 * improvement is also possible.  The immutable reason code proves that the
 * mechanism was SL; the original/final broker stops prove whether that SL was
 * unchanged or moved protectively.
 */
export function classifyImmutableStopLossGeometry(input: {
  direction: unknown;
  entryPrice: unknown;
  exitPrice: unknown;
  initialStopLoss: unknown;
  finalStopLoss: unknown;
}): 'initial_stop_loss' | 'trailing_stop_loss' | 'other' {
  const direction = input.direction === 'buy' || input.direction === 'sell'
    ? input.direction
    : null;
  const entryPrice = positive(input.entryPrice);
  const exitPrice = positive(input.exitPrice);
  const initialStopLoss = positive(input.initialStopLoss);
  const finalStopLoss = positive(input.finalStopLoss);
  if (!direction || !entryPrice || !exitPrice || !initialStopLoss || !finalStopLoss) {
    return 'other';
  }
  const riskDistance = Math.abs(entryPrice - initialStopLoss);
  if (riskDistance <= Number.EPSILON) return 'other';
  const tolerance = priceTolerance(entryPrice, initialStopLoss);
  const originalGeometryValid = direction === 'buy'
    ? initialStopLoss < entryPrice - tolerance
    : initialStopLoss > entryPrice + tolerance;
  if (!originalGeometryValid) return 'other';
  const movedProtectively = direction === 'buy'
    ? finalStopLoss > initialStopLoss + tolerance
    : finalStopLoss < initialStopLoss - tolerance;
  const unchanged = Math.abs(finalStopLoss - initialStopLoss) <= tolerance;
  // A stop that moved away from the position is contradictory, not trailing.
  if (!unchanged && !movedProtectively) return 'other';
  const favourableFillTolerance = Math.max(tolerance, riskDistance * .25);
  const adverseGapTolerance = Math.max(
    riskDistance * 3,
    Math.abs(entryPrice) * 5e-4
  );
  const fillGeometryValid = direction === 'buy'
    ? exitPrice <= finalStopLoss + favourableFillTolerance
      && exitPrice >= finalStopLoss - adverseGapTolerance
    : exitPrice >= finalStopLoss - favourableFillTolerance
      && exitPrice <= finalStopLoss + adverseGapTolerance;
  if (!fillGeometryValid) return 'other';
  return movedProtectively ? 'trailing_stop_loss' : 'initial_stop_loss';
}

export function isTradeChannelExitReason(value: unknown): value is TradeChannelExitReason {
  return typeof value === 'string'
    && (TRADE_CHANNEL_EXIT_REASONS as readonly string[]).includes(value);
}

/**
 * Normalize a public reason from immutable MT5 exit-deal history and the last
 * broker stop observed for the position. Unknown, incomplete or contradictory
 * evidence resolves to `other`; raw reason text is never guessed or surfaced.
 */
export function normalizeTradeChannelExitReason(
  input: TradeChannelExitReasonInput
): TradeChannelExitReason {
  const evidence = brokerExitReasonEvidence(input.mt5Outcome);
  if (!evidence) return 'other';
  const entryPrice = positive(input.entryPrice);
  const exitPrice = positive(input.exitPrice);
  const initialStopLoss = positive(input.initialStopLoss);
  const finalStopLoss = positive(input.finalStopLoss);
  const realizedPnl = finite(input.realizedPnl);
  const direction = input.direction === 'buy' || input.direction === 'sell'
    ? input.direction
    : null;
  const requestedReason = typeof input.requestedReason === 'string'
    ? input.requestedReason.trim()
    : '';

  if (onlyReasonCode(evidence.reasonCodes, MT5_TAKE_PROFIT_REASON_CODE)) {
    return 'full_take_profit';
  }

  if (onlyReasonCode(evidence.reasonCodes, MT5_STOP_LOSS_REASON_CODE)) {
    return classifyImmutableStopLossGeometry({
      direction,
      entryPrice,
      exitPrice,
      initialStopLoss,
      finalStopLoss
    });
  }

  // Break-even describes a directly observed flat result, not an inferred
  // stop type. Known TP/SL mechanisms above keep precedence.
  if (
    entryPrice
    && exitPrice
    && initialStopLoss
    && realizedPnl !== null
    && (
      evidence.reasonCodes.every((code) => MT5_MANUAL_EXIT_REASON_CODES.has(code))
      || onlyReasonCode(evidence.reasonCodes, MT5_EXPERT_EXIT_REASON_CODE)
    )
    && Math.abs(realizedPnl) <= 1e-9
    && Math.abs(exitPrice - entryPrice) <= priceTolerance(entryPrice, initialStopLoss)
  ) return 'breakeven';

  if (evidence.reasonCodes.every((code) => MT5_MANUAL_EXIT_REASON_CODES.has(code))) {
    return 'manual_exit';
  }

  if (
    onlyReasonCode(evidence.reasonCodes, MT5_EXPERT_EXIT_REASON_CODE)
    && isManagedStrategyExitReason(requestedReason)
  ) return 'strategy_exit';

  return 'other';
}

function validDate(value: unknown): Date | null {
  if (typeof value !== 'string' && !(value instanceof Date)) return null;
  const parsed = value instanceof Date ? value : new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed : null;
}

/**
 * Never infer a public pre-signal from the Signal row written in the same
 * execution cycle.  "Pre-planned" is disclosed only when an explicit durable
 * conditional plan proves that it existed before the decision which used it.
 * The current execution path does not create such a plan, so it truthfully
 * resolves to real-time condition confirmation.
 */
export function tradeChannelSignalDisclosure(value: unknown): TradeChannelSignalDisclosure {
  const plan = record(value);
  const planCreatedAt = validDate(plan?.planCreatedAt);
  const decisionAt = validDate(plan?.decisionAt);
  const activationConditions = Array.isArray(plan?.activationConditions)
    ? plan.activationConditions.filter((condition) => typeof condition === 'string' && condition.trim().length > 0)
    : [];
  if (
    plan?.durable === true
    && typeof plan.planId === 'string'
    && plan.planId.trim().length > 0
    && planCreatedAt
    && decisionAt
    && planCreatedAt.getTime() < decisionAt.getTime()
    && activationConditions.length > 0
  ) {
    return {
      signalTiming: 'durable_pre_entry_plan',
      planType: 'durable_conditional_pre_entry_plan',
      durablePlanCreatedAt: planCreatedAt.toISOString()
    };
  }
  return {
    signalTiming: 'real_time_condition_confirmed',
    planType: 'runtime_same_cycle_decision',
    durablePlanCreatedAt: null
  };
}

export function tradeChannelGeometry(
  directionValue: unknown,
  entryValue: unknown,
  stopValue: unknown,
  targetValue: unknown
): TradeChannelGeometry | null {
  const direction = directionValue === 'buy' || directionValue === 'sell'
    ? directionValue
    : null;
  const entryPrice = positive(entryValue);
  const initialStopLoss = positive(stopValue);
  const takeProfit = positive(targetValue);
  if (!direction || entryPrice === null || initialStopLoss === null || takeProfit === null) {
    return null;
  }
  const valid = direction === 'buy'
    ? initialStopLoss < entryPrice && entryPrice < takeProfit
    : takeProfit < entryPrice && entryPrice < initialStopLoss;
  return valid ? { direction, entryPrice, initialStopLoss, takeProfit } : null;
}

function epochDate(value: unknown, multiplier: number): Date | null {
  const epoch = positive(value);
  if (epoch === null) return null;
  const parsed = new Date(epoch * multiplier);
  return Number.isFinite(parsed.getTime()) ? parsed : null;
}

function integerEpochDate(value: unknown, multiplier: number): Date | null {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) return null;
  const parsed = new Date(value * multiplier);
  return Number.isFinite(parsed.getTime()) ? parsed : null;
}

/** Read the normalized UTC broker-open clock persisted in the MT5 snapshot. */
export function brokerPositionOpenedAt(orderValue: unknown): Date | null {
  const order = record(orderValue);
  const mt5Response = record(order?.mt5Response ?? order?.mt5_response);
  const snapshot = record(mt5Response?.position_snapshot ?? mt5Response?.positionSnapshot);
  if (!snapshot) return null;
  return epochDate(snapshot.time_msc, 1) ?? epochDate(snapshot.time, 1_000);
}

/**
 * Read the normalized UTC clock of the latest immutable MT5 exit deal.
 * A present-but-invalid clock is kept distinct from an absent clock so the
 * close recorder cannot silently replace malformed broker evidence with its
 * local receipt time.
 */
export function brokerPositionClosedAt(mt5Value: unknown): BrokerPositionClosedAt {
  const mt5 = record(mt5Value);
  if (!mt5) return { status: 'missing', closedAt: null, provenance: null };
  const rawMilliseconds = mt5.exit_time_msc ?? mt5.exitTimeMsc;
  const rawSeconds = mt5.exit_time ?? mt5.exitTime;
  const hasMilliseconds = rawMilliseconds !== undefined && rawMilliseconds !== null;
  const hasSeconds = rawSeconds !== undefined && rawSeconds !== null;
  const milliseconds = integerEpochDate(rawMilliseconds, 1);
  const seconds = integerEpochDate(rawSeconds, 1_000);
  if (milliseconds && seconds && Math.abs(milliseconds.getTime() - seconds.getTime()) >= 1_000) {
    return { status: 'invalid', closedAt: null, provenance: null };
  }
  if (milliseconds) {
    return {
      status: 'available',
      closedAt: milliseconds,
      provenance: 'mt5_exit_deal_time_msc'
    };
  }
  if (seconds) {
    return {
      status: 'available',
      closedAt: seconds,
      provenance: 'mt5_exit_deal_time'
    };
  }
  return hasMilliseconds || hasSeconds
    ? { status: 'invalid', closedAt: null, provenance: null }
    : { status: 'missing', closedAt: null, provenance: null };
}

export function isClosedAtProvenance(value: unknown): value is ClosedAtProvenance {
  return value === 'mt5_exit_deal_time_msc'
    || value === 'mt5_exit_deal_time'
    || value === 'api_receipt_after_verified_history_clock_missing';
}

/**
 * A direct close must explicitly confirm that MT5 deal history was readable.
 * Broker-exit reconciliation is equivalent evidence only when at least one
 * immutable exit deal was observed. An explicit false always wins.
 */
export function realizedPnlHistoryAvailable(mt5Value: unknown): boolean {
  const mt5 = record(mt5Value);
  if (!mt5) return false;
  const explicit = mt5.realized_pnl_history_available
    ?? mt5.realizedPnlHistoryAvailable;
  if (explicit === false) return false;
  if (explicit === true) return true;
  const exitDealCount = positive(mt5.exit_deal_count ?? mt5.exitDealCount);
  return mt5.reconciled === true
    && exitDealCount !== null
    && Number.isInteger(exitDealCount);
}

export function normalizeTradeChannelDelivery(
  channelValue: unknown,
  messageValue: unknown,
  threadValue?: unknown
): TradeChannelDelivery | null {
  const channelId = typeof channelValue === 'string' ? channelValue.trim() : '';
  if (
    channelId.length === 0
    || channelId.length > 128
    || typeof messageValue !== 'number'
    || !Number.isInteger(messageValue)
    || messageValue < 1
  ) return null;
  if (threadValue === undefined || threadValue === null) {
    return { channelId, messageId: messageValue, threadId: null };
  }
  if (typeof threadValue !== 'number' || !Number.isInteger(threadValue) || threadValue < 1) {
    return null;
  }
  return { channelId, messageId: messageValue, threadId: threadValue };
}

export function chooseTradeChartTimeframe(
  openedAt: Date,
  eventAt: Date,
  maximumBodyBars = 200
): TradeChartTimeframe {
  const durationMinutes = Math.max(0, (eventAt.getTime() - openedAt.getTime()) / 60_000);
  const maximum = Math.max(30, Math.min(220, Math.trunc(maximumBodyBars)));
  for (const timeframe of ['M1', 'M5', 'M15', 'H1'] as const) {
    if (durationMinutes / timeframeMinutes[timeframe] <= maximum) return timeframe;
  }
  return 'H1';
}

export function tradeChartWindow(
  openedAt: Date,
  eventAt: Date,
  timeframe: TradeChartTimeframe,
  preEntryBars = 16
): { start: Date; end: Date; timeframeMinutes: number } {
  const minutes = timeframeMinutes[timeframe];
  const before = Math.max(8, Math.min(40, Math.trunc(preEntryBars))) * minutes * 60_000;
  const start = new Date(openedAt.getTime() - before);
  const end = new Date(Math.max(openedAt.getTime(), eventAt.getTime()) + minutes * 60_000);
  return { start, end, timeframeMinutes: minutes };
}

export function safeTradeChannelEventId(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim();
  return normalized.length > 0
    && normalized.length <= 200
    && /^[a-zA-Z0-9._:-]+$/.test(normalized)
    ? normalized
    : null;
}
