import { parseBrokerMinimumDistanceLineage } from '../execution/broker-minimum-distance-lineage';
import { deriveCausalTradeOutcome } from '../reports/trade-outcome-contract';
import { buildMarketStructureGeometryV2 } from './market-structure-geometry-v2';

type RecordDocument = Record<string, any>;

export const CANARY_ENTRY_TIMING_REPLAY_VERSION = 'canary-entry-timing-replay-v1' as const;

const MINUTE_MS = 60_000;
const MAX_VARIANT_HORIZON_BARS = 30;
const POST_STOP_BARS = 15;
const TRIGGER_SEARCH_BARS = 10;
const SWEEP_LOOKBACK_BARS = 20;

type Direction = 'buy' | 'sell';
type VariantId =
  | 'immediate'
  | 'wait_one_closed_bar'
  | 'adverse_sweep_reclaim_then_next_open'
  | 'directional_confirmation_then_next_open';

type ReplayCandle = {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
};

type VariantResult = {
  id: VariantId;
  triggered: boolean;
  filled: boolean;
  status: 'evaluated' | 'no_trigger' | 'ambiguous' | 'insufficient_path' | 'excluded';
  outcome: 'take_profit' | 'stop_loss' | 'horizon' | 'ambiguous' | 'no_trigger' | 'excluded';
  triggerAt: string | null;
  fillAt: string | null;
  entryPrice: number | null;
  stopLoss: number | null;
  takeProfit: number | null;
  rMultipleGross: number | null;
  rMultipleNet: number | null;
  costR: number | null;
  costStatus: 'known_bounded_entry_factor' | 'unavailable';
  barsEvaluated: number;
  pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1';
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const positive = (value: unknown): number | null => {
  const number = finite(value);
  return number !== null && number > 0 ? number : null;
};

const instant = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

const iso = (milliseconds: number): string => new Date(milliseconds).toISOString();
const rounded = (value: number, digits = 6): number => Number(value.toFixed(digits));
const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as RecordDocument : {};

const nextMinuteAtOrAfter = (milliseconds: number): number =>
  Math.ceil(milliseconds / MINUTE_MS) * MINUTE_MS;

function validCandle(value: unknown): ReplayCandle | null {
  const candle = record(value);
  const timestamp = instant(candle.timestamp);
  const eventTime = instant(candle.eventTime);
  const availableTime = instant(candle.availableTime);
  const open = positive(candle.open);
  const high = positive(candle.high);
  const low = positive(candle.low);
  const close = positive(candle.close);
  const spread = finite(candle.spread);
  if (
    !Number.isFinite(timestamp)
    || eventTime !== timestamp
    || availableTime < timestamp + MINUTE_MS
    || availableTime > timestamp + MINUTE_MS + 1_000
    || candle.isClosed !== true
    || candle.schemaVersion !== 'market-observation-v2'
    || candle.source !== 'MT5'
    || open === null || high === null || low === null || close === null
    || high < Math.max(open, close)
    || low > Math.min(open, close)
    || high < low
    || spread === null || spread < 0
  ) return null;
  return { timestamp, open, high, low, close };
}

function normalizedCandles(values: unknown[]): ReplayCandle[] {
  const parsed = values.map(validCandle).filter((item): item is ReplayCandle => item !== null);
  parsed.sort((left, right) => left.timestamp - right.timestamp);
  const unique: ReplayCandle[] = [];
  for (const candle of parsed) {
    if (unique.at(-1)?.timestamp === candle.timestamp) return [];
    unique.push(candle);
  }
  return unique;
}

function exactContiguousBars(
  candles: ReplayCandle[],
  startAt: number,
  bars: number
): ReplayCandle[] | null {
  const byTimestamp = new Map(candles.map((candle) => [candle.timestamp, candle]));
  const output: ReplayCandle[] = [];
  for (let index = 0; index < bars; index += 1) {
    const candle = byTimestamp.get(startAt + index * MINUTE_MS);
    if (!candle) return null;
    output.push(candle);
  }
  return output;
}

function geometryValid(direction: Direction, entry: number, stop: number, target: number): boolean {
  return direction === 'buy'
    ? stop < entry && entry < target
    : target < entry && entry < stop;
}

function fixedCostR(trade: RecordDocument): {
  costR: number | null;
  status: 'known_bounded_entry_factor' | 'unavailable';
} {
  const audit = record(trade.auditLineage);
  const factorSnapshot = record(audit.factorSnapshot);
  const factors = record(factorSnapshot.factors);
  const value = finite(factors.liquidityCostR);
  return value !== null && value >= 0 && value <= 10
    ? { costR: value, status: 'known_bounded_entry_factor' }
    : { costR: null, status: 'unavailable' };
}

export function brokerMinimumDistancePrice(trade: RecordDocument): number | null {
  const audit = record(trade.auditLineage);
  const lineage = parseBrokerMinimumDistanceLineage(
    audit.brokerMinimumDistanceLineage,
    { notAfter: trade.openedAt }
  );
  return lineage?.brokerMinimumDistancePrice ?? null;
}

function excludedVariant(id: VariantId, cost: ReturnType<typeof fixedCostR>): VariantResult {
  return {
    id, triggered: false, filled: false, status: 'excluded', outcome: 'excluded',
    triggerAt: null, fillAt: null, entryPrice: null, stopLoss: null, takeProfit: null,
    rMultipleGross: null, rMultipleNet: null, costR: cost.costR, costStatus: cost.status,
    barsEvaluated: 0,
    pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1'
  };
}

function unfilledVariant(
  id: VariantId,
  status: Extract<VariantResult['status'], 'no_trigger' | 'insufficient_path'>,
  cost: ReturnType<typeof fixedCostR>,
  triggerAt: number | null = null
): VariantResult {
  return {
    ...excludedVariant(id, cost),
    triggered: triggerAt !== null,
    status,
    outcome: status === 'no_trigger' ? 'no_trigger' : 'excluded',
    triggerAt: triggerAt === null ? null : iso(triggerAt)
  };
}

function evaluateAtNextOpen(input: {
  id: VariantId;
  triggerAt: number;
  fillCandle: ReplayCandle;
  path: ReplayCandle[] | null;
  direction: Direction;
  riskDistance: number;
  rewardDistance: number;
  cost: ReturnType<typeof fixedCostR>;
}): VariantResult {
  const base = excludedVariant(input.id, input.cost);
  if (!input.path || input.path.length !== MAX_VARIANT_HORIZON_BARS) {
    return {
      ...base, triggered: true, filled: true, status: 'insufficient_path', outcome: 'excluded',
      triggerAt: iso(input.triggerAt), fillAt: iso(input.fillCandle.timestamp),
      entryPrice: input.fillCandle.open,
      stopLoss: input.direction === 'buy'
        ? input.fillCandle.open - input.riskDistance
        : input.fillCandle.open + input.riskDistance,
      takeProfit: input.direction === 'buy'
        ? input.fillCandle.open + input.rewardDistance
        : input.fillCandle.open - input.rewardDistance
    };
  }
  const entry = input.fillCandle.open;
  const stop = input.direction === 'buy' ? entry - input.riskDistance : entry + input.riskDistance;
  const target = input.direction === 'buy' ? entry + input.rewardDistance : entry - input.rewardDistance;
  for (let index = 0; index < input.path.length; index += 1) {
    const candle = input.path[index]!;
    const stopHit = input.direction === 'buy' ? candle.low <= stop : candle.high >= stop;
    const targetHit = input.direction === 'buy' ? candle.high >= target : candle.low <= target;
    if (stopHit && targetHit) {
      return {
        ...base, triggered: true, filled: true, status: 'ambiguous', outcome: 'ambiguous',
        triggerAt: iso(input.triggerAt), fillAt: iso(input.fillCandle.timestamp),
        entryPrice: rounded(entry), stopLoss: rounded(stop), takeProfit: rounded(target),
        barsEvaluated: index + 1
      };
    }
    if (stopHit || targetHit) {
      const grossR = stopHit ? -1 : input.rewardDistance / input.riskDistance;
      return {
        ...base, triggered: true, filled: true, status: 'evaluated',
        outcome: stopHit ? 'stop_loss' : 'take_profit',
        triggerAt: iso(input.triggerAt), fillAt: iso(input.fillCandle.timestamp),
        entryPrice: rounded(entry), stopLoss: rounded(stop), takeProfit: rounded(target),
        rMultipleGross: rounded(grossR),
        rMultipleNet: input.cost.costR === null ? null : rounded(grossR - input.cost.costR),
        barsEvaluated: index + 1
      };
    }
  }
  const terminal = input.path.at(-1)!;
  const grossR = input.direction === 'buy'
    ? (terminal.close - entry) / input.riskDistance
    : (entry - terminal.close) / input.riskDistance;
  return {
    ...base, triggered: true, filled: true, status: 'evaluated', outcome: 'horizon',
    triggerAt: iso(input.triggerAt), fillAt: iso(input.fillCandle.timestamp),
    entryPrice: rounded(entry), stopLoss: rounded(stop), takeProfit: rounded(target),
    rMultipleGross: rounded(grossR),
    rMultipleNet: input.cost.costR === null ? null : rounded(grossR - input.cost.costR),
    barsEvaluated: input.path.length
  };
}

function delayedVariant(input: {
  id: Exclude<VariantId, 'immediate'>;
  trigger: ReplayCandle | null;
  candles: ReplayCandle[];
  direction: Direction;
  riskDistance: number;
  rewardDistance: number;
  cost: ReturnType<typeof fixedCostR>;
}): VariantResult {
  if (!input.trigger) return unfilledVariant(input.id, 'no_trigger', input.cost);
  const fillAt = input.trigger.timestamp + MINUTE_MS;
  const fillCandle = input.candles.find((candle) => candle.timestamp === fillAt);
  if (!fillCandle) return unfilledVariant(input.id, 'insufficient_path', input.cost, input.trigger.timestamp);
  return evaluateAtNextOpen({
    id: input.id,
    triggerAt: input.trigger.timestamp,
    fillCandle,
    path: exactContiguousBars(input.candles, fillAt, MAX_VARIANT_HORIZON_BARS),
    direction: input.direction,
    riskDistance: input.riskDistance,
    rewardDistance: input.rewardDistance,
    cost: input.cost
  });
}

function sweepTrigger(
  candles: ReplayCandle[],
  firstPostEntryAt: number,
  direction: Direction
): ReplayCandle | null {
  const byTimestamp = new Map(candles.map((candle) => [candle.timestamp, candle]));
  for (let offset = 0; offset < TRIGGER_SEARCH_BARS; offset += 1) {
    const timestamp = firstPostEntryAt + offset * MINUTE_MS;
    const candidate = byTimestamp.get(timestamp);
    if (!candidate) return null;
    const history = exactContiguousBars(candles, timestamp - SWEEP_LOOKBACK_BARS * MINUTE_MS, SWEEP_LOOKBACK_BARS);
    if (!history) return null;
    const priorLow = Math.min(...history.map((candle) => candle.low));
    const priorHigh = Math.max(...history.map((candle) => candle.high));
    const tolerance = Math.max(Number.EPSILON * 16, candidate.open * 1e-9);
    const triggered = direction === 'buy'
      ? candidate.low < priorLow - tolerance && candidate.close > priorLow + tolerance
      : candidate.high > priorHigh + tolerance && candidate.close < priorHigh - tolerance;
    if (triggered) return candidate;
  }
  return null;
}

function confirmationTrigger(
  candles: ReplayCandle[],
  firstPostEntryAt: number,
  direction: Direction,
  riskDistance: number
): ReplayCandle | null {
  const byTimestamp = new Map(candles.map((candle) => [candle.timestamp, candle]));
  for (let offset = 0; offset < TRIGGER_SEARCH_BARS; offset += 1) {
    const candidate = byTimestamp.get(firstPostEntryAt + offset * MINUTE_MS);
    if (!candidate) return null;
    const range = candidate.high - candidate.low;
    const closeLocation = range > 0 ? (candidate.close - candidate.low) / range : .5;
    const directionalBody = direction === 'buy'
      ? candidate.close - candidate.open
      : candidate.open - candidate.close;
    if (
      directionalBody >= .1 * riskDistance
      && (direction === 'buy' ? closeLocation >= .65 : closeLocation <= .35)
    ) return candidate;
  }
  return null;
}

function orderedPath(
  candles: ReplayCandle[],
  firstPostEntryAt: number,
  direction: Direction,
  entry: number,
  riskDistance: number
): Record<string, unknown> {
  const path = exactContiguousBars(candles, firstPostEntryAt, MAX_VARIANT_HORIZON_BARS);
  if (!path) return {
    status: 'excluded', firstEvent: 'none', adverseBeforeFavorable: null,
    firstAdverseAt: null, firstFavorableAt: null
  };
  const favorable = direction === 'buy' ? entry + .5 * riskDistance : entry - .5 * riskDistance;
  const adverse = direction === 'buy' ? entry - riskDistance : entry + riskDistance;
  for (const candle of path) {
    const favorableHit = direction === 'buy' ? candle.high >= favorable : candle.low <= favorable;
    const adverseHit = direction === 'buy' ? candle.low <= adverse : candle.high >= adverse;
    if (favorableHit && adverseHit) {
      return {
        status: 'ambiguous', firstEvent: 'ambiguous', adverseBeforeFavorable: null,
        firstAdverseAt: iso(candle.timestamp), firstFavorableAt: iso(candle.timestamp)
      };
    }
    if (adverseHit || favorableHit) {
      return {
        status: 'evaluated',
        firstEvent: adverseHit ? 'initial_stop' : 'half_r',
        adverseBeforeFavorable: adverseHit,
        firstAdverseAt: adverseHit ? iso(candle.timestamp) : null,
        firstFavorableAt: favorableHit ? iso(candle.timestamp) : null
      };
    }
  }
  return {
    status: 'not_reached', firstEvent: 'none', adverseBeforeFavorable: null,
    firstAdverseAt: null, firstFavorableAt: null
  };
}

function postStopContinuation(input: {
  outcomeClass: string;
  candles: ReplayCandle[];
  closedAt: number;
  direction: Direction;
  entry: number;
  target: number;
  riskDistance: number;
}): Record<string, unknown> {
  if (input.outcomeClass !== 'initial_stop_loss') {
    return {
      eligible: false, status: 'not_initial_stop', reclaimedEntry: false,
      reachedHalfR: false, reachedOneR: false, reachedOriginalTp: false
    };
  }
  const firstAfterExit = nextMinuteAtOrAfter(input.closedAt);
  const path = exactContiguousBars(input.candles, firstAfterExit, POST_STOP_BARS);
  if (!path) {
    return {
      eligible: true, status: 'insufficient_post_stop_window', reclaimedEntry: false,
      reachedHalfR: false, reachedOneR: false, reachedOriginalTp: false
    };
  }
  const reached = (level: number): boolean => input.direction === 'buy'
    ? path.some((candle) => candle.high >= level)
    : path.some((candle) => candle.low <= level);
  const halfR = input.direction === 'buy'
    ? input.entry + .5 * input.riskDistance
    : input.entry - .5 * input.riskDistance;
  const oneR = input.direction === 'buy'
    ? input.entry + input.riskDistance
    : input.entry - input.riskDistance;
  return {
    eligible: true,
    status: 'evaluated',
    windowStartsAt: iso(firstAfterExit),
    barsEvaluated: path.length,
    reclaimedEntry: reached(input.entry),
    reachedHalfR: reached(halfR),
    reachedOneR: reached(oneR),
    reachedOriginalTp: reached(input.target)
  };
}

/**
 * Research-only replay. It never mutates an order, changes a gate, or claims
 * participant intent. Every delayed fill occurs at the next M1 open after a
 * fully closed trigger bar. Missing clocks, gaps, costs, or same-bar ordering
 * remain explicit rather than being guessed.
 */
export function buildEntryTimingReplay(tradeValue: unknown, candleValues: unknown[]): Record<string, unknown> {
  const trade = record(tradeValue);
  const experienceId = typeof trade.experienceId === 'string' ? trade.experienceId.slice(0, 200) : '';
  const signalId = typeof trade.signalId === 'string' ? trade.signalId.slice(0, 200) : null;
  const symbol = typeof trade.symbol === 'string' ? trade.symbol.toUpperCase() : '';
  const trainingSymbol = typeof trade.trainingSymbol === 'string' ? trade.trainingSymbol.toUpperCase() : '';
  const direction: Direction | null = trade.direction === 'buy' || trade.direction === 'sell' ? trade.direction : null;
  const entry = positive(trade.entryPrice);
  const stop = positive(trade.stopLoss ?? trade.initialStopLoss);
  const target = positive(trade.takeProfit);
  const openedAt = instant(trade.openedAt);
  const closedAt = instant(trade.closedAt);
  const candles = normalizedCandles(candleValues);
  const cost = fixedCostR(trade);
  const marketStructureGeometryV2 = buildMarketStructureGeometryV2({
    experienceId,
    symbol,
    trainingSymbol,
    direction,
    decisionAt: trade.openedAt,
    entryPrice: trade.entryPrice,
    currentStopLoss: trade.stopLoss ?? trade.initialStopLoss,
    currentTakeProfit: trade.takeProfit,
    transactionCostR: cost.costR,
    brokerMinimumDistancePrice: brokerMinimumDistancePrice(trade),
    candles: candleValues
  });
  const outcome = deriveCausalTradeOutcome(trade);
  const exclusions: string[] = [];
  if (!experienceId || !signalId) exclusions.push('IDENTITY_INVALID');
  if (!symbol || trainingSymbol !== symbol) exclusions.push('SYMBOL_SCOPE_INVALID');
  if (!direction || entry === null || stop === null || target === null
    || !direction || !geometryValid(direction, entry, stop, target)) exclusions.push('TRADE_GEOMETRY_INVALID');
  if (!Number.isFinite(openedAt) || !Number.isFinite(closedAt) || closedAt < openedAt) exclusions.push('TRADE_CLOCK_INVALID');
  if (!candles.length) exclusions.push('STRICT_PIT_CANDLES_UNAVAILABLE');
  const ids: VariantId[] = [
    'immediate', 'wait_one_closed_bar',
    'adverse_sweep_reclaim_then_next_open', 'directional_confirmation_then_next_open'
  ];
  if (exclusions.length || !direction || entry === null || stop === null || target === null) {
    return {
      contractVersion: CANARY_ENTRY_TIMING_REPLAY_VERSION,
      experienceId, signalId, symbol, trainingSymbol, direction,
      openedAt: Number.isFinite(openedAt) ? iso(openedAt) : null,
      maturity: 'mature', exclusionReasons: [...new Set(exclusions)],
      costR: cost.costR, costStatus: cost.status,
      entryPrice: entry,
      initialStopLoss: stop,
      takeProfit: target,
      riskDistance: entry !== null && stop !== null ? rounded(Math.abs(entry - stop)) : null,
      plannedRewardR: entry !== null && stop !== null && target !== null && Math.abs(entry - stop) > 0
        ? rounded(Math.abs(target - entry) / Math.abs(entry - stop))
        : null,
      transactionCostR: cost.costR,
      orderedPath: { status: 'excluded', firstEvent: 'none', adverseBeforeFavorable: null },
      postStopContinuation: {
        eligible: false, status: 'excluded', reclaimedEntry: false,
        reachedHalfR: false, reachedOneR: false, reachedOriginalTp: false
      },
      variants: ids.map((id) => excludedVariant(id, cost)),
      marketStructureGeometryV2,
      researchOnly: true, executionAuthority: false, promotionEligible: false
    };
  }
  const riskDistance = Math.abs(entry - stop);
  const rewardDistance = Math.abs(target - entry);
  const firstPostEntryAt = nextMinuteAtOrAfter(openedAt);
  const byTimestamp = new Map(candles.map((candle) => [candle.timestamp, candle]));
  // The actual fill minute is partial unless the broker fill is exactly at its
  // open. We refuse to use pre-fill high/low values as an immediate path.
  const immediateFill = openedAt % MINUTE_MS === 0 ? byTimestamp.get(openedAt) ?? null : null;
  const immediate = immediateFill
    ? evaluateAtNextOpen({
      id: 'immediate', triggerAt: openedAt, fillCandle: { ...immediateFill, open: entry },
      path: exactContiguousBars(candles, openedAt, MAX_VARIANT_HORIZON_BARS),
      direction, riskDistance, rewardDistance, cost
    })
    : {
      ...excludedVariant('immediate', cost),
      triggered: true,
      filled: true,
      status: 'insufficient_path' as const,
      outcome: 'excluded' as const,
      triggerAt: iso(openedAt),
      fillAt: iso(openedAt),
      entryPrice: rounded(entry),
      stopLoss: rounded(stop),
      takeProfit: rounded(target)
    };
  const firstClosed = byTimestamp.get(firstPostEntryAt) ?? null;
  const wait = delayedVariant({
    id: 'wait_one_closed_bar', trigger: firstClosed, candles, direction,
    riskDistance, rewardDistance, cost
  });
  const sweep = delayedVariant({
    id: 'adverse_sweep_reclaim_then_next_open',
    trigger: sweepTrigger(candles, firstPostEntryAt, direction),
    candles, direction, riskDistance, rewardDistance, cost
  });
  const confirmation = delayedVariant({
    id: 'directional_confirmation_then_next_open',
    trigger: confirmationTrigger(candles, firstPostEntryAt, direction, riskDistance),
    candles, direction, riskDistance, rewardDistance, cost
  });
  return {
    contractVersion: CANARY_ENTRY_TIMING_REPLAY_VERSION,
    experienceId, signalId, symbol, trainingSymbol, direction,
    openedAt: iso(openedAt), closedAt: iso(closedAt), maturity: 'mature',
    exclusionReasons: [],
    entryPrice: rounded(entry),
    initialStopLoss: rounded(stop),
    takeProfit: rounded(target),
    riskDistance: rounded(riskDistance),
    plannedRewardR: rounded(rewardDistance / riskDistance),
    transactionCostR: cost.costR,
    costR: cost.costR,
    costStatus: cost.status,
    orderedPath: orderedPath(candles, firstPostEntryAt, direction, entry, riskDistance),
    postStopContinuation: postStopContinuation({
      outcomeClass: outcome.exitOutcomeClass,
      candles, closedAt, direction, entry, target, riskDistance
    }),
    variants: [immediate, wait, sweep, confirmation],
    marketStructureGeometryV2,
    triggerSemantics: {
      waitOneBar: 'first_fully_closed_post_entry_m1_then_next_open',
      sweepReclaim: 'observable_prior_20_bar_extreme_sweep_and_closed_reclaim_then_next_open',
      directionalConfirmation: 'closed_directional_body_at_least_point_one_r_and_close_location_then_next_open',
      participantIntentClaim: false
    },
    researchOnly: true, executionAuthority: false, promotionEligible: false
  };
}
