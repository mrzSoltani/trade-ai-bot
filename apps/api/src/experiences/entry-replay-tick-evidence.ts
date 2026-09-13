import { createHash } from 'node:crypto';

type RecordDocument = Record<string, any>;

export const ENTRY_REPLAY_FILL_COST_CONTRACT =
  'entry-replay-fill-specific-cost-v1' as const;
export const ENTRY_REPLAY_FILL_COST_MODEL =
  'quote-spread-plus-max-quarter-spread-or-three-percent-risk-v1' as const;
export const ENTRY_REPLAY_HYBRID_CONTROL_PATH_CONTRACT =
  'entry-replay-hybrid-control-path-v1' as const;
export const ENTRY_REPLAY_TICK_QUERY_CONTRACT =
  'bounded-indexed-replay-tick-ranges-v1' as const;

const MINUTE_MS = 60_000;
const CONTROL_HORIZON_MS = 30 * MINUTE_MS;
const MAX_QUOTE_STALENESS_MS = 2_000;
const MAX_PATH_EDGE_STALENESS_MS = 2_000;
const MAX_PATH_GAP_MS = 5_000;

type Direction = 'buy' | 'sell';
type RequirementKind = 'fill_quote' | 'opening_partial_path' | 'terminal_partial_path';

export type EntryReplayTickRequirement = {
  replayKey: string;
  requestKey: string;
  kind: RequirementKind;
  variantId: string | null;
  symbol: string;
  brokerSymbol: string;
  startAt: number;
  endAt: number;
};

export type EntryReplayTickRequirementSet = {
  replayKey: string;
  symbol: string;
  brokerSymbol: string | null;
  requirements: EntryReplayTickRequirement[];
  blockers: string[];
};

export function boundedEntryReplayTickBatches<
  T extends { startAt: number; endAt: number }
>(
  values: readonly T[],
  maximumRanges: number,
  maximumSummedWindowMs: number
): T[][] {
  const ordered = [...values].sort((left, right) =>
    left.startAt - right.startAt || left.endAt - right.endAt
  );
  const batches: T[][] = [];
  let pending: T[] = [];
  let summedWindowMs = 0;
  for (const value of ordered) {
    const intervalMs = Math.max(1, value.endAt - value.startAt + 1);
    if (pending.length && (
      pending.length >= maximumRanges
      || summedWindowMs + intervalMs > maximumSummedWindowMs
    )) {
      batches.push(pending);
      pending = [];
      summedWindowMs = 0;
    }
    pending.push(value);
    summedWindowMs += intervalMs;
  }
  if (pending.length) batches.push(pending);
  return batches;
}

export function sortedTickRangeSlice<T extends { eventTime?: unknown }>(
  values: readonly T[],
  startAt: number,
  endAt: number
): T[] {
  const clocks = values.map((value) => timestamp(value.eventTime));
  let low = 0;
  let high = clocks.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (clocks[middle]! < startAt) low = middle + 1;
    else high = middle;
  }
  const output: T[] = [];
  for (let index = low; index < values.length; index += 1) {
    const at = clocks[index]!;
    if (!Number.isFinite(at) || at > endAt) break;
    output.push(values[index]!);
  }
  return output;
}

type ReplayTick = {
  tickKey: string;
  symbol: string;
  brokerSymbol: string;
  eventAt: number;
  availableAt: number;
  processingAt: number;
  bid: number;
  ask: number;
  spreadPrice: number;
  captureMode: 'history' | 'live_snapshot';
  brokerMetadataVersion: string;
};

type ReplayCandle = {
  timestamp: number;
  availableAt: number;
  processingAt: number | null;
  open: number;
  high: number;
  low: number;
  close: number;
};

const record = (value: unknown): RecordDocument =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as RecordDocument
    : {};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const positive = (value: unknown): number | null => {
  const number = finite(value);
  return number !== null && number > 0 ? number : null;
};

const timestamp = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : Date.parse(String(value ?? ''));
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

const iso = (milliseconds: number): string => new Date(milliseconds).toISOString();
const rounded = (value: number, digits = 8): number => Number(value.toFixed(digits));
const unique = (values: string[]): string[] => [...new Set(values)];
const sha256 = (value: unknown): string => createHash('sha256')
  .update(JSON.stringify(value))
  .digest('hex');

function replayKey(replay: RecordDocument): string {
  const experienceId = typeof replay.experienceId === 'string' ? replay.experienceId.trim() : '';
  const signalId = typeof replay.signalId === 'string' ? replay.signalId.trim() : '';
  return (experienceId || signalId).slice(0, 200);
}

function exactScope(replay: RecordDocument, trade: RecordDocument): {
  symbol: string;
  brokerSymbol: string | null;
  blockers: string[];
} {
  const symbol = typeof replay.symbol === 'string' ? replay.symbol.trim().toUpperCase() : '';
  const trainingSymbol = typeof replay.trainingSymbol === 'string'
    ? replay.trainingSymbol.trim().toUpperCase()
    : '';
  const tradeSymbol = typeof trade.symbol === 'string' ? trade.symbol.trim().toUpperCase() : '';
  const topLevelBroker = typeof trade.brokerSymbol === 'string'
    ? trade.brokerSymbol.trim()
    : '';
  const lineageBrokerValue = record(record(trade.auditLineage).brokerMinimumDistanceLineage).brokerSymbol;
  const lineageBroker = typeof lineageBrokerValue === 'string' ? lineageBrokerValue.trim() : '';
  const blockers: string[] = [];
  if (!symbol || !tradeSymbol || symbol !== tradeSymbol) blockers.push('TICK_SYMBOL_SCOPE_INVALID');
  if (trainingSymbol && trainingSymbol !== symbol) blockers.push('TICK_TRAINING_SYMBOL_SCOPE_INVALID');
  if (topLevelBroker && lineageBroker && topLevelBroker !== lineageBroker) {
    blockers.push('BROKER_SYMBOL_LINEAGE_CONFLICT');
  }
  const brokerSymbol = topLevelBroker || lineageBroker || null;
  if (!brokerSymbol) blockers.push('BROKER_SYMBOL_UNAVAILABLE');
  return { symbol, brokerSymbol, blockers };
}

function requirement(input: Omit<EntryReplayTickRequirement, 'requestKey'>): EntryReplayTickRequirement {
  return {
    ...input,
    requestKey: sha256([
      input.symbol, input.brokerSymbol, input.kind, input.variantId,
      input.startAt, input.endAt
    ])
  };
}

/**
 * Produces only narrow, indexed intervals. The caller may deduplicate equal
 * ranges across decisions before issuing batched `$or` queries.
 */
export function deriveEntryReplayTickRequirements(
  replayValue: unknown,
  tradeValue: unknown
): EntryReplayTickRequirementSet {
  const replay = record(replayValue);
  const trade = record(tradeValue);
  const key = replayKey(replay);
  const scope = exactScope(replay, trade);
  const openedAt = timestamp(trade.openedAt);
  const blockers = [...scope.blockers];
  if (!key) blockers.push('REPLAY_IDENTITY_UNAVAILABLE');
  if (!Number.isFinite(openedAt)) blockers.push('ORIGINAL_FILL_CLOCK_INVALID');
  if (blockers.length || !scope.brokerSymbol) {
    return {
      replayKey: key,
      symbol: scope.symbol,
      brokerSymbol: scope.brokerSymbol,
      requirements: [],
      blockers: unique(blockers)
    };
  }

  const requirements: EntryReplayTickRequirement[] = [];
  if (openedAt % MINUTE_MS !== 0) {
    const firstFullMinute = Math.ceil(openedAt / MINUTE_MS) * MINUTE_MS;
    requirements.push(requirement({
      replayKey: key,
      kind: 'opening_partial_path',
      variantId: 'immediate',
      symbol: scope.symbol,
      brokerSymbol: scope.brokerSymbol,
      startAt: openedAt,
      endAt: firstFullMinute - 1
    }));
    const horizonAt = openedAt + CONTROL_HORIZON_MS;
    const terminalPartialStartsAt = Math.floor(horizonAt / MINUTE_MS) * MINUTE_MS;
    requirements.push(requirement({
      replayKey: key,
      kind: 'terminal_partial_path',
      variantId: 'immediate',
      symbol: scope.symbol,
      brokerSymbol: scope.brokerSymbol,
      startAt: terminalPartialStartsAt,
      endAt: horizonAt
    }));
  }

  const variants = Array.isArray(replay.variants) ? replay.variants : [];
  for (const value of variants) {
    const variant = record(value);
    const id = typeof variant.id === 'string' ? variant.id.trim() : '';
    if (!id || id === 'immediate' || id === 'market_now' || variant.filled !== true) continue;
    const fillAt = timestamp(variant.fillAt);
    if (!Number.isFinite(fillAt)) continue;
    requirements.push(requirement({
      replayKey: key,
      kind: 'fill_quote',
      variantId: id,
      symbol: scope.symbol,
      brokerSymbol: scope.brokerSymbol,
      startAt: fillAt - MAX_QUOTE_STALENESS_MS,
      endAt: fillAt
    }));
  }
  return {
    replayKey: key,
    symbol: scope.symbol,
    brokerSymbol: scope.brokerSymbol,
    requirements,
    blockers: []
  };
}

function parseTick(
  value: unknown,
  symbol: string,
  brokerSymbol: string
): { tick: ReplayTick | null; reason: string | null } {
  const item = record(value);
  if (String(item.symbol ?? '').trim().toUpperCase() !== symbol) {
    return { tick: null, reason: 'TICK_SYMBOL_MISMATCH' };
  }
  if (String(item.brokerSymbol ?? '').trim() !== brokerSymbol) {
    return { tick: null, reason: 'TICK_BROKER_SYMBOL_MISMATCH' };
  }
  const tickKey = typeof item.tickKey === 'string' ? item.tickKey.trim().toLowerCase() : '';
  const eventAt = timestamp(item.eventTime);
  const rowTimestamp = timestamp(item.timestamp);
  const availableAt = timestamp(item.availableTime);
  const processingAt = timestamp(item.processingTime);
  const bid = positive(item.bid);
  const ask = positive(item.ask);
  const suppliedSpread = finite(item.spreadPrice);
  const spreadPrice = bid !== null && ask !== null ? ask - bid : Number.NaN;
  const tolerance = Number.isFinite(spreadPrice)
    ? Math.max(1e-10, Math.abs(spreadPrice) * 1e-8)
    : 0;
  const captureMode = item.captureMode === 'history' || item.captureMode === 'live_snapshot'
    ? item.captureMode
    : null;
  const brokerMetadataVersion = typeof item.brokerMetadataVersion === 'string'
    ? item.brokerMetadataVersion.trim()
    : '';
  if (
    !/^[a-f0-9]{64}$/.test(tickKey)
    || !Number.isFinite(eventAt) || rowTimestamp !== eventAt
    || !Number.isFinite(availableAt) || availableAt < eventAt
    || !Number.isFinite(processingAt) || processingAt < availableAt
    || bid === null || ask === null || ask < bid
    || suppliedSpread === null || suppliedSpread < 0
    || Math.abs(suppliedSpread - spreadPrice) > tolerance
    || !captureMode || !brokerMetadataVersion
    || item.schemaVersion !== 'market-observation-v2'
    || item.source !== 'MT5'
  ) return { tick: null, reason: 'TICK_SOURCE_CONTRACT_INVALID' };
  return {
    tick: {
      tickKey,
      symbol,
      brokerSymbol,
      eventAt,
      availableAt,
      processingAt,
      bid,
      ask,
      spreadPrice,
      captureMode,
      brokerMetadataVersion
    },
    reason: null
  };
}

function ticksForRequirement(input: {
  ticks: unknown[];
  requirement: EntryReplayTickRequirement;
  queryBlockers: string[];
}): { ticks: ReplayTick[]; blockers: string[] } {
  const blockers = [...input.queryBlockers];
  const parsed: ReplayTick[] = [];
  for (const value of input.ticks) {
    const raw = record(value);
    const eventAt = timestamp(raw.eventTime);
    if (Number.isFinite(eventAt)
      && (eventAt < input.requirement.startAt || eventAt > input.requirement.endAt)) continue;
    const result = parseTick(value, input.requirement.symbol, input.requirement.brokerSymbol);
    if (!result.tick) {
      if (result.reason) blockers.push(result.reason);
      continue;
    }
    if (
      result.tick.eventAt < input.requirement.startAt
      || result.tick.eventAt > input.requirement.endAt
    ) continue;
    parsed.push(result.tick);
  }
  parsed.sort((left, right) => left.eventAt - right.eventAt || left.tickKey.localeCompare(right.tickKey));
  const output: ReplayTick[] = [];
  for (let offset = 0; offset < parsed.length;) {
    const eventAt = parsed[offset]!.eventAt;
    const sameClock: ReplayTick[] = [];
    while (offset < parsed.length && parsed[offset]!.eventAt === eventAt) {
      sameClock.push(parsed[offset]!);
      offset += 1;
    }
    const quoteKeys = new Set(sameClock.map((tick) => `${tick.bid}:${tick.ask}`));
    if (quoteKeys.size > 1) {
      blockers.push('DUPLICATE_EVENT_CLOCK_AMBIGUOUS');
      continue;
    }
    // Identical same-clock quotes are causally equivalent. Choose one by the
    // earliest availability/materialization, then tick key. A late backfill
    // must never shadow an otherwise identical quote that was present live.
    sameClock.sort((left, right) =>
      left.availableAt - right.availableAt
      || left.processingAt - right.processingAt
      || left.tickKey.localeCompare(right.tickKey)
    );
    output.push(sameClock[0]!);
  }
  return { ticks: output, blockers: unique(blockers) };
}

function parseCandle(value: unknown, brokerSymbol: string): ReplayCandle | null {
  const item = record(value);
  const candleAt = timestamp(item.timestamp);
  const eventAt = timestamp(item.eventTime);
  const availableAt = timestamp(item.availableTime);
  const processingAt = timestamp(item.processingTime);
  const open = positive(item.open);
  const high = positive(item.high);
  const low = positive(item.low);
  const close = positive(item.close);
  if (
    !Number.isFinite(candleAt) || eventAt !== candleAt
    || !Number.isFinite(availableAt)
    || availableAt < candleAt + MINUTE_MS
    || availableAt > candleAt + MINUTE_MS + 1_000
    || (Number.isFinite(processingAt) && processingAt < availableAt)
    || item.isClosed !== true
    || item.schemaVersion !== 'market-observation-v2'
    || item.source !== 'MT5'
    || String(item.brokerSymbol ?? '').trim() !== brokerSymbol
    || open === null || high === null || low === null || close === null
    || high < Math.max(open, close) || low > Math.min(open, close) || high < low
  ) return null;
  return {
    timestamp: candleAt,
    availableAt,
    processingAt: Number.isFinite(processingAt) ? processingAt : null,
    open,
    high,
    low,
    close
  };
}

function exactCandles(
  values: unknown[],
  startAt: number,
  endExclusive: number,
  brokerSymbol: string
): {
  candles: ReplayCandle[];
  blockers: string[];
} {
  const parsed = values.map((value) => parseCandle(value, brokerSymbol))
    .filter((item): item is ReplayCandle => item !== null);
  const byTimestamp = new Map<number, ReplayCandle>();
  const blockers: string[] = [];
  for (const candle of parsed) {
    if (byTimestamp.has(candle.timestamp)) blockers.push('DUPLICATE_CANDLE_CLOCK');
    byTimestamp.set(candle.timestamp, candle);
  }
  const candles: ReplayCandle[] = [];
  for (let at = startAt; at < endExclusive; at += MINUTE_MS) {
    const candle = byTimestamp.get(at);
    if (!candle) blockers.push('CONTIGUOUS_CLOSED_M1_PATH_INCOMPLETE');
    else candles.push(candle);
  }
  return { candles, blockers: unique(blockers) };
}

function pathCoverage(
  ticks: ReplayTick[],
  requirement: EntryReplayTickRequirement,
  blockers: string[]
): { complete: boolean; blockers: string[]; maximumGapMs: number | null } {
  const reasons = [...blockers];
  if (!ticks.length) reasons.push('TICK_PATH_UNAVAILABLE');
  if (ticks.length) {
    if (ticks[0]!.eventAt - requirement.startAt > MAX_PATH_EDGE_STALENESS_MS) {
      reasons.push('TICK_PATH_OPEN_EDGE_STALE');
    }
    if (requirement.endAt - ticks.at(-1)!.eventAt > MAX_PATH_EDGE_STALENESS_MS) {
      reasons.push('TICK_PATH_CLOSE_EDGE_STALE');
    }
  }
  let maximumGapMs: number | null = null;
  for (let index = 1; index < ticks.length; index += 1) {
    const gap = ticks[index]!.eventAt - ticks[index - 1]!.eventAt;
    maximumGapMs = maximumGapMs === null ? gap : Math.max(maximumGapMs, gap);
    if (gap > MAX_PATH_GAP_MS) reasons.push('TICK_PATH_INTERNAL_GAP');
  }
  const uniqueReasons = unique(reasons);
  return { complete: uniqueReasons.length === 0, blockers: uniqueReasons, maximumGapMs };
}

function unavailableFillCost(input: {
  fillAt: number;
  symbol: string;
  brokerSymbol: string | null;
  blockers: string[];
}): Record<string, unknown> {
  return {
    contractVersion: ENTRY_REPLAY_FILL_COST_CONTRACT,
    costModelVersion: ENTRY_REPLAY_FILL_COST_MODEL,
    status: 'unavailable',
    pointInTimeSafe: false,
    materializedAtDecision: false,
    eventTimeCausal: false,
    evidenceMode: 'unavailable',
    usedAsDecisionTimeFeature: false,
    originalEntryCostReused: false,
    actualCounterfactualSlippageObserved: false,
    estimateNature: 'estimated_counterfactual_friction_not_an_observed_hypothetical_fill',
    observedAt: Number.isFinite(input.fillAt) ? iso(input.fillAt) : null,
    symbol: input.symbol || null,
    brokerSymbol: input.brokerSymbol,
    transactionCostR: null,
    sourceChecksum: null,
    blockers: unique(input.blockers),
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: false
  };
}

function fillCostEvidence(input: {
  fillAt: number;
  riskDistance: number;
  requirement: EntryReplayTickRequirement;
  ticks: unknown[];
  queryBlockers: string[];
}): Record<string, unknown> {
  const selected = ticksForRequirement({
    ticks: input.ticks,
    requirement: input.requirement,
    queryBlockers: input.queryBlockers
  });
  const blockers = [...selected.blockers];
  const latestImmutableQuote = selected.ticks.at(-1) ?? null;
  const materializedQuotes = selected.ticks.filter((tick) =>
    tick.availableAt <= input.fillAt && tick.processingAt <= input.fillAt
  );
  // Two-pass selection: rankable pricing uses the latest quote actually
  // materialized by the synthetic fill. Only when none exists do we retain
  // the latest immutable broker event as a retrospective diagnostic.
  const quote = materializedQuotes.at(-1) ?? latestImmutableQuote;
  if (!quote) blockers.push('FILL_QUOTE_UNAVAILABLE');
  if (quote && input.fillAt - quote.eventAt > MAX_QUOTE_STALENESS_MS) {
    blockers.push('FILL_QUOTE_STALE');
  }
  if (quote && quote.availableAt > input.fillAt) blockers.push('FILL_QUOTE_NOT_AVAILABLE_AT_FILL');
  if (!(input.riskDistance > 0)) blockers.push('ORIGINAL_RISK_DISTANCE_INVALID');
  const materializedAtDecision = materializedQuotes.length > 0;
  if (quote && !materializedAtDecision) blockers.push('FILL_QUOTE_LATE_ONLINE_MATERIALIZATION');
  const hardBlockers = blockers.filter((reason) =>
    reason !== 'FILL_QUOTE_LATE_ONLINE_MATERIALIZATION'
  );
  if (!quote || hardBlockers.length) {
    return unavailableFillCost({
      fillAt: input.fillAt,
      symbol: input.requirement.symbol,
      brokerSymbol: input.requirement.brokerSymbol,
      blockers
    });
  }
  const slippageEstimatePrice = Math.max(
    .25 * quote.spreadPrice,
    .03 * input.riskDistance
  );
  const estimatedFrictionPrice = quote.spreadPrice + slippageEstimatePrice;
  const transactionCostR = estimatedFrictionPrice / input.riskDistance;
  const sourceChecksum = sha256({
    contractVersion: ENTRY_REPLAY_FILL_COST_CONTRACT,
    costModelVersion: ENTRY_REPLAY_FILL_COST_MODEL,
    symbol: quote.symbol,
    brokerSymbol: quote.brokerSymbol,
    fillAt: iso(input.fillAt),
    tickKey: quote.tickKey,
    quoteEventAt: iso(quote.eventAt),
    quoteAvailableAt: iso(quote.availableAt),
    quoteProcessingAt: iso(quote.processingAt),
    bid: quote.bid,
    ask: quote.ask,
    spreadPrice: quote.spreadPrice,
    brokerMetadataVersion: quote.brokerMetadataVersion,
    riskDistance: input.riskDistance
  });
  return {
    contractVersion: ENTRY_REPLAY_FILL_COST_CONTRACT,
    costModelVersion: ENTRY_REPLAY_FILL_COST_MODEL,
    status: materializedAtDecision ? 'priced' : 'retrospective_diagnostic_only',
    pointInTimeSafe: materializedAtDecision,
    materializedAtDecision,
    eventTimeCausal: true,
    evidenceMode: materializedAtDecision
      ? 'materialized_at_synthetic_fill'
      : 'retrospective_immutable_broker_event',
    onlinePrequential: materializedAtDecision,
    usedAsDecisionTimeFeature: false,
    originalEntryCostReused: false,
    actualCounterfactualSlippageObserved: false,
    estimateNature: 'estimated_counterfactual_friction_not_an_observed_hypothetical_fill',
    observedAt: iso(input.fillAt),
    symbol: quote.symbol,
    brokerSymbol: quote.brokerSymbol,
    quoteEventAt: iso(quote.eventAt),
    quoteAvailableAt: iso(quote.availableAt),
    quoteProcessingAt: iso(quote.processingAt),
    quoteStalenessMs: input.fillAt - quote.eventAt,
    newerUnmaterializedQuotesIgnored: materializedAtDecision
      ? selected.ticks.filter((tick) =>
        tick.eventAt > quote.eventAt
        && (tick.availableAt > input.fillAt || tick.processingAt > input.fillAt)
      ).length
      : 0,
    captureMode: quote.captureMode,
    brokerMetadataVersion: quote.brokerMetadataVersion,
    bid: rounded(quote.bid),
    ask: rounded(quote.ask),
    spreadPrice: rounded(quote.spreadPrice),
    riskDistance: rounded(input.riskDistance),
    unchangedOriginalRiskDistancePrice: rounded(input.riskDistance),
    slippageEstimatePrice: rounded(slippageEstimatePrice),
    estimatedFrictionPrice: rounded(estimatedFrictionPrice),
    costR: rounded(transactionCostR),
    transactionCostR: rounded(transactionCostR),
    sourceChecksum,
    blockers: unique(blockers),
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: materializedAtDecision
  };
}

function quotePrice(tick: ReplayTick, direction: Direction): number {
  return direction === 'buy' ? tick.bid : tick.ask;
}

function tickBarrier(
  tick: ReplayTick,
  direction: Direction,
  stopLoss: number,
  takeProfit: number
): 'stop_loss' | 'take_profit' | null {
  const price = quotePrice(tick, direction);
  if (direction === 'buy') {
    if (price <= stopLoss) return 'stop_loss';
    if (price >= takeProfit) return 'take_profit';
  } else {
    if (price >= stopLoss) return 'stop_loss';
    if (price <= takeProfit) return 'take_profit';
  }
  return null;
}

function candleBarrier(
  candle: ReplayCandle,
  direction: Direction,
  stopLoss: number,
  takeProfit: number
): { outcome: 'stop_loss' | 'take_profit' | 'ambiguous' | null; ambiguous: boolean } {
  const stopHit = direction === 'buy' ? candle.low <= stopLoss : candle.high >= stopLoss;
  const targetHit = direction === 'buy' ? candle.high >= takeProfit : candle.low <= takeProfit;
  if (stopHit && targetHit) return { outcome: 'ambiguous', ambiguous: true };
  return { outcome: stopHit ? 'stop_loss' : targetHit ? 'take_profit' : null, ambiguous: false };
}

function unavailableControlEvidence(input: {
  openedAt: number;
  horizonAt: number;
  symbol: string;
  brokerSymbol: string | null;
  blockers: string[];
}): Record<string, unknown> {
  return {
    contractVersion: ENTRY_REPLAY_HYBRID_CONTROL_PATH_CONTRACT,
    status: 'unavailable',
    pointInTimeSafe: false,
    materializedAtDecision: false,
    materializedByEvaluationHorizon: false,
    eventTimeCausal: false,
    evidenceMode: 'unavailable',
    onlinePrequential: false,
    usedAsDecisionTimeFeature: false,
    openedAt: Number.isFinite(input.openedAt) ? iso(input.openedAt) : null,
    horizonAt: Number.isFinite(input.horizonAt) ? iso(input.horizonAt) : null,
    horizonDurationMs: CONTROL_HORIZON_MS,
    symbol: input.symbol || null,
    brokerSymbol: input.brokerSymbol,
    coverageComplete: false,
    sourceChecksum: null,
    blockers: unique(input.blockers),
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: false
  };
}

function buildSecondsControl(input: {
  replay: RecordDocument;
  trade: RecordDocument;
  candles: unknown[];
  ticks: unknown[];
  requirements: EntryReplayTickRequirement[];
  scopeBlockers: string[];
  queryBlockers: string[];
}): { variant: Record<string, unknown> | null; evidence: Record<string, unknown> } {
  const openedAt = timestamp(input.trade.openedAt);
  const horizonAt = openedAt + CONTROL_HORIZON_MS;
  const symbol = String(input.replay.symbol ?? '').trim().toUpperCase();
  const scope = exactScope(input.replay, input.trade);
  const direction: Direction | null = input.trade.direction === 'buy' || input.trade.direction === 'sell'
    ? input.trade.direction
    : null;
  const entry = positive(input.trade.entryPrice);
  const stopLoss = positive(input.trade.stopLoss ?? input.trade.initialStopLoss);
  const takeProfit = positive(input.trade.takeProfit);
  const costR = finite(input.replay.transactionCostR ?? input.replay.costR);
  const blockers = [...input.scopeBlockers, ...input.queryBlockers];
  if (!Number.isFinite(openedAt)) blockers.push('ORIGINAL_FILL_CLOCK_INVALID');
  if (!direction || entry === null || stopLoss === null || takeProfit === null) {
    blockers.push('ORIGINAL_FILL_GEOMETRY_INVALID');
  }
  if (Number.isFinite(openedAt) && openedAt % MINUTE_MS === 0) {
    blockers.push('HYBRID_CONTROL_NOT_REQUIRED_FOR_MINUTE_ALIGNED_FILL');
  }
  const riskDistance = entry !== null && stopLoss !== null ? Math.abs(entry - stopLoss) : 0;
  const rewardDistance = entry !== null && takeProfit !== null ? Math.abs(takeProfit - entry) : 0;
  if (!(riskDistance > 0) || !(rewardDistance > 0)) blockers.push('ORIGINAL_FILL_GEOMETRY_INVALID');
  if (!scope.brokerSymbol) blockers.push('BROKER_SYMBOL_UNAVAILABLE');
  if (blockers.length || !direction || entry === null || stopLoss === null || takeProfit === null
    || !scope.brokerSymbol || openedAt % MINUTE_MS === 0) {
    return {
      variant: null,
      evidence: unavailableControlEvidence({
        openedAt,
        horizonAt,
        symbol,
        brokerSymbol: scope.brokerSymbol,
        blockers
      })
    };
  }

  const openingRequirement = input.requirements.find((item) => item.kind === 'opening_partial_path');
  const terminalRequirement = input.requirements.find((item) => item.kind === 'terminal_partial_path');
  if (!openingRequirement || !terminalRequirement) blockers.push('HYBRID_TICK_REQUIREMENTS_MISSING');
  const openingSelected = openingRequirement
    ? ticksForRequirement({ ticks: input.ticks, requirement: openingRequirement, queryBlockers: [] })
    : { ticks: [] as ReplayTick[], blockers: ['OPENING_TICK_REQUIREMENT_MISSING'] };
  const terminalSelected = terminalRequirement
    ? ticksForRequirement({ ticks: input.ticks, requirement: terminalRequirement, queryBlockers: [] })
    : { ticks: [] as ReplayTick[], blockers: ['TERMINAL_TICK_REQUIREMENT_MISSING'] };
  const openingCoverage = openingRequirement
    ? pathCoverage(openingSelected.ticks, openingRequirement, openingSelected.blockers)
    : { complete: false, blockers: openingSelected.blockers, maximumGapMs: null };
  const terminalCoverage = terminalRequirement
    ? pathCoverage(terminalSelected.ticks, terminalRequirement, terminalSelected.blockers)
    : { complete: false, blockers: terminalSelected.blockers, maximumGapMs: null };
  blockers.push(...openingCoverage.blockers, ...terminalCoverage.blockers);

  const firstFullMinute = Math.ceil(openedAt / MINUTE_MS) * MINUTE_MS;
  const terminalPartialStartsAt = Math.floor(horizonAt / MINUTE_MS) * MINUTE_MS;
  const candlePath = exactCandles(
    input.candles,
    firstFullMinute,
    terminalPartialStartsAt,
    scope.brokerSymbol
  );
  blockers.push(...candlePath.blockers);
  const allAvailableClocks = [
    ...openingSelected.ticks.map((tick) => tick.availableAt),
    ...terminalSelected.ticks.map((tick) => tick.availableAt),
    ...candlePath.candles.map((candle) => candle.availableAt)
  ];
  const allProcessingClocks = [
    ...openingSelected.ticks.map((tick) => tick.processingAt),
    ...terminalSelected.ticks.map((tick) => tick.processingAt),
    ...candlePath.candles.flatMap((candle) => candle.processingAt === null ? [] : [candle.processingAt])
  ];
  if (candlePath.candles.some((candle) => candle.processingAt === null)) {
    blockers.push('CANDLE_PROCESSING_CLOCK_UNAVAILABLE');
  }
  const hardBlockers = unique(blockers.filter((reason) =>
    reason !== 'CONTROL_PATH_LATE_ONLINE_MATERIALIZATION'
    && reason !== 'CANDLE_PROCESSING_CLOCK_UNAVAILABLE'
  ));
  if (hardBlockers.length || !openingCoverage.complete || !terminalCoverage.complete
    || candlePath.candles.length !== (terminalPartialStartsAt - firstFullMinute) / MINUTE_MS) {
    return {
      variant: null,
      evidence: unavailableControlEvidence({
        openedAt,
        horizonAt,
        symbol,
        brokerSymbol: scope.brokerSymbol,
        blockers: unique(blockers)
      })
    };
  }

  let outcome: 'stop_loss' | 'take_profit' | 'horizon' | 'ambiguous' = 'horizon';
  let eventAt = horizonAt;
  let barsEvaluated = 0;
  let ambiguousBarsFailedClosed = 0;
  for (const tick of openingSelected.ticks) {
    const barrier = tickBarrier(tick, direction, stopLoss, takeProfit);
    if (barrier) {
      outcome = barrier;
      eventAt = tick.eventAt;
      break;
    }
  }
  if (outcome === 'horizon') {
    for (const candle of candlePath.candles) {
      barsEvaluated += 1;
      const barrier = candleBarrier(candle, direction, stopLoss, takeProfit);
      if (barrier.ambiguous) ambiguousBarsFailedClosed += 1;
      if (barrier.outcome) {
        outcome = barrier.outcome;
        eventAt = candle.timestamp + MINUTE_MS;
        break;
      }
    }
  }
  if (outcome === 'horizon') {
    for (const tick of terminalSelected.ticks) {
      const barrier = tickBarrier(tick, direction, stopLoss, takeProfit);
      if (barrier) {
        outcome = barrier;
        eventAt = tick.eventAt;
        break;
      }
    }
  }
  const terminalTick = terminalSelected.ticks.at(-1)!;
  const grossR = outcome === 'ambiguous'
    ? null
    : outcome === 'stop_loss'
    ? -1
    : outcome === 'take_profit'
      ? rewardDistance / riskDistance
      : direction === 'buy'
        ? (quotePrice(terminalTick, direction) - entry) / riskDistance
        : (entry - quotePrice(terminalTick, direction)) / riskDistance;
  const materializedByEvaluationHorizon = allProcessingClocks.length > 0
    && allProcessingClocks.length === (
      openingSelected.ticks.length
      + terminalSelected.ticks.length
      + candlePath.candles.length
    )
    && allProcessingClocks.every((clock) => clock <= horizonAt);
  if (!materializedByEvaluationHorizon) blockers.push('CONTROL_PATH_LATE_ONLINE_MATERIALIZATION');
  const sourceChecksum = sha256({
    contractVersion: ENTRY_REPLAY_HYBRID_CONTROL_PATH_CONTRACT,
    symbol,
    brokerSymbol: scope.brokerSymbol,
    openedAt: iso(openedAt),
    horizonAt: iso(horizonAt),
    openingTicks: openingSelected.ticks.map((tick) => [
      tick.tickKey, iso(tick.eventAt), tick.bid, tick.ask
    ]),
    candles: candlePath.candles.map((candle) => [
      iso(candle.timestamp), candle.open, candle.high, candle.low, candle.close
    ]),
    terminalTicks: terminalSelected.ticks.map((tick) => [
      tick.tickKey, iso(tick.eventAt), tick.bid, tick.ask
    ]),
    stopLoss,
    takeProfit
  });
  const evidence = {
    contractVersion: ENTRY_REPLAY_HYBRID_CONTROL_PATH_CONTRACT,
    status: materializedByEvaluationHorizon ? 'exact_materialized' : 'exact_retrospective_diagnostic',
    pointInTimeSafe: materializedByEvaluationHorizon,
    materializedAtDecision: false,
    materializedByEvaluationHorizon,
    eventTimeCausal: true,
    evidenceMode: materializedByEvaluationHorizon
      ? 'materialized_by_control_horizon'
      : 'retrospective_immutable_broker_event',
    onlinePrequential: materializedByEvaluationHorizon,
    usedAsDecisionTimeFeature: false,
    openedAt: iso(openedAt),
    horizonAt: iso(horizonAt),
    horizonDurationMs: CONTROL_HORIZON_MS,
    symbol,
    brokerSymbol: scope.brokerSymbol,
    coverageComplete: true,
    openingPartialTickCount: openingSelected.ticks.length,
    fullyClosedM1Bars: candlePath.candles.length,
    terminalPartialTickCount: terminalSelected.ticks.length,
    maximumOpeningTickGapMs: openingCoverage.maximumGapMs,
    maximumTerminalTickGapMs: terminalCoverage.maximumGapMs,
    pathStartsStrictlyAtOriginalFill: true,
    preFillTicksUsed: false,
    closedBarAmbiguityPolicy: 'fail_closed_non_rankable',
    ambiguousBarsFailedClosed,
    terminalPriceSource: 'terminal_partial_exact_broker_tick',
    lastAvailableAt: allAvailableClocks.length ? iso(Math.max(...allAvailableClocks)) : null,
    lastProcessingAt: allProcessingClocks.length ? iso(Math.max(...allProcessingClocks)) : null,
    sourceChecksum,
    blockers: unique(blockers),
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: materializedByEvaluationHorizon
  };
  const variant = materializedByEvaluationHorizon ? {
    id: 'immediate',
    triggered: true,
    filled: true,
    status: outcome === 'ambiguous' ? 'ambiguous' : 'evaluated',
    outcome,
    triggerAt: iso(openedAt),
    fillAt: iso(openedAt),
    entryPrice: rounded(entry),
    stopLoss: rounded(stopLoss),
    takeProfit: rounded(takeProfit),
    rMultipleGross: grossR === null ? null : rounded(grossR),
    rMultipleNet: grossR !== null && costR !== null && costR >= 0
      ? rounded(grossR - costR)
      : null,
    costR: costR !== null && costR >= 0 ? costR : null,
    costStatus: costR !== null && costR >= 0
      ? 'known_bounded_entry_factor'
      : 'unavailable',
    barsEvaluated,
    pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1',
    barrierObservedAt: iso(eventAt),
    controlPathEvidence: evidence
  } : null;
  return { variant, evidence };
}

/**
 * Adds research-only tick evidence to the candle replay. Delayed variants are
 * always scrubbed of the original fill cost first. Only an exact quote that
 * was processed by the synthetic fill clock can price a rankable variant;
 * historical backfills remain visible as diagnostic estimates.
 */
export function attachEntryReplayTickEvidence(input: {
  replay: unknown;
  trade: unknown;
  candles: unknown[];
  ticks: unknown[];
  queryBlockers?: string[];
}): Record<string, unknown> {
  const replay = { ...record(input.replay) };
  const trade = record(input.trade);
  const requirementSet = deriveEntryReplayTickRequirements(replay, trade);
  const queryBlockers = unique(input.queryBlockers ?? []);
  const variants = Array.isArray(replay.variants)
    ? replay.variants.map((value) => ({ ...record(value) }))
    : [];
  const riskDistance = positive(replay.riskDistance);
  const scope = exactScope(replay, trade);
  const delayedDiagnostics: Record<string, unknown> = {};
  for (const variant of variants) {
    const id = typeof variant.id === 'string' ? variant.id : '';
    if (!id || id === 'immediate' || id === 'market_now') continue;
    // Never let a delayed counterfactual borrow the actual original fill's
    // liquidityCostR, even when its path itself is incomplete.
    variant.costR = null;
    variant.costStatus = 'unavailable';
    variant.rMultipleNet = null;
    const fillAt = timestamp(variant.fillAt);
    const requirement = requirementSet.requirements.find((item) =>
      item.kind === 'fill_quote' && item.variantId === id
    );
    const evidence = Number.isFinite(fillAt) && riskDistance !== null && requirement
      ? fillCostEvidence({
        fillAt,
        riskDistance,
        requirement,
        ticks: input.ticks,
        queryBlockers: [...requirementSet.blockers, ...queryBlockers]
      })
      : unavailableFillCost({
        fillAt,
        symbol: scope.symbol,
        brokerSymbol: scope.brokerSymbol,
        blockers: [
          ...requirementSet.blockers,
          ...queryBlockers,
          ...(!Number.isFinite(fillAt) ? ['SYNTHETIC_FILL_CLOCK_UNAVAILABLE'] : []),
          ...(riskDistance === null ? ['ORIGINAL_RISK_DISTANCE_INVALID'] : []),
          ...(!requirement ? ['FILL_QUOTE_REQUIREMENT_UNAVAILABLE'] : [])
        ]
      });
    variant.fillSpecificCost = evidence;
    delayedDiagnostics[id] = {
      status: evidence.status,
      blockers: evidence.blockers,
      materializedAtDecision: evidence.materializedAtDecision
    };
    if (
      evidence.status === 'priced'
      && evidence.pointInTimeSafe === true
      && evidence.materializedAtDecision === true
      && typeof evidence.transactionCostR === 'number'
      && Number.isFinite(evidence.transactionCostR)
    ) {
      variant.costR = evidence.transactionCostR;
      variant.costStatus = 'known_bounded_entry_factor';
      if (variant.status === 'evaluated'
        && typeof variant.rMultipleGross === 'number'
        && Number.isFinite(variant.rMultipleGross)) {
        variant.rMultipleNet = rounded(variant.rMultipleGross - evidence.transactionCostR);
      }
    }
  }

  let controlEvidence: Record<string, unknown> | null = null;
  const openedAt = timestamp(trade.openedAt);
  if (Number.isFinite(openedAt) && openedAt % MINUTE_MS !== 0) {
    const control = buildSecondsControl({
      replay,
      trade,
      candles: input.candles,
      ticks: input.ticks,
      requirements: requirementSet.requirements,
      scopeBlockers: requirementSet.blockers,
      queryBlockers
    });
    controlEvidence = control.evidence;
    const immediateIndex = variants.findIndex((variant) => variant.id === 'immediate');
    if (control.variant && immediateIndex >= 0) variants[immediateIndex] = control.variant;
    else if (immediateIndex >= 0) variants[immediateIndex] = {
      ...variants[immediateIndex],
      controlPathEvidence: control.evidence
    };
  }

  return {
    ...replay,
    variants,
    tickReplayEvidence: {
      contractVersion: ENTRY_REPLAY_TICK_QUERY_CONTRACT,
      symbol: scope.symbol || null,
      brokerSymbol: scope.brokerSymbol,
      requiredIntervals: requirementSet.requirements.length,
      suppliedTicks: input.ticks.length,
      queryBlockers,
      scopeBlockers: requirementSet.blockers,
      delayedFillCosts: delayedDiagnostics,
      controlPath: controlEvidence,
      retrospectiveSourceEventsAreDecisionFeatures: false,
      researchOnly: true,
      executionAuthority: false
    }
  };
}
