import { BadRequestException, Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { ModelsModule } from '../database/models.module';
import { IngestBrokerSymbolMetadataDto, IngestMarketCandlesDto, IngestMarketTicksDto, marketCandleValidationReasons, RebuildTechnicalFeaturesDto, TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT } from './market-data.dto';
import { buildForexFactoryFeatures, FOREX_FACTORY_FEATURE_NAMES } from './economic-event-features';
import { buildH1ContextFeatures, createH1ContextSeries, H1_CONTEXT_FEATURE_NAMES, H1_MILLISECONDS, type H1ContextPoint } from './higher-timeframe-features';
import { buildCalendarSnapshot, buildHistoricalReactionIndex, buildHistoricalSurpriseIndex, economicSurpriseAt } from './calendar-snapshot';
import { buildNewsSnapshot } from './news-snapshot';
import { evaluateMarketFreshness, evaluateResearchReadiness } from './research-readiness';
import { buildUnifiedMarketState, closedCandleIndex, flattenUnifiedMarketStructure, prepareUnifiedMarketSeries, UNIFIED_MARKET_FEATURE_NAMES, UNIFIED_MARKET_STATE_VERSION, UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES, type UnifiedCandle, type UnifiedTimeframe } from './multi-timeframe-state';
import { buildCrossMarketContext } from './cross-market-context';
import {
  classifyFastImpulse,
  costAwareTargetDistance,
  FAST_IMPULSE_LABEL_CONTRACT_VERSION,
  labelFirstPassage
} from './execution-labels';
import {
  candlePointInTimeFields,
  DATASET_MANIFEST_SCHEMA_VERSION,
  MARKET_OBSERVATION_SCHEMA_VERSION,
  semanticTrainingRowsHashCooperative,
  stableContentHash,
  timeframeDurationMs
} from './point-in-time-contract';
import {
  CAUSAL_SEQUENCE_CADENCE_MS,
  CAUSAL_SEQUENCE_CONTRACT_VERSION,
  CAUSAL_SEQUENCE_LENGTH,
  prepareCausalSequenceLane
} from './causal-sequence-contract';
import { SingleFlightTtlCache } from './single-flight-ttl-cache';
import {
  FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION,
  FAST_OPPORTUNITY_HORIZON_BARS,
  mineHistoricalFastOpportunityPage,
  summarizeFastOpportunityCensus,
  type HistoricalBrokerPointVintage,
  type HistoricalFastCandle
} from './historical-fast-opportunity';

type RecordDocument = Record<string, any>;

export const MARKET_TICK_IDENTITY_VERSION = 'market-tick-identity-v2' as const;

export function marketTickIdentityKey(input: {
  symbol: string;
  brokerSymbol: string | null;
  accountServer?: string | null;
  eventTime: string;
  bid: number;
  ask: number;
  last: number | null;
  flags: number | null;
}): string {
  return stableContentHash({
    identityVersion: MARKET_TICK_IDENTITY_VERSION,
    symbol: input.symbol.trim().toUpperCase(),
    brokerSymbol: input.brokerSymbol?.trim() || null,
    accountServer: input.accountServer?.trim() || null,
    eventTime: input.eventTime,
    bid: input.bid,
    ask: input.ask,
    last: input.last,
    flags: input.flags
  });
}

export type BrokerMetadataTimelineEntry = {
  availableTimeMs: number;
  metadata: RecordDocument;
};

/**
 * Build the broker-symbol metadata vintages that were actually available at
 * each historical decision time.  A single "latest" record must never be
 * projected backwards over older candles: point/digits changes alter spread
 * and execution-cost features and would leak future broker state.
 */
export const buildBrokerMetadataTimeline = (
  rows: readonly RecordDocument[]
): BrokerMetadataTimelineEntry[] => rows
  .map((metadata, inputIndex) => ({
    availableTimeMs: new Date(metadata.availableTime).getTime(),
    metadata,
    inputIndex
  }))
  .filter((entry) => Number.isFinite(entry.availableTimeMs))
  .sort((left, right) => left.availableTimeMs - right.availableTimeMs || left.inputIndex - right.inputIndex)
  .map(({ availableTimeMs, metadata }) => ({ availableTimeMs, metadata }));

/** Return only metadata whose availability is <= the historical as-of time. */
export const brokerMetadataAsOf = (
  timeline: readonly BrokerMetadataTimelineEntry[],
  asOf: Date | number
): RecordDocument | null => {
  const asOfMs = asOf instanceof Date ? asOf.getTime() : asOf;
  if (!Number.isFinite(asOfMs) || timeline.length === 0) return null;
  let low = 0;
  let high = timeline.length - 1;
  let selected = -1;
  while (low <= high) {
    const middle = low + Math.floor((high - low) / 2);
    if (timeline[middle].availableTimeMs <= asOfMs) {
      selected = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  return selected >= 0 ? timeline[selected].metadata : null;
};

const trackedSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
const M15_MS = 15 * 60 * 1000;
const TECHNICAL_WARMUP_BARS = 200;
const NEWS_CANDLE_TOLERANCE_MS = 20 * 60 * 1000;
// Five years is long enough to estimate release surprise variance for common
// macro series while keeping dataset generation bounded on retail MongoDB.
const CALENDAR_SURPRISE_LOOKBACK_MS = 5 * 365 * 24 * 60 * 60 * 1000;
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const record = (value: unknown): RecordDocument => typeof value === 'object' && value !== null ? value as RecordDocument : {};
const clamp = (value: string | undefined, fallback: number, maximum: number): number => Math.max(1, Math.min(maximum, Number.parseInt(value ?? '', 10) || fallback));
const clip = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const impactScore = (impact: unknown): number => impact === 'high' ? 1 : impact === 'medium' ? .5 : .2;
const biasScore = (bias: unknown): number => bias === 'bullish' ? 1 : bias === 'bearish' ? -1 : 0;
const pointSize = (symbol: string): number => symbol.endsWith('JPY') ? .001 : symbol === 'XAUUSD' || symbol === 'DJIUSD' ? .01 : .00001;
const spreadInPrice = (symbol: string, spreadPoints: number): number => Math.max(0, spreadPoints) * pointSize(symbol);
const safeRatio = (numerator: number, denominator: number): number => denominator > Number.EPSILON ? numerator / denominator : 0;
const timeframeMilliseconds: Record<UnifiedTimeframe, number> = { M1: 60_000, M5: 5 * 60_000, M15: 15 * 60_000, H1: 60 * 60_000, H4: 4 * 60 * 60_000, D1: 24 * 60 * 60_000 };
export const UNIFIED_NEWS_KNOWLEDGE_CLOCK_FIELDS = [
  'availableTime',
  'observedAt',
  'collectedAt',
  'ingestionTime',
  'lastSeenAt',
  'processingTime',
  // Legacy clusters may only have firstSeenAt.
  'firstSeenAt'
] as const;
export type UnifiedNewsClusterKnowledgeQuery = {
  affectedSymbols: { $in: string[] };
  $or: Array<Record<string, { $gte: Date; $lte: Date }>>;
};

/**
 * Bound the Mongo prefetch by every clock that buildNewsSnapshot treats as
 * authoritative.  `newest` is an M1 candle-open timestamp, so its decision
 * becomes knowable one minute later; excluding that minute drops exactly the
 * freshest causal news from live inference.
 */
export const unifiedNewsClusterKnowledgeQuery = (
  symbols: readonly string[],
  oldestCandleMs: number,
  newestCandleMs: number
): UnifiedNewsClusterKnowledgeQuery => {
  if (
    !Number.isFinite(oldestCandleMs)
    || !Number.isFinite(newestCandleMs)
    || oldestCandleMs > newestCandleMs
  ) throw new Error('UNIFIED_NEWS_KNOWLEDGE_WINDOW_INVALID');
  const lowerBound = new Date(oldestCandleMs - 24 * 60 * 60 * 1000);
  const maxDecisionAt = new Date(newestCandleMs + timeframeMilliseconds.M1);
  return {
    affectedSymbols: {
      $in: [...new Set(symbols.map((symbol) => symbol.trim().toUpperCase()).filter(Boolean))]
    },
    $or: UNIFIED_NEWS_KNOWLEDGE_CLOCK_FIELDS.map((field) => ({
      [field]: { $gte: lowerBound, $lte: maxDecisionAt }
    }))
  };
};
const unifiedWarmupBars = 80;
const unifiedContextWarmupBars = 96;
const unifiedStopAtrMultiplier = (): number => Math.max(.5, Number.parseFloat(process.env.UNIFIED_STOP_ATR_MULTIPLIER ?? '.75') || .75);
const unifiedMinimumRiskReward = (): number => Math.max(2, Number.parseFloat(process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2') || 2);
const unifiedDatasetCacheTtlMs = (): number => Math.max(
  5_000,
  Math.min(
    10 * 60_000,
    (Number.parseInt(
      process.env.UNIFIED_MARKET_DATASET_CACHE_TTL_SECONDS ?? '60',
      10
    ) || 60) * 1_000
  )
);
const unifiedDatasetCacheMaxEntries = (): number => Math.max(
  1,
  Math.min(
    4,
    Number.parseInt(
      process.env.UNIFIED_MARKET_DATASET_CACHE_MAX_ENTRIES ?? '2',
      10
    ) || 2
  )
);

export type UnifiedDatasetBuildKeyInput = {
  limit: number;
  includeUnlabeled: boolean;
  requestedSymbol?: string;
  requestedHorizonMinutes: number;
  requestedAsOf?: string;
};

/**
 * Stable key for every effective input that can change a unified dataset.
 * Source collections are intentionally not part of the key: their short
 * freshness window is represented by the completed-result TTL, while an
 * active build must retain the same key until it finishes so a caller socket
 * abort cannot create an overlapping duplicate.
 */
export const unifiedDatasetBuildKey = (
  input: UnifiedDatasetBuildKeyInput
): string => {
  const normalizedSymbol = input.requestedSymbol?.trim().toUpperCase();
  const effectiveSymbol = normalizedSymbol
    && trackedSymbols.includes(normalizedSymbol)
    ? normalizedSymbol
    : '*';
  const effectiveHorizon = [5, 15, 30].includes(
    input.requestedHorizonMinutes
  )
    ? input.requestedHorizonMinutes
    : 5;
  const configuredHistoryBars = Number.parseInt(
    process.env.UNIFIED_MARKET_HISTORY_BARS
      ?? process.env.MARKET_DATA_BACKFILL_M1_BARS
      ?? process.env.MARKET_DATA_BACKFILL_TOTAL_BARS
      ?? '500000',
    10
  ) || 500_000;
  return stableContentHash({
    contract: 'unified-dataset-single-flight-v1',
    limit: input.limit,
    includeUnlabeled: input.includeUnlabeled,
    symbol: effectiveSymbol,
    horizonMinutes: effectiveHorizon,
    asOf: input.requestedAsOf ?? null,
    stateVersion: UNIFIED_MARKET_STATE_VERSION,
    featureNames: UNIFIED_MARKET_FEATURE_NAMES,
    historyWindows: clip(
      Number.parseInt(
        process.env.UNIFIED_MARKET_HISTORY_WINDOWS ?? '4',
        10
      ) || 4,
      1,
      16
    ),
    recentWindowShare: clip(
      Number.parseFloat(
        process.env.UNIFIED_MARKET_RECENT_WINDOW_SHARE ?? '0.30'
      ) || .30,
      .10,
      .50
    ),
    historyBars: Math.max(1, Math.min(2_000_000, configuredHistoryBars)),
    stopAtrMultiplier: unifiedStopAtrMultiplier(),
    minimumRiskReward: unifiedMinimumRiskReward(),
    impulseLabelContractVersion: FAST_IMPULSE_LABEL_CONTRACT_VERSION,
    codeCommit: process.env.CODE_COMMIT ?? 'unknown'
  });
};
/**
 * Dataset construction holds the raw candles, context and JSON response in
 * memory at once.  Keep an explicit server-side ceiling so a stale dashboard
 * or an accidental manual request cannot exhaust a small VPS and take down
 * the API mid-training. Workers use the same configured budget.
 */
const unifiedTrainingDatasetCeiling = (): number => Math.max(
  2_000,
  Math.min(
    50_000,
    Number.parseInt(
      process.env.UNIFIED_MARKET_API_MAX_DATASET_ROWS
        ?? process.env.UNIFIED_MARKET_DATASET_LIMIT
        ?? '15000',
      10
    ) || 15_000
  )
);

export const unifiedUniformSamplingStride = (candidateRows: number, targetRows: number): number =>
  Math.max(1, Math.ceil(Math.max(0, candidateRows) / Math.max(1, targetRows)));

/**
 * Reserve a bounded part of every training dataset for the newest market
 * regime while retaining most rows for long-history replay.  The allocation
 * is deterministic and sums exactly to the requested budget, so a fresh
 * window cannot silently crowd historical regimes out of the dataset.
 */
export const unifiedTemporalWindowTargets = (
  targetRows: number,
  windowCount: number,
  recentShare = .30
): number[] => {
  const total = Math.max(1, Math.floor(targetRows));
  const count = Math.max(1, Math.min(total, Math.floor(windowCount)));
  if (count === 1) return [total];
  const share = clip(recentShare, .10, .50);
  const recent = Math.max(
    1,
    Math.min(total - (count - 1), Math.round(total * share))
  );
  const remaining = total - recent;
  const historicalCount = count - 1;
  const base = Math.floor(remaining / historicalCount);
  const remainder = remaining % historicalCount;
  return [
    recent,
    ...Array.from(
      { length: historicalCount },
      (_, index) => base + (index < remainder ? 1 : 0)
    )
  ];
};

export const unifiedHistoryWindowOffsets = (
  historyBars: number,
  windowBars: number,
  windowCount: number
): number[] => {
  const boundedHistory = Math.max(1, Math.floor(historyBars));
  const boundedWindow = Math.max(1, Math.min(boundedHistory, Math.floor(windowBars)));
  const boundedCount = Math.max(1, Math.floor(windowCount));
  const maximumOffset = Math.max(0, boundedHistory - boundedWindow);
  if (boundedCount === 1 || maximumOffset === 0) return [0];
  return [...new Set(Array.from(
    { length: boundedCount },
    (_, index) => Math.round(index * maximumOffset / (boundedCount - 1))
  ))];
};

/**
 * Place variable-sized replay windows across the deepest history available
 * without ever reusing one source candle in two windows.  A shallow symbol
 * cannot honestly satisfy a larger configured replay budget; in that case we
 * keep the largest prefix that fits and spread it over the complete stored
 * range instead of manufacturing duplicate observations.
 */
export const unifiedNonOverlappingHistoryWindowOffsets = (
  availableHistoryBars: number,
  requestedWindowBars: readonly number[]
): number[] => {
  const history = Math.max(1, Math.floor(availableHistoryBars));
  const sizes: number[] = [];
  let used = 0;
  for (const rawSize of requestedWindowBars) {
    const size = Math.max(1, Math.min(history, Math.floor(rawSize)));
    if (sizes.length > 0 && used + size > history) break;
    sizes.push(size);
    used += size;
    if (used >= history) break;
  }
  if (sizes.length <= 1) return [0];
  const slack = Math.max(0, history - used);
  let cumulativeSize = 0;
  return sizes.map((size, index) => {
    const offset = cumulativeSize
      + Math.round(index * slack / (sizes.length - 1));
    cumulativeSize += size;
    return offset;
  });
};

/**
 * Span every window over the history that is actually present for a symbol.
 * A configured backfill target can be much larger than today's stored range;
 * using the target directly would point most replay windows into empty space
 * and silently discard useful older observations while a backfill is running.
 */
export const unifiedEffectiveHistoryBars = (
  configuredHistoryBars: number,
  availableHistoryBars: number
): number => Math.max(
  1,
  Math.min(
    Math.max(1, Math.floor(configuredHistoryBars)),
    Math.max(1, Math.floor(availableHistoryBars))
  )
);

/**
 * Bound every higher-timeframe query to one sampled M1 window. Ninety-six
 * prior observations exceed the 81-bar maximum consumed by
 * multi-timeframe-state, while the span allowance keeps all candles that can
 * become visible as the decision clock moves through the window.
 */
export const unifiedContextQueryLimit = (
  timeframe: Exclude<UnifiedTimeframe, 'M1'>,
  windowStartMs: number,
  windowEndMs: number
): number => {
  const durationMs = Number.isFinite(windowStartMs) && Number.isFinite(windowEndMs)
    ? Math.max(0, windowEndMs - windowStartMs)
    : 0;
  const spanBars = Math.ceil(durationMs / timeframeMilliseconds[timeframe]);
  return Math.min(6_000, unifiedContextWarmupBars + spanBars + 2);
};

type Candle = {
  timestamp: Date;
  eventTime?: Date;
  availableTime?: Date;
  sourceTime?: Date;
  ingestionTime?: Date;
  processingTime?: Date;
  brokerTime?: Date | null;
  brokerTimeOffsetSeconds?: number | null;
  brokerSymbol?: string;
  brokerMetadataVersion?: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
  realVolume?: number | null;
  spread: number;
  qualityFlags?: string[];
};
type FeatureRow = { timestamp: Date; emaFast: number; emaSlow: number; rsi: number; atr: number; macd: number; macdSignal: number; bollingerUpper: number; bollingerMiddle: number; bollingerLower: number; volatility: number; trendStrength: number; regime: string; supportLevels: number[]; resistanceLevels: number[] };

const instant = (value: unknown): number | null => {
  if (value === null || value === undefined || value === '') return null;
  const parsed = value instanceof Date ? value : new Date(String(value));
  return Number.isFinite(parsed.getTime()) ? parsed.getTime() : null;
};
const normalizedFlags = (value: unknown): string[] => Array.isArray(value)
  ? [...new Set(value.filter((item): item is string => typeof item === 'string'))].sort()
  : [];

/**
 * Ignore ingestion/processing clocks when deciding whether a completed broker
 * candle changed. Those clocks naturally change on every polling cycle and
 * previously caused hundreds of identical candle writes plus a 2k-row
 * technical-feature rebuild every minute.
 */
export const persistedClosedCandleMatches = (
  persistedValue: unknown,
  incoming: Candle
): boolean => {
  const persisted = record(persistedValue);
  const numericFields: Array<keyof Candle> = [
    'open', 'high', 'low', 'close', 'tickVolume', 'realVolume', 'spread',
    'brokerTimeOffsetSeconds'
  ];
  if (numericFields.some((field) => {
    const left = persisted[field] === null || persisted[field] === undefined
      ? null
      : Number(persisted[field]);
    const right = incoming[field] === null || incoming[field] === undefined
      ? null
      : Number(incoming[field]);
    return left !== right;
  })) return false;
  const timeFields: Array<keyof Candle> = [
    'timestamp', 'eventTime', 'availableTime', 'sourceTime', 'brokerTime'
  ];
  if (timeFields.some((field) => instant(persisted[field]) !== instant(incoming[field]))) {
    return false;
  }
  if (String(persisted.brokerSymbol ?? '') !== String(incoming.brokerSymbol ?? '')) return false;
  if (String(persisted.brokerMetadataVersion ?? '') !== String(incoming.brokerMetadataVersion ?? '')) return false;
  return JSON.stringify(normalizedFlags(persisted.qualityFlags))
    === JSON.stringify(normalizedFlags(incoming.qualityFlags));
};

const technicalDatasetFeatureNames = [
  'rsi_centered',
  'atr_pct',
  'close_ema_fast_atr',
  'close_ema_slow_atr',
  'ema_spread_atr',
  'ema_fast_slope_4_atr',
  'macd_atr',
  'macd_histogram_atr',
  'bollinger_position',
  'bollinger_width_pct',
  'realized_volatility_20',
  'trend_strength_clipped',
  'log_return_1',
  'log_return_4',
  'log_return_16',
  'candle_body_atr',
  'candle_range_atr',
  'upper_wick_atr',
  'lower_wick_atr',
  'close_location',
  'volume_zscore_20',
  'volume_ratio_20',
  'spread_atr',
  'spread_pct',
  'support_distance_atr',
  'resistance_distance_atr',
  'hour_sin',
  'hour_cos',
  'weekday_sin',
  'weekday_cos',
  'session_asia',
  'session_london',
  'session_new_york',
  'session_london_new_york_overlap',
  'regime_trend',
  'regime_range',
  'regime_high_volatility',
  'regime_low_volatility',
  'atr_change_4',
  'rsi_change_4'
] as const;

const ema = (values: number[], period: number): number[] => {
  const output: number[] = [];
  const multiplier = 2 / (period + 1);
  let current = values[0] ?? 0;
  for (const value of values) { current = (value * multiplier) + (current * (1 - multiplier)); output.push(current); }
  return output;
};
const average = (values: number[]): number => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
const standardDeviation = (values: number[]): number => {
  if (values.length < 2) return 0;
  const mean = average(values);
  return Math.sqrt(average(values.map((value) => (value - mean) ** 2)));
};
const rolling = (values: number[], index: number, period: number): number[] => values.slice(Math.max(0, index - period + 1), index + 1);

const unifiedAtr = (candles: UnifiedCandle[], index: number, period = 14): number => {
  if (index < 0) return 0;
  const start = Math.max(0, index - period + 1);
  const ranges: number[] = [];
  for (let cursor = start; cursor <= index; cursor += 1) {
    const current = candles[cursor];
    const previous = candles[cursor - 1];
    const previousClose = previous ? finite(previous.close, finite(current.close)) : finite(current.close);
    ranges.push(Math.max(0, finite(current.high) - finite(current.low), Math.abs(finite(current.high) - previousClose), Math.abs(finite(current.low) - previousClose)));
  }
  return average(ranges);
};

const visibleUnifiedWindow = (
  candles: UnifiedCandle[],
  index: number,
  decisionAt: Date,
  timeframe: UnifiedTimeframe,
  limit: number
): UnifiedCandle[] => {
  const output: UnifiedCandle[] = [];
  const decisionMs = decisionAt.getTime();
  for (let cursor = index; cursor >= 0 && output.length < limit; cursor -= 1) {
    const candle = candles[cursor];
    const explicitAvailable = candle.availableTime === undefined
      ? Number.NaN
      : new Date(candle.availableTime).getTime();
    const availableAt = Number.isFinite(explicitAvailable)
      ? explicitAvailable
      : new Date(candle.timestamp).getTime() + timeframeMilliseconds[timeframe];
    if (Number.isFinite(availableAt) && availableAt <= decisionMs) output.push(candle);
  }
  return output.reverse();
};

const contiguousM1 = (series: UnifiedCandle[], startIndex: number, horizonBars: number): boolean => {
  for (let offset = 1; offset <= horizonBars; offset += 1) {
    const left = series[startIndex + offset - 1]; const right = series[startIndex + offset];
    if (!left || !right || new Date(String(right.timestamp)).getTime() - new Date(String(left.timestamp)).getTime() !== 60_000) return false;
  }
  return true;
};

export type ContiguousReactionWindow = {
  before: RecordDocument;
  one: RecordDocument;
  five: RecordDocument;
  fifteen: RecordDocument;
  sixty: RecordDocument;
  post: RecordDocument[];
};

/**
 * Select exact M1 horizons after a release. A missing minute invalidates the
 * whole reaction instead of silently turning (for example) a 7-minute candle
 * into the 5-minute label.
 */
export function contiguousReactionWindow(candles: RecordDocument[], releaseAt: Date): ContiguousReactionWindow | null {
  const releaseMs = releaseAt.getTime();
  if (!Number.isFinite(releaseMs)) return null;
  const orderedCandles = [...candles]
    .filter((candle) => Number.isFinite(new Date(candle.timestamp).getTime()) && finite(candle.close) > 0)
    .sort((left, right) => new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime());
  const before = [...orderedCandles].reverse().find((candle) => new Date(candle.timestamp).getTime() + 60_000 <= releaseMs);
  if (!before) return null;
  const beforeOpenMs = new Date(before.timestamp).getTime();
  const beforeCloseMs = beforeOpenMs + 60_000;
  if (releaseMs - beforeCloseMs > 60_000) return null;
  const firstPostOpenMs = beforeOpenMs + 60_000;
  const post = orderedCandles.filter((candle) => new Date(candle.timestamp).getTime() >= firstPostOpenMs).slice(0, 60);
  if (post.length < 60 || post.some((candle, index) => new Date(candle.timestamp).getTime() !== firstPostOpenMs + index * 60_000)) return null;
  return { before, one: post[0], five: post[4], fifteen: post[14], sixty: post[59], post };
}

const TECHNICAL_FEATURE_CAUSAL_WINDOW_BARS = 240;
export const TECHNICAL_FEATURE_SET_VERSION =
  'technical-features-v4-bounded-240' as const;

const calculateLatestFeature = (candles: Candle[]): FeatureRow | null => {
  if (!candles.length) return null;
  const closes = candles.map((candle) => candle.close);
  const ema20 = ema(closes, 20); const ema50 = ema(closes, 50); const ema12 = ema(closes, 12); const ema26 = ema(closes, 26);
  const macd = closes.map((_, index) => ema12[index] - ema26[index]); const macdSignal = ema(macd, 9);
  const trueRanges = candles.map((candle, index) => index === 0 ? candle.high - candle.low : Math.max(candle.high - candle.low, Math.abs(candle.high - closes[index - 1]), Math.abs(candle.low - closes[index - 1])));
  const gains = closes.map((close, index) => index === 0 ? 0 : Math.max(0, close - closes[index - 1]));
  const losses = closes.map((close, index) => index === 0 ? 0 : Math.max(0, closes[index - 1] - close));
  const index = candles.length - 1;
  const candle = candles[index];
  const atr = average(rolling(trueRanges, index, 14));
  const averageGain = average(rolling(gains, index, 14)); const averageLoss = average(rolling(losses, index, 14));
  const rsi = averageLoss === 0 ? 50 : 100 - (100 / (1 + (averageGain / averageLoss)));
  const closeWindow = rolling(closes, index, 20); const middle = average(closeWindow); const deviation = standardDeviation(closeWindow);
  const returns = closeWindow.slice(1).map((close, offset) => close / Math.max(closeWindow[offset], Number.EPSILON) - 1);
  const volatility = standardDeviation(returns);
  const trendStrength = atr > 0 ? Math.abs(ema20[index] - ema50[index]) / atr : 0;
  const rangeWindow = rolling(closes, index, 100);
  const regime = volatility > .002 ? 'high_volatility' : trendStrength > 1 ? 'trend' : volatility < .0004 ? 'low_volatility' : 'range';
  return {
    timestamp: candle.timestamp,
    emaFast: ema20[index], emaSlow: ema50[index], rsi, atr, macd: macd[index], macdSignal: macdSignal[index],
    bollingerUpper: middle + (2 * deviation), bollingerMiddle: middle, bollingerLower: middle - (2 * deviation),
    volatility, trendStrength, regime, supportLevels: [Math.min(...rangeWindow)], resistanceLevels: [Math.max(...rangeWindow)]
  };
};

/**
 * Every row has one explicit finite causal receptive field: current candle
 * plus at most 239 preceding candles. Recomputing a tail, a deep-backfill
 * page, or the same range in different HTTP slices is therefore numerically
 * identical and cannot inherit a hidden recursive EMA state from a page
 * boundary.
 */
const calculateFeatures = (candles: Candle[]): FeatureRow[] => candles.map(
  (_candle, index) => {
    const start = Math.max(0, index - TECHNICAL_FEATURE_CAUSAL_WINDOW_BARS + 1);
    const feature = calculateLatestFeature(candles.slice(start, index + 1));
    if (!feature) throw new Error('TECHNICAL_FEATURE_BOUNDED_WINDOW_EMPTY');
    return feature;
  }
);

export const yieldUnifiedDatasetConstructionRow = (): Promise<void> =>
  new Promise<void>((resolve) => setImmediate(resolve));

@Injectable()
export class ResearchService {
  private statusCache: {
    expiresAt: number;
    value: Record<string, unknown>;
  } | null = null;
  private statusInFlight: Promise<Record<string, unknown>> | null = null;
  private readonly unifiedDatasetBuilds = new SingleFlightTtlCache<
    Record<string, unknown>
  >({
    ttlMs: unifiedDatasetCacheTtlMs(),
    maxEntries: unifiedDatasetCacheMaxEntries()
  });

  constructor(
    @InjectModel('MarketCandle') private readonly candles: Model<RecordDocument>,
    @InjectModel('TechnicalFeature') private readonly features: Model<RecordDocument>,
    @InjectModel('NewsCluster') private readonly clusters: Model<RecordDocument>,
    @InjectModel('NewsReaction') private readonly reactions: Model<RecordDocument>,
    @InjectModel('EconomicEvent') private readonly economicEvents: Model<RecordDocument>,
    @InjectModel('EconomicEventReaction') private readonly economicReactions: Model<RecordDocument>,
    @InjectModel('BrokerSymbolMetadata') private readonly brokerMetadata: Model<RecordDocument>,
    @InjectModel('DatasetManifest') private readonly datasetManifests: Model<RecordDocument>,
    @InjectModel('MarketTick') private readonly ticks: Model<RecordDocument>,
    @Optional()
    @InjectModel('EconomicEventObservation')
    private readonly economicEventObservations?: Model<RecordDocument>
  ) {}

  async ingestBrokerSymbolMetadata(dto: IngestBrokerSymbolMetadataDto): Promise<Record<string, unknown>> {
    const ingestionTime = new Date();
    const writes = dto.symbols.map((item) => {
      const observedAt = new Date(item.observedAt);
      const payload = {
        metadataVersion: dto.metadataVersion,
        symbol: item.symbol,
        brokerSymbol: item.brokerSymbol,
        accountServer: item.accountServer,
        digits: item.digits,
        point: item.point,
        tickSize: item.tickSize,
        tickValue: item.tickValue,
        tickValueProfit: item.tickValueProfit ?? null,
        tickValueLoss: item.tickValueLoss ?? null,
        contractSize: item.contractSize,
        volumeMin: item.volumeMin,
        volumeMax: item.volumeMax,
        volumeStep: item.volumeStep,
        stopsLevel: item.stopsLevel,
        freezeLevel: item.freezeLevel,
        tradeMode: item.tradeMode,
        fillingMode: item.fillingMode,
        currencyBase: item.currencyBase ?? null,
        currencyProfit: item.currencyProfit ?? null,
        currencyMargin: item.currencyMargin ?? null,
        swapLong: item.swapLong ?? null,
        swapShort: item.swapShort ?? null,
        swapMode: item.swapMode ?? null,
        brokerTimeOffsetSeconds: item.brokerTimeOffsetSeconds
      };
      const metadataKey = stableContentHash(payload);
      return {
        updateOne: {
          filter: { metadataKey },
          update: {
            $setOnInsert: {
              metadataKey,
              ...payload,
              observedAt,
              availableTime: observedAt,
              ingestionTime,
              rawPayload: payload
            },
            $set: { lastObservedAt: ingestionTime }
          },
          upsert: true
        }
      };
    });
    const result = writes.length ? await this.brokerMetadata.bulkWrite(writes, { ordered: false }) : null;
    return {
      received: dto.symbols.length,
      metadataVersion: dto.metadataVersion,
      metadataInserted: result?.upsertedCount ?? 0,
      metadataMatched: result?.matchedCount ?? 0
    };
  }

  async ingestMarketCandles(dto: IngestMarketCandlesDto): Promise<Record<string, unknown>> {
    const ingestionTime = new Date();
    const uniqueCandles = new Map<number, Candle>();
    for (const candle of dto.candles) {
      const timestamp = new Date(candle.timestamp);
      if (!Number.isFinite(timestamp.getTime())) continue;
      const validationReasons = marketCandleValidationReasons(candle, dto.timeframe, ingestionTime);
      if (validationReasons.length) {
        throw new BadRequestException({
          error: 'INVALID_OR_UNCLOSED_MARKET_CANDLE',
          timestamp: candle.timestamp,
          reasons: validationReasons
        });
      }
      const pit = candlePointInTimeFields({
        timestamp,
        timeframe: dto.timeframe,
        sourceTime: candle.sourceTimestamp,
        availableTime: candle.availableAt,
        ingestionTime,
        processingTime: ingestionTime,
        brokerTime: candle.brokerTimestamp,
        brokerTimeOffsetSeconds: candle.brokerTimeOffsetSeconds
      });
      uniqueCandles.set(timestamp.getTime(), {
        timestamp,
        ...pit,
        brokerSymbol: candle.brokerSymbol,
        brokerMetadataVersion: dto.brokerMetadataVersion,
        open: candle.open,
        high: candle.high,
        low: candle.low,
        close: candle.close,
        tickVolume: candle.tickVolume,
        realVolume: typeof candle.realVolume === 'number' && Number.isFinite(candle.realVolume) ? candle.realVolume : null,
        spread: candle.spread,
        qualityFlags: [...new Set(candle.qualityFlags ?? [])]
      });
    }
    const candles = [...uniqueCandles.values()]
      .sort((left, right) => left.timestamp.getTime() - right.timestamp.getTime());
    if (!candles.length) return { received: 0, candlesUpserted: 0, featuresUpserted: 0 };
    const existingCandles = await this.candles.find({
      symbol: dto.symbol,
      timeframe: dto.timeframe,
      timestamp: { $in: candles.map((candle) => candle.timestamp) }
    }).lean() as RecordDocument[];
    const existingByTimestamp = new Map(existingCandles.map((candle) => [
      new Date(candle.timestamp).getTime(),
      candle
    ]));
    const changedCandles = candles.filter((candle) => {
      const existing = existingByTimestamp.get(candle.timestamp.getTime());
      return !existing || !persistedClosedCandleMatches(existing, candle);
    });
    if (!changedCandles.length) {
      return {
        received: candles.length,
        candlesUpserted: 0,
        candlesUpdated: 0,
        featureRows: 0,
        featuresUpserted: 0,
        featuresUpdated: 0,
        unchanged: candles.length
      };
    }
    const candleWrites = changedCandles.map((candle) => ({
      updateOne: {
        filter: { symbol: dto.symbol, timeframe: dto.timeframe, timestamp: candle.timestamp },
        update: {
          $set: {
            ...candle,
            symbol: dto.symbol,
            timeframe: dto.timeframe,
            timeframeDurationMs: timeframeDurationMs[dto.timeframe],
            isClosed: true,
            schemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION,
            source: 'MT5'
          }
        },
        upsert: true
      }
    }));
    const candleResult = await this.candles.bulkWrite(candleWrites, { ordered: false });
    if (dto.calculateFeatures === false) {
      return { received: candles.length, candlesUpserted: candleResult.upsertedCount, candlesUpdated: candleResult.modifiedCount, featureRows: 0, featuresUpserted: 0, featuresUpdated: 0, featuresSkipped: 'DEFERRED_REBUILD' };
    }
    // M1 is consumed by the opening-tick Fast Scalp pipeline.  Rebuilding a
    // 10k-row technical-feature history on every minute would waste memory;
    // the dedicated feature builder uses the raw candles without look-ahead.
    if (dto.timeframe.toUpperCase() === 'M1') {
      return { received: candles.length, candlesUpserted: candleResult.upsertedCount, candlesUpdated: candleResult.modifiedCount, featureRows: 0, featuresUpserted: 0, featuresUpdated: 0 };
    }
    // Do not rebuild an entire 10k-row feature history on every scheduler
    // tick.  Most syncs contain the same closed bars; if nothing changed,
    // the already persisted features are still valid.  When a live bar does
    // change, only a bounded tail is needed to recompute its rolling values.
    const configuredFeatureHistory = Math.max(TECHNICAL_WARMUP_BARS + 20, Number.parseInt(process.env.RESEARCH_FEATURE_HISTORY_LIMIT ?? '600', 10) || 600);
    const historyLimit = Math.min(2_000, Math.max(configuredFeatureHistory, candles.length + TECHNICAL_WARMUP_BARS));
    const historyDescending = await this.candles.find({ symbol: dto.symbol, timeframe: dto.timeframe }).sort({ timestamp: -1 }).limit(historyLimit).lean() as RecordDocument[];
    const history = historyDescending.reverse();
    const earliestChangedTimestamp = changedCandles[0].timestamp.getTime();
    const featureRows = calculateFeatures(history.map((candle): Candle => ({ timestamp: new Date(candle.timestamp), open: finite(candle.open), high: finite(candle.high), low: finite(candle.low), close: finite(candle.close), tickVolume: finite(candle.tickVolume), spread: finite(candle.spread) })))
      .filter((feature) => feature.timestamp.getTime() >= earliestChangedTimestamp);
    const historyByTimestamp = new Map(history.map((candle) => [new Date(candle.timestamp).getTime(), candle]));
    const featureWrites = featureRows.map((feature) => {
      const source = historyByTimestamp.get(feature.timestamp.getTime()) ?? {};
      return {
        updateOne: {
          filter: { symbol: dto.symbol, timeframe: dto.timeframe, timestamp: feature.timestamp },
          update: {
            $set: {
              symbol: dto.symbol,
              timeframe: dto.timeframe,
              ...feature,
              eventTime: source.eventTime ?? feature.timestamp,
              availableTime: source.availableTime ?? new Date(feature.timestamp.getTime() + timeframeDurationMs[dto.timeframe]),
              processingTime: new Date(),
              featureSetVersion: TECHNICAL_FEATURE_SET_VERSION,
              sourceObservationVersion: source.schemaVersion ?? 'legacy-market-observation',
              missingMask: {
                tickVolume: !(typeof source.tickVolume === 'number' && Number.isFinite(source.tickVolume)),
                realVolume: !(typeof source.realVolume === 'number' && Number.isFinite(source.realVolume)),
                spread: !(typeof source.spread === 'number' && Number.isFinite(source.spread))
              }
            }
          },
          upsert: true
        }
      };
    });
    const featureResult = featureWrites.length ? await this.features.bulkWrite(featureWrites, { ordered: false }) : null;
    return { received: candles.length, candlesUpserted: candleResult.upsertedCount, candlesUpdated: candleResult.modifiedCount, featureRows: featureRows.length, featuresUpserted: featureResult?.upsertedCount ?? 0, featuresUpdated: featureResult?.modifiedCount ?? 0 };
  }

  async ingestMarketTicks(dto: IngestMarketTicksDto): Promise<Record<string, unknown>> {
    const ingestionTime = new Date();
    const metadataRows = this.brokerMetadata?.find
      ? await this.brokerMetadata
        .find({ symbol: dto.symbol, availableTime: { $lte: ingestionTime } })
        .sort({ availableTime: 1, _id: 1 })
        .lean() as RecordDocument[]
      : [];
    const metadataTimeline = buildBrokerMetadataTimeline(metadataRows);
    const unique = new Map<string, {
      document: Record<string, unknown>;
      legacyTickKey: string;
      brokerSymbol: string | null;
    }>();
    for (const tick of dto.ticks) {
      const eventTime = new Date(tick.timestamp);
      if (!Number.isFinite(eventTime.getTime()) || !(tick.bid > 0) || !(tick.ask >= tick.bid)) continue;
      // A backfilled tick must use the point/digits vintage that already
      // existed at its event time. The batch ingestion clock and an explicit
      // current version are both future information for historical ticks.
      const metadata = brokerMetadataAsOf(metadataTimeline, eventTime);
      const point = finite(metadata?.point) > 0
        ? finite(metadata?.point)
        : pointSize(dto.symbol);
      const sourceTime = tick.sourceTimestamp ? new Date(tick.sourceTimestamp) : eventTime;
      const brokerTime = tick.brokerTimestamp ? new Date(tick.brokerTimestamp) : null;
      const spreadPrice = tick.ask - tick.bid;
      const brokerSymbol = typeof tick.brokerSymbol === 'string' && tick.brokerSymbol.trim()
        ? tick.brokerSymbol.trim()
        : typeof metadata?.brokerSymbol === 'string' && metadata.brokerSymbol.trim()
          ? metadata.brokerSymbol.trim()
          : null;
      const legacyTickKey = stableContentHash({
        symbol: dto.symbol,
        eventTime: eventTime.toISOString(),
        bid: tick.bid,
        ask: tick.ask,
        last: tick.last ?? null,
        flags: tick.flags ?? null
      });
      const tickKey = marketTickIdentityKey({
        symbol: dto.symbol,
        brokerSymbol,
        accountServer: typeof metadata?.accountServer === 'string'
          ? metadata.accountServer
          : null,
        eventTime: eventTime.toISOString(),
        bid: tick.bid,
        ask: tick.ask,
        last: tick.last ?? null,
        flags: tick.flags ?? null
      });
      unique.set(tickKey, { document: {
        tickKey,
        symbol: dto.symbol,
        captureMode: dto.captureMode ?? 'history',
        brokerSymbol,
        timestamp: eventTime,
        eventTime,
        availableTime: eventTime,
        sourceTime: Number.isFinite(sourceTime.getTime()) ? sourceTime : eventTime,
        ingestionTime,
        processingTime: ingestionTime,
        brokerTime: brokerTime && Number.isFinite(brokerTime.getTime()) ? brokerTime : null,
        brokerTimeOffsetSeconds: tick.brokerTimeOffsetSeconds ?? metadata?.brokerTimeOffsetSeconds ?? null,
        bid: tick.bid,
        ask: tick.ask,
        last: typeof tick.last === 'number' && Number.isFinite(tick.last) ? tick.last : null,
        volume: typeof tick.volume === 'number' && Number.isFinite(tick.volume) ? tick.volume : null,
        volumeReal: typeof tick.volumeReal === 'number' && Number.isFinite(tick.volumeReal) ? tick.volumeReal : null,
        flags: tick.flags ?? null,
        tickCount: 1,
        spreadPrice,
        spreadPoints: point > 0 ? spreadPrice / point : null,
        qualityFlags: [MARKET_TICK_IDENTITY_VERSION],
        schemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION,
        brokerMetadataVersion: metadata?.metadataVersion ?? 'fallback-symbol-convention-v1',
        source: 'MT5'
      }, legacyTickKey, brokerSymbol });
    }
    const writes = [...unique.values()].map(({ document, legacyTickKey, brokerSymbol }) => ({
      updateOne: {
        // Same-broker legacy rows remain idempotent without guessing a
        // migration. A legacy hash belonging to another broker does not
        // suppress the broker-qualified v2 observation.
        filter: {
          $or: [
            { tickKey: document.tickKey },
            { tickKey: legacyTickKey, brokerSymbol }
          ]
        },
        update: { $setOnInsert: document },
        upsert: true
      }
    }));
    let result: Awaited<ReturnType<typeof this.ticks.bulkWrite>> | null = null;
    let duplicatesIgnored = 0;
    if (writes.length) {
      try {
        result = await this.ticks.bulkWrite(writes, { ordered: false });
      } catch (error) {
        // Two upserts resolving to the same tickKey race on the unique index:
        // both see no match, both insert, and the loser raises E11000 even
        // though the row it wanted now exists. Ingestion is idempotent, so that
        // is the intended end state. Only a non-duplicate failure is real.
        const writeErrors = (error as {
          writeErrors?: Array<{ code?: number; err?: { code?: number } }>;
        })?.writeErrors ?? [];
        const everyErrorIsDuplicate = writeErrors.length > 0
          && writeErrors.every((entry) => (entry?.err?.code ?? entry?.code) === 11000);
        if (!everyErrorIsDuplicate) throw error;
        duplicatesIgnored = writeErrors.length;
        result = (error as { result?: typeof result })?.result ?? null;
      }
    }
    return {
      received: dto.ticks.length,
      accepted: writes.length,
      ticksInserted: result?.upsertedCount ?? 0,
      ticksMatched: result?.matchedCount ?? 0,
      ticksAlreadyPresent: duplicatesIgnored,
      schemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION
    };
  }

  async marketTickCursor(rawSymbol: string): Promise<Record<string, unknown>> {
    const symbol = rawSymbol.trim().toUpperCase();
    if (!trackedSymbols.includes(symbol)) throw new BadRequestException('UNSUPPORTED_RESEARCH_SYMBOL');
    const latest = this.ticks?.findOne
      ? await this.ticks.findOne({
        symbol,
        captureMode: { $ne: 'live_snapshot' }
      }).sort({ eventTime: -1 }).lean() as RecordDocument | null
      : null;
    return {
      symbol,
      latestTickAt: latest?.eventTime ?? null,
      cursorSource: 'PERSISTED_HISTORICAL_MARKET_TICK_EVENT_TIME',
      cursorDurable: true
    };
  }

  async rebuildTechnicalFeatures(dto: RebuildTechnicalFeaturesDto): Promise<Record<string, unknown>> {
    const symbol = dto.symbol.toUpperCase();
    const timeframe = dto.timeframe.toUpperCase();
    const historyLimit = Math.min(
      2_000_000,
      Math.max(TECHNICAL_WARMUP_BARS + 20, dto.historyLimit ?? 20_000)
    );
    const pageLimit = clip(dto.pageLimit ?? 2_000, 100, 5_000);
    const emptyResult = (
      skipped?: string
    ): Record<string, unknown> => ({
      contractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
      symbol,
      timeframe,
      historyLimit,
      pageLimit,
      rangeStartTimestamp: null,
      rangeEndTimestamp: null,
      requestCursorTimestamp: null,
      nextCursorTimestamp: null,
      candlesTarget: 0,
      processedCandles: 0,
      candlesRead: 0,
      featureRows: 0,
      featuresUpserted: 0,
      featuresUpdated: 0,
      chunksWritten: 0,
      complete: true,
      ...(skipped ? { skipped } : {})
    });
    if (timeframe === 'M1') {
      return emptyResult('M1_FEATURES_SKIPPED');
    }

    const suppliedStart = dto.rangeStartTimestamp;
    const suppliedEnd = dto.rangeEndTimestamp;
    const suppliedCursor = dto.cursorTimestamp;
    if ((suppliedStart === undefined) !== (suppliedEnd === undefined)) {
      throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_RANGE_INCOMPLETE');
    }
    if (suppliedCursor !== undefined && suppliedStart === undefined) {
      throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_CURSOR_WITHOUT_RANGE');
    }

    let rangeStartTimestamp: Date;
    let rangeEndTimestamp: Date;
    let candlesTarget: number;
    if (suppliedStart === undefined) {
      const totalAvailable = await this.candles.countDocuments({ symbol, timeframe });
      candlesTarget = Math.min(historyLimit, totalAvailable);
      if (candlesTarget === 0) return emptyResult();
      const newestIncluded = await this.candles
        .findOne({ symbol, timeframe })
        .sort({ timestamp: -1 })
        .skip(0)
        .lean() as RecordDocument | null;
      const oldestIncluded = await this.candles
        .findOne({ symbol, timeframe })
        .sort({ timestamp: -1 })
        .skip(candlesTarget - 1)
        .lean() as RecordDocument | null;
      rangeStartTimestamp = new Date(oldestIncluded?.timestamp);
      rangeEndTimestamp = new Date(newestIncluded?.timestamp);
    } else {
      rangeStartTimestamp = new Date(suppliedStart);
      rangeEndTimestamp = new Date(suppliedEnd!);
      if (
        !Number.isFinite(rangeStartTimestamp.getTime())
        || !Number.isFinite(rangeEndTimestamp.getTime())
        || rangeStartTimestamp.getTime() > rangeEndTimestamp.getTime()
      ) throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_RANGE_INVALID');
      candlesTarget = await this.candles.countDocuments({
        symbol,
        timeframe,
        timestamp: { $gte: rangeStartTimestamp, $lte: rangeEndTimestamp }
      });
      if (
        dto.expectedCandlesTarget !== undefined
        && dto.expectedCandlesTarget !== candlesTarget
      ) throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_TARGET_CHANGED');
      if (candlesTarget > historyLimit) {
        throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_RANGE_EXCEEDS_HISTORY_LIMIT');
      }
    }
    if (
      !Number.isFinite(rangeStartTimestamp.getTime())
      || !Number.isFinite(rangeEndTimestamp.getTime())
    ) throw new Error('TECHNICAL_FEATURE_REBUILD_RANGE_UNAVAILABLE');
    if (
      dto.expectedCandlesTarget !== undefined
      && dto.expectedCandlesTarget !== candlesTarget
    ) throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_TARGET_CHANGED');

    const processedCandles = Math.max(0, Math.trunc(dto.processedCandles ?? 0));
    const cursorTimestamp = suppliedCursor === undefined
      ? null
      : new Date(suppliedCursor);
    if (cursorTimestamp === null && processedCandles !== 0) {
      throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_PROGRESS_WITHOUT_CURSOR');
    }
    if (cursorTimestamp !== null) {
      if (
        !Number.isFinite(cursorTimestamp.getTime())
        || cursorTimestamp.getTime() < rangeStartTimestamp.getTime()
        || cursorTimestamp.getTime() > rangeEndTimestamp.getTime()
      ) throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_CURSOR_OUT_OF_RANGE');
      const persistedProcessed = await this.candles.countDocuments({
        symbol,
        timeframe,
        timestamp: {
          $gte: rangeStartTimestamp,
          $lte: cursorTimestamp
        }
      });
      if (persistedProcessed !== processedCandles) {
        throw new BadRequestException('TECHNICAL_FEATURE_REBUILD_CURSOR_COUNT_MISMATCH');
      }
    }

    const pageTimestampFilter = cursorTimestamp === null
      ? { $gte: rangeStartTimestamp, $lte: rangeEndTimestamp }
      : { $gt: cursorTimestamp, $lte: rangeEndTimestamp };
    const pageCandidates = await this.candles
      .find({ symbol, timeframe, timestamp: pageTimestampFilter })
      .sort({ timestamp: 1 })
      .limit(pageLimit + 1)
      .lean() as RecordDocument[];
    const hasMore = pageCandidates.length > pageLimit;
    const page = pageCandidates.slice(0, pageLimit);
    if (!page.length && processedCandles !== candlesTarget) {
      throw new Error('TECHNICAL_FEATURE_REBUILD_NO_PROGRESS');
    }

    const carryBars = Math.max(TECHNICAL_WARMUP_BARS, 240);
    const firstPageTimestamp = page.length
      ? new Date(page[0]?.timestamp)
      : null;
    // The first page also needs causal warm-up from candles immediately before
    // the fixed rebuild range. Those rows are context only: they are never
    // counted as processed and are never written by this slice.
    const carryDescending = firstPageTimestamp === null
      ? []
      : await this.candles
        .find({
          symbol,
          timeframe,
          timestamp: {
            $lt: firstPageTimestamp
          }
        })
        .sort({ timestamp: -1 })
        .limit(carryBars)
        .lean() as RecordDocument[];
    const carry = [...carryDescending].reverse();
    const combined = [...carry, ...page];
    const calculated = calculateFeatures(
      combined.map((candle): Candle => ({
        timestamp: new Date(candle.timestamp),
        open: finite(candle.open),
        high: finite(candle.high),
        low: finite(candle.low),
        close: finite(candle.close),
        tickVolume: finite(candle.tickVolume),
        spread: finite(candle.spread)
      }))
    ).slice(carry.length);
    if (calculated.length !== page.length) {
      throw new Error('TECHNICAL_FEATURE_REBUILD_FEATURE_COUNT_MISMATCH');
    }
    const pageByTimestamp = new Map(
      page.map((candle) => [new Date(candle.timestamp).getTime(), candle])
    );
    const writeChunkSize = 500;
    let featuresUpserted = 0;
    let featuresUpdated = 0;
    let chunksWritten = 0;
    for (let offset = 0; offset < calculated.length; offset += writeChunkSize) {
      const writes = calculated
        .slice(offset, offset + writeChunkSize)
        .map((feature) => {
          const source = pageByTimestamp.get(feature.timestamp.getTime()) ?? {};
          return {
            updateOne: {
              filter: { symbol, timeframe, timestamp: feature.timestamp },
              update: {
                $set: {
                  symbol,
                  timeframe,
                  ...feature,
                  eventTime: source.eventTime ?? feature.timestamp,
                  availableTime: source.availableTime
                    ?? new Date(
                      feature.timestamp.getTime()
                      + timeframeDurationMs[dto.timeframe]
                    ),
                  processingTime: new Date(),
                  featureSetVersion: TECHNICAL_FEATURE_SET_VERSION,
                  sourceObservationVersion:
                    source.schemaVersion ?? 'legacy-market-observation',
                  missingMask: {
                    tickVolume: !(
                      typeof source.tickVolume === 'number'
                      && Number.isFinite(source.tickVolume)
                    ),
                    realVolume: !(
                      typeof source.realVolume === 'number'
                      && Number.isFinite(source.realVolume)
                    ),
                    spread: !(
                      typeof source.spread === 'number'
                      && Number.isFinite(source.spread)
                    )
                  }
                }
              },
              upsert: true
            }
          };
        });
      const result = await this.features.bulkWrite(writes, { ordered: false });
      featuresUpserted += result.upsertedCount ?? 0;
      featuresUpdated += result.modifiedCount ?? 0;
      chunksWritten += 1;
    }

    const nextCursor = page.length
      ? new Date(page.at(-1)?.timestamp)
      : cursorTimestamp;
    const nextProcessedCandles = processedCandles + page.length;
    if (nextProcessedCandles > candlesTarget) {
      throw new Error('TECHNICAL_FEATURE_REBUILD_PROCESSED_COUNT_OVERFLOW');
    }
    const complete = nextProcessedCandles === candlesTarget && !hasMore;
    if (!complete && (page.length === 0 || nextProcessedCandles >= candlesTarget)) {
      throw new Error('TECHNICAL_FEATURE_REBUILD_COMPLETION_CONTRACT_INVALID');
    }
    return {
      contractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
      symbol,
      timeframe,
      historyLimit,
      pageLimit,
      rangeStartTimestamp: rangeStartTimestamp.toISOString(),
      rangeEndTimestamp: rangeEndTimestamp.toISOString(),
      requestCursorTimestamp: cursorTimestamp?.toISOString() ?? null,
      nextCursorTimestamp: nextCursor?.toISOString() ?? null,
      candlesTarget,
      processedCandles: nextProcessedCandles,
      candlesRead: page.length,
      featureRows: calculated.length,
      featuresUpserted,
      featuresUpdated,
      chunksWritten,
      complete,
      carryBars,
      chunkSafe: true,
      resumeSafe: true
    };
  }

  async labelNewsReactions(limit: number): Promise<Record<string, unknown>> {
    // A candle timestamp is its open time. Waiting beyond the four-hour target
    // prevents treating the still-forming target candle as a completed outcome.
    const cutoff = new Date(Date.now() - (4 * 60 * 60 * 1000) - M15_MS - NEWS_CANDLE_TOLERANCE_MS);
    const clusters = await this.clusters.find({ lastSeenAt: { $lte: cutoff } }).sort({ lastSeenAt: -1 }).limit(limit).lean() as RecordDocument[];
    let labeled = 0; let waitingForCandles = 0; let existing = 0;
    for (const cluster of clusters) {
      const eventAt = new Date(cluster.lastSeenAt);
      if (Number.isNaN(eventAt.getTime())) continue;
      const expected = record(cluster.expectedBias);
      for (const symbol of (Array.isArray(cluster.affectedSymbols) ? cluster.affectedSymbols : []).filter((value: unknown): value is string => trackedSymbols.includes(String(value)))) {
        const reactionKey = `${String(cluster._id)}:${symbol}:M15`;
        // Recompute old records once found so labels created by the previous
        // enclosing-candle lookup are corrected instead of remaining leaked.
        if (await this.reactions.exists({ reactionKey })) existing += 1;

        // Only use a bar that had fully closed before the publication time. A
        // `$lte: eventAt` lookup leaks the post-event part of the enclosing bar.
        const latestAllowedPreOpen = new Date(eventAt.getTime() - M15_MS);
        const earliestAllowedPreOpen = new Date(latestAllowedPreOpen.getTime() - NEWS_CANDLE_TOLERANCE_MS);
        const before = await this.candles.findOne({
          symbol,
          timeframe: 'M15',
          timestamp: { $gte: earliestAllowedPreOpen, $lte: latestAllowedPreOpen }
        }).sort({ timestamp: -1 }).lean();
        if (!before) { waitingForCandles += 1; continue; }

        const afterAt = (horizonMs: number): Promise<RecordDocument | null> => {
          const targetCloseAt = eventAt.getTime() + horizonMs;
          const earliestOpen = new Date(targetCloseAt - M15_MS);
          const latestOpen = new Date(targetCloseAt + NEWS_CANDLE_TOLERANCE_MS - M15_MS);
          return this.candles.findOne({
            symbol,
            timeframe: 'M15',
            timestamp: { $gte: earliestOpen, $lte: latestOpen }
          }).sort({ timestamp: 1 }).lean() as unknown as Promise<RecordDocument | null>;
        };
        const [after15, after1h, after4h, feature] = await Promise.all([
          afterAt(M15_MS),
          afterAt(4 * M15_MS),
          afterAt(16 * M15_MS),
          // Match the feature row to the exact pre-event candle. This guarantees
          // every technical input was knowable at the event timestamp.
          this.features.findOne({ symbol, timeframe: 'M15', timestamp: new Date(before.timestamp) }).lean()
        ]);
        if (!before || !after15 || !after1h || !after4h || !feature) { waitingForCandles += 1; continue; }
        const prePrice = finite(before.close);
        if (prePrice <= 0) { waitingForCandles += 1; continue; }
        const technical = record(feature);
        const vector = [
          finite(technical.rsi) / 100,
          finite(technical.atr) / prePrice,
          (finite(technical.emaFast) - finite(technical.emaSlow)) / prePrice,
          finite(technical.macd) / prePrice,
          finite(technical.volatility),
          finite(technical.trendStrength),
          finite(cluster.confidence),
          impactScore(cluster.impactLevel),
          Math.min(1, finite(cluster.sourceCount) / 10),
          biasScore(expected[symbol]),
          cluster.conflicting === true ? 1 : 0
        ];
        const return15m = (finite(after15.close) / prePrice) - 1;
        const return1h = (finite(after1h.close) / prePrice) - 1;
        const return4h = (finite(after4h.close) / prePrice) - 1;
        const expectedDirection = biasScore(expected[symbol]);
        await this.reactions.updateOne({ reactionKey }, { $set: { reactionKey, clusterId: cluster._id, symbol, timeframe: 'M15', eventAt, prePrice, return15m, return1h, return4h, actualDirection1h: return1h > 0 ? 1 : return1h < 0 ? -1 : 0, expectedBias: expected[symbol] ?? 'unknown', biasAligned: expectedDirection !== 0 && Math.sign(return1h) === expectedDirection, confidence: finite(cluster.confidence), impactLevel: cluster.impactLevel, sourceCount: finite(cluster.sourceCount), conflicting: cluster.conflicting === true, featureVector: vector, featureNames: ['rsi_norm', 'atr_norm', 'ema_spread_norm', 'macd_norm', 'volatility', 'trend_strength', 'news_confidence', 'impact_score', 'source_count_norm', 'expected_bias', 'conflicting'] , labeledAt: new Date() } }, { upsert: true });
        labeled += 1;
      }
    }
    return { clustersReviewed: clusters.length, labeled, waitingForCandles, existing };
  }

  async newsReactionDataset(limit: number): Promise<Record<string, unknown>> {
    const rows = await this.reactions.find({ featureVector: { $exists: true } }).sort({ eventAt: 1 }).limit(limit).lean() as RecordDocument[];
    return { generatedAt: new Date().toISOString(), featureNames: rows[0]?.featureNames ?? [], rows: rows.map((reaction) => ({ reactionId: String(reaction._id), timestamp: new Date(reaction.eventAt).toISOString(), symbol: reaction.symbol, features: reaction.featureVector ?? [], labelUp1h: finite(reaction.return1h) > 0 ? 1 : 0, return1h: finite(reaction.return1h), biasAligned: reaction.biasAligned === true })) };
  }

  async technicalDirectionDataset(limit: number, includeUnlabeled = false, requestedSymbol?: string): Promise<Record<string, unknown>> {
    const selectedSymbols = requestedSymbol && trackedSymbols.includes(requestedSymbol.toUpperCase()) ? [requestedSymbol.toUpperCase()] : trackedSymbols;
    const perSymbolHistory = Math.min(20_000, Math.ceil(limit / selectedSymbols.length) + TECHNICAL_WARMUP_BARS + 8);
    const candleGroups = await Promise.all(selectedSymbols.map(async (selectedSymbol) => {
      const descending = await this.candles.find({ timeframe: 'M15', symbol: selectedSymbol }).sort({ timestamp: -1 }).limit(perSymbolHistory).lean() as RecordDocument[];
      return descending.reverse();
    }));
    const candles = candleGroups.flat();
    const times = candles.map((candle) => new Date(candle.timestamp).getTime()).filter(Number.isFinite);
    const oldest = times.length ? new Date(Math.min(...times)) : new Date(0);
    const newest = times.length ? new Date(Math.max(...times)) : new Date();
    const eventPadding = 4 * 60 * 60 * 1000;
    const h1HistoryStart = new Date(Math.max(0, oldest.getTime() - (6 * H1_MILLISECONDS)));
    const [features, h1Candles, h1Features, economicEvents] = await Promise.all([
      this.features.find({ timeframe: 'M15', symbol: { $in: selectedSymbols }, timestamp: { $gte: oldest } }).lean() as Promise<RecordDocument[]>,
      this.candles.find({ timeframe: 'H1', symbol: { $in: selectedSymbols }, timestamp: { $gte: h1HistoryStart, $lte: newest } }).lean() as Promise<RecordDocument[]>,
      this.features.find({ timeframe: 'H1', symbol: { $in: selectedSymbols }, timestamp: { $gte: h1HistoryStart, $lte: newest } }).lean() as Promise<RecordDocument[]>,
      this.economicEvents.find({ source: 'FOREX_FACTORY', currency: { $in: ['USD', 'EUR', 'GBP', 'JPY'] }, scheduledAt: { $gte: new Date(oldest.getTime() - eventPadding), $lte: new Date(newest.getTime() + eventPadding) } }).sort({ scheduledAt: 1 }).lean() as Promise<RecordDocument[]>
    ]);
    const byFeatureKey = new Map(features.map((feature) => [`${feature.symbol}:${new Date(feature.timestamp).getTime()}`, feature]));
    const h1CandlesBySymbol = new Map<string, RecordDocument[]>();
    const h1FeaturesBySymbol = new Map<string, RecordDocument[]>();
    for (const candle of h1Candles) {
      const symbol = String(candle.symbol);
      const group = h1CandlesBySymbol.get(symbol);
      if (group) group.push(candle);
      else h1CandlesBySymbol.set(symbol, [candle]);
    }
    for (const feature of h1Features) {
      const symbol = String(feature.symbol);
      const group = h1FeaturesBySymbol.get(symbol);
      if (group) group.push(feature);
      else h1FeaturesBySymbol.set(symbol, [feature]);
    }
    const h1ContextBySymbol = new Map<string, H1ContextPoint[]>();
    for (const symbol of selectedSymbols) {
      h1ContextBySymbol.set(symbol, createH1ContextSeries(h1CandlesBySymbol.get(symbol) ?? [], h1FeaturesBySymbol.get(symbol) ?? []));
    }
    const grouped = new Map<string, RecordDocument[]>();
    for (const candle of candles) {
      const symbol = String(candle.symbol);
      const series = grouped.get(symbol);
      if (series) series.push(candle);
      else grouped.set(symbol, [candle]);
    }
    const rows: Array<Record<string, unknown>> = [];
    const currentM15Open = Math.floor(Date.now() / M15_MS) * M15_MS;
    for (const [symbol, series] of grouped) {
      // Prefix sums make rolling volume statistics O(1) per row. Grouping also
      // uses push above, avoiding the previous quadratic array-copy pattern.
      const volumePrefix = new Array<number>(series.length + 1).fill(0);
      const volumeSquarePrefix = new Array<number>(series.length + 1).fill(0);
      for (let index = 0; index < series.length; index += 1) {
        const volume = Math.max(0, finite(series[index].tickVolume));
        volumePrefix[index + 1] = volumePrefix[index] + volume;
        volumeSquarePrefix[index + 1] = volumeSquarePrefix[index] + (volume ** 2);
      }

      for (let index = TECHNICAL_WARMUP_BARS; index < series.length; index += 1) {
        const current = series[index];
        const currentTimestamp = new Date(current.timestamp).getTime();
        if (!Number.isFinite(currentTimestamp)) continue;
        if (currentTimestamp >= currentM15Open) continue;
        const futureBars = series.slice(index + 1, index + 5);
        const hasFullHorizon = futureBars.length === 4;
        if (!hasFullHorizon && !includeUnlabeled) continue;
        // Reject market gaps and the currently forming candle. A four-bar label
        // must represent exactly one elapsed M15 hour, not "the fourth row later".
        const contiguous = hasFullHorizon && futureBars.every((bar, offset) => new Date(bar.timestamp).getTime() === currentTimestamp + ((offset + 1) * M15_MS));
        const lastFutureTimestamp = hasFullHorizon ? new Date(futureBars[3].timestamp).getTime() : Number.NaN;
        if (hasFullHorizon && (!contiguous || lastFutureTimestamp >= currentM15Open)) {
          if (!includeUnlabeled) continue;
        }
        const price = finite(current.close);
        const feature = byFeatureKey.get(`${symbol}:${new Date(current.timestamp).getTime()}`);
        const previousFeature = byFeatureKey.get(`${symbol}:${new Date(series[index - 4].timestamp).getTime()}`);
        if (!feature || !previousFeature || price <= 0) continue;

        const atr = finite(feature.atr);
        if (atr <= Number.EPSILON) continue;
        const open = finite(current.open);
        const high = finite(current.high);
        const low = finite(current.low);
        const range = Math.max(0, high - low);
        const bodyTop = Math.max(open, price);
        const bodyBottom = Math.min(open, price);
        const emaFast = finite(feature.emaFast);
        const emaSlow = finite(feature.emaSlow);
        const bollingerUpper = finite(feature.bollingerUpper);
        const bollingerLower = finite(feature.bollingerLower);
        const bollingerWidth = Math.max(0, bollingerUpper - bollingerLower);
        const support = Array.isArray(feature.supportLevels) ? finite(feature.supportLevels[0], price) : price;
        const resistance = Array.isArray(feature.resistanceLevels) ? finite(feature.resistanceLevels[0], price) : price;
        const spreadPrice = spreadInPrice(symbol, finite(current.spread));
        const decisionAt = new Date(currentTimestamp + M15_MS);
        const hour = decisionAt.getUTCHours() + (decisionAt.getUTCMinutes() / 60);
        const weekday = decisionAt.getUTCDay();
        const hourRadians = 2 * Math.PI * hour / 24;
        const weekdayRadians = 2 * Math.PI * weekday / 7;
        const h1Context = buildH1ContextFeatures(decisionAt, h1ContextBySymbol.get(symbol) ?? []);
        if (!h1Context) continue;
        const volumeWindowStart = Math.max(0, index - 19);
        const volumeCount = index - volumeWindowStart + 1;
        const volumeSum = volumePrefix[index + 1] - volumePrefix[volumeWindowStart];
        const volumeSquareSum = volumeSquarePrefix[index + 1] - volumeSquarePrefix[volumeWindowStart];
        const volumeMean = volumeSum / volumeCount;
        const volumeVariance = Math.max(0, (volumeSquareSum / volumeCount) - (volumeMean ** 2));
        const volumeDeviation = Math.sqrt(volumeVariance);
        const currentVolume = Math.max(0, finite(current.tickVolume));
        const closeAt = (offset: number): number => finite(series[index - offset]?.close, price);
        const logReturn = (offset: number): number => {
          const previousClose = closeAt(offset);
          return previousClose > 0 ? Math.log(price / previousClose) : 0;
        };
        const regime = String(feature.regime ?? '');
        const forexFactory = buildForexFactoryFeatures(symbol, decisionAt, economicEvents);
        const vector = [
          (finite(feature.rsi) - 50) / 50,
          safeRatio(atr, price),
          safeRatio(price - emaFast, atr),
          safeRatio(price - emaSlow, atr),
          safeRatio(emaFast - emaSlow, atr),
          safeRatio(emaFast - finite(previousFeature.emaFast), atr),
          safeRatio(finite(feature.macd), atr),
          safeRatio(finite(feature.macd) - finite(feature.macdSignal), atr),
          bollingerWidth > Number.EPSILON ? clip((price - bollingerLower) / bollingerWidth, -1, 2) : .5,
          safeRatio(bollingerWidth, price),
          finite(feature.volatility),
          clip(finite(feature.trendStrength), 0, 10),
          logReturn(1),
          logReturn(4),
          logReturn(16),
          safeRatio(price - open, atr),
          safeRatio(range, atr),
          safeRatio(Math.max(0, high - bodyTop), atr),
          safeRatio(Math.max(0, bodyBottom - low), atr),
          range > Number.EPSILON ? clip((price - low) / range, 0, 1) : .5,
          volumeDeviation > Number.EPSILON ? clip((currentVolume - volumeMean) / volumeDeviation, -10, 10) : 0,
          safeRatio(currentVolume, volumeMean),
          safeRatio(spreadPrice, atr),
          safeRatio(spreadPrice, price),
          safeRatio(price - support, atr),
          safeRatio(resistance - price, atr),
          Math.sin(hourRadians),
          Math.cos(hourRadians),
          Math.sin(weekdayRadians),
          Math.cos(weekdayRadians),
          hour >= 0 && hour < 8 ? 1 : 0,
          hour >= 7 && hour < 16 ? 1 : 0,
          hour >= 13 && hour < 22 ? 1 : 0,
          hour >= 13 && hour < 16 ? 1 : 0,
          regime === 'trend' ? 1 : 0,
          regime === 'range' ? 1 : 0,
          regime === 'high_volatility' ? 1 : 0,
          regime === 'low_volatility' ? 1 : 0,
          safeRatio(atr - finite(previousFeature.atr), Math.max(finite(previousFeature.atr), Number.EPSILON)),
          (finite(feature.rsi) - finite(previousFeature.rsi)) / 100,
          ...h1Context.features,
          ...forexFactory.features
        ];
        if (vector.some((value) => !Number.isFinite(value))) continue;

        if (!hasFullHorizon || !contiguous || lastFutureTimestamp >= currentM15Open) {
          rows.push({
            timestamp: decisionAt.toISOString(),
            candleTimestamp: new Date(currentTimestamp).toISOString(),
            labelEndTimestamp: null,
            barrierHitAt: null,
            symbol,
            price,
            atr,
            spreadPoints: finite(current.spread),
            candle: { open, high, low, close: price },
            features: vector,
            label: null,
            labelDirection: null,
            labelUp1h: null,
            return1h: null,
            rawReturn1h: null,
            estimatedTotalCostReturn: safeRatio(spreadPrice, price) + Math.max(safeRatio(spreadPrice, price) * .15, safeRatio(atr, price) * .02),
            higherTimeframeContext: { timeframe: 'H1', candleTimestamp: h1Context.candleTimestamp, closedAt: h1Context.closedAt },
            isNewsBlackout: forexFactory.blackout,
            forexFactoryContext: { relevantEventCount: forexFactory.relevantEventCount, nextHighMinutes: forexFactory.nextHighMinutes, latestReleasedAt: forexFactory.latestReleasedAt },
            inferenceOnly: true
          });
          continue;
        }

        const future = futureBars[3];
        const rawReturn1h = (finite(future.close) / price) - 1;
        // The spread is paid once across a round trip. A small slippage buffer
        // prevents training the model on moves that disappear in execution.
        const spreadCostReturn = safeRatio(spreadPrice, price);
        const slippageBufferReturn = Math.max(spreadCostReturn * .15, safeRatio(atr, price) * .02);
        const totalCostReturn = spreadCostReturn + slippageBufferReturn;
        const barrierDistance = Math.max(atr * .35, spreadPrice * 1.5);
        const upperBarrier = price + barrierDistance;
        const lowerBarrier = price - barrierDistance;
        let label: -1 | 0 | 1 = 0;
        let barrier: 'upper' | 'lower' | 'ambiguous' | 'none' = 'none';
        let barrierHitAt: string | null = null;
        for (const bar of futureBars) {
          const hitUpper = finite(bar.high) >= upperBarrier;
          const hitLower = finite(bar.low) <= lowerBarrier;
          if (!hitUpper && !hitLower) continue;
          barrierHitAt = new Date(new Date(bar.timestamp).getTime() + M15_MS).toISOString();
          if (hitUpper && hitLower) { barrier = 'ambiguous'; label = 0; }
          else if (hitUpper) { barrier = 'upper'; label = 1; }
          else { barrier = 'lower'; label = -1; }
          break;
        }
        if (barrier === 'none') {
          const thresholdReturn = safeRatio(barrierDistance, price);
          const netLongReturn = rawReturn1h - totalCostReturn;
          const netShortReturn = -rawReturn1h - totalCostReturn;
          if (netLongReturn > thresholdReturn) label = 1;
          else if (netShortReturn > thresholdReturn) label = -1;
        }

        rows.push({
          timestamp: decisionAt.toISOString(),
          candleTimestamp: new Date(currentTimestamp).toISOString(),
          labelEndTimestamp: new Date(lastFutureTimestamp + M15_MS).toISOString(),
          barrierHitAt,
          symbol,
          price,
          atr,
          spreadPoints: finite(current.spread),
          candle: { open, high, low, close: price },
          features: vector,
          label,
          labelDirection: label,
          // Kept for existing consumers; it is now deliberately three-class.
          labelUp1h: label,
          return1h: rawReturn1h,
          rawReturn1h,
          netLongReturn1h: rawReturn1h - totalCostReturn,
          netShortReturn1h: -rawReturn1h - totalCostReturn,
          spreadCostReturn,
          estimatedTotalCostReturn: totalCostReturn,
          higherTimeframeContext: { timeframe: 'H1', candleTimestamp: h1Context.candleTimestamp, closedAt: h1Context.closedAt },
          isNewsBlackout: forexFactory.blackout,
          forexFactoryContext: { relevantEventCount: forexFactory.relevantEventCount, nextHighMinutes: forexFactory.nextHighMinutes, latestReleasedAt: forexFactory.latestReleasedAt },
          labelThresholdReturn: safeRatio(barrierDistance, price),
          barrier
        });
      }
    }
    rows.sort((left, right) => {
      const timeDifference = new Date(String(left.timestamp)).getTime() - new Date(String(right.timestamp)).getTime();
      return timeDifference || String(left.symbol).localeCompare(String(right.symbol));
    });
    return {
      generatedAt: new Date().toISOString(),
      timeframe: 'M15',
      horizonBars: 4,
      horizonMinutes: 60,
      labelClasses: { sell: -1, noTrade: 0, buy: 1 },
      labeling: 'cost_aware_triple_barrier',
      warmupBars: TECHNICAL_WARMUP_BARS,
      featureNames: [...technicalDatasetFeatureNames, ...H1_CONTEXT_FEATURE_NAMES, ...FOREX_FACTORY_FEATURE_NAMES],
      rows: rows.slice(-limit)
    };
  }

  async labelEconomicEventReactions(limit = 200): Promise<Record<string, unknown>> {
    const releasedQuery = { $or: [{ firstActualAvailableAt: { $exists: true, $ne: null } }, { actualAvailableAt: { $exists: true, $ne: null } }] };
    // Work from the newest releases but restore chronological processing.
    // The old ascending+limit query repeatedly relabeled the oldest rows and
    // never progressed to current calendar events.
    const boundedLimit = Math.max(1, Math.min(1_000, limit));
    const eventCandidates = await this.economicEvents.find(releasedQuery).sort({ scheduledAt: -1 }).limit(boundedLimit * 4).lean() as RecordDocument[];
    const events = eventCandidates
      .sort((left, right) => new Date(right.firstActualAvailableAt ?? right.actualAvailableAt).getTime() - new Date(left.firstActualAvailableAt ?? left.actualAvailableAt).getTime())
      .slice(0, boundedLimit)
      .reverse();
    const surpriseHistory = await this.economicEvents.find(releasedQuery).sort({ scheduledAt: 1 }).limit(50_000).lean() as RecordDocument[];
    const surpriseIndex = buildHistoricalSurpriseIndex(surpriseHistory);
    let labeled = 0; let waiting = 0; let skipped = 0;
    for (const event of events) {
      const releaseAt = new Date(event.firstActualAvailableAt ?? event.actualAvailableAt);
      if (!Number.isFinite(releaseAt.getTime())) { skipped += 1; continue; }
      const surprise = economicSurpriseAt(event, surpriseIndex, releaseAt.getTime(), releaseAt.getTime());
      const eventTypeId = String(event.eventTypeId ?? event.eventName ?? 'UNKNOWN_EVENT');
      const canonicalKey = String(event.canonicalReleaseKey ?? event.sourceEventKey ?? eventTypeId);
      for (const symbol of trackedSymbols) {
        const windowStart = new Date(releaseAt.getTime() - 2 * 60_000);
        const windowEnd = new Date(releaseAt.getTime() + 61 * 60_000);
        const candles = await this.candles.find({ symbol, timeframe: 'M1', timestamp: { $gte: windowStart, $lte: windowEnd } }).sort({ timestamp: 1 }).limit(80).lean() as RecordDocument[];
        const reaction = contiguousReactionWindow(candles, releaseAt);
        if (!reaction) { waiting += 1; continue; }
        const { before, one, five, fifteen, sixty, post } = reaction;
        const prePrice = finite(before.close);
        const spreadPrice = spreadInPrice(symbol, finite(before.spread));
        const cost = safeRatio(spreadPrice, prePrice);
        const ret = (candle: RecordDocument | null): number => candle && finite(candle.close) > 0 ? (finite(candle.close) / prePrice) - 1 : 0;
        const highs = post.map((candle) => finite(candle.high)).filter((value) => value > 0);
        const lows = post.map((candle) => finite(candle.low)).filter((value) => value > 0);
        const mfe = highs.length ? Math.max(...highs) / prePrice - 1 : 0;
        const mae = lows.length ? Math.min(...lows) / prePrice - 1 : 0;
        const maxSpread = post.length ? Math.max(...post.map((candle) => spreadInPrice(symbol, finite(candle.spread)))) : spreadPrice;
        const reactionKey = `${canonicalKey}:${symbol}:m1:v1`;
        const executionLatencyMs = Math.max(0, Number.parseInt(process.env.ECONOMIC_EVENT_EXECUTION_LATENCY_MS ?? '1000', 10) || 1_000);
        await this.economicReactions.updateOne({ reactionKey }, { $set: { reactionKey, canonicalReleaseKey: canonicalKey, bundleId: canonicalKey, eventTypeId, symbol, releaseAt, tradableDecisionAt: new Date(releaseAt.getTime() + executionLatencyMs), return1m: ret(one) - cost, return5m: ret(five) - cost, return15m: ret(fifteen) - cost, return60m: ret(sixty) - cost, mfe, mae, spreadShock: safeRatio(maxSpread, Math.max(spreadPrice, Number.EPSILON)), contamination: false, quality: 'm1_candle_fallback', source: 'MT5_M1_CANDLES', surpriseZ: surprise.oriented * 5, surpriseMagnitude: surprise.magnitude, surpriseKnown: surprise.known, featureVersion: 'economic-reaction-v2' } }, { upsert: true });
        labeled += 1;
      }
    }
    return { eventsReviewed: events.length, labeled, waiting, skipped, quality: 'm1_candle_fallback_until_tick_ingestion' };
  }

  async economicEventProfiles(limit = 500): Promise<Record<string, unknown>> {
    const rows = await this.economicReactions.find().sort({ releaseAt: -1 }).limit(Math.max(1, Math.min(10_000, limit))).lean() as RecordDocument[];
    const profiles = new Map<string, { eventTypeId: string; symbol: string; sampleCount: number; sum5: number; sum15: number; abs5: number; abs15: number; hit5: number; hit15: number; latest: number }>();
    for (const row of rows) {
      const eventTypeId = String(row.eventTypeId ?? row.canonicalReleaseKey ?? 'UNKNOWN_EVENT');
      const key = `${eventTypeId}|${String(row.symbol)}`;
      const previous = profiles.get(key) ?? { eventTypeId, symbol: String(row.symbol), sampleCount: 0, sum5: 0, sum15: 0, abs5: 0, abs15: 0, hit5: 0, hit15: 0, latest: 0 };
      const return5 = finite(row.return5m); const return15 = finite(row.return15m);
      previous.sampleCount += 1; previous.sum5 += return5; previous.sum15 += return15; previous.abs5 += Math.abs(return5); previous.abs15 += Math.abs(return15); previous.hit5 += return5 > 0 ? 1 : 0; previous.hit15 += return15 > 0 ? 1 : 0; previous.latest = Math.max(previous.latest, new Date(row.releaseAt).getTime() || 0);
      profiles.set(key, previous);
    }
    const output = [...profiles.values()].flatMap((profile) => profile.sampleCount ? [
      { eventTypeId: profile.eventTypeId, symbol: profile.symbol, horizonMinutes: 5, sampleCount: profile.sampleCount, meanReturn: profile.sum5 / profile.sampleCount, meanAbsReturn: profile.abs5 / profile.sampleCount, hitRate: profile.hit5 / profile.sampleCount, asOf: new Date(profile.latest).toISOString() },
      { eventTypeId: profile.eventTypeId, symbol: profile.symbol, horizonMinutes: 15, sampleCount: profile.sampleCount, meanReturn: profile.sum15 / profile.sampleCount, meanAbsReturn: profile.abs15 / profile.sampleCount, hitRate: profile.hit15 / profile.sampleCount, asOf: new Date(profile.latest).toISOString() }
    ] : []);
    return { generatedAt: new Date().toISOString(), profileVersion: 'economic-reaction-v1', profiles: output };
  }

  /**
   * Exhaustive, resumable census of mature M1 fast-profit opportunities.
   *
   * Unlike the bounded training dataset, this lane never samples or jumps
   * between history windows. Callers keep the returned `asOf` fixed and pass
   * `nextCursor` until `hasMore=false`, which visits every closed candidate in
   * the same immutable snapshot. Only candles and broker metadata available
   * by each decision clock may form ATR/regime inputs; the next five M1 bars
   * are isolated to labels and must all be mature by the snapshot clock.
   */
  async historicalFastOpportunityCensus(
    requestedSymbol: string,
    pageLimit = 2_000,
    rawCursor?: string,
    rawAsOf?: string
  ): Promise<Record<string, unknown>> {
    const symbol = requestedSymbol.trim().toUpperCase();
    if (!trackedSymbols.includes(symbol)) {
      throw new BadRequestException('FAST_OPPORTUNITY_SYMBOL_INVALID');
    }
    const asOf = rawAsOf ? new Date(rawAsOf) : new Date();
    if (!Number.isFinite(asOf.getTime())) {
      throw new BadRequestException('FAST_OPPORTUNITY_AS_OF_INVALID');
    }
    if (asOf.getTime() > Date.now() + 1_000) {
      throw new BadRequestException('FAST_OPPORTUNITY_AS_OF_IN_FUTURE');
    }
    const cursor = rawCursor ? new Date(rawCursor) : null;
    if (cursor && !Number.isFinite(cursor.getTime())) {
      throw new BadRequestException('FAST_OPPORTUNITY_CURSOR_INVALID');
    }
    const limit = Math.max(100, Math.min(5_000, Math.floor(pageLimit)));
    // Candidate t is only mature after future bars t+1..t+5 have closed, so
    // its immutable snapshot cutoff is t+6 minutes.
    const matureThroughMs = asOf.getTime()
      - (FAST_OPPORTUNITY_HORIZON_BARS + 1) * timeframeMilliseconds.M1;
    const timestampFilter: Record<string, Date> = {
      $lte: new Date(matureThroughMs)
    };
    if (cursor) timestampFilter.$gt = cursor;
    const candidateDocuments = await this.candles
      .find({
        symbol,
        timeframe: 'M1',
        isClosed: { $ne: false },
        timestamp: timestampFilter
      })
      .sort({ timestamp: 1 })
      .limit(limit + 1)
      .lean() as RecordDocument[];
    const hasMore = candidateDocuments.length > limit;
    const scannedDocuments = candidateDocuments.slice(0, limit);
    if (!scannedDocuments.length) {
      return {
        contractVersion: FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION,
        generatedAt: new Date().toISOString(),
        symbol,
        asOf: asOf.toISOString(),
        matureThroughCandleTimestamp: new Date(matureThroughMs).toISOString(),
        page: {
          requestedCursor: cursor?.toISOString() ?? null,
          terminalCursor: cursor?.toISOString() ?? null,
          nextCursor: null,
          hasMore: false,
          limit,
          scannedCandidates: 0,
          acceptedRows: 0
        },
        summary: summarizeFastOpportunityCensus([]),
        skippedByReason: {},
        rows: [],
        pointInTime: true,
        executionAuthority: false
      };
    }
    const firstMs = new Date(scannedDocuments[0]!.timestamp).getTime();
    const lastMs = new Date(scannedDocuments.at(-1)!.timestamp).getTime();
    const [m1WarmupDescending, m1Future, m5WarmupDescending, m5Window, metadataRows] = await Promise.all([
      this.candles.find({
        symbol,
        timeframe: 'M1',
        isClosed: { $ne: false },
        timestamp: { $lt: new Date(firstMs) }
      }).sort({ timestamp: -1 }).limit(80).lean() as Promise<RecordDocument[]>,
      this.candles.find({
        symbol,
        timeframe: 'M1',
        isClosed: { $ne: false },
        timestamp: {
          $gt: new Date(lastMs),
          $lte: new Date(lastMs + FAST_OPPORTUNITY_HORIZON_BARS * timeframeMilliseconds.M1)
        }
      }).sort({ timestamp: 1 }).limit(FAST_OPPORTUNITY_HORIZON_BARS).lean() as Promise<RecordDocument[]>,
      this.candles.find({
        symbol,
        timeframe: 'M5',
        isClosed: { $ne: false },
        timestamp: { $lt: new Date(firstMs) }
      }).sort({ timestamp: -1 }).limit(32).lean() as Promise<RecordDocument[]>,
      this.candles.find({
        symbol,
        timeframe: 'M5',
        isClosed: { $ne: false },
        timestamp: {
          $gte: new Date(firstMs),
          $lte: new Date(lastMs + timeframeMilliseconds.M1)
        }
      }).sort({ timestamp: 1 }).limit(Math.min(20_000, limit * 2 + 64)).lean() as Promise<RecordDocument[]>,
      this.brokerMetadata?.find
        ? this.brokerMetadata.find({
            symbol,
            availableTime: { $lte: new Date(lastMs + timeframeMilliseconds.M1) }
          }).sort({ availableTime: 1, ingestionTime: 1, _id: 1 }).lean() as Promise<RecordDocument[]>
        : Promise.resolve([] as RecordDocument[])
    ]);
    const toHistoricalCandle = (row: RecordDocument): HistoricalFastCandle => ({
      timestamp: row.timestamp,
      availableTime: row.availableTime ?? null,
      open: finite(row.open),
      high: finite(row.high),
      low: finite(row.low),
      close: finite(row.close),
      spread: finite(row.spread),
      tickVolume: finite(row.tickVolume)
    });
    const deduplicateCandles = (rows: readonly RecordDocument[]): HistoricalFastCandle[] =>
      [...new Map(rows.map((row) => [new Date(row.timestamp).getTime(), row])).values()]
        .sort((left, right) => new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime())
        .map(toHistoricalCandle);
    const brokerPointTimeline: HistoricalBrokerPointVintage[] = metadataRows.map((row) => ({
      availableTime: row.availableTime,
      point: finite(row.point),
      metadataVersion: String(row.metadataVersion ?? 'unknown')
    }));
    const mined = mineHistoricalFastOpportunityPage({
      symbol,
      m1Candles: deduplicateCandles([
        ...m1WarmupDescending,
        ...scannedDocuments,
        ...m1Future
      ]),
      m5Candles: deduplicateCandles([
        ...m5WarmupDescending,
        ...m5Window
      ]),
      candidateTimestamps: scannedDocuments.map((row) => row.timestamp),
      brokerPointTimeline,
      asOf,
      fallbackPoint: pointSize(symbol),
      stopAtrMultiplier: unifiedStopAtrMultiplier(),
      minimumRiskReward: unifiedMinimumRiskReward()
    });
    const terminalCursor = new Date(scannedDocuments.at(-1)!.timestamp).toISOString();
    return {
      contractVersion: FAST_OPPORTUNITY_CENSUS_CONTRACT_VERSION,
      generatedAt: new Date().toISOString(),
      symbol,
      asOf: asOf.toISOString(),
      matureThroughCandleTimestamp: new Date(matureThroughMs).toISOString(),
      page: {
        requestedCursor: cursor?.toISOString() ?? null,
        terminalCursor,
        nextCursor: hasMore ? terminalCursor : null,
        hasMore,
        limit,
        scannedCandidates: mined.scannedCandidates,
        acceptedRows: mined.rows.length,
        earliestScannedCandle: new Date(firstMs).toISOString(),
        latestScannedCandle: new Date(lastMs).toISOString(),
        cursorSemantics: 'exclusive_m1_candle_timestamp_keep_asOf_fixed'
      },
      summary: summarizeFastOpportunityCensus(mined.rows),
      skippedByReason: mined.skippedByReason,
      rows: mined.rows,
      pointInTime: true,
      featurePolicy: 'M1_regime_and_closed_M5_ATR_available_at_or_before_decision_only',
      labelPolicy: 'next_executable_M1_open_then_five_complete_future_M1_bars_OHLC_worst_case',
      executionAuthority: false
    };
  }

  /**
   * Unified causal dataset.  Every horizon head sees exactly the same
   * M1/M5/M15/H1/H4/D1 + calendar/news state; only the first-passage horizon
   * changes. The endpoint is internal and shadow-training only until a
   * purged walk-forward quality gate approves a bundle.
   */
  unifiedMarketDataset(
    limit: number,
    includeUnlabeled = false,
    requestedSymbol?: string,
    requestedHorizonMinutes = 5,
    requestedAsOf?: string
  ): Promise<Record<string, unknown>> {
    const parsedAsOf = requestedAsOf?.trim()
      ? new Date(requestedAsOf)
      : null;
    if (parsedAsOf && !Number.isFinite(parsedAsOf.getTime())) {
      throw new BadRequestException('UNIFIED_DATASET_AS_OF_INVALID');
    }
    if (parsedAsOf && parsedAsOf.getTime() > Date.now() + 1_000) {
      throw new BadRequestException('UNIFIED_DATASET_AS_OF_IN_FUTURE');
    }
    const asOf = parsedAsOf?.toISOString();
    const key = unifiedDatasetBuildKey({
      limit,
      includeUnlabeled,
      requestedSymbol,
      requestedHorizonMinutes,
      requestedAsOf: asOf
    });
    return this.unifiedDatasetBuilds.run(
      key,
      () => this.buildUnifiedMarketDataset(
        limit,
        includeUnlabeled,
        requestedSymbol,
        requestedHorizonMinutes,
        asOf
      )
    );
  }

  private async buildUnifiedMarketDataset(
    limit: number,
    includeUnlabeled = false,
    requestedSymbol?: string,
    requestedHorizonMinutes = 5,
    requestedAsOf?: string
  ): Promise<Record<string, unknown>> {
    const selectedSymbols = requestedSymbol && trackedSymbols.includes(requestedSymbol.toUpperCase()) ? [requestedSymbol.toUpperCase()] : trackedSymbols;
    const horizonMinutes = [5, 15, 30].includes(requestedHorizonMinutes) ? requestedHorizonMinutes : 5;
    const targetRowsPerSymbol = Math.ceil(limit / selectedSymbols.length);
    const configuredWindowCount = clip(
      Number.parseInt(process.env.UNIFIED_MARKET_HISTORY_WINDOWS ?? '4', 10) || 4,
      1,
      16
    );
    const historyWindowCount = includeUnlabeled ? 1 : configuredWindowCount;
    const recentWindowShare = includeUnlabeled
      ? 1
      : clip(
          Number.parseFloat(
            process.env.UNIFIED_MARKET_RECENT_WINDOW_SHARE ?? '0.30'
          ) || .30,
          .10,
          .50
        );
    const temporalWindowTargets = unifiedTemporalWindowTargets(
      targetRowsPerSymbol,
      historyWindowCount,
      recentWindowShare
    );
    const perWindowM1 = temporalWindowTargets.map((targetRows) => Math.min(
      5_000,
      targetRows + unifiedWarmupBars + horizonMinutes
    ));
    const maximumPerWindowM1 = Math.max(...perWindowM1);
    const configuredHistoryBars = Number.parseInt(
      process.env.UNIFIED_MARKET_HISTORY_BARS
        ?? process.env.MARKET_DATA_BACKFILL_M1_BARS
        ?? process.env.MARKET_DATA_BACKFILL_TOTAL_BARS
        ?? '500000',
      10
    ) || 500_000;
    const historyBars = includeUnlabeled
      ? maximumPerWindowM1
      : Math.max(maximumPerWindowM1, Math.min(2_000_000, configuredHistoryBars));
    const availableHistoryBarsBySymbol: Record<string, number> = {};
    const effectiveHistoryBarsBySymbol: Record<string, number> = {};
    const m1Groups = await Promise.all(selectedSymbols.map(async (symbol) => {
      const candleFilter = {
        symbol,
        timeframe: 'M1',
        ...(requestedAsOf
          ? { timestamp: { $lte: new Date(requestedAsOf) } }
          : {})
      };
      const availableHistoryBars = includeUnlabeled
        ? historyBars
        : await this.candles.countDocuments(candleFilter);
      const effectiveHistoryBars = includeUnlabeled
        ? historyBars
        : unifiedEffectiveHistoryBars(historyBars, availableHistoryBars);
      availableHistoryBarsBySymbol[symbol] = availableHistoryBars;
      effectiveHistoryBarsBySymbol[symbol] = effectiveHistoryBars;
      const historyOffsets = unifiedNonOverlappingHistoryWindowOffsets(
        effectiveHistoryBars,
        perWindowM1.slice(0, historyWindowCount)
      );
      const windows = await Promise.all(historyOffsets.map(async (offsetBars, windowIndex) => {
        const rows = await this.candles
          .find(candleFilter)
          .sort({ timestamp: -1 })
          .skip(offsetBars)
          .limit(perWindowM1[windowIndex] ?? maximumPerWindowM1)
          .lean() as RecordDocument[];
        return { windowIndex, offsetBars, rows: rows.reverse() };
      }));
      return [symbol, windows.filter((window) => window.rows.length > 0)] as const;
    }));
    const m1WindowsBySymbol = new Map(m1Groups);
    const allM1 = m1Groups.flatMap(([, windows]) => windows.flatMap((window) => window.rows));
    const timestamps = allM1.map((row) => new Date(row.timestamp).getTime()).filter(Number.isFinite);
    if (!timestamps.length) return { generatedAt: new Date().toISOString(), timeframe: 'M1_TRIGGER_M5_SETUP', horizonMinutes, featureNames: [...UNIFIED_MARKET_FEATURE_NAMES], rows: [], metadata: { reason: 'NO_M1_CANDLES' } };
    const oldest = Math.min(...timestamps); const newest = Math.max(...timestamps);
    const contextTo = new Date(newest + ((horizonMinutes + 5) * 60_000));
    const brokerMetadataRows = await Promise.all(selectedSymbols.map(async (symbol) => {
      if (!this.brokerMetadata?.find) return [symbol, [] as BrokerMetadataTimelineEntry[]] as const;
      const rows = await this.brokerMetadata
        .find({ symbol, availableTime: { $lte: contextTo } })
        .sort({ availableTime: 1, ingestionTime: 1, _id: 1 })
        .lean() as RecordDocument[];
      return [symbol, buildBrokerMetadataTimeline(rows)] as const;
    }));
    const brokerMetadataTimelineBySymbol = new Map(brokerMetadataRows);
    const metadataFor = (symbol: string, asOf: Date | number): RecordDocument | null => (
      brokerMetadataAsOf(brokerMetadataTimelineBySymbol.get(symbol) ?? [], asOf)
    );
    const pointFor = (symbol: string, asOf: Date | number): number => {
      const configured = finite(metadataFor(symbol, asOf)?.point);
      return configured > 0 ? configured : pointSize(symbol);
    };
    const spreadPriceFor = (symbol: string, spreadPoints: number, asOf: Date | number): number => (
      Math.max(0, spreadPoints) * pointFor(symbol, asOf)
    );
    const toUnifiedCandle = (symbol: string, timeframe: UnifiedTimeframe, row: RecordDocument): UnifiedCandle => {
      const timestamp = new Date(row.timestamp);
      const rawAvailableTime = new Date(row.availableTime ?? timestamp.getTime() + timeframeMilliseconds[timeframe]);
      const availableTime = Number.isFinite(rawAvailableTime.getTime())
        ? rawAvailableTime
        : new Date(timestamp.getTime() + timeframeMilliseconds[timeframe]);
      return {
        timestamp,
        availableTime,
        open: finite(row.open),
        high: finite(row.high),
        low: finite(row.low),
        close: finite(row.close),
        tickVolume: typeof row.tickVolume === 'number' && Number.isFinite(row.tickVolume) ? row.tickVolume : undefined,
        spread: typeof row.spread === 'number' && Number.isFinite(row.spread) ? row.spread : undefined,
        spreadPrice: typeof row.spread === 'number' && Number.isFinite(row.spread)
          ? spreadPriceFor(symbol, row.spread, availableTime)
          : undefined
      };
    };
    const contextWindowBounds = [...new Map(
      [...m1WindowsBySymbol.values()]
        .flatMap((windows) => windows)
        .flatMap((window) => {
          const first = new Date(window.rows[0]?.timestamp).getTime();
          const last = new Date(window.rows.at(-1)?.timestamp).getTime();
          if (!Number.isFinite(first) || !Number.isFinite(last)) return [];
          const bounds = {
            startMs: Math.min(first, last),
            endMs: Math.max(first, last) + ((horizonMinutes + 5) * 60_000)
          };
          return [[`${bounds.startMs}:${bounds.endMs}`, bounds] as const];
        })
    ).values()];
    const contextBySymbol = new Map<string, Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>>();
    const contextBarsBySymbol: Record<string, Partial<Record<UnifiedTimeframe, number>>> = {};
    await Promise.all(trackedSymbols.map(async (symbol) => {
      const timeframes: Array<Exclude<UnifiedTimeframe, 'M1'>> = ['M5', 'M15', 'H1', 'H4', 'D1'];
      const entries: Array<readonly [Exclude<UnifiedTimeframe, 'M1'>, UnifiedCandle[]]> = [];
      contextBarsBySymbol[symbol] = {};
      // Query windows independently and merge by timestamp. This avoids the
      // previous oldest..newest range query, which materialized every candle
      // between distant research windows and exhausted the Node heap.
      for (const timeframe of timeframes) {
        const rowsByTimestamp = new Map<number, RecordDocument>();
        for (const bounds of contextWindowBounds) {
          const queryLimit = unifiedContextQueryLimit(timeframe, bounds.startMs, bounds.endMs);
          const windowRows = await this.candles
            .find({ symbol, timeframe, timestamp: { $lte: new Date(bounds.endMs) } })
            .sort({ timestamp: -1 })
            .limit(queryLimit)
            .lean() as RecordDocument[];
          for (const row of windowRows) {
            const timestamp = new Date(row.timestamp).getTime();
            if (Number.isFinite(timestamp)) rowsByTimestamp.set(timestamp, row);
          }
        }
        const rows = [...rowsByTimestamp.values()]
          .sort((left, right) => new Date(left.timestamp).getTime() - new Date(right.timestamp).getTime());
        contextBarsBySymbol[symbol][timeframe] = rows.length;
        entries.push([timeframe, rows.map((row) => toUnifiedCandle(symbol, timeframe, row))] as const);
      }
      contextBySymbol.set(symbol, prepareUnifiedMarketSeries({
        ...Object.fromEntries(entries) as Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>
      }));
    }));
    const useEconomicObservationVintages = Boolean(
      this.economicEventObservations?.find
    );
    const economicEventsQuery = useEconomicObservationVintages
      ? this.economicEventObservations!.find({
          currency: { $in: ['USD', 'EUR', 'GBP', 'JPY', 'XAU'] },
          scheduledAt: {
            $gte: new Date(oldest - 4 * 60 * 60 * 1000),
            $lte: new Date(newest + (horizonMinutes + 240) * 60_000)
          },
          observedAt: { $lte: contextTo }
        }).sort({ scheduledAt: 1, observedAt: 1 }).limit(50_000).lean() as Promise<RecordDocument[]>
      : this.economicEvents.find({
          currency: { $in: ['USD', 'EUR', 'GBP', 'JPY', 'XAU'] },
          scheduledAt: {
            $gte: new Date(oldest - 4 * 60 * 60 * 1000),
            $lte: new Date(newest + (horizonMinutes + 240) * 60_000)
          }
        }).sort({ scheduledAt: 1 }).lean() as Promise<RecordDocument[]>;
    const economicHistoryQuery = useEconomicObservationVintages
      ? this.economicEventObservations!.find({
          currency: { $in: ['USD', 'EUR', 'GBP', 'JPY', 'XAU'] },
          scheduledAt: {
            $gte: new Date(oldest - CALENDAR_SURPRISE_LOOKBACK_MS),
            $lte: new Date(newest)
          },
          actual: { $exists: true, $ne: null },
          forecast: { $exists: true, $ne: null },
          observedAt: { $lte: contextTo }
        }).sort({ scheduledAt: 1, observedAt: 1 }).limit(50_000).lean() as Promise<RecordDocument[]>
      : this.economicEvents.find({
          currency: { $in: ['USD', 'EUR', 'GBP', 'JPY', 'XAU'] },
          scheduledAt: {
            $gte: new Date(oldest - CALENDAR_SURPRISE_LOOKBACK_MS),
            $lte: new Date(newest)
          },
          actual: { $exists: true, $ne: null },
          $or: [
            { forecastAtRelease: { $exists: true, $ne: null } },
            { forecast: { $exists: true, $ne: null } }
          ]
        }).sort({ scheduledAt: 1 }).limit(50_000).lean() as Promise<RecordDocument[]>;
    const [economicEvents, economicEventHistory, profilePayload, newsClusters, reactionHistoryRows] = await Promise.all([
      economicEventsQuery,
      economicHistoryQuery,
      this.economicEventProfiles(10_000),
      // Prefetch on every clock whose maximum defines point-in-time
      // availability. This includes old clusters enriched near the decision
      // and the final minute between the newest M1 open and its decisionAt.
      this.clusters.find(
        unifiedNewsClusterKnowledgeQuery(selectedSymbols, oldest, newest)
      ).sort({ firstSeenAt: 1, lastSeenAt: 1, processingTime: 1 }).lean() as Promise<RecordDocument[]>,
      this.economicReactions.find({ releaseAt: { $gte: new Date(oldest - CALENDAR_SURPRISE_LOOKBACK_MS), $lte: new Date(newest) } }).sort({ releaseAt: 1 }).limit(50_000).lean() as Promise<RecordDocument[]>
    ]);
    // Build once per dataset; each row then performs a binary-search/prefix
    // lookup rather than rescanning thousands of historical releases.
    const historicalSurpriseIndex = buildHistoricalSurpriseIndex(economicEventHistory);
    const historicalReactionIndex = buildHistoricalReactionIndex(reactionHistoryRows);
    const reactionProfiles = Array.isArray(profilePayload.profiles) ? profilePayload.profiles as Array<{ eventTypeId: string; symbol: string; horizonMinutes: number; sampleCount: number; meanReturn: number; meanAbsReturn: number; hitRate: number; asOf?: string }> : [];
    const rows: Array<Record<string, unknown>> = [];
    const samplingBySymbol: Record<string, {
      historyBars: number;
      availableHistoryBars: number;
      effectiveHistoryBars: number;
      targetRows: number;
      windows: Array<{
        windowIndex: number;
        offsetBars: number;
        sourceBars: number;
        candidateRows: number;
        targetRows: number;
        stride: number;
        temporalRole: 'recent_regime' | 'historical_replay';
      }>;
    }> = {};
    const horizonBars = horizonMinutes;
    for (const symbol of selectedSymbols) {
      const baseSeries = contextBySymbol.get(symbol) ?? {};
      const symbolWindows = m1WindowsBySymbol.get(symbol) ?? [];
      samplingBySymbol[symbol] = {
        historyBars: effectiveHistoryBarsBySymbol[symbol] ?? historyBars,
        availableHistoryBars: availableHistoryBarsBySymbol[symbol] ?? historyBars,
        effectiveHistoryBars: effectiveHistoryBarsBySymbol[symbol] ?? historyBars,
        targetRows: targetRowsPerSymbol,
        windows: []
      };
      for (const window of symbolWindows) {
        const m1 = prepareUnifiedMarketSeries({
          M1: window.rows.map((row) => toUnifiedCandle(symbol, 'M1', row))
        }).M1 ?? [];
        const series = { ...baseSeries, M1: m1 };
        const m5 = series.M5 ?? [];
        const candidateRows = Math.max(0, m1.length - unifiedWarmupBars - horizonBars);
        const targetRowsForWindow = temporalWindowTargets[window.windowIndex]
          ?? Math.ceil(targetRowsPerSymbol / historyWindowCount);
        const samplingStride = includeUnlabeled
          ? 1
          : unifiedUniformSamplingStride(candidateRows, targetRowsForWindow);
        samplingBySymbol[symbol].windows.push({
          windowIndex: window.windowIndex,
          offsetBars: window.offsetBars,
          sourceBars: m1.length,
          candidateRows,
          targetRows: targetRowsForWindow,
          stride: samplingStride,
          temporalRole: window.windowIndex === 0
            ? 'recent_regime'
            : 'historical_replay'
        });
        for (let index = unifiedWarmupBars; index < m1.length; index += samplingStride) {
          // One shared state can itself be expensive. Yield before every
          // row so health/heartbeat/order-journal I/O cannot wait behind a
          // batch of sixteen CPU-heavy constructions. The dataset remains
          // deterministic; this only makes the producer cooperative.
          await yieldUnifiedDatasetConstructionRow();
        const current = m1[index];
        const currentMs = new Date(String(current.timestamp)).getTime();
        if (!Number.isFinite(currentMs)) continue;
        const decisionAt = new Date(currentMs + timeframeMilliseconds.M1);
        if (decisionAt.getTime() > Date.now()) continue;
        const future = m1.slice(index + 1, index + 1 + horizonBars);
        const hasHorizon = future.length === horizonBars && contiguousM1(m1, index, horizonBars);
        if (!hasHorizon && !includeUnlabeled) continue;
        const calendar = buildCalendarSnapshot(symbol, decisionAt, economicEvents, reactionProfiles, historicalSurpriseIndex, historicalReactionIndex);
        const news = buildNewsSnapshot(symbol, decisionAt, newsClusters);
        const state = buildUnifiedMarketState(
          symbol,
          decisionAt,
          series,
          calendar,
          news,
          { seriesPrepared: true }
        );
        const crossMarketContext = buildCrossMarketContext(
          symbol,
          decisionAt,
          contextBySymbol
        );
        if (!state.validTimeframes.includes('M1') || !state.validTimeframes.includes('M5') || !state.validTimeframes.includes('M15') || !state.validTimeframes.includes('H1')) continue;
        const m5Index = closedCandleIndex(m5, decisionAt, 'M5');
        const visibleM5 = visibleUnifiedWindow(m5, m5Index, decisionAt, 'M5', 14);
        const price = finite(current.close);
        const atr = unifiedAtr(visibleM5, visibleM5.length - 1);
        if (!(price > 0) || !(atr > 0)) continue;
        const spreadPrice = typeof current.spreadPrice === 'number' && Number.isFinite(current.spreadPrice)
          ? current.spreadPrice
          : spreadPriceFor(symbol, finite(current.spread), decisionAt);
        const stopAtrMultiplier = unifiedStopAtrMultiplier();
        const minimumRiskReward = unifiedMinimumRiskReward();
        const riskDistance = Math.max(atr * stopAtrMultiplier, spreadPrice * 2, price * .00001);
        const spreadCostReturn = safeRatio(spreadPrice, price);
        const slippageEstimateReturn = Math.max(spreadCostReturn * .25, safeRatio(riskDistance, price) * .03);
        const transactionCost = spreadCostReturn + slippageEstimateReturn;
        const costBreakdown = {
          spreadReturn: spreadCostReturn,
          slippageReturn: slippageEstimateReturn,
          commissionReturn: 0,
          swapReturn: 0,
          financingReturn: 0,
          marketImpactReturn: 0,
          totalReturn: transactionCost,
          quality: 'broker_spread_plus_conservative_slippage_estimate',
          version: 'spread_plus_max_25pct_spread_3pct_risk_v1'
        };
        const label = hasHorizon ? labelFirstPassage(price, riskDistance, future, horizonBars, transactionCost, minimumRiskReward) : null;
        const fastImpulse = label
          ? classifyFastImpulse(label, future, transactionCost, symbol)
          : null;
        // The sidecar target is deliberately not considered mature when the
        // target arrives early. Waiting for the complete horizon prevents an
        // early positive from entering training before comparable negatives.
        const impulseMaturityAt = hasHorizon
          ? new Date(
              new Date(String(future[horizonBars - 1].timestamp)).getTime()
              + timeframeMilliseconds.M1
            ).toISOString()
          : null;
        const targetDistance = label?.targetDistance
          ?? costAwareTargetDistance(price, riskDistance, transactionCost, minimumRiskReward);
          rows.push({
          timestamp: decisionAt.toISOString(),
          eventTime: new Date(currentMs).toISOString(),
          availableTime: decisionAt.toISOString(),
          processingTime: new Date().toISOString(),
          candleTimestamp: new Date(currentMs).toISOString(),
          labelEndTimestamp: label?.labelEndIndex === null || label?.labelEndIndex === undefined ? null : new Date(new Date(String(future[label.labelEndIndex].timestamp)).getTime() + timeframeMilliseconds.M1).toISOString(),
          symbol, timeframe: 'M1', horizonMinutes, price, executionEntryPrice: label?.entryPrice ?? null,
          atr, spreadPoints: finite(current.spread), riskDistance, targetDistance,
          minimumRiskReward,
          labelMaturityAt: impulseMaturityAt,
          sourceWindowId: `${symbol}:history-window:${window.windowIndex}:offset:${window.offsetBars}`,
          sourceWindowIndex: window.windowIndex,
          sourceWindowOffsetBars: window.offsetBars,
          sourceWindowTemporalRole: window.windowIndex === 0
            ? 'recent_regime'
            : 'historical_replay',
          candle: { open: finite(current.open), high: finite(current.high), low: finite(current.low), close: finite(current.close), spreadPoints: finite(current.spread) },
          // The label starts at the next executable M1 open; the decision
          // close remains `price` for feature/inference lineage. Training uses
          // executionReturn (gross) plus
          // transactionCost separately, so friction is not subtracted twice.
          features: state.features, label: label?.label ?? null, labelDirection: label?.label ?? null,
          returnHorizon: label?.returnAtHorizon ?? null,
          executionReturn: label?.executableReturn ?? null,
          executionReturnNet: label?.executableReturnNet ?? null,
          executionLongReturn: label?.executableLongReturn ?? null,
          executionShortReturn: label?.executableShortReturn ?? null,
          executionLongReturnNet: label?.executableLongReturnNet ?? null,
          executionShortReturnNet: label?.executableShortReturnNet ?? null,
          executionOutcome: label?.outcome ?? null,
          impulseLabel: fastImpulse?.label ?? null,
          impulseDirection: fastImpulse?.direction ?? null,
          impulseBarsToTarget: fastImpulse?.barsToTarget ?? null,
          impulseBarsTo0p5R: fastImpulse?.barsTo0p5R ?? null,
          impulseBarsTo1R: fastImpulse?.barsTo1R ?? null,
          impulseBarsTo1p5R: fastImpulse?.barsTo1p5R ?? null,
          impulseBarsTo2R: fastImpulse?.barsTo2R ?? null,
          impulseTargetRPerBar: fastImpulse?.targetRPerBar ?? null,
          impulseTargetRiskReward: fastImpulse?.targetRiskReward ?? null,
          impulseTier: fastImpulse?.tier ?? null,
          impulseStrength: fastImpulse?.strength ?? null,
          fastProfitBucket: fastImpulse?.fastProfitBucket ?? null,
          impulseMaxFavorableMove5mPrice:
            fastImpulse?.maxFavorableMove5mPrice ?? null,
          impulseMaxAdverseMove5mPrice:
            fastImpulse?.maxAdverseMove5mPrice ?? null,
          impulseMaxFavorableMove5mR:
            fastImpulse?.maxFavorableMove5mR ?? null,
          impulseMaxAdverseMove5mR:
            fastImpulse?.maxAdverseMove5mR ?? null,
          xauSixDollarLabel: fastImpulse?.xauSixDollarLabel ?? null,
          xauSixDollarDirection:
            fastImpulse?.xauSixDollarDirection ?? null,
          xauSixDollarBarsToTarget:
            fastImpulse?.xauSixDollarBarsToTarget ?? null,
          xauSixDollarThresholdPrice:
            fastImpulse?.xauSixDollarThresholdPrice ?? null,
          impulseMaturityAt,
          impulseLabelEndTimestamp: fastImpulse?.barsToTarget
            ? new Date(
                new Date(String(future[fastImpulse.barsToTarget - 1].timestamp)).getTime()
                + timeframeMilliseconds.M1
              ).toISOString()
            : null,
          impulseDefinitionVersion: fastImpulse?.definitionVersion
            ?? FAST_IMPULSE_LABEL_CONTRACT_VERSION,
          transactionCost, costBreakdown,
          isNewsBlackout: calendar.blackout, calendarQuality: calendar.quality, calendarEventTypeId: calendar.latestEventTypeId,
          newsQuality: news.quality,
          newsClusterCount: news.relevantClusterCount,
          latestNewsObservedAt: news.latestObservedAt,
          // Execution-facing fields carry the bounded actionable view.  The
          // raw observed values remain in the v7 feature vector and in the
          // explicit `newsObserved*` sidecar fields below.
          newsDirectionalScore: news.actionableDirectionalScore,
          newsConfidence: news.actionableConfidence,
          newsHighImpact: news.highImpact,
          newsRecentHighImpact: news.blockingRecentHighImpact,
          newsConflict: news.blockingConflict,
          newsObservedDirectionalScore: news.directionalScore,
          newsObservedConfidence: news.confidence,
          newsObservedRecentHighImpact: news.recentHighImpact,
          newsObservedConflict: news.conflicting,
          newsConflictPolicy: news.conflictPolicy,
          newsSourceCount: news.sourceCount,
          newsAgeMinutes: news.ageMinutes,
          crossMarketContext,
          marketStructureFeatures: flattenUnifiedMarketStructure(state.marketStructure),
          // Interpretable sidecar only: keeping this outside `features`
          // preserves the active v7 artifact contract.  It is attached to the
          // decision/trade journal and can enter bounded calibration only
          // after completed-trade evidence passes its sample/day gates.
          ...(includeUnlabeled
            ? { marketStructureContext: state.marketStructure }
            : {}),
          validTimeframes: state.validTimeframes,
          missingTimeframes: (['M1', 'M5', 'M15', 'H1', 'H4', 'D1'] as UnifiedTimeframe[]).filter((timeframe) => !state.validTimeframes.includes(timeframe)),
          brokerMetadataVersion: metadataFor(symbol, decisionAt)?.metadataVersion ?? 'fallback-symbol-convention-v1',
          marketObservationSchemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION,
          labelQuality: label?.quality ?? 'incomplete', stateVersion: UNIFIED_MARKET_STATE_VERSION, inferenceOnly: !hasHorizon
          });
        }
      }
    }
    rows.sort((left, right) => new Date(String(left.timestamp)).getTime() - new Date(String(right.timestamp)).getTime());
    const uniqueObservationKeys = new Set<string>();
    for (const row of rows) {
      const key = `${String(row.symbol)}\u001f${String(row.timestamp)}`;
      if (uniqueObservationKeys.has(key)) {
        throw new Error('UNIFIED_DATASET_DUPLICATE_SYMBOL_TIMESTAMP');
      }
      uniqueObservationKeys.add(key);
    }
    const outputRows = rows.slice(-limit);
    const temporalCoverage = Object.fromEntries(
      (['recent_regime', 'historical_replay'] as const).map((role) => {
        const roleRows = outputRows.filter(
          (row) => row.sourceWindowTemporalRole === role
        );
        return [role, {
          rows: roleRows.length,
          share: safeRatio(roleRows.length, outputRows.length),
          periodStart: roleRows.length
            ? String(roleRows[0]!.timestamp)
            : null,
          periodEnd: roleRows.length
            ? String(roleRows.at(-1)!.timestamp)
            : null
        }];
      })
    );
    const labeled = outputRows.filter((row) => row.labelDirection !== null);
    const impulseLabeled = outputRows.filter((row) => row.impulseLabel !== null);
    const impulsePositive = impulseLabeled.filter((row) => row.impulseLabel === 1);
    const impulseTierCounts = {
      quiet: impulseLabeled.filter((row) => row.impulseTier === 'quiet').length,
      medium: impulseLabeled.filter((row) => row.impulseTier === 'medium').length,
      strong: impulseLabeled.filter((row) => row.impulseTier === 'strong').length,
      exceptional: impulseLabeled.filter((row) => row.impulseTier === 'exceptional').length
    };
    const fastProfitBucketCounts = {
      noFastProfit: impulseLabeled.filter(
        (row) => row.fastProfitBucket === 'no_fast_profit'
      ).length,
      immediateOneToTwoBars: impulseLabeled.filter(
        (row) => row.fastProfitBucket === 'immediate_1_2'
      ).length,
      fastThreeBars: impulseLabeled.filter(
        (row) => row.fastProfitBucket === 'fast_3'
      ).length,
      lateFourToFiveBars: impulseLabeled.filter(
        (row) => row.fastProfitBucket === 'late_4_5'
      ).length
    };
    const xauSixDollarEligible = impulseLabeled.filter(
      (row) => row.xauSixDollarLabel === 0 || row.xauSixDollarLabel === 1
    );
    const xauSixDollarPositive = xauSixDollarEligible.filter(
      (row) => row.xauSixDollarLabel === 1
    );
    const generatedAt = new Date();
    const labelContractVersion = 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3';
    const costModelVersion = 'spread_plus_max_25pct_spread_3pct_risk_v1';
    const manifestContext = {
      datasetName: 'unified-market',
      schemaVersion: DATASET_MANIFEST_SCHEMA_VERSION,
      stateVersion: UNIFIED_MARKET_STATE_VERSION,
      featureNames: [...UNIFIED_MARKET_FEATURE_NAMES],
      auxiliaryFeatureSets: {
        marketStructure: {
          version: 'unified-liquidity-structure-sidecar-v1',
          featureNames: [...UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES]
        }
      },
      labelContractVersion,
      impulseLabelContractVersion: FAST_IMPULSE_LABEL_CONTRACT_VERSION,
      costModelVersion,
      horizonMinutes,
      symbols: selectedSymbols,
      includeUnlabeled,
      historyBars,
      historyWindowCount,
      effectiveHistoryWindowCountBySymbol: Object.fromEntries(
        Object.entries(samplingBySymbol).map(([symbol, sampling]) => [
          symbol,
          sampling.windows.length
        ])
      ),
      recentWindowShare,
      temporalWindowTargets,
      temporalCoverage,
      samplingBySymbol
    };
    const contentHash = await semanticTrainingRowsHashCooperative(
      manifestContext,
      outputRows
    );
    const datasetVersion = `unified-market-${UNIFIED_MARKET_STATE_VERSION}-${contentHash.slice(0, 16)}`;
    const manifestId = stableContentHash({ datasetVersion, contentHash, purpose: includeUnlabeled ? 'inference' : 'training' });
    const periodStart = outputRows.length ? new Date(String(outputRows[0].timestamp)) : null;
    const periodEnd = outputRows.length ? new Date(String(outputRows.at(-1)?.timestamp)) : null;
    const manifest = {
      manifestId,
      datasetName: 'unified-market',
      datasetVersion,
      purpose: includeUnlabeled ? 'inference' : 'training',
      schemaVersion: DATASET_MANIFEST_SCHEMA_VERSION,
      stateVersion: UNIFIED_MARKET_STATE_VERSION,
      featureSetVersion: UNIFIED_MARKET_STATE_VERSION,
      labelContractVersion,
      costModelVersion,
      featureNames: [...UNIFIED_MARKET_FEATURE_NAMES],
      featureCount: UNIFIED_MARKET_FEATURE_NAMES.length,
      auxiliaryFeatureSets: {
        marketStructure: {
          version: 'unified-liquidity-structure-sidecar-v1',
          featureNames: [...UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES],
          featureCount: UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES.length,
          executionAuthority: false
        }
      },
      rowCount: outputRows.length,
      labeledRows: labeled.length,
      symbols: selectedSymbols,
      timeframe: 'M1_TRIGGER_M5_SETUP_MTF_CONTEXT',
      horizonMinutes,
      periodStart,
      periodEnd,
      generatedAt,
      asOf: requestedAsOf ?? null,
      pointInTime: true,
      sourceVersions: {
        marketObservation: MARKET_OBSERVATION_SCHEMA_VERSION,
        calendar: 'calendar-snapshot-v3',
        news: 'news-snapshot-v3-blocking-sidecar',
        brokerMetadata: [...new Set(outputRows.map((row) => String(row.brokerMetadataVersion ?? 'fallback-symbol-convention-v1')))]
      },
      queryParameters: {
        limit,
        includeUnlabeled,
        requestedSymbol: requestedSymbol ?? null,
        requestedHorizonMinutes,
        historyBars,
        historyWindowCount,
        effectiveHistoryWindowCountBySymbol: Object.fromEntries(
          Object.entries(samplingBySymbol).map(([symbol, sampling]) => [
            symbol,
            sampling.windows.length
          ])
        ),
        recentWindowShare,
        temporalWindowTargets,
        temporalCoverage,
        samplingBySymbol
      },
      contentHash,
      hashSemantics: 'model-training-and-fast-profit-auxiliary-payload-v3',
      codeCommit: process.env.CODE_COMMIT ?? 'unknown',
      immutable: true
    };
    if (!includeUnlabeled && this.datasetManifests?.updateOne) {
      await this.datasetManifests.updateOne({ manifestId }, { $setOnInsert: manifest }, { upsert: true });
    }
    return {
      generatedAt: generatedAt.toISOString(), timeframe: 'M1_TRIGGER_M5_SETUP_MTF_CONTEXT', horizonMinutes, horizonBars,
      datasetVersion, manifest,
      labelClasses: { sell: -1, noTrade: 0, buy: 1 }, labeling: 'cost_adjusted_first_passage_min_2R_net_1R_net_m1_ohlc_worst_case',
      featureNames: [...UNIFIED_MARKET_FEATURE_NAMES], rows: outputRows,
      marketStructureFeatureNames: [...UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES],
      metadata: {
        totalRowsBeforeLimit: rows.length,
        totalRows: outputRows.length,
        labeledRows: labeled.length,
        impulseLabeledRows: impulseLabeled.length,
        impulsePositiveRows: impulsePositive.length,
        impulsePositiveRate: safeRatio(
          impulsePositive.length,
          impulseLabeled.length
        ),
        impulseDefinitionVersion: FAST_IMPULSE_LABEL_CONTRACT_VERSION,
        impulseWindowBars: 5,
        impulseTierPolicy: {
          quiet: 'no unambiguous cost-aware 1R move before stop within five complete future M1 bars',
          medium: 'cost-aware 1R reached within five future M1 bars',
          strong: 'cost-aware 1.5R reached within five future M1 bars',
          exceptional: 'cost-aware 2R reached within five future M1 bars'
        },
        impulseTierCounts,
        fastProfitBucketCounts,
        xauSixDollarMove: {
          symbol: 'XAUUSD',
          thresholdPrice: 6,
          interpretation: 'six_usd_per_ounce_quote_price_move_not_account_pnl',
          trainingAuthority: false,
          contractSemantics: 'xauusd_only_audit_target_null_for_every_other_symbol',
          eligibleRows: xauSixDollarEligible.length,
          positiveRows: xauSixDollarPositive.length,
          positiveRate: safeRatio(
            xauSixDollarPositive.length,
            xauSixDollarEligible.length
          ),
          maturityPolicy: 'five_complete_future_m1_bars',
          ambiguousBarrierPolicy: 'negative'
        },
        impulseMaturityPolicy: 'full_directional_horizon_close',
        calendarRows: outputRows.filter((row) => row.calendarQuality !== 'missing').length,
        h4Coverage: safeRatio(outputRows.filter((row) => (row.validTimeframes as string[]).includes('H4')).length, outputRows.length),
        d1Coverage: safeRatio(outputRows.filter((row) => (row.validTimeframes as string[]).includes('D1')).length, outputRows.length),
        symbols: selectedSymbols,
        historyBars,
        historyWindowCount,
        effectiveHistoryWindowCountBySymbol: Object.fromEntries(
          Object.entries(samplingBySymbol).map(([symbol, sampling]) => [
            symbol,
            sampling.windows.length
          ])
        ),
        recentWindowShare,
        temporalWindowTargets,
        temporalCoverage,
        contextBarsBySymbol,
        crossMarketContextVersion: 'cross-market-context-v1',
        marketStructureSidecarVersion: 'unified-liquidity-structure-sidecar-v1',
        marketStructureFeatureCount: UNIFIED_MARKET_STRUCTURE_FEATURE_NAMES.length,
        samplingBySymbol,
        pointInTime: true,
        executionPlan: {
          stopAtrMultiplier: unifiedStopAtrMultiplier(),
          minimumRiskReward: unifiedMinimumRiskReward(),
          targetAtrMultiplier: unifiedStopAtrMultiplier() * unifiedMinimumRiskReward(),
          costModel: costModelVersion,
          maxHorizonMinutes: horizonMinutes
        }
      }
    };
  }

  /**
   * Flat, point-in-time lane for the Temporal CNN challenger.
   *
   * The API validates and indexes exact 64-step sequences but intentionally
   * does not duplicate every overlapping 64xF tensor in JSON. The training
   * service receives these flat rows plus window/availability clocks and
   * reconstructs the same windows inside each purged fold.
   */
  async unifiedSequenceDataset(
    limit: number,
    includeUnlabeled = false,
    requestedSymbol?: string,
    requestedHorizonMinutes = 5,
    requestedAsOf?: string
  ): Promise<Record<string, unknown>> {
    const base = await this.unifiedMarketDataset(
      limit,
      includeUnlabeled,
      requestedSymbol,
      requestedHorizonMinutes,
      requestedAsOf
    );
    const featureNames = Array.isArray(base.featureNames)
      ? base.featureNames.filter((value): value is string => typeof value === 'string')
      : [];
    const sourceRows = Array.isArray(base.rows)
      ? base.rows.filter((value): value is Record<string, unknown> =>
        value !== null && typeof value === 'object' && !Array.isArray(value))
      : [];
    const lane = prepareCausalSequenceLane(
      sourceRows,
      featureNames.length,
      CAUSAL_SEQUENCE_LENGTH,
      CAUSAL_SEQUENCE_CADENCE_MS
    );
    const baseManifest = record(base.manifest);
    const baseMetadata = record(base.metadata);
    const contentHash = stableContentHash({
      baseContentHash: baseManifest.contentHash ?? null,
      contract: lane.contract,
      rows: lane.rows.map((row) => ({
        timestamp: row.timestamp,
        availableTime: row.availableTime,
        symbol: row.symbol,
        sequenceWindowId: row.sequenceWindowId,
        labelDirection: row.labelDirection ?? null
      }))
    });
    const datasetVersion =
      `unified-sequence-${CAUSAL_SEQUENCE_CONTRACT_VERSION}-${contentHash.slice(0, 16)}`;
    const manifestId = stableContentHash({
      datasetVersion,
      contentHash,
      purpose: includeUnlabeled ? 'inference' : 'training'
    });
    const generatedAt = new Date();
    const manifest = {
      manifestId,
      datasetName: 'unified-market-causal-sequence',
      datasetVersion,
      purpose: includeUnlabeled ? 'inference' : 'training',
      schemaVersion: DATASET_MANIFEST_SCHEMA_VERSION,
      stateVersion: baseManifest.stateVersion ?? UNIFIED_MARKET_STATE_VERSION,
      featureSetVersion: baseManifest.featureSetVersion ?? UNIFIED_MARKET_STATE_VERSION,
      labelContractVersion: baseManifest.labelContractVersion
        ?? 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      costModelVersion: baseManifest.costModelVersion
        ?? 'spread_plus_max_25pct_spread_3pct_risk_v1',
      featureNames,
      featureCount: featureNames.length,
      rowCount: lane.rows.length,
      sequenceCount: lane.anchors.length,
      symbols: [...new Set(lane.rows.map((row) => row.symbol))],
      timeframe: 'M1',
      horizonMinutes: base.horizonMinutes ?? requestedHorizonMinutes,
      periodStart: lane.rows[0]?.timestamp ?? null,
      periodEnd: lane.rows.at(-1)?.timestamp ?? null,
      generatedAt,
      asOf: requestedAsOf ?? null,
      pointInTime: true,
      inputContract: lane.contract,
      baseDatasetVersion: base.datasetVersion ?? null,
      baseManifestId: baseManifest.manifestId ?? null,
      contentHash,
      hashSemantics: 'causal-sequence-flat-lane-v1',
      codeCommit: process.env.CODE_COMMIT ?? 'unknown',
      immutable: true,
      researchOnly: true,
      executionAllowed: false
    };
    if (!includeUnlabeled && this.datasetManifests?.updateOne) {
      await this.datasetManifests.updateOne(
        { manifestId },
        { $setOnInsert: manifest },
        { upsert: true }
      );
    }
    return {
      generatedAt: generatedAt.toISOString(),
      datasetVersion,
      manifest,
      featureNames,
      rows: lane.rows,
      sequenceContract: lane.contract,
      metadata: {
        ...lane.diagnostics,
        sequenceMaterialization: 'flat_lane_with_validated_anchor_index',
        overlappingTensorPayload: false,
        noPadding: true,
        latestAnchor: lane.anchors.at(-1) ?? null,
        executionPlan: record(baseMetadata.executionPlan),
        baseDatasetVersion: base.datasetVersion ?? null,
        baseManifestId: baseManifest.manifestId ?? null,
        researchOnly: true,
        executionAllowed: false
      }
    };
  }

  async status(compact = false): Promise<Record<string, unknown>> {
    const now = Date.now();
    if (this.statusCache && this.statusCache.expiresAt > now) {
      return compact
        ? { ...this.statusCache.value, compact: true }
        : this.statusCache.value;
    }
    if (this.statusInFlight) {
      const value = await this.statusInFlight;
      return compact ? { ...value, compact: true } : value;
    }
    this.statusInFlight = this.buildStatusSnapshot();
    try {
      const value = await this.statusInFlight;
      const ttlSeconds = Math.max(
        5,
        Math.min(
          300,
          Number.parseInt(process.env.RESEARCH_STATUS_CACHE_SECONDS ?? '30', 10)
            || 30
        )
      );
      this.statusCache = {
        expiresAt: Date.now() + ttlSeconds * 1_000,
        value
      };
      return compact ? { ...value, compact: true } : value;
    } finally {
      this.statusInFlight = null;
    }
  }

  private async buildStatusSnapshot(): Promise<Record<string, unknown>> {
    const configuredSymbols = (process.env.MARKET_DATA_SYMBOLS ?? trackedSymbols.join(','))
      .split(',')
      .map((value) => value.trim().toUpperCase())
      .filter((value, index, values) => trackedSymbols.includes(value) && values.indexOf(value) === index);
    const statusSymbols = configuredSymbols.length ? configuredSymbols : trackedSymbols;
    const freshnessObservationsPromise = Promise.all(statusSymbols.map(async (symbol) => {
      const [latestM1, latestSymbolTick] = await Promise.all([
        this.candles.findOne({ symbol, timeframe: 'M1' }, { timestamp: 1 }).sort({ timestamp: -1 }).lean() as Promise<RecordDocument | null>,
        this.ticks?.findOne
          ? this.ticks.findOne({ symbol }, { eventTime: 1 }).sort({ eventTime: -1 }).lean() as Promise<RecordDocument | null>
          : Promise.resolve(null)
      ]);
      return {
        symbol,
        latestM1CandleAt: latestM1?.timestamp ?? null,
        latestTickAt: latestSymbolTick?.eventTime ?? null
      };
    }));
    const [candles, ticks, features, clusters, reactions, manifests, brokerMetadataVersions, latestCandle, latestTick, latestReaction] = await Promise.all([
      this.candles.estimatedDocumentCount(),
      this.ticks?.estimatedDocumentCount ? this.ticks.estimatedDocumentCount() : Promise.resolve(0),
      this.features.estimatedDocumentCount(),
      this.clusters.estimatedDocumentCount(),
      this.reactions.estimatedDocumentCount(),
      this.datasetManifests?.estimatedDocumentCount ? this.datasetManifests.estimatedDocumentCount() : Promise.resolve(0),
      this.brokerMetadata?.estimatedDocumentCount ? this.brokerMetadata.estimatedDocumentCount() : Promise.resolve(0),
      this.candles.findOne({ timeframe: 'M1' }, { timestamp: 1 }).sort({ timestamp: -1 }).lean(),
      this.ticks?.findOne ? this.ticks.findOne({}, { eventTime: 1 }).sort({ eventTime: -1 }).lean() : Promise.resolve(null),
      this.reactions.findOne({}, { eventAt: 1 }).sort({ eventAt: -1 }).lean()
    ]);
    const freshness = evaluateMarketFreshness(await freshnessObservationsPromise);
    const readiness = evaluateResearchReadiness({
      candles,
      technicalFeatures: features,
      datasetManifests: manifests,
      brokerMetadataVersions,
      newsClusters: clusters,
      newsReactions: reactions
    }, undefined, freshness);
    return {
      candles,
      ticks,
      technicalFeatures: features,
      newsClusters: clusters,
      newsReactions: reactions,
      datasetManifests: manifests,
      brokerMetadataVersions,
      marketObservationSchemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION,
      unifiedStateVersion: UNIFIED_MARKET_STATE_VERSION,
      latestCandleAt: latestCandle?.timestamp ?? null,
      latestM1CandleAt: latestCandle?.timestamp ?? null,
      latestTickAt: latestTick?.eventTime ?? null,
      latestReactionAt: latestReaction?.eventAt ?? null,
      ...freshness,
      ...readiness
    };
  }
}

@Controller('research')
export class ResearchController {
  constructor(private readonly research: ResearchService, private readonly config: ConfigService) {}

  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }

  @Post('market/broker-symbols') ingestBrokerSymbols(@Body() dto: IngestBrokerSymbolMetadataDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.ingestBrokerSymbolMetadata(dto); }
  @Post('market/candles') ingestCandles(@Body() dto: IngestMarketCandlesDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.ingestMarketCandles(dto); }
  @Post('market/ticks') ingestTicks(@Body() dto: IngestMarketTicksDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.ingestMarketTicks(dto); }
  @Get('market/ticks/cursor') tickCursor(@Query('symbol') symbol: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.marketTickCursor(symbol ?? ''); }
  @Post('market/features/rebuild') rebuildFeatures(@Body() dto: RebuildTechnicalFeaturesDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.rebuildTechnicalFeatures(dto); }
  @Post('news-reactions/label') label(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.labelNewsReactions(clamp(raw, 200, 2000)); }
  @Post('economic-reactions/label') labelEconomicReactions(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.labelEconomicEventReactions(Math.max(1, Math.min(1_000, Number.parseInt(raw ?? '', 10) || 200))); }
  @Get('economic-reactions/profiles') economicReactionProfiles(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.economicEventProfiles(Math.max(1, Math.min(10_000, Number.parseInt(raw ?? '', 10) || 500))); }
  @Get('status') status(@Query('compact') compact?: string): Promise<Record<string, unknown>> {
    return this.research.status(compact === 'true');
  }
  @Get('datasets/news-reaction') dataset(@Query('limit') raw: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.newsReactionDataset(clamp(raw, 1000, 20_000)); }
  @Get('datasets/technical-direction') technicalDataset(@Query('limit') raw: string | undefined, @Query('symbol') symbol: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.technicalDirectionDataset(clamp(raw, 5000, 50_000), false, symbol); }
  @Get('datasets/technical-inference') technicalInferenceDataset(@Query('limit') raw: string | undefined, @Query('symbol') symbol: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.research.technicalDirectionDataset(clamp(raw, 1000, 10_000), true, symbol); }
  @Get('datasets/fast-opportunity-census') fastOpportunityCensus(@Query('symbol') symbol: string | undefined, @Query('limit') raw: string | undefined, @Query('cursor') cursor: string | undefined, @Query('asOf') asOf: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.research.historicalFastOpportunityCensus(
      symbol ?? '',
      Math.max(100, Math.min(5_000, Number.parseInt(raw ?? '', 10) || 2_000)),
      cursor,
      asOf
    );
  }
  @Get('datasets/unified-market') unifiedMarketDataset(@Query('limit') raw: string | undefined, @Query('symbol') symbol: string | undefined, @Query('horizonMinutes') horizon: string | undefined, @Query('includeUnlabeled') includeUnlabeled: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    const parsedHorizon = Number.parseInt(horizon ?? '5', 10);
    const inference = includeUnlabeled === 'true';
    const limit = inference
      ? Math.max(50, Math.min(5_000, Number.parseInt(raw ?? '', 10) || 250))
      : Math.min(clamp(raw, 2_000, 50_000), unifiedTrainingDatasetCeiling());
    return this.research.unifiedMarketDataset(limit, inference, symbol, Number.isFinite(parsedHorizon) ? parsedHorizon : 5);
  }
  @Get('datasets/unified-sequence') unifiedSequenceDataset(@Query('limit') raw: string | undefined, @Query('symbol') symbol: string | undefined, @Query('horizonMinutes') horizon: string | undefined, @Query('includeUnlabeled') includeUnlabeled: string | undefined, @Query('asOf') asOf: string | undefined, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    const parsedHorizon = Number.parseInt(horizon ?? '5', 10);
    const inference = includeUnlabeled === 'true';
    const limit = inference
      ? Math.max(CAUSAL_SEQUENCE_LENGTH, Math.min(5_000, Number.parseInt(raw ?? '', 10) || 256))
      : Math.min(
          Math.max(2_000, Math.min(50_000, Number.parseInt(raw ?? '', 10) || 20_000)),
          unifiedTrainingDatasetCeiling()
        );
    return this.research.unifiedSequenceDataset(
      limit,
      inference,
      symbol,
      Number.isFinite(parsedHorizon) ? parsedHorizon : 5,
      asOf
    );
  }
}

@Module({ imports: [ModelsModule], controllers: [ResearchController], providers: [ResearchService], exports: [ResearchService] })
export class ResearchModule {}
