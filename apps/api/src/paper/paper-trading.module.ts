import { Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { IsIn, IsISO8601, IsNumber, IsObject, IsOptional, IsString, Length, Matches, Max, Min } from 'class-validator';
import { createHash, timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { createId } from '@forex-ai/utils';
import { ModelsModule } from '../database/models.module';
import {
  EXIT_PATH_LABEL_CONTRACT_VERSION,
  labelExitPath
} from '../execution/exit-path-labeling';
import {
  MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
  evaluateMomentumThesisExitShadow,
  isMomentumThesisExitShadowDecision,
  summarizeMomentumThesisExitShadow
} from '../execution/momentum-thesis-exit-shadow';
import {
  EXIT_LEARNING_POLICY_VERSION,
  sanitizeTradeFactorSnapshot
} from '../reports/trade-learning-scorecard';
import { RuntimeSettingsModule } from '../settings/runtime-settings.module';
import { RuntimeSettingsService } from '../settings/runtime-settings.service';
import { UNIFIED_MARKET_FEATURE_NAMES } from '../research/multi-timeframe-state';

type RecordDocument = Record<string, any>;
const trackedSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
const pointSize = (symbol: string): number => symbol.endsWith('JPY') ? .001 : symbol === 'XAUUSD' || symbol === 'DJIUSD' ? .01 : .00001;
const contractSize = (symbol: string): number => symbol === 'XAUUSD' ? 100 : symbol === 'DJIUSD' ? 10 : 100_000;
const clampLot = (lot: number): number => Math.max(.01, Math.min(1, Math.floor(lot * 100) / 100));
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const activePaperStatuses = ['open', 'closing'];
const exitLearningFeatureNames = [
  'current_r',
  'max_favorable_r',
  'max_adverse_r',
  'giveback_r',
  'interval_high_r',
  'interval_low_r',
  'current_stop_r',
  'distance_to_stop_r',
  'distance_to_target_r',
  'execution_cost_r',
  'directional_body_r',
  'directional_close_delta_r',
  'range_r',
  'spread_cost_r',
  'weak_bars_norm',
  'momentum_ewma_r',
  'momentum_acceleration_r',
  'directional_close_location',
  'volume_zscore',
  'volume_acceleration',
  'range_acceleration',
  'directional_volume_impulse',
  'liquidity_sweep_against_position',
  'liquidity_sweep_with_position',
  'volume_momentum_divergence',
  'microstructure_weakness_norm',
  'bar_index_norm',
  'entry_trend_support',
  'entry_momentum_support',
  'entry_news_support',
  'entry_horizon_agreement',
  'current_trend_support',
  'current_momentum_support',
  'current_news_support',
  'current_volatility_level',
  'current_calendar_risk',
  'current_news_blackout',
  'is_broker_demo',
  'market_feature_quality',
  'current_unified_state_available',
  'current_unified_state_age_norm',
  'tick_dynamics_available',
  'tick_quote_rate_per_second',
  'tick_signed_move_imbalance',
  'tick_mid_return',
  'tick_mid_realized_volatility',
  'tick_mean_spread_price',
  'tick_max_spread_price',
  ...UNIFIED_MARKET_FEATURE_NAMES.map((name) => `current_unified.${name}`)
] as const;
const stablePaperId = (prefix: string, decisionKey: string): string => `${prefix}_${createHash('sha256').update(decisionKey).digest('hex').slice(0, 32)}`;
const duplicatePaperResponse = (dto: OpenPaperPositionDto, reason = 'DECISION_ALREADY_PAPER_TRADED'): Record<string, unknown> => ({
  accepted: false,
  blocked: true,
  idempotent: true,
  reasons: [reason],
  decisionKey: dto.decisionKey,
  orderId: stablePaperId('paper_order', dto.decisionKey),
  positionId: stablePaperId('paper_pos', dto.decisionKey)
});
const isDuplicateKeyError = (error: unknown): boolean => typeof error === 'object' && error !== null && finite((error as { code?: unknown }).code) === 11000;
const explicitTrue = (value: unknown): boolean => String(value ?? '').trim().toLowerCase() === 'true';
const paperPricePnl = (symbol: string, lot: number, entry: number, exit: number): number => {
  const quotePnl = (exit - entry) * contractSize(symbol) * lot;
  return symbol.endsWith('JPY') ? quotePnl / Math.max(exit, Number.EPSILON) : quotePnl;
};
const signedPaperPnl = (position: RecordDocument, exit: number): number => {
  const signed = paperPricePnl(
    String(position.symbol),
    finite(position.lot),
    finite(position.entryPrice),
    exit
  );
  return position.direction === 'buy' ? signed : -signed;
};
const sanitizeExitMarketContext = (value: unknown): Record<string, number | boolean | string> => {
  if (!value || typeof value !== 'object') return {};
  const raw = value as Record<string, unknown>;
  const output: Record<string, number | boolean | string> = {};
  for (const key of [
    'trendRaw',
    'momentumRaw',
    'volatilityLevel',
    'newsDirectionalScore',
    'calendarRisk'
  ]) {
    const parsed = Number(raw[key]);
    if (Number.isFinite(parsed)) output[key] = Math.max(-1_000, Math.min(1_000, parsed));
  }
  for (const key of ['newsBlackout']) output[key] = raw[key] === true;
  for (const key of ['newsQuality', 'calendarQuality']) {
    if (typeof raw[key] === 'string') output[key] = raw[key].trim().slice(0, 40);
  }
  return output;
};

type ConfigReader = { get<T = unknown>(key: string, defaultValue?: T): T | undefined };
type PaperEquityScope = 'all' | 'candidate' | 'standard';

const configNumber = (config: ConfigReader, key: string, fallback: number): number => {
  const parsed = Number(config.get(key, fallback));
  return Number.isFinite(parsed) ? parsed : fallback;
};

const exitLearningAvailabilityTime = (record: RecordDocument): number => {
  const maturedAt = record.maturedAt instanceof Date
    ? record.maturedAt
    : new Date(String(record.maturedAt ?? ''));
  return Number.isFinite(maturedAt.getTime()) ? maturedAt.getTime() : 0;
};

/**
 * Keeps the newest continual-learning window while preventing one unusually
 * long position from contributing dozens of near-duplicate bars.  Sampling is
 * deterministic, spans the full path (first/last included), and the returned
 * records remain chronological for purged walk-forward validation.
 */
export function balancedLatestExitLearningRecords(
  input: RecordDocument[],
  limit: number,
  maximumPerPosition = 60,
  requireCompletePaths = false
): RecordDocument[] {
  const boundedLimit = Math.max(1, Math.trunc(finite(limit, 1)));
  const cap = Math.max(2, Math.min(240, Math.trunc(finite(maximumPerPosition, 24))));
  const chronological = [...input]
    .filter((record) => exitLearningAvailabilityTime(record) > 0)
    .sort((left, right) => {
      const timeDifference = exitLearningAvailabilityTime(left)
        - exitLearningAvailabilityTime(right);
      if (timeDifference !== 0) return timeDifference;
      const observedDifference = new Date(String(left.observedAt ?? 0)).getTime()
        - new Date(String(right.observedAt ?? 0)).getTime();
      if (Number.isFinite(observedDifference) && observedDifference !== 0) {
        return observedDifference;
      }
      return String(left.observationKey ?? '').localeCompare(
        String(right.observationKey ?? '')
      );
    });
  const grouped = new Map<string, RecordDocument[]>();
  for (const record of chronological) {
    const positionId = String(record.positionId ?? '');
    if (!positionId) continue;
    const group = grouped.get(positionId) ?? [];
    group.push(record);
    grouped.set(positionId, group);
  }
  const sampled: RecordDocument[] = [];
  for (const group of grouped.values()) {
    if (group.length <= cap) {
      sampled.push(...group);
      continue;
    }
    if (requireCompletePaths) continue;
    const selected = new Set<number>();
    for (let offset = 0; offset < cap; offset += 1) {
      selected.add(Math.round((offset * (group.length - 1)) / (cap - 1)));
    }
    for (const index of [...selected].sort((left, right) => left - right)) {
      sampled.push(group[index]);
    }
  }
  sampled.sort((left, right) => {
    const timeDifference = exitLearningAvailabilityTime(left)
      - exitLearningAvailabilityTime(right);
    if (timeDifference !== 0) return timeDifference;
    return new Date(String(left.observedAt ?? 0)).getTime()
      - new Date(String(right.observedAt ?? 0)).getTime();
  });
  if (sampled.length <= boundedLimit) return sampled;
  let start = sampled.length - boundedLimit;
  if (
    requireCompletePaths
    && start > 0
    && String(sampled[start - 1].positionId) === String(sampled[start].positionId)
  ) {
    const splitPosition = String(sampled[start].positionId);
    while (
      start < sampled.length
      && String(sampled[start].positionId) === splitPosition
    ) {
      start += 1;
    }
  }
  return sampled.slice(start);
}

export function candidatePaperApiEnvironmentReasons(config: ConfigReader): string[] {
  const reasons: string[] = [];
  if (!explicitTrue(config.get('UNIFIED_CANDIDATE_PAPER_ENABLED'))) reasons.push('CANDIDATE_PAPER_DISABLED');
  if (String(config.get('TRADING_MODE', 'demo')).trim().toLowerCase() !== 'demo') reasons.push('CANDIDATE_PAPER_REQUIRES_DEMO_MODE');
  if (explicitTrue(config.get('LIVE_TRADING_ENABLED', false))) reasons.push('CANDIDATE_PAPER_BLOCKED_WHEN_LIVE_ENABLED');
  return reasons;
}

export type CandidatePaperRiskLimits = {
  initialBalance: number;
  riskPerTrade: number;
  maxOpenPositions: number;
  maxTradesPerDay: number;
  maxConsecutiveLosses: number;
  maxDailyDrawdown: number;
  maxTotalDrawdown: number;
  maxHoldMinutes: number;
};

export function candidatePaperRiskLimits(config: ConfigReader): CandidatePaperRiskLimits {
  return {
    initialBalance: Math.max(1, configNumber(config, 'UNIFIED_CANDIDATE_PAPER_INITIAL_BALANCE', 10_000)),
    riskPerTrade: Math.max(.0001, Math.min(.05, configNumber(config, 'UNIFIED_CANDIDATE_PAPER_RISK_PER_TRADE', .001))),
    maxOpenPositions: Math.max(1, Math.trunc(configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_OPEN_POSITIONS', 8))),
    maxTradesPerDay: Math.max(1, Math.trunc(configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_TRADES_PER_DAY', 100))),
    maxConsecutiveLosses: Math.max(1, Math.trunc(configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_CONSECUTIVE_LOSSES', 25))),
    maxDailyDrawdown: Math.max(.001, Math.min(1, configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_DAILY_DRAWDOWN', .25))),
    maxTotalDrawdown: Math.max(.001, Math.min(1, configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_TOTAL_DRAWDOWN', .50))),
    maxHoldMinutes: Math.max(5, Math.min(1440, Math.trunc(configNumber(config, 'UNIFIED_CANDIDATE_PAPER_MAX_HOLD_MINUTES', 30))))
  };
}

const paperStrategyFilter = (scope: PaperEquityScope): Record<string, unknown> =>
  scope === 'candidate'
    ? { strategy: 'unified_candidate' }
    : scope === 'standard'
      ? { strategy: { $ne: 'unified_candidate' } }
      : {};

type PaperCandle = { open: number; high: number; low: number; close: number };
export type PaperExitDecision = { reason: 'stop_loss' | 'take_profit' | 'time_exit'; rawExit: number };

/**
 * Resolves a paper exit from closed-candle OHLC without optimistic intrabar
 * assumptions. A stop always wins an ambiguous candle. If the candle opens
 * beyond the stop, the fill starts at that adverse open instead of the stale
 * stop price; take-profit gaps remain capped at the planned target.
 */
export function paperExitDecision(
  position: RecordDocument,
  candle: PaperCandle,
  timestamp: Date,
  spreadPrice = 0
): PaperExitDecision | null {
  const buy = position.direction === 'buy';
  const stopLoss = finite(position.stopLoss);
  const takeProfit = finite(position.takeProfit);
  // Stored MT5 candles are midpoint OHLC.  A long exits on bid and a short
  // exits on ask, so apply half the observed spread before deciding whether a
  // barrier was executable.  Without this adjustment paper tests silently
  // used a mid-price barrier and overstated both target hits and stop timing.
  const halfSpread = Math.max(0, spreadPrice) / 2;
  const executableOpen = buy ? candle.open - halfSpread : candle.open + halfSpread;
  const executableHigh = buy ? candle.high - halfSpread : candle.high + halfSpread;
  const executableLow = buy ? candle.low - halfSpread : candle.low + halfSpread;
  const executableClose = buy ? candle.close - halfSpread : candle.close + halfSpread;
  const stopHit = buy ? executableLow <= stopLoss : executableHigh >= stopLoss;
  const targetHit = buy ? executableHigh >= takeProfit : executableLow <= takeProfit;
  const expired = position.expiresAt && timestamp >= new Date(position.expiresAt);
  if (!stopHit && !targetHit && !expired) return null;
  if (stopHit) {
    const gapThroughStop = buy ? executableOpen <= stopLoss : executableOpen >= stopLoss;
    return { reason: 'stop_loss', rawExit: gapThroughStop ? executableOpen : stopLoss };
  }
  if (targetHit) return { reason: 'take_profit', rawExit: takeProfit };
  return { reason: 'time_exit', rawExit: executableClose };
}

export type PaperExitLearningRecommendation =
  | 'hold'
  | 'protect_breakeven'
  | 'protect_profit_exit';

export type PaperExitLearningState = {
  policyVersion: typeof EXIT_LEARNING_POLICY_VERSION;
  executableOpen: number;
  executableHigh: number;
  executableLow: number;
  executableClose: number;
  hypotheticalExitPrice: number;
  hypotheticalExitPnl: number;
  currentR: number;
  maxFavorableR: number;
  maxAdverseR: number;
  givebackR: number;
  intervalHighR: number;
  intervalLowR: number;
  directionalBodyR: number;
  directionalCloseDeltaR: number;
  rangeR: number;
  consecutiveWeakBars: number;
  momentumEwmaR: number;
  recommendation: PaperExitLearningRecommendation;
  triggerReasons: string[];
};

export type PaperExitLearningOptions = {
  activationR?: number;
  fullActivationR?: number;
  breakevenGivebackR?: number;
  fullExitGivebackR?: number;
  minimumProtectedR?: number;
  minimumWeakBars?: number;
};

export function paperExitProtectionGeometry(
  position: RecordDocument,
  executableClose: number
): {
  initialRiskPrice: number;
  currentStopR: number;
  distanceToStopR: number;
  distanceToTargetR: number;
} {
  const buy = position.direction === 'buy';
  const entryPrice = finite(position.entryPrice);
  const currentStop = finite(position.stopLoss);
  const initialStop = finite(position.initialStopLoss, currentStop);
  const takeProfit = finite(position.takeProfit);
  const initialRiskPrice = Math.max(
    Number.EPSILON,
    Math.abs(entryPrice - initialStop)
  );
  return {
    initialRiskPrice,
    currentStopR: (buy ? currentStop - entryPrice : entryPrice - currentStop)
      / initialRiskPrice,
    distanceToStopR: Math.max(
      0,
      (buy ? executableClose - currentStop : currentStop - executableClose)
        / initialRiskPrice
    ),
    distanceToTargetR: Math.max(
      0,
      (buy ? takeProfit - executableClose : executableClose - takeProfit)
        / initialRiskPrice
    )
  };
}

/**
 * Builds one causal, closed-bar exit state. The recommendation is deliberately
 * shadow-only: it collects counterfactual labels before it is allowed to alter
 * SL/TP execution.
 */
export function paperExitLearningState(
  position: RecordDocument,
  candle: PaperCandle,
  spreadPrice: number,
  slippagePrice = 0,
  options: PaperExitLearningOptions = {}
): PaperExitLearningState {
  const buy = position.direction === 'buy';
  const sign = buy ? 1 : -1;
  const halfSpread = Math.max(0, spreadPrice) / 2;
  const offset = buy ? -halfSpread : halfSpread;
  const executableOpen = candle.open + offset;
  const executableHigh = candle.high + offset;
  const executableLow = candle.low + offset;
  const executableClose = candle.close + offset;
  const favorablePrice = buy ? executableHigh : executableLow;
  const adversePrice = buy ? executableLow : executableHigh;
  const hypotheticalExitPrice = executableClose + (buy ? -Math.max(0, slippagePrice) : Math.max(0, slippagePrice));
  const favorableExit = favorablePrice + (buy ? -Math.max(0, slippagePrice) : Math.max(0, slippagePrice));
  const adverseExit = adversePrice + (buy ? -Math.max(0, slippagePrice) : Math.max(0, slippagePrice));
  const initialRisk = Math.max(
    Number.EPSILON,
    finite(
      position.initialRisk,
      Math.abs(signedPaperPnl(position, finite(position.stopLoss)))
    )
  );
  const hypotheticalExitPnl = signedPaperPnl(position, hypotheticalExitPrice);
  const currentR = hypotheticalExitPnl / initialRisk;
  const maxFavorableR = Math.max(
    0,
    finite(position.maxFavorableR),
    signedPaperPnl(position, favorableExit) / initialRisk
  );
  const maxAdverseR = Math.min(
    0,
    finite(position.maxAdverseR),
    signedPaperPnl(position, adverseExit) / initialRisk
  );
  const givebackR = Math.max(0, maxFavorableR - currentR);
  const intervalHighR = Math.max(
    currentR,
    signedPaperPnl(position, favorableExit) / initialRisk
  );
  const intervalLowR = Math.min(
    currentR,
    signedPaperPnl(position, adverseExit) / initialRisk
  );
  const riskPrice = Math.max(
    Number.EPSILON,
    Math.abs(
      finite(position.entryPrice)
      - finite(position.initialStopLoss, finite(position.stopLoss))
    )
  );
  const directionalBodyR = sign * (executableClose - executableOpen) / riskPrice;
  const directionalCloseDeltaR = typeof position.lastExecutableClose === 'number'
    ? sign * (executableClose - finite(position.lastExecutableClose)) / riskPrice
    : 0;
  const rangeR = Math.max(0, executableHigh - executableLow) / riskPrice;
  const closeLocation = (executableClose - executableLow)
    / Math.max(executableHigh - executableLow, Number.EPSILON);
  const weakSignals = [
    directionalBodyR <= -.03,
    directionalCloseDeltaR <= -.03,
    buy ? closeLocation <= .40 : closeLocation >= .60
  ].filter(Boolean).length;
  const weakBar = weakSignals >= 2;
  const consecutiveWeakBars = weakBar
    ? Math.max(0, Math.trunc(finite(position.consecutiveWeakBars))) + 1
    : 0;
  const previousMomentum = finite(position.momentumEwmaR);
  const momentumEwmaR = position.lastExecutableClose === undefined
    ? directionalBodyR
    : (.65 * previousMomentum) + (.35 * directionalCloseDeltaR);

  const activationR = Math.max(.25, finite(options.activationR, .75));
  const fullActivationR = Math.max(activationR, finite(options.fullActivationR, 1));
  const breakevenGivebackR = Math.max(.1, finite(options.breakevenGivebackR, .25));
  const fullExitGivebackR = Math.max(breakevenGivebackR, finite(options.fullExitGivebackR, .40));
  const minimumProtectedR = Math.max(0, finite(options.minimumProtectedR, .35));
  const minimumWeakBars = Math.max(2, Math.trunc(finite(options.minimumWeakBars, 2)));
  let recommendation: PaperExitLearningRecommendation = 'hold';
  const triggerReasons: string[] = [];
  if (
    maxFavorableR >= fullActivationR
    && currentR >= minimumProtectedR
    && givebackR >= fullExitGivebackR
    && consecutiveWeakBars >= minimumWeakBars
    && momentumEwmaR < 0
  ) {
    recommendation = 'protect_profit_exit';
    triggerReasons.push(
      'PROFIT_ABOVE_FULL_ACTIVATION',
      'MFE_GIVEBACK_ABOVE_FULL_EXIT_THRESHOLD',
      'MULTI_BAR_MOMENTUM_WEAKNESS'
    );
  } else if (
    maxFavorableR >= activationR
    && currentR > 0
    && givebackR >= breakevenGivebackR
    && consecutiveWeakBars >= minimumWeakBars
  ) {
    recommendation = 'protect_breakeven';
    triggerReasons.push(
      'PROFIT_ABOVE_PROTECTION_ACTIVATION',
      'MFE_GIVEBACK_ABOVE_BREAKEVEN_THRESHOLD',
      'MULTI_BAR_MOMENTUM_WEAKNESS'
    );
  }
  return {
    policyVersion: EXIT_LEARNING_POLICY_VERSION,
    executableOpen,
    executableHigh,
    executableLow,
    executableClose,
    hypotheticalExitPrice,
    hypotheticalExitPnl,
    currentR,
    maxFavorableR,
    maxAdverseR,
    givebackR,
    intervalHighR,
    intervalLowR,
    directionalBodyR,
    directionalCloseDeltaR,
    rangeR,
    consecutiveWeakBars,
    momentumEwmaR,
    recommendation,
    triggerReasons
  };
}

export type PaperRiskSnapshot = {
  currentEquity: number;
  peakEquity: number;
  dayStartEquity: number;
  dayPeakEquity: number;
  totalDrawdown: number;
  dailyDrawdown: number;
  todayOpenedCount: number;
  consecutiveLosses: number;
  realizedPnl: number;
  unrealizedPnl: number;
};

const dateMillis = (value: unknown): number => {
  const parsed = value instanceof Date ? value.getTime() : new Date(String(value ?? '')).getTime();
  return Number.isFinite(parsed) ? parsed : Number.NaN;
};

/**
 * Reconstructs the paper risk state from an equity curve rather than comparing
 * cumulative losses with the initial deposit. Open PnL participates in both
 * daily and total drawdown, and daily activity is attributed to entry time.
 */
export function paperRiskSnapshot(
  initialBalance: number,
  closedTrades: Array<Record<string, unknown>>,
  activePositions: Array<Record<string, unknown>>,
  decisionAt: Date
): PaperRiskSnapshot {
  const decisionMs = decisionAt.getTime();
  if (!Number.isFinite(decisionMs)) throw new Error('INVALID_PAPER_RISK_DECISION_TIME');
  const dayKey = decisionAt.toISOString().slice(0, 10);
  const dayStartMs = Date.parse(`${dayKey}T00:00:00.000Z`);
  const closed = closedTrades
    .map((trade): Record<string, unknown> & { closedMs: number; openedMs: number } => ({
      ...trade,
      closedMs: dateMillis(trade.closedAt),
      openedMs: dateMillis(trade.openedAt)
    }))
    .filter((trade) => Number.isFinite(trade.closedMs) && trade.closedMs <= decisionMs)
    .sort((left, right) => left.closedMs - right.closedMs);
  const active = activePositions
    .map((position): Record<string, unknown> & { openedMs: number } => ({
      ...position,
      openedMs: dateMillis(position.openedAt)
    }))
    .filter((position) => !Number.isFinite(position.openedMs) || position.openedMs <= decisionMs);

  let equity = initialBalance;
  let peakEquity = initialBalance;
  let dayStartEquity = initialBalance;
  for (const trade of closed) {
    const pnl = finite(trade.pnl);
    if (trade.closedMs < dayStartMs) dayStartEquity += pnl;
    equity += pnl;
    peakEquity = Math.max(peakEquity, equity);
  }

  let dayRunningEquity = dayStartEquity;
  let dayPeakEquity = dayStartEquity;
  for (const trade of closed) {
    if (trade.closedMs < dayStartMs) continue;
    dayRunningEquity += finite(trade.pnl);
    dayPeakEquity = Math.max(dayPeakEquity, dayRunningEquity);
  }
  const unrealizedPnl = active.reduce((sum, position) => sum + finite(position.unrealizedPnl), 0);
  const currentEquity = equity + unrealizedPnl;
  peakEquity = Math.max(peakEquity, currentEquity);
  dayPeakEquity = Math.max(dayPeakEquity, currentEquity);

  let consecutiveLosses = 0;
  for (const trade of [...closed].reverse()) {
    if (trade.result !== 'loss') break;
    consecutiveLosses += 1;
  }
  const todayOpenedCount = closed.filter((trade) => trade.openedMs >= dayStartMs && trade.openedMs <= decisionMs).length
    + active.filter((position) => position.openedMs >= dayStartMs && position.openedMs <= decisionMs).length;
  const realizedPnl = closed.reduce((sum, trade) => sum + finite(trade.pnl), 0);
  return {
    currentEquity,
    peakEquity,
    dayStartEquity,
    dayPeakEquity,
    totalDrawdown: peakEquity > 0 ? Math.max(0, (peakEquity - currentEquity) / peakEquity) : 1,
    dailyDrawdown: dayPeakEquity > 0 ? Math.max(0, (dayPeakEquity - currentEquity) / dayPeakEquity) : 1,
    todayOpenedCount,
    consecutiveLosses,
    realizedPnl,
    unrealizedPnl
  };
}

export class OpenPaperPositionDto {
  @IsString() @Length(16, 256) @Matches(/^[A-Za-z0-9_.:+-]+$/) decisionKey!: string;
  @IsString() signalId!: string;
  @IsOptional() @IsIn(['standard', 'unified_candidate']) strategy: 'standard' | 'unified_candidate' = 'standard';
  @IsOptional() @IsString() @Length(8, 200) bundleId?: string;
  @IsIn(trackedSymbols) symbol!: string;
  @IsIn(['buy', 'sell']) direction!: 'buy' | 'sell';
  @IsISO8601() timestamp!: string;
  @IsNumber() @Min(0.000001) price!: number;
  @IsNumber() @Min(0.000001) atr!: number;
  @IsNumber() @Min(0) spreadPoints!: number;
  @IsNumber() @Min(0) @Max(1) confidence!: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) directionalMass?: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) conditionalConfidence?: number;
  @IsOptional() @IsNumber() @Min(0) @Max(1) unconditionalDirectionProbability?: number;
  @IsOptional() @IsIn(['unconditional_direction_probability']) confidenceBasis?: 'unconditional_direction_probability';
  @IsOptional() @IsObject() modelVersions?: Record<string, string>;
  @IsOptional() @IsObject() factorSnapshot?: Record<string, unknown>;
}

class MarkPaperPositionsDto {
  @IsIn(trackedSymbols) symbol!: string;
  @IsISO8601() timestamp!: string;
  @IsNumber() @Min(0.000001) open!: number;
  @IsNumber() @Min(0.000001) high!: number;
  @IsNumber() @Min(0.000001) low!: number;
  @IsNumber() @Min(0.000001) close!: number;
  @IsNumber() @Min(0) spreadPoints!: number;
  @IsOptional() @IsObject() marketContext?: Record<string, unknown>;
}

@Injectable()
export class PaperTradingService {
  constructor(
    @InjectModel('Signal') private readonly signals: Model<RecordDocument>,
    @InjectModel('Order') private readonly orders: Model<RecordDocument>,
    @InjectModel('Position') private readonly positions: Model<RecordDocument>,
    @InjectModel('Trade') private readonly trades: Model<RecordDocument>,
    @InjectModel('RiskEvent') private readonly riskEvents: Model<RecordDocument>,
    @InjectModel('EconomicEvent') private readonly economicEvents: Model<RecordDocument>,
    @InjectModel('ModelVersion') private readonly modelVersions: Model<RecordDocument>,
    private readonly config: ConfigService,
    private readonly runtime: RuntimeSettingsService,
    @Optional() @InjectModel('ExitLearningObservation')
    private readonly exitLearningObservations?: Model<RecordDocument>
  ) {}

  private async matureExitPath(
    positionId: string,
    tradeId: string,
    finalExitPrice: number,
    finalPnl: number,
    finalR: number,
    finalReason: string,
    closedAt: Date
  ): Promise<void> {
    if (!this.exitLearningObservations) return;
    const observations = await this.exitLearningObservations
      .find({ positionId, source: 'paper', maturity: 'pending' })
      .sort({ observedAt: 1 })
      .lean() as RecordDocument[];
    if (observations.length === 0) return;
    const labels = labelExitPath(
      observations.map((observation) => ({
        observationKey: String(observation.observationKey),
        observedAt: observation.observedAt,
        currentR: finite(
          observation.hypotheticalExitR,
          finite(observation.currentR)
        ),
        intervalHighR: finite(
          observation.intervalHighR,
          finite(observation.currentR)
        ),
        intervalLowR: finite(
          observation.intervalLowR,
          finite(observation.currentR)
        )
      })),
      finalR,
      {
        horizonBars: configNumber(this.config, 'EXIT_POLICY_LABEL_HORIZON_BARS', 5),
        adverseMoveR: configNumber(this.config, 'EXIT_POLICY_LABEL_ADVERSE_MOVE_R', .25),
        recoveryMoveR: configNumber(this.config, 'EXIT_POLICY_LABEL_RECOVERY_MOVE_R', .15),
        advantageMarginR: configNumber(this.config, 'EXIT_POLICY_LABEL_ADVANTAGE_MARGIN_R', .10),
        maximumGapMs: configNumber(this.config, 'EXIT_POLICY_LABEL_MAXIMUM_GAP_SECONDS', 90) * 1_000
      }
    );
    await this.exitLearningObservations.bulkWrite(
      labels.map((label) => ({
        updateOne: {
          filter: {
            observationKey: label.observationKey,
            positionId,
            source: 'paper',
            maturity: 'pending'
          },
          update: {
            $set: {
              tradeId,
              finalExitPrice,
              finalPnl,
              finalR,
              finalReason,
              exitAdvantageR: label.exitAdvantageR,
              continuationR: label.continuationR,
              downsideBarrierR: label.downsideBarrierR,
              upsideBarrierR: label.upsideBarrierR,
              labelHorizonBars: label.labelHorizonBars,
              firstPassageEvent: label.firstPassageEvent,
              labelContractVersion: label.labelContractVersion,
              label: label.label,
              maturity: label.maturity,
              exclusionReason: label.exclusionReason,
              labelAvailableAt: closedAt,
              maturedAt: closedAt
            }
          }
        }
      })),
      { ordered: false }
    );
  }

  async open(dto: OpenPaperPositionDto): Promise<Record<string, unknown>> {
    const runtime = await this.runtime.values();
    const reasons = await this.openBlockReasons(dto, runtime);
    if (reasons.length) {
      if (reasons.includes('DECISION_ALREADY_PAPER_TRADED')) return duplicatePaperResponse(dto);
      if (reasons.includes('SIGNAL_ALREADY_PAPER_TRADED')) return duplicatePaperResponse(dto, 'SIGNAL_ALREADY_PAPER_TRADED');
      if (reasons.some((reason) => ['MAX_DAILY_DRAWDOWN_REACHED', 'MAX_TOTAL_DRAWDOWN_REACHED', 'MAX_CONSECUTIVE_LOSSES_REACHED'].includes(reason))) {
        await this.riskEvents.create({ eventId: createId('risk'), timestamp: new Date(), symbol: dto.symbol, severity: 'critical', type: 'paper_trade_blocked', reason: reasons.join(','), relatedSignalId: dto.signalId, actionTaken: 'blocked' });
      }
      return { accepted: false, blocked: true, reasons };
    }

    const strategy = dto.strategy ?? 'standard';
    const candidatePaper = strategy === 'unified_candidate';
    const candidateLimits = candidatePaper ? candidatePaperRiskLimits(this.config) : null;
    const initialBalance = candidatePaper
      ? candidateLimits!.initialBalance
      : this.config.get<number>('BACKTEST_INITIAL_BALANCE') ?? 10_000;
    const accountRisk = candidatePaper
      ? candidateLimits!.riskPerTrade
      : Number(runtime.accountRiskPerTrade);
    const equity = await this.paperEquity(initialBalance, candidatePaper ? 'candidate' : 'standard');
    const riskAmount = Math.max(1, equity * accountRisk);
    // Match the unified first-passage label contract exactly: 0.75 ATR stop
    // and at least 2R target.  A different paper geometry would evaluate a
    // policy other than the one the horizon heads were trained to predict.
    const stopAtr = Math.max(.5, finite(this.config.get<number>('PAPER_STOP_ATR_MULTIPLIER'), .75));
    const minimumRiskReward = Math.max(2, finite(this.config.get<number>('MINIMUM_EFFECTIVE_RISK_REWARD'), 2));
    // Paper and broker plans must use the same minimum geometry. The former
    // 1.5R paper default made paper results incomparable with the execution
    // gate and could train the model on an unrealistically generous policy.
    const targetAtr = Math.max(stopAtr * minimumRiskReward, finite(this.config.get<number>('PAPER_TARGET_ATR_MULTIPLIER'), stopAtr * minimumRiskReward));
    const spreadPrice = dto.spreadPoints * pointSize(dto.symbol);
    const slippage = Math.max(spreadPrice * .15, dto.atr * .02);
    const entryPrice = dto.direction === 'buy' ? dto.price + (spreadPrice / 2) + slippage : dto.price - (spreadPrice / 2) - slippage;
    const stopDistance = dto.atr * stopAtr;
    const projectedExitFriction = (spreadPrice / 2) + Math.max(spreadPrice * .15, stopDistance * .01);
    const targetDistance = Math.max(
      dto.atr * targetAtr,
      (minimumRiskReward * (stopDistance + projectedExitFriction)) + projectedExitFriction
    );
    const stopLoss = dto.direction === 'buy' ? entryPrice - stopDistance : entryPrice + stopDistance;
    const takeProfit = dto.direction === 'buy' ? entryPrice + targetDistance : entryPrice - targetDistance;
    const riskPerLot = this.pricePnl(dto.symbol, 1, entryPrice, entryPrice + stopDistance);
    const lot = clampLot(riskAmount / Math.max(Math.abs(riskPerLot), Number.EPSILON));
    const stopExitPrice = dto.direction === 'buy'
      ? stopLoss - projectedExitFriction
      : stopLoss + projectedExitFriction;
    const actualInitialRisk = Math.abs(
      this.pricePnl(dto.symbol, lot, entryPrice, stopExitPrice)
    );
    const openedAt = new Date(dto.timestamp);
    // The longest coordinated head is 30 minutes. Holding a paper position
    // for hours would evaluate a different strategy than the trained labels.
    const holdMinutes = candidatePaper
      ? candidateLimits!.maxHoldMinutes
      : Math.max(5, Number.parseInt(String(this.config.get('PAPER_MAX_HOLD_MINUTES') ?? '30'), 10) || 30);
    const expiresAt = new Date(openedAt.getTime() + (holdMinutes * 60_000));
    const orderId = stablePaperId('paper_order', dto.decisionKey);
    const positionId = stablePaperId('paper_pos', dto.decisionKey);
    const factorSnapshot = sanitizeTradeFactorSnapshot(dto.factorSnapshot, dto.direction);
    let claim: { upsertedCount?: number };
    try {
      claim = await this.positions.updateOne(
        { source: 'paper', paperDecisionKey: dto.decisionKey },
        {
          $setOnInsert: {
            positionId,
            orderId,
            signalId: dto.signalId,
            paperDecisionKey: dto.decisionKey,
            symbol: dto.symbol,
            strategy,
            direction: dto.direction,
            lot,
            entryPrice,
            stopLoss,
            initialStopLoss: stopLoss,
            takeProfit,
            openedAt,
            expiresAt,
            status: 'open',
            pnl: 0,
            unrealizedPnl: 0,
            lastPrice: dto.price,
            // R-multiple must use the cash risk of the broker-normalized lot,
            // not the requested budget. Lot min/max/step clamping can make
            // those values materially different.
             initialRisk: actualInitialRisk,
             requestedRiskBudget: riskAmount,
             barsHeld: 0,
             maxFavorableR: 0,
             maxAdverseR: 0,
             peakUnrealizedPnl: 0,
             troughUnrealizedPnl: 0,
             consecutiveWeakBars: 0,
             momentumEwmaR: 0,
             lastExecutableClose: entryPrice,
             lastExitRecommendation: 'hold',
             exitPolicyVersion: EXIT_LEARNING_POLICY_VERSION,
             source: 'paper',
             modelVersions: dto.modelVersions ?? {},
             auditLineage: {
              strategy,
              source: 'paper',
              lane: candidatePaper ? 'candidate_paper' : 'approved_shadow',
              bundleId: dto.bundleId,
              modelStatusPolicy: candidatePaper ? 'trained_or_rejected_paper_only' : 'promoted_only',
               confidence: {
                value: dto.confidence,
                basis: dto.confidenceBasis ?? 'unconditional_direction_probability',
                directionalMass: dto.directionalMass,
                conditionalConfidence: dto.conditionalConfidence,
                 unconditionalDirectionProbability: dto.unconditionalDirectionProbability
               },
               factorSnapshot,
               executionEligible: false,
              riskGuardAllowed: false,
              mt5OrderAllowed: false
            }
          }
        },
        { upsert: true }
      );
    } catch (error) {
      if (isDuplicateKeyError(error)) return duplicatePaperResponse(dto, 'SIGNAL_ALREADY_PAPER_TRADED');
      throw error;
    }
    if (claim.upsertedCount !== 1) return duplicatePaperResponse(dto);
    try {
      await this.orders.updateOne(
        { source: 'paper', paperDecisionKey: dto.decisionKey },
        {
          $setOnInsert: {
            orderId,
            signalId: dto.signalId,
            paperDecisionKey: dto.decisionKey,
            symbol: dto.symbol,
            strategy,
            direction: dto.direction,
            lot,
            entryPrice,
            stopLoss,
            takeProfit,
            status: 'filled',
            source: 'paper',
            auditLineage: {
              strategy,
              source: 'paper',
              lane: candidatePaper ? 'candidate_paper' : 'approved_shadow',
              bundleId: dto.bundleId,
              executionEligible: false,
              riskGuardAllowed: false,
              mt5OrderAllowed: false
            },
            mt5Request: null,
            mt5Response: null,
            isDemo: false
          }
        },
        { upsert: true }
      );
    } catch (error) {
      // Roll back only this newly claimed, still-open position. A retry can
      // safely recreate both records with the same deterministic ids.
      await this.positions.deleteOne({ positionId, paperDecisionKey: dto.decisionKey, source: 'paper', status: 'open' });
      throw error;
    }
    const effectiveRiskReward = (targetDistance - projectedExitFriction) / Math.max(stopDistance + projectedExitFriction, Number.EPSILON);
    return { accepted: true, blocked: false, decisionKey: dto.decisionKey, orderId, positionId, symbol: dto.symbol, strategy, direction: dto.direction, lot, entryPrice, stopLoss, takeProfit, nominalRiskReward: targetDistance / Math.max(stopDistance, Number.EPSILON), effectiveRiskReward, riskAmount: actualInitialRisk, requestedRiskBudget: riskAmount, expiresAt: expiresAt.toISOString(), source: 'paper', lane: candidatePaper ? 'candidate_paper' : 'approved_shadow', riskGuardAllowed: false, mt5OrderAllowed: false };
  }

  async mark(dto: MarkPaperPositionsDto): Promise<Record<string, unknown>> {
    const timestamp = new Date(dto.timestamp);
    const marketContext = sanitizeExitMarketContext(dto.marketContext);
    const staleClosingBefore = new Date(Date.now() - 5 * 60_000);
    await this.positions.updateMany(
      { source: 'paper', status: 'closing', closingStartedAt: { $lt: staleClosingBefore } },
      { $set: { status: 'open' }, $unset: { closingStartedAt: 1 } }
    );
    const openPositions = await this.positions.find({ source: 'paper', status: 'open', symbol: dto.symbol }).lean() as RecordDocument[];
    const closed: string[] = [];
    const updated: string[] = [];
    const ignored: string[] = [];
    const shadowExitRecommendations: Array<Record<string, unknown>> = [];
    const errors: Array<{ positionId: string; error: string }> = [];
    for (const position of openPositions) {
      const openedAt = new Date(position.openedAt).getTime();
      const lastMarkedAt = position.lastMarkedCandleTime
        ? new Date(position.lastMarkedCandleTime).getTime()
        : Number.NEGATIVE_INFINITY;
      // The coordinator opens at the close represented by dto.timestamp.
      // Its OHLC happened before entry and can never trigger the new trade.
      // Also reject replayed/out-of-order marks for an already processed bar.
      if (
        !Number.isFinite(openedAt)
        || timestamp.getTime() <= openedAt
        || timestamp.getTime() <= lastMarkedAt
      ) {
        ignored.push(String(position.positionId));
        continue;
      }
      const spreadPrice = dto.spreadPoints * pointSize(dto.symbol);
      const slippagePrice = Math.max(
        spreadPrice * .15,
        Math.abs(finite(position.entryPrice) - finite(position.stopLoss)) * .01
      );
      const learning = paperExitLearningState(
        position,
        dto,
        spreadPrice,
        slippagePrice,
        {
          activationR: configNumber(this.config, 'PAPER_EXIT_PROTECTION_ACTIVATION_R', .75),
          fullActivationR: configNumber(this.config, 'PAPER_EXIT_PROTECTION_FULL_ACTIVATION_R', 1),
          breakevenGivebackR: configNumber(this.config, 'PAPER_EXIT_PROTECTION_BREAKEVEN_GIVEBACK_R', .25),
          fullExitGivebackR: configNumber(this.config, 'PAPER_EXIT_PROTECTION_FULL_GIVEBACK_R', .40),
          minimumProtectedR: configNumber(this.config, 'PAPER_EXIT_PROTECTION_MINIMUM_CURRENT_R', .35),
          minimumWeakBars: configNumber(this.config, 'PAPER_EXIT_PROTECTION_MINIMUM_WEAK_BARS', 2)
        }
      );
      const nextBarsHeld = Math.max(0, Math.trunc(finite(position.barsHeld))) + 1;
      const nextPeakPnl = Math.max(
        0,
        finite(position.peakUnrealizedPnl),
        learning.hypotheticalExitPnl
      );
      const nextTroughPnl = Math.min(
        0,
        finite(position.troughUnrealizedPnl),
        learning.hypotheticalExitPnl
      );
      const maxFavorableAt = learning.maxFavorableR > finite(position.maxFavorableR) + 1e-9
        ? timestamp
        : position.maxFavorableAt ?? null;
      const maxAdverseAt = learning.maxAdverseR < finite(position.maxAdverseR) - 1e-9
        ? timestamp
        : position.maxAdverseAt ?? null;
      const learningUpdate = {
        lastPrice: learning.hypotheticalExitPrice,
        unrealizedPnl: learning.hypotheticalExitPnl,
        pnl: learning.hypotheticalExitPnl,
        barsHeld: nextBarsHeld,
        maxFavorableR: learning.maxFavorableR,
        maxAdverseR: learning.maxAdverseR,
        maxFavorableAt,
        maxAdverseAt,
        peakUnrealizedPnl: nextPeakPnl,
        troughUnrealizedPnl: nextTroughPnl,
        consecutiveWeakBars: learning.consecutiveWeakBars,
        momentumEwmaR: learning.momentumEwmaR,
        lastExecutableClose: learning.executableClose,
        lastExitRecommendation: learning.recommendation,
        lastExitRecommendationAt: timestamp,
        exitPolicyVersion: learning.policyVersion
      };
      const exit = paperExitDecision(
        position,
        dto,
        timestamp,
        spreadPrice
      );
      if (exit) {
        const claimed = await this.positions.findOneAndUpdate(
          {
            _id: position._id,
            source: 'paper',
            status: 'open',
            openedAt: { $lt: timestamp },
            $or: [
              { lastMarkedCandleTime: { $exists: false } },
              { lastMarkedCandleTime: { $lt: timestamp } }
            ]
          },
          { $set: { status: 'closing', closingStartedAt: new Date() } },
          { new: true }
        ).lean() as RecordDocument | null;
        if (!claimed) continue;
        Object.assign(claimed, learningUpdate);
        try {
          await this.closePosition(claimed, exit.rawExit, timestamp, dto.spreadPoints, exit.reason);
          closed.push(String(claimed.positionId));
        } catch (error) {
          await this.positions.updateOne(
            { _id: claimed._id, source: 'paper', status: 'closing' },
            { $set: { status: 'open' }, $unset: { closingStartedAt: 1 } }
          );
          errors.push({ positionId: String(claimed.positionId), error: error instanceof Error ? error.message : 'PAPER_CLOSE_FAILED' });
        }
      } else {
        const marked = await this.positions.updateOne(
          {
            _id: position._id,
            status: 'open',
            openedAt: { $lt: timestamp },
            $or: [
              { lastMarkedCandleTime: { $exists: false } },
              { lastMarkedCandleTime: { $lt: timestamp } }
            ]
          },
          {
            $set: {
              ...learningUpdate,
              lastMarkedCandleTime: timestamp
            }
          }
        );
        if (finite(marked.modifiedCount) > 0) {
          updated.push(String(position.positionId));
          if (learning.recommendation !== 'hold') {
            shadowExitRecommendations.push({
              positionId: position.positionId,
              symbol: position.symbol,
              recommendation: learning.recommendation,
              currentR: learning.currentR,
              maxFavorableR: learning.maxFavorableR,
              givebackR: learning.givebackR,
              weakBars: learning.consecutiveWeakBars,
              reasons: learning.triggerReasons,
              mode: 'shadow_only'
            });
          }
          if (this.exitLearningObservations) {
            try {
              const initialRisk = Math.max(Number.EPSILON, finite(position.initialRisk));
              const protectionGeometry = paperExitProtectionGeometry(
                position,
                learning.executableClose
              );
              const halfSpread = spreadPrice / 2;
              const midpointAtClose = learning.executableClose
                + (position.direction === 'buy' ? halfSpread : -halfSpread);
              const spreadCostR = Math.abs(
                paperPricePnl(
                  String(position.symbol),
                  finite(position.lot),
                  midpointAtClose,
                  learning.executableClose
                )
              ) / initialRisk;
              const observationKey = `${position.positionId}:${timestamp.toISOString()}`;
              await this.exitLearningObservations.updateOne(
                { observationKey },
                {
                  $setOnInsert: {
                    observationKey,
                    positionId: position.positionId,
                    paperDecisionKey: position.paperDecisionKey,
                    source: 'paper',
                    symbol: position.symbol,
                    strategy: position.strategy ?? 'standard',
                    direction: position.direction,
                    openedAt: position.openedAt,
                    observedAt: timestamp,
                    barIndex: nextBarsHeld,
                    policyVersion: learning.policyVersion,
                    stateVersion: position.auditLineage?.factorSnapshot?.contract?.stateVersion ?? 'unknown',
                    executableClose: learning.executableClose,
                    hypotheticalExitPrice: learning.hypotheticalExitPrice,
                    currentPnl: learning.hypotheticalExitPnl,
                    currentR: learning.currentR,
                    maxFavorableR: learning.maxFavorableR,
                    maxAdverseR: learning.maxAdverseR,
                    givebackR: learning.givebackR,
                    intervalHighR: learning.intervalHighR,
                    intervalLowR: learning.intervalLowR,
                    currentStopR: protectionGeometry.currentStopR,
                    distanceToStopR: protectionGeometry.distanceToStopR,
                    distanceToTargetR: protectionGeometry.distanceToTargetR,
                    executionCostR: spreadCostR,
                    directionalBodyR: learning.directionalBodyR,
                    directionalCloseDeltaR: learning.directionalCloseDeltaR,
                    rangeR: learning.rangeR,
                    spreadPoints: dto.spreadPoints,
                    spreadCostR,
                    entryTrendSupport: finite(position.auditLineage?.factorSnapshot?.factors?.trendSupport),
                    entryMomentumSupport: finite(position.auditLineage?.factorSnapshot?.factors?.momentumSupport),
                    entryNewsSupport: finite(position.auditLineage?.factorSnapshot?.factors?.newsSupport),
                    entryHorizonAgreement: finite(position.auditLineage?.factorSnapshot?.factors?.horizonAgreement),
                    currentTrendSupport: (position.direction === 'buy' ? 1 : -1) * finite(marketContext.trendRaw),
                    currentMomentumSupport: (position.direction === 'buy' ? 1 : -1) * finite(marketContext.momentumRaw),
                    currentNewsSupport: (position.direction === 'buy' ? 1 : -1) * finite(marketContext.newsDirectionalScore),
                    currentVolatilityLevel: finite(marketContext.volatilityLevel),
                    currentCalendarRisk: finite(marketContext.calendarRisk),
                    currentNewsBlackout: marketContext.newsBlackout === true,
                    marketFeatureQuality: 1,
                    weakBars: learning.consecutiveWeakBars,
                    momentumEwmaR: learning.momentumEwmaR,
                    recommendation: learning.recommendation,
                    triggerReasons: learning.triggerReasons,
                    hypotheticalExitPnl: learning.hypotheticalExitPnl,
                    hypotheticalExitR: learning.currentR,
                    maturity: 'pending'
                  }
                },
                { upsert: true }
              );
            } catch (error) {
              errors.push({
                positionId: String(position.positionId),
                error: error instanceof Error
                  ? `EXIT_LEARNING_OBSERVATION_FAILED:${error.message}`
                  : 'EXIT_LEARNING_OBSERVATION_FAILED'
              });
            }
          }
        } else {
          ignored.push(String(position.positionId));
        }
      }
    }
    return {
      symbol: dto.symbol,
      timestamp: timestamp.toISOString(),
      processed: openPositions.length,
      closed,
      updated,
      ignored,
      shadowExitRecommendations,
      errors
    };
  }

  async status(): Promise<Record<string, unknown>> {
    const initialBalance = this.config.get<number>('BACKTEST_INITIAL_BALANCE') ?? 10_000;
    const candidateInitialBalance = candidatePaperRiskLimits(this.config).initialBalance;
    const [open, closed, equity, standardEquity, candidateEquity, standardOpen, candidateOpen, standardClosed, candidateClosed] = await Promise.all([
      this.positions.find({ source: 'paper', status: { $in: activePaperStatuses } }).sort({ openedAt: -1 }).lean() as Promise<RecordDocument[]>,
      this.trades.find({ source: 'paper', result: { $in: ['win', 'loss', 'breakeven'] } }).sort({ closedAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>,
      this.paperEquity(initialBalance),
      this.paperEquity(initialBalance, 'standard'),
      this.paperEquity(candidateInitialBalance, 'candidate'),
      this.positions.countDocuments({ source: 'paper', status: { $in: activePaperStatuses }, ...paperStrategyFilter('standard') }),
      this.positions.countDocuments({ source: 'paper', status: { $in: activePaperStatuses }, ...paperStrategyFilter('candidate') }),
      this.trades.countDocuments({ source: 'paper', result: { $ne: 'open' }, ...paperStrategyFilter('standard') }),
      this.trades.countDocuments({ source: 'paper', result: { $ne: 'open' }, ...paperStrategyFilter('candidate') })
    ]);
    return {
      enabled: this.config.get<boolean>('PAPER_TRADING_ENABLED') !== false,
      initialBalance,
      equity,
      openPositions: open.length,
      closedTrades: standardClosed + candidateClosed,
      lanes: {
        standard: { initialBalance, equity: standardEquity, openPositions: standardOpen, closedTrades: standardClosed },
        candidatePaper: {
          enabled: candidatePaperApiEnvironmentReasons(this.config).length === 0,
          initialBalance: candidateInitialBalance,
          equity: candidateEquity,
          openPositions: candidateOpen,
          closedTrades: candidateClosed,
          executionEligible: false,
          riskGuardAllowed: false,
          mt5OrderAllowed: false
        }
      },
      recent: closed.map((trade) => ({
        tradeId: trade.tradeId,
        symbol: trade.symbol,
        strategy: trade.strategy ?? 'standard',
        lane: trade.auditLineage?.lane ?? (trade.strategy === 'unified_candidate' ? 'candidate_paper' : 'approved_shadow'),
        direction: trade.direction,
        pnl: trade.pnl,
        result: trade.result,
        reason: trade.reason,
        closedAt: trade.closedAt
      }))
    };
  }

  async exitLearningDataset(
    limit = 50_000,
    requestedSymbol?: string
  ): Promise<Record<string, unknown>> {
    const trainingSymbol = String(requestedSymbol ?? '').trim().toUpperCase();
    if (!trainingSymbol || !/^[A-Z0-9._-]{1,24}$/.test(trainingSymbol)) {
      return {
        ready: false,
        rows: [],
        featureNames: exitLearningFeatureNames,
        trainingSymbol: null,
        reasons: ['EXIT_POLICY_TRAINING_SYMBOL_REQUIRED']
      };
    }
    if (!this.exitLearningObservations) {
      return {
        ready: false,
        rows: [],
        featureNames: exitLearningFeatureNames,
        trainingSymbol,
        trainingScopeContractVersion: 'single-symbol-exit-policy-v1',
        reasons: ['EXIT_LEARNING_COLLECTION_UNAVAILABLE']
      };
    }
    const requestedLimit = Math.max(1_000, Math.min(100_000, limit));
    const sourceWindowLimit = Math.min(
      100_000,
      Math.max(requestedLimit, requestedLimit * 4)
    );
    const configuredSource = String(
      this.config.get('EXIT_POLICY_TRAINING_SOURCE') ?? 'demo'
    ).trim().toLowerCase();
    const trainingSource = configuredSource === 'paper'
      ? 'paper'
      : configuredSource === 'hybrid'
        ? 'hybrid'
        : 'demo';
    const sourceFilter = trainingSource === 'hybrid'
      ? { $in: ['demo', 'historical_paper_replay'] }
      : trainingSource;
    const newestRecords = await this.exitLearningObservations
      .find({
        symbol: trainingSymbol,
        source: sourceFilter,
        ...(trainingSource !== 'paper'
          ? { transactionCostEstimateComplete: true }
          : {}),
        maturity: 'matured',
        labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
        label: { $in: ['exit_now', 'hold', 'indifferent'] }
      })
      // Read the newest availability window first.  Sorting oldest-first
      // before limit would permanently freeze continual adaptation once the
      // collection exceeded the configured cap.
      .sort({ maturedAt: -1, observedAt: -1 })
      .limit(sourceWindowLimit)
      .lean() as RecordDocument[];
    const eligibleRecords = newestRecords.filter((record) => {
      const activationR = record.source === 'demo'
        ? configNumber(this.config, 'DEMO_PROFIT_PROTECTION_ACTIVATION_R', .75)
        : configNumber(this.config, 'PAPER_EXIT_PROTECTION_ACTIVATION_R', .75);
      const exitNowNetR = finite(
        record.hypotheticalExitR,
        finite(record.currentR)
      );
      const executionBufferR = Math.max(0, finite(record.executionCostR)) + .05;
      return finite(record.maxFavorableR) >= activationR
        && exitNowNetR > executionBufferR;
    });
    const maximumPerPosition = Math.max(
      2,
      Math.min(
        240,
        Math.trunc(
          configNumber(
            this.config,
            'EXIT_POLICY_MAX_OBSERVATIONS_PER_POSITION',
            60
          )
        )
      )
    );
    const records = balancedLatestExitLearningRecords(
      eligibleRecords,
      requestedLimit,
      maximumPerPosition,
      true
    );
    const rows = records.flatMap((record) => {
      const maturedAt = record.maturedAt instanceof Date
        ? record.maturedAt
        : new Date(String(record.maturedAt ?? ''));
      if (!Number.isFinite(maturedAt.getTime())) return [];
      const stateAt = record.observedAt instanceof Date
        ? record.observedAt
        : new Date(String(record.observedAt ?? ''));
      if (!Number.isFinite(stateAt.getTime())) return [];
      const baselineFinalR = Number(record.finalR);
      if (!Number.isFinite(baselineFinalR)) return [];
      // Ambiguous states are conservative DEFER_BASELINE examples. They must
      // remain in calibration/OOS so the classifier cannot learn confidence
      // only from easy extremes.
      const label = record.label === 'exit_now' ? 1 : -1;
      const features = [
        finite(record.currentR),
        finite(record.maxFavorableR),
        finite(record.maxAdverseR),
        finite(record.givebackR),
        finite(record.intervalHighR, finite(record.currentR)),
        finite(record.intervalLowR, finite(record.currentR)),
        finite(record.currentStopR, -1),
        finite(record.distanceToStopR),
        finite(record.distanceToTargetR),
        finite(record.executionCostR),
        finite(record.directionalBodyR),
        finite(record.directionalCloseDeltaR),
        finite(record.rangeR),
        finite(record.spreadCostR),
        Math.max(0, Math.min(1, finite(record.weakBars) / 10)),
        finite(record.momentumEwmaR),
        finite(record.momentumAccelerationR),
        finite(record.directionalCloseLocation),
        finite(record.volumeZscore),
        finite(record.volumeAcceleration),
        finite(record.rangeAcceleration),
        finite(record.directionalVolumeImpulse),
        finite(record.liquiditySweepAgainstPosition),
        finite(record.liquiditySweepWithPosition),
        finite(record.volumeMomentumDivergence),
        Math.max(0, Math.min(1, finite(record.microstructureWeaknessScore) / 6)),
        Math.max(0, Math.min(1, finite(record.barIndex) / 60)),
        finite(record.entryTrendSupport),
        finite(record.entryMomentumSupport),
        finite(record.entryNewsSupport),
        finite(record.entryHorizonAgreement),
        finite(record.currentTrendSupport),
        finite(record.currentMomentumSupport),
        finite(record.currentNewsSupport),
        finite(record.currentVolatilityLevel),
        finite(record.currentCalendarRisk),
        record.currentNewsBlackout === true ? 1 : 0,
        record.source === 'demo' ? 1 : 0,
        finite(record.marketFeatureQuality, record.source === 'demo' ? .35 : 1),
        record.currentStateAvailable === true ? 1 : 0,
        record.currentStateAvailable === true
          ? Math.max(0, Math.min(1, finite(record.currentStateAgeSeconds) / 120))
          : 1,
        record.tickDynamicsAvailable === true ? 1 : 0,
        finite(record.tickQuoteRatePerSecond),
        finite(record.tickSignedMoveImbalance),
        finite(record.tickMidReturn),
        finite(record.tickMidRealizedVolatility),
        finite(record.tickMeanSpreadPrice),
        finite(record.tickMaxSpreadPrice),
        ...(
          record.currentStateAvailable === true
          && Array.isArray(record.currentFeatureNames)
          && Array.isArray(record.currentFeatures)
          && record.currentFeatureNames.length === UNIFIED_MARKET_FEATURE_NAMES.length
          && record.currentFeatures.length === UNIFIED_MARKET_FEATURE_NAMES.length
          && UNIFIED_MARKET_FEATURE_NAMES.every(
            (name, index) => record.currentFeatureNames[index] === name
          )
            ? record.currentFeatures.map((value: unknown) => finite(value))
            : UNIFIED_MARKET_FEATURE_NAMES.map(() => 0)
        )
      ];
      if (!features.every(Number.isFinite)) return [];
      return [{
        observationId: String(record.observationKey),
        positionId: String(record.positionId),
        symbol: String(record.symbol),
        // The label becomes knowable only when the position closes. All bars
        // from one position therefore share the same availability timestamp,
        // keeping the complete position on one side of every temporal split.
        timestamp: maturedAt.toISOString(),
        stateTimestamp: stateAt.toISOString(),
        barIndex: Math.max(0, Math.trunc(finite(record.barIndex))),
        sourceLabel: String(record.label),
        features,
        label,
        // Replay utility is measured against the deterministic broker policy
        // that actually managed this position to its final net R. The
        // short-horizon first-passage advantage remains the classification
        // target, but is never mistaken for realized policy improvement.
        returnValue: finite(
          record.hypotheticalExitR,
          finite(record.currentR)
        ) - baselineFinalR,
        transactionCost: 0
      }];
    });
    const distinctPositions = new Set(rows.map((row) => row.positionId)).size;
    const availabilityMinuteGroups = new Set(rows.map((row) =>
      row.timestamp.slice(0, 16)
    )).size;
    const labelCounts = {
      exitNow: rows.filter((row) => row.label === 1).length,
      hold: rows.filter((row) => row.label === -1).length,
      indifferent: rows.filter((row) => row.sourceLabel === 'indifferent').length
    };
    const ready = rows.length >= 1_000
      && distinctPositions >= 100
      && availabilityMinuteGroups >= 80
      && labelCounts.exitNow >= 50
      && labelCounts.hold >= 50;
    const datasetDigest = createHash('sha256');
    datasetDigest.update(
      `exit-policy-v8|${trainingSymbol}|${trainingSource}|profit-protection-plus-current-unified-v7|${exitLearningFeatureNames.join(',')}\n`
    );
    for (const row of rows) {
      datasetDigest.update(
        `${row.observationId}|${row.positionId}|${row.timestamp}|${row.stateTimestamp}|${row.label}|${row.returnValue}|${row.features.join(',')}\n`
      );
    }
    const datasetVersion = `exit-policy-v8-${trainingSymbol.toLowerCase()}-${datasetDigest.digest('hex').slice(0, 20)}`;
    return {
      ready,
      trainingSymbol,
      trainingScopeContractVersion: 'single-symbol-exit-policy-v1',
      rows,
      featureNames: exitLearningFeatureNames,
      datasetVersion,
      stateVersion: 'exit-policy-state-v7-current-unified',
      labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
      costModelVersion: 'source_specific_executable_quote_and_estimated_net_liquidation_v4',
      distinctPositions,
      availabilityMinuteGroups,
      labelCounts,
      sampling: {
        trainingSource,
        trainingSources: trainingSource === 'hybrid'
          ? ['demo', 'historical_paper_replay']
          : [trainingSource],
        cohort: 'profit_protection_only',
        costCompleteRequired: trainingSource !== 'paper',
        sourceWindow: 'newest_matured_observations',
        sourceWindowRecords: newestRecords.length,
        eligibleProfitProtectionRecords: eligibleRecords.length,
        excludedOutsideProfitProtectionCohort:
          newestRecords.length - eligibleRecords.length,
        maximumPerPosition,
        selectedRecords: rows.length,
        deterministicPathCoverage: true
      },
      reasons: ready ? [] : [
        ...(rows.length < 1_000 ? ['EXIT_POLICY_OBSERVATIONS_BELOW_1000'] : []),
        ...(distinctPositions < 100 ? ['EXIT_POLICY_POSITIONS_BELOW_100'] : []),
        ...(availabilityMinuteGroups < 80
          ? ['EXIT_POLICY_AVAILABILITY_MINUTE_GROUPS_BELOW_80']
          : []),
        ...(labelCounts.exitNow < 50 ? ['EXIT_POLICY_EXIT_LABELS_BELOW_50'] : []),
        ...(labelCounts.hold < 50 ? ['EXIT_POLICY_DEFER_LABELS_BELOW_50'] : [])
      ]
    };
  }

  async momentumThesisExitShadowReport(
    limit = 50_000,
    requestedSymbol?: string
  ): Promise<Record<string, unknown>> {
    const normalizedSymbol = String(requestedSymbol ?? '').trim().toUpperCase();
    if (normalizedSymbol && !trackedSymbols.includes(normalizedSymbol)) {
      return {
        ready: false,
        contractVersion: MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
        reasons: ['MOMENTUM_THESIS_SHADOW_SYMBOL_INVALID'],
        overall: summarizeMomentumThesisExitShadow([]),
        bySymbol: {},
        live: []
      };
    }
    if (!this.exitLearningObservations) {
      return {
        ready: false,
        contractVersion: MOMENTUM_THESIS_EXIT_SHADOW_CONTRACT_VERSION,
        reasons: ['EXIT_LEARNING_COLLECTION_UNAVAILABLE'],
        overall: summarizeMomentumThesisExitShadow([]),
        bySymbol: {},
        live: []
      };
    }
    const rows = await this.exitLearningObservations.find({
      source: 'demo',
      strategy: 'unified_learning_canary',
      maturity: 'matured',
      transactionCostEstimateComplete: true,
      ...(normalizedSymbol ? { symbol: normalizedSymbol } : {})
    }).sort({ maturedAt: -1, observedAt: -1 }).limit(
      Math.max(1_000, Math.min(100_000, limit))
    ).select({
      _id: 0,
      positionId: 1,
      symbol: 1,
      direction: 1,
      observedAt: 1,
      maturedAt: 1,
      labelAvailableAt: 1,
      hypotheticalExitR: 1,
      currentR: 1,
      finalR: 1,
      maxFavorableR: 1,
      givebackR: 1,
      currentStopR: 1,
      executionCostR: 1,
      transactionCostEstimateComplete: 1,
      weakBars: 1,
      momentumEwmaR: 1,
      momentumAccelerationR: 1,
      directionalCloseDeltaR: 1,
      directionalCloseLocation: 1,
      directionalVolumeImpulse: 1,
      liquiditySweepAgainstPosition: 1,
      liquiditySweepWithPosition: 1,
      volumeMomentumDivergence: 1,
      microstructureWeaknessScore: 1,
      marketFeatureQuality: 1,
      entryTrendSupport: 1,
      entryMomentumSupport: 1,
      currentTrendSupport: 1,
      currentMomentumSupport: 1,
      currentStateAvailable: 1,
      currentStateAgeSeconds: 1,
      tickDynamicsAvailable: 1,
      tickSignedMoveImbalance: 1,
      tickMidReturn: 1,
      momentumThesisExitShadow: 1
    }).lean() as RecordDocument[];

    let persistedDecisionRows = 0;
    let retroProjectedRows = 0;
    const prospectiveEvaluated: Array<{
      positionId: string;
      symbol: string;
      observedAt: string;
      availableAt: string;
      exitAdvantageR: number;
      decision: ReturnType<typeof evaluateMomentumThesisExitShadow>;
    }> = [];
    const retrospectiveEvaluated: typeof prospectiveEvaluated = [];
    for (const row of rows) {
      const positionId = String(row.positionId ?? '').trim();
      const symbol = String(row.symbol ?? '').trim().toUpperCase();
      const observedAt = new Date(row.observedAt ?? Number.NaN);
      const availableAt = new Date(row.maturedAt ?? row.labelAvailableAt ?? Number.NaN);
      const hypotheticalExitR = Number(row.hypotheticalExitR ?? row.currentR);
      const finalR = Number(row.finalR);
      if (
        !positionId
        || !trackedSymbols.includes(symbol)
        || !Number.isFinite(observedAt.getTime())
        || !Number.isFinite(availableAt.getTime())
        || !Number.isFinite(hypotheticalExitR)
        || !Number.isFinite(finalR)
      ) continue;
      const persistedDecision = row.momentumThesisExitShadow;
      const persistedProspective = isMomentumThesisExitShadowDecision(persistedDecision)
        && persistedDecision.evaluationMode === 'prospective_at_observation'
        && persistedDecision.decisionObservedAt === observedAt.toISOString();
      const decision = persistedProspective
        ? persistedDecision
        : evaluateMomentumThesisExitShadow({
        direction: row.direction === 'sell' ? 'sell' : 'buy',
        currentR: finite(row.currentR),
        maxFavorableR: finite(row.maxFavorableR),
        givebackR: finite(row.givebackR),
        currentStopR: finite(row.currentStopR, -1),
        executionCostR: finite(row.executionCostR),
        transactionCostEstimateComplete:
          row.transactionCostEstimateComplete === true,
        consecutiveWeakBars: finite(row.weakBars),
        momentumEwmaR: finite(row.momentumEwmaR),
        momentumAccelerationR: finite(row.momentumAccelerationR),
        directionalCloseDeltaR: finite(row.directionalCloseDeltaR),
        directionalCloseLocation: finite(row.directionalCloseLocation),
        directionalVolumeImpulse: finite(row.directionalVolumeImpulse),
        liquiditySweepAgainstPosition:
          finite(row.liquiditySweepAgainstPosition),
        liquiditySweepWithPosition: finite(row.liquiditySweepWithPosition),
        volumeMomentumDivergence: finite(row.volumeMomentumDivergence),
        microstructureWeaknessScore: finite(row.microstructureWeaknessScore),
        marketFeatureQuality: finite(row.marketFeatureQuality),
        entryTrendSupport: finite(row.entryTrendSupport),
        entryMomentumSupport: finite(row.entryMomentumSupport),
        currentTrendSupport: finite(row.currentTrendSupport),
        currentMomentumSupport: finite(row.currentMomentumSupport),
        currentStateAvailable: row.currentStateAvailable === true,
        currentStateAgeSeconds: typeof row.currentStateAgeSeconds === 'number'
          ? row.currentStateAgeSeconds
          : null,
        tickDynamicsAvailable: row.tickDynamicsAvailable === true,
        tickSignedMoveImbalance: finite(row.tickSignedMoveImbalance),
        tickMidReturn: finite(row.tickMidReturn)
        }, { mode: 'retrospective_projection' });
      if (persistedProspective) {
        persistedDecisionRows += 1;
      } else {
        retroProjectedRows += 1;
      }
      const evaluatedRow = {
        positionId,
        symbol,
        observedAt: observedAt.toISOString(),
        availableAt: availableAt.toISOString(),
        exitAdvantageR: hypotheticalExitR - finalR,
        decision
      };
      (persistedProspective ? prospectiveEvaluated : retrospectiveEvaluated)
        .push(evaluatedRow);
    }
    const bySymbol = Object.fromEntries(
      trackedSymbols
        .filter((symbol) => !normalizedSymbol || symbol === normalizedSymbol)
        .map((symbol) => [
          symbol,
          summarizeMomentumThesisExitShadow(
            prospectiveEvaluated.filter((row) => row.symbol === symbol)
          )
        ])
    );
    const livePositions = await this.positions.find({
      source: 'demo',
      strategy: 'unified_learning_canary',
      status: { $in: activePaperStatuses },
      ...(normalizedSymbol ? { symbol: normalizedSymbol } : {})
    }).sort({ openedAt: 1 }).select({
      _id: 0,
      positionId: 1,
      symbol: 1,
      direction: 1,
      openedAt: 1,
      currentR: 1,
      maxFavorableR: 1,
      givebackR: 1,
      lastMomentumThesisExitShadow: 1,
      lastMomentumThesisExitShadowAt: 1
    }).lean() as RecordDocument[];
    const overall = summarizeMomentumThesisExitShadow(prospectiveEvaluated);
    const retrospectiveSummary = summarizeMomentumThesisExitShadow(retrospectiveEvaluated);
    const retrospectiveDiagnostic = {
      ...retrospectiveSummary,
      researchGatePassed: false,
      researchGateReasons: [...new Set([
        ...retrospectiveSummary.researchGateReasons,
        'RETROSPECTIVE_PROJECTION_HAS_NO_PROMOTION_AUTHORITY'
      ])],
      executionAllowed: false as const,
      automaticActivationAllowed: false as const
    };
    return {
      ready: prospectiveEvaluated.length > 0,
      contractVersion: overall.contractVersion,
      generatedAt: new Date().toISOString(),
      strategyScope: 'unified_learning_canary',
      overall,
      bySymbol,
      retrospectiveDiagnostic,
      lineage: {
        persistedDecisionRows,
        retroProjectedRows,
        retroProjectionChangesStoredTrades: false,
        evaluationAvailability: 'broker_close_only'
      },
      live: livePositions.map((position) => ({
        positionId: position.positionId,
        symbol: position.symbol,
        direction: position.direction,
        openedAt: position.openedAt,
        currentR: finite(position.currentR),
        maxFavorableR: finite(position.maxFavorableR),
        givebackR: finite(position.givebackR),
        observedAt: position.lastMomentumThesisExitShadowAt ?? null,
        decision: position.lastMomentumThesisExitShadow ?? null
      })),
      researchOnly: true,
      executionAllowed: false,
      automaticActivationAllowed: false,
      reasons: prospectiveEvaluated.length
        ? []
        : ['NO_PROSPECTIVE_PERSISTED_SHADOW_EVIDENCE']
    };
  }

  private async openBlockReasons(dto: OpenPaperPositionDto, runtime: Record<string, boolean | number>): Promise<string[]> {
    const reasons: string[] = [];
    const strategy = dto.strategy ?? 'standard';
    const candidatePaper = strategy === 'unified_candidate';
    if (this.config.get<boolean>('PAPER_TRADING_ENABLED') === false) reasons.push('PAPER_TRADING_DISABLED');
    if (candidatePaper) reasons.push(...candidatePaperApiEnvironmentReasons(this.config));
    const signal = await this.signals.findOne({ signalId: dto.signalId }).lean() as RecordDocument | null;
    if (!signal) reasons.push('SIGNAL_NOT_FOUND');
    else {
      if (signal.symbol !== dto.symbol || signal.direction !== dto.direction) reasons.push('SIGNAL_MISMATCH');
      if (String(signal.strategy ?? 'standard') !== strategy) reasons.push('SIGNAL_STRATEGY_MISMATCH');
      if (!candidatePaper && finite(signal.confidence) < Number(runtime.minTradeConfidence)) reasons.push('SIGNAL_CONFIDENCE_TOO_LOW');
    }
    if (candidatePaper) {
      const evidenceComplete = typeof dto.directionalMass === 'number'
        && Number.isFinite(dto.directionalMass)
        && typeof dto.conditionalConfidence === 'number'
        && Number.isFinite(dto.conditionalConfidence)
        && typeof dto.unconditionalDirectionProbability === 'number'
        && Number.isFinite(dto.unconditionalDirectionProbability)
        && dto.confidenceBasis === 'unconditional_direction_probability';
      if (!evidenceComplete
        || Math.abs(dto.confidence - Number(dto.unconditionalDirectionProbability)) > 1e-9
        || (signal && (
          Math.abs(finite(signal.directionalMass, -1) - Number(dto.directionalMass)) > 1e-9
          || Math.abs(finite(signal.conditionalConfidence, -1) - Number(dto.conditionalConfidence)) > 1e-9
          || Math.abs(finite(signal.unconditionalDirectionProbability, -1) - Number(dto.unconditionalDirectionProbability)) > 1e-9
          || String(signal.confidenceBasis ?? '') !== dto.confidenceBasis
        ))) {
        reasons.push('CANDIDATE_CONFIDENCE_EVIDENCE_INVALID');
      }
      const minimumMass = Math.max(0, Math.min(1, finite(this.config.get<number>('UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS'), .35)));
      const minimumConditional = Math.max(.5, Math.min(1, finite(this.config.get<number>('UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE'), .56)));
      const minimumMargin = Math.max(0, Math.min(1, finite(this.config.get<number>('UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN'), .03)));
      const directionalMargin = Math.abs((2 * Number(dto.unconditionalDirectionProbability)) - Number(dto.directionalMass));
      if (Number(dto.directionalMass) < minimumMass) reasons.push('CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD');
      if (Number(dto.conditionalConfidence) < minimumConditional) reasons.push('CANDIDATE_CONDITIONAL_CONFIDENCE_BELOW_THRESHOLD');
      if (!Number.isFinite(directionalMargin) || directionalMargin < minimumMargin) reasons.push('CANDIDATE_DIRECTIONAL_MARGIN_BELOW_THRESHOLD');
    } else if (dto.confidence < Number(runtime.minTradeConfidence)) reasons.push('PREDICTION_CONFIDENCE_TOO_LOW');
    const strategyScope = paperStrategyFilter(candidatePaper ? 'candidate' : 'standard');
    if (await this.positions.exists({ source: 'paper', paperDecisionKey: dto.decisionKey })) reasons.push('DECISION_ALREADY_PAPER_TRADED');
    if (await this.trades.exists({ source: 'paper', paperDecisionKey: dto.decisionKey })) reasons.push('DECISION_ALREADY_PAPER_TRADED');
    if (await this.positions.exists({ source: 'paper', signalId: dto.signalId })) reasons.push('SIGNAL_ALREADY_PAPER_TRADED');
    if (await this.trades.exists({ source: 'paper', signalId: dto.signalId })) reasons.push('SIGNAL_ALREADY_PAPER_TRADED');
    // A worker restart may regenerate a new signal id for the same closed
    // candle. Symbol + decision timestamp is the coordinator's stable key.
    const decisionAt = new Date(dto.timestamp);
    if (await this.positions.exists({ source: 'paper', symbol: dto.symbol, openedAt: decisionAt, ...strategyScope })) reasons.push('DECISION_ALREADY_PAPER_TRADED');
    if (await this.trades.exists({ source: 'paper', symbol: dto.symbol, openedAt: decisionAt, ...strategyScope })) reasons.push('DECISION_ALREADY_PAPER_TRADED');
    // The labels and locked evaluation assume one active position per symbol.
    // Allowing a fresh candidate every minute while an older trade is still
    // open multiplies the same market exposure, distorts paper PnL and feeds
    // highly correlated outcomes back into research.
    if (candidatePaper && await this.positions.exists({
      source: 'paper',
      symbol: dto.symbol,
      status: { $in: activePaperStatuses },
      ...strategyScope
    })) {
      reasons.push('CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN');
    }
    const openPositions = await this.positions.countDocuments({ source: 'paper', status: { $in: activePaperStatuses }, ...strategyScope });
    const candidateLimits = candidatePaper ? candidatePaperRiskLimits(this.config) : null;
    const maxOpenPositions = candidatePaper
      ? candidateLimits!.maxOpenPositions
      : Number(runtime.maxOpenPositions);
    if (openPositions >= maxOpenPositions) reasons.push('MAX_OPEN_POSITIONS_REACHED');
    const spreadLimit = dto.symbol === 'XAUUSD'
      ? (this.config.get<number>('MAX_SPREAD_XAUUSD_POINTS') ?? 80)
      : dto.symbol === 'DJIUSD'
        ? (this.config.get<number>('MAX_SPREAD_DJIUSD_POINTS') ?? 800)
        : (this.config.get<number>('MAX_SPREAD_EURUSD_POINTS') ?? 25);
    if (dto.spreadPoints > spreadLimit) reasons.push('SPREAD_TOO_HIGH');
    if (await this.newsBlackout(dto.symbol, new Date(dto.timestamp))) reasons.push('NEWS_BLACKOUT_ACTIVE');

    const [allTrades, activePositions] = await Promise.all([
      this.trades.find({ source: 'paper', result: { $in: ['win', 'loss', 'breakeven'] }, ...strategyScope }).sort({ closedAt: 1 }).lean() as Promise<RecordDocument[]>,
      this.positions.find({ source: 'paper', status: { $in: activePaperStatuses }, ...strategyScope }).lean() as Promise<RecordDocument[]>
    ]);
    const initialBalance = candidatePaper
      ? candidateLimits!.initialBalance
      : this.config.get<number>('BACKTEST_INITIAL_BALANCE') ?? 10_000;
    const risk = paperRiskSnapshot(initialBalance, allTrades, activePositions, new Date(dto.timestamp));
    const maxTradesPerDay = candidatePaper
      ? candidateLimits!.maxTradesPerDay
      : Number(runtime.maxTradesPerDay);
    if (risk.todayOpenedCount >= maxTradesPerDay) reasons.push('MAX_TRADES_PER_DAY_REACHED');
    const maxConsecutiveLosses = candidatePaper ? candidateLimits!.maxConsecutiveLosses : Number(runtime.maxConsecutiveLosses);
    if (risk.consecutiveLosses >= maxConsecutiveLosses) reasons.push('MAX_CONSECUTIVE_LOSSES_REACHED');
    const maxDailyDrawdown = candidatePaper ? candidateLimits!.maxDailyDrawdown : Number(runtime.maxDailyDrawdown);
    const maxTotalDrawdown = candidatePaper ? candidateLimits!.maxTotalDrawdown : Number(runtime.maxTotalDrawdown);
    if (risk.dailyDrawdown >= maxDailyDrawdown) reasons.push('MAX_DAILY_DRAWDOWN_REACHED');
    if (risk.totalDrawdown >= maxTotalDrawdown) reasons.push('MAX_TOTAL_DRAWDOWN_REACHED');
    const versions = Object.values(dto.modelVersions ?? {});
    if (versions.length) {
      const allowedStatuses = candidatePaper
        ? ['trained', 'rejected']
        : ['trained', 'validated', 'backtested', 'shadow_testing', 'approved', 'deployed'];
      const count = await this.modelVersions.countDocuments({ modelVersion: { $in: versions }, status: { $in: allowedStatuses } });
      if (count !== new Set(versions).size) reasons.push('MODEL_VERSION_NOT_REGISTERED');
    }
    return [...new Set(reasons)];
  }

  private async newsBlackout(symbol: string, timestamp: Date): Promise<boolean> {
    const currencies: Record<string, string[]> = { EURUSD: ['EUR', 'USD'], GBPUSD: ['GBP', 'USD'], USDJPY: ['USD', 'JPY'], XAUUSD: ['XAU', 'USD'], DJIUSD: ['USD'] };
    const before = (this.config.get<number>('NEWS_BLACKOUT_BEFORE_MINUTES') ?? 15) * 60_000;
    const after = (this.config.get<number>('NEWS_BLACKOUT_AFTER_MINUTES') ?? 15) * 60_000;
    return Boolean(await this.economicEvents.exists({ currency: { $in: currencies[symbol] ?? [] }, impactLevel: 'high', scheduledAt: { $gte: new Date(timestamp.getTime() - after), $lte: new Date(timestamp.getTime() + before) } }));
  }

  private async paperEquity(initialBalance: number, scope: PaperEquityScope = 'all'): Promise<number> {
    const strategyFilter = paperStrategyFilter(scope);
    const [closed, open] = await Promise.all([
      this.trades.find({ source: 'paper', result: { $in: ['win', 'loss', 'breakeven'] }, ...strategyFilter }).lean() as Promise<RecordDocument[]>,
      this.positions.find({ source: 'paper', status: { $in: activePaperStatuses }, ...strategyFilter }).lean() as Promise<RecordDocument[]>
    ]);
    return initialBalance + closed.reduce((sum, trade) => sum + finite(trade.pnl), 0) + open.reduce((sum, position) => sum + finite(position.unrealizedPnl), 0);
  }

  private pricePnl(symbol: string, lot: number, entry: number, exit: number): number {
    return paperPricePnl(symbol, lot, entry, exit);
  }

  private positionPnl(position: RecordDocument, exit: number): number {
    return signedPaperPnl(position, exit);
  }

  private async closePosition(position: RecordDocument, rawExit: number, closedAt: Date, spreadPoints: number, reason: string): Promise<void> {
    const spreadPrice = spreadPoints * pointSize(String(position.symbol));
    const slippage = Math.max(spreadPrice * .15, Math.abs(finite(position.entryPrice) - finite(position.stopLoss)) * .01);
    // `paperExitDecision` returns an executable bid (long) or ask (short).
    // Applying half-spread here again would double-charge every barrier exit.
    const exitPrice = position.direction === 'buy' ? rawExit - slippage : rawExit + slippage;
    const pnl = this.positionPnl(position, exitPrice);
    const initialRisk = Math.max(Number.EPSILON, finite(position.initialRisk, Math.abs(this.positionPnl(position, finite(position.stopLoss)))));
    const finalR = pnl / initialRisk;
    const maxFavorableR = Math.max(finite(position.maxFavorableR), finalR, 0);
    const maxAdverseR = Math.min(finite(position.maxAdverseR), finalR, 0);
    const peakToExitGivebackR = Math.max(0, maxFavorableR - finalR);
    const maxFavorableAt = maxFavorableR > finite(position.maxFavorableR) + 1e-9
      ? closedAt
      : position.maxFavorableAt ?? null;
    const maxAdverseAt = maxAdverseR < finite(position.maxAdverseR) - 1e-9
      ? closedAt
      : position.maxAdverseAt ?? null;
    const result = pnl > .01 ? 'win' : pnl < -.01 ? 'loss' : 'breakeven';
    const decisionKey = String(position.paperDecisionKey ?? `legacy:${position.positionId}`);
    const tradeId = stablePaperId('paper_trade', decisionKey);
    const orderLookup = position.paperDecisionKey
      ? { status: 'filled', $or: [{ paperDecisionKey: position.paperDecisionKey }, { signalId: position.signalId }] }
      : { status: 'filled', signalId: position.signalId };
    const order = await this.orders.findOne(orderLookup).lean() as RecordDocument | null;
    const candidatePaper = position.strategy === 'unified_candidate';
    const pnlBase = candidatePaper
      ? candidatePaperRiskLimits(this.config).initialBalance
      : this.config.get<number>('BACKTEST_INITIAL_BALANCE') ?? 10_000;
    await this.trades.updateOne(
      { source: 'paper', positionId: position.positionId },
      {
        $setOnInsert: {
          tradeId,
          signalId: position.signalId,
          orderId: order?.orderId ?? position.orderId,
          positionId: position.positionId,
           paperDecisionKey: position.paperDecisionKey,
           symbol: position.symbol,
           strategy: position.strategy ?? 'standard',
           direction: position.direction,
          lot: position.lot,
          entryPrice: position.entryPrice,
          exitPrice,
          stopLoss: position.stopLoss,
          takeProfit: position.takeProfit,
          openedAt: position.openedAt,
          closedAt,
          pnl,
           pnlPercent: pnl / pnlBase,
          rMultiple: finalR,
          fees: 0,
          spreadCost: Math.abs(this.pricePnl(
            String(position.symbol),
            finite(position.lot),
            rawExit,
            rawExit + (spreadPrice / 2)
          )),
          slippageCost: Math.abs(this.pricePnl(
            String(position.symbol),
            finite(position.lot),
            rawExit,
            exitPrice
          )),
          maxFavorableR,
          maxAdverseR,
          maxFavorableAt,
          maxAdverseAt,
          peakToExitGivebackR,
          peakUnrealizedPnl: finite(position.peakUnrealizedPnl),
          troughUnrealizedPnl: finite(position.troughUnrealizedPnl),
          barsHeld: Math.max(0, Math.trunc(finite(position.barsHeld))),
          exitLearningSummary: {
            policyVersion: position.exitPolicyVersion ?? EXIT_LEARNING_POLICY_VERSION,
            lastRecommendation: position.lastExitRecommendation ?? 'hold',
            maxFavorableR,
            maxAdverseR,
            peakToExitGivebackR,
            shadowOnly: true
          },
          result,
           reason,
           modelVersions: position.modelVersions ?? {},
           auditLineage: position.auditLineage ?? {
             strategy: position.strategy ?? 'standard',
             source: 'paper',
             lane: candidatePaper ? 'candidate_paper' : 'approved_shadow',
             executionEligible: false,
             riskGuardAllowed: false,
             mt5OrderAllowed: false
           },
           source: 'paper'
        }
      },
      { upsert: true }
    );
    await this.positions.updateOne(
      { _id: position._id, source: 'paper', status: 'closing' },
      {
        $set: {
          status: 'closed',
          closedAt,
          lastMarkedCandleTime: closedAt,
          lastPrice: exitPrice,
          pnl,
          unrealizedPnl: 0,
          maxFavorableR,
          maxAdverseR
        },
        $unset: { closingStartedAt: 1 }
      }
    );
    try {
      await this.matureExitPath(
        String(position.positionId),
        tradeId,
        exitPrice,
        pnl,
        finalR,
        reason,
        closedAt
      );
    } catch {
      // Research-label reconciliation is intentionally non-blocking. A
      // telemetry failure must never reopen or duplicate a completed trade.
    }
  }
}

@Controller('paper')
export class PaperTradingController {
  constructor(private readonly paper: PaperTradingService, private readonly config: ConfigService) {}
  private assertInternal(secret: string | undefined): void {
    const expected = this.config.getOrThrow<string>('API_INTERNAL_SECRET');
    const received = secret ?? '';
    if (received.length !== expected.length || !timingSafeEqual(Buffer.from(received), Buffer.from(expected))) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }
  @Get('status') status(): Promise<Record<string, unknown>> { return this.paper.status(); }
  @Get('exit-learning/dataset') exitLearningDataset(
    @Query('limit') raw: string | undefined,
    @Query('symbol') symbol: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.paper.exitLearningDataset(
      Math.max(1_000, Math.min(100_000, Number.parseInt(raw ?? '', 10) || 50_000)),
      symbol
    );
  }
  @Get('exit-learning/momentum-thesis-shadow') momentumThesisExitShadow(
    @Query('limit') raw: string | undefined,
    @Query('symbol') symbol: string | undefined,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.paper.momentumThesisExitShadowReport(
      Math.max(1_000, Math.min(100_000, Number.parseInt(raw ?? '', 10) || 50_000)),
      symbol
    );
  }
  @Post('open') open(@Body() dto: OpenPaperPositionDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.paper.open(dto); }
  @Post('mark') mark(@Body() dto: MarkPaperPositionsDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> { this.assertInternal(secret); return this.paper.mark(dto); }
}

@Module({ imports: [ModelsModule, RuntimeSettingsModule], controllers: [PaperTradingController], providers: [PaperTradingService], exports: [PaperTradingService] })
export class PaperTradingModule {}
