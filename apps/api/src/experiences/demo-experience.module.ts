import { BadRequestException, Body, Controller, ForbiddenException, Get, Headers, Injectable, Module, Optional, Post, Query } from '@nestjs/common';
import { ConfigService } from '@nestjs/config';
import { InjectModel } from '@nestjs/mongoose';
import { Type } from 'class-transformer';
import { ArrayMaxSize, ArrayMinSize, IsArray, IsIn, IsInt, IsISO8601, IsNumber, IsObject, IsOptional, IsString, Matches, Max, MaxLength, Min } from 'class-validator';
import { createHash, timingSafeEqual } from 'node:crypto';
import type { Model } from 'mongoose';
import { ModelsModule } from '../database/models.module';
import { buildEntryTimingReplay } from './entry-timing-replay';
import {
  attachEntryReplayTickEvidence,
  boundedEntryReplayTickBatches,
  deriveEntryReplayTickRequirements,
  ENTRY_REPLAY_TICK_QUERY_CONTRACT,
  sortedTickRangeSlice
} from './entry-replay-tick-evidence';
import { causalTradeOutcomeProjection, deriveCausalTradeOutcome } from '../reports/trade-outcome-contract';
import { enrichTradesWithPathTelemetry } from '../reports/trade-learning-scorecard';

type RecordDocument = Record<string, any>;
export type DemoStrategy = 'fast_scalp' | 'rl_demo' | 'unified_candidate' | 'unified_learning_canary';
export type DemoExecutionStatus = 'observed' | 'shadow' | 'not_attempted' | 'blocked' | 'rejected' | 'filled' | 'opened' | 'closed';
export type DemoProbabilityMap = { '-1': number; '0': number; '1': number };

const ENTRY_QUALITY_TRACKED_SYMBOLS = [
  'XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY', 'DJIUSD'
] as const;
const ENTRY_REPLAY_TICK_QUERY_BATCH_RANGES = 64;
const ENTRY_REPLAY_MAX_TICKS_PER_BATCH = 20_000;
const ENTRY_REPLAY_MAX_EVENT_WINDOW_MS_PER_BATCH = 30 * 60_000;
const ENTRY_REPLAY_MAX_TICKS_RESIDENT_PER_SCOPE = 400_000;
const LEARNING_CANARY_MAX_PATH_OBSERVATIONS = 100_000;

const adaptiveStrategy = (value: unknown): value is DemoStrategy =>
  value === 'fast_scalp' || value === 'rl_demo' || value === 'unified_candidate' || value === 'unified_learning_canary';
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const uniqueReasons = (values: unknown): string[] => Array.isArray(values)
  ? [...new Set(values.filter((value): value is string => typeof value === 'string' && value.length > 0).map((value) => value.slice(0, 160)))].slice(0, 32)
  : [];
const boundedSourceModelVersions = (value: unknown): Record<string, string> => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return {};
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    .filter(([key, version]) =>
      /^[A-Za-z0-9_.:-]{1,96}$/.test(key)
      && typeof version === 'string'
      && version.trim().length > 0)
    .slice(0, 32)
    .map(([key, version]) => [key, String(version).trim().slice(0, 200)]));
};
const boundedAuditValue = (value: unknown, depth = 0): unknown => {
  if (depth > 6) return null;
  if (typeof value === 'number') return Number.isFinite(value)
    ? Math.max(-1_000_000, Math.min(1_000_000, value))
    : null;
  if (typeof value === 'boolean' || value === null) return value;
  if (typeof value === 'string') return value.trim().slice(0, 200);
  if (Array.isArray(value)) return value.slice(0, 32)
    .map((item) => boundedAuditValue(item, depth + 1));
  if (!value || typeof value !== 'object') return null;
  return Object.fromEntries(Object.entries(value as Record<string, unknown>)
    .filter(([key]) => /^[A-Za-z0-9_.:-]{1,96}$/.test(key))
    .slice(0, 64)
    .map(([key, item]) => [key, boundedAuditValue(item, depth + 1)]));
};
const boundedDemoExpertBlend = (value: unknown): Record<string, unknown> | undefined => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  const source = value as Record<string, unknown>;
  const contract = String(source.contractVersion ?? source.schemaVersion ?? '');
  const totalWeight = finite(source.totalWeight ?? source.effectiveExternalWeight, Number.NaN);
  if (
    contract !== 'bounded-demo-expert-blend-v1'
    || source.demoOnly !== true
    || source.singleCoordinator !== true
    || source.executionAuthority !== false
    || !Number.isFinite(totalWeight)
    || totalWeight < 0
    || totalWeight > .15 + 1e-9
  ) return undefined;
  return boundedAuditValue(source) as Record<string, unknown>;
};
const experienceId = (signalId: string): string => `demo_exp_${signalId}`.slice(0, 200);
const rounded = (value: number, digits = 6): number =>
  Number.isFinite(value) ? Number(value.toFixed(digits)) : 0;
const nullableBoundedNumber = (
  value: unknown,
  minimum: number,
  maximum: number
): number | null => typeof value === 'number' && Number.isFinite(value)
  ? Math.max(minimum, Math.min(maximum, value))
  : null;
const boundedTimestamp = (value: unknown): string | null => {
  const date = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(date.getTime()) ? date.toISOString() : null;
};
type CanaryDecisionClock = {
  decisionTimestamp: string;
  recordedDecisionTimestamp: string | null;
  source: 'experience_decision_timestamp' | 'signal_created_at_fallback_v1';
};
const canaryDecisionClock = (
  experience: RecordDocument,
  trade?: RecordDocument,
  signal?: RecordDocument
): CanaryDecisionClock | null => {
  const stateTimestamp = boundedTimestamp(experience.timestamp);
  const recordedDecisionTimestamp = boundedTimestamp(experience.decisionTimestamp);
  const openedTimestamp = boundedTimestamp(trade?.openedAt);
  const stateAt = Date.parse(stateTimestamp ?? '');
  const recordedAt = Date.parse(recordedDecisionTimestamp ?? '');
  const openedAt = Date.parse(openedTimestamp ?? '');
  const withinDecisionWindow = (candidate: number): boolean =>
    Number.isFinite(stateAt)
    && Number.isFinite(candidate)
    && stateAt <= candidate
    && candidate - stateAt <= 5 * 60_000
    && (!Number.isFinite(openedAt) || candidate <= openedAt);
  if (withinDecisionWindow(recordedAt)) {
    return {
      decisionTimestamp: new Date(recordedAt).toISOString(),
      recordedDecisionTimestamp,
      source: 'experience_decision_timestamp'
    };
  }
  const lineage = signal?.auditLineage && typeof signal.auditLineage === 'object'
    ? signal.auditLineage as Record<string, unknown>
    : {};
  const signalAt = Date.parse(boundedTimestamp(signal?.createdAt) ?? '');
  const exactIdentity = Boolean(
    signal
    && String(signal.signalId ?? '') === String(experience.signalId ?? '')
    && String(signal.decisionKey ?? '') === String(experience.decisionKey ?? '')
    && String(signal.symbol ?? '').trim().toUpperCase()
      === String(experience.symbol ?? '').trim().toUpperCase()
    && lineage.lane === 'unified_learning_canary'
  );
  if (!exactIdentity || !withinDecisionWindow(signalAt)) return null;
  return {
    decisionTimestamp: new Date(signalAt).toISOString(),
    recordedDecisionTimestamp,
    source: 'signal_created_at_fallback_v1'
  };
};
const boundedExitText = (value: unknown, maximum = 160): string | null => {
  if (typeof value !== 'string') return null;
  const clean = value.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, maximum);
  return clean || null;
};
const exitLearningSummaryKeys = [
  'schemaVersion', 'policyVersion', 'mode', 'dataSource', 'lastRecommendation',
  'shadowOnly', 'currentR', 'maxFavorableR', 'maxAdverseR',
  'peakToExitGivebackR', 'peakUnrealizedPnl', 'troughUnrealizedPnl',
  'realizedGrossPnl', 'realizedTransactionCosts'
] as const;
const sanitizeExitLearningSummary = (value: unknown): Record<string, string | number | boolean> | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const source = value as Record<string, unknown>;
  const sanitized: Record<string, string | number | boolean> = {};
  for (const key of exitLearningSummaryKeys) {
    const item = source[key];
    if (typeof item === 'boolean') {
      sanitized[key] = item;
      continue;
    }
    if (typeof item === 'number' && Number.isFinite(item)) {
      sanitized[key] = Math.max(-1_000_000_000, Math.min(1_000_000_000, item));
      continue;
    }
    const text = boundedExitText(item, 120);
    if (text !== null) sanitized[key] = text;
  }
  return Object.keys(sanitized).length ? sanitized : null;
};

function demoReliabilityCohort(records: RecordDocument[]): Record<string, unknown> {
  const closed = records.filter((item) => item.executionStatus === 'closed');
  const pnlValues = closed.map((item) => finite(item.realizedPnl));
  const returnValues = closed
    .map((item) => finite(item.rewardReturn, Number.NaN))
    .filter(Number.isFinite);
  const wins = pnlValues.filter((value) => value > 0);
  const losses = pnlValues.filter((value) => value < 0);
  const sampleCount = closed.length;
  const grossProfit = wins.reduce((sum, value) => sum + value, 0);
  const grossLoss = Math.abs(losses.reduce((sum, value) => sum + value, 0));
  let cumulative = 0;
  let peak = 0;
  let maximumDrawdownMoney = 0;
  for (const pnl of pnlValues) {
    cumulative += pnl;
    peak = Math.max(peak, cumulative);
    maximumDrawdownMoney = Math.max(maximumDrawdownMoney, peak - cumulative);
  }
  const directional = closed.filter((item) =>
    (item.executedAction === -1 || item.executedAction === 1)
    && (item.labelDirection === -1 || item.labelDirection === 1)
  );
  const directionalAccuracy = directional.length
    ? directional.filter((item) => item.executedAction === item.labelDirection).length / directional.length
    : null;
  const averageNetReturn = returnValues.length
    ? returnValues.reduce((sum, value) => sum + value, 0) / returnValues.length
    : null;
  const totalPnl = pnlValues.reduce((sum, value) => sum + value, 0);
  const averagePnl = sampleCount ? totalPnl / sampleCount : null;
  const evidenceStatus = sampleCount < 30
    ? 'insufficient'
    : sampleCount < 100
      ? 'preliminary'
      : 'reviewable';
  const positiveEvidence = sampleCount >= 100
    && grossLoss > 0
    && grossProfit / grossLoss > 1
    && (averageNetReturn !== null ? averageNetReturn > 0 : averagePnl !== null && averagePnl > 0);
  const countBy = (field: 'exitOutcomeClass' | 'trailingCaptureClass'): Record<string, number> =>
    closed.reduce<Record<string, number>>((output, row) => {
      const key = typeof row[field] === 'string' && row[field] ? row[field] : 'unavailable';
      output[key] = (output[key] ?? 0) + 1;
      return output;
    }, {});
  return {
    closedTrades: sampleCount,
    wins: wins.length,
    losses: losses.length,
    breakeven: sampleCount - wins.length - losses.length,
    winRate: sampleCount ? rounded(wins.length / sampleCount) : 0,
    totalPnl: rounded(totalPnl),
    averagePnl: averagePnl === null ? null : rounded(averagePnl),
    grossProfit: rounded(grossProfit),
    grossLoss: rounded(grossLoss),
    profitFactor: grossLoss > 0 ? rounded(grossProfit / grossLoss) : null,
    averageNetReturn: averageNetReturn === null ? null : rounded(averageNetReturn),
    maximumDrawdownMoney: rounded(maximumDrawdownMoney),
    directionalSamples: directional.length,
    directionalAccuracy: directionalAccuracy === null ? null : rounded(directionalAccuracy),
    exitOutcomeClasses: countBy('exitOutcomeClass'),
    trailingCaptureClasses: countBy('trailingCaptureClass'),
    evidenceStatus,
    sampleMaturity: rounded(sampleCount / (sampleCount + 100)),
    minimumReviewableTrades: 100,
    conclusion: sampleCount < 100
      ? 'INSUFFICIENT_DEMO_SAMPLE'
      : positiveEvidence
        ? 'POSITIVE_DEMO_EVIDENCE_NOT_LIVE_PROOF'
        : 'NO_POSITIVE_DEMO_EDGE_DEMONSTRATED'
  };
}

export function buildDemoReliabilityMetrics(records: RecordDocument[]): Record<string, unknown> {
  // Canary PnL is deliberately absent: reliability is an approved/candidate
  // performance surface and must never present exploration as promotion data.
  const strategies = ['unified_candidate', 'fast_scalp', 'rl_demo'] as const;
  return {
    scope: 'closed_mt5_demo_trades_with_experience_enrichment',
    generatedAt: new Date().toISOString(),
    interpretation: 'demo_execution_evidence_not_profit_guarantee',
    overall: demoReliabilityCohort(records),
    byStrategy: Object.fromEntries(strategies.map((strategy) => [
      strategy,
      demoReliabilityCohort(records.filter((item) => item.strategy === strategy))
    ]))
  };
}

export type DemoMaturity = {
  marketReturn: number;
  rewardReturn: number;
  labelDirection: -1 | 0 | 1;
  actualCostReturn: number;
  totalCostReturn: number;
  costAppliedToRewardReturn: number;
  returnSemantics:
    | 'hypothetical_price_net_of_incremental_cost_v1'
    | 'broker_executable_fill_price_cost_embedded_v1';
};

/** Keep the market label independent from the action selected by a policy. */
export function calculateDemoMaturity(entryPrice: number, exitPrice: number, executedAction: -1 | 0 | 1, actualCostReturn: number): DemoMaturity {
  if (!Number.isFinite(entryPrice) || entryPrice <= 0 || !Number.isFinite(exitPrice) || exitPrice <= 0) {
    throw new BadRequestException('DEMO_EXPERIENCE_PRICE_INVALID');
  }
  if (![-1, 0, 1].includes(executedAction)) throw new BadRequestException('DEMO_EXPERIENCE_ACTION_INVALID');
  const boundedCost = Math.max(0, Math.min(1, finite(actualCostReturn)));
  const marketReturn = (exitPrice / entryPrice) - 1;
  const rewardReturn = (executedAction * marketReturn) - boundedCost;
  const labelDirection: -1 | 0 | 1 = marketReturn > boundedCost ? 1 : -marketReturn > boundedCost ? -1 : 0;
  return {
    marketReturn,
    rewardReturn,
    labelDirection,
    actualCostReturn: boundedCost,
    totalCostReturn: boundedCost,
    costAppliedToRewardReturn: boundedCost,
    returnSemantics: 'hypothetical_price_net_of_incremental_cost_v1'
  };
}

/**
 * MT5 entry and exit deal prices are executable fills. Their signed price
 * return therefore already contains spread and fill slippage. Keep the
 * separately resolved cost as provenance, but never subtract it a second
 * time from this broker-fill return. The exact net cash result remains the
 * independently stored `realizedPnl` from immutable MT5 deal history.
 */
export function calculateBrokerDemoMaturity(
  entryPrice: number,
  exitPrice: number,
  executedAction: -1 | 0 | 1,
  resolvedCostReturn: number
): DemoMaturity {
  const hypothetical = calculateDemoMaturity(
    entryPrice,
    exitPrice,
    executedAction,
    resolvedCostReturn
  );
  const marketReturn = hypothetical.marketReturn;
  return {
    ...hypothetical,
    rewardReturn: executedAction * marketReturn,
    labelDirection: marketReturn > 0 ? 1 : marketReturn < 0 ? -1 : 0,
    costAppliedToRewardReturn: 0,
    returnSemantics: 'broker_executable_fill_price_cost_embedded_v1'
  };
}

export function normalizeDemoProbabilities(value: Record<string, unknown>): DemoProbabilityMap {
  const keys = Object.keys(value).sort();
  if (keys.length !== 3 || keys[0] !== '-1' || keys[1] !== '0' || keys[2] !== '1') {
    throw new BadRequestException('DEMO_EXPERIENCE_PROBABILITY_KEYS_INVALID');
  }
  const probabilities = { '-1': finite(value['-1'], Number.NaN), '0': finite(value['0'], Number.NaN), '1': finite(value['1'], Number.NaN) };
  if (Object.values(probabilities).some((item) => !Number.isFinite(item) || item < 0 || item > 1)) {
    throw new BadRequestException('DEMO_EXPERIENCE_PROBABILITY_VALUE_INVALID');
  }
  const total = probabilities['-1'] + probabilities['0'] + probabilities['1'];
  if (Math.abs(total - 1) > .02) throw new BadRequestException('DEMO_EXPERIENCE_PROBABILITY_SUM_INVALID');
  return probabilities;
}

export function resolveActualCostReturn(payload: Record<string, unknown>, estimatedCostReturn: number): { value: number; source: 'broker' | 'estimated' | 'zero' } {
  for (const key of ['actual_cost_return', 'actualCostReturn', 'total_cost_return', 'totalCostReturn', 'execution_cost_return', 'executionCostReturn']) {
    const value = finite(payload[key], Number.NaN);
    if (Number.isFinite(value) && value >= 0 && value <= 1) return { value, source: 'broker' };
  }
  const componentKeys = ['commission_return', 'commissionReturn', 'spread_cost_return', 'spreadCostReturn', 'slippage_cost_return', 'slippageCostReturn', 'fee_return', 'feeReturn'];
  const suppliedComponents = componentKeys.map((key) => finite(payload[key], Number.NaN)).filter(Number.isFinite);
  if (suppliedComponents.length) return { value: Math.max(0, Math.min(1, suppliedComponents.reduce((sum, value) => sum + Math.max(0, value), 0))), source: 'broker' };
  const estimate = Math.max(0, Math.min(1, finite(estimatedCostReturn)));
  return estimate > 0 ? { value: estimate, source: 'estimated' } : { value: 0, source: 'zero' };
}

function brokerCostProvenance(
  payload: Record<string, unknown>,
  estimatedCostReturn: number,
  resolved: ReturnType<typeof resolveActualCostReturn>
): Record<string, unknown> {
  const optionalMoney = (key: string): number | null => {
    const value = finite(payload[key], Number.NaN);
    return Number.isFinite(value) ? value : null;
  };
  const nested = payload.transaction_cost_breakdown
    && typeof payload.transaction_cost_breakdown === 'object'
    && !Array.isArray(payload.transaction_cost_breakdown)
      ? payload.transaction_cost_breakdown as Record<string, unknown>
      : {};
  const nestedMoney = (key: string): number | null => {
    const value = finite(nested[key], Number.NaN);
    return Number.isFinite(value) ? value : null;
  };
  return {
    contractVersion: 'demo-broker-cost-provenance-v1',
    derivation: 'persisted_at_broker_close_v1',
    priceSource: 'mt5_executable_entry_and_exit_deal_fills',
    priceEmbeddedCosts: ['spread', 'fill_slippage'],
    rewardReturnCostApplication: 'none_cost_already_embedded_in_fill_prices',
    estimatedCostReturn: Math.max(0, Math.min(1, finite(estimatedCostReturn))),
    resolvedCostReturn: resolved.value,
    resolvedCostReturnSource: resolved.source,
    resolvedCostReturnAppliedToReward: false,
    realizedPnlSource: 'mt5_immutable_deal_history_net_cash_pnl',
    grossRealizedPnl: optionalMoney('gross_realized_pnl'),
    netRealizedPnl: optionalMoney('realized_pnl'),
    transactionCostBreakdownCurrency: {
      commission: nestedMoney('commission') ?? optionalMoney('commission'),
      swap: nestedMoney('swap') ?? optionalMoney('swap'),
      fee: nestedMoney('fee') ?? optionalMoney('fee'),
      total: nestedMoney('total') ?? optionalMoney('transaction_costs')
    }
  };
}

type DemoCostSource = 'broker' | 'estimated' | 'zero';

const demoCostSource = (value: unknown): value is DemoCostSource =>
  value === 'broker' || value === 'estimated' || value === 'zero';

function storedDemoCost(experience: RecordDocument): {
  value: number;
  source: DemoCostSource;
} {
  const actual = finite(experience.actualCostReturn, Number.NaN);
  if (Number.isFinite(actual) && actual >= 0 && actual <= 1) {
    return {
      value: actual,
      source: demoCostSource(experience.actualCostSource)
        ? experience.actualCostSource
        : actual > 0 ? 'estimated' : 'zero'
    };
  }
  const estimate = Math.max(0, Math.min(1, finite(experience.estimatedCostReturn)));
  return { value: estimate, source: estimate > 0 ? 'estimated' : 'zero' };
}

function exactPersistedBrokerCostProvenance(value: unknown): Record<string, unknown> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const item = value as Record<string, unknown>;
  const embeddedCosts = Array.isArray(item.priceEmbeddedCosts)
    ? item.priceEmbeddedCosts
    : [];
  const breakdown = item.transactionCostBreakdownCurrency
    && typeof item.transactionCostBreakdownCurrency === 'object'
    && !Array.isArray(item.transactionCostBreakdownCurrency)
    ? item.transactionCostBreakdownCurrency as Record<string, unknown>
    : null;
  const estimated = finite(item.estimatedCostReturn, Number.NaN);
  const resolved = finite(item.resolvedCostReturn, Number.NaN);
  if (
    item.contractVersion !== 'demo-broker-cost-provenance-v1'
    || item.derivation !== 'persisted_at_broker_close_v1'
    || item.priceSource !== 'mt5_executable_entry_and_exit_deal_fills'
    || embeddedCosts.length !== 2
    || embeddedCosts[0] !== 'spread'
    || embeddedCosts[1] !== 'fill_slippage'
    || item.rewardReturnCostApplication !== 'none_cost_already_embedded_in_fill_prices'
    || !Number.isFinite(estimated) || estimated < 0 || estimated > 1
    || !Number.isFinite(resolved) || resolved < 0 || resolved > 1
    || !demoCostSource(item.resolvedCostReturnSource)
    || item.resolvedCostReturnAppliedToReward !== false
    || item.realizedPnlSource !== 'mt5_immutable_deal_history_net_cash_pnl'
    || !breakdown
  ) return null;
  const optionalMoney = (candidate: unknown): number | null =>
    typeof candidate === 'number' && Number.isFinite(candidate) ? candidate : null;
  return {
    contractVersion: 'demo-broker-cost-provenance-v1',
    derivation: 'persisted_at_broker_close_v1',
    priceSource: 'mt5_executable_entry_and_exit_deal_fills',
    priceEmbeddedCosts: ['spread', 'fill_slippage'],
    rewardReturnCostApplication: 'none_cost_already_embedded_in_fill_prices',
    estimatedCostReturn: estimated,
    resolvedCostReturn: resolved,
    resolvedCostReturnSource: item.resolvedCostReturnSource,
    resolvedCostReturnAppliedToReward: false,
    realizedPnlSource: 'mt5_immutable_deal_history_net_cash_pnl',
    grossRealizedPnl: optionalMoney(item.grossRealizedPnl),
    netRealizedPnl: optionalMoney(item.netRealizedPnl),
    transactionCostBreakdownCurrency: {
      commission: optionalMoney(breakdown.commission),
      swap: optionalMoney(breakdown.swap),
      fee: optionalMoney(breakdown.fee),
      total: optionalMoney(breakdown.total)
    }
  };
}

function readTimeBrokerCostProvenance(
  experience: RecordDocument,
  cost: { value: number; source: DemoCostSource }
): Record<string, unknown> {
  return {
    contractVersion: 'demo-broker-cost-provenance-v1',
    derivation: 'read_time_from_immutable_closed_demo_trade_v1',
    priceSource: 'mt5_executable_entry_and_exit_deal_fills',
    priceEmbeddedCosts: ['spread', 'fill_slippage'],
    rewardReturnCostApplication: 'none_cost_already_embedded_in_fill_prices',
    estimatedCostReturn: Math.max(0, Math.min(1, finite(experience.estimatedCostReturn))),
    resolvedCostReturn: cost.value,
    resolvedCostReturnSource: cost.source,
    resolvedCostReturnAppliedToReward: false,
    realizedPnlSource: 'mt5_immutable_deal_history_net_cash_pnl',
    persistedProvenanceAvailable: false,
    historicalPersistedReturnSemantics: 'legacy_unspecified',
    transactionCostBreakdownCurrency: {
      commission: null,
      swap: null,
      fee: null,
      total: null
    }
  };
}

/**
 * Project the return contract for API readers without mutating historical
 * rows. A legacy row is corrected only when an exact, closed broker Trade is
 * joined. New rows may also prove the same semantics from their persisted
 * close-time provenance if the Trade join is temporarily unavailable.
 */
function brokerMaturityReadProjection(
  experience: RecordDocument,
  trade?: RecordDocument
): (DemoMaturity & {
  actualCostSource: DemoCostSource;
  brokerCostProvenance: Record<string, unknown>;
}) | null {
  const action: -1 | 1 | null = experience.executedAction === 1
    ? 1
    : experience.executedAction === -1 ? -1 : null;
  if (action === null) return null;
  const tradeDirection = trade?.direction === 'buy'
    ? 1
    : trade?.direction === 'sell' ? -1 : null;
  const joinedTradeIsExact = Boolean(
    trade
    && String(trade.signalId ?? '') === String(experience.signalId ?? '')
    && tradeDirection === action
    && finite(trade.entryPrice, Number.NaN) > 0
    && finite(trade.exitPrice, Number.NaN) > 0
    && boundedTimestamp(trade.closedAt)
  );
  const persistedProvenance = exactPersistedBrokerCostProvenance(
    experience.brokerCostProvenance
  );
  const persistedBrokerContract = Boolean(
    experience.executionStatus === 'closed'
    && experience.returnSemantics === 'broker_executable_fill_price_cost_embedded_v1'
    && finite(experience.costAppliedToRewardReturn, Number.NaN) === 0
    && finite(experience.entryPrice, Number.NaN) > 0
    && finite(experience.exitPrice, Number.NaN) > 0
    && persistedProvenance
  );
  if (!joinedTradeIsExact && !persistedBrokerContract) return null;
  const entryPrice = joinedTradeIsExact ? finite(trade!.entryPrice) : finite(experience.entryPrice);
  const exitPrice = joinedTradeIsExact ? finite(trade!.exitPrice) : finite(experience.exitPrice);
  const cost = storedDemoCost(experience);
  return {
    ...calculateBrokerDemoMaturity(entryPrice, exitPrice, action, cost.value),
    actualCostSource: cost.source,
    brokerCostProvenance: persistedProvenance
      ?? readTimeBrokerCostProvenance(experience, cost)
  };
}

class RecordDemoExperienceDto {
  @IsString() @MaxLength(160) @Matches(/^[a-zA-Z0-9._:-]+$/) signalId!: string;
  @IsOptional() @IsString() @MaxLength(256) @Matches(/^[a-zA-Z0-9._:+-]+$/) decisionKey?: string;
  @IsIn(['fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']) strategy!: DemoStrategy;
  @IsString() @MaxLength(200) modelVersion!: string;
  @IsString() @MaxLength(24) @Matches(/^[A-Z0-9._-]+$/) symbol!: string;
  @IsString() @MaxLength(12) @Matches(/^[A-Z0-9]+$/) timeframe!: string;
  @IsISO8601() timestamp!: string;
  @IsISO8601() decisionTimestamp!: string;
  @IsArray() @ArrayMinSize(1) @ArrayMaxSize(512) @IsString({ each: true }) @MaxLength(96, { each: true }) @Matches(/^[a-zA-Z0-9_.:-]+$/, { each: true }) featureNames!: string[];
  @IsArray() @ArrayMinSize(1) @ArrayMaxSize(512) @IsNumber({ allowInfinity: false, allowNaN: false }, { each: true }) @Min(-1_000_000, { each: true }) @Max(1_000_000, { each: true }) features!: number[];
  @IsIn([-1, 0, 1]) rawPrediction!: -1 | 0 | 1;
  @IsIn([-1, 0, 1]) executedAction!: -1 | 0 | 1;
  @IsObject() probabilities!: Record<string, unknown>;
  @IsNumber({ allowInfinity: false, allowNaN: false }) @Min(0) @Max(1) confidence!: number;
  @IsNumber({ allowInfinity: false, allowNaN: false }) @Min(Number.EPSILON) entryPrice!: number;
  @IsNumber({ allowInfinity: false, allowNaN: false }) @Min(0) @Max(1_000_000) spreadPoints!: number;
  @IsNumber({ allowInfinity: false, allowNaN: false }) @Min(0) @Max(1) estimatedCostReturn!: number;
  @IsIn(['observed', 'shadow', 'not_attempted', 'blocked', 'rejected', 'filled', 'opened']) executionStatus!: Exclude<DemoExecutionStatus, 'closed'>;
  @IsArray() @ArrayMaxSize(32) @IsString({ each: true }) @MaxLength(160, { each: true }) blockReasons!: string[];
  @IsOptional() @IsObject() sourceModelVersions?: Record<string, unknown>;
  @IsOptional() @IsString() @MaxLength(24) @Matches(/^[A-Z0-9._-]+$/) trainingSymbol?: string;
  @IsOptional() @IsString() @MaxLength(180) coordinatorBundleId?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) sourceModelVersionsHash?: string;
  @IsOptional() @IsString() @Matches(/^[a-f0-9]{64}$/) featureVectorHash?: string;
  @IsOptional() @IsString() @IsIn(['unified-market-v7']) stateVersion?: string;
  @IsOptional() @IsInt() @Min(1) @Max(512) featureCount?: number;
  @IsOptional() @IsString() @IsIn(['single-symbol-supervised-v1']) trainingScopeContract?: string;
  @IsOptional() @IsString() @IsIn(['explicit_tagged_experience_only']) experienceUse?: string;
  @IsOptional() @IsObject() expertBlend?: Record<string, unknown>;
  @IsIn(['demo']) source!: 'demo';
}

class DemoTrainingQueryDto {
  @IsIn(['fast_scalp', 'rl_demo', 'unified_candidate', 'unified_learning_canary']) strategy!: DemoStrategy;
  @Type(() => Number) @IsInt() @Min(1) @Max(2_000) limit = 500;
}

class LearningCanaryTrainingQueryDto {
  @Type(() => Number) @IsInt() @Min(1) @Max(2_000) limit = 500;
}

export type DemoExecutionUpdate = {
  signalId: string;
  decisionKey?: string;
  strategy: DemoStrategy;
  modelVersion: string;
  symbol: string;
  timeframe: string;
  timestamp: Date;
  direction: 'buy' | 'sell';
  confidence: number;
  status: 'blocked' | 'rejected' | 'filled';
  orderId: string;
  entryPrice: number;
  lot: number;
  stopLoss: number;
  takeProfit: number;
  blockReasons: string[];
};

export type DemoCloseUpdate = {
  signalId: string;
  positionId: string;
  tradeId: string;
  entryPrice: number;
  exitPrice: number;
  pnl: number;
  closedAt: Date;
  actualCostPayload: Record<string, unknown>;
};

@Injectable()
export class DemoExperienceService {
  constructor(
    @InjectModel('DemoExperience') private readonly experiences: Model<RecordDocument>,
    @Optional() @InjectModel('Trade') private readonly trades?: Model<RecordDocument>,
    @Optional() @InjectModel('MarketCandle') private readonly marketCandles?: Model<RecordDocument>,
    @Optional() @InjectModel('MarketTick') private readonly marketTicks?: Model<RecordDocument>,
    @Optional() @InjectModel('Signal') private readonly signals?: Model<RecordDocument>,
    @Optional() @InjectModel('Position') private readonly positions?: Model<RecordDocument>,
    @Optional() @InjectModel('ExitLearningObservation')
    private readonly exitLearningObservations?: Model<RecordDocument>
  ) {}

  private async canarySignals(signalIds: string[]): Promise<Map<string, RecordDocument>> {
    if (!this.signals || !signalIds.length) return new Map();
    const rows = await this.signals.find({ signalId: { $in: signalIds } }).select({
      signalId: 1, decisionKey: 1, symbol: 1, createdAt: 1, auditLineage: 1
    }).lean() as RecordDocument[];
    return new Map(rows.flatMap((row) => {
      const signalId = typeof row.signalId === 'string' ? row.signalId.trim() : '';
      return signalId ? [[signalId, row] as const] : [];
    }));
  }

  private async canaryTradesWithPositionLineage(
    trades: RecordDocument[]
  ): Promise<RecordDocument[]> {
    if (!this.positions || !trades.length) return trades;
    const positionIds = [...new Set(trades.flatMap((trade) =>
      typeof trade.positionId === 'string' && trade.positionId.trim()
        ? [trade.positionId.trim()]
        : []
    ))];
    if (!positionIds.length) return trades;
    const positions = await this.positions.find({
      positionId: { $in: positionIds }
    }).select({
      positionId: 1, signalId: 1, symbol: 1, brokerSymbol: 1, auditLineage: 1
    }).lean() as RecordDocument[];
    const byPosition = new Map(positions.flatMap((position) => {
      const positionId = typeof position.positionId === 'string'
        ? position.positionId.trim()
        : '';
      return positionId ? [[positionId, position] as const] : [];
    }));
    return trades.map((trade) => {
      const position = byPosition.get(String(trade.positionId ?? ''));
      if (!position
        || String(position.signalId ?? '') !== String(trade.signalId ?? '')
        || String(position.symbol ?? '').trim().toUpperCase()
          !== String(trade.symbol ?? '').trim().toUpperCase()) return trade;
      const tradeAudit = trade.auditLineage && typeof trade.auditLineage === 'object'
        ? trade.auditLineage as Record<string, unknown>
        : {};
      const positionAudit = position.auditLineage && typeof position.auditLineage === 'object'
        ? position.auditLineage as Record<string, unknown>
        : {};
      const positionBrokerMinimum = positionAudit.brokerMinimumDistanceLineage;
      return {
        ...trade,
        brokerSymbol: typeof trade.brokerSymbol === 'string' && trade.brokerSymbol.trim()
          ? trade.brokerSymbol
          : position.brokerSymbol,
        auditLineage: {
          ...tradeAudit,
          ...(tradeAudit.brokerMinimumDistanceLineage === undefined
            && positionBrokerMinimum !== undefined
            ? { brokerMinimumDistanceLineage: positionBrokerMinimum }
            : {})
        }
      };
    });
  }

  private async stratifiedLearningCanaryRows(
    limit: number,
    projection?: Record<string, 0 | 1>
  ): Promise<{
    rows: RecordDocument[];
    coverage: Record<string, unknown>;
  }> {
    const boundedLimit = Math.max(1, Math.min(2_000, Math.trunc(limit)));
    const baseQuota = Math.floor(boundedLimit / ENTRY_QUALITY_TRACKED_SYMBOLS.length);
    const remainder = boundedLimit % ENTRY_QUALITY_TRACKED_SYMBOLS.length;
    const bySymbol: Record<string, { requested: number; returned: number }> = {};
    const batches = await Promise.all(ENTRY_QUALITY_TRACKED_SYMBOLS.map(async (symbol, index) => {
      const quota = baseQuota + (index < remainder ? 1 : 0);
      bySymbol[symbol] = { requested: quota, returned: 0 };
      if (quota <= 0) return [] as RecordDocument[];
      let query: any = this.experiences.find({
        source: 'demo',
        strategy: 'unified_learning_canary',
        symbol,
        executionStatus: 'closed',
        maturity: 'mature',
        mature: true,
        explorationOnly: true,
        modelPromotionEligible: false,
        approvedPerformanceEligible: false,
        experienceUse: 'explicit_tagged_experience_only',
        featureCount: 242,
        stateVersion: 'unified-market-v7',
        trainingScopeContract: 'single-symbol-supervised-v1',
        'features.241': { $exists: true },
        'features.242': { $exists: false }
      }).sort({ maturedAt: -1, _id: -1 }).limit(quota);
      if (projection) query = query.select(projection);
      const loaded = await query.lean() as RecordDocument[];
      // Retain the query predicate as an explicit in-memory guard. It also
      // keeps tests and future alternate data adapters from mixing symbols.
      const exact = loaded.filter((row) =>
        String(row.symbol ?? '').trim().toUpperCase() === symbol
      ).slice(0, quota);
      bySymbol[symbol] = { requested: quota, returned: exact.length };
      return exact;
    }));
    const deduplicated = new Map<string, RecordDocument>();
    for (const row of batches.flat()) {
      const identity = typeof row.experienceId === 'string' && row.experienceId.trim()
        ? `experience:${row.experienceId.trim()}`
        : typeof row.signalId === 'string' && row.signalId.trim()
          ? `signal:${row.signalId.trim()}`
          : '';
      if (!identity || deduplicated.has(identity)) continue;
      deduplicated.set(identity, row);
    }
    const rows = [...deduplicated.values()].sort((left, right) => {
      const leftAt = Date.parse(boundedTimestamp(
        left.maturedAt ?? left.closedAt ?? left.decisionTimestamp ?? left.timestamp
      ) ?? '');
      const rightAt = Date.parse(boundedTimestamp(
        right.maturedAt ?? right.closedAt ?? right.decisionTimestamp ?? right.timestamp
      ) ?? '');
      return (Number.isFinite(rightAt) ? rightAt : Number.NEGATIVE_INFINITY)
        - (Number.isFinite(leftAt) ? leftAt : Number.NEGATIVE_INFINITY);
    });
    return {
      rows,
      coverage: {
        contractVersion: 'per-symbol-canary-feed-coverage-v1',
        requestedTotal: boundedLimit,
        returnedTotal: rows.length,
        trackedSymbols: [...ENTRY_QUALITY_TRACKED_SYMBOLS],
        bySymbol,
        globalNewestOnly: false,
        sessionInferenceApplied: false
      }
    };
  }

  async record(dto: RecordDemoExperienceDto): Promise<Record<string, unknown>> {
    if (dto.featureNames.length !== dto.features.length) throw new BadRequestException('DEMO_EXPERIENCE_FEATURE_LENGTH_MISMATCH');
    if (new Set(dto.featureNames).size !== dto.featureNames.length) throw new BadRequestException('DEMO_EXPERIENCE_FEATURE_NAMES_DUPLICATED');
    const probabilities = normalizeDemoProbabilities(dto.probabilities);
    const sourceModelVersions = boundedSourceModelVersions(dto.sourceModelVersions);
    if (dto.strategy === 'unified_learning_canary') {
      const canonical = Object.fromEntries(Object.entries(sourceModelVersions).sort(([left], [right]) => left.localeCompare(right)));
      const sourceHash = createHash('sha256').update(JSON.stringify(canonical)).digest('hex');
      const exactKeys = Object.keys(canonical).sort().join('\u001f') === ['unified15m', 'unified30m', 'unified5m'].join('\u001f');
      if (!exactKeys
        || dto.trainingSymbol !== dto.symbol
        || dto.coordinatorBundleId !== dto.modelVersion
        || dto.sourceModelVersionsHash !== sourceHash
        || dto.featureVectorHash !== createHash('sha256').update(JSON.stringify([dto.featureNames, dto.features])).digest('hex')
        || dto.stateVersion !== 'unified-market-v7'
        || dto.featureCount !== 242
        || dto.features.length !== 242
        || dto.trainingScopeContract !== 'single-symbol-supervised-v1'
        || dto.experienceUse !== 'explicit_tagged_experience_only') {
        throw new BadRequestException('UNIFIED_LEARNING_CANARY_LINEAGE_INVALID');
      }
    }
    const expertBlend = boundedDemoExpertBlend(dto.expertBlend);
    const existing = await this.experiences.findOne({ signalId: dto.signalId }).select({
      decisionKey: 1, strategy: 1, source: 1, symbol: 1, modelVersion: 1, executionStatus: 1, executedAction: 1,
      entryPrice: 1, exitPrice: 1, actualCostReturn: 1, actualCostSource: 1
    }).lean() as RecordDocument | null;
    if (existing && (
      existing.strategy !== dto.strategy
      || existing.source !== 'demo'
      || existing.symbol !== dto.symbol
      || existing.modelVersion !== dto.modelVersion
      || (existing.decisionKey && dto.decisionKey && existing.decisionKey !== dto.decisionKey)
    )) {
      throw new BadRequestException('DEMO_EXPERIENCE_IDENTITY_MISMATCH');
    }
    const terminal = dto.executionStatus === 'blocked' || dto.executionStatus === 'rejected';
    // Execution is authoritative once the broker path has produced a terminal or
    // opened state. A delayed feature POST may enrich that experience, but must
    // never roll it back or replace the action that was actually executed.
    const executionAuthoritative = existing
      ? ['opened', 'blocked', 'rejected', 'closed'].includes(String(existing.executionStatus))
      : false;
    const closedCost = existing?.actualCostSource === 'broker'
      ? Math.max(0, Math.min(1, finite(existing.actualCostReturn)))
      : dto.estimatedCostReturn;
    const closedReady = existing?.executionStatus === 'closed'
      && finite(existing.entryPrice) > 0
      && finite(existing.exitPrice) > 0
      && (existing.executedAction === 1 || existing.executedAction === -1);
    const closedMaturity = closedReady
      ? calculateBrokerDemoMaturity(
        existing.entryPrice,
        existing.exitPrice,
        existing.executedAction,
        closedCost
      )
      : {};
    const decisionFields = {
      ...(dto.decisionKey ? { decisionKey: dto.decisionKey } : {}),
      strategy: dto.strategy,
      source: 'demo',
      modelVersion: dto.modelVersion,
      symbol: dto.symbol,
      timeframe: dto.timeframe,
      timestamp: new Date(dto.timestamp),
      decisionTimestamp: new Date(dto.decisionTimestamp),
      featureNames: dto.featureNames,
      features: dto.features,
      rawPrediction: dto.rawPrediction,
      ...(!executionAuthoritative ? { executedAction: dto.executedAction } : {}),
      probabilities,
      confidence: dto.confidence,
      decisionEntryPrice: dto.entryPrice,
      spreadPoints: dto.spreadPoints,
      estimatedCostReturn: dto.estimatedCostReturn,
      sourceModelVersions,
      ...(dto.strategy === 'unified_learning_canary' ? {
        trainingSymbol: dto.trainingSymbol,
        coordinatorBundleId: dto.coordinatorBundleId,
        sourceModelVersionsHash: dto.sourceModelVersionsHash,
        featureVectorHash: dto.featureVectorHash,
        stateVersion: dto.stateVersion,
        featureCount: dto.featureCount,
        trainingScopeContract: dto.trainingScopeContract,
        experienceUse: dto.experienceUse,
        explorationOnly: true,
        modelPromotionEligible: false,
        approvedPerformanceEligible: false,
        automaticApprovalAllowed: false
      } : {}),
      ...(expertBlend ? { expertBlend } : {})
    };
    const lifecycleFields = executionAuthoritative
      ? existing?.executionStatus === 'closed'
        ? {
          trainingEligible: dto.strategy === 'unified_learning_canary' ? false : closedReady,
          ...closedMaturity,
          actualCostSource: existing.actualCostSource === 'broker' ? 'broker' : closedCost > 0 ? 'estimated' : 'zero'
        }
        : {}
      : {
        executionStatus: dto.executionStatus,
        blockReasons: uniqueReasons(dto.blockReasons),
        maturity: terminal ? 'excluded' : 'pending',
        mature: terminal,
        trainingEligible: false,
        ...(terminal ? { maturedAt: new Date() } : {})
      };
    await this.experiences.updateOne(
      { signalId: dto.signalId },
      {
        $set: { ...decisionFields, ...lifecycleFields },
        $setOnInsert: { experienceId: experienceId(dto.signalId), entryPrice: dto.entryPrice }
      },
      { upsert: true, runValidators: true }
    );
    return { recorded: true, created: !existing, experienceId: experienceId(dto.signalId), signalId: dto.signalId, executionStatus: executionAuthoritative ? existing?.executionStatus : dto.executionStatus };
  }

  async markExecution(update: DemoExecutionUpdate): Promise<void> {
    if (!adaptiveStrategy(update.strategy)) return;
    const alreadyClosed = await this.experiences.exists({ signalId: update.signalId, source: 'demo', executionStatus: 'closed' });
    if (alreadyClosed) return;
    const action: -1 | 1 = update.direction === 'buy' ? 1 : -1;
    const terminal = update.status === 'blocked' || update.status === 'rejected';
    const now = new Date();
    await this.experiences.updateOne(
      { signalId: update.signalId },
      {
        $set: {
          ...(update.decisionKey ? { decisionKey: update.decisionKey } : {}),
          orderId: update.orderId,
          direction: update.direction,
          executedAction: action,
          entryPrice: update.entryPrice,
          lot: update.lot,
          stopLoss: update.stopLoss,
          takeProfit: update.takeProfit,
          executionStatus: update.status === 'filled' ? 'opened' : update.status,
          blockReasons: uniqueReasons(update.blockReasons),
          maturity: terminal ? 'excluded' : 'pending',
          mature: terminal,
          trainingEligible: false,
          ...(update.status === 'filled' ? { openedAt: now } : {}),
          ...(terminal ? { maturedAt: now } : {})
        },
        $setOnInsert: {
          experienceId: experienceId(update.signalId),
          signalId: update.signalId,
          strategy: update.strategy,
          source: 'demo',
          modelVersion: update.modelVersion,
          symbol: update.symbol,
          timeframe: update.timeframe,
          timestamp: update.timestamp,
          decisionTimestamp: update.timestamp,
          featureNames: [],
          features: [],
          confidence: Math.max(0, Math.min(1, finite(update.confidence)))
        }
      },
      { upsert: true, runValidators: true }
    );
  }

  async markClosed(update: DemoCloseUpdate): Promise<void> {
    const existing = await this.experiences.findOne({ signalId: update.signalId, source: 'demo' }).lean() as RecordDocument | null;
    if (!existing || !adaptiveStrategy(existing.strategy)) return;
    const action: -1 | 0 | 1 = existing.executedAction === 1 ? 1 : existing.executedAction === -1 ? -1 : 0;
    const cost = resolveActualCostReturn(update.actualCostPayload, finite(existing.estimatedCostReturn));
    const maturity = calculateBrokerDemoMaturity(
      update.entryPrice,
      update.exitPrice,
      action,
      cost.value
    );
    const hasFeatures = Array.isArray(existing.features)
      && Array.isArray(existing.featureNames)
      && existing.features.length > 0
      && existing.features.length === existing.featureNames.length;
    await this.experiences.updateOne(
      { signalId: update.signalId, source: 'demo' },
      {
        $set: {
          positionId: update.positionId,
          tradeId: update.tradeId,
          entryPrice: update.entryPrice,
          exitPrice: update.exitPrice,
          realizedPnl: update.pnl,
          result: update.pnl > 0 ? 'win' : update.pnl < 0 ? 'loss' : 'breakeven',
          closedAt: update.closedAt,
          executionStatus: 'closed',
          blockReasons: [],
          ...maturity,
          actualCostSource: cost.source,
          brokerCostProvenance: brokerCostProvenance(
            update.actualCostPayload,
            finite(existing.estimatedCostReturn),
            cost
          ),
          maturity: 'mature',
          mature: true,
          trainingEligible: existing.strategy === 'unified_learning_canary' ? false : hasFeatures && action !== 0,
          maturedAt: update.closedAt
        }
      },
      { runValidators: true }
    );
  }

  async status(): Promise<Record<string, unknown>> {
    const [total, ready, pending, excluded, byStrategy, byStatus, recent, closedForReliability, closedBrokerTrades] = await Promise.all([
      this.experiences.countDocuments({ source: 'demo' }),
      this.experiences.countDocuments({ source: 'demo', maturity: 'mature', trainingEligible: true }),
      this.experiences.countDocuments({ source: 'demo', maturity: 'pending' }),
      this.experiences.countDocuments({ source: 'demo', maturity: 'excluded' }),
      this.experiences.aggregate<{ _id: string; count: number }>([{ $match: { source: 'demo' } }, { $group: { _id: '$strategy', count: { $sum: 1 } } }]).exec(),
      this.experiences.aggregate<{ _id: string; count: number }>([{ $match: { source: 'demo' } }, { $group: { _id: '$executionStatus', count: { $sum: 1 } } }]).exec(),
      this.experiences.find({ source: 'demo' }).sort({ updatedAt: -1 }).limit(20).lean() as Promise<RecordDocument[]>,
      this.experiences.find({ source: 'demo', executionStatus: 'closed', strategy: { $ne: 'unified_learning_canary' } })
        .select({
          strategy: 1,
          signalId: 1,
          executionStatus: 1,
          realizedPnl: 1,
          rewardReturn: 1,
          executedAction: 1,
          labelDirection: 1,
          closedAt: 1
        })
        .sort({ closedAt: 1 })
        .limit(50_000)
        .lean() as Promise<RecordDocument[]>,
      this.trades
        ? this.trades.find({
          source: 'demo',
          strategy: { $in: ['unified_candidate', 'fast_scalp', 'rl_demo'] },
          result: { $in: ['win', 'loss', 'breakeven'] }
        }).select({
          signalId: 1,
          strategy: 1,
          pnl: 1,
          result: 1,
          entryPrice: 1,
          exitPrice: 1,
          stopLoss: 1,
          takeProfit: 1,
          rMultiple: 1,
          maxFavorableR: 1,
          maxAdverseR: 1,
          peakToExitGivebackR: 1,
          barsHeld: 1,
          reason: 1,
          exitReasonCategory: 1,
          exitReasonEvidence: 1,
          openedAt: 1,
          closedAt: 1
        }).sort({ closedAt: 1 }).limit(50_000).lean() as Promise<RecordDocument[]>
        : Promise.resolve([])
    ]);
    const experienceBySignal = new Map(
      closedForReliability
        .filter((item) => typeof item.signalId === 'string')
        .map((item) => [String(item.signalId), item])
    );
    const brokerSignalIds = new Set(
      closedBrokerTrades
        .filter((item) => typeof item.signalId === 'string')
        .map((item) => String(item.signalId))
    );
    const reliabilityRecords = [
      ...closedBrokerTrades.map((trade) => {
        const experience = experienceBySignal.get(String(trade.signalId ?? ''));
        return {
          strategy: trade.strategy,
          executionStatus: 'closed',
          realizedPnl: finite(trade.pnl),
          rewardReturn: experience?.rewardReturn,
          executedAction: experience?.executedAction,
          labelDirection: experience?.labelDirection,
          closedAt: trade.closedAt,
          ...causalTradeOutcomeProjection(trade)
        };
      }),
      ...closedForReliability.filter((item) =>
        typeof item.signalId !== 'string' || !brokerSignalIds.has(String(item.signalId))
      )
    ];
    const counts = (rows: Array<{ _id: string; count: number }>): Record<string, number> => Object.fromEntries(rows.map((row) => [row._id, row.count]));
    return {
      generatedAt: new Date().toISOString(),
      total,
      trainingReady: ready,
      pending,
      excluded,
      byStrategy: counts(byStrategy),
      byExecutionStatus: counts(byStatus),
      reliability: buildDemoReliabilityMetrics(reliabilityRecords),
      recent: recent.map((item) => ({
        decisionKey: item.decisionKey ?? null,
        strategy: item.strategy,
        symbol: item.symbol,
        timeframe: item.timeframe,
        executionStatus: item.executionStatus,
        result: item.result ?? null,
        confidence: finite(item.confidence),
        executedAction: item.executedAction,
        marketReturn: typeof item.marketReturn === 'number' ? item.marketReturn : null,
        rewardReturn: typeof item.rewardReturn === 'number' ? item.rewardReturn : null,
        labelDirection: item.labelDirection ?? null,
        maturity: item.maturity,
        trainingEligible: item.trainingEligible === true,
        decisionTimestamp: item.decisionTimestamp ?? null,
        closedAt: item.closedAt ?? null
      }))
    };
  }

  async trainingFeed(strategy: DemoStrategy, limit: number): Promise<Record<string, unknown>> {
    if (strategy === 'unified_learning_canary') {
      // Normal training/promotion readers must opt into the dedicated endpoint
      // below. A generic strategy query cannot silently consume exploration.
      return { contractVersion: 'canary-experience-feed-v2', compatibleWith: ['canary-experience-feed-v1'], experiences: [], explorationOnly: true, promotionEligible: false, reason: 'DEDICATED_CANARY_EXPERIENCE_FEED_REQUIRED' };
    }
    const descending = await this.experiences.find({
      source: 'demo',
      strategy,
      executionStatus: 'closed',
      maturity: 'mature',
      mature: true,
      trainingEligible: true,
      'features.0': { $exists: true },
      'featureNames.0': { $exists: true }
    }).sort({ maturedAt: -1 }).limit(limit).lean() as RecordDocument[];
    const signalIds = [...new Set(descending
      .map((item) => typeof item.signalId === 'string' ? item.signalId : '')
      .filter(Boolean))];
    const joinedTrades = this.trades && signalIds.length
      ? await this.trades.find({
        signalId: { $in: signalIds },
        source: 'demo',
        strategy,
        result: { $in: ['win', 'loss', 'breakeven'] },
        closedAt: { $exists: true, $ne: null }
      }).select({
        signalId: 1,
        direction: 1,
        stopLoss: 1,
        takeProfit: 1,
        barsHeld: 1,
        maxFavorableR: 1,
        maxAdverseR: 1,
        maxFavorableAt: 1,
        maxAdverseAt: 1,
        peakToExitGivebackR: 1,
        peakUnrealizedPnl: 1,
        troughUnrealizedPnl: 1,
        rMultiple: 1,
        reason: 1,
        exitReasonCategory: 1,
        exitReasonEvidence: 1,
        entryPrice: 1,
        exitPrice: 1,
        pnl: 1,
        exitLearningSummary: 1,
        openedAt: 1,
        closedAt: 1
      }).lean() as RecordDocument[]
      : [];
    const tradeBySignal = new Map<string, RecordDocument>();
    for (const trade of joinedTrades) {
      const signalId = typeof trade.signalId === 'string' ? trade.signalId : '';
      if (!signalId) continue;
      const previous = tradeBySignal.get(signalId);
      const previousClosedAt = previous ? Date.parse(boundedTimestamp(previous.closedAt) ?? '') : Number.NEGATIVE_INFINITY;
      const currentClosedAt = Date.parse(boundedTimestamp(trade.closedAt) ?? '');
      if (!previous || currentClosedAt >= previousClosedAt) tradeBySignal.set(signalId, trade);
    }
    const experiences = descending.reverse().map((item) => {
      const trade = tradeBySignal.get(String(item.signalId ?? ''));
      const outcomeProjection = trade ? causalTradeOutcomeProjection(trade) : null;
      const brokerMaturity = brokerMaturityReadProjection(item, trade);
      return {
      experienceId: item.experienceId,
      signalId: item.signalId,
      decisionKey: item.decisionKey ?? null,
      strategy: item.strategy,
      source: 'demo',
      modelVersion: item.modelVersion,
      symbol: item.symbol,
      timeframe: item.timeframe,
      timestamp: item.timestamp,
      decisionTimestamp: item.decisionTimestamp,
      stateTimestamp: boundedTimestamp(item.decisionTimestamp),
      labelAvailableAt: boundedTimestamp(item.maturedAt ?? item.closedAt),
      featureNames: item.featureNames,
      features: item.features,
      rawPrediction: item.rawPrediction ?? null,
      executedAction: item.executedAction,
      probabilities: item.probabilities ?? null,
      confidence: item.confidence,
      decisionEntryPrice: item.decisionEntryPrice ?? null,
      entryPrice: item.entryPrice,
      exitPrice: item.exitPrice,
      spreadPoints: item.spreadPoints ?? null,
      estimatedCostReturn: item.estimatedCostReturn ?? 0,
      actualCostSource: brokerMaturity?.actualCostSource
        ?? (demoCostSource(item.actualCostSource) ? item.actualCostSource : 'zero'),
      realizedPnl: item.realizedPnl,
      marketReturn: brokerMaturity?.marketReturn ?? item.marketReturn,
      actualCostReturn: brokerMaturity?.actualCostReturn ?? item.actualCostReturn,
      totalCostReturn: brokerMaturity?.totalCostReturn ?? item.totalCostReturn,
      costAppliedToRewardReturn: brokerMaturity?.costAppliedToRewardReturn ?? null,
      returnSemantics: brokerMaturity?.returnSemantics ?? null,
      brokerCostProvenance: brokerMaturity?.brokerCostProvenance ?? null,
      rewardReturn: brokerMaturity?.rewardReturn ?? item.rewardReturn,
      labelDirection: brokerMaturity?.labelDirection ?? item.labelDirection,
      executionStatus: item.executionStatus,
      direction: item.direction,
      lot: item.lot ?? null,
      openedAt: item.openedAt ?? null,
      closedAt: item.closedAt,
      maturedAt: item.maturedAt,
      stopLoss: trade
        ? nullableBoundedNumber(trade.stopLoss, 0, 1_000_000_000)
        : null,
      takeProfit: trade
        ? nullableBoundedNumber(trade.takeProfit, 0, 1_000_000_000)
        : null,
      barsHeld: trade
        ? nullableBoundedNumber(Math.trunc(finite(
          trade.barsHeld,
          (() => {
            const openedAt = Date.parse(boundedTimestamp(trade.openedAt) ?? '');
            const closedAt = Date.parse(boundedTimestamp(trade.closedAt) ?? '');
            return Number.isFinite(openedAt) && Number.isFinite(closedAt) && closedAt >= openedAt
              ? Math.ceil((closedAt - openedAt) / 60_000)
              : Number.NaN;
          })()
        )), 0, 1_000_000)
        : null,
      maxFavorableR: trade
        ? nullableBoundedNumber(trade.maxFavorableR, -1_000, 1_000)
        : null,
      maxAdverseR: trade
        ? nullableBoundedNumber(trade.maxAdverseR, -1_000, 1_000)
        : null,
      maxFavorableAt: trade ? boundedTimestamp(trade.maxFavorableAt) : null,
      maxAdverseAt: trade ? boundedTimestamp(trade.maxAdverseAt) : null,
      peakToExitGivebackR: trade
        ? nullableBoundedNumber(trade.peakToExitGivebackR, 0, 1_000)
        : null,
      peakUnrealizedPnl: trade
        ? nullableBoundedNumber(
          trade.peakUnrealizedPnl ?? trade.exitLearningSummary?.peakUnrealizedPnl,
          -1_000_000_000,
          1_000_000_000
        )
        : null,
      troughUnrealizedPnl: trade
        ? nullableBoundedNumber(
          trade.troughUnrealizedPnl ?? trade.exitLearningSummary?.troughUnrealizedPnl,
          -1_000_000_000,
          1_000_000_000
        )
        : null,
      rMultiple: trade
        ? nullableBoundedNumber(trade.rMultiple, -1_000, 1_000)
        : null,
      exitReason: trade ? boundedExitText(trade.reason) : null,
      exitLearningSummary: trade
        ? sanitizeExitLearningSummary(trade.exitLearningSummary)
        : null,
      outcomeContract: outcomeProjection?.outcomeContract ?? null,
      exitOutcomeClass: outcomeProjection?.exitOutcomeClass ?? null,
      trailingCaptureClass: outcomeProjection?.trailingCaptureClass ?? null,
      exitReasonCategory: outcomeProjection?.exitReasonCategory ?? null,
      realizedR: outcomeProjection?.realizedR ?? null,
      givebackR: outcomeProjection?.givebackR ?? null,
      profitCaptureRatio: outcomeProjection?.profitCaptureRatio ?? null,
      givebackRatio: outcomeProjection?.givebackRatio ?? null,
      holdingTimeClass: outcomeProjection?.holdingTimeClass ?? null
      };
    });
    return {
      generatedAt: new Date().toISOString(),
      contractVersion: 'demo-experience-feed-v2',
      compatibleWith: ['legacy-unversioned-demo-experience-feed'],
      outcomeContractVersion: 'causal-trade-outcome-v1',
      returnSemanticsContractVersion: 'demo-broker-executable-return-v1',
      strategy,
      count: experiences.length,
      chronological: true,
      experiences
    };
  }

  async learningCanaryFeed(limit: number): Promise<Record<string, unknown>> {
    const loaded = await this.stratifiedLearningCanaryRows(limit);
    const rows = loaded.rows;
    const signalIds = [...new Set(rows
      .map((item) => typeof item.signalId === 'string' ? item.signalId : '')
      .filter(Boolean))];
    const joinedTrades = this.trades && signalIds.length
      ? await this.trades.find({
        signalId: { $in: signalIds },
        source: 'demo',
        strategy: 'unified_learning_canary',
        result: { $in: ['win', 'loss', 'breakeven'] },
        closedAt: { $exists: true, $ne: null }
      }).select({
        signalId: 1,
        positionId: 1,
        direction: 1,
        barsHeld: 1,
        maxFavorableR: 1,
        maxAdverseR: 1,
        maxFavorableAt: 1,
        maxAdverseAt: 1,
        peakToExitGivebackR: 1,
        exitLearningSummary: 1,
        peakUnrealizedPnl: 1,
        troughUnrealizedPnl: 1,
        rMultiple: 1,
        reason: 1,
        exitReasonCategory: 1,
        exitReasonEvidence: 1,
        entryPrice: 1,
        exitPrice: 1,
        stopLoss: 1,
        takeProfit: 1,
        pnl: 1,
        openedAt: 1,
        closedAt: 1
      }).lean() as RecordDocument[]
      : [];
    const pathPositionIds = [...new Set(joinedTrades.flatMap((trade) =>
      typeof trade.positionId === 'string' && trade.positionId.trim()
        ? [trade.positionId.trim()]
        : []
    ))];
    const loadedPathObservations = this.exitLearningObservations && pathPositionIds.length
      ? await this.exitLearningObservations.find({
        positionId: { $in: pathPositionIds },
        source: 'demo',
        strategy: 'unified_learning_canary'
      }).select({
        positionId: 1,
        source: 1,
        symbol: 1,
        observedAt: 1,
        currentR: 1
      }).sort({ positionId: 1, observedAt: 1 }).limit(
        LEARNING_CANARY_MAX_PATH_OBSERVATIONS + 1
      ).lean() as RecordDocument[]
      : [];
    // A truncated path can manufacture favorable coverage or hide an adverse
    // interval. If the bounded materialization overflows, exclude path labels
    // for the whole response instead of training on a biased prefix.
    const pathObservationCapacityExceeded =
      loadedPathObservations.length > LEARNING_CANARY_MAX_PATH_OBSERVATIONS;
    const pathObservations = pathObservationCapacityExceeded
      ? []
      : loadedPathObservations;
    const joinedTradesWithPath = pathObservations.length
      ? enrichTradesWithPathTelemetry(joinedTrades, pathObservations)
      : joinedTrades;
    const tradeBySignal = new Map<string, RecordDocument>();
    for (const trade of joinedTradesWithPath) {
      const signalId = typeof trade.signalId === 'string' ? trade.signalId : '';
      if (!signalId) continue;
      const previous = tradeBySignal.get(signalId);
      const previousClosedAt = previous
        ? Date.parse(boundedTimestamp(previous.closedAt) ?? '')
        : Number.NEGATIVE_INFINITY;
      const currentClosedAt = Date.parse(boundedTimestamp(trade.closedAt) ?? '');
      if (!previous || currentClosedAt >= previousClosedAt) {
        tradeBySignal.set(signalId, trade);
      }
    }
    const signalBySignal = await this.canarySignals(signalIds);
    return {
      contractVersion: 'canary-experience-feed-v2',
      compatibleWith: ['canary-experience-feed-v1'],
      outcomeContractVersion: 'causal-trade-outcome-v1',
      returnSemanticsContractVersion: 'demo-broker-executable-return-v1',
      explorationOnly: true,
      promotionEligible: false,
      automaticApprovalAllowed: false,
      allowedUse: ['research_diagnostics', 'explicit_tagged_retraining_input'],
      count: rows.length,
      chronological: true,
      coverage: loaded.coverage,
      pathTelemetryContractVersion: 'trade-path-telemetry-v2',
      pathTelemetryCoverage: {
        status: pathObservationCapacityExceeded
          ? 'capacity_exceeded_fail_closed'
          : this.exitLearningObservations
            ? 'available'
            : 'dependency_unavailable',
        requestedPositions: pathPositionIds.length,
        loadedObservations: pathObservations.length,
        maximumObservations: LEARNING_CANARY_MAX_PATH_OBSERVATIONS,
        truncatedRowsUsedForLearning: false
      },
      experiences: rows.reverse().map((row) => {
        const signalId = String(row.signalId ?? '');
        const trade = tradeBySignal.get(signalId);
        const decisionClock = canaryDecisionClock(
          row,
          trade,
          signalBySignal.get(signalId)
        );
        const outcome = trade ? deriveCausalTradeOutcome(trade) : null;
        const brokerMaturity = brokerMaturityReadProjection(row, trade);
        return {
        experienceId: row.experienceId,
        signalId: row.signalId,
        decisionKey: row.decisionKey,
        symbol: row.symbol,
        trainingSymbol: row.trainingSymbol,
        coordinatorBundleId: row.coordinatorBundleId,
        sourceModelVersions: row.sourceModelVersions,
        sourceModelVersionsHash: row.sourceModelVersionsHash,
        featureVectorHash: row.featureVectorHash,
        stateVersion: row.stateVersion,
        featureCount: row.featureCount,
        trainingScopeContract: row.trainingScopeContract,
        // `timestamp` is the immutable Unified state/candle clock supplied by
        // the producer. The later `decisionTimestamp` is a separate stored
        // observation; equality is never fabricated at read time.
        timestamp: boundedTimestamp(row.timestamp),
        stateTimestamp: boundedTimestamp(row.timestamp),
        decisionTimestamp: decisionClock?.decisionTimestamp
          ?? boundedTimestamp(row.decisionTimestamp),
        recordedDecisionTimestamp: decisionClock?.recordedDecisionTimestamp
          ?? boundedTimestamp(row.decisionTimestamp),
        decisionClockSource: decisionClock?.source ?? 'unavailable',
        featureNames: row.featureNames,
        features: row.features,
        source: 'demo',
        strategy: 'unified_learning_canary',
        executionStatus: 'closed',
        maturity: 'mature',
        mature: true,
        labelAvailableAt: boundedTimestamp(row.maturedAt ?? row.closedAt),
        executedAction: row.executedAction,
        direction: trade?.direction === 'buy' || trade?.direction === 'sell'
          ? trade.direction
          : row.executedAction === 1
            ? 'buy'
            : row.executedAction === -1
              ? 'sell'
              : null,
        labelDirection: brokerMaturity?.labelDirection ?? row.labelDirection,
        marketReturn: brokerMaturity?.marketReturn ?? row.marketReturn,
        rewardReturn: brokerMaturity?.rewardReturn ?? row.rewardReturn,
        actualCostReturn: brokerMaturity?.actualCostReturn ?? row.actualCostReturn,
        totalCostReturn: brokerMaturity?.totalCostReturn ?? row.totalCostReturn,
        actualCostSource: brokerMaturity?.actualCostSource
          ?? (demoCostSource(row.actualCostSource) ? row.actualCostSource : 'zero'),
        costAppliedToRewardReturn: brokerMaturity?.costAppliedToRewardReturn ?? null,
        returnSemantics: brokerMaturity?.returnSemantics ?? null,
        brokerCostProvenance: brokerMaturity?.brokerCostProvenance ?? null,
        realizedPnl: row.realizedPnl,
        openedAt: trade
          ? boundedTimestamp(trade.openedAt)
          : boundedTimestamp(row.openedAt),
        closedAt: row.closedAt,
        entryPrice: trade
          ? nullableBoundedNumber(trade.entryPrice, 0, 1_000_000_000)
          : nullableBoundedNumber(row.entryPrice, 0, 1_000_000_000),
        exitPrice: trade
          ? nullableBoundedNumber(trade.exitPrice, 0, 1_000_000_000)
          : nullableBoundedNumber(row.exitPrice, 0, 1_000_000_000),
        initialStopLoss: outcome?.initialStopLoss ?? null,
        takeProfit: outcome?.takeProfit ?? null,
        barsHeld: trade
          ? nullableBoundedNumber(
            Math.trunc(finite(
              trade.barsHeld,
              (() => {
                const openedAt = Date.parse(boundedTimestamp(trade.openedAt) ?? '');
                const closedAt = Date.parse(boundedTimestamp(trade.closedAt) ?? '');
                return Number.isFinite(openedAt) && Number.isFinite(closedAt) && closedAt >= openedAt
                  ? Math.ceil((closedAt - openedAt) / 60_000)
                  : Number.NaN;
              })()
            )),
            0,
            1_000_000
          )
          : null,
        maxFavorableR: trade
          ? nullableBoundedNumber(trade.maxFavorableR, -1_000, 1_000)
          : null,
        maxAdverseR: trade
          ? nullableBoundedNumber(trade.maxAdverseR, -1_000, 1_000)
          : null,
        maxFavorableAt: trade ? boundedTimestamp(trade.maxFavorableAt) : null,
        maxAdverseAt: trade ? boundedTimestamp(trade.maxAdverseAt) : null,
        peakToExitGivebackR: trade
          ? nullableBoundedNumber(trade.peakToExitGivebackR, 0, 1_000)
          : null,
        peakUnrealizedPnl: trade
          ? nullableBoundedNumber(
            trade.exitLearningSummary?.peakUnrealizedPnl,
            -1_000_000_000,
            1_000_000_000
          )
          : null,
        troughUnrealizedPnl: trade
          ? nullableBoundedNumber(
            trade.exitLearningSummary?.troughUnrealizedPnl,
            -1_000_000_000,
            1_000_000_000
          )
          : null,
        rMultiple: trade
          ? nullableBoundedNumber(trade.rMultiple, -1_000, 1_000)
          : null,
        exitReason: trade ? boundedExitText(trade.reason) : null,
        exitReasonCategory: outcome?.exitReasonCategory ?? null,
        exitOutcomeClass: outcome?.exitOutcomeClass ?? null,
        trailingCaptureClass: outcome?.trailingCaptureClass ?? null,
        realizedR: outcome?.realizedR ?? null,
        givebackR: outcome?.givebackR ?? null,
        profitCaptureRatio: outcome?.profitCaptureRatio ?? null,
        givebackRatio: outcome?.givebackRatio ?? null,
        holdingTimeClass: outcome?.holdingTimeClass ?? 'unavailable',
        pathTelemetry: trade?.pathTelemetry ?? null,
        outcomeContract: outcome
      }})
    };
  }

  async learningCanaryEntryReplay(limit: number): Promise<Record<string, unknown>> {
    // Entry-quality promotion requires at least 300 paired decisions and a
    // chronological locked holdout.  The former 250-row cap made that gate
    // mathematically unreachable even when the database contained enough
    // evidence.  Keep the response bounded, but allow a useful 2,000-row
    // research window; this endpoint has no execution authority.
    const boundedLimit = Math.max(1, Math.min(2_000, Math.trunc(limit)));
    const emptyCoverage = {
      contractVersion: 'per-symbol-canary-feed-coverage-v1',
      requestedTotal: boundedLimit,
      returnedTotal: 0,
      trackedSymbols: [...ENTRY_QUALITY_TRACKED_SYMBOLS],
      bySymbol: Object.fromEntries(ENTRY_QUALITY_TRACKED_SYMBOLS.map((symbol) => [
        symbol, { requested: 0, returned: 0 }
      ])),
      globalNewestOnly: false,
      sessionInferenceApplied: false
    };
    const envelope = (
      replays: Record<string, unknown>[],
      coverage: Record<string, unknown> = emptyCoverage,
      diagnostics: Record<string, unknown> = {}
    ): Record<string, unknown> => ({
      contractVersion: 'canary-entry-timing-replay-v1',
      sourceCandleContractVersion: 'market-observation-v2',
      sourceTickContractVersion: 'market-observation-v2',
      tickQueryContractVersion: ENTRY_REPLAY_TICK_QUERY_CONTRACT,
      outcomeContractVersion: 'causal-trade-outcome-v1',
      researchOnly: true,
      executionAuthority: false,
      promotionEligible: false,
      count: replays.length,
      coverage,
      ...diagnostics,
      replays
    });
    if (!this.trades || !this.marketCandles) return envelope([]);
    const loaded = await this.stratifiedLearningCanaryRows(boundedLimit, {
      experienceId: 1, signalId: 1, decisionKey: 1, symbol: 1, trainingSymbol: 1,
      timestamp: 1, decisionTimestamp: 1, maturedAt: 1, closedAt: 1
    });
    const rows = loaded.rows;
    const signalIds = [...new Set(rows.flatMap((row) =>
      typeof row.signalId === 'string' && row.signalId.trim() ? [row.signalId.trim()] : []
    ))];
    if (!signalIds.length) return envelope([], loaded.coverage);
    const loadedTrades = await this.trades.find({
      signalId: { $in: signalIds }, source: 'demo', strategy: 'unified_learning_canary',
      result: { $in: ['win', 'loss', 'breakeven'] }, closedAt: { $exists: true, $ne: null }
    }).select({
      signalId: 1, positionId: 1, symbol: 1, brokerSymbol: 1,
      direction: 1, entryPrice: 1, stopLoss: 1,
      takeProfit: 1, exitPrice: 1, pnl: 1, rMultiple: 1, barsHeld: 1,
      maxFavorableR: 1, maxAdverseR: 1, peakToExitGivebackR: 1,
      openedAt: 1, closedAt: 1, result: 1,
      exitReasonCategory: 1, exitReasonEvidence: 1, auditLineage: 1
    }).lean() as RecordDocument[];
    const trades = await this.canaryTradesWithPositionLineage(loadedTrades);
    const tradeBySignal = new Map<string, RecordDocument>();
    for (const trade of trades) {
      const signalId = typeof trade.signalId === 'string' ? trade.signalId : '';
      if (!signalId) continue;
      const previous = tradeBySignal.get(signalId);
      const previousClosedAt = previous
        ? Date.parse(boundedTimestamp(previous.closedAt) ?? '')
        : Number.NEGATIVE_INFINITY;
      const currentClosedAt = Date.parse(boundedTimestamp(trade.closedAt) ?? '');
      if (!previous || currentClosedAt >= previousClosedAt) tradeBySignal.set(signalId, trade);
    }
    const signalBySignal = await this.canarySignals(signalIds);
    const causalJoinExclusions: Record<string, number> = {};
    const excludeJoin = (reason: string): [] => {
      causalJoinExclusions[reason] = (causalJoinExclusions[reason] ?? 0) + 1;
      return [];
    };
    const eligible = rows.flatMap((experience) => {
      const signalId = typeof experience.signalId === 'string' ? experience.signalId.trim() : '';
      const trade = tradeBySignal.get(signalId);
      const openedAt = trade ? Date.parse(boundedTimestamp(trade.openedAt) ?? '') : Number.NaN;
      const closedAt = trade ? Date.parse(boundedTimestamp(trade.closedAt) ?? '') : Number.NaN;
      const stateAt = Date.parse(boundedTimestamp(experience.timestamp) ?? '');
      const recordedDecisionAt = Date.parse(
        boundedTimestamp(experience.decisionTimestamp) ?? ''
      );
      const decisionClock = canaryDecisionClock(
        experience,
        trade,
        signalBySignal.get(signalId)
      );
      const decisionAt = Date.parse(decisionClock?.decisionTimestamp ?? '');
      // A bounded four-hour replay prevents accidental unindexed or unbounded
      // scans. Longer trades fail closed until a dedicated paged replay exists.
      if (!trade) return excludeJoin('TRADE_JOIN_UNAVAILABLE');
      if (!Number.isFinite(stateAt) || !Number.isFinite(decisionAt)
        || stateAt > decisionAt || decisionAt - stateAt > 5 * 60_000) {
        if (Number.isFinite(openedAt) && Number.isFinite(recordedDecisionAt)
          && openedAt < recordedDecisionAt) {
          return excludeJoin('TRADE_OPEN_PRECEDES_DECISION');
        }
        return excludeJoin('EXPERIENCE_CAUSAL_CLOCK_INVALID');
      }
      if (!Number.isFinite(openedAt) || openedAt < decisionAt) {
        return excludeJoin('TRADE_OPEN_PRECEDES_DECISION');
      }
      if (!Number.isFinite(closedAt) || closedAt < openedAt) {
        return excludeJoin('TRADE_CLOSE_CLOCK_INVALID');
      }
      if (closedAt > openedAt + 4 * 60 * 60_000) {
        return excludeJoin('TRADE_REPLAY_WINDOW_EXCEEDS_BOUND');
      }
      return [{
        experience, trade, openedAt, closedAt, stateAt, decisionAt,
        decisionClock
      }];
    });
    const utcDayMs = 24 * 60 * 60_000;
    const replayRows = eligible.map(({
      experience, trade, openedAt, closedAt, stateAt, decisionAt, decisionClock
    }) => {
      const replayEnd = Math.min(
          openedAt + 4 * 60 * 60_000,
          Math.max(openedAt + 46 * 60_000, closedAt + 16 * 60_000)
      );
      // Geometry v2 needs the complete previous UTC day (plus the current
      // session) to form point-in-time previous-day/session liquidity levels.
      const utcDayStart = Math.floor(openedAt / utcDayMs) * utcDayMs;
      const symbol = String(experience.symbol ?? trade.symbol ?? '').toUpperCase();
      return {
        experience, trade, openedAt, closedAt, stateAt, decisionAt,
        decisionClock, replayEnd, symbol,
        structureHistoryStart: utcDayStart - utcDayMs,
        windowKey: `${symbol}:${new Date(utcDayStart).toISOString()}`
      };
    });

    // Hundreds of experiences often share the same symbol and UTC day.  A
    // query per trade would repeatedly read the same 1-2 day candle window and
    // can starve the API while the Worker polls this research endpoint.  Merge
    // those windows first, fetch each at most once with bounded concurrency,
    // then let the pure replay builder apply the exact per-decision PIT clock.
    const windows = new Map<string, {
      symbol: string;
      start: number;
      end: number;
    }>();
    for (const row of replayRows) {
      const prior = windows.get(row.windowKey);
      windows.set(row.windowKey, {
        symbol: row.symbol,
        start: prior ? Math.min(prior.start, row.structureHistoryStart) : row.structureHistoryStart,
        end: prior ? Math.max(prior.end, row.replayEnd) : row.replayEnd
      });
    }
    const windowEntries = [...windows.entries()];
    const candlesByWindow = new Map<string, RecordDocument[]>();
    for (let offset = 0; offset < windowEntries.length; offset += 6) {
      const batch = windowEntries.slice(offset, offset + 6);
      const loaded = await Promise.all(batch.map(async ([windowKey, window]) => {
        const candles = await this.marketCandles!.find({
          symbol: window.symbol,
          timeframe: 'M1',
          timestamp: {
            $gte: new Date(window.start),
            $lte: new Date(window.end)
          },
          isClosed: true, schemaVersion: 'market-observation-v2', source: 'MT5'
        }).sort({ timestamp: 1 }).select({
          timestamp: 1, eventTime: 1, availableTime: 1, processingTime: 1,
          brokerSymbol: 1, open: 1, high: 1,
          low: 1, close: 1, spread: 1, spreadPrice: 1,
          isClosed: 1, schemaVersion: 1, source: 1
        }).lean() as RecordDocument[];
        return { windowKey, candles };
      }));
      for (const item of loaded) candlesByWindow.set(item.windowKey, item.candles);
    }
    const prepared = replayRows.map(({
      experience, trade, windowKey, stateAt, decisionAt, decisionClock
    }) => {
      const candles = candlesByWindow.get(windowKey) ?? [];
      const replay: Record<string, unknown> = {
        ...buildEntryTimingReplay({
        ...trade,
        experienceId: experience.experienceId,
        trainingSymbol: experience.trainingSymbol ?? experience.symbol
        }, candles) as unknown as Record<string, unknown>,
        // These clocks come only from the immutable experience. Trade.openedAt
        // is independently validated to be no earlier than the decision.
        timestamp: new Date(stateAt).toISOString(),
        stateTimestamp: new Date(stateAt).toISOString(),
        decisionTimestamp: new Date(decisionAt).toISOString(),
        recordedDecisionTimestamp: decisionClock?.recordedDecisionTimestamp ?? null,
        decisionClockSource: decisionClock?.source ?? 'unavailable'
      };
      return {
        replayKey: String(replay.experienceId ?? replay.signalId ?? ''),
        replay,
        trade,
        candles,
        requirements: deriveEntryReplayTickRequirements(replay, trade)
      };
    });

    type TickQueryUnit = {
      symbol: string;
      brokerSymbol: string;
      startAt: number;
      endAt: number;
      replayKeys: Set<string>;
    };
    const queryUnits = new Map<string, TickQueryUnit>();
    const queryBlockersByReplay = new Map<string, string[]>();
    for (const item of prepared) {
      queryBlockersByReplay.set(item.replayKey, [...item.requirements.blockers]);
      for (const tickRequirement of item.requirements.requirements) {
        const unitKey = [
          tickRequirement.symbol,
          tickRequirement.brokerSymbol,
          tickRequirement.startAt,
          tickRequirement.endAt
        ].join('\u001f');
        const existing = queryUnits.get(unitKey);
        if (existing) existing.replayKeys.add(item.replayKey);
        else queryUnits.set(unitKey, {
          symbol: tickRequirement.symbol,
          brokerSymbol: tickRequirement.brokerSymbol,
          startAt: tickRequirement.startAt,
          endAt: tickRequirement.endAt,
          replayKeys: new Set([item.replayKey])
        });
      }
    }
    const addQueryBlocker = (keys: Iterable<string>, reason: string): void => {
      for (const key of keys) {
        const reasons = queryBlockersByReplay.get(key) ?? [];
        queryBlockersByReplay.set(key, [...new Set([...reasons, reason])]);
      }
    };
    let tickQueryCalls = 0;
    let ticksLoaded = 0;
    let overflowedBatches = 0;
    let scopeResidentGuardedBatches = 0;
    let failedBatches = 0;
    let peakScopeTicksResident = 0;
    const unitsByScope = new Map<string, TickQueryUnit[]>();
    for (const unit of queryUnits.values()) {
      const scopeKey = `${unit.symbol}\u001f${unit.brokerSymbol}`;
      const values = unitsByScope.get(scopeKey) ?? [];
      values.push(unit);
      unitsByScope.set(scopeKey, values);
    }
    const replayByKey = new Map<string, Record<string, unknown>>();
    const attachPrepared = (
      item: typeof prepared[number],
      ticks: Iterable<RecordDocument>
    ): void => {
      replayByKey.set(item.replayKey, attachEntryReplayTickEvidence({
        replay: item.replay,
        trade: item.trade,
        candles: item.candles,
        ticks: [...ticks],
        queryBlockers: queryBlockersByReplay.get(item.replayKey) ?? []
      }));
    };
    if (!this.marketTicks) {
      addQueryBlocker(prepared.map((item) => item.replayKey), 'MARKET_TICK_LEDGER_UNAVAILABLE');
      for (const item of prepared) attachPrepared(item, []);
    } else {
      for (const units of unitsByScope.values()) {
        // Materialize only one exact symbol+broker scope at a time. A dense
        // XAU batch is discarded after its at-most-400 scoped decisions are
        // augmented, so cumulative endpoint volume cannot starve later
        // symbols or make resident memory grow with all five scopes.
        const scopeReplayKeys = new Set(units.flatMap((unit) => [...unit.replayKeys]));
        const scopeTicksByReplay = new Map<string, Map<string, RecordDocument>>(
          [...scopeReplayKeys].map((key) => [key, new Map()])
        );
        let scopeTicksLoaded = 0;
        const boundedBatches = boundedEntryReplayTickBatches(
          units,
          ENTRY_REPLAY_TICK_QUERY_BATCH_RANGES,
          ENTRY_REPLAY_MAX_EVENT_WINDOW_MS_PER_BATCH
        );
        let scopeResidentGuardReached = false;
        for (const batch of boundedBatches) {
          const replayKeys = new Set(batch.flatMap((unit) => [...unit.replayKeys]));
          if (scopeResidentGuardReached) {
            scopeResidentGuardedBatches += 1;
            addQueryBlocker(replayKeys, 'TICK_SCOPE_RESIDENT_GUARD_EXCEEDED');
            continue;
          }
          tickQueryCalls += 1;
          try {
            const scope = batch[0]!;
            const ticks = await this.marketTicks.find({
              symbol: scope.symbol,
              brokerSymbol: scope.brokerSymbol,
              schemaVersion: 'market-observation-v2',
              source: 'MT5',
              $or: batch.map((unit) => ({
                eventTime: { $gte: new Date(unit.startAt), $lte: new Date(unit.endAt) }
              }))
            }).sort({ eventTime: 1, tickKey: 1 })
              .limit(ENTRY_REPLAY_MAX_TICKS_PER_BATCH + 1)
              .select({
                tickKey: 1, symbol: 1, brokerSymbol: 1, captureMode: 1,
                timestamp: 1, eventTime: 1, availableTime: 1,
                ingestionTime: 1, processingTime: 1,
                bid: 1, ask: 1, spreadPrice: 1,
                schemaVersion: 1, brokerMetadataVersion: 1, source: 1
              }).lean() as RecordDocument[];
            if (ticks.length > ENTRY_REPLAY_MAX_TICKS_PER_BATCH) {
              overflowedBatches += 1;
              addQueryBlocker(replayKeys, 'TICK_BATCH_RESULT_GUARD_EXCEEDED');
              continue;
            }
            if (scopeTicksLoaded + ticks.length > ENTRY_REPLAY_MAX_TICKS_RESIDENT_PER_SCOPE) {
              scopeResidentGuardReached = true;
              scopeResidentGuardedBatches += 1;
              addQueryBlocker(replayKeys, 'TICK_SCOPE_RESIDENT_GUARD_EXCEEDED');
              continue;
            }
            ticksLoaded += ticks.length;
            scopeTicksLoaded += ticks.length;
            for (const unit of batch) {
              const exact = sortedTickRangeSlice(ticks, unit.startAt, unit.endAt);
              for (const key of unit.replayKeys) {
                const target = scopeTicksByReplay.get(key)!;
                for (const tick of exact) {
                  const tickKey = typeof tick.tickKey === 'string' && tick.tickKey
                    ? tick.tickKey
                    : createHash('sha256').update(JSON.stringify([
                      tick.eventTime, tick.bid, tick.ask
                    ])).digest('hex');
                  target.set(tickKey, tick);
                }
              }
            }
          } catch {
            failedBatches += 1;
            addQueryBlocker(replayKeys, 'TICK_QUERY_FAILED');
          }
        }
        peakScopeTicksResident = Math.max(peakScopeTicksResident, scopeTicksLoaded);
        for (const item of prepared) {
          if (!scopeReplayKeys.has(item.replayKey)) continue;
          attachPrepared(item, scopeTicksByReplay.get(item.replayKey)?.values() ?? []);
        }
      }
      // Invalid/missing broker lineage or an otherwise empty requirement set
      // never issues a fallback query; it is attached fail-closed here.
      for (const item of prepared) {
        if (!replayByKey.has(item.replayKey)) attachPrepared(item, []);
      }
    }
    const replays = prepared.map((item) => replayByKey.get(item.replayKey)!);
    return envelope(replays, loaded.coverage, {
      causalJoinCoverage: {
        eligible: replayRows.length,
        excluded: Object.values(causalJoinExclusions).reduce((sum, count) => sum + count, 0),
        exclusions: causalJoinExclusions
      },
      tickQueryCoverage: {
        contractVersion: ENTRY_REPLAY_TICK_QUERY_CONTRACT,
        requestedIntervals: queryUnits.size,
        queryCalls: tickQueryCalls,
        ticksLoaded,
        maximumRangesPerQuery: ENTRY_REPLAY_TICK_QUERY_BATCH_RANGES,
        maximumSummedEventWindowMsPerQuery: ENTRY_REPLAY_MAX_EVENT_WINDOW_MS_PER_BATCH,
        maximumTicksPerBatch: ENTRY_REPLAY_MAX_TICKS_PER_BATCH,
        maximumTicksResidentPerScope: ENTRY_REPLAY_MAX_TICKS_RESIDENT_PER_SCOPE,
        peakScopeTicksResident,
        scopedDecisionsMaximum: Math.ceil(boundedLimit / ENTRY_QUALITY_TRACKED_SYMBOLS.length),
        overflowedBatches,
        scopeResidentGuardedBatches,
        failedBatches,
        batchesProcessedIndependently: true,
        scopesProcessedAndDiscardedIncrementally: true,
        oneBatchOverflowStopsLaterBatches: false,
        boundedIndexedRangesOnly: true,
        fullSymbolDayScanAllowed: false
      }
    });
  }
}

@Controller('experiences/demo')
class DemoExperienceController {
  constructor(private readonly experiences: DemoExperienceService, private readonly config: ConfigService) {}

  private assertInternal(secret: string | undefined): void {
    const expected = Buffer.from(this.config.getOrThrow<string>('API_INTERNAL_SECRET'));
    const received = Buffer.from(secret ?? '');
    if (received.length !== expected.length || !timingSafeEqual(received, expected)) throw new ForbiddenException('INTERNAL_SECRET_REQUIRED');
  }

  @Post()
  record(@Body() dto: RecordDemoExperienceDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.experiences.record(dto);
  }

  @Get('training')
  training(@Query() query: DemoTrainingQueryDto, @Headers('x-internal-secret') secret?: string): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.experiences.trainingFeed(query.strategy, query.limit);
  }

  @Get('learning-canary')
  learningCanary(
    @Query() query: LearningCanaryTrainingQueryDto,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.experiences.learningCanaryFeed(query.limit);
  }

  @Get('learning-canary/entry-replay')
  learningCanaryEntryReplay(
    @Query() query: LearningCanaryTrainingQueryDto,
    @Headers('x-internal-secret') secret?: string
  ): Promise<Record<string, unknown>> {
    this.assertInternal(secret);
    return this.experiences.learningCanaryEntryReplay(query.limit);
  }

  @Get('status')
  status(): Promise<Record<string, unknown>> { return this.experiences.status(); }
}

@Module({ imports: [ModelsModule], controllers: [DemoExperienceController], providers: [DemoExperienceService], exports: [DemoExperienceService] })
export class DemoExperienceModule {}
