import { createHash } from 'node:crypto';

import {
  EXIT_PATH_LABEL_CONTRACT_VERSION,
  labelExitPath
} from './exit-path-labeling';
import { buildExitMicrostructure } from './demo-position-learning';

export const HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION =
  'historical-paper-m1-pit-full-episode-v1';
export const HISTORICAL_EXIT_REPLAY_SOURCE = 'historical_paper_replay';
export const HISTORICAL_EXIT_REPLAY_COST_MODEL_VERSION =
  'paper_entry_embedded_plus_causal_m1_spread_slippage_v1';

export type HistoricalExitTrade = {
  positionId: string;
  tradeId?: string | null;
  paperDecisionKey?: string | null;
  symbol: string;
  strategy: string;
  source: string;
  direction: 'buy' | 'sell';
  lot: number;
  entryPrice: number;
  initialStopLoss?: number | null;
  positionStopLoss?: number | null;
  orderStopLoss?: number | null;
  tradeStopLoss?: number | null;
  takeProfit: number;
  initialRisk: number;
  openedAt: Date | string;
  closedAt: Date | string;
  finalExitPrice: number;
  finalPnl: number;
  finalR?: number | null;
  finalReason: string;
  factorSnapshot?: Record<string, unknown> | null;
  stateVersion?: string | null;
  mt5OrderAllowed?: boolean | null;
};

export type HistoricalExitCandle = {
  timestamp: Date | string;
  eventTime: Date | string;
  availableTime: Date | string;
  ingestionTime?: Date | string | null;
  open: number;
  high: number;
  low: number;
  close: number;
  spread: number;
  tickVolume?: number;
  isClosed: boolean;
  schemaVersion: string;
  source?: string | null;
};

export type HistoricalExitEpisodeOptions = {
  maximumBars?: number;
  minimumBars?: number;
  horizonBars?: number;
  adverseMoveR?: number;
  recoveryMoveR?: number;
  advantageMarginR?: number;
};

export type HistoricalExitObservation = Record<string, unknown> & {
  observationKey: string;
  positionId: string;
  source: typeof HISTORICAL_EXIT_REPLAY_SOURCE;
  observedAt: Date;
  labelAvailableAt: Date;
  maturedAt: Date;
  maturity: 'matured' | 'excluded';
  label: 'exit_now' | 'hold' | 'indifferent';
};

export type HistoricalExitEpisodeResult = {
  eligible: boolean;
  reasons: string[];
  observations: HistoricalExitObservation[];
  positionId: string;
  immutableInitialStopSource?:
    | 'position_initial_stop_loss'
    | 'paper_order_position_trade_consensus';
  candidateBars: number;
  finalR?: number;
};

const finite = (value: unknown, fallback = Number.NaN): number => {
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};
const instant = (value: Date | string): number => {
  const parsed = value instanceof Date ? value : new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.getTime() : Number.NaN;
};
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object'
    ? value as Record<string, unknown>
    : {};
const pointSize = (symbol: string): number =>
  symbol.endsWith('JPY') ? .001 : symbol === 'XAUUSD' || symbol === 'DJIUSD' ? .01 : .00001;
const contractSize = (symbol: string): number => symbol === 'XAUUSD' ? 100 : symbol === 'DJIUSD' ? 10 : 100_000;
const pricePnl = (
  symbol: string,
  lot: number,
  entry: number,
  exit: number
): number => {
  const quotePnl = (exit - entry) * contractSize(symbol) * lot;
  return symbol.endsWith('JPY')
    ? quotePnl / Math.max(exit, Number.EPSILON)
    : quotePnl;
};
const signedPnl = (
  trade: HistoricalExitTrade,
  exit: number
): number => {
  const raw = pricePnl(
    trade.symbol,
    trade.lot,
    trade.entryPrice,
    exit
  );
  return trade.direction === 'buy' ? raw : -raw;
};
const closeEnough = (left: number, right: number, tolerance: number): boolean =>
  Math.abs(left - right) <= tolerance;

function immutableInitialStop(trade: HistoricalExitTrade): {
  value: number;
  source: NonNullable<HistoricalExitEpisodeResult['immutableInitialStopSource']>;
} | null {
  const explicit = finite(trade.initialStopLoss);
  const position = finite(trade.positionStopLoss);
  const order = finite(trade.orderStopLoss);
  const ledgerTrade = finite(trade.tradeStopLoss);
  const tolerance = pointSize(trade.symbol) / 10;
  if (explicit > 0) {
    const auditValues = [position, order, ledgerTrade].filter((value) => value > 0);
    if (auditValues.some((value) => !closeEnough(value, explicit, tolerance))) return null;
    return { value: explicit, source: 'position_initial_stop_loss' };
  }
  // Legacy paper positions predate `initialStopLoss`. Their trailing policy
  // was telemetry-only. Require immutable agreement across all three ledgers
  // and the explicit no-MT5 contract; never apply this fallback to Demo/Live.
  if (
    trade.source !== 'paper'
    || trade.mt5OrderAllowed !== false
    || !(position > 0)
    || !(order > 0)
    || !(ledgerTrade > 0)
    || !closeEnough(position, order, tolerance)
    || !closeEnough(position, ledgerTrade, tolerance)
  ) return null;
  return { value: position, source: 'paper_order_position_trade_consensus' };
}

const validCandle = (candle: HistoricalExitCandle): boolean => {
  const timestamp = instant(candle.timestamp);
  const eventTime = instant(candle.eventTime);
  const availableTime = instant(candle.availableTime);
  const prices = [candle.open, candle.high, candle.low, candle.close].map((value) => finite(value));
  return Number.isFinite(timestamp)
    && eventTime === timestamp
    && availableTime >= timestamp + 60_000
    && availableTime <= timestamp + 61_000
    && candle.isClosed === true
    && candle.schemaVersion === 'market-observation-v2'
    && (candle.source === undefined || candle.source === null || candle.source === 'MT5')
    && prices.every((value) => value > 0)
    && prices[1] >= Math.max(prices[0], prices[3])
    && prices[2] <= Math.min(prices[0], prices[3])
    && prices[1] >= prices[2]
    && finite(candle.spread) >= 0;
};

const observationKey = (positionId: string, observedAt: Date): string =>
  `historical-paper:${createHash('sha256')
    .update(`${HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION}|${positionId}|${observedAt.toISOString()}`)
    .digest('hex')
    .slice(0, 40)}`;

/**
 * Reconstructs only decisions that could have been made from a fully closed
 * M1 bar. The opening partial minute and the bar that triggered the baseline
 * terminal close are excluded. Any missing minute rejects the whole episode;
 * paths are never interpolated or sampled.
 */
export function buildHistoricalExitEpisode(
  trade: HistoricalExitTrade,
  rawCandles: HistoricalExitCandle[],
  options: HistoricalExitEpisodeOptions = {}
): HistoricalExitEpisodeResult {
  const reasons: string[] = [];
  const openedMs = instant(trade.openedAt);
  const closedMs = instant(trade.closedAt);
  const maximumBars = Math.max(2, Math.min(240, Math.trunc(finite(options.maximumBars, 60))));
  const minimumBars = Math.max(2, Math.min(maximumBars, Math.trunc(finite(options.minimumBars, 2))));
  const supportedSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
  if (!trade.positionId) reasons.push('POSITION_ID_MISSING');
  if (trade.source !== 'paper') reasons.push('SOURCE_NOT_HISTORICAL_PAPER');
  if (!supportedSymbols.includes(trade.symbol)) reasons.push('SYMBOL_UNSUPPORTED');
  if (trade.direction !== 'buy' && trade.direction !== 'sell') reasons.push('DIRECTION_INVALID');
  if (!(finite(trade.lot) > 0)) reasons.push('LOT_INVALID');
  if (!(finite(trade.entryPrice) > 0)) reasons.push('ENTRY_PRICE_INVALID');
  if (!(finite(trade.takeProfit) > 0)) reasons.push('TAKE_PROFIT_INVALID');
  if (!(finite(trade.initialRisk) > 0)) reasons.push('IMMUTABLE_INITIAL_RISK_MISSING');
  if (!Number.isFinite(openedMs) || !Number.isFinite(closedMs) || closedMs <= openedMs) {
    reasons.push('POSITION_CLOCK_INVALID');
  }
  if (!(finite(trade.finalExitPrice) > 0) || !Number.isFinite(finite(trade.finalPnl))) {
    reasons.push('TERMINAL_EXECUTION_INVALID');
  }
  const stop = immutableInitialStop(trade);
  if (!stop) reasons.push('IMMUTABLE_INITIAL_STOP_UNPROVEN');
  if (stop) {
    const stopOnCorrectSide = trade.direction === 'buy'
      ? stop.value < trade.entryPrice
      : stop.value > trade.entryPrice;
    if (!stopOnCorrectSide) reasons.push('INITIAL_STOP_SIDE_INVALID');
  }
  const calculatedFinalR = finite(trade.finalPnl) / Math.max(finite(trade.initialRisk), Number.EPSILON);
  const recordedFinalR = finite(trade.finalR);
  if (Number.isFinite(recordedFinalR) && Math.abs(recordedFinalR - calculatedFinalR) > .025) {
    reasons.push('TERMINAL_R_LEDGER_MISMATCH');
  }
  if (reasons.length || !stop) {
    return {
      eligible: false,
      reasons: [...new Set(reasons)],
      observations: [],
      positionId: trade.positionId,
      candidateBars: 0
    };
  }

  const firstOpenMs = Math.ceil(openedMs / 60_000) * 60_000;
  const expectedOpenTimes: number[] = [];
  for (let cursor = firstOpenMs; cursor + 60_000 < closedMs; cursor += 60_000) {
    expectedOpenTimes.push(cursor);
    if (expectedOpenTimes.length > maximumBars) break;
  }
  if (expectedOpenTimes.length > maximumBars) reasons.push('EPISODE_EXCEEDS_BOUNDED_BAR_LIMIT');
  if (expectedOpenTimes.length < minimumBars) reasons.push('COMPLETE_M1_STATES_BELOW_MINIMUM');

  const candleByOpen = new Map<number, HistoricalExitCandle>();
  for (const candle of rawCandles) {
    if (!validCandle(candle)) continue;
    const timestamp = instant(candle.timestamp);
    if (candleByOpen.has(timestamp)) {
      reasons.push('DUPLICATE_M1_CANDLE');
      continue;
    }
    candleByOpen.set(timestamp, candle);
  }
  const candles = expectedOpenTimes.flatMap((timestamp): HistoricalExitCandle[] => {
    const candle = candleByOpen.get(timestamp);
    if (!candle) {
      reasons.push('M1_PATH_NOT_CONTIGUOUS');
      return [];
    }
    return [candle];
  });
  if (reasons.length || candles.length !== expectedOpenTimes.length) {
    return {
      eligible: false,
      reasons: [...new Set(reasons)],
      observations: [],
      positionId: trade.positionId,
      immutableInitialStopSource: stop.source,
      candidateBars: expectedOpenTimes.length,
      finalR: calculatedFinalR
    };
  }

  const initialRisk = trade.initialRisk;
  const initialRiskPrice = Math.abs(trade.entryPrice - stop.value);
  const sign = trade.direction === 'buy' ? 1 : -1;
  const factors = record(record(trade.factorSnapshot).factors);
  const entryFactorsPresent = Object.keys(factors).length > 0;
  let maxFavorableR = 0;
  let maxAdverseR = 0;
  let previousExecutableClose = trade.entryPrice;
  let consecutiveWeakBars = 0;
  let momentumEwmaR = 0;
  const contextCandles = rawCandles
    .filter(validCandle)
    .sort((left, right) => instant(left.timestamp) - instant(right.timestamp));

  const states = candles.map((candle, index) => {
    const spreadPrice = Math.max(0, candle.spread) * pointSize(trade.symbol);
    const halfSpread = spreadPrice / 2;
    const quoteOffset = trade.direction === 'buy' ? -halfSpread : halfSpread;
    const executableOpen = candle.open + quoteOffset;
    const executableHigh = candle.high + quoteOffset;
    const executableLow = candle.low + quoteOffset;
    const executableClose = candle.close + quoteOffset;
    const slippagePrice = Math.max(spreadPrice * .15, initialRiskPrice * .01);
    const exitOffset = trade.direction === 'buy' ? -slippagePrice : slippagePrice;
    const hypotheticalExitPrice = executableClose + exitOffset;
    const favorablePrice = trade.direction === 'buy' ? executableHigh : executableLow;
    const adversePrice = trade.direction === 'buy' ? executableLow : executableHigh;
    const favorableExit = favorablePrice + exitOffset;
    const adverseExit = adversePrice + exitOffset;
    const hypotheticalExitPnl = signedPnl(trade, hypotheticalExitPrice);
    const currentR = hypotheticalExitPnl / initialRisk;
    const candleFavorableR = signedPnl(trade, favorableExit) / initialRisk;
    const candleAdverseR = signedPnl(trade, adverseExit) / initialRisk;
    maxFavorableR = Math.max(0, maxFavorableR, candleFavorableR);
    maxAdverseR = Math.min(0, maxAdverseR, candleAdverseR);
    const givebackR = Math.max(0, maxFavorableR - currentR);
    const directionalBodyR = sign * (executableClose - executableOpen) / initialRiskPrice;
    const directionalCloseDeltaR = sign
      * (executableClose - previousExecutableClose)
      / initialRiskPrice;
    const rangeR = Math.max(0, executableHigh - executableLow) / initialRiskPrice;
    const closeLocation = (executableClose - executableLow)
      / Math.max(executableHigh - executableLow, Number.EPSILON);
    const weakSignals = [
      directionalBodyR <= -.03,
      directionalCloseDeltaR <= -.03,
      trade.direction === 'buy' ? closeLocation <= .40 : closeLocation >= .60
    ].filter(Boolean).length;
    consecutiveWeakBars = weakSignals >= 2 ? consecutiveWeakBars + 1 : 0;
    momentumEwmaR = index === 0
      ? directionalBodyR
      : (.65 * momentumEwmaR) + (.35 * directionalCloseDeltaR);
    previousExecutableClose = executableClose;

    const midpointClose = candle.close;
    const spreadCostCurrency = Math.abs(signedPnl(trade, executableClose) - signedPnl(trade, midpointClose));
    const slippageCostCurrency = Math.abs(signedPnl(trade, hypotheticalExitPrice) - signedPnl(trade, executableClose));
    const executionCostR = (spreadCostCurrency + slippageCostCurrency) / initialRisk;
    const observedAt = new Date(instant(candle.availableTime));
    const microstructure = buildExitMicrostructure(
      contextCandles
        .filter((candidate) => instant(candidate.availableTime) <= observedAt.getTime())
        .slice(-21),
      trade.direction,
      initialRiskPrice
    );
    return {
      observationKey: observationKey(trade.positionId, observedAt),
      positionId: trade.positionId,
      paperDecisionKey: trade.paperDecisionKey ?? null,
      source: HISTORICAL_EXIT_REPLAY_SOURCE as typeof HISTORICAL_EXIT_REPLAY_SOURCE,
      symbol: trade.symbol,
      strategy: trade.strategy,
      direction: trade.direction,
      openedAt: new Date(openedMs),
      observedAt,
      observationBucket: observedAt,
      barIndex: index + 1,
      policyVersion: 'historical-replay-shadow-v1',
      stateVersion: trade.stateVersion ?? 'historical-paper-m1-pit-state-v1',
      initialStopLoss: stop.value,
      initialRisk,
      takeProfit: trade.takeProfit,
      executableClose,
      hypotheticalExitPrice,
      currentPnl: hypotheticalExitPnl,
      grossUnrealizedPnl: signedPnl(trade, executableClose),
      swapPnl: 0,
      entryTransactionCosts: 0,
      estimatedExitTransactionCosts: spreadCostCurrency + slippageCostCurrency,
      transactionCostEstimateComplete: true,
      costModelVersion: HISTORICAL_EXIT_REPLAY_COST_MODEL_VERSION,
      currentR,
      maxFavorableR,
      maxAdverseR,
      givebackR,
      intervalHighR: Math.max(currentR, candleFavorableR),
      intervalLowR: Math.min(currentR, candleAdverseR),
      currentStopR: -1,
      distanceToStopR: Math.max(
        0,
        sign * (executableClose - stop.value) / initialRiskPrice
      ),
      distanceToTargetR: Math.max(
        0,
        sign * (trade.takeProfit - executableClose) / initialRiskPrice
      ),
      executionCostR,
      directionalBodyR: microstructure.featureQuality > 0
        ? microstructure.directionalBodyR
        : directionalBodyR,
      directionalCloseDeltaR: microstructure.featureQuality > 0
        ? microstructure.directionalCloseDeltaR
        : directionalCloseDeltaR,
      rangeR: microstructure.featureQuality > 0
        ? microstructure.rangeR
        : rangeR,
      spreadPoints: candle.spread,
      spreadCostR: spreadCostCurrency / initialRisk,
      weakBars: consecutiveWeakBars,
      momentumEwmaR,
      momentumAccelerationR: microstructure.momentumAccelerationR,
      directionalCloseLocation: microstructure.directionalCloseLocation,
      volumeZscore: microstructure.volumeZscore,
      volumeAcceleration: microstructure.volumeAcceleration,
      rangeAcceleration: microstructure.rangeAcceleration,
      directionalVolumeImpulse: microstructure.directionalVolumeImpulse,
      liquiditySweepAgainstPosition:
        microstructure.liquiditySweepAgainstPosition,
      liquiditySweepWithPosition: microstructure.liquiditySweepWithPosition,
      volumeMomentumDivergence: microstructure.volumeMomentumDivergence,
      microstructureWeaknessScore: microstructure.weaknessScore,
      entryTrendSupport: finite(factors.trendSupport, 0),
      entryMomentumSupport: finite(factors.momentumSupport, 0),
      entryNewsSupport: finite(factors.newsSupport, 0),
      entryHorizonAgreement: finite(factors.horizonAgreement, 0),
      currentTrendSupport: Math.tanh((currentR - givebackR) / .5),
      currentMomentumSupport: Math.tanh(momentumEwmaR / .03),
      currentNewsSupport: 0,
      currentVolatilityLevel: Math.min(
        5,
        microstructure.featureQuality > 0 ? microstructure.rangeR : rangeR
      ),
      currentCalendarRisk: 0,
      currentNewsBlackout: false,
      marketFeatureQuality: Math.min(
        1,
        (.80 * microstructure.featureQuality)
          + (entryFactorsPresent ? .20 : .10)
      ),
      recommendation: 'hold',
      triggerReasons: ['HISTORICAL_REPLAY_RESEARCH_ONLY'],
      hypotheticalExitPnl,
      hypotheticalExitR: currentR,
      finalExitPrice: trade.finalExitPrice,
      finalPnl: trade.finalPnl,
      finalR: calculatedFinalR,
      finalReason: trade.finalReason,
      historicalReplay: {
        contractVersion: HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION,
        pointInTime: true,
        completePath: true,
        syntheticPrices: false,
        candleSource: 'MT5_M1_CLOSED_PIT_V2',
        partialOpeningMinuteExcluded: true,
        terminalDecisionBarExcluded: true,
        immutableInitialStopSource: stop.source,
        transactionCostContract: HISTORICAL_EXIT_REPLAY_COST_MODEL_VERSION,
        missingNewsAndCalendarNeutral: true,
        researchOnly: true,
        executionAllowed: false
      }
    };
  });

  const labels = labelExitPath(
    states.map((state) => ({
      observationKey: state.observationKey,
      observedAt: state.observedAt,
      currentR: state.hypotheticalExitR,
      intervalHighR: state.intervalHighR,
      intervalLowR: state.intervalLowR
    })),
    calculatedFinalR,
    {
      horizonBars: options.horizonBars,
      adverseMoveR: options.adverseMoveR,
      recoveryMoveR: options.recoveryMoveR,
      advantageMarginR: options.advantageMarginR,
      maximumGapMs: 90_000
    }
  );
  const labelByObservation = new Map(labels.map((label) => [label.observationKey, label]));
  const closedAt = new Date(closedMs);
  const observations = states.flatMap((state): HistoricalExitObservation[] => {
    const label = labelByObservation.get(state.observationKey);
    if (!label) return [];
    return [{
      ...state,
      tradeId: trade.tradeId ?? `historical-replay:${trade.positionId}`,
      exitAdvantageR: label.exitAdvantageR,
      continuationR: label.continuationR,
      downsideBarrierR: label.downsideBarrierR,
      upsideBarrierR: label.upsideBarrierR,
      labelHorizonBars: label.labelHorizonBars,
      firstPassageEvent: label.firstPassageEvent,
      labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
      label: label.label,
      maturity: label.maturity,
      exclusionReason: label.exclusionReason,
      labelAvailableAt: closedAt,
      maturedAt: closedAt
    }];
  });
  return {
    eligible: observations.length === states.length && observations.length >= minimumBars,
    reasons: observations.length === states.length ? [] : ['LABEL_MATERIALIZATION_INCOMPLETE'],
    observations,
    positionId: trade.positionId,
    immutableInitialStopSource: stop.source,
    candidateBars: states.length,
    finalR: calculatedFinalR
  };
}
