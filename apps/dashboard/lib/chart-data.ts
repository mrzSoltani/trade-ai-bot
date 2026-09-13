import type { UnifiedMarketStatus } from './api';

export type UnknownRecord = Record<string, unknown>;

export type PaperOutcome = 'win' | 'loss' | 'breakeven' | 'unknown';

export type PaperTradePoint = {
  key: string;
  symbol: string | null;
  closedAt: string | null;
  pnl: number;
  rMultiple: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  givebackR: number | null;
  outcome: PaperOutcome;
  equity: number | null;
  drawdown: number | null;
};

export type ExecutionTradePoint = {
  key: string;
  symbol: string | null;
  source: string | null;
  closedAt: string | null;
  rMultiple: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  givebackR: number | null;
};

export type OpenProtectionPoint = {
  key: string;
  symbol: string | null;
  direction: 'buy' | 'sell' | null;
  entryPrice: number | null;
  currentR: number | null;
  maxFavorableR: number | null;
  givebackR: number | null;
  brokerStopLoss: number | null;
  initialStopLoss: number | null;
  recommendation: string | null;
  markedAt: string | null;
};

export type StopProtectionState = 'improved' | 'unchanged' | 'worsened' | 'unavailable';

export type ExecutionExitChartData = {
  apiAvailable: boolean;
  trades: ExecutionTradePoint[];
  openPositions: OpenProtectionPoint[];
};

export type RDistributionBin = {
  key: 'large_loss' | 'small_loss' | 'flat' | 'moderate_win' | 'large_win';
  minimum: number | null;
  maximum: number | null;
  count: number;
};

export type ExitReadinessMetric = {
  key: 'observations' | 'positions' | 'availability' | 'exit_now' | 'defer';
  current: number | null;
  required: number | null;
  progress: number | null;
};

export type ExitLearningChartData = {
  labels: {
    exitNow: number | null;
    hold: number | null;
    indifferent: number | null;
  };
  readiness: ExitReadinessMetric[];
  trainingReady: boolean | null;
  labelContractVersion: string | null;
  legacyExcluded: number | null;
};

export type PaperChartData = {
  apiAvailable: boolean;
  points: PaperTradePoint[];
  metrics: UnknownRecord;
  dataStatus: string | null;
};

export type BrokerPerformancePoint = {
  key: string;
  kind: 'closed_trade' | 'account_mark';
  symbol: string | null;
  timestamp: string;
  pnl: number | null;
  rMultiple: number | null;
  outcome: PaperOutcome;
  balance: number | null;
  equity: number | null;
  drawdown: number | null;
};

export type BrokerPerformanceChartData = {
  apiAvailable: boolean;
  points: BrokerPerformancePoint[];
  trades: BrokerPerformancePoint[];
  metrics: UnknownRecord;
  account: UnknownRecord;
  risk: UnknownRecord;
  freshness: UnknownRecord;
  integrity: UnknownRecord;
  dataStatus: string | null;
  mode: string | null;
  source: string | null;
};

export type PaperOutcomeCounts = {
  win: number;
  loss: number;
  breakeven: number;
  unknown: number;
  known: number;
};

export type UnifiedDecision = NonNullable<UnifiedMarketStatus['recentDecisions']>[number];

export type DecisionDistribution = {
  buy: number;
  sell: number;
  noTrade: number;
  total: number;
};

export const asRecord = (value: unknown): UnknownRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as UnknownRecord
    : {};

export const finiteNumber = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const recordedOutcome = (value: unknown): PaperOutcome =>
  value === 'win' || value === 'loss' || value === 'breakeven'
    ? value
    : 'unknown';

export function buildPaperChartData(paper: unknown): PaperChartData {
  const apiAvailable = paper !== null && paper !== undefined;
  const source = asRecord(paper);
  const metrics = asRecord(source.metrics);
  const rawTrades = Array.isArray(source.recentTrades) ? source.recentTrades : [];
  const parsed = rawTrades.flatMap((value, index) => {
    const trade = asRecord(value);
    const pnl = finiteNumber(trade.pnl);
    if (pnl === null) return [];
    const closedAt = typeof trade.closedAt === 'string' ? trade.closedAt : null;
    const parsedTime = closedAt ? new Date(closedAt).getTime() : Number.NaN;
    return [{
      key: typeof trade.tradeId === 'string' ? trade.tradeId : `paper-trade-${index}`,
      symbol: typeof trade.symbol === 'string' ? trade.symbol : null,
      closedAt,
      pnl,
      rMultiple: finiteNumber(trade.rMultiple),
      maxFavorableR: finiteNumber(trade.maxFavorableR),
      maxAdverseR: finiteNumber(trade.maxAdverseR),
      givebackR: finiteNumber(trade.peakToExitGivebackR),
      outcome: recordedOutcome(trade.result),
      time: parsedTime
    }];
  });
  const allDated = parsed.length > 0 && parsed.every((trade) => Number.isFinite(trade.time));
  const chronological = allDated
    ? [...parsed].sort((left, right) => left.time - right.time)
    : [...parsed].reverse();
  const finalEquity = finiteNumber(metrics.finalEquity);
  const windowStart = finalEquity === null
    ? null
    : finalEquity - chronological.reduce((sum, trade) => sum + trade.pnl, 0);
  let equity = windowStart;
  let highWaterMark = windowStart;
  const points = chronological.map((trade): PaperTradePoint => {
    if (equity !== null) {
      equity += trade.pnl;
      highWaterMark = highWaterMark === null ? equity : Math.max(highWaterMark, equity);
    }
    const drawdown = equity !== null && highWaterMark !== null && highWaterMark > 0
      ? (highWaterMark - equity) / highWaterMark
      : null;
    return {
      key: trade.key,
      symbol: trade.symbol,
      closedAt: trade.closedAt,
      pnl: trade.pnl,
      rMultiple: trade.rMultiple,
      maxFavorableR: trade.maxFavorableR,
      maxAdverseR: trade.maxAdverseR,
      givebackR: trade.givebackR,
      outcome: trade.outcome,
      equity,
      drawdown
    };
  });
  return {
    apiAvailable,
    points,
    metrics,
    dataStatus: typeof source.dataStatus === 'string' ? source.dataStatus : null
  };
}

/** Parse only server-produced MT5/broker telemetry. Missing values remain null. */
export function buildBrokerPerformanceChartData(value: unknown): BrokerPerformanceChartData {
  const apiAvailable = value !== null && value !== undefined;
  const source = asRecord(value);
  const rawCurve = Array.isArray(source.curve) ? source.curve : [];
  const points = rawCurve.flatMap((raw, index): BrokerPerformancePoint[] => {
    const point = asRecord(raw);
    const timestamp = typeof point.timestamp === 'string' ? point.timestamp : null;
    const parsedTime = timestamp === null ? Number.NaN : new Date(timestamp).getTime();
    const kind = point.kind === 'closed_trade' || point.kind === 'account_mark'
      ? point.kind
      : null;
    if (kind === null || timestamp === null || !Number.isFinite(parsedTime)) return [];
    return [{
      key: typeof point.key === 'string' && point.key ? point.key : `broker-point-${index}`,
      kind,
      symbol: typeof point.symbol === 'string' ? point.symbol : null,
      timestamp: new Date(parsedTime).toISOString(),
      pnl: finiteNumber(point.pnl),
      rMultiple: finiteNumber(point.rMultiple),
      outcome: recordedOutcome(point.result),
      balance: finiteNumber(point.balance),
      equity: finiteNumber(point.equity),
      drawdown: finiteNumber(point.drawdown)
    }];
  }).sort((left, right) => left.timestamp.localeCompare(right.timestamp));
  return {
    apiAvailable,
    points,
    trades: points.filter((point) => point.kind === 'closed_trade' && point.pnl !== null),
    metrics: asRecord(source.metrics),
    account: asRecord(source.account),
    risk: asRecord(source.risk),
    freshness: asRecord(source.freshness),
    integrity: asRecord(source.integrity),
    dataStatus: typeof source.dataStatus === 'string' ? source.dataStatus : null,
    mode: typeof source.mode === 'string' ? source.mode : null,
    source: typeof source.source === 'string' ? source.source : null
  };
}

export function buildExecutionExitChartData(execution: unknown): ExecutionExitChartData {
  const apiAvailable = execution !== null && execution !== undefined;
  const source = asRecord(execution);
  const rawTrades = Array.isArray(source.recentTrades) ? source.recentTrades : [];
  const rawOpenPositions = Array.isArray(source.openPositions) ? source.openPositions : [];
  const trades = rawTrades.flatMap((value, index): ExecutionTradePoint[] => {
    const trade = asRecord(value);
    if (trade.source !== 'demo') return [];
    return [{
      key: typeof trade.tradeId === 'string' ? trade.tradeId : `execution-trade-${index}`,
      symbol: typeof trade.symbol === 'string' ? trade.symbol : null,
      source: typeof trade.source === 'string' ? trade.source : null,
      closedAt: typeof trade.closedAt === 'string' ? trade.closedAt : null,
      rMultiple: finiteNumber(trade.rMultiple),
      maxFavorableR: finiteNumber(trade.maxFavorableR),
      maxAdverseR: finiteNumber(trade.maxAdverseR),
      givebackR: finiteNumber(trade.peakToExitGivebackR)
    }];
  });
  const openPositions = rawOpenPositions.flatMap((value, index): OpenProtectionPoint[] => {
    const position = asRecord(value);
    if (position.source !== 'demo') return [];
    const direction = typeof position.direction === 'string'
      ? position.direction.trim().toLowerCase()
      : '';
    return [{
      key: typeof position.positionId === 'string' ? position.positionId : `open-position-${index}`,
      symbol: typeof position.symbol === 'string' ? position.symbol : null,
      direction: direction === 'buy' || direction === 'sell' ? direction : null,
      entryPrice: finiteNumber(position.entryPrice),
      currentR: finiteNumber(position.currentR),
      maxFavorableR: finiteNumber(position.maxFavorableR),
      givebackR: finiteNumber(position.givebackR),
      brokerStopLoss: finiteNumber(position.brokerStopLoss),
      initialStopLoss: finiteNumber(position.initialStopLoss),
      recommendation: typeof position.lastExitRecommendation === 'string'
        ? position.lastExitRecommendation
        : null,
      markedAt: typeof position.lastBrokerMarkAt === 'string' ? position.lastBrokerMarkAt : null
    }];
  });
  return { apiAvailable, trades, openPositions };
}

export function stopProtectionState(position: OpenProtectionPoint): StopProtectionState {
  const { direction, entryPrice, initialStopLoss, brokerStopLoss } = position;
  if (
    direction === null
    || entryPrice === null
    || initialStopLoss === null
    || brokerStopLoss === null
    || entryPrice <= 0
    || initialStopLoss <= 0
    || brokerStopLoss <= 0
  ) return 'unavailable';
  const validInitialRisk = direction === 'buy'
    ? initialStopLoss < entryPrice
    : initialStopLoss > entryPrice;
  if (!validInitialRisk) return 'unavailable';
  const improvement = direction === 'buy'
    ? brokerStopLoss - initialStopLoss
    : initialStopLoss - brokerStopLoss;
  const tolerance = Math.max(Math.abs(entryPrice) * 1e-10, Number.EPSILON);
  if (improvement > tolerance) return 'improved';
  if (improvement < -tolerance) return 'worsened';
  return 'unchanged';
}

export function buildRDistribution(values: Array<number | null>): RDistributionBin[] {
  const bins: RDistributionBin[] = [
    { key: 'large_loss', minimum: null, maximum: -1, count: 0 },
    { key: 'small_loss', minimum: -1, maximum: -.05, count: 0 },
    { key: 'flat', minimum: -.05, maximum: .05, count: 0 },
    { key: 'moderate_win', minimum: .05, maximum: 1, count: 0 },
    { key: 'large_win', minimum: 1, maximum: null, count: 0 }
  ];
  for (const value of values) {
    if (value === null || !Number.isFinite(value)) continue;
    if (value <= -1) bins[0]!.count += 1;
    else if (value < -.05) bins[1]!.count += 1;
    else if (value < .05) bins[2]!.count += 1;
    else if (value < 1) bins[3]!.count += 1;
    else bins[4]!.count += 1;
  }
  return bins;
}

export function buildExitLearningChartData(paper: unknown): ExitLearningChartData {
  const source = asRecord(paper);
  const exit = asRecord(source.exitLearning);
  const labels = asRecord(exit.labels);
  const requirements = asRecord(exit.trainingRequirements);
  const eligibleLabels = asRecord(exit.trainingEligibleLabels);
  const count = (value: unknown): number | null => {
    const parsed = finiteNumber(value);
    return parsed !== null && parsed >= 0 ? parsed : null;
  };
  const metric = (
    key: ExitReadinessMetric['key'],
    currentValue: unknown,
    requiredValue: unknown
  ): ExitReadinessMetric => {
    const current = count(currentValue);
    const required = count(requiredValue);
    return {
      key,
      current,
      required,
      progress: current === null || required === null || required <= 0
        ? null
        : Math.min(1, current / required)
    };
  };
  return {
    labels: {
      exitNow: count(labels.exitNow),
      hold: count(labels.hold),
      indifferent: count(labels.indifferent)
    },
    readiness: [
      metric(
        'observations',
        exit.trainingEligibleObservations ?? exit.maturedObservations,
        requirements.eligibleObservations ?? requirements.maturedObservations
      ),
      metric(
        'positions',
        exit.trainingEligiblePositions ?? exit.distinctMaturedPositions,
        requirements.distinctPositions
      ),
      metric(
        'availability',
        exit.trainingAvailabilityMinuteGroups,
        requirements.availabilityMinuteGroups
      ),
      metric(
        'exit_now',
        eligibleLabels.exitNow ?? labels.exitNow,
        requirements.exitNowLabels
      ),
      metric(
        'defer',
        eligibleLabels.defer ?? labels.hold,
        requirements.deferLabels ?? requirements.holdLabels
      )
    ],
    trainingReady: typeof exit.trainingReady === 'boolean' ? exit.trainingReady : null,
    labelContractVersion: typeof exit.labelContractVersion === 'string' ? exit.labelContractVersion : null,
    legacyExcluded: count(exit.legacyMaturedObservationsExcluded)
  };
}

export function paperOutcomeCounts(points: PaperTradePoint[]): PaperOutcomeCounts {
  const counts: PaperOutcomeCounts = {
    win: 0,
    loss: 0,
    breakeven: 0,
    unknown: 0,
    known: 0
  };
  for (const point of points) {
    counts[point.outcome] += 1;
    if (point.outcome !== 'unknown') counts.known += 1;
  }
  return counts;
}

const decisionTime = (decision: UnifiedDecision): number | null => {
  if (typeof decision.timestamp !== 'string') return null;
  const value = new Date(decision.timestamp).getTime();
  return Number.isFinite(value) ? value : null;
};

export function chronologicalDecisions(
  status: UnifiedMarketStatus | null | undefined,
  limit = 8
): UnifiedDecision[] {
  const bounded = Number.isFinite(limit) ? Math.max(1, Math.trunc(limit)) : 8;
  const decisions = [...(status?.recentDecisions ?? [])].slice(0, bounded);
  const times = decisions.map(decisionTime);
  const allDated = decisions.length > 0 && times.every((value) => value !== null);
  return allDated
    ? decisions.sort((left, right) => (decisionTime(left) ?? 0) - (decisionTime(right) ?? 0))
    : decisions.reverse();
}

export function decisionDistribution(decisions: UnifiedDecision[]): DecisionDistribution {
  const distribution: DecisionDistribution = {
    buy: 0,
    sell: 0,
    noTrade: 0,
    total: decisions.length
  };
  for (const decision of decisions) {
    if (decision.decision === 'buy') distribution.buy += 1;
    else if (decision.decision === 'sell') distribution.sell += 1;
    else distribution.noTrade += 1;
  }
  return distribution;
}
