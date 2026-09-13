export interface ClosedPaperTrade {
  pnl?: number | null;
  rMultiple?: number | null;
  closedAt?: Date | string | null;
}

export interface RecordedBrokerTrade extends ClosedPaperTrade {
  tradeId?: string | null;
  symbol?: string | null;
  result?: string | null;
  closedAt?: Date | string | null;
}

export type RecordedBrokerCurvePoint = {
  key: string;
  kind: 'closed_trade';
  symbol: string | null;
  timestamp: string;
  pnl: number;
  rMultiple: number | null;
  result: 'win' | 'loss' | 'breakeven' | null;
  balance: number | null;
  equity: null;
  drawdown: number | null;
};

const numeric = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : 0;
const optionalNumeric = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null;

const validTimestamp = (value: unknown): string | null => {
  const date = value instanceof Date
    ? value
    : typeof value === 'string' || typeof value === 'number'
      ? new Date(value)
      : null;
  return date && Number.isFinite(date.getTime()) ? date.toISOString() : null;
};

/**
 * Metrics for broker-executed trades do not invent an initial account size.
 * Cash PnL, outcomes and R statistics are taken only from recorded closes.
 * Account balance/equity and broker drawdown are attached separately from a
 * current MT5 snapshot by ReportsService.
 */
export function calculateRecordedBrokerMetrics(
  trades: RecordedBrokerTrade[]
): Record<string, number | null> {
  const valid = trades.flatMap((trade) => {
    const pnl = optionalNumeric(trade.pnl);
    return pnl === null ? [] : [{ pnl, rMultiple: optionalNumeric(trade.rMultiple) }];
  });
  const wins = valid.filter((trade) => trade.pnl > 0);
  const losses = valid.filter((trade) => trade.pnl < 0);
  const rValues = valid.flatMap((trade) => trade.rMultiple === null ? [] : [trade.rMultiple]);
  const grossProfit = wins.reduce((sum, trade) => sum + trade.pnl, 0);
  const grossLoss = Math.abs(losses.reduce((sum, trade) => sum + trade.pnl, 0));
  let consecutiveLosses = 0;
  let maximumConsecutiveLosses = 0;
  for (const trade of valid) {
    consecutiveLosses = trade.pnl < 0 ? consecutiveLosses + 1 : 0;
    maximumConsecutiveLosses = Math.max(maximumConsecutiveLosses, consecutiveLosses);
  }
  const totalPnl = valid.reduce((sum, trade) => sum + trade.pnl, 0);
  return {
    closedTrades: valid.length,
    totalPnl,
    winRate: valid.length ? wins.length / valid.length : null,
    profitFactor: grossLoss > 0 ? grossProfit / grossLoss : null,
    expectancy: valid.length ? totalPnl / valid.length : null,
    averageR: rValues.length ? rValues.reduce((sum, value) => sum + value, 0) / rValues.length : null,
    maxConsecutiveLosses: valid.length ? maximumConsecutiveLosses : null
  };
}

/**
 * Build a visible realized-balance path from immutable recorded closes,
 * anchored to the current MT5 balance. Historical equity is intentionally
 * null because tick-by-tick account snapshots were not recorded. External
 * deposits/manual trades are absorbed by the starting anchor and are never
 * presented as strategy PnL.
 */
export function buildRecordedBrokerBalanceCurve(
  trades: RecordedBrokerTrade[],
  currentBalance: number | null,
  maximumPoints = 120
): RecordedBrokerCurvePoint[] {
  const ordered = trades.flatMap((trade, index) => {
    const pnl = optionalNumeric(trade.pnl);
    const timestamp = validTimestamp(trade.closedAt);
    if (pnl === null || timestamp === null) return [];
    const result: RecordedBrokerCurvePoint['result'] = trade.result === 'win' || trade.result === 'loss' || trade.result === 'breakeven'
      ? trade.result
      : null;
    return [{ trade, pnl, timestamp, result, index }];
  }).sort((left, right) => left.timestamp.localeCompare(right.timestamp) || left.index - right.index);
  const visible = ordered.slice(-Math.max(1, Math.trunc(maximumPoints) || 120));
  const safeBalance = optionalNumeric(currentBalance);
  let balance = safeBalance === null
    ? null
    : safeBalance - visible.reduce((sum, trade) => sum + trade.pnl, 0);
  let peak = balance;
  return visible.map((item, index) => {
    if (balance !== null) {
      balance += item.pnl;
      peak = peak === null ? balance : Math.max(peak, balance);
    }
    const drawdown = balance !== null && peak !== null && peak > 0
      ? (peak - balance) / peak
      : null;
    return {
      key: typeof item.trade.tradeId === 'string' && item.trade.tradeId
        ? item.trade.tradeId
        : `broker-trade-${item.timestamp}-${index}`,
      kind: 'closed_trade',
      symbol: typeof item.trade.symbol === 'string' ? item.trade.symbol : null,
      timestamp: item.timestamp,
      pnl: item.pnl,
      rMultiple: optionalNumeric(item.trade.rMultiple),
      result: item.result,
      balance,
      equity: null,
      drawdown
    };
  });
}

export function calculatePaperMetrics(trades: ClosedPaperTrade[], initialBalance: number): Record<string, number> {
  const pnl = trades.map((trade) => numeric(trade.pnl));
  const wins = pnl.filter((value) => value > 0);
  const losses = pnl.filter((value) => value < 0);
  let equity = initialBalance;
  let highWaterMark = initialBalance;
  let maxDrawdown = 0;
  let currentLossStreak = 0;
  let maxLossStreak = 0;
  for (const value of pnl) {
    equity += value;
    highWaterMark = Math.max(highWaterMark, equity);
    if (highWaterMark > 0) maxDrawdown = Math.max(maxDrawdown, (highWaterMark - equity) / highWaterMark);
    currentLossStreak = value < 0 ? currentLossStreak + 1 : 0;
    maxLossStreak = Math.max(maxLossStreak, currentLossStreak);
  }
  const total = pnl.reduce((sum, value) => sum + value, 0);
  const rValues = trades.map((trade) => numeric(trade.rMultiple));
  return {
    closedTrades: trades.length,
    totalPnl: total,
    netReturn: initialBalance > 0 ? total / initialBalance : 0,
    winRate: trades.length ? wins.length / trades.length : 0,
    profitFactor: losses.length ? wins.reduce((sum, value) => sum + value, 0) / Math.abs(losses.reduce((sum, value) => sum + value, 0)) : 0,
    expectancy: trades.length ? total / trades.length : 0,
    averageR: rValues.length ? rValues.reduce((sum, value) => sum + value, 0) / rValues.length : 0,
    maxDrawdown,
    maxConsecutiveLosses: maxLossStreak,
    finalEquity: equity
  };
}
