import type { RiskDecision } from '@forex-ai/shared-types';

export interface RiskInput {
  autoTradeEnabled: boolean; tradingMode: string; liveTradingEnabled: boolean;
  bypassSoftLimits?: boolean;
  bypassDrawdownLimits?: boolean;
  direction?: 'buy' | 'sell'; entryPrice?: number; minimumEffectiveRiskReward?: number;
  stopLoss?: number; takeProfit?: number; requireTakeProfit: boolean;
  spreadPoints: number; maxSpreadPoints: number; isNewsBlackout: boolean;
  dailyDrawdown: number; maxDailyDrawdown: number; totalDrawdown: number; maxTotalDrawdown: number;
  openPositions: number; maxOpenPositions: number; tradesToday: number; maxTradesPerDay: number;
  consecutiveLosses: number; maxConsecutiveLosses: number; confidence: number; minTradeConfidence: number;
  aiConfidence?: number; minSignalConfidence: number; marketDataAgeSeconds: number; maxMarketDataAgeSeconds: number;
  newsDataAgeSeconds?: number; maxNewsDataAgeSeconds: number; newsRequired: boolean;
  isMartingale: boolean; isGrid: boolean;
}

export function effectiveRiskReward(
  direction: 'buy' | 'sell',
  entryPrice: number,
  stopLoss: number,
  takeProfit: number
): number | null {
  const risk = direction === 'buy' ? entryPrice - stopLoss : stopLoss - entryPrice;
  const reward = direction === 'buy' ? takeProfit - entryPrice : entryPrice - takeProfit;
  return Number.isFinite(risk) && Number.isFinite(reward) && risk > 0 && reward > 0 ? reward / risk : null;
}

export function evaluateRisk(input: RiskInput): RiskDecision {
  const reasons: string[] = [];
  const enforceSoftLimits = input.bypassSoftLimits !== true;
  const enforceDrawdownLimits = enforceSoftLimits && input.bypassDrawdownLimits !== true;
  if (!input.autoTradeEnabled) reasons.push('AUTO_TRADE_DISABLED');
  if (input.tradingMode !== 'demo' && input.tradingMode !== 'live') reasons.push('TRADING_MODE_INVALID');
  if (input.tradingMode === 'live' && !input.liveTradingEnabled) reasons.push('LIVE_TRADING_DISABLED');
  if (input.stopLoss === undefined || input.stopLoss <= 0) reasons.push('STOP_LOSS_REQUIRED');
  if (input.requireTakeProfit && (input.takeProfit === undefined || input.takeProfit <= 0)) reasons.push('TAKE_PROFIT_REQUIRED');
  if (
    input.direction !== undefined
    && input.entryPrice !== undefined
    && input.stopLoss !== undefined
    && input.takeProfit !== undefined
    && input.minimumEffectiveRiskReward !== undefined
  ) {
    const ratio = effectiveRiskReward(input.direction, input.entryPrice, input.stopLoss, input.takeProfit);
    if (ratio === null) reasons.push('INVALID_RISK_REWARD_GEOMETRY');
    else if (ratio + 1e-9 < input.minimumEffectiveRiskReward) reasons.push('EFFECTIVE_RISK_REWARD_BELOW_MINIMUM');
  }
  if (input.spreadPoints > input.maxSpreadPoints) reasons.push('SPREAD_TOO_HIGH');
  // Demo Lab may widen activity/drawdown caps for data collection, but it can
  // never turn a low-confidence or blacked-out signal into a market order.
  if (input.isNewsBlackout) reasons.push('NEWS_BLACKOUT_ACTIVE');
  if (enforceDrawdownLimits && input.dailyDrawdown >= input.maxDailyDrawdown) reasons.push('MAX_DAILY_DRAWDOWN_REACHED');
  if (enforceDrawdownLimits && input.totalDrawdown >= input.maxTotalDrawdown) reasons.push('MAX_TOTAL_DRAWDOWN_REACHED');
  if (enforceSoftLimits && input.openPositions >= input.maxOpenPositions) reasons.push('MAX_OPEN_POSITIONS_REACHED');
  if (enforceSoftLimits && input.tradesToday >= input.maxTradesPerDay) reasons.push('MAX_TRADES_PER_DAY_REACHED');
  if (enforceSoftLimits && input.consecutiveLosses >= input.maxConsecutiveLosses) reasons.push('MAX_CONSECUTIVE_LOSSES_REACHED');
  if (input.confidence < input.minTradeConfidence) reasons.push('SIGNAL_CONFIDENCE_TOO_LOW');
  if (input.aiConfidence !== undefined && input.aiConfidence < input.minSignalConfidence) reasons.push('AI_CONFIDENCE_TOO_LOW');
  if (input.marketDataAgeSeconds > input.maxMarketDataAgeSeconds) reasons.push('MARKET_DATA_STALE');
  if (input.newsRequired && (input.newsDataAgeSeconds === undefined || input.newsDataAgeSeconds > input.maxNewsDataAgeSeconds)) reasons.push('NEWS_DATA_STALE');
  if (input.isMartingale) reasons.push('MARTINGALE_FORBIDDEN');
  if (input.isGrid) reasons.push('GRID_FORBIDDEN');
  const allowed = reasons.length === 0;
  return { allowed, reasons, severity: allowed ? 'info' : 'critical', recommended_action: allowed ? 'allow' : 'block' };
}
