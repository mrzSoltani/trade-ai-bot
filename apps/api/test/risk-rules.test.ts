import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluateRisk } from '@forex-ai/risk-rules';

const input = { autoTradeEnabled: false, tradingMode: 'demo', liveTradingEnabled: false, stopLoss: 1, takeProfit: 2, requireTakeProfit: true, spreadPoints: 5, maxSpreadPoints: 25, isNewsBlackout: false, dailyDrawdown: 0, maxDailyDrawdown: .02, totalDrawdown: 0, maxTotalDrawdown: .08, openPositions: 0, maxOpenPositions: 1, tradesToday: 0, maxTradesPerDay: 3, consecutiveLosses: 0, maxConsecutiveLosses: 3, confidence: .8, minTradeConfidence: .72, aiConfidence: .8, minSignalConfidence: .65, marketDataAgeSeconds: 1, maxMarketDataAgeSeconds: 120, newsDataAgeSeconds: 1, maxNewsDataAgeSeconds: 1800, newsRequired: false, isMartingale: false, isGrid: false };
test('blocks execution when automated trading is disabled', () => { const decision = evaluateRisk(input); assert.equal(decision.allowed, false); assert.ok(decision.reasons.includes('AUTO_TRADE_DISABLED')); });
test('blocks orders missing a stop loss', () => { const decision = evaluateRisk({ ...input, autoTradeEnabled: true, stopLoss: undefined }); assert.ok(decision.reasons.includes('STOP_LOSS_REQUIRED')); });
test('blocks spread beyond the configured maximum', () => { const decision = evaluateRisk({ ...input, autoTradeEnabled: true, spreadPoints: 26 }); assert.ok(decision.reasons.includes('SPREAD_TOO_HIGH')); });
test('blocks an executable reward-to-risk ratio below two', () => {
  const decision = evaluateRisk({
    ...input,
    autoTradeEnabled: true,
    direction: 'buy',
    entryPrice: 100,
    stopLoss: 99,
    takeProfit: 101.99,
    minimumEffectiveRiskReward: 2
  });
  assert.ok(decision.reasons.includes('EFFECTIVE_RISK_REWARD_BELOW_MINIMUM'));
});
test('accepts an executable reward-to-risk ratio of exactly two', () => {
  const decision = evaluateRisk({
    ...input,
    autoTradeEnabled: true,
    direction: 'sell',
    entryPrice: 100,
    stopLoss: 101,
    takeProfit: 98,
    minimumEffectiveRiskReward: 2
  });
  assert.equal(decision.allowed, true);
});
test('blocks live mode until its independent switch is enabled', () => {
  const decision = evaluateRisk({ ...input, autoTradeEnabled: true, tradingMode: 'live', liveTradingEnabled: false });
  assert.ok(decision.reasons.includes('LIVE_TRADING_DISABLED'));
});
test('allows the live-mode layer when explicitly enabled and all other gates pass', () => {
  const decision = evaluateRisk({ ...input, autoTradeEnabled: true, tradingMode: 'live', liveTradingEnabled: true });
  assert.equal(decision.allowed, true);
});
test('demo unrestricted mode bypasses soft limits but keeps technical gates', () => {
  const decision = evaluateRisk({
    ...input,
    autoTradeEnabled: true,
    bypassSoftLimits: true,
    isNewsBlackout: false,
    dailyDrawdown: 1,
    totalDrawdown: 1,
    openPositions: 100,
    tradesToday: 10_000,
    consecutiveLosses: 100,
    confidence: 0,
    aiConfidence: 0
  });
  assert.equal(decision.allowed, false);
  assert.ok(decision.reasons.includes('SIGNAL_CONFIDENCE_TOO_LOW'));
  const blackout = evaluateRisk({ ...input, autoTradeEnabled: true, bypassSoftLimits: true, isNewsBlackout: true });
  assert.ok(blackout.reasons.includes('NEWS_BLACKOUT_ACTIVE'));
  const stale = evaluateRisk({ ...input, autoTradeEnabled: true, bypassSoftLimits: true, marketDataAgeSeconds: 121 });
  assert.ok(stale.reasons.includes('MARKET_DATA_STALE'));
  const spread = evaluateRisk({ ...input, autoTradeEnabled: true, bypassSoftLimits: true, spreadPoints: 26 });
  assert.ok(spread.reasons.includes('SPREAD_TOO_HIGH'));
});
test('drawdown-only bypass preserves activity and loss-streak limits', () => {
  const decision = evaluateRisk({
    ...input,
    autoTradeEnabled: true,
    bypassDrawdownLimits: true,
    dailyDrawdown: 1,
    totalDrawdown: 1,
    openPositions: 1,
    tradesToday: 3,
    consecutiveLosses: 3
  });
  assert.ok(!decision.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(!decision.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
  assert.ok(decision.reasons.includes('MAX_OPEN_POSITIONS_REACHED'));
  assert.ok(decision.reasons.includes('MAX_TRADES_PER_DAY_REACHED'));
  assert.ok(decision.reasons.includes('MAX_CONSECUTIVE_LOSSES_REACHED'));
});
