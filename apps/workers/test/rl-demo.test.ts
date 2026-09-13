import assert from 'node:assert/strict';
import test from 'node:test';
import {
  rlIndependentExecutorReasons,
  rlTechnicalScore
} from '../src/rl-demo';

test('RL technical score follows the supplied feature-name order', () => {
  const row = { timestamp: new Date().toISOString(), symbol: 'EURUSD', price: 1, atr: .001, transactionCost: 0, isNewsBlackout: false, features: [.5, 1, .5, .01] };
  const score = rlTechnicalScore(row, ['rsi_centered', 'ema_spread_atr', 'macd_histogram_atr', 'log_return_4']);
  assert.ok(score > 0);
  assert.ok(score <= 1);
});

test('Unified-only mode hard-locks the historical independent RL executor', () => {
  const reasons = rlIndependentExecutorReasons({
    LEGACY_EXECUTION_LOCK: 'true',
    RL_DEMO_EXECUTION_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  });
  assert.deepEqual(reasons, ['RL_INDEPENDENT_EXECUTOR_LOCKED_BY_UNIFIED']);
});

test('legacy RL executor requires an explicit architecture unlock in addition to Demo safety flags', () => {
  assert.deepEqual(rlIndependentExecutorReasons({
    LEGACY_EXECUTION_LOCK: 'false',
    RL_DEMO_EXECUTION_ENABLED: 'true',
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: 'false',
    AUTO_TRADE_ENABLED: 'true',
    SIGNAL_ONLY_MODE: 'false'
  }), []);
});
