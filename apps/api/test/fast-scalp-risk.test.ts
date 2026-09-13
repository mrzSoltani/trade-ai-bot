import test from 'node:test';
import assert from 'node:assert/strict';
import { ConfigService } from '@nestjs/config';
import { RiskService } from '../src/risk/risk.module';
import type { CheckRiskDto } from '../src/risk/risk.dto';
import { runtimeSettingDefaults } from '../src/settings/runtime-settings.registry';
import type { RuntimeSettingsService } from '../src/settings/runtime-settings.service';

const runtime = { values: async () => ({
  ...runtimeSettingDefaults,
  fastScalpDemoExplorationEnabled: true,
  fastScalpDemoMinTradeConfidence: .40,
  fastScalpDemoMaxTradesPerDay: 96,
  fastScalpDemoMaxConsecutiveLosses: 12,
  fastScalpDemoMaxDailyDrawdown: .10,
  fastScalpDemoMaxTotalDrawdown: .20,
  rlDemoMinTradeConfidence: .22,
  rlDemoMaxTradesPerDay: 32,
  rlDemoMaxConsecutiveLosses: 4,
  rlDemoMaxDailyDrawdown: .04,
  rlDemoMaxTotalDrawdown: .12,
  unifiedCandidateDemoExecutionEnabled: true,
  unifiedCandidateDemoAllowRejectedExploration: true,
  unifiedCandidateDemoMinSignalConfidence: .20,
  unifiedCandidateDemoMinTradeConfidence: .20,
  unifiedCandidateDemoMaxTradesPerDay: 200,
  unifiedCandidateDemoMaxOpenPositions: 8,
  unifiedCandidateDemoMaxConsecutiveLosses: 25,
  unifiedCandidateDemoMaxDailyDrawdown: .10,
  unifiedCandidateDemoMaxTotalDrawdown: .20
}) } as RuntimeSettingsService;

const service = new RiskService(new ConfigService({
  AUTO_TRADE_ENABLED: true,
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: false,
  REQUIRE_TAKE_PROFIT: true,
  MAX_DAILY_DRAWDOWN: .02,
  MAX_TOTAL_DRAWDOWN: .08,
  MAX_OPEN_POSITIONS: 1,
  MAX_CONSECUTIVE_LOSSES: 3,
  MAX_TRADES_PER_DAY: 3,
  MIN_TRADE_CONFIDENCE: .72,
  MIN_SIGNAL_CONFIDENCE: .65,
  MAX_SPREAD_EURUSD_POINTS: 25,
  MAX_SPREAD_XAUUSD_POINTS: 80,
  FAST_SCALP_DEMO_EXPLORATION_ENABLED: true,
  FAST_SCALP_DEMO_MAX_TRADES_PER_DAY: 96,
  FAST_SCALP_DEMO_MAX_CONSECUTIVE_LOSSES: 12,
  FAST_SCALP_DEMO_MAX_DAILY_DRAWDOWN: .10,
  FAST_SCALP_DEMO_MAX_TOTAL_DRAWDOWN: .20,
  FAST_SCALP_DEMO_MIN_TRADE_CONFIDENCE: .40,
  FAST_SCALP_DEMO_MIN_SIGNAL_CONFIDENCE: .40,
  FAST_SCALP_MAX_TRADES_PER_DAY: 12,
  FAST_SCALP_MIN_TRADE_CONFIDENCE: .60,
  FAST_SCALP_MIN_SIGNAL_CONFIDENCE: .58,
  FAST_SCALP_MAX_SPREAD_EURUSD_POINTS: 18,
  FAST_SCALP_MAX_SPREAD_XAUUSD_POINTS: 60,
  FAST_SCALP_MARKET_DATA_MAX_AGE_SECONDS: 12,
  RL_DEMO_MAX_TRADES_PER_DAY: 32,
  RL_DEMO_MIN_TRADE_CONFIDENCE: .22,
  RL_DEMO_MIN_SIGNAL_CONFIDENCE: .22,
  RL_DEMO_MAX_SPREAD_EURUSD_POINTS: 20,
  RL_DEMO_MAX_SPREAD_XAUUSD_POINTS: 60,
  RL_DEMO_MARKET_DATA_MAX_AGE_SECONDS: 120,
  UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: true,
  UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: true,
  UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION: true,
  UNIFIED_CANDIDATE_DEMO_MAX_DAILY_DRAWDOWN: .10,
  UNIFIED_CANDIDATE_DEMO_MAX_TOTAL_DRAWDOWN: .20,
  UNIFIED_CANDIDATE_DEMO_MAX_OPEN_POSITIONS: 8,
  UNIFIED_CANDIDATE_DEMO_MAX_TRADES_PER_DAY: 200,
  UNIFIED_CANDIDATE_DEMO_MAX_CONSECUTIVE_LOSSES: 25,
  UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE: .20,
  UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE: .20,
  UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_EURUSD_POINTS: 25,
  UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_XAUUSD_POINTS: 80,
  UNIFIED_CANDIDATE_DEMO_MARKET_DATA_MAX_AGE_SECONDS: 120,
  STALE_MARKET_DATA_MAX_SECONDS: 120,
  STALE_NEWS_DATA_MAX_SECONDS: 1800
}), runtime);

const input: CheckRiskDto = {
  symbol: 'XAUUSD',
  strategy: 'fast_scalp',
  modelStatus: 'rejected_exploration',
  confidence: .7,
  aiConfidence: .7,
  spreadPoints: 10,
  stopLoss: 100,
  takeProfit: 102,
  dailyDrawdown: .03,
  totalDrawdown: .09,
  openPositions: 0,
  tradesToday: 12,
  consecutiveLosses: 3,
  marketDataAgeSeconds: 1,
  newsDataAgeSeconds: 1,
  isNewsBlackout: false,
  newsRequired: false,
  isMartingale: false,
  isGrid: false
};

const learningCanaryInput: CheckRiskDto = {
  ...input,
  symbol: 'XAUUSD',
  direction: 'buy',
  entryPrice: 101,
  stopLoss: 100,
  takeProfit: 103,
  strategy: 'unified_learning_canary',
  modelStatus: 'rejected_learning_canary',
  confidence: .30,
  aiConfidence: .30,
  dailyDrawdown: .50,
  totalDrawdown: .50,
  openPositions: 0,
  tradesToday: 0,
  consecutiveLosses: 0,
  actualIsDemo: true,
  trainingSymbol: 'XAUUSD',
  coordinatorBundleId: 'bundle-xauusd-rejected-v1',
  sourceModelVersionsHash: 'a'.repeat(64),
  decisionKey: 'unified:xauusd:learning_canary',
  featureVectorHash: 'b'.repeat(64),
  stateVersion: 'unified-market-v7',
  featureCount: 242,
  trainingScopeContract: 'single-symbol-supervised-v1'
};

const learningCanaryService = (
  overrides: Record<string, unknown> = {}
): RiskService => new RiskService(new ConfigService({
  AUTO_TRADE_ENABLED: true,
  TRADING_MODE: 'demo',
  LIVE_TRADING_ENABLED: false,
  REQUIRE_TAKE_PROFIT: true,
  MINIMUM_EFFECTIVE_RISK_REWARD: 2,
  UNIFIED_LEARNING_CANARY_ENABLED: true,
  UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: false,
  UNIFIED_LEARNING_CANARY_MIN_SIGNAL_CONFIDENCE: .20,
  UNIFIED_LEARNING_CANARY_MIN_TRADE_CONFIDENCE: .20,
  UNIFIED_LEARNING_CANARY_MAX_TRADES_PER_DAY: 48,
  UNIFIED_LEARNING_CANARY_MAX_OPEN_POSITIONS: 2,
  UNIFIED_LEARNING_CANARY_MAX_CONSECUTIVE_LOSSES: 8,
  UNIFIED_LEARNING_CANARY_MAX_DAILY_DRAWDOWN: .05,
  UNIFIED_LEARNING_CANARY_MAX_TOTAL_DRAWDOWN: .12,
  UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_XAUUSD_POINTS: 80,
  UNIFIED_CANDIDATE_DEMO_MARKET_DATA_MAX_AGE_SECONDS: 120,
  MAX_SPREAD_XAUUSD_POINTS: 80,
  MIN_SIGNAL_CONFIDENCE: .65,
  STALE_MARKET_DATA_MAX_SECONDS: 120,
  STALE_NEWS_DATA_MAX_SECONDS: 1800,
  ...overrides
}), runtime);

test('learning-canary drawdown bypass is default-off', async () => {
  const decision = await learningCanaryService().evaluate(learningCanaryInput);
  assert.ok(decision.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(decision.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
});

test('learning-canary bypass ignores only drawdown on a broker-verified Demo account', async () => {
  const enabled = learningCanaryService({
    UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: true
  });
  const allowed = await enabled.evaluate(learningCanaryInput);
  assert.equal(allowed.allowed, true);

  const activityBlocked = await enabled.evaluate({
    ...learningCanaryInput,
    openPositions: 2,
    tradesToday: 48,
    consecutiveLosses: 8
  });
  assert.ok(!activityBlocked.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(!activityBlocked.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
  assert.ok(activityBlocked.reasons.includes('MAX_OPEN_POSITIONS_REACHED'));
  assert.ok(activityBlocked.reasons.includes('MAX_TRADES_PER_DAY_REACHED'));
  assert.ok(activityBlocked.reasons.includes('MAX_CONSECUTIVE_LOSSES_REACHED'));
});

test('learning-canary bypass fails closed outside verified configured Demo', async () => {
  const enabled = learningCanaryService({
    UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: true
  });
  const actualLive = await enabled.evaluate({
    ...learningCanaryInput,
    actualIsDemo: false
  });
  assert.ok(actualLive.reasons.includes('MT5_DEMO_ACCOUNT_REQUIRED'));
  assert.ok(actualLive.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(actualLive.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));

  const configuredLive = await learningCanaryService({
    TRADING_MODE: 'live',
    LIVE_TRADING_ENABLED: true,
    UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: true
  }).evaluate(learningCanaryInput);
  assert.ok(configuredLive.reasons.includes('UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED'));
  assert.ok(configuredLive.reasons.includes('UNIFIED_LEARNING_CANARY_REQUIRES_LIVE_DISABLED'));
  assert.ok(configuredLive.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(configuredLive.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
});

test('learning-canary bypass cannot relax Standard drawdown limits', async () => {
  const decision = await learningCanaryService({
    UNIFIED_LEARNING_CANARY_DEMO_DRAWDOWN_BYPASS_ENABLED: true
  }).evaluate({
    ...learningCanaryInput,
    strategy: 'standard',
    modelStatus: 'approved',
    confidence: .80,
    aiConfidence: .80
  });
  assert.ok(decision.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(decision.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
});

test('demo candidate uses its own higher activity caps while keeping risk gates', async () => {
  const allowed = await service.evaluate(input);
  assert.equal(allowed.allowed, true);
  const blocked = await service.evaluate({ ...input, tradesToday: 96, consecutiveLosses: 12, dailyDrawdown: .10, totalDrawdown: .20 });
  assert.ok(blocked.reasons.includes('MAX_TRADES_PER_DAY_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_CONSECUTIVE_LOSSES_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
});

test('RL demo has independent loss and drawdown caps', async () => {
  const baseline = { ...input, symbol: 'EURUSD', strategy: 'rl_demo' as const, modelStatus: 'evaluated', dailyDrawdown: .03, totalDrawdown: .10, consecutiveLosses: 3, tradesToday: 10 };
  assert.equal((await service.evaluate(baseline)).allowed, true);
  const blocked = await service.evaluate({ ...baseline, dailyDrawdown: .04, totalDrawdown: .12, consecutiveLosses: 4 });
  assert.ok(blocked.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_CONSECUTIVE_LOSSES_REACHED'));
});

test('Unified Candidate has an independent verified-demo lane with non-relaxable safety ceilings', async () => {
  const candidate = {
    ...input,
    strategy: 'unified_candidate' as const,
    modelStatus: 'trained_demo_candidate' as const,
    confidence: .30,
    aiConfidence: .30,
    dailyDrawdown: .01,
    totalDrawdown: .04,
    openPositions: 0,
    tradesToday: 2,
    consecutiveLosses: 2
  };
  assert.equal((await service.evaluate(candidate)).allowed, true);
  const blocked = await service.evaluate({
    ...candidate,
    openPositions: 1,
    tradesToday: 3,
    consecutiveLosses: 3,
    dailyDrawdown: .02,
    totalDrawdown: .08
  });
  assert.ok(blocked.reasons.includes('MAX_OPEN_POSITIONS_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_TRADES_PER_DAY_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_CONSECUTIVE_LOSSES_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_DAILY_DRAWDOWN_REACHED'));
  assert.ok(blocked.reasons.includes('MAX_TOTAL_DRAWDOWN_REACHED'));
  const rejected = await service.evaluate({
    ...candidate,
    modelStatus: 'rejected_exploration'
  });
  assert.equal(rejected.allowed, false);
  assert.ok(rejected.reasons.includes('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN'));

  const explorationDisabledRuntime = {
    values: async () => ({
      ...(await runtime.values()),
      unifiedCandidateDemoAllowRejectedExploration: false
    })
  } as RuntimeSettingsService;
  const explorationDisabled = new RiskService(new ConfigService({
    AUTO_TRADE_ENABLED: true,
    TRADING_MODE: 'demo',
    LIVE_TRADING_ENABLED: false,
    REQUIRE_TAKE_PROFIT: true,
    UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED: true,
    UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED: true,
    UNIFIED_CANDIDATE_DEMO_ALLOW_REJECTED_EXPLORATION: false,
    UNIFIED_CANDIDATE_DEMO_MAX_DAILY_DRAWDOWN: .10,
    UNIFIED_CANDIDATE_DEMO_MAX_TOTAL_DRAWDOWN: .20,
    UNIFIED_CANDIDATE_DEMO_MAX_OPEN_POSITIONS: 8,
    UNIFIED_CANDIDATE_DEMO_MAX_TRADES_PER_DAY: 200,
    UNIFIED_CANDIDATE_DEMO_MAX_CONSECUTIVE_LOSSES: 25,
    UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE: .20,
    UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE: .20,
    UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_EURUSD_POINTS: 25,
    UNIFIED_CANDIDATE_DEMO_MAX_SPREAD_XAUUSD_POINTS: 80,
    UNIFIED_CANDIDATE_DEMO_MARKET_DATA_MAX_AGE_SECONDS: 120,
    STALE_NEWS_DATA_MAX_SECONDS: 1800
  }), explorationDisabledRuntime);
  const disabledDecision = await explorationDisabled.evaluate({
    ...candidate,
    modelStatus: 'rejected_exploration'
  });
  assert.ok(disabledDecision.reasons.includes(
    'UNIFIED_CANDIDATE_QUALITY_PASSED_STATUS_REQUIRED'
  ));
});
