import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatAgents,
  formatAlertsStatus,
  formatDecisionJournal,
  formatDemoResetConfirmation,
  formatDemoResetStatus,
  formatExecution,
  formatExpertImpact,
  formatExpertWeights,
  formatFastScalp,
  formatLearningGrowth,
  formatLearningStatus,
  formatModels,
  formatUnifiedModelStatus,
  formatNotification,
  formatOperationalReadiness,
  formatOverview,
  formatPaper,
  formatRisk,
  formatRlPolicy,
  formatRlQuality,
  formatRuntimeSettings,
  formatRuntimeSettingValue,
  formatSettingIntent,
  formatTrainingActions,
  formatTradeLearning,
  formatWhyBlocked
} from '../src/formatters';
import type { RuntimeSetting, RuntimeSettingsSnapshot } from '../src/settings-control';

const runtimeSetting: RuntimeSetting = {
  key: 'unifiedCandidateDemoMaxDailyDrawdown',
  labelFa: 'سقف افت روزانه Unified Demo',
  descriptionFa: 'فقط برای exploration دمو',
  group: 'unified_demo',
  kind: 'number',
  unit: 'percent',
  min: 0.01,
  max: 0.25,
  step: 0.01,
  demoOnly: true,
  value: 0.10,
  envValue: 0.10,
  source: 'environment',
  targets: ['api', 'trading_engine']
};

const runtimeSnapshot: RuntimeSettingsSnapshot = {
  generatedAt: '2026-07-21T10:00:00.000Z',
  revision: 7,
  configuredMode: 'demo',
  liveTradingEnabled: false,
  settings: [runtimeSetting],
  application: {
    api: { status: 'applied', revision: 7 },
    tradingEngine: { status: 'applied', revision: 7, updatedAt: '2026-07-21T10:00:00.000Z', error: null }
  }
};

function assertTelegramMessage(message: string, expectedFragments: string[]): void {
  assert.ok(message.length <= 3900, `Telegram message is ${message.length} characters long`);
  for (const fragment of expectedFragments) {
    assert.ok(message.includes(fragment), `message is missing: ${fragment}`);
  }
}

const isolatedLtr = (value: string): string => `\u2068${value}\u2069`;
const occurrenceCount = (value: string, fragment: string): number =>
  fragment.length === 0 ? 0 : value.split(fragment).length - 1;

test('overview and risk reports expose the verified-demo candidate lane separately from Live', () => {
  const overview = formatOverview({
    generatedAt: '2026-07-27T12:00:00.000Z',
    safety: {
      tradingMode: 'demo',
      autoTradeEnabled: true,
      candidateDemoExecutionConfigured: true,
      liveTradingSupported: false,
      executionReadiness: 'CANDIDATE_DEMO_CONFIGURED_ACCOUNT_RECHECK_REQUIRED'
    },
    paper: { metrics: {} },
    risk: {}
  });
  const risk = formatRisk({
    mode: 'demo',
    autoTradeEnabled: true,
    liveTradingSupported: false,
    candidateDemoLimits: {
      executionConfigured: true,
      maxTradesPerDay: 200,
      maxOpenPositions: 8,
      maximumOrderLot: .01,
      maxDailyDrawdown: .10,
      maxTotalDrawdown: .20,
      maxConsecutiveLosses: 25,
      stopAtrMultiplier: .75,
      targetAtrMultiplier: 1.5,
      maxHoldMinutes: 30
    },
    limits: {},
    blockedSignalsLast24h: 0,
    recentEvents: []
  });

  assertTelegramMessage(overview, ['MT5 Demo Direct: 🟢', 'کنترل واقعی Demo قبل از هر سفارش', 'Live: پشتیبانی/آمادگی تأیید نشده']);
  assertTelegramMessage(risk, ['Unified Candidate Demo: 🟢', '200 معامله/روز', '8 پوزیشن', 'lot حداکثر 0.01', 'SL 0.75 ATR', 'TP 1.5 ATR']);
});

test('formatExecution summarizes MT5 positions, closed trades, and blocked orders', () => {
  const message = formatExecution({
    openPositions: [{
      symbol: 'EURUSD', direction: 'buy', strategy: 'fast_scalp', lot: 0.01,
      entryPrice: 1.08234, pnl: 3.4
    }],
    recentTrades: [{
      symbol: 'GBPUSD', direction: 'sell', result: 'win', pnl: 8.75,
      closedAt: '2026-07-21T10:15:00.000Z'
    }],
    recentOrders: [
      { symbol: 'EURUSD', direction: 'buy', status: 'filled', lot: 0.01, createdAt: '2026-07-21T10:00:00.000Z' },
      { symbol: 'USDJPY', direction: 'sell', status: 'blocked', lot: 0.01, createdAt: '2026-07-21T10:01:00.000Z', blockReasons: ['SPREAD_TOO_HIGH'] }
    ]
  });

  assertTelegramMessage(message, [
    'مرکز معاملات MT5',
    'EURUSD',
    'GBPUSD',
    'USDJPY',
    'اسپرد بیش از حد مجاز'
  ]);
});

test('formatPaper exposes the candidate lane, real R:R, and hard MT5 boundary', () => {
  const message = formatPaper({
    timezone: 'Europe/Berlin',
    initialBalance: 10_000,
    dataStatus: 'data_available',
    metrics: { closedTrades: 0, totalPnl: 0, finalEquity: 10_000, netReturn: 0, winRate: 0, profitFactor: 0, expectancy: 0, averageR: 0, maxDrawdown: 0, maxConsecutiveLosses: 0 },
    today: { day: '2026-07-27', closedTrades: 0, totalPnl: 0, winRate: 0 },
    lanes: {
      candidatePaper: {
        enabled: true,
        openPositions: 1,
        unrealizedPnl: -1.25,
        markToMarketEquity: 9_998.75,
        metrics: { closedTrades: 0, totalPnl: 0 },
        riskGuardAllowed: false,
        mt5OrderAllowed: false
      }
    },
    openPositions: [{
      symbol: 'XAUUSD',
      direction: 'sell',
      lane: 'candidate_paper',
      lot: .03,
      entryPrice: 4095,
      stopLoss: 4098,
      takeProfit: 4088.5,
      pnl: -1.25,
      mt5OrderAllowed: false
    }],
    recentTrades: []
  });

  assertTelegramMessage(message, [
    'مسیر Candidate Paper',
    'پیپر کاندید',
    'R:R 2.17',
    'سفارش MT5: قفل قطعی',
    'MT5 قفل'
  ]);
});

test('formatFastScalp reports the candidate, evaluation, exploration, and quality gate', () => {
  const message = formatFastScalp({
    selectedDemoCandidate: {
      modelVersion: 'fast-scalp-fixture-v7',
      status: 'rejected',
      algorithm: 'LightGBM',
      createdAt: '2026-07-21T09:00:00.000Z',
      validationMetrics: {
        test_net_return_proxy: 0.012,
        test_sharpe_proxy: 1.35,
        test_max_drawdown_proxy: -0.025,
        test_active_trade_count: 54,
        test_directional_hit_rate: 0.61,
        validation_net_return_proxy: 0.009
      },
      backtestMetrics: { stress_test_net_return_proxy: 0.004 }
    },
    demoExploration: {
      enabled: true,
      rate: 0.15,
      policy: { maxDrawdown: 0.03, minimumTestTrades: 40, minimumDirectionalHitRate: 0.55 }
    }
  });

  assertTelegramMessage(message, [
    'Fast Scalp M1',
    'fast-scalp-fixture-v7',
    'Demo exploration',
    'ارزیابی خارج از نمونه',
    'گیت کاندید Demo',
    'rejected'
  ]);
});

test('formatLearningGrowth compares only the latest complete cycle from the same model family', () => {
  const message = formatLearningGrowth({
    generatedAt: '2026-07-22T10:00:00.000Z',
    points: [
      {
        bundleId: 'unified-20260721100000000-old00001',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-21T10:00:00.000Z',
        thisRun: {
          walkForwardEvaluations: 20,
          validationHeadSamples: 1000,
          holdoutHeadSamples: 500
        },
        quality: {
          gatePassed: false,
          worstTestNetReturn: 0.01,
          worstTestSharpe: 1,
          worstTestHitRate: 0.5,
          worstTestMaxDrawdown: -0.05
        },
        prequentialShadow: {
          maturedPredictions: 10,
          activeHitRate: 0.4
        },
        heads: [{
          horizonMinutes: 5,
          quality: {
            testNetReturn: 0.01,
            testSharpe: 1,
            testHitRate: 0.5
          }
        }]
      },
      {
        bundleId: 'unified-neural-tabm-20260721110000000-other001',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-21T11:00:00.000Z',
        thisRun: {
          walkForwardEvaluations: 999,
          validationHeadSamples: 999,
          holdoutHeadSamples: 999
        },
        quality: {
          gatePassed: false,
          worstTestNetReturn: -0.9,
          worstTestSharpe: -9,
          worstTestHitRate: 0.1,
          worstTestMaxDrawdown: -0.9
        },
        prequentialShadow: {
          maturedPredictions: 999,
          activeHitRate: 0.1
        }
      },
      {
        bundleId: 'unified-20260722100000000-new00001',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-22T10:00:00.000Z',
        thisRun: {
          walkForwardEvaluations: 30,
          validationHeadSamples: 1250,
          holdoutHeadSamples: 600,
          newDatasetVersions: 3
        },
        evidence: { marketWindowAdvanced: true },
        quality: {
          gatePassed: false,
          worstTestNetReturn: 0.012,
          worstTestSharpe: 1.2,
          worstTestHitRate: 0.6,
          worstTestMaxDrawdown: -0.04
        },
        prequentialShadow: {
          maturedPredictions: 15,
          activeHitRate: 0.5
        },
        heads: [{
          horizonMinutes: 5,
          quality: {
            testNetReturn: 0.012,
            testSharpe: 1.2,
            testHitRate: 0.6
          }
        }]
      }
    ]
  });

  assertTelegramMessage(message, [
    'unified-20260722100000000-new00001',
    'unified-20260721100000000-old00001',
    'Standard / LightGBM',
    'پنجرهٔ بازار جلو رفته | dataset-version تازهٔ این اجرا: 3',
    '20 → 30 | تغییر نسبی +50.00%',
    '1.00% → 1.20% | تغییر +0.20 واحد درصد (Δ +0.002000)',
    '1 → 1.2 | تغییر Δ +0.200',
    '50.00% → 60.00% | تغییر +10.00 واحد درصد (Δ +0.100000)',
    '-5.00% → -4.00% | تغییر +1.00 واحد درصد (Δ +0.010000)',
    'Head 5m',
    'گیت کیفیت'
  ]);
  assert.equal(message.includes('unified-neural-tabm-20260721110000000-other001'), false);
  assert.equal(message.includes('1.00% → 1.20% | تغییر نسبی'), false);
});

test('formatLearningGrowth uses an explicit algorithm before the bundle prefix', () => {
  const message = formatLearningGrowth({
    generatedAt: '2026-07-22T10:00:00.000Z',
    points: [
      {
        bundleId: 'legacy-sequence-cycle-a',
        algorithm: 'temporal_cnn',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-20T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 10 },
        quality: {},
        prequentialShadow: {}
      },
      {
        bundleId: 'unified-20260721100000000-standard1',
        algorithm: 'lightgbm',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-21T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 100 },
        quality: {},
        prequentialShadow: {}
      },
      {
        bundleId: 'legacy-sequence-cycle-b',
        algorithm: 'tcn',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-22T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 15 },
        quality: {},
        prequentialShadow: {}
      }
    ]
  });

  assertTelegramMessage(message, [
    'خانوادهٔ قابل‌مقایسه: TCN',
    'چرخهٔ مبنا: legacy-sequence-cycle-a',
    '10 → 15 | تغییر نسبی +50.00%'
  ]);
  assert.equal(message.includes('standard1'), false);
});

test('formatLearningGrowth refuses a baseline from another algorithm family', () => {
  const message = formatLearningGrowth({
    generatedAt: '2026-07-22T10:00:00.000Z',
    points: [
      {
        bundleId: 'unified-20260721100000000-standard1',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-21T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 20 },
        quality: { worstTestNetReturn: 0.01 },
        prequentialShadow: {}
      },
      {
        bundleId: 'unified-neural-tabm-20260722100000000-latest01',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-22T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 30, newDatasetVersions: 0 },
        evidence: { marketWindowAdvanced: false },
        quality: { worstTestNetReturn: 0.02 },
        prequentialShadow: {}
      }
    ]
  });

  assertTelegramMessage(message, [
    'خانوادهٔ قابل‌مقایسه: Neural TabM',
    'چرخهٔ مبنا: وجود ندارد',
    'پنجرهٔ بازار جلو نرفته | dataset-version تازهٔ این اجرا: 0',
    'چرخه‌های الگوریتم‌های دیگر عمداً مبنا نشده‌اند'
  ]);
  assert.equal(message.includes('20 → 30'), false);
  assert.equal(message.includes('تغییر نسبی'), false);
});

test('formatLearningGrowth keeps zero count baselines non-computable but uses point deltas for rates', () => {
  const message = formatLearningGrowth({
    generatedAt: '2026-07-22T10:00:00.000Z',
    points: [
      {
        bundleId: 'unified-20260721100000000-zero0001',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-21T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 0 },
        quality: { worstTestNetReturn: 0, worstTestSharpe: -0.01 },
        prequentialShadow: {}
      },
      {
        bundleId: 'unified-20260722100000000-small001',
        status: 'rejected',
        complete: true,
        finishedAt: '2026-07-22T10:00:00.000Z',
        thisRun: { walkForwardEvaluations: 5 },
        quality: { worstTestNetReturn: 0.000001, worstTestSharpe: 0.01 },
        prequentialShadow: {}
      }
    ]
  });

  assertTelegramMessage(message, [
    '0 → 5 | تغییر قابل محاسبه نیست (خط مبنای شمارنده صفر است)',
    '0.00% → 0.00% | تغییر +0.0001 واحد درصد (Δ +0.000001)',
    '-0.01 → 0.01 | تغییر Δ +0.020'
  ]);
  assert.equal(message.includes('0.00% → 0.00% | تغییر نسبی'), false);
});

test('model report exposes recorded causal TCN telemetry and makes execution prohibition explicit', () => {
  const message = formatModels({
    versions: 4,
    trainingRuns: 7,
    predictions: 20,
    rlPolicies: 0,
    rlEpisodes: 0,
    latestModel: {
      modelVersion: 'classical-current',
      algorithm: 'lightgbm',
      status: 'trained',
      validationMetrics: {}
    },
    latestNeuralChallenger: {
      modelVersion: 'tcn-shadow-v1',
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      stage: 'research_shadow',
      status: 'trained',
      sequenceLength: 128,
      parameterCount: 245760,
      seed: 42,
      inferenceLatencyMs: 7.25,
      inputContract: { kind: 'causal_sequence', shape: [128, 62] },
      calibrationMetrics: { test_brier_score: .184 },
      epochCurves: {
        train_loss: [1.2, .9, .7],
        validation_loss: [1.3, 1.0, .82]
      }
    }
  });

  assertTelegramMessage(message, [
    'Neural Challenger / RESEARCH SHADOW — NO EXECUTION',
    'algorithm temporal_cnn',
    'architecture causal_tcn_v1',
    'sequence 128 bars',
    'params 245,760',
    'latency 7.25ms',
    'Input contract:',
    'Calibration:',
    'train_loss (3 epoch):',
    'اجازهٔ ارسال سفارش ندارد'
  ]);
});

test('model report does not invent missing neural telemetry', () => {
  const message = formatModels({
    latestModel: {
      modelVersion: 'tcn-minimal',
      algorithm: 'temporal_cnn',
      status: 'trained',
      validationMetrics: {}
    }
  });

  assertTelegramMessage(message, [
    'Neural Challenger / RESEARCH SHADOW — NO EXECUTION',
    'architecture causal_tcn_v1'
  ]);
  assert.equal(message.includes('params '), false);
  assert.equal(message.includes('latency '), false);
  assert.equal(message.includes('Calibration:'), false);
  assert.equal(message.includes('Input contract:'), false);
});

test('expert weight report shows scoped Demo/Shadow weights, evidence windows, and zero reason', () => {
  const message = formatExpertWeights({
    expertPortfolio: {
      contractVersion: 'algorithm-expert-portfolio-v2',
      capabilities: [{ id: 'causal_tcn', displayName: 'Causal TCN' }],
      routing: {
        contractVersion: 'bounded-demo-advisory-algorithm-moe-v2',
        scopes: [{
          symbol: 'XAUUSD', horizon: '5m', regime: 'london',
          weights: [{
            expertId: 'causal_tcn', weight: 0, demoAdvisoryWeight: 0,
            demoColdStartReasons: ['DEMO_INDEPENDENT_DAYS_BELOW_COLD_START_MINIMUM'],
            evidence: {
              activeHitRate: .55, netDirectionalReturn: .002,
              lastEvidenceAt: '2026-08-09T10:00:00.000Z',
              windows: {
                day: { maturePredictions: 6 }, week: { maturePredictions: 12 }, month: { maturePredictions: 20 }
              }
            }
          }]
        }]
      }
    }
  });
  assertTelegramMessage(message, [
    'وزن مدل‌های متخصص',
    'XAUUSD 5m',
    'Demo 0.00%',
    'روز 6 | هفته 12 | ماه 20',
    'علت وزن صفر: روز مستقل کافی نیست',
    'وزن صفر یعنی مدل حذف نشده'
  ]);
});

test('expert impact report shows before/after audit and non-causal Demo association', () => {
  const message = formatExpertImpact({
    decisions: [{
      symbol: 'XAUUSD', timestamp: '2026-08-09T10:00:00.000Z',
      expertBlend: {
        contractVersion: 'bounded-demo-expert-blend-v1', demoOnly: true,
        singleCoordinator: true, executionAuthority: false, applied: true,
        effectiveExternalWeight: .03, disagreement: .08, changedAction: false, abstain: false,
        baseline: { probabilities: { buy: .2, flat: .7, sell: .1 }, action: 'no_trade', edgeR: .01 },
        final: { probabilities: { buy: .24, flat: .66, sell: .1 }, action: 'no_trade', edgeR: .03 },
        perHorizon: [{ horizon: '5m', experts: [{ expertId: 'causal_tcn', effectiveWeight: .03 }] }]
      }
    }],
    expertPnlAssociation: {
      contractVersion: 'demo-expert-blend-pnl-association-v1', availability: 'available',
      experts: [{ expertId: 'causal_tcn', influencedTrades: 4, wins: 3, losses: 1, averageEffectiveWeight: .025, weightedRealizedPnl: .42 }]
    }
  });
  assertTelegramMessage(message, [
    'اثر متخصص‌ها در معاملات',
    'Buy: 20.00% → 24.00%',
    'No-trade: 70.00% → 66.00%',
    '5m: causal_tcn 3.00%',
    'برد/باخت 3/1',
    'همبستگی وزنی است، نه اثبات سود علّی'
  ]);
});

test('RL quality report separates selection, locked holdout, stress, and legacy history', () => {
  const message = formatRlQuality({ rlPolicies: [
    {
      policyVersion: 'rl-XAUUSD-M1-v2', status: 'rejected', trainingConfig: { symbol: 'XAUUSD', timeframe: 'M1' },
      evaluationMetrics: {
        locked_holdout_evaluated: 1,
        selection_validation_total_return: .01, selection_validation_mean_sharpe: .5,
        selection_validation_max_drawdown: .03, selection_validation_number_of_trades: 30,
        locked_holdout_total_return: .008, locked_holdout_mean_sharpe: .4,
        locked_holdout_max_drawdown: .04, locked_holdout_number_of_trades: 24,
        locked_holdout_stress_total_return: .003, locked_holdout_stress_mean_sharpe: .2,
        locked_holdout_stress_max_drawdown: .05, locked_holdout_stress_number_of_trades: 24
      }
    },
    {
      policyVersion: 'rl-XAUUSD-M1-v1', status: 'rejected', trainingConfig: { timeframe: 'M1' },
      evaluationMetrics: { validation_total_return: -.01, stress_cost_total_return: -.02 }
    }
  ] });
  assertTelegramMessage(message, [
    'Selection validation: بازده 1.00%',
    'Locked holdout: بازده 0.80%',
    'Locked stress: بازده 0.30%',
    'رکورد Legacy',
    'با Locked holdout جدید قابل‌قیاس نیست'
  ]);
});

test('legacy RL policy report never presents old validation as locked holdout', () => {
  const message = formatRlPolicy({ latestRlPolicy: {
    policyVersion: 'rl-XAUUSD-M1-v1', status: 'rejected', algorithm: 'ppo',
    trainingConfig: { symbol: 'XAUUSD', timeframe: 'M1' },
    evaluationMetrics: { validation_total_return: -.01, stress_cost_total_return: -.02 }
  } });
  assertTelegramMessage(message, [
    'Locked holdout مستقل: N/A',
    'Legacy فقط برای تاریخ قدیمی',
    'Validation -1.00%'
  ]);
});

test('Unified model report excludes legacy Fast and RL inventory', () => {
  const message = formatUnifiedModelStatus({
    inferenceMode: 'candidate_demo',
    servingAlgorithm: 'lightgbm',
    architecture: 'unified_tabular_v1',
    candidateDemoExecutionConfigured: true,
    candidateDemoQualityQualified: false,
    candidateDemoRejectedExplorationConfigured: true,
    candidateShadowBundle: {
      bundleId: 'unified-20260803-demo',
      rejectedExploration: true,
      heads: [5, 15, 30].map((horizonMinutes) => ({
        horizonMinutes,
        modelType: `unified_market_${horizonMinutes}m`,
        status: 'rejected',
        algorithm: 'lightgbm',
        validationMetrics: { test_net_return_proxy: .01, test_directional_hit_rate: .55, test_active_trade_count: 20 }
      }))
    },
    recentDecisions: [{ action: 'no_trade', confidence: .51, edgeR: -.1, timestamp: '2026-08-03T10:00:00.000Z' }]
  });

  assertTelegramMessage(message, ['مدل اصلی Unified', 'حالت inference:', 'unified-20260803-demo', 'افق 5 دقیقه', 'رد', 'No-trade 1']);
  assert.equal(message.includes('exploration کنترل‌شدهٔ مدل ردشده فعال است'), false);
  assert.equal(/Fast|سیاست RL/.test(message), false);
});

test('formatAgents includes operational details and trims a large fixture for Telegram', () => {
  const agents = Array.from({ length: 60 }, (_, index) => ({
    label: `Agent Fixture ${index + 1}`,
    status: index === 0 ? 'running' : 'waiting',
    phase: 'continuous-monitoring',
    detail: `fixture-detail-${index + 1} ${'x'.repeat(240)}`,
    lastHeartbeatAt: '2026-07-21T10:20:00.000Z',
    metrics: { processed: index * 10, queue: index, mode: 'demo' }
  }));
  const message = formatAgents({
    summary: { total: 60, online: 60, running: 1, errors: 0 },
    agents
  });

  assertTelegramMessage(message, [
    'اتاق کنترل ایجنت‌ها',
    'کل: 60',
    'Agent Fixture 1',
    'Heartbeat:',
    'Metrics:'
  ]);
  assert.ok(message.endsWith('…'), 'large agent report should be visibly truncated');
});

test('formatAgents separates live heartbeat, configured-off, and Unified-superseded states', () => {
  const message = formatAgents({
    summary: {
      total: 4,
      heartbeatAlive: 4,
      enabled: 2,
      running: 1,
      waiting: 1,
      superseded: 1,
      disabledByConfig: 1,
      errors: 0
    },
    agents: [
      {
        id: 'fast_scalp_inference',
        label: 'Fast Scalp Inference',
        status: 'disabled',
        phase: 'legacy_lane_locked',
        heartbeatState: 'alive',
        activationState: 'superseded',
        activityState: 'inactive',
        lastHeartbeatAt: '2026-07-21T10:20:00.000Z',
        detail: 'legacy fixture'
      },
      {
        id: 'foundation_model',
        label: 'Foundation Model',
        status: 'disabled',
        phase: 'disabled_by_config',
        heartbeatState: 'alive',
        activationState: 'disabled_by_config',
        activityState: 'inactive',
        lastHeartbeatAt: '2026-07-21T10:20:00.000Z',
        detail: 'optional fixture'
      }
    ]
  });

  assertTelegramMessage(message, [
    'heartbeat زنده: 4',
    'فعال در معماری: 2',
    'جایگزین‌شده: 1',
    'خاموش در تنظیمات: 1',
    'جایگزین‌شده توسط Unified',
    'در تنظیمات غیرفعال',
    'Heartbeat: زنده'
  ]);
});

test('formatAgents labels sequence progress as completed heads and never as epoch learning percent', () => {
  const message = formatAgents({
    summary: { total: 1, heartbeatAlive: 1, enabled: 1, running: 1, waiting: 0, errors: 0 },
    agents: [{
      id: 'unified_patchtst_challenger',
      label: 'PatchTST',
      status: 'running',
      phase: 'training_head_5m',
      progress: 0,
      lastHeartbeatAt: '2026-08-09T10:20:00.000Z',
      detail: 'Training PatchTST 5m head',
      metrics: { completedHeads: 0, totalHeads: 3, epochs: 48 }
    }]
  });

  assertTelegramMessage(message, [
    'پیشرفت سطح Head: 0/3 Head کامل‌شده',
    'پیشرفت epoch داخل Head فعلی: N/A'
  ]);
  assert.doesNotMatch(message, /0%.*یادگیری/);
});

test('formatAlertsStatus makes pause state and its limited scope explicit', () => {
  const message = formatAlertsStatus({
    paused: true,
    updatedAt: '2026-07-21T10:30:00.000Z'
  });

  assertTelegramMessage(message, [
    'مرکز اعلان‌های تلگرام',
    'متوقف',
    'آخرین تغییر',
    'Risk Engine'
  ]);
});

test('training lifecycle notification is Persian and reports a rejected Unified bundle', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'rejected',
      occurredAt: '2026-07-25T12:00:00.000Z',
      bundleId: 'unified-20260725',
      trained: 0,
      rejected: 3,
      failed: 0,
      detail: 'BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS'
    }
  });

  assertTelegramMessage(message, [
    'اعلان چرخه مدل',
    'مدل یکپارچه چندافقی',
    'گیت کیفیت',
    'قبول: 0',
    'رد: 3',
    'مجوز معامله'
  ]);
});

test('Stage-A opportunity notification is not mislabeled as Unified training', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'impulse_precursor_training',
      stage: 'completed',
      occurredAt: '2026-08-07T01:00:00.000Z',
      samples: 12_000,
      positives: 1_800,
      positiveRate: .15,
      tierCounts: {
        quiet: 10_200,
        medium: 900,
        strong: 600,
        exceptional: 300
      },
      speedCounts: {
        noFastProfit: 10_200,
        immediateOneToTwoBars: 750,
        fastThreeBars: 550,
        lateFourToFiveBars: 500
      },
      xauSixDollar: {
        eligible: 1_200,
        positives: 84,
        positiveRate: .07
      },
      weightDiagnostics: {
        effectiveSamples: 2_450,
        average: 1
      },
      featureStability: {
        independentFoldCount: 5,
        seedCount: 5,
        topFeatures: [{
          name: 'm1_momentum_acceleration',
          selectionFrequency: .92
        }]
      },
      metrics: {
        test_roc_auc: .61,
        test_average_precision: .23
      },
      detail: 'IMPULSE_PRECURSOR_SHADOW_READY'
    }
  });

  assertTelegramMessage(message, [
    'مدل فرصت سریع Stage-A',
    'نمونه: 12,000',
    'نرخ فرصت',
    'متوسط 1R: 900',
    'فوری ۱–۲ کندل: 750',
    'حداقل ۶ دلار در ۵ کندل: 84 از 1,200',
    'شاهد مؤثر پس از حذف هم‌پوشانی: 2,450',
    'm1_momentum_acceleration',
    'پایداری انتخاب',
    'ROC-AUC آزمون'
  ]);
  assert.equal(message.includes('مدل یکپارچه چندافقی'), false);
});

test('detailed Unified notification reports real OOS, locked holdout, stress, budget, and gate reasons', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'rejected',
      occurredAt: '2026-07-25T12:00:00.000Z',
      bundleId: 'unified-detailed-fixture',
      trained: 2,
      rejected: 1,
      failed: 0,
      durationSeconds: 7_445,
      trainingBudget: {
        algorithm: 'temporal_cnn',
        epochs: 24,
        datasetLimit: 5_000,
        batchSize: 256,
        targetFolds: 4,
        targetSeeds: 5,
        sequenceLength: 96
      },
      evaluationSummary: {
        folds: 4,
        seeds: 5,
        evaluationsPerHead: 20,
        trainSamples: 3_200,
        validationSamples: 800,
        holdoutSamples: 1_000
      },
      headResults: [{
        horizonMinutes: 5,
        status: 'rejected',
        samples: 5_000,
        version: 'tcn-h5-fixture',
        validation: {
          netReturn: 0.012,
          sharpe: 1.18,
          hitRate: 0.57,
          activeTrades: 82,
          balancedAccuracy: 0.55
        },
        holdout: {
          netReturn: -0.004,
          sharpe: -0.31,
          hitRate: 0.48,
          activeTrades: 31,
          maxDrawdown: -0.022,
          balancedAccuracy: 0.49
        },
        stress: {
          netReturn: -0.009,
          sharpe: -0.65,
          maxDrawdown: -0.031
        },
        evaluation: {
          folds: 4,
          seeds: 5,
          evaluations: 20,
          trainSamples: 3_200,
          validationSamples: 800,
          holdoutSamples: 1_000
        },
        qualityGateReasons: [
          'TEST_NET_RETURN_NOT_POSITIVE',
          'TEST_SHARPE_BELOW_MINIMUM'
        ]
      }]
    }
  });

  assertTelegramMessage(message, [
    'مدت چرخه: 2 ساعت و 4 دقیقه و 5 ثانیه',
    `بودجهٔ آموزش: الگوریتم ${isolatedLtr('temporal_cnn')}`,
    isolatedLtr('24 epoch'),
    `${isolatedLtr('4 fold')} هدف`,
    `${isolatedLtr('5 seed')} هدف`,
    `طرح آزمون: ${isolatedLtr('4 fold')} | ${isolatedLtr('5 seed')} | 20 ارزیابی ${isolatedLtr('OOS')}`,
    `نتیجهٔ واقعی هر ${isolatedLtr('Head')}`,
    'افق 5 دقیقه',
    'رد گیت کیفیت',
    `${isolatedLtr('Validation OOS')}: بازده 1.20% | Sharpe 1.18 | Hit 57.00% | معامله 82`,
    `${isolatedLtr('Locked holdout/test')}: بازده -0.40% | Sharpe -0.31`,
    'Max DD -2.20%',
    `${isolatedLtr('Stress test')}: بازده -0.90% | Sharpe -0.65 | Max DD -3.10%`,
    `بازده خالص Locked holdout مثبت نیست (${isolatedLtr('TEST_NET_RETURN_NOT_POSITIVE')})`,
    `آموزش و آزمون‌های ${isolatedLtr('OOS')}، ${isolatedLtr('Locked holdout')} و ${isolatedLtr('Stress')} اجرا شد`,
    `${isolatedLtr('Bundle')} ارتقا یا اجرا نمی‌شود`
  ]);
});

test('failed Unified head explicitly says training and valid tests did not complete', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'failed',
      occurredAt: '2026-07-25T12:00:00.000Z',
      bundleId: 'unified-failed-fixture',
      trained: 0,
      rejected: 0,
      failed: 3,
      durationSeconds: 38,
      headResults: [{
        horizonMinutes: 5,
        status: 'failed',
        samples: 5_000,
        error: 'UNIFIED_TRAINING_HTTP_500:ATTRIBUTE_ERROR'
      }]
    }
  });

  assertTelegramMessage(message, [
    'با خطا متوقف شد',
    'مدت چرخه: 38 ثانیه',
    'افق 5 دقیقه | 🔴 خطای آموزش',
    `برای ${isolatedLtr('Head')}های خطادار آموزش کامل نشد`,
    `تست معتبر ${isolatedLtr('Validation/Holdout/Stress')} تولید نشد`,
    'خطای داخلی در دسترسی به یکی از ویژگی‌ها',
    isolatedLtr('UNIFIED_TRAINING_HTTP_500:ATTRIBUTE_ERROR'),
    'این چرخه مدل و تست معتبر کامل تولید نکرد',
    `${isolatedLtr('Bundle')} قابل استفاده یا ارتقا نیست`
  ]);
  assert.equal(message.includes('با موفقیت تمام شد'), false);
});

test('TCN failure notification is concise, bidi-isolated, and contains every diagnostic exactly once', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'failed',
      occurredAt: '2026-07-28T12:26:23.335Z',
      bundleId: 'unified-tcn-20260728122604750-201465e0',
      trained: 0,
      rejected: 0,
      failed: 3,
      durationSeconds: 18.586,
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      lane: 'temporal_cnn_sequence_challenger',
      trainingBudget: {
        algorithm: 'temporal_cnn',
        epochs: 24,
        datasetLimit: 7_500,
        targetFolds: 4,
        targetSeeds: 5,
        sequenceLength: 64
      },
      headResults: [
        {
          horizonMinutes: 5,
          status: 'failed',
          samples: 5_445,
          error: 'UNIFIED_TCN_TRAINING_HTTP_422:WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS'
        },
        {
          horizonMinutes: 15,
          status: 'failed',
          samples: 5_454,
          error: 'UNIFIED_TCN_TRAINING_HTTP_503:TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_767MB_BELOW_768MB'
        },
        {
          horizonMinutes: 30,
          status: 'failed',
          samples: 5_456,
          error: 'UNIFIED_TCN_TRAINING_HTTP_503:TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_714MB_BELOW_768MB'
        }
      ],
      detail: 'TCN_BUNDLE_TRAINING_FAILED'
    }
  });

  const commonDiagnostics = [
    `${isolatedLtr('Holdout')} = بخش دست‌نخوردهٔ تاریخ بازار؛ ${isolatedLtr('Stress')} = همان بخش با هزینهٔ اجرای بالاتر.`,
    `برای ${isolatedLtr('Head')}های خطادار آموزش کامل نشد؛ بنابراین تست معتبر ${isolatedLtr('Validation/Holdout/Stress')} تولید نشد.`,
    `نتیجهٔ نهایی: آموزش کامل نشد و این چرخه مدل و تست معتبر کامل تولید نکرد؛ ${isolatedLtr('Bundle')} قابل استفاده یا ارتقا نیست.`,
    `این چرخه پژوهشی/${isolatedLtr('Shadow')} است؛ پایان آموزش به‌تنهایی مجوز معامله یا استقرار مدل نیست.`
  ];
  const technicalCodes = [
    'UNIFIED_TCN_TRAINING_HTTP_422:WALK_FORWARD_TRAINING_SPLIT_MISSING_LABEL_CLASS',
    'UNIFIED_TCN_TRAINING_HTTP_503:TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_767MB_BELOW_768MB',
    'UNIFIED_TCN_TRAINING_HTTP_503:TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_714MB_BELOW_768MB',
    'TCN_BUNDLE_TRAINING_FAILED'
  ];
  const knownExplanations = [
    `در یکی از تقسیم‌های زمانی ${isolatedLtr('Walk-forward')} حداقل یکی از کلاس‌های خرید، خنثی یا فروش وجود نداشت.`,
    `حافظهٔ آزاد برای آموزش کافی نبود: ${isolatedLtr('767 MB')} موجود بود و حداقل ${isolatedLtr('768 MB')} لازم است.`,
    `حافظهٔ آزاد برای آموزش کافی نبود: ${isolatedLtr('714 MB')} موجود بود و حداقل ${isolatedLtr('768 MB')} لازم است.`
  ];

  assertTelegramMessage(message, [...commonDiagnostics, ...knownExplanations]);
  for (const fragment of [...commonDiagnostics, ...knownExplanations]) {
    assert.equal(occurrenceCount(message, fragment), 1, `diagnostic must occur once: ${fragment}`);
  }
  for (const code of technicalCodes) {
    assert.equal(occurrenceCount(message, code), 1, `technical code must occur once: ${code}`);
    assert.ok(message.includes(isolatedLtr(code)), `technical code is missing bidi isolation: ${code}`);
  }
  assert.equal(message.includes('آموزش این Head کامل نشد'), false);
  assert.equal(occurrenceCount(message, '\u2068'), occurrenceCount(message, '\u2069'));
});

test('trained Unified head is described as research shadow only', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'completed',
      occurredAt: '2026-07-25T12:00:00.000Z',
      trained: 3,
      rejected: 0,
      failed: 0,
      headResults: [{
        horizonMinutes: 15,
        status: 'trained',
        classDistribution: {
          sell: 120,
          flat: 9_700,
          buy: 180,
          directionalRate: 0.03
        },
        validation: { netReturn: 0.01 },
        holdout: { netReturn: 0.008, sharpe: 1.2, activeTrades: 44 },
        stress: { netReturn: 0.002 }
      }]
    }
  });

  assertTelegramMessage(message, [
    `قبول پژوهشی — فقط ${isolatedLtr('Shadow')}`,
    'توزیع برچسب: فروش 120 | خنثی 9,700 | خرید 180 | سهم جهت‌دار 3.00%',
    'گیت پژوهشی عبور کرده است',
    `فقط ${isolatedLtr('Shadow')} است`,
    'مجوز معامله یا استقرار ندارد'
  ]);
});

test('sequence-neural training notification reports only supplied shadow metadata', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'unified_training',
      stage: 'started',
      occurredAt: '2026-07-26T12:00:00.000Z',
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      sequenceLength: 96,
      parameterCount: 120000,
      horizonsMinutes: [5, 15, 30],
      stateTimeframes: ['M1', 'M5', 'M15', 'H1'],
      trainingBudget: {
        algorithm: 'temporal_cnn',
        epochs: 24,
        datasetLimit: 7_500,
        walkForwardFolds: 4,
        walkForwardSeeds: 5,
        sequenceLength: 64
      }
    }
  });

  assertTelegramMessage(message, [
    'شروع شد',
    'Neural Challenger / RESEARCH SHADOW — NO EXECUTION',
    'sequence 96 bars',
    'params 120,000',
    '24 epoch',
    '4 fold',
    '5 seed',
    'اجازهٔ ارسال سفارش ندارد'
  ]);
  assert.equal(message.includes('latency '), false);
});

test('skipped training notification is not described as a successful model run', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'rl_training',
      stage: 'completed',
      resultStatus: 'skipped',
      occurredAt: '2026-07-25T12:00:00.000Z',
      samples: 120,
      detail: 'INSUFFICIENT_RL_SAMPLES'
    }
  });

  assertTelegramMessage(message, ['بدون اجرای مدل', 'داده کافی نبود', 'INSUFFICIENT_RL_SAMPLES']);
  assert.equal(message.includes('با موفقیت تمام شد'), false);
});

test('RL training notification separates selection and independent locked evidence', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'rl_training', stage: 'completed', resultStatus: 'rejected',
      occurredAt: '2026-08-09T12:00:00.000Z', samples: 900, policyVersion: 'rl-XAUUSD-M1-v2',
      metrics: {
        locked_holdout_evaluated: 1,
        selection_validation_total_return: .01, selection_validation_mean_sharpe: .5,
        selection_validation_max_drawdown: .03, selection_validation_number_of_trades: 30,
        locked_holdout_total_return: .008, locked_holdout_mean_sharpe: .4,
        locked_holdout_max_drawdown: .04, locked_holdout_number_of_trades: 24,
        locked_holdout_stress_total_return: .003, locked_holdout_stress_mean_sharpe: .2,
        locked_holdout_stress_max_drawdown: .05
      }
    }
  });
  assertTelegramMessage(message, [
    'Selection validation: بازده 1.00%',
    'Locked holdout: بازده 0.80%',
    'Locked stress: بازده 0.30%'
  ]);
  assert.equal(message.includes('Holdout return:'), false);
});

test('legacy RL training notification labels missing locked holdout explicitly', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'rl_training', stage: 'completed', resultStatus: 'rejected',
      occurredAt: '2026-08-09T12:00:00.000Z', samples: 500,
      metrics: { validation_total_return: -.01, walk_forward_mean_return: -.02 }
    }
  });
  assertTelegramMessage(message, [
    'Locked holdout مستقل: N/A',
    'Legacy فقط برای تاریخ قدیمی',
    'Validation -1.00%'
  ]);
});

test('Foundation historical notification separates diagnostic evidence from Router authority', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'foundation_historical_evaluation',
      stage: 'completed',
      resultStatus: 'partial',
      occurredAt: '2026-08-09T12:00:00.000Z',
      casesSubmitted: 20,
      accumulatedPoints: 40,
      evaluatedProviders: 1,
      blockedProviders: 1,
      failedProviders: 0,
      providers: [{
        providerKey: 'chronos_primary',
        status: 'evaluated',
        samples: 40,
        activeHitRate: .58,
        netDirectionalReturnAfterCost: .006,
        maeImprovementVsZeroReturn: .0002,
        intervalCoverage: .85
      }]
    }
  });
  assertTelegramMessage(message, [
    'ارزیابی تاریخی Foundation',
    'مبدأ این چرخه: 20',
    'کل شاهد ذخیره‌شده: 40',
    isolatedLtr('chronos_primary'),
    'Hit 58.00%',
    'فقط تشخیصی است',
    'وزن Router یا مجوز سفارش نمی‌سازد'
  ]);
});

test('runtime settings report shows effective revision, source, targets, and demo safety', () => {
  const message = formatRuntimeSettings(runtimeSnapshot, 'unified_demo');

  assertTelegramMessage(message, [
    'Unified Demo',
    'Revision: 7',
    '10%',
    'ENV',
    'Live: 🟢 خاموش',
    'Secret'
  ]);
});

test('runtime settings preserve minutes and R-multiple semantics', () => {
  assert.equal(formatRuntimeSettingValue({ unit: 'minutes' }, 360), '6 ساعت');
  assert.equal(formatRuntimeSettingValue({ unit: 'r_multiple' }, 0.05), '0.05R');
});

test('setting intent preview makes risk increase and no-reset behavior explicit', () => {
  const message = formatSettingIntent({
    intentId: '12345678-1234-1234-1234-123456789012',
    expiresAt: '2026-07-21T10:05:00.000Z',
    setting: runtimeSetting,
    currentValue: 0.10,
    proposedValue: 0.11,
    expectedRevision: 7,
    riskIncreasing: true,
    confirmationRequired: true
  });

  assertTelegramMessage(message, ['پیش‌نمایش', '10%', '11%', 'افزایش', 'ریست نمی‌شود']);
});

test('blocked diagnostic translates reasons without claiming reset bypasses the circuit breaker', () => {
  const message = formatWhyBlocked({
    runtime: runtimeSnapshot,
    execution: {
      recentOrders: [
        { status: 'blocked', blockReasons: ['MAX_DAILY_DRAWDOWN_REACHED'] },
        { status: 'blocked', blockReasons: ['MAX_DAILY_DRAWDOWN_REACHED', 'SPREAD_TOO_HIGH'] },
        { status: 'filled', blockReasons: [] }
      ]
    }
  });

  assertTelegramMessage(message, ['چرا معامله', 'سقف افت روزانه پر شده: 2', 'اسپرد بیش از حد مجاز: 1', 'شواهد DD', 'پاک نمی‌کند']);
});

test('blocked diagnostic reports rejected Unified quality and active Demo eligibility', () => {
  const allowRejected: RuntimeSetting = {
    ...runtimeSetting,
    key: 'unifiedCandidateDemoAllowRejectedExploration',
    labelFa: 'اکتشاف مدل ردشده',
    group: 'unified_demo',
    kind: 'boolean',
    unit: 'boolean',
    value: false,
    envValue: false
  };
  const message = formatWhyBlocked({
    runtime: { ...runtimeSnapshot, settings: [allowRejected] },
    system: { tradingMode: 'demo', autoTradeEnabled: true, liveTradingEnabled: false, brokerOrderExecutionEnabled: false, legacyExecutionLocked: true, executionReason: 'NO_CONFIGURED_BROKER_EXECUTION_LANE' },
    risk: { candidateDemoLimits: { maxTradesPerDay: 48, maxOpenPositions: 2, maxConsecutiveLosses: 5, maxDailyDrawdown: .10 } },
    unified: { candidateDemoEnvironmentConfigured: true, candidateDemoQualityQualified: false, candidateShadowBundle: { rejectedExploration: false }, candidateDemoBlockReasons: ['ALL_CANDIDATE_HEADS_MUST_PASS_QUALITY_GATE'] },
    execution: { recentOrders: [] }
  });

  assertTelegramMessage(message, ['کیفیت Unified: 🟠 ردشده', 'مجوز rejected exploration: همیشه غیرفعال', 'همه Head‌های کاندید گیت کیفیت را پاس نکرده‌اند']);
});

test('Demo reset confirmation and status state safety boundaries explicitly', () => {
  const confirmation = formatDemoResetConfirmation({
    system: { tradingMode: 'demo', liveTradingEnabled: false },
    execution: { openPositions: [] }
  }, Date.parse('2026-07-21T10:05:00.000Z'));
  const status = formatDemoResetStatus({ items: [{
    action: 'demo_session_reset',
    status: 'completed',
    requestedAt: '2026-07-21T10:00:00.000Z',
    finishedAt: '2026-07-21T10:01:00.000Z',
    detail: 'DEMO_RESEARCH_SESSION_EPOCH_CREATED',
    result: {
      contractVersion: 'safe-demo-reset-v2',
      effectiveTradesTodayReset: true,
      effectiveTradesTodayBeforeReset: 48,
      effectiveTradesTodayAfterReset: 0,
      effectiveConsecutiveLossesReset: true,
      effectiveConsecutiveLossesBeforeReset: 5,
      effectiveConsecutiveLossesAfterReset: 0,
      rawBrokerHistoryPreserved: true,
      drawdownEvidencePreserved: true,
      dailyDrawdownReset: false,
      totalDrawdownReset: false,
      hardRiskGatesPreserved: true,
      sessionEpoch: { epochId: 'epoch-1', startedAt: '2026-07-21T10:01:00.000Z', persisted: true, chainValid: true }
    }
  }] });

  assertTelegramMessage(confirmation, ['ریست امن جلسه Demo', 'پوزیشن MT5 باز: 0', 'تاریخچه خام معاملات Broker', 'freshness', 'معامله را اجباری نمی‌کند']);
  assertTelegramMessage(status, ['وضعیت ریست امن Demo', '✅ کامل', 'DEMO_RESEARCH_SESSION_EPOCH_CREATED', '48 ← 0', '5 ← 0', 'تاریخچه خام Broker: حفظ شد', 'شواهد DD: حفظ شد', 'گیت‌های سخت حفظ شدند']);
});

test('learning and action reports distinguish offline training from online learning', () => {
  const learning = formatLearningStatus({
    runtime: { ...runtimeSnapshot, settings: [{ ...runtimeSetting, key: 'unifiedMarketTrainingAutoRun', labelFa: 'آموزش خودکار Unified', group: 'learning', kind: 'boolean', unit: 'boolean', value: true, envValue: true, targets: ['workers'] }] },
    actions: { items: [{ action: 'standard_training', status: 'pending' }] },
    agents: { agents: [{ id: 'unified_market_training', label: 'Unified training', status: 'running', phase: 'training', lastHeartbeatAt: '2026-07-21T10:00:00.000Z' }] },
    experience: {
      total: 8,
      trainingReady: 3,
      pending: 2,
      excluded: 3,
      reliability: {
        byStrategy: {
          unified_candidate: {
            closedTrades: 2,
            winRate: .5,
            profitFactor: 1.2,
            totalPnl: 4,
            sampleMaturity: .0196,
            evidenceStatus: 'insufficient'
          }
        }
      }
    }
  });
  const actions = formatTrainingActions({ items: [{ action: 'standard_training', status: 'pending', requestedAt: '2026-07-21T10:00:00.000Z' }] });

  assertTelegramMessage(learning, ['وضعیت واقعی یادگیری', 'Unified training', '3 آماده Replay', 'MT5 Demo Unified: 2 بسته', 'حداقل ۱۰۰ معامله', 'بعد از یک معامله به‌صورت آنلاین تغییر نمی‌کند']);
  assertTelegramMessage(actions, ['کنترل آموزش', 'در صف', 'آفلاین']);
});

test('operational report separates paper readiness from blocked live and exposes missing telemetry', () => {
  const message = formatOperationalReadiness({
    generatedAt: '2026-07-23T12:00:00.000Z',
    system: { liveTradingSupported: false },
    research: {
      candles: 100,
      ticks: 100,
      technicalFeatures: 100,
      datasetManifests: 1,
      brokerMetadataVersions: 2,
      latestCandleAt: '2026-07-23T11:59:00.000Z',
      latestTickAt: '2026-07-23T11:59:30.000Z',
      latestReactionAt: null,
      marketObservationSchemaVersion: 'market-v2',
      unifiedStateVersion: 'state-v5'
    },
    unified: {
      bundleReady: true,
      paperEvaluationEnabled: true,
      paperUsesTrainedHeads: true,
      executionEnabled: false,
      legacyExecutionLocked: true,
      recentDecisions: [{
        symbol: 'EURUSD',
        timestamp: '2026-07-23T11:59:00.000Z',
        decision: 'abstain',
        confidence: 0.54,
        newsQuality: 'complete',
        calendarQuality: 'complete',
        heads: [
          { status: 'predicted', prediction: 1, pUp: 0.7, pFlat: 0.2, pDown: 0.1 },
          { status: 'predicted', prediction: -1, pUp: 0.1, pFlat: 0.2, pDown: 0.7 }
        ]
      }]
    },
    risk: { blockedSignalsLast24h: 3 },
    feedback: { overall: { labeledPredictions: 20, activeHitRate: 0.55 } },
    agents: { summary: { total: 8, online: 7, errors: 1 } }
  });

  assertTelegramMessage(message, [
    'آمادگی عملیاتی',
    'قرارداد داده و lineage',
    'Paper / Shadow',
    'Entropy مشتق',
    'regimeProbabilities ثبت نشده',
    'LIVE READINESS: ❌ NOT READY'
  ]);
});

test('news language training notification reports temporal weak-label metrics honestly', () => {
  const message = formatNotification({
    kind: 'operational_event',
    payload: {
      source: 'news_language_training',
      stage: 'completed',
      occurredAt: '2026-07-27T12:00:00.000Z',
      resultStatus: 'trained',
      samples: 1_200,
      trainSamples: 840,
      validationSamples: 180,
      testSamples: 180,
      modelVersion: 'multilingual_news_understanding-v1',
      metrics: {
        locked_test_weak_label_raw_event_type_macro_f1: 0.71,
        locked_test_weak_label_raw_impact_level_macro_f1: 0.68
      }
    }
  });

  assertTelegramMessage(message, [
    'مدل محلی فهم چندزبانه اخبار',
    'آزمون قفل‌شده: 180',
    'Macro-F1 نوع رویداد: 71.00%',
    'نه دقت جهت بازار یا سوددهی'
  ]);
});

test('formatTradeLearning separates periodic factor scores from shadow exit advice', () => {
  const factor = {
    factor: 'trendSupport',
    samples: 24,
    status: 'preliminary',
    reliability: .55,
    score: .12
  };
  const message = formatTradeLearning({
    learningScorecards: {
      eligibleTrades: 24,
      excludedWithoutSnapshot: 8,
      windows: {
        daily: { eligibleTrades: 3, status: 'insufficient', meanR: .1, winRate: .67, factors: [factor] },
        weekly: { eligibleTrades: 12, status: 'insufficient', meanR: .05, winRate: .58, factors: [factor] },
        monthly: { eligibleTrades: 24, status: 'preliminary', meanR: .08, winRate: .60, factors: [factor] }
      }
    },
    exitLearning: {
      maturedObservations: 120,
      pendingObservations: 30,
      distinctMaturedPositions: 18,
      shadowRecommendations: 20,
      recommendationPrecision: .65,
      meanExitAdvantageR: .22,
      trainingReady: false
    },
    profitProtection: {
      enabled: true,
      policyVersion: 'broker-demo-adaptive-trailing-v1',
      activationR: .75,
      fullActivationR: 1
    }
  });

  assertTelegramMessage(message, [
    'یادگیری از معاملات و مدیریت خروج',
    '۲۴ ساعت',
    '۷ روز',
    '۳۰ روز',
    'هم‌جهتی روند',
    'رابطه آماری‌اند، نه اثبات علت',
    'یادگیری خروج و حفظ سود (Shadow)',
    'هنوز نمونه/تنوع کافی نیست',
    'توصیه ML خروج فعلاً Shadow است',
    'محافظ قطعی Demo'
  ]);
});

test('formatTradeLearning reports outcome attribution, path timing and liquidity provenance without fake zeroes', () => {
  const message = formatTradeLearning({
    tradeCounts: { demo: 2, paper: 0, total: 2 },
    decisionFeedback: { feedbackMatured: 2, directionalHitRate: .5, noTradeMissedMoveRate: 0 },
    replayEvidence: { unifiedCandidateDemoExperiencesReady: 2, directlyChangesCurrentModel: false },
    rawFeatureLearning: {
      expectedFeatureCount: 232,
      status: 'evaluated',
      coverage: {
        inputRecords: 5,
        validExpectedContractRecords: 2,
        excludedRecords: { feature_vector_missing: 3 }
      },
      timeSplit: {
        discoverySamples: 1,
        embargoedOverlappingTrades: 0,
        laterEvaluationSamples: 1,
        laterIndependentDays: 1
      },
      individualFeatures: {
        topFeatures: [{
          feature: 'fast_move_precursor',
          discoveryAssociation: .4,
          laterAssociation: null,
          reliability: .5
        }]
      },
      pairInteractions: {
        topInteractions: [{
          featureA: 'momentum',
          featureB: 'volume',
          laterResidualAssociation: 0,
          laterRelativeMseImprovement: null
        }]
      },
      prequentialFeatureBasket: {
        scoreOutcomeAssociation: .2,
        highMinusLowMeanRobustR: .3,
        laterSamples: 1
      },
      priorCalibrationEvaluation: {
        brierImprovement: .01,
        logLossImprovement: null,
        laterAppliedSamples: 1
      }
    },
    learningScorecards: {
      eligibleTrades: 2,
      excludedWithoutSnapshot: 0,
      windows: {
        daily: { eligibleTrades: 2, status: 'insufficient', meanR: .1, winRate: .5, factors: [] },
        weekly: { eligibleTrades: 2, status: 'insufficient', meanR: .1, winRate: .5, factors: [] },
        monthly: {
          eligibleTrades: 2,
          status: 'insufficient',
          meanR: .1,
          winRate: .5,
          factors: [{
            factor: 'fastMovePrecursorSupport',
            score: .17,
            reliability: .25,
            samples: 2
          }]
        }
      },
      outcomeAttribution: {
        source: 'closed_demo_and_paper_trades_plus_persisted_path_observations',
        samples: 2,
        directionOutcomes: {
          direction_opportunity_confirmed: 1,
          direction_failed: 0,
          direction_inconclusive: 1
        },
        timingOutcomes: {
          entry_timing_efficient: 1,
          entry_timing_adverse: 1,
          entry_timing_mixed: 0
        },
        exitOutcomes: {
          profit_capture_effective: 0,
          exit_giveback_failure: 1,
          no_conclusive_exit_label: 1
        },
        speedClasses: { fast: 1, normal: 0, slow: 0, target_not_reached: 1 },
        adverseBeforeRecovery: 1,
        medianDurationSeconds: 720,
        medianTimeTo05RSeconds: 120,
        meanProfitVelocityRPerMinute: -.017
      },
      recentTradeReviews: [{
        tradeId: 'trade-1',
        symbol: 'XAUUSD',
        direction: 'buy',
        source: 'demo',
        closedAt: '2026-08-06T12:12:00.000Z',
        durationSeconds: 720,
        realizedR: -.2,
        maxFavorableR: 1.2,
        maxAdverseR: -.35,
        givebackR: 1.4,
        timeTo05RSeconds: 120,
        timeUnderWaterSeconds: 60,
        speedClass: 'fast',
        directionOutcome: 'direction_opportunity_confirmed',
        timingOutcome: 'entry_timing_efficient',
        exitOutcome: 'exit_giveback_failure',
        directionOpportunityScore: 1.2,
        entryTimingScore: .85,
        profitVelocityRPerMinute: -.017,
        liquidityContext: {
          sweepSupport: 0,
          sweepRisk: null,
          poolSupport: .31,
          displacementSupport: .42,
          imbalanceSupport: null,
          fastMovePrecursorSupport: .73,
          quality: .8,
          interpretation: 'observable_liquidity_proxy_not_bank_intent'
        },
        topEntryFactors: [
          { factor: 'fastMovePrecursorSupport', value: .73 },
          { factor: 'liquiditySweepRisk', value: -.4 }
        ],
        evidence: {
          factorSnapshot: 'recorded',
          path: 'derived_from_persisted_observations',
          pathObservations: 12
        }
      }, {
        tradeId: 'trade-2',
        symbol: 'GBPUSD',
        direction: 'sell',
        source: 'demo',
        closedAt: null,
        durationSeconds: null,
        realizedR: null,
        maxFavorableR: null,
        maxAdverseR: null,
        givebackR: null,
        timeTo05RSeconds: null,
        timeUnderWaterSeconds: null,
        speedClass: 'unavailable',
        directionOutcome: null,
        timingOutcome: null,
        exitOutcome: null,
        liquidityContext: { sweepSupport: null },
        topEntryFactors: [],
        evidence: { factorSnapshot: 'unavailable', path: 'unavailable', pathObservations: 0 }
      }]
    },
    exitLearning: {
      maturedObservations: 12,
      pendingObservations: 0,
      distinctMaturedPositions: 2,
      shadowRecommendations: 1,
      recommendationPrecision: 1,
      meanExitAdvantageR: .2,
      trainingReady: false
    },
    profitProtection: {
      enabled: true,
      activationR: .5,
      fullActivationR: 1,
      policyVersion: 'broker-demo-adaptive-trailing-v1'
    }
  });

  assertTelegramMessage(message, [
    'تفکیک نتیجه ورود، زمان‌بندی و خروج',
    'شواهد خام ۲۴۲ ویژگی',
    'پوشش معتبر 2/5 | حذف 3',
    'کشف قبلی 1 | حائل 0 | ارزیابی واقعاً بعدی 1',
    'fast_move_precursor',
    'قبل 0.4 → بعد N/A',
    'momentum',
    'volume',
    'بعد 0 | بهبود MSE N/A',
    'فقط association روی دادهٔ قبل/بعد است',
    'میانه رسیدن به 0.5R 2 دقیقه',
    'پیش‌نشانگر حرکت سریع',
    'MFE 1.2R | MAE -0.35R | Giveback 1.4R',
    'تا 0.5R 2 دقیقه',
    'جهت ورود فرصت سود ساخت',
    'زمان ورود مناسب بود',
    'خروج ضعیف؛ سود پس داده شد',
    'Sweep موافق 0',
    'Sweep مخالف N/A',
    'مسیر استخراج‌شده از 12 مشاهده ثبت‌شده',
    'نه اثبات نیت بانک',
    'GBPUSD',
    'MFE N/A | MAE N/A | Giveback N/A'
  ]);
});

test('formatDecisionJournal explains buy, no-trade gates, execution and matured feedback', () => {
  const message = formatDecisionJournal({
    summary: {
      total: 2,
      buy: 1,
      sell: 0,
      noTrade: 1,
      executed: 1,
      closed: 1,
      blocked: 0,
      feedbackMatured: 2,
      directionalHitRate: 1,
      directionalFeedbackSamples: 1,
      noTradeMissedMoveRate: 1
    },
    decisions: [{
      symbol: 'XAUUSD',
      timestamp: '2026-07-28T12:00:00.000Z',
      action: 'buy',
      dominantDirection: 'buy',
      lane: 'candidate_demo',
      confidence: .62,
      edgeR: .18,
      heads: [{ horizonMinutes: 5, pUp: .62, pFlat: .21, pDown: .17 }],
      factorSnapshot: { factors: { trendSupport: .42, momentumSupport: -.08, newsSupport: .31 } },
      gateChecks: [{ code: 'EXPECTED_EDGE_ACCEPTED', passed: true, actual: .18, threshold: .05 }],
      gatePassed: true,
      marketSnapshot: { spreadPoints: 16, costR: .12, grossTargetR: 2 },
      featureSnapshot: { count: 144, hash: 'abcdef1234567890' },
      execution: {
        status: 'closed',
        trade: { tradeId: 'trade-1', result: 'win', pnl: 12.5, rMultiple: .73, exitReason: 'protect_profit_exit' }
      },
      feedback: { directional: { correct: true, rawReturn: .002 } }
    }, {
      symbol: 'EURUSD',
      timestamp: '2026-07-28T12:01:00.000Z',
      action: 'no_trade',
      dominantDirection: 'buy',
      confidence: .31,
      edgeR: -.04,
      heads: [],
      factorSnapshot: { factors: { liquidityCostR: .4 } },
      gateChecks: [{ code: 'DIRECTION_PROBABILITY_ACCEPTED', passed: false, actual: .31, threshold: .58 }],
      marketSnapshot: { spreadPoints: 22, costR: .4, grossTargetR: 2 },
      featureSnapshot: { count: 144, hash: '123456abcdef' },
      execution: { status: 'not_attempted' },
      feedback: { noTrade: { protectedFromNoise: false, actualDirection: 1, rawReturn: .003 } }
    }]
  });

  assertTelegramMessage(message, [
    'دفتر تصمیم‌های مدل',
    'خرید',
    'بدون معامله',
    'روند +0.42',
    'گیت‌های ردشده',
    'نتیجه: برد',
    'فرصت جهت‌دار از دست رفت',
    'Featureها: 144'
  ]);
});
