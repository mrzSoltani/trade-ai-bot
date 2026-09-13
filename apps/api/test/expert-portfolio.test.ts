import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildCoordinatorExpertRouter,
  buildExpertPortfolio,
  marketSessionAt,
  selectExpertRouterView
} from '../src/models/expert-portfolio';

type RowOptions = {
  algorithm: string;
  timestamp: string;
  contract?: string;
  correct?: boolean;
  directionalReturn?: number;
};

const prediction = (options: RowOptions) => {
  const forecastAt = new Date(options.timestamp);
  const maturedAt = new Date(forecastAt.getTime() + 5 * 60_000);
  const contract = options.contract ?? 'shared-first-passage-v1';
  const actual = new Date(options.timestamp).getUTCDate() % 2 === 0 ? 1 : -1;
  const predicted = options.correct === false ? -actual : actual;
  const probabilityUp = predicted === 1 ? .82 : .08;
  const probabilityDown = predicted === -1 ? .82 : .08;
  return {
    modelVersion: `${options.algorithm}-artifact`,
    modelType: 'unified_market_5m',
    symbol: 'XAUUSD',
    timeframe: 'M1',
    horizon: '5m',
    timestamp: options.timestamp,
    prediction: predicted,
    probabilityUp,
    probabilityDown,
    probabilityNoTrade: .10,
    metadata: {
      algorithm: options.algorithm,
      feedbackEligible: true,
      labelContractVersion: contract,
      stateVersion: 'shared-state-v1',
      featureSetVersion: 'features-v1',
      fillPolicy: 'next_m1_open_after_decision_v1',
      costModelVersion: 'cost-v1'
    },
    realizedOutcome: {
      status: 'labeled',
      maturedAt: maturedAt.toISOString(),
      feedbackContractVersion: contract,
      labelContractVersion: contract,
      actualDirection: actual,
      predictedDirection: predicted,
      directionalReturn: options.directionalReturn ?? .001
    }
  };
};

const series = (
  algorithm: string,
  startDay: number,
  contract = 'shared-first-passage-v1',
  count = 60
) => Array.from({ length: count }, (_, index) => prediction({
  algorithm,
  timestamp: new Date(Date.UTC(
    2026,
    7,
    startDay + Math.floor(index / 6),
    13,
    (index % 6) * 5
  )).toISOString(),
  contract,
  correct: index % 5 !== 0,
  directionalReturn: index % 5 !== 0 ? .001 : -.0004
}));

const routing = (portfolio: Record<string, any>) => portfolio.routing as Record<string, any>;

test('market session cohorts use the shared UTC boundary contract', () => {
  assert.equal(marketSessionAt(new Date('2026-08-08T06:59:00Z')), 'asia');
  assert.equal(marketSessionAt(new Date('2026-08-08T07:00:00Z')), 'london');
  assert.equal(marketSessionAt(new Date('2026-08-08T12:00:00Z')), 'london_new_york_overlap');
  assert.equal(marketSessionAt(new Date('2026-08-08T16:00:00Z')), 'new_york');
  assert.equal(marketSessionAt(new Date('2026-08-08T21:00:00Z')), 'off_session');
});

test('cold start and a single lucky observation remain zero weight', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: [prediction({
      algorithm: 'lightgbm',
      timestamp: '2026-08-08T13:00:00Z'
    })]
  }) as Record<string, any>;
  const scope = routing(portfolio).scopes[0];
  assert.equal(scope.status, 'insufficient_competition');
  assert.equal(scope.weights[0].weight, 0);
  assert.equal(scope.weights[0].score, null);
  assert.ok(scope.weights[0].reasons.includes('MATURE_PREQUENTIAL_PREDICTIONS_BELOW_MINIMUM'));
});

test('real multi-day evidence receives only a small bounded Demo cold-start advisory weight', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: series('tabm', 6, 'shared-first-passage-v1', 12),
    runtime: {
      configuredMode: 'demo',
      liveTradingEnabled: false,
      coordinatorExecutionConfigured: true
    }
  }) as Record<string, any>;
  const scope = routing(portfolio).scopes[0];
  assert.equal(scope.status, 'bounded_demo_cold_start');
  assert.equal(scope.weights[0].weight, 0);
  assert.ok(scope.weights[0].demoAdvisoryWeight > 0);
  assert.ok(scope.weights[0].demoAdvisoryWeight <= .03);
  assert.ok(scope.demoAdvisory.totalExternalWeight <= .10);
  assert.equal(scope.demoAdvisory.executionAuthority, false);
});

test('missing explicit maturity or outcome contract is excluded fail-closed', () => {
  const missingMaturity = prediction({
    algorithm: 'tabm', timestamp: '2026-08-08T13:00:00Z'
  });
  delete missingMaturity.realizedOutcome.maturedAt;
  const missingContract = prediction({
    algorithm: 'causal_tcn', timestamp: '2026-08-08T13:05:00Z'
  });
  delete missingContract.realizedOutcome.feedbackContractVersion;
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: [missingMaturity, missingContract]
  }) as Record<string, any>;
  assert.deepEqual(portfolio.routing.scopes, []);
  assert.equal(portfolio.routing.history.availability, 'unavailable');
});

test('a newer incompatible expert lineage cold-starts instead of inheriting old weight', () => {
  const old = series('tabm', 1);
  const latest = prediction({
    algorithm: 'tabm', timestamp: '2026-08-12T13:00:00Z'
  });
  latest.metadata.featureSetVersion = 'features-v2';
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [...old, latest]
  }) as Record<string, any>;
  const scope = routing(portfolio).scopes.find((item: any) =>
    item.weights.some((weight: any) => weight.expertId === 'tabm')
  );
  const tabm = scope.weights.find((weight: any) => weight.expertId === 'tabm');
  assert.equal(tabm.evidence.maturePredictions, 1);
  assert.equal(tabm.weight, 0);
  assert.ok(tabm.expertLineageKey.includes('features-v2'));
});

test('causal SSM remains an independent expert from TCN', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: [
      ...series('causal_ssm', 1),
      ...series('causal_tcn', 1)
    ]
  }) as Record<string, any>;
  const identifiers = portfolio.capabilities.map((item: Record<string, unknown>) => item.id);
  assert.ok(identifiers.includes('causal_ssm'));
  assert.ok(identifiers.includes('causal_tcn'));
  const scope = routing(portfolio).scopes.find((item: Record<string, any>) =>
    item.weights.some((weight: Record<string, unknown>) => weight.expertId === 'causal_ssm')
  );
  assert.ok(scope);
  assert.ok(scope.weights.some((weight: Record<string, unknown>) => weight.expertId === 'causal_tcn'));
});

test('Diffusion and terminal Offline-CQL share only an exact feedback scope', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [
      ...series('diffusion_scenarios', 1, 'close_to_close_m1_5m_net_cost_v1'),
      ...series('discrete-cql-terminal-v1', 1, 'close_to_close_m1_5m_net_cost_v1')
    ]
  }) as Record<string, any>;
  const scope = (routing(portfolio).scopes as Record<string, any>[])
    .find((item) => item.status === 'weighted_shadow');
  assert.ok(scope);
  assert.deepEqual(
    scope.weights.map((item: any) => item.expertId).sort(),
    ['diffusion_scenarios', 'offline_cql']
  );
  assert.ok(scope.weights.every((item: any) => item.weight > 0));
  assert.equal(
    portfolio.capabilities.filter((item: any) => item.id === 'diffusion_scenarios').length,
    1
  );
  assert.equal(
    portfolio.capabilities.filter((item: any) => item.id === 'cql_iql_offline_rl').length,
    1
  );
});

test('cross-asset GNN and candlestick vision remain independent Shadow experts', () => {
  const contract = 'close_to_close_m1_5m_net_cost_v1';
  const specialistSnapshot = {
    schemaVersion: 'specialist-shadow-snapshot-v1',
    generatedAt: '2026-08-12T13:55:00Z',
    executionAllowed: false,
    outputs: [
      {
        algorithm: 'cross_asset_gnn',
        status: 'blocked',
        symbol: 'XAUUSD',
        timestamp: '2026-08-12T13:54:00Z',
        readiness: { blockers: ['GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN'] },
        trainingEvidence: {
          samples: 6200,
          sourceWindowCount: 4,
          validationNetReturnDifference: 0.0001,
          lockedOosNetReturnDifference: -0.0002,
          pairedBlockBootstrap90CiLower: -0.0004,
          lockedOosCandidateActivePredictions: 300,
          lockedOosCandidateDirectionalHitRate: 0.49,
          incrementalValueProven: false
        }
      },
      {
        algorithm: 'candlestick_vision',
        status: 'predicted',
        symbol: 'XAUUSD',
        timestamp: '2026-08-12T13:54:00Z',
        readiness: { blockers: [] },
        trainingEvidence: {
          samples: 3100,
          sourceWindowCount: 4,
          validationNetReturnDifference: 0.0002,
          lockedOosNetReturnDifference: 0.0003,
          pairedBlockBootstrap90CiLower: 0.0001,
          lockedOosCandidateActivePredictions: 220,
          lockedOosCandidateDirectionalHitRate: 0.56,
          incrementalValueProven: true
        }
      }
    ]
  };
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    specialistSnapshot,
    predictions: [
      ...series('cross_asset_gnn', 1, contract),
      ...series('candlestick_vision', 1, contract)
    ]
  }) as Record<string, any>;
  const scope = (routing(portfolio).scopes as Record<string, any>[])
    .find((item) => item.status === 'weighted_shadow');
  assert.ok(scope);
  assert.deepEqual(
    scope.weights.map((item: any) => item.expertId).sort(),
    ['candlestick_vision', 'cross_asset_gnn']
  );
  assert.ok(scope.weights.every((item: any) => item.weight > 0));

  const graph = portfolio.capabilities.find((item: any) => item.id === 'cross_asset_gnn');
  const vision = portfolio.capabilities.find(
    (item: any) => item.id === 'candlestick_vision_transformer'
  );
  assert.equal(graph.status, 'research');
  assert.equal(vision.status, 'research');
  assert.equal(graph.executionAllowed, false);
  assert.equal(vision.executionAllowed, false);
  assert.notEqual(graph.evidence.maturePredictions, 0);
  assert.notEqual(vision.evidence.maturePredictions, 0);
  assert.equal(graph.researchEvidence.rows[0].incrementalValueProven, false);
  assert.equal(graph.researchEvidence.rows[0].lockedOosNetReturnDifference, -0.0002);
  assert.deepEqual(graph.researchEvidence.rows[0].blockers, [
    'GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN'
  ]);
  assert.equal(vision.researchEvidence.rows[0].incrementalValueProven, true);
  assert.equal(vision.researchEvidence.executionAllowed, false);
});

test('Foundation rolling-origin evidence is visible but cannot become Router promotion evidence', () => {
  const foundationHistoricalSnapshot = {
    schemaVersion: 'foundation-rolling-origin-evaluation-v1',
    generatedAt: '2026-08-09T12:00:00.000Z',
    updatedAt: '2026-08-09T12:10:00.000Z',
    status: 'partial',
    researchOnly: true,
    shadowOnly: true,
    executionAllowed: false,
    promotionEvidence: false,
    providers: [{
      providerKey: 'chronos_primary',
      provider: 'chronos',
      modelId: 'amazon/chronos-bolt-tiny',
      modelVersion: 'chronos-local-v1',
      modelFamily: 'chronos_bolt',
      status: 'evaluated',
      detail: 'ROLLING_ORIGIN_EVALUATION_COMPLETED',
      metrics: {
        samples: 40,
        activePredictions: 24,
        independentDays: 10,
        periodStart: '2026-05-01T00:00:00.000Z',
        periodEnd: '2026-08-08T20:00:00.000Z',
        activeHitRate: .58,
        netDirectionalReturnAfterCost: .006,
        averageDirectionalReturnAfterCost: .00025,
        brierScore: .18,
        medianForecastMae: .0007,
        zeroReturnBaselineMae: .0009,
        maeImprovementVsZeroReturn: .0002,
        intervalCoverage: .85,
        bySymbol: { XAUUSD: { samples: 8 } }
      }
    }],
    points: []
  };
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-09T12:15:00.000Z'),
    foundationHistoricalSnapshot
  }) as Record<string, any>;
  const chronos = portfolio.capabilities.find(
    (item: Record<string, unknown>) => item.id === 'chronos_foundation'
  );
  assert.equal(chronos.status, 'research');
  assert.equal(chronos.currentWeight, 0);
  assert.equal(chronos.executionAllowed, false);
  assert.equal(chronos.dataReadiness.observations, 0);
  assert.equal(
    chronos.dataReadiness.reason,
    'HISTORICAL_DIAGNOSTIC_PRESENT_BUT_LIVE_PREQUENTIAL_EVIDENCE_MISSING'
  );
  assert.equal(chronos.historicalEvaluation.metrics.samples, 40);
  assert.equal(chronos.historicalEvaluation.promotionEvidence, false);
  assert.equal(portfolio.routing.scopes.length, 0);

  foundationHistoricalSnapshot.providers[0].status = 'skipped';
  foundationHistoricalSnapshot.providers[0].detail = 'NO_NEW_UNEVALUATED_ROLLING_ORIGINS';
  const unchanged = buildExpertPortfolio({
    now: new Date('2026-08-10T12:15:00.000Z'),
    foundationHistoricalSnapshot
  }) as Record<string, any>;
  const unchangedChronos = unchanged.capabilities.find(
    (item: Record<string, unknown>) => item.id === 'chronos_foundation'
  );
  assert.equal(unchangedChronos.status, 'research');
  assert.equal(unchangedChronos.historicalEvaluation.metrics.samples, 40);
});

test('diffusion snapshot exposes real scenario OOS metrics without fabricating paired returns', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    specialistSnapshot: {
      schemaVersion: 'specialist-shadow-snapshot-v1',
      generatedAt: '2026-08-12T13:55:00Z',
      executionAllowed: false,
      outputs: [{
        algorithm: 'diffusion_scenarios',
        status: 'blocked',
        symbol: 'EURUSD',
        timestamp: '2026-08-12T13:54:00Z',
        readiness: { blockers: ['LATEST_CLOSED_M1_SEQUENCE_STALE'] },
        trainingEvidence: {
          samples: 4200,
          historicalReplayWindows: 4,
          lockedOosSamples: 128,
          incrementalValueProven: true,
          metrics: {
            lockedOosMedianPathMae: 0.0004,
            bootstrapMedianPathMae: 0.0006,
            incrementalMedianMaeVsBootstrap: 0.0002,
            lockedOosCrps: 0.0003,
            bootstrapCrps: 0.0005,
            incrementalCrpsVsBootstrap: 0.0002,
            lockedOos80IntervalCoverage: 0.81,
            lockedOosDirectionalHitRate: 0.55
          }
        }
      }]
    }
  }) as Record<string, any>;
  const diffusion = portfolio.capabilities.find(
    (item: any) => item.id === 'diffusion_scenarios'
  );
  const evidence = diffusion.researchEvidence.rows[0];
  assert.equal(evidence.sourceWindowCount, 4);
  assert.equal(evidence.lockedOosSamples, 128);
  assert.equal(evidence.lockedOos80IntervalCoverage, 0.81);
  assert.equal(evidence.lockedOosCandidateDirectionalHitRate, 0.55);
  assert.equal(evidence.lockedOosNetReturnDifference, null);
  assert.equal(evidence.incrementalValueProven, true);
});

test('stale evidence is retained for diagnosis but cannot receive router weight', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: [
      ...series('lightgbm', -23),
      ...series('tabm', -23)
    ]
  }) as Record<string, any>;
  const scopes = routing(portfolio).scopes as Record<string, any>[];
  assert.ok(scopes.length > 0);
  for (const scope of scopes) {
    for (const candidate of scope.weights) {
      assert.equal(candidate.weight, 0);
      assert.ok(candidate.reasons.includes('PREQUENTIAL_EVIDENCE_STALE'));
    }
  }
});

test('incompatible outcome contracts never compete in one MoE scope', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: [
      ...series('lightgbm', 1, 'contract-a'),
      ...series('tabm', 1, 'contract-b')
    ]
  }) as Record<string, any>;
  const scopes = routing(portfolio).scopes as Record<string, any>[];
  assert.equal(new Set(scopes.map((scope) => scope.outcomeContract)).size, 2);
  assert.ok(scopes.every((scope) => scope.status === 'insufficient_competition'));
  assert.ok(scopes.every((scope) => scope.weights.every((item: any) => item.weight === 0)));
});

test('router scopes never pool evidence from different symbols', () => {
  const xau = [
    ...series('lightgbm', 1),
    ...series('tabm', 1)
  ];
  const eur = xau.map((row) => ({ ...row, symbol: 'EURUSD' }));
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [...xau, ...eur]
  }) as Record<string, any>;
  const scopes = (routing(portfolio).scopes as Record<string, any>[])
    .filter((scope) => scope.status === 'weighted_shadow');
  assert.deepEqual(
    [...new Set(scopes.map((scope) => scope.symbol))].sort(),
    ['EURUSD', 'XAUUSD']
  );
  assert.ok(scopes.every((scope) => scope.sampleCount === 60));
  assert.ok(scopes.every((scope) => scope.scopeKey.includes(scope.symbol)));
});

test('eligible compatible experts receive bounded weights that sum to one', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [
      ...series('lightgbm', 1),
      ...series('tabm', 1)
    ],
    runtime: {
      configuredMode: 'demo',
      liveTradingEnabled: false,
      coordinatorExecutionConfigured: true,
      currentBundleStatusObserved: true,
      currentApprovedBundleAvailable: true,
      currentExecutionEligible: true,
      currentInferenceMode: 'approved_shadow',
      currentBundleBlockReasons: []
    }
  }) as Record<string, any>;
  const scope = (routing(portfolio).scopes as Record<string, any>[])
    .find((item) => item.status === 'weighted_shadow');
  assert.ok(scope);
  const weights = scope.weights.map((item: any) => item.weight);
  assert.ok(Math.abs(weights.reduce((sum: number, value: number) => sum + value, 0) - 1) < 1e-12);
  assert.ok(weights.every((value: number) => value >= .05 && value <= .60));
  assert.ok(scope.weights.every((item: any) => item.evidence.windows.month.maturePredictions > 0));
  const lightgbm = portfolio.capabilities.find((item: any) => item.id === 'lightgbm_coordinator');
  assert.equal(lightgbm.executionAllowed, true);
  assert.ok(lightgbm.currentWeight > 0);
});

test('conformal metrics are null until mature calibration and evaluation exist', () => {
  const insufficient = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    predictions: series('tabm', 1, 'shared-first-passage-v1', 10)
  }) as Record<string, any>;
  const missing = insufficient.conformal.summaries[0];
  assert.equal(missing.status, 'insufficient_evidence');
  assert.equal(missing.empiricalCoverage, null);
  assert.equal(missing.meanSetSize, null);

  const available = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: series('tabm', 1)
  }) as Record<string, any>;
  const summary = available.conformal.summaries[0];
  assert.equal(summary.status, 'available');
  assert.equal(summary.evaluationSamples, 30);
  assert.ok(summary.empiricalCoverage >= 0 && summary.empiricalCoverage <= 1);
  assert.ok(summary.meanSetSize >= 0 && summary.meanSetSize <= 3);
  assert.ok(summary.abstainRate >= 0 && summary.abstainRate <= 1);
});

test('conformal calibration never pools incompatible outcome contracts', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [
      ...series('tabm', 1, 'contract-a', 30),
      ...series('tabm', 1, 'contract-b', 30)
    ]
  }) as Record<string, any>;
  assert.equal(portfolio.conformal.summaries.length, 2);
  assert.deepEqual(
    portfolio.conformal.summaries.map((item: any) => item.outcomeContract).sort(),
    [
      'contract-a:contract-a:next_m1_open_after_decision_v1:cost-v1',
      'contract-b:contract-b:next_m1_open_after_decision_v1:cost-v1'
    ]
  );
  assert.ok(portfolio.conformal.summaries.every((item: any) =>
    item.status === 'insufficient_evidence'
    && item.empiricalCoverage === null
    && item.meanSetSize === null
    && item.abstainRate === null
  ));
});

test('Kronos and Chronos are independent experts and only mature feedback can weight them', () => {
  const immatureKronos = series('kronos_financial_kline', 1).map((row) => ({
    ...row,
    realizedOutcome: { status: 'pending' }
  }));
  const ineligibleKronos = series('kronos_financial_kline', 1).map((row) => ({
    ...row,
    metadata: { ...row.metadata, feedbackEligible: false }
  }));
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [
      ...series('amazon_chronos_bolt', 1),
      ...series('kronos_financial_kline', 1),
      ...immatureKronos,
      ...ineligibleKronos
    ]
  }) as Record<string, any>;
  const scope = (routing(portfolio).scopes as Record<string, any>[])
    .find((item) => item.status === 'weighted_shadow');
  assert.ok(scope);
  assert.deepEqual(
    scope.weights.map((item: any) => item.expertId).sort(),
    ['chronos_foundation', 'kronos_financial_foundation']
  );
  assert.ok(scope.weights.every((item: any) => item.evidence.maturePredictions === 60));
  assert.ok(scope.weights.every((item: any) => item.weight > 0));

  const kronosCapabilities = portfolio.capabilities.filter(
    (item: any) => item.id === 'kronos_financial_foundation'
  );
  assert.equal(kronosCapabilities.length, 1);
  assert.equal(kronosCapabilities[0].status, 'research');
  assert.equal(kronosCapabilities[0].executionAllowed, false);
});

test('router history is causally reconstructed from matured evidence', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [...series('lightgbm', 1), ...series('tabm', 1)]
  }) as Record<string, any>;
  assert.equal(portfolio.routing.history.availability, 'available');
  assert.ok(portfolio.routing.history.points.length > 0);
  assert.ok(portfolio.routing.history.points.every((point: any) =>
    new Date(point.lastEvidenceAt).getTime() <= new Date(point.asOf).getTime()
  ));
  const filtered = selectExpertRouterView(portfolio, {
    task: 'directional_entry',
    symbol: 'XAUUSD',
    horizon: '5m',
    regime: 'london_new_york_overlap'
  }) as Record<string, any>;
  assert.ok(filtered.scopes.length > 0);
  assert.ok(filtered.scopes.every((scope: any) =>
    scope.symbol === 'XAUUSD'
      && scope.horizon === '5m'
      && scope.regime === 'london_new_york_overlap'
  ));
  assert.ok(filtered.chart.points.every((point: any) =>
    point.symbol === 'XAUUSD' && point.horizon === '5m'
  ));
});

test('coordinator projection preserves exact scopes and gates without analytical history', () => {
  const input = {
    now: new Date('2026-08-12T14:00:00Z'),
    predictions: [...series('lightgbm', 1), ...series('tabm', 1)],
    runtime: {
      configuredMode: 'demo',
      liveTradingEnabled: false,
      coordinatorExecutionConfigured: true
    }
  };
  const full = buildExpertPortfolio(input) as Record<string, any>;
  const coordinator = buildCoordinatorExpertRouter(input) as Record<string, any>;

  assert.deepEqual(coordinator.routing.scopes, full.routing.scopes);
  assert.equal(coordinator.routing.history.availability, 'not_in_execution_projection');
  assert.deepEqual(coordinator.routing.history.points, []);
  assert.equal(coordinator.conformal, undefined);
  assert.equal(coordinator.capabilities, undefined);
  assert.equal(coordinator.executionAuthority, 'existing_unified_coordinator_only');
});

test('requested future algorithms are visible but never receive fabricated metrics', () => {
  const portfolio = buildExpertPortfolio({ now: new Date('2026-08-08T14:00:00Z') }) as Record<string, any>;
  const ids = new Set(portfolio.capabilities.map((item: any) => item.id));
  for (const id of [
    'kronos_financial_foundation', 'moirai_moe_foundation', 'mamba_ssm',
    'tlob_lit', 'diffusion_scenarios', 'cql_iql_offline_rl', 'grpo',
    'cross_asset_gnn', 'adaptive_expert_router', 'adaptive_conformal',
    'ppo_rl', 'multimodal_price_news_macro', 'candlestick_vision_transformer'
  ]) assert.ok(ids.has(id), id);
  const blocked = portfolio.capabilities.find((item: any) => item.id === 'tlob_lit');
  assert.equal(blocked.status, 'blocked_by_data');
  assert.equal(blocked.executionAllowed, false);
  assert.equal(blocked.evidence.activeHitRate, null);
  assert.equal(blocked.evidence.netDirectionalReturn, null);
});

test('capability state separates queued training, missing dependency and evidence authority', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z')
  }) as Record<string, any>;
  const byId = new Map(portfolio.capabilities.map((item: any) => [item.id, item]));
  for (const id of [
    'tabm',
    'causal_tcn',
    'causal_ssm',
    'patchtst',
    'diffusion_scenarios',
    'cross_asset_gnn',
    'candlestick_vision_transformer',
    'cql_iql_offline_rl'
  ]) {
    const capability = byId.get(id);
    assert.equal(capability.status, 'research');
    assert.equal(capability.operationalState, 'queued_training');
    assert.equal(capability.authorityState, 'shadow_only');
    assert.equal(capability.evidenceState, 'none');
    assert.equal(capability.dataReadiness.status, 'training_data_available');
  }
  const timesfm = byId.get('timesfm_foundation');
  assert.equal(timesfm.status, 'blocked_by_dependency');
  assert.equal(timesfm.operationalState, 'blocked_dependency');
  assert.equal(timesfm.dataReadiness.status, 'observed');
  const mamba = byId.get('mamba_ssm');
  assert.equal(mamba.operationalState, 'blocked_dependency');
  assert.equal(mamba.authorityState, 'none');
  assert.equal(mamba.evidenceState, 'none');
});

test('integrated specialist without a usable artifact never masquerades as active waiting feedback', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    specialistSnapshot: {
      schemaVersion: 'specialist-shadow-snapshot-v1',
      generatedAt: '2026-08-08T13:59:00Z',
      outputs: [{
        algorithm: 'candlestick_vision',
        symbol: 'XAUUSD',
        timestamp: '2026-08-08T13:58:00Z',
        status: 'blocked',
        readiness: { blockers: ['VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN'] },
        modelType: 'candlestick_tiny_vit_5m',
        architecture: 'causal_trainable_tiny_vit_raw_ohlcv_residual_v2',
        trainingEvidence: {
          samples: 900,
          incrementalValueProven: false,
          trainablePatchProjection: true,
          trainableSelfAttention: true,
          lockedOosCandidateProfitFactor: .82,
          lockedOosStressNetReturnDifference: -.001
        },
        interpretability: {
          contractVersion: 'candlestick-vision-explanation-v1',
          causalExplanationOnly: true,
          promotionAuthority: false,
          namedPatterns: { hammer: 1 },
          timeBlockImportance: [.05, .05, .1, .1, .15, .15, .2, .2],
          mostAttendedTimeBlock: 7
        }
      }]
    }
  }) as Record<string, any>;
  const capability = portfolio.capabilities.find(
    (item: any) => item.id === 'candlestick_vision_transformer'
  );
  assert.equal(capability.status, 'research');
  assert.equal(capability.operationalState, 'quality_rejected');
  assert.notEqual(capability.operationalState, 'waiting_feedback');
  assert.equal(capability.artifactsObserved, 0);
  assert.equal(capability.evidence.maturePredictions, 0);
  assert.equal(capability.researchEvidence.rows[0].modelType, 'candlestick_tiny_vit_5m');
  assert.equal(capability.researchEvidence.rows[0].trainableSelfAttention, true);
  assert.equal(capability.researchEvidence.rows[0].interpretability.namedPatterns.hammer, 1);
  assert.equal(capability.researchEvidence.rows[0].interpretability.promotionAuthority, false);
});

test('a rejected challenger artifact is quality-rejected instead of collecting feedback', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    artifacts: [{
      modelVersion: 'tabm-rejected-v1',
      algorithm: 'tabm',
      status: 'rejected'
    }]
  }) as Record<string, any>;
  const capability = portfolio.capabilities.find((item: any) => item.id === 'tabm');
  assert.equal(capability.artifactsObserved, 1);
  assert.equal(capability.evidence.maturePredictions, 0);
  assert.equal(capability.operationalState, 'quality_rejected');
  assert.notEqual(capability.operationalState, 'collecting_feedback');
});

test('coordinator execution requires an observed coherent approved bundle, not old evidence', () => {
  const now = new Date('2026-08-08T14:00:00Z');
  const predictions = [prediction({
    algorithm: 'lightgbm',
    timestamp: '2026-08-08T13:00:00Z'
  })];
  const runtime = {
    configuredMode: 'demo',
    liveTradingEnabled: false,
    coordinatorExecutionConfigured: true
  };
  const unavailable = buildExpertPortfolio({ now, predictions, runtime }) as Record<string, any>;
  const unavailableCoordinator = unavailable.capabilities.find(
    (item: any) => item.id === 'lightgbm_coordinator'
  );
  assert.equal(unavailableCoordinator.executionAllowed, false);
  assert.equal(unavailableCoordinator.operationalState, 'status_unavailable');
  assert.equal(unavailable.runtime.currentApprovedBundleAvailable, null);

  const unapproved = buildExpertPortfolio({
    now,
    predictions,
    runtime: {
      ...runtime,
      currentBundleStatusObserved: true,
      currentApprovedBundleAvailable: false,
      currentExecutionEligible: false,
      currentInferenceMode: 'candidate_shadow',
      currentBundleBlockReasons: ['NO_COMPLETE_COHERENT_APPROVED_BUNDLE']
    }
  }) as Record<string, any>;
  const unapprovedCoordinator = unapproved.capabilities.find(
    (item: any) => item.id === 'lightgbm_coordinator'
  );
  assert.equal(unapprovedCoordinator.status, 'research');
  assert.equal(unapprovedCoordinator.operationalState, 'no_approved_bundle');
  assert.equal(unapprovedCoordinator.executionAllowed, false);
  assert.deepEqual(unapproved.runtime.currentBundleBlockReasons, [
    'NO_COMPLETE_COHERENT_APPROVED_BUNDLE'
  ]);

  const approved = buildExpertPortfolio({
    now,
    predictions,
    runtime: {
      ...runtime,
      currentBundleStatusObserved: true,
      currentApprovedBundleAvailable: true,
      currentExecutionEligible: true,
      currentInferenceMode: 'approved_shadow',
      currentBundleBlockReasons: []
    }
  }) as Record<string, any>;
  const approvedCoordinator = approved.capabilities.find(
    (item: any) => item.id === 'lightgbm_coordinator'
  );
  assert.equal(approvedCoordinator.status, 'ready');
  assert.equal(approvedCoordinator.operationalState, 'execution_active');
  assert.equal(approvedCoordinator.executionAllowed, true);
});

test('specialist contract failure is a technical error, not queued training or quality rejection', () => {
  const portfolio = buildExpertPortfolio({
    now: new Date('2026-08-08T14:00:00Z'),
    specialistSnapshot: {
      schemaVersion: 'specialist-shadow-snapshot-v1',
      generatedAt: '2026-08-08T13:59:00Z',
      outputs: [{
        algorithm: 'candlestick_vision',
        symbol: 'EURUSD',
        timestamp: '2026-08-08T13:58:00Z',
        status: 'failed',
        readiness: { blockers: ['VISION_SHARP_CONTEXT_ROW_INVALID'] },
        trainingEvidence: { samples: 100 }
      }]
    }
  }) as Record<string, any>;
  const vision = portfolio.capabilities.find(
    (item: any) => item.id === 'candlestick_vision_transformer'
  );
  assert.equal(vision.status, 'research');
  assert.equal(vision.operationalState, 'technical_error');
  assert.equal(vision.statusReason, 'INTEGRATED_RESEARCH_TECHNICAL_ERROR_OBSERVED');
});
