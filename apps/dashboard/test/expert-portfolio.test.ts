import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ExpertPortfolioCharts } from '../components/expert-portfolio-charts';
import type { ExpertPortfolio } from '../lib/api';
import {
  expertConformalRows,
  expertDisplayWeight,
  expertPortfolioWatermark,
  expertReasonLabel,
  expertRoutingHistorySeries,
  expertRoutingRows,
  expertStatusCounts,
  parseExpertPortfolio
} from '../lib/expert-portfolio';

const portfolio = (): ExpertPortfolio => ({
  contractVersion: 'algorithm-expert-portfolio-v1',
  generatedAt: '2026-08-08T18:00:00.000Z',
  shadowOnly: true,
  autoPromotionAllowed: false,
  executionAuthority: 'existing_unified_coordinator_only',
  runtime: {
    configuredMode: 'demo',
    liveTradingEnabled: false,
    coordinatorExecutionConfigured: true,
    note: 'configuration_is_not_broker_order_authorization'
  },
  capabilities: [
    {
      id: 'chronos_foundation',
      displayName: 'Chronos / Chronos-Bolt',
      family: 'time_series_foundation_model',
      role: 'probabilistic_forecast_shadow_expert',
      status: 'research',
      statusReason: 'SHADOW_EXPERT_PRESENT_EXECUTION_AUTHORITY_DISABLED',
      dataReadiness: { status: 'observed', reason: 'MATURE_PREQUENTIAL_PREDICTIONS_PRESENT', observations: 64 },
      dependencyReadiness: { status: 'observed_runtime_evidence', reason: 'ARTIFACT_OR_PREDICTION_PROVES_PROVIDER_PATH_WAS_AVAILABLE' },
      executionAllowed: false,
      executionScope: 'shadow_feedback_only',
      currentWeight: 0.31,
      currentWeightBasis: 'bounded_shadow_router_not_execution_authority',
      evidence: {
        maturePredictions: 64,
        activePredictions: 31,
        independentDecisions: 52,
        independentDays: 4,
        activeHitRate: 0.58,
        netDirectionalReturn: 0.04,
        averageDirectionalReturn: 0.001,
        brierScore: 0.2,
        lastEvidenceAt: '2026-08-08T17:50:00.000Z',
        windows: {
          day: {
            eligible: true,
            score: 0.5,
            maturePredictions: 48,
            activePredictions: 24,
            independentDecisions: 40,
            independentDays: 1,
            activeHitRate: 0.58,
            netDirectionalReturn: 0.03,
            averageDirectionalReturn: 0.001,
            brierScore: 0.2,
            lastEvidenceAt: '2026-08-08T17:50:00.000Z',
            reasons: []
          }
        }
      },
      artifactsObserved: 1
    },
    {
      id: 'kronos_financial_foundation',
      displayName: 'Kronos Financial Foundation Model',
      family: 'financial_time_series_foundation_model',
      role: 'ohlcv_forecast_research_candidate',
      status: 'blocked_by_dependency',
      statusReason: 'OFFICIAL_KRONOS_CODE_AND_CHECKPOINT_NOT_INTEGRATED_OR_BENCHMARKED',
      dataReadiness: { status: 'missing', reason: 'NO_RUNTIME_EVIDENCE_AVAILABLE', observations: 0 },
      dependencyReadiness: { status: 'missing', reason: 'PROVIDER_RUNTIME_NOT_INSTALLED' },
      executionAllowed: false,
      executionScope: 'not_available',
      currentWeight: 0,
      currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO',
      evidence: {
        maturePredictions: 0,
        activePredictions: 0,
        independentDecisions: 0,
        independentDays: 0,
        activeHitRate: null,
        netDirectionalReturn: null,
        averageDirectionalReturn: null,
        brierScore: null,
        lastEvidenceAt: null,
        windows: null
      },
      artifactsObserved: 0
    }
  ],
  routing: {
    contractVersion: 'bounded-shadow-algorithm-moe-v1',
    shadowOnly: true,
    executionAllowed: false,
    policy: {},
    scopes: [
      {
        scopeKey: 'directional_entry|XAUUSD|M5|london|contract-v1',
        task: 'directional_entry',
        symbol: 'XAUUSD',
        horizon: 'M5',
        regime: 'london',
        outcomeContract: 'contract-v1',
        status: 'weighted_shadow',
        statusReason: 'AT_LEAST_TWO_EXPERTS_PASSED_MATURE_PREQUENTIAL_GATE',
        sampleCount: 64,
        lastEvidenceAt: '2026-08-08T17:50:00.000Z',
        weights: [{ expertId: 'chronos_foundation', weight: 0.31, eligible: true, score: 0.5, reasons: [] }]
      },
      {
        scopeKey: 'directional_entry|BTCUSD|M15|new_york|contract-v1',
        task: 'directional_entry',
        symbol: 'BTCUSD',
        horizon: 'M15',
        regime: 'new_york',
        outcomeContract: 'contract-v1',
        status: 'insufficient_competition',
        statusReason: 'AT_LEAST_TWO_COMPATIBLE_EXPERTS_REQUIRED',
        sampleCount: 12,
        lastEvidenceAt: '2026-08-08T17:40:00.000Z',
        weights: [{ expertId: 'chronos_foundation', weight: null, eligible: false, score: null, reasons: ['MATURE_PREQUENTIAL_SAMPLES_BELOW_MINIMUM'] }]
      }
    ],
    history: {
      availability: 'unavailable',
      statusReason: 'ROUTER_WEIGHT_HISTORY_IS_NOT_YET_PERSISTED',
      points: []
    }
  },
  conformal: {
    contractVersion: 'adaptive-prequential-conformal-shadow-v1',
    shadowOnly: true,
    executionAllowed: false,
    targetCoverage: 0.9,
    calibrationPolicy: {},
    summaries: [
      {
        scopeKey: 'directional_entry|XAUUSD|M5|london|contract-v1|chronos_foundation',
        expertId: 'chronos_foundation',
        symbol: 'XAUUSD',
        horizon: 'M5',
        regime: 'london',
        targetCoverage: 0.9,
        samples: 64,
        lastEvidenceAt: '2026-08-08T17:50:00.000Z',
        coverageGuarantee: 'empirical_prequential_diagnostic_only',
        status: 'available',
        statusReason: 'MATURE_PREQUENTIAL_CALIBRATION_AND_EVALUATION_AVAILABLE',
        calibrationSamples: 30,
        evaluationSamples: 34,
        empiricalCoverage: 0.88,
        meanSetSize: 1.3,
        abstainRate: 0.2,
        coverageDrift: -0.02,
        driftAlert: false,
        adaptiveAlphaFinal: 0.11,
        evaluatedAt: '2026-08-08T17:50:00.000Z'
      },
      {
        scopeKey: 'directional_entry|BTCUSD|M15|new_york|contract-v1|chronos_foundation',
        expertId: 'chronos_foundation',
        symbol: 'BTCUSD',
        horizon: 'M15',
        regime: 'new_york',
        targetCoverage: 0.9,
        samples: 12,
        lastEvidenceAt: '2026-08-08T17:40:00.000Z',
        coverageGuarantee: 'none_insufficient_prequential_samples',
        status: 'insufficient_evidence',
        statusReason: 'MATURE_PREQUENTIAL_SAMPLES_BELOW_MINIMUM',
        calibrationSamples: 12,
        evaluationSamples: 0,
        empiricalCoverage: null,
        meanSetSize: null,
        abstainRate: null,
        coverageDrift: null,
        driftAlert: null,
        adaptiveAlphaFinal: null,
        evaluatedAt: null
      }
    ]
  }
});

test('queued sequence challengers are not counted as missing-data blockers', () => {
  const input = portfolio().capabilities ?? [];
  input.push({
    id: 'causal_ssm',
    displayName: 'Causal State Space Model',
    family: 'state_space_sequence_model',
    role: 'causal_state_space_shadow_challenger',
    status: 'blocked_by_data',
    statusReason: 'NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED',
    executionAllowed: false
  });
  const counts = expertStatusCounts(input);
  assert.equal(counts.research, 2);
  assert.equal(counts.blocked, 1);
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: { ...portfolio(), capabilities: input },
    initialExpertId: 'causal_ssm'
  }));
  assert.match(markup, /در صف آموزش/);
});

test('coordinator without an observed approved bundle never renders as the active main model', () => {
  const input = portfolio();
  input.runtime = {
    ...input.runtime,
    currentBundleStatusObserved: true,
    currentApprovedBundleAvailable: false,
    currentExecutionEligible: false,
    currentInferenceMode: 'candidate_shadow',
    currentBundleBlockReasons: ['NO_COMPLETE_COHERENT_APPROVED_BUNDLE']
  };
  input.capabilities?.unshift({
    id: 'lightgbm_coordinator',
    displayName: 'LightGBM Unified Coordinator',
    family: 'gradient_boosted_trees',
    role: 'current_multi_horizon_execution_coordinator',
    status: 'research',
    statusReason: 'CURRENT_COORDINATOR_NO_COMPLETE_COHERENT_APPROVED_BUNDLE',
    operationalState: 'no_approved_bundle',
    authorityState: 'coordinator',
    evidenceState: 'prequential_negative',
    dataReadiness: {
      status: 'observed',
      reason: 'MATURE_PREQUENTIAL_PREDICTIONS_PRESENT',
      observations: 17_490
    },
    dependencyReadiness: {
      status: 'observed_runtime_evidence',
      reason: 'ARTIFACT_OR_PREDICTION_PROVES_PROVIDER_PATH_WAS_AVAILABLE'
    },
    executionAllowed: false,
    executionScope: 'existing_unified_coordinator_only_subject_to_runtime_broker_and_risk_guards',
    currentWeight: 0,
    currentWeightBasis: 'EXTERNAL_ROUTER_WEIGHT_ONLY_COORDINATOR_RETAINS_85_TO_100_PERCENT',
    coordinatorResidualWeightRange: { minimum: .85, maximum: 1 },
    currentDemoAdvisoryWeight: 0,
    evidence: {
      maturePredictions: 17_490,
      activePredictions: 5_903,
      independentDecisions: 17_478,
      independentDays: 15,
      activeHitRate: .04,
      netDirectionalReturn: -.66,
      averageDirectionalReturn: -.0001,
      brierScore: .04,
      lastEvidenceAt: '2026-08-08T17:59:00.000Z',
      windows: null
    },
    artifactsObserved: 687
  });
  const parsed = parseExpertPortfolio(input);
  assert.equal(parsed?.runtime?.currentApprovedBundleAvailable, false);
  assert.deepEqual(parsed?.runtime?.currentBundleBlockReasons, [
    'NO_COMPLETE_COHERENT_APPROVED_BUNDLE'
  ]);
  const counts = expertStatusCounts(parsed?.capabilities ?? []);
  assert.equal(counts.executionAllowed, 0);
  assert.ok(counts.blocked >= 2);
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'lightgbm_coordinator'
  }));
  assert.match(markup, /بدون Bundle مصوب/);
  assert.match(markup, /فاقد Bundle مصوب/);
  assert.match(markup, /شاهد بالغ/);
  assert.match(markup, /تعداد ردیف‌های آموزش نیست/);
  assert.match(markup, /باقی‌ماندهٔ تصمیم ۸۵–۱۰۰٪/);
  assert.doesNotMatch(markup, /مدل اصلی فعال/);
});

test('live training and technical errors have distinct operational labels', () => {
  const input = portfolio();
  input.capabilities?.push(
    {
      id: 'patchtst', displayName: 'PatchTST', family: 'time_series_transformer',
      role: 'patched_sequence_shadow_challenger', status: 'research',
      statusReason: 'INTEGRATED_TRAINING_QUEUED_OR_ARTIFACT_REFRESH_PENDING',
      operationalState: 'queued_training', authorityState: 'shadow_only',
      dataReadiness: { status: 'training_data_available', reason: 'SHARED_CAUSAL_TRAINING_DATA_AVAILABLE_ARTIFACT_OR_FEEDBACK_PENDING', observations: 0 },
      executionAllowed: false, currentWeight: 0,
      currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO'
    },
    {
      id: 'candlestick_vision_transformer', displayName: 'Candlestick Tiny-ViT Vision',
      family: 'computer_vision', role: 'causal_candlestick_image_shadow_expert',
      status: 'research', statusReason: 'INTEGRATED_RESEARCH_TECHNICAL_ERROR_OBSERVED',
      operationalState: 'technical_error', authorityState: 'shadow_only',
      dataReadiness: { status: 'training_data_available', reason: 'SHARED_CAUSAL_TRAINING_DATA_AVAILABLE_ARTIFACT_OR_FEEDBACK_PENDING', observations: 0 },
      executionAllowed: false, currentWeight: 0,
      currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO'
    }
  );
  const parsed = parseExpertPortfolio(input);
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'patchtst',
    activeTraining: {
      state: 'running',
      agentId: 'unified_patchtst_challenger',
      label: 'Challenger پژوهشی PatchTST',
      phase: 'training_head_5m',
      detail: 'fold 1/3',
      runId: null,
      startedAt: '2026-08-08T17:00:00.000Z',
      lastHeartbeatAt: '2026-08-08T17:59:00.000Z',
      progress: 19.4,
      progressSemantics: 'worker_reported_task_progress_not_learning_percent'
    }
  }));
  assert.match(markup, /در حال آموزش/);
  assert.match(markup, /خطای فنی/);
  assert.doesNotMatch(markup, /Candlestick Tiny-ViT Vision<\/span><small>در صف آموزش/);
});

test('expert parser fails closed and never converts malformed metrics into zero', () => {
  assert.equal(parseExpertPortfolio({ contractVersion: 'wrong-contract' }), null);
  const input = portfolio();
  const malformed = structuredClone(input) as Record<string, any>;
  malformed.capabilities[0].currentWeight = Number.NaN;
  malformed.capabilities[0].evidence.activeHitRate = 7;
  malformed.capabilities[0].evidence.netDirectionalReturn = Number.POSITIVE_INFINITY;
  const parsed = parseExpertPortfolio(malformed);
  assert.ok(parsed);
  assert.equal(parsed.capabilities?.[0]?.currentWeight, null);
  assert.equal(parsed.capabilities?.[0]?.evidence?.activeHitRate, null);
  assert.equal(parsed.capabilities?.[0]?.evidence?.netDirectionalReturn, null);
});

test('materialization freshness is parsed and stale or incomplete snapshots are visibly badged', () => {
  const staleInput = portfolio();
  staleInput.materialization = {
    contractVersion: 'expert-portfolio-materialization-v1',
    generatedAt: '2026-08-08T17:00:00.000Z',
    servedAt: '2026-08-08T18:00:00.000Z',
    complete: true,
    refreshInProgress: true,
    statusReason: 'COMPLETE_BOUNDED_SCOPE_LINEAGE_31_DAY_EVIDENCE_SAMPLE',
    rowsLoaded: 1234,
    hardLimit: 120_000,
    truncated: false,
    ageSeconds: 3600,
    stale: true,
    samplingContract: 'independent-decision-bucket-per-scope-lineage-v1',
    perScopeLineageLimit: 1024,
    overlappingDecisionBucketsDeduplicated: true
  };
  const stale = parseExpertPortfolio(staleInput);
  assert.equal(stale?.materialization?.stale, true);
  assert.equal(stale?.materialization?.ageSeconds, 3600);
  assert.equal(stale?.materialization?.refreshInProgress, true);
  const staleMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: stale
  }));
  assert.match(staleMarkup, /data-materialization-state="stale"/);
  assert.match(staleMarkup, /role="alert"/);

  const incomplete = structuredClone(staleInput);
  if (incomplete.materialization) {
    incomplete.materialization.complete = false;
    incomplete.materialization.stale = false;
  }
  const incompleteMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parseExpertPortfolio(incomplete)
  }));
  assert.match(incompleteMarkup, /data-materialization-state="incomplete"/);
  assert.match(incompleteMarkup, /data-materialization-complete="false"/);
});

test('routing and conformal evidence remain segmented by symbol, horizon and regime', () => {
  const parsed = parseExpertPortfolio(portfolio());
  assert.ok(parsed);
  const routes = expertRoutingRows(parsed, 'chronos_foundation');
  assert.deepEqual(routes.map(({ scope }) => [scope.symbol, scope.horizon, scope.regime]), [
    ['XAUUSD', 'M5', 'london'],
    ['BTCUSD', 'M15', 'new_york']
  ]);
  const conformal = expertConformalRows(parsed, 'chronos_foundation');
  assert.deepEqual(conformal.map((row) => [row.symbol, row.horizon, row.regime]), [
    ['XAUUSD', 'M5', 'london'],
    ['BTCUSD', 'M15', 'new_york']
  ]);
  assert.equal(expertPortfolioWatermark(parsed), '2026-08-08T17:50:00.000Z');
});

test('blocked Kronos and insufficient conformal evidence render as N/A, not fake zero charts', () => {
  const parsed = parseExpertPortfolio(portfolio());
  assert.ok(parsed);
  const kronos = parsed.capabilities?.find((item) => item.id === 'kronos_financial_foundation');
  assert.equal(expertDisplayWeight(kronos), null);

  const kronosMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'kronos_financial_foundation'
  }));
  assert.match(kronosMarkup, /Kronos Financial Foundation Model/);
  assert.match(kronosMarkup, /N\/A/);
  assert.doesNotMatch(kronosMarkup, /aria-label="وزن فعلی Kronos/);

  const chronosMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'chronos_foundation'
  }));
  assert.match(chronosMarkup, /data-scope="directional_entry\|XAUUSD\|M5\|london/);
  assert.match(chronosMarkup, /data-scope="directional_entry\|BTCUSD\|M15\|new_york/);
  assert.match(chronosMarkup, /data-watermark="N\/A"/);
  assert.doesNotMatch(chronosMarkup, /پوشش تجربی Conformal برای BTCUSD/);
  assert.match(chronosMarkup, /تاریخچهٔ علّی وزن Router/);
});

test('portfolio v2 keeps Router history split by exact scope and lineage', () => {
  const input = structuredClone(portfolio()) as Record<string, any>;
  input.contractVersion = 'algorithm-expert-portfolio-v2';
  input.routing.contractVersion = 'bounded-demo-advisory-algorithm-moe-v2';
  input.capabilities[0].currentDemoAdvisoryWeight = .03;
  input.capabilities[0].currentDemoAdvisoryWeightBasis = 'bounded_exact_evidence_demo_advisory_not_order_authority';
  input.routing.history = {
    availability: 'available',
    statusReason: 'CAUSAL_HISTORY_RECONSTRUCTED_FROM_EXACT_MATURED_EVIDENCE',
    pointContract: 'router-weight-point-v1',
    generatedAt: '2026-08-08T18:00:00.000Z',
    points: [
      {
        asOf: '2026-08-07T23:59:59.999Z', scopeKey: 'scope-xau', expertId: 'chronos_foundation',
        symbol: 'XAUUSD', horizon: '5m', regime: 'london', expertLineageKey: 'lineage-a',
        qualifiedShadowWeight: .2, demoAdvisoryWeight: .02, maturePredictions: 20,
        activePredictions: 10, independentDays: 2, lastEvidenceAt: '2026-08-07T17:00:00.000Z'
      },
      {
        asOf: '2026-08-08T18:00:00.000Z', scopeKey: 'scope-xau', expertId: 'chronos_foundation',
        symbol: 'XAUUSD', horizon: '5m', regime: 'london', expertLineageKey: 'lineage-a',
        qualifiedShadowWeight: .25, demoAdvisoryWeight: .03, maturePredictions: 40,
        activePredictions: 20, independentDays: 3, lastEvidenceAt: '2026-08-08T17:50:00.000Z'
      },
      {
        asOf: '2026-08-08T18:00:00.000Z', scopeKey: 'scope-btc', expertId: 'chronos_foundation',
        symbol: 'BTCUSD', horizon: '15m', regime: 'new_york', expertLineageKey: 'lineage-b',
        qualifiedShadowWeight: 0, demoAdvisoryWeight: 0, maturePredictions: 12,
        activePredictions: 4, independentDays: 1, lastEvidenceAt: '2026-08-08T17:40:00.000Z'
      }
    ]
  };
  const parsed = parseExpertPortfolio(input);
  assert.equal(parsed?.contractVersion, 'algorithm-expert-portfolio-v2');
  assert.equal(parsed?.capabilities?.[0]?.currentDemoAdvisoryWeight, .03);
  const series = expertRoutingHistorySeries(parsed, 'chronos_foundation');
  assert.equal(series.length, 2);
  assert.deepEqual(series.map((item) => [item.symbol, item.horizon, item.points.length]), [
    ['BTCUSD', '15m', 1],
    ['XAUUSD', '5m', 2]
  ]);
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'chronos_foundation'
  }));
  assert.match(markup, /تاریخچهٔ علّی وزن Router/);
  assert.match(markup, /تاریخچه وزن XAUUSD 5m london/);
  assert.match(markup, /نسل: lineage-a/);
});

test('expert panel renders real before/after influence and non-causal Demo PnL association', () => {
  const input = structuredClone(portfolio()) as Record<string, any>;
  input.contractVersion = 'algorithm-expert-portfolio-v2';
  const parsed = parseExpertPortfolio(input);
  assert.ok(parsed);
  const timestamp = '2026-08-08T18:00:00.000Z';
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'chronos_foundation',
    analytics: {
      decisions: [{
        symbol: 'XAUUSD', timestamp,
        expertBlend: {
          contractVersion: 'bounded-demo-expert-blend-v1', timestamp,
          demoOnly: true, singleCoordinator: true, executionAuthority: false,
          applied: true, totalWeight: .03, effectiveExternalWeight: .03,
          disagreement: .08, changedAction: false, abstain: false,
          baseline: { probabilities: { buy: .2, flat: .7, sell: .1 }, action: 'no_trade', edgeR: .01 },
          final: { probabilities: { buy: .24, flat: .66, sell: .1 }, action: 'no_trade', edgeR: .03 },
          perHorizon: [{ horizon: '5m', totalWeight: .03, experts: [{
            expertId: 'chronos_foundation', modelVersion: 'chronos-v1', horizon: '5m',
            rawProbabilities: { buy: .8, flat: .1, sell: .1 }, routerWeight: .1,
            effectiveWeight: .03, evidence: { status: 'bounded_demo_cold_start', maturePredictions: 18 }
          }] }]
        }
      }],
      expertPnlAssociation: {
        contractVersion: 'demo-expert-blend-pnl-association-v1', availability: 'available',
        statusReason: 'CLOSED_DEMO_EXPERIENCE_WITH_APPLIED_EXPERT_BLEND_AVAILABLE',
        causalAttribution: false, interpretation: 'weight_scaled_association_not_incremental_causal_pnl',
        source: 'demo_experience_closed_unified_candidate', window: 'most_recent_5000_contract_rows',
        closedExperiencesWithContract: 4, influencedClosedExperiences: 3,
        experts: [{ expertId: 'chronos_foundation', influencedTrades: 3, realizedPnlSamples: 3, rewardReturnSamples: 3, wins: 2, losses: 1, breakeven: 0, averageEffectiveWeight: .025, weightedRealizedPnl: .4, weightedRewardReturn: .002, lastClosedAt: timestamp }]
      }
    }
  }));
  assert.match(markup, /اثر واقعی متخصص‌ها در تصمیم Unified/);
  assert.match(markup, /قبل از متخصص‌ها/);
  assert.match(markup, /بعد از متخصص‌ها/);
  assert.match(markup, /ارتباط وزن با نتیجهٔ بسته‌شده Demo/);
  assert.match(markup, /PnL ضرب‌در وزن/);
  assert.match(markup, /رابطهٔ علّی ادعا نمی‌شود/);
});

test('GNN and candlestick vision have separate honest Shadow panels', () => {
  const input = structuredClone(portfolio()) as Record<string, any>;
  const emptyEvidence = {
    maturePredictions: 0,
    activePredictions: 0,
    independentDecisions: 0,
    independentDays: 0,
    activeHitRate: null,
    netDirectionalReturn: null,
    averageDirectionalReturn: null,
    brierScore: null,
    lastEvidenceAt: null,
    windows: null
  };
  input.capabilities.push(
    {
      id: 'cross_asset_gnn',
      displayName: 'Cross-Asset Graph Model',
      family: 'graph_neural_network',
      role: 'pit_cross_asset_relation_shadow_expert',
      status: 'research',
      statusReason: 'IMPLEMENTED_SHADOW_PATH_WAITING_FOR_MATURE_PREQUENTIAL_EVIDENCE',
      dataReadiness: { status: 'missing', reason: 'NO_MATURE_PREQUENTIAL_PREDICTIONS', observations: 0 },
      dependencyReadiness: { status: 'integrated', reason: 'CPU_SHADOW_ADAPTER_AND_COMMON_MODELPREDICTION_FEEDBACK_CONTRACT_INTEGRATED' },
      executionAllowed: false,
      executionScope: 'shadow_feedback_only',
      currentWeight: 0,
      currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO',
      evidence: emptyEvidence,
      artifactsObserved: 0,
      researchEvidence: {
        contractVersion: 'specialist-research-evidence-v1',
        source: 'worker_atomic_snapshot',
        generatedAt: '2026-08-08T17:55:00.000Z',
        executionAllowed: false,
        rows: [{
          symbol: 'XAUUSD',
          status: 'blocked',
          blockers: ['GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN'],
          samples: 6200,
          sourceWindowCount: 4,
          validationNetReturnDifference: 0.0001,
          lockedOosNetReturnDifference: -0.0002,
          pairedBlockBootstrap90CiLower: -0.0004,
          lockedOosCandidateNetReturn: -0.01,
          lockedOosBaselineNetReturn: 0.002,
          lockedOosCandidateActivePredictions: 300,
          lockedOosCandidateDirectionalHitRate: 0.49,
          incrementalValueProven: false,
          latestStateAt: '2026-08-08T17:54:00.000Z'
        }]
      }
    },
    {
      id: 'candlestick_vision_transformer',
      displayName: 'Candlestick Tiny-ViT Vision',
      family: 'computer_vision',
      role: 'causal_candlestick_image_shadow_expert',
      status: 'research',
      statusReason: 'IMPLEMENTED_SHADOW_PATH_WAITING_FOR_MATURE_PREQUENTIAL_EVIDENCE',
      dataReadiness: { status: 'missing', reason: 'NO_MATURE_PREQUENTIAL_PREDICTIONS', observations: 0 },
      dependencyReadiness: { status: 'integrated', reason: 'CPU_SHADOW_ADAPTER_AND_COMMON_MODELPREDICTION_FEEDBACK_CONTRACT_INTEGRATED' },
      executionAllowed: false,
      executionScope: 'shadow_feedback_only',
      currentWeight: 0,
      currentWeightBasis: 'COLD_START_OR_BLOCKED_CAPABILITY_FORCED_ZERO',
      evidence: emptyEvidence,
      artifactsObserved: 0,
      researchEvidence: {
        contractVersion: 'specialist-research-evidence-v1',
        source: 'worker_atomic_snapshot',
        generatedAt: '2026-08-08T17:55:00.000Z',
        executionAllowed: false,
        rows: [{
          symbol: 'XAUUSD',
          status: 'predicted',
          blockers: [],
          samples: 3100,
          sourceWindowCount: 4,
          validationNetReturnDifference: 0.0002,
          lockedOosNetReturnDifference: 0.0003,
          pairedBlockBootstrap90CiLower: 0.0001,
          lockedOosCandidateNetReturn: 0.02,
          lockedOosBaselineNetReturn: 0.005,
          lockedOosCandidateActivePredictions: 220,
          lockedOosCandidateDirectionalHitRate: 0.56,
          modelType: 'candlestick_tiny_vit_5m',
          architecture: 'causal_trainable_tiny_vit_raw_ohlcv_residual_v2',
          trainablePatchProjection: true,
          trainableSelfAttention: true,
          lockedOosCandidateProfitFactor: 1.18,
          lockedOosStressNetReturnDifference: 0.0001,
          interpretability: {
            contractVersion: 'candlestick-vision-explanation-v1',
            causalExplanationOnly: true,
            promotionAuthority: false,
            namedPatterns: { hammer: 1, doji: 0 },
            timeBlockImportance: [.02, .03, .05, .1, .1, .15, .2, .35],
            mostAttendedTimeBlock: 7
          },
          incrementalValueProven: true,
          latestStateAt: '2026-08-08T17:54:00.000Z'
        }]
      }
    }
  );
  const parsed = parseExpertPortfolio(input);
  assert.ok(parsed);
  const graphMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'cross_asset_gnn'
  }));
  const visionMarkup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'candlestick_vision_transformer'
  }));
  assert.match(graphMarkup, /متخصص Shadow رابطهٔ علّی بین دارایی‌ها/);
  assert.match(visionMarkup, /متخصص Shadow تصویر علّی کندل/);
  assert.match(graphMarkup, /aria-label="اختلاف بازده Locked OOS XAUUSD:/);
  assert.match(graphMarkup, /class="is-negative" style="left:/);
  assert.match(visionMarkup, /aria-label="اختلاف بازده Locked OOS XAUUSD:/);
  assert.match(visionMarkup, /class="is-positive" style="left:/);
  assert.match(visionMarkup, /چکش/);
  assert.match(visionMarkup, /بیشترین توجه/);
  assert.match(graphMarkup, /مدل گراف در آزمون قفل‌شده هنوز ارزش افزوده/);
  assert.equal(expertPortfolioWatermark(parsed), '2026-08-08T17:55:00.000Z');
  assert.match(graphMarkup, /N\/A/);
  assert.match(visionMarkup, /N\/A/);
  assert.notEqual(
    expertReasonLabel('GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN'),
    'GNN_INCREMENTAL_OOS_VALUE_NOT_PROVEN'
  );
  assert.notEqual(
    expertReasonLabel('VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN'),
    'VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN'
  );
});

test('diffusion panel renders scenario coverage and keeps unavailable paired return N/A', () => {
  const input = structuredClone(portfolio()) as Record<string, any>;
  const template = input.capabilities[1];
  input.capabilities = [{
    ...template,
    id: 'diffusion_scenarios',
    displayName: 'Time-Series Diffusion Scenarios',
    family: 'diffusion_model',
    role: 'probabilistic_scenario_shadow_expert',
    status: 'research',
    statusReason: 'IMPLEMENTED_SHADOW_PATH_WAITING_FOR_MATURE_PREQUENTIAL_EVIDENCE',
    dependencyReadiness: {
      status: 'integrated',
      reason: 'CPU_SHADOW_ADAPTER_AND_COMMON_MODELPREDICTION_FEEDBACK_CONTRACT_INTEGRATED'
    },
    researchEvidence: {
      contractVersion: 'specialist-research-evidence-v1',
      source: 'worker_atomic_snapshot',
      generatedAt: '2026-08-08T17:55:00.000Z',
      executionAllowed: false,
      rows: [{
        symbol: 'EURUSD',
        status: 'blocked',
        blockers: ['LATEST_CLOSED_M1_SEQUENCE_STALE'],
        samples: 4200,
        sourceWindowCount: 4,
        validationNetReturnDifference: null,
        lockedOosNetReturnDifference: null,
        pairedBlockBootstrap90CiLower: null,
        lockedOosCandidateNetReturn: null,
        lockedOosBaselineNetReturn: null,
        lockedOosCandidateActivePredictions: null,
        lockedOosCandidateDirectionalHitRate: 0.55,
        lockedOosSamples: 128,
        lockedOosMedianPathMae: 0.0004,
        bootstrapMedianPathMae: 0.0006,
        incrementalMedianMaeVsBootstrap: 0.0002,
        lockedOosCrps: 0.0003,
        bootstrapCrps: 0.0005,
        incrementalCrpsVsBootstrap: 0.0002,
        lockedOos80IntervalCoverage: 0.81,
        incrementalValueProven: true,
        latestStateAt: '2026-08-08T17:54:00.000Z'
      }]
    }
  }];
  const parsed = parseExpertPortfolio(input);
  assert.ok(parsed);
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'diffusion_scenarios'
  }));
  assert.match(markup, /aria-label="پوشش بازه هشتاد درصدی Locked OOS EURUSD:/);
  assert.match(markup, /MAE مسیر مدل/);
  assert.match(markup, /CRPS Bootstrap/);
  assert.match(markup, /Δ Locked OOS<\/dt><dd>N\/A/);
});

test('Foundation historical diagnostics render real charts without becoming execution or Router evidence', () => {
  const input = structuredClone(portfolio()) as Record<string, any>;
  input.capabilities[0].historicalEvaluation = {
    contractVersion: 'foundation-rolling-origin-evaluation-v1',
    source: 'worker_atomic_snapshot',
    generatedAt: '2026-08-09T12:00:00.000Z',
    updatedAt: '2026-08-09T12:10:00.000Z',
    status: 'evaluated',
    detail: 'ROLLING_ORIGIN_EVALUATION_COMPLETED',
    providerKey: 'chronos_primary',
    provider: 'chronos',
    modelId: 'amazon/chronos-bolt-tiny',
    modelVersion: 'chronos-local-v1',
    modelFamily: 'chronos_bolt',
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
      intervalCoverage: .85
    },
    evidenceUse: 'historical_diagnostic_only_router_requires_live_prequential_feedback',
    executionAllowed: false,
    promotionEvidence: false
  };
  const parsed = parseExpertPortfolio(input);
  assert.ok(parsed);
  const chronos = parsed.capabilities?.[0];
  assert.equal(chronos?.historicalEvaluation?.metrics?.samples, 40);
  assert.equal(chronos?.historicalEvaluation?.promotionEvidence, false);
  assert.equal(expertPortfolioWatermark(parsed), '2026-08-08T20:00:00.000Z');
  const markup = renderToStaticMarkup(createElement(ExpertPortfolioCharts, {
    portfolio: parsed,
    initialExpertId: 'chronos_foundation'
  }));
  assert.match(markup, /ارزیابی تاریخی Rolling-Origin مدل Foundation/);
  assert.match(markup, /aria-label="Hit فعال تاریخی Chronos \/ Chronos-Bolt:/);
  assert.match(markup, /aria-label="بهبود MAE تاریخی Chronos \/ Chronos-Bolt:/);
  assert.match(markup, /aria-label="پوشش بازه تاریخی Chronos \/ Chronos-Bolt:/);
  assert.match(markup, /عمداً Promotion Evidence نیست/);
  assert.equal(chronos?.executionAllowed, false);

  input.capabilities[0].historicalEvaluation.promotionEvidence = true;
  const malformed = parseExpertPortfolio(input);
  assert.equal(malformed?.capabilities?.[0]?.historicalEvaluation, null);
});
