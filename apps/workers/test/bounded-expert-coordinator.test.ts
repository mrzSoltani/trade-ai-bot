import assert from 'node:assert/strict';
import test from 'node:test';
import {
  BOUNDED_EXPERT_BLEND_CONTRACT_VERSION,
  buildBoundedExpertBlend,
  canonicalCoordinatorExpert,
  normalizeCoordinatorProbabilities,
  rebaseBoundedExpertBlend
} from '../src/bounded-expert-coordinator';

const timestamp = '2026-08-06T14:30:00.000Z';
const stateVersion = 'unified-market-v6';
const labelContractVersion = 'cost_adjusted_first_passage_next_open_v3';
const costModelVersion = 'spread_plus_max_25pct_spread_3pct_risk_v1';

const heads = [5, 15, 30].map((horizonMinutes) => ({
  horizonMinutes,
  status: 'predicted' as const,
  pUp: .60,
  pDown: .30,
  pFlat: .10
}));

const matureEvidence = {
  maturePredictions: 80,
  activePredictions: 32,
  independentDays: 8,
  activeHitRate: .58,
  netDirectionalReturn: .04,
  averageDirectionalReturn: .00125,
  lastEvidenceAt: '2026-08-06T14:29:00.000Z'
};

const scope = (horizon: number, ready = true) => ({
  scopeKey: `directional_entry:XAUUSD|${horizon}m|london_new_york_overlap|cost_adjusted_first_passage_feedback_v1:${labelContractVersion}:next_m1_open_after_decision_v1:${costModelVersion}`,
  task: 'directional_entry',
  symbol: 'XAUUSD',
  horizon: `${horizon}m`,
  regime: 'london_new_york_overlap',
  outcomeContract: `cost_adjusted_first_passage_feedback_v1:${labelContractVersion}:next_m1_open_after_decision_v1:${costModelVersion}`,
  feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1',
  labelContractVersion,
  fillPolicy: 'next_m1_open_after_decision_v1',
  costModelVersion,
  status: ready ? 'weighted_shadow' : 'insufficient_competition',
  statusReason: ready
    ? 'AT_LEAST_TWO_EXPERTS_PASSED_MATURE_PREQUENTIAL_GATE'
    : 'AT_LEAST_TWO_COMPATIBLE_EXPERTS_REQUIRED',
  weights: [
    {
      expertId: 'lightgbm_coordinator',
      sourceModelVersions: [`lightgbm-${horizon}`],
      lineage: {
        algorithm: 'lightgbm', stateVersion, featureSetVersion: stateVersion,
        labelContractVersion, fillPolicy: 'next_m1_open_after_decision_v1',
        costModelVersion,
        feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1'
      },
      weight: .60,
      // The coordinator proves competition maturity but never consumes the
      // external challenger budget or appears in exact Shadow opinions.
      demoAdvisoryWeight: 0,
      eligible: true,
      reasons: ['MATURE_PREQUENTIAL_EVIDENCE_PASSED'],
      evidence: matureEvidence
    },
    {
      expertId: 'tabm',
      sourceModelVersions: [`tabm-${horizon}`],
      lineage: {
        algorithm: 'tabm', stateVersion, featureSetVersion: stateVersion,
        labelContractVersion, fillPolicy: 'next_m1_open_after_decision_v1',
        costModelVersion,
        feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1'
      },
      weight: .40,
      demoAdvisoryWeight: ready ? .06 : 0,
      eligible: ready,
      reasons: ready
        ? ['MATURE_PREQUENTIAL_EVIDENCE_PASSED']
        : ['INDEPENDENT_EVIDENCE_DAYS_BELOW_MINIMUM'],
      evidence: matureEvidence
    }
  ]
});

const opinion = (horizon: number, overrides: Record<string, unknown> = {}) => ({
  modelVersion: `tabm-${horizon}`,
  modelType: `unified_market_${horizon}m`,
  symbol: 'XAUUSD',
  timeframe: 'M1',
  timestamp,
  horizon: `${horizon}m`,
  prediction: 1,
  probabilityUp: .70,
  probabilityDown: .10,
  probabilityNoTrade: .20,
  metadata: {
    algorithm: 'tabm',
    architecture: 'neural_tabm_v1',
    stateVersion,
    featureSetVersion: stateVersion,
    labelContractVersion,
    fillPolicy: 'next_m1_open_after_decision_v1',
    costModelVersion,
    researchOnly: true,
    feedbackEligible: true,
    executionEligible: false
  },
  ...overrides
});

const input = () => ({
  demoCandidate: true,
  tradingMode: 'demo',
  liveTradingEnabled: false,
  symbol: 'XAUUSD',
  timestamp,
  stateVersion,
  labelContractVersion,
  costModelVersion,
  heads,
  horizonWeights: { 5: .50, 15: .35, 30: .15 },
  opinions: [opinion(5), opinion(15), opinion(30)],
  portfolio: {
    contractVersion: 'algorithm-expert-portfolio-v2',
    routing: {
      contractVersion: 'bounded-demo-advisory-algorithm-moe-v2',
      scopes: [scope(5), scope(15), scope(30)]
    }
  },
  maximumExternalWeight: .15
});

test('coordinator and API use the same specialist and foundation identities', () => {
  assert.equal(canonicalCoordinatorExpert('ridge_denoiser_ddpm'), 'diffusion_scenarios');
  assert.equal(canonicalCoordinatorExpert('cross_asset_sgc_ridge'), 'cross_asset_gnn');
  assert.equal(canonicalCoordinatorExpert('candle_patch_attention_ridge'), 'candlestick_vision');
  assert.equal(canonicalCoordinatorExpert('terminal_contextual_cql'), 'offline_cql');
  assert.equal(canonicalCoordinatorExpert('amazon_chronos_bolt'), 'chronos_foundation');
  assert.equal(canonicalCoordinatorExpert('NeoQuasar/Kronos-mini'), 'kronos_financial_foundation');
  assert.equal(canonicalCoordinatorExpert('timesfm_2_0'), 'timesfm_foundation');
});

test('bounded Demo blend preserves three-class mass and baseline dominance', () => {
  const result = buildBoundedExpertBlend(input());
  assert.equal(result.schemaVersion, BOUNDED_EXPERT_BLEND_CONTRACT_VERSION);
  assert.equal(result.demoOnly, true);
  assert.equal(result.executionAuthority, false);
  assert.equal(result.applied, true);
  assert.ok(Math.abs(result.effectiveExternalWeight - .06) < 1e-12);
  assert.ok(Math.abs(result.after.buy - .606) < 1e-12);
  assert.ok(Math.abs(result.after.sell - .288) < 1e-12);
  assert.ok(Math.abs(result.after.flat - .106) < 1e-12);
  assert.ok(Math.abs(
    result.after.buy + result.after.sell + result.after.flat - 1
  ) < 1e-12);
  assert.ok(result.perHorizon.every((item) =>
    item.externalWeight <= .15 && item.opinions[0]?.modelVersion.startsWith('tabm-')
  ));
});

test('heterogeneous specialist state is accepted only through exact Router lineage', () => {
  const value = input();
  value.portfolio.routing.scopes = value.portfolio.routing.scopes.map((item) => ({
    ...item,
    weights: item.weights.map((weight) => weight.expertId === 'tabm'
      ? {
          ...weight,
          lineage: {
            ...weight.lineage,
            stateVersion: 'diffusion_scenarios:causal-return-v2:state-v1',
            featureSetVersion:
              'diffusion_scenarios:causal-return-v2:feature-set-v1'
          }
        }
      : weight)
  }));
  value.opinions = [5, 15, 30].map((horizon) => opinion(horizon, {
    metadata: {
      ...(opinion(horizon).metadata as Record<string, unknown>),
      stateVersion: 'diffusion_scenarios:causal-return-v2:state-v1',
      featureSetVersion: 'diffusion_scenarios:causal-return-v2:feature-set-v1'
    }
  }));
  const accepted = buildBoundedExpertBlend(value);
  assert.equal(accepted.applied, true);
  assert.notEqual(
    (value.opinions[0]?.metadata as Record<string, unknown>).stateVersion,
    stateVersion
  );

  const mismatch = structuredClone(value);
  (mismatch.opinions[0]!.metadata as Record<string, unknown>).featureSetVersion =
    'different-specialist-feature-lineage';
  const rejected = buildBoundedExpertBlend(mismatch);
  assert.ok(rejected.perHorizon[0]?.reasons.includes(
    'EXPERT_CURRENT_LINEAGE_CONTRACT_MISMATCH:tabm'
  ));
  assert.equal(rejected.perHorizon[0]?.externalWeight, 0);
});

test('expert mixture can be rebased after internal calibration without changing its bounded share', () => {
  const blend = buildBoundedExpertBlend(input());
  const calibrated = { buy: .45, flat: .40, sell: .15 };
  const rebased = rebaseBoundedExpertBlend(calibrated, blend);
  // The TabM opinion is (0.70, 0.20, 0.10), still at exactly 6%.
  assert.ok(Math.abs(rebased.buy - (.94 * .45 + .06 * .70)) < 1e-12);
  assert.ok(Math.abs(rebased.flat - (.94 * .40 + .06 * .20)) < 1e-12);
  assert.ok(Math.abs(rebased.sell - (.94 * .15 + .06 * .10)) < 1e-12);
});

test('non-Demo or Live mode always leaves the baseline unchanged', () => {
  const nonDemo = buildBoundedExpertBlend({ ...input(), demoCandidate: false });
  assert.equal(nonDemo.applied, false);
  assert.deepEqual(nonDemo.after, nonDemo.before);
  const live = buildBoundedExpertBlend({ ...input(), liveTradingEnabled: true });
  assert.equal(live.applied, false);
  assert.deepEqual(live.after, live.before);
  assert.ok(live.reasons.includes('EXPERT_BLEND_REQUIRES_VERIFIED_DEMO_MODE'));
});

test('rejected or immature router evidence gets exactly zero influence', () => {
  const value = input();
  value.portfolio.routing.scopes = [scope(5, false), scope(15, false), scope(30, false)];
  const result = buildBoundedExpertBlend(value);
  assert.equal(result.applied, false);
  assert.equal(result.effectiveExternalWeight, 0);
  assert.deepEqual(result.after, result.before);
  assert.ok(result.reasons.includes('EXPERT_ROUTER_MATURE_COMPETITION_NOT_READY'));
});

test('a rejected expert earns only a tiny Demo cold-start weight after real mature evidence', () => {
  const value = input();
  value.portfolio = {
    contractVersion: 'algorithm-expert-portfolio-v2',
    routing: {
      contractVersion: 'bounded-demo-advisory-algorithm-moe-v2',
      scopes: [5, 15, 30].map((horizon) => ({
        ...scope(horizon),
        status: 'bounded_demo_cold_start',
        statusReason: 'REAL_MATURE_EVIDENCE_PASSED_BOUNDED_DEMO_COLD_START_GATE',
        weights: [{
          expertId: 'tabm',
          sourceModelVersions: [`tabm-${horizon}`],
          lineage: {
            algorithm: 'tabm', stateVersion, featureSetVersion: stateVersion,
            labelContractVersion, fillPolicy: 'next_m1_open_after_decision_v1',
            costModelVersion,
            feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1'
          },
          weight: 0,
          demoAdvisoryWeight: .03,
          eligible: false,
          demoColdStartEligible: true,
          reasons: ['INDEPENDENT_EVIDENCE_DAYS_BELOW_MINIMUM'],
          demoColdStartReasons: [],
          evidence: {
            maturePredictions: 20,
            activePredictions: 10,
            independentDays: 2,
            activeHitRate: .60,
            netDirectionalReturn: .01,
            averageDirectionalReturn: .001,
            lastEvidenceAt: '2026-08-06T14:29:00.000Z'
          }
        }]
      }))
    }
  };
  value.opinions = [5, 15, 30].map((horizon) => opinion(horizon, {
    metadata: {
      ...(opinion(horizon).metadata as Record<string, unknown>),
      modelStatus: 'rejected'
    }
  }));
  const result = buildBoundedExpertBlend(value);
  assert.equal(result.applied, true);
  assert.ok(Math.abs(result.effectiveExternalWeight - .03) < 1e-12);
  assert.equal(result.perHorizon[0]?.opinions[0]?.modelStatus, 'rejected');
  assert.ok(result.perHorizon[0]?.opinions[0]?.evidenceReasons.includes(
    'BOUNDED_DEMO_COLD_START_EVIDENCE_PASSED'
  ));

  const invalid = structuredClone(value);
  const scopes = invalid.portfolio.routing.scopes as Array<Record<string, any>>;
  scopes.forEach((item) => { item.weights[0].evidence.netDirectionalReturn = -.01; });
  const blocked = buildBoundedExpertBlend(invalid);
  assert.equal(blocked.applied, false);
  assert.equal(blocked.effectiveExternalWeight, 0);
});

test('timestamp and outcome-contract compatibility fail closed', () => {
  const stale = input();
  stale.opinions = [
    opinion(5, { timestamp: '2026-08-06T14:29:00.000Z' }),
    opinion(15, { timestamp: '2026-08-06T14:29:00.000Z' }),
    opinion(30, { timestamp: '2026-08-06T14:29:00.000Z' })
  ];
  const staleResult = buildBoundedExpertBlend(stale);
  assert.equal(staleResult.applied, false);
  assert.deepEqual(staleResult.after, staleResult.before);

  const wrongContract = input();
  wrongContract.portfolio.routing.scopes = wrongContract.portfolio.routing.scopes.map(
    (item) => ({ ...item, outcomeContract: 'close_to_close_directional_feedback_v1' })
  );
  const wrongResult = buildBoundedExpertBlend(wrongContract);
  assert.equal(wrongResult.applied, false);
  assert.deepEqual(wrongResult.after, wrongResult.before);

  const wrongFeatures = input();
  wrongFeatures.opinions = [5, 15, 30].map((horizon) => opinion(horizon, {
    metadata: {
      ...(opinion(horizon).metadata as Record<string, unknown>),
      featureSetVersion: 'incompatible-feature-contract'
    }
  }));
  const featureResult = buildBoundedExpertBlend(wrongFeatures);
  assert.equal(featureResult.applied, false);
  assert.deepEqual(featureResult.after, featureResult.before);

  const staleLineage = input();
  staleLineage.portfolio.routing.scopes = staleLineage.portfolio.routing.scopes.map(
    (item) => ({
      ...item,
      weights: item.weights.map((weight) => weight.expertId === 'tabm'
        ? { ...weight, sourceModelVersions: [`retired-tabm-${item.horizon}`] }
        : weight)
    })
  );
  const staleLineageResult = buildBoundedExpertBlend(staleLineage);
  assert.equal(staleLineageResult.applied, false);
  assert.deepEqual(staleLineageResult.after, staleLineageResult.before);
});

test('a bounded expert direction flip is explicitly marked for coordinator abstention', () => {
  const value = input();
  value.heads = [5, 15, 30].map((horizonMinutes) => ({
    horizonMinutes,
    status: 'predicted' as const,
    pUp: .51,
    pDown: .49,
    pFlat: 0
  }));
  value.opinions = [5, 15, 30].map((horizon) => opinion(horizon, {
    probabilityUp: 0,
    probabilityDown: 1,
    probabilityNoTrade: 0
  }));
  value.portfolio.routing.scopes = [5, 15, 30].map((horizon) => ({
    ...scope(horizon),
    weights: [
      {
        expertId: 'lightgbm_coordinator', weight: .01, demoAdvisoryWeight: .0015,
        sourceModelVersions: [`lightgbm-${horizon}`],
        lineage: {
          algorithm: 'lightgbm', stateVersion, featureSetVersion: stateVersion,
          labelContractVersion, fillPolicy: 'next_m1_open_after_decision_v1',
          costModelVersion,
          feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1'
        },
        eligible: true, reasons: ['MATURE_PREQUENTIAL_EVIDENCE_PASSED'],
        evidence: matureEvidence
      },
      {
        expertId: 'tabm', weight: .99, demoAdvisoryWeight: .1485,
        sourceModelVersions: [`tabm-${horizon}`],
        lineage: {
          algorithm: 'tabm', stateVersion, featureSetVersion: stateVersion,
          labelContractVersion, fillPolicy: 'next_m1_open_after_decision_v1',
          costModelVersion,
          feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1'
        },
        eligible: true, reasons: ['MATURE_PREQUENTIAL_EVIDENCE_PASSED'],
        evidence: matureEvidence
      }
    ]
  }));
  const result = buildBoundedExpertBlend(value);
  assert.equal(result.applied, true);
  assert.ok(result.maximumExternalWeight <= .15);
  assert.ok(result.reasons.includes('EXPERT_BLEND_DIRECTION_FLIP_BLOCKED'));
});

test('malformed probability vectors are never normalized into valid evidence', () => {
  assert.equal(normalizeCoordinatorProbabilities({ buy: .8, flat: .8, sell: .8 }), null);
  assert.equal(normalizeCoordinatorProbabilities({ buy: Number.NaN, flat: 1, sell: 0 }), null);
});
