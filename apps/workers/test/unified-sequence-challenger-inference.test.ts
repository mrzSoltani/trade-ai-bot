import assert from 'node:assert/strict';
import test from 'node:test';
import {
  prepareLatestInferenceSequence,
  normalizeFastProfitShadowPrediction,
  recordSequenceInferenceDedupe,
  sequenceBundleReady,
  sequenceCandidateBundlePath,
  sequenceMarketSessionClosed,
  sequenceModelFeatureContractReady
} from '../src/unified-sequence-challenger-inference';

test('normalizes finite monotone five-bar neural fast-profit output', () => {
  const value = normalizeFastProfitShadowPrediction({
    contract_version: 'fast-profit-multitask-sequence-v1',
    cdf_hierarchy_contract_version: 'fast-profit-nested-cdf-hierarchy-v1',
    cdf_hierarchy_projection_applied: false,
    research_only: true,
    execution_allowed: false,
    target_cdf_1r: [.2, .4, .55, .62, .7],
    target_cdf_1p5r: [.1, .2, .3, .36, .4],
    target_cdf_2r: [.03, .08, .13, .18, .22],
    first_arrival_probabilities_1r: [.3, .2, .2, .15, .07, .08],
    first_arrival_probabilities_1p5r: [.6, .1, .1, .1, .06, .04],
    first_arrival_probabilities_2r: [.78, .03, .05, .05, .05, .04],
    event_probabilities: [.3, .25, .45],
    expected_bars_to_1r: 3.53,
    predicted_bars_to_1r: 0,
    predicted_fast_direction: 1,
    fast_direction_probabilities: [.25, .3, .45],
    tradeability_probability: .7,
    mfe_r: 1.4,
    mae_r: .35
  });
  assert.ok(value);
  assert.equal(value.predictedBarsTo1R, null);
  assert.equal(value.eventProbabilities.targetBeforeStop, .7);
  assert.deepEqual(value.fastDirectionProbabilities, {
    '-1': .25,
    '0': .3,
    '1': .45
  });
});

test('rejects malformed or non-monotone neural auxiliary probabilities', () => {
  const base = {
    contract_version: 'fast-profit-multitask-sequence-v1',
    cdf_hierarchy_contract_version: 'fast-profit-nested-cdf-hierarchy-v1',
    cdf_hierarchy_projection_applied: false,
    research_only: true,
    execution_allowed: false,
    target_cdf_1r: [.2, .4, .55, .62, .7],
    first_arrival_probabilities_1r: [.3, .2, .2, .15, .07, .08],
    event_probabilities: [.3, .25, .45],
    expected_bars_to_1r: 3.53,
    predicted_bars_to_1r: 0,
    predicted_fast_direction: 0,
    fast_direction_probabilities: [.25, .5, .25],
    tradeability_probability: .5
  };
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1r: [.2, .4, .3, .62, .7]
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    event_probabilities: [.5, .5, .5]
  }), null);
});

test('accepts coherent optional fast-profit target tiers', () => {
  const base = {
    contract_version: 'fast-profit-multitask-sequence-v1',
    cdf_hierarchy_contract_version: 'fast-profit-nested-cdf-hierarchy-v1',
    cdf_hierarchy_projection_applied: false,
    research_only: true,
    execution_allowed: false,
    target_cdf_1r: [.2, .4, .55, .62, .7],
    first_arrival_probabilities_1r: [.3, .2, .2, .15, .07, .08],
    event_probabilities: [.3, .25, .45],
    expected_bars_to_1r: 3.53,
    predicted_bars_to_1r: 0,
    predicted_fast_direction: 1,
    fast_direction_probabilities: [.25, .3, .45],
    tradeability_probability: .7
  };
  assert.ok(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1p5r: [.1, .2, .3, .36, .4],
    first_arrival_probabilities_1p5r: [.6, .1, .1, .1, .06, .04]
  }));
  assert.ok(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_2r: [.03, .08, .13, .18, .22],
    first_arrival_probabilities_2r: [.78, .03, .05, .05, .05, .04]
  }));
  assert.ok(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1p5r: [.2, .4, .55, .62, .7],
    first_arrival_probabilities_1p5r: [.3, .2, .2, .15, .07, .08]
  }));
});

test('rejects incoherent cross-tier fast-profit target probabilities', () => {
  const base = {
    contract_version: 'fast-profit-multitask-sequence-v1',
    cdf_hierarchy_contract_version: 'fast-profit-nested-cdf-hierarchy-v1',
    cdf_hierarchy_projection_applied: false,
    research_only: true,
    execution_allowed: false,
    target_cdf_1r: [.2, .4, .55, .62, .7],
    first_arrival_probabilities_1r: [.3, .2, .2, .15, .07, .08],
    event_probabilities: [.3, .25, .45],
    expected_bars_to_1r: 3.53,
    predicted_bars_to_1r: 0,
    predicted_fast_direction: 1,
    fast_direction_probabilities: [.25, .3, .45],
    tradeability_probability: .7
  };
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1p5r: [.1, .2, .56, .58, .6],
    first_arrival_probabilities_1p5r: [.4, .1, .1, .36, .02, .02]
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_2r: [.03, .08, .13, .63, .65],
    first_arrival_probabilities_2r: [.35, .03, .05, .05, .5, .02]
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1p5r: [.1, .2, .3, .36, .4],
    first_arrival_probabilities_1p5r: [.6, .1, .1, .1, .06, .04],
    target_cdf_2r: [.03, .08, .31, .32, .35],
    first_arrival_probabilities_2r: [.65, .03, .05, .23, .01, .03]
  }), null);
});

test('rejects internally inconsistent hierarchy metadata and derived outputs', () => {
  const base = {
    contract_version: 'fast-profit-multitask-sequence-v1',
    cdf_hierarchy_contract_version: 'fast-profit-nested-cdf-hierarchy-v1',
    cdf_hierarchy_projection_applied: true,
    research_only: true,
    execution_allowed: false,
    target_cdf_1r: [.2, .4, .55, .62, .7],
    first_arrival_probabilities_1r: [.3, .2, .2, .15, .07, .08],
    event_probabilities: [.3, .2625, .4375],
    expected_bars_to_1r: 3.53,
    predicted_bars_to_1r: 0,
    predicted_fast_direction: 1,
    fast_direction_probabilities: [.3, .2, .5],
    tradeability_probability: .7
  };
  assert.ok(normalizeFastProfitShadowPrediction(base));
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    cdf_hierarchy_contract_version: 'unknown-v2'
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    target_cdf_1r: [.2, .4, .54, .62, .7]
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    event_probabilities: [.29, .27, .44]
  }), null);
  assert.equal(normalizeFastProfitShadowPrediction({
    ...base,
    predicted_bars_to_1r: 2
  }), null);
});

const rows = (count = 64): Array<Record<string, unknown>> => {
  const start = new Date('2026-07-27T08:00:00.000Z').getTime();
  return Array.from({ length: count }, (_, index) => {
    const timestamp = new Date(start + index * 60_000).toISOString();
    return {
      symbol: 'EURUSD',
      timestamp,
      availableTime: timestamp,
      sequenceWindowId: 'eur-window:contiguous:0',
      features: [index / 100, 1]
    };
  });
};

const exactLabelContract = (horizonMinutes: number) => ({
  version: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  fillPolicy: 'next_m1_open_after_decision_v1',
  costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1',
  horizonMinutes,
  minimumRiskReward: 2
});

test('prepares exactly the latest 64xF contiguous window', () => {
  const sequence = prepareLatestInferenceSequence(rows(70), 2, 'EURUSD');
  assert.ok(sequence);
  assert.equal(sequence.features.length, 64);
  assert.equal(sequence.timestamps.length, 64);
  assert.equal(sequence.availableTimes.length, 64);
  assert.equal(new Set(sequence.windowIds).size, 1);
  assert.equal(sequence.timestamp, rows(70)[69]?.timestamp);
});

test('fails closed on gaps, window changes, future availability, or short input', () => {
  const gap = rows();
  gap[40] = {
    ...gap[40],
    timestamp: new Date(
      new Date(String(gap[40]?.timestamp)).getTime() + 60_000
    ).toISOString()
  };
  const boundary = rows();
  boundary[40] = {
    ...boundary[40],
    sequenceWindowId: 'new-window'
  };
  const future = rows();
  future[20] = {
    ...future[20],
    availableTime: new Date(
      new Date(String(future[20]?.timestamp)).getTime() + 1
    ).toISOString()
  };

  assert.equal(prepareLatestInferenceSequence(gap, 2, 'EURUSD'), null);
  assert.equal(prepareLatestInferenceSequence(boundary, 2, 'EURUSD'), null);
  assert.equal(prepareLatestInferenceSequence(future, 2, 'EURUSD'), null);
  assert.equal(prepareLatestInferenceSequence(rows(63), 2, 'EURUSD'), null);
});

test('only a coherent temporal-CNN candidate bundle is eligible for research inference', () => {
  const bundle = {
    bundleId: 'tcn-bundle',
    trainingSymbol: 'EURUSD',
    candidateShadow: true,
    executionEligible: false,
    requestedAlgorithm: 'temporal_cnn',
    heads: [5, 15, 30].map((horizon) => ({
      trainingSymbol: 'EURUSD',
      modelVersion: `tcn-${horizon}`,
      modelType: `unified_market_${horizon}m`,
      algorithm: 'temporal_cnn',
      architecture: 'causal_tcn_v1',
      bundleId: 'tcn-bundle',
      status: 'rejected',
      researchOnly: true,
      stateVersion: 'unified-market-v7',
      featureSetVersion: 'unified-market-v7',
      labelContract: exactLabelContract(horizon),
      executionEligible: false
    }))
  };
  assert.equal(sequenceBundleReady(bundle, 'temporal_cnn', 'EURUSD'), true);
  assert.equal(sequenceBundleReady(bundle, 'temporal_cnn', 'GBPUSD'), false);
  assert.equal(sequenceBundleReady({ ...bundle, executionEligible: true }), false);
  assert.equal(sequenceBundleReady({
    ...bundle,
    heads: bundle.heads.map((head) => ({ ...head, researchOnly: false }))
  }), false);
  assert.equal(sequenceBundleReady({
    ...bundle,
    heads: bundle.heads.map((head) => ({
      ...head,
      labelContract: { ...head.labelContract, costModel: 'wrong-cost' }
    }))
  }), false);
  assert.equal(sequenceBundleReady({
    ...bundle,
    heads: bundle.heads.map((head) => ({ ...head, algorithm: 'lightgbm' }))
  }), false);
});

test('PatchTST uses an exact registry filter and rejects a TCN bundle', () => {
  const bundle = {
    bundleId: 'patch-bundle',
    trainingSymbol: 'EURUSD',
    candidateShadow: true,
    executionEligible: false,
    requestedAlgorithm: 'patchtst',
    heads: [5, 15, 30].map((horizon) => ({
      trainingSymbol: 'EURUSD',
      modelVersion: `patch-${horizon}`,
      modelType: `unified_market_${horizon}m`,
      algorithm: 'patchtst',
      architecture: 'patchtst_lite_v1',
      bundleId: 'patch-bundle',
      status: 'trained',
      researchOnly: true,
      stateVersion: 'unified-market-v7',
      featureSetVersion: 'unified-market-v7',
      labelContract: exactLabelContract(horizon),
      executionEligible: false
    }))
  };
  assert.equal(sequenceBundleReady(bundle, 'patchtst'), true);
  assert.equal(sequenceBundleReady(bundle, 'temporal_cnn'), false);
  assert.equal(
    sequenceCandidateBundlePath('patchtst'),
    '/models/unified-market/latest-candidate-shadow-bundle?algorithm=patchtst'
  );
});

test('Causal SSM uses an exact fail-closed registry and artifact filter', () => {
  const bundle = {
    bundleId: 'causal-ssm-bundle',
    trainingSymbol: 'EURUSD',
    candidateShadow: true,
    executionEligible: false,
    requestedAlgorithm: 'causal_ssm',
    heads: [5, 15, 30].map((horizon) => ({
      trainingSymbol: 'EURUSD',
      modelVersion: `causal-ssm-${horizon}`,
      modelType: `unified_market_${horizon}m`,
      algorithm: 'causal_ssm',
      architecture: 'causal_ssm_v1',
      bundleId: 'causal-ssm-bundle',
      status: 'rejected',
      researchOnly: true,
      stateVersion: 'unified-market-v7',
      featureSetVersion: 'unified-market-v7',
      labelContract: exactLabelContract(horizon),
      executionEligible: false
    }))
  };
  assert.equal(sequenceBundleReady(bundle, 'causal_ssm'), true);
  assert.equal(sequenceBundleReady(bundle, 'temporal_cnn'), false);
  assert.equal(sequenceBundleReady({
    ...bundle,
    heads: bundle.heads.map((head) => ({
      ...head,
      architecture: 'mamba'
    }))
  }, 'causal_ssm'), false);
  assert.equal(
    sequenceCandidateBundlePath('causal_ssm'),
    '/models/unified-market/latest-candidate-shadow-bundle?algorithm=causal_ssm'
  );
});

test('sequence inference dedupe is bounded and market closure is waiting-safe', () => {
  const cache = new Map<string, string>();
  for (let index = 0; index < 5; index += 1) {
    recordSequenceInferenceDedupe(
      cache,
      `model-${index}:EURUSD`,
      new Date(index * 60_000).toISOString(),
      3
    );
  }
  assert.equal(cache.size, 3);
  assert.equal(cache.has('model-0:EURUSD'), false);
  assert.equal(cache.has('model-4:EURUSD'), true);
  assert.equal(
    sequenceMarketSessionClosed(
      new Date('2026-07-26T12:00:00.000Z').getTime()
    ),
    true
  );
});

test('sequence inference fails closed on reordered or unversioned features', () => {
  const contract = {
    featureSet: ['return_1m', 'atr_14'],
    featureSetVersion: 'unified-market-v7',
    stateVersion: 'unified-market-v7'
  };
  assert.equal(
    sequenceModelFeatureContractReady(
      contract,
      ['return_1m', 'atr_14']
    ),
    true
  );
  assert.equal(
    sequenceModelFeatureContractReady(
      contract,
      ['atr_14', 'return_1m']
    ),
    false
  );
  assert.equal(
    sequenceModelFeatureContractReady(
      { ...contract, featureSetVersion: null },
      ['return_1m', 'atr_14']
    ),
    false
  );
});
