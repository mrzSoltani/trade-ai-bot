import assert from 'node:assert/strict';
import test from 'node:test';
import {
  analyticsSeriesSegments,
  analyticsSymbols,
  buildDecisionEconomicsPoints,
  buildHeadProbabilityPoints,
  buildHeadQualityPoints,
  buildOpportunityFunnel,
  buildRlActionDistribution,
  buildRlDecisionPoints,
  buildRlPolicyPoints,
  buildRlRewardTrajectory,
  buildRlSessionScores,
  buildTopBlockers,
  scopeAnalyticsToSymbol
} from '../lib/model-analytics-data';

const analytics: any = {
  sampleCount: 2,
  decisions: [
    {
      timestamp: '2026-08-03T12:00:00.000Z',
      symbol: 'EURUSD',
      action: 'no_trade',
      confidence: .2,
      edgeR: -.1,
      directionalMass: .2,
      conditionalConfidence: .55,
      executionCostR: .12,
      executionEligible: false,
      reasons: ['CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD'],
      heads: [{ horizonMinutes: 5, pUp: .1, pFlat: .8, pDown: .1 }],
      rl: { policyVersion: 'rl-M1-v1', effectiveWeight: 0, requestedWeight: 0, shadowFeedback: { samples: 2, meanAdvantage: -.01 } }
    },
    {
      timestamp: '2026-08-03T12:01:00.000Z',
      symbol: 'XAUUSD',
      action: 'buy',
      confidence: .6,
      edgeR: .3,
      directionalMass: .7,
      conditionalConfidence: .86,
      executionCostR: .08,
      executionEligible: true,
      reasons: [],
      heads: [{ horizonMinutes: 5, pUp: .65, pFlat: .25, pDown: .1 }],
      rl: { policyVersion: 'rl-M1-v1', effectiveWeight: .05, requestedWeight: .05, shadowFeedback: { samples: 30, meanAdvantage: .002 } }
    }
  ],
  blockerCounts: [
    { reason: 'EDGE_LOW', count: 9 },
    { reason: 'MASS_LOW', count: 12 }
  ]
};

test('symbol scoping prevents unrelated markets from looking like duplicate chart lines', () => {
  assert.deepEqual(analyticsSymbols(analytics), ['EURUSD', 'XAUUSD']);
  const scoped = scopeAnalyticsToSymbol(analytics, 'xauusd');
  assert.equal(scoped?.sampleCount, 1);
  assert.equal(scoped?.tradeActions, 1);
  assert.equal(scoped?.executableDecisions, 1);
  assert.equal(scoped?.decisions?.[0]?.symbol, 'XAUUSD');
  assert.deepEqual(scoped?.blockerCounts, []);
  assert.equal(buildHeadProbabilityPoints(scoped, 5).length, 1);
});

test('model analytics builds exact head, RL, funnel and blocker series without inventing values', () => {
  const heads = buildHeadProbabilityPoints(analytics, 5);
  const rl = buildRlDecisionPoints(analytics);
  const economics = buildDecisionEconomicsPoints(analytics);
  const funnel = buildOpportunityFunnel(analytics);
  const blockers = buildTopBlockers(analytics);
  assert.equal(heads.length, 2);
  assert.deepEqual(heads.map((point) => point.continuityKey), ['EURUSD', 'XAUUSD']);
  assert.deepEqual(heads[1]?.values, { up: .65, flat: .25, down: .1 });
  assert.equal(rl[0]?.values.effectiveWeight, 0);
  assert.equal(rl[1]?.values.feedbackSamples, 30);
  assert.deepEqual(
    analyticsSeriesSegments(rl, 'effectiveWeight').map((segment) => segment.map((node) => node.index)),
    [[0], [1]]
  );
  assert.deepEqual(economics[1]?.values, {
    confidence: .6,
    directionalMass: .7,
    conditionalConfidence: .86,
    edgeR: .3,
    executionCostR: .08
  });
  assert.deepEqual(funnel.map((item) => item.count), [2, 1, 1, 1, 1]);
  assert.deepEqual(blockers, [{ reason: 'MASS_LOW', count: 12 }, { reason: 'EDGE_LOW', count: 9 }]);
});

test('quality and RL policy history use only comparable M1 and finite OOS metrics', () => {
  const quality = buildHeadQualityPoints({
    points: [{
      bundleId: 'bundle-1',
      finishedAt: '2026-08-03T12:00:00.000Z',
      heads: [{ horizonMinutes: 15, quality: { testNetReturn: .01, stressNetReturn: .005, testSharpe: 1.2 } }]
    }]
  }, 15);
  const policies = buildRlPolicyPoints({
    models: [],
    trainingRuns: [],
    rlPolicies: [
      { policyVersion: 'rl-old-M15-v1', algorithm: 'ppo', status: 'rejected', evaluationMetrics: { validation_total_return: .9 }, autoDeployAllowed: false, createdAt: '2026-08-03T11:00:00.000Z' },
      { policyVersion: 'rl-legacy-M1-v1', algorithm: 'ppo', status: 'rejected', evaluationMetrics: { validation_total_return: -.01, stress_cost_total_return: -.02 }, autoDeployAllowed: false, createdAt: '2026-08-03T12:00:00.000Z' },
      { policyVersion: 'rl-new-M1-v2', algorithm: 'ppo', status: 'rejected', evaluationMetrics: {
        locked_holdout_evaluated: 1,
        selection_validation_total_return: .01,
        selection_validation_mean_sharpe: .4,
        selection_validation_number_of_trades: 25,
        selection_validation_max_drawdown: .03,
        locked_holdout_total_return: .008,
        locked_holdout_mean_sharpe: .35,
        locked_holdout_number_of_trades: 20,
        locked_holdout_max_drawdown: .04,
        locked_holdout_stress_total_return: .003
      }, autoDeployAllowed: false, createdAt: '2026-08-03T13:00:00.000Z' }
    ]
  });
  assert.equal(quality[0]?.values.sharpe, 1.2);
  assert.equal(policies.length, 2);
  assert.equal(policies[0]?.values.selectionValidationReturn, -.01);
  assert.equal(policies[0]?.values.lockedHoldoutReturn, null);
  assert.equal(policies[0]?.metadata?.legacyEvidence, true);
  assert.equal(policies[1]?.values.selectionValidationReturn, .01);
  assert.equal(policies[1]?.values.lockedHoldoutReturn, .008);
  assert.equal(policies[1]?.values.lockedHoldoutStressReturn, .003);
  assert.equal(policies[1]?.metadata?.independentLockedHoldout, true);
});

test('head quality keeps model families discontinuous and deduplicates the latest bundle', () => {
  const quality = buildHeadQualityPoints({
    points: [
      {
        bundleId: 'unified-patchtst-20270101',
        algorithm: 'patchtst',
        finishedAt: '2027-01-01T00:00:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'patchtst',
          modelVersion: 'patchtst-v1',
          quality: { testNetReturn: .04, stressNetReturn: .03, testSharpe: 1.4 }
        }]
      },
      {
        bundleId: 'unified-20261231-lightgbm',
        algorithm: 'lightgbm_hurdle',
        finishedAt: '2026-12-31T23:58:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'lightgbm_hurdle',
          modelVersion: 'lightgbm-v1',
          quality: { testNetReturn: .01, stressNetReturn: .005, testSharpe: 1.1 }
        }]
      },
      {
        bundleId: 'unified-neural-tabm-20270101',
        algorithm: 'neural_tabm_v1',
        finishedAt: '2027-01-01T00:01:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'tabm',
          modelVersion: 'tabm-v1',
          quality: { testNetReturn: .02, stressNetReturn: .01, testSharpe: 1.2 }
        }]
      },
      {
        bundleId: 'unified-tcn-20270101',
        algorithm: 'temporal_cnn',
        finishedAt: '2027-01-01T00:02:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'temporal_cnn',
          modelVersion: 'tcn-v1',
          quality: { testNetReturn: .03, stressNetReturn: .02, testSharpe: 1.3 }
        }]
      },
      {
        bundleId: 'unified-20270101-lightgbm-latest',
        algorithm: 'lightgbm',
        finishedAt: '2027-01-01T00:03:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'lightgbm',
          modelVersion: 'lightgbm-v2',
          quality: { testNetReturn: .05, stressNetReturn: .04, testSharpe: 1.5 }
        }]
      },
      {
        bundleId: 'unified-20270101-lightgbm-latest',
        algorithm: 'lightgbm',
        finishedAt: '2027-01-01T00:04:00.000Z',
        heads: [{
          horizonMinutes: 15,
          algorithm: 'lightgbm',
          modelVersion: 'lightgbm-v2',
          quality: { testNetReturn: .06, stressNetReturn: .045, testSharpe: 1.6 }
        }]
      }
    ]
  } as any, 15);

  assert.equal(quality.length, 5);
  assert.deepEqual(quality.map((point) => point.continuityKey), [
    'unified-head-lightgbm-15',
    'unified-head-patchtst-15',
    'unified-head-tabm-15',
    'unified-head-tcn-15',
    'unified-head-lightgbm-15'
  ]);
  assert.equal(quality.at(-1)?.values.testReturn, .06);
  assert.deepEqual(
    analyticsSeriesSegments(quality, 'testReturn').map((segment) => segment.map((node) => node.index)),
    [[0, 4], [1], [2], [3]]
  );
});

test('malformed analytics stays empty instead of emitting NaN chart points', () => {
  const malformed: any = { decisions: [{ timestamp: 'bad', heads: [{ horizonMinutes: 5, pUp: Number.NaN, pFlat: .5, pDown: .5 }] }] };
  assert.deepEqual(buildHeadProbabilityPoints(malformed, 5), []);
  assert.deepEqual(buildRlDecisionPoints(malformed), []);
});

test('independent RL evidence aggregates matured rewards, actions, and market sessions without forcing a trade', () => {
  const overview: any = {
    generatedAt: '2026-08-05T12:10:00.000Z',
    requestedPolicies: 2,
    availablePolicies: 2,
    feedback: [
      {
        policyVersion: 'rl-ppo-EURUSD-M1-v1',
        symbol: 'EURUSD',
        rewardSeries: [
          { availableAt: '2026-08-05T12:00:00.000Z', policyReward: .01, advantage: .005, action: 'target_long', source: 'mature_counterfactual', session: 'london' },
          { availableAt: '2026-08-05T12:02:00.000Z', policyReward: -.004, advantage: -.002, action: 'target_flat', source: 'mature_counterfactual', session: 'london' }
        ]
      },
      {
        policyVersion: 'rl-ppo-XAUUSD-M1-v1',
        symbol: 'XAUUSD',
        rewardSeries: [
          { availableAt: '2026-08-05T12:01:00.000Z', policyReward: .02, advantage: .01, action: 'target_short', source: 'closed_demo_trade', session: 'new_york' }
        ]
      }
    ]
  };
  const trajectory = buildRlRewardTrajectory(overview);
  const actions = buildRlActionDistribution(overview);
  const sessions = buildRlSessionScores(overview);

  assert.equal(trajectory.length, 3);
  assert.equal(trajectory[0]?.values.cumulativeReward, .01);
  assert.equal(trajectory[1]?.values.cumulativeReward, .02);
  assert.equal(trajectory[2]?.values.cumulativeReward, .006);
  assert.equal(trajectory[2]?.values.cumulativeAdvantage, .003);
  assert.deepEqual(trajectory.map((point) => point.continuityKey), [
    'EURUSD:rl-ppo-EURUSD-M1-v1',
    'XAUUSD:rl-ppo-XAUUSD-M1-v1',
    'EURUSD:rl-ppo-EURUSD-M1-v1'
  ]);
  assert.deepEqual(
    analyticsSeriesSegments(trajectory, 'cumulativeReward').map((segment) => segment.map((node) => node.index)),
    [[0, 2], [1]]
  );
  assert.deepEqual(actions.map((item) => [item.key, item.count]), [
    ['target_flat', 1],
    ['target_long', 1],
    ['target_short', 1]
  ]);
  assert.equal(sessions.find((item) => item.session === 'london')?.samples, 2);
  assert.equal(sessions.find((item) => item.session === 'new_york')?.positiveAdvantageRate, 1);
});

test('series continuity never joins symbols or RL policies and missing advantage remains unavailable', () => {
  const points = buildDecisionEconomicsPoints({
    decisions: [
      { timestamp: '2026-08-05T12:00:00.000Z', symbol: 'EURUSD', edgeR: .1 },
      { timestamp: '2026-08-05T12:01:00.000Z', symbol: 'XAUUSD', edgeR: .2 },
      { timestamp: '2026-08-05T12:02:00.000Z', symbol: 'EURUSD', edgeR: .3 }
    ]
  });
  assert.deepEqual(
    analyticsSeriesSegments(points, 'edgeR').map((segment) => segment.map((node) => node.index)),
    [[0, 2], [1]]
  );

  const sessions = buildRlSessionScores({
    feedback: [{
      symbol: 'EURUSD',
      policyVersion: 'rl-ppo-EURUSD-M1-v2',
      rewardSeries: [{
        availableAt: '2026-08-05T12:00:00.000Z',
        policyReward: .01,
        advantage: null,
        action: 'target_flat',
        source: 'mature_counterfactual',
        session: 'london'
      }]
    }]
  } as any);
  assert.equal(sessions[0]?.meanAdvantage, null);
  assert.equal(sessions[0]?.positiveAdvantageRate, null);
});

test('malformed RL shadow evidence is omitted instead of producing invalid chart coordinates', () => {
  const malformed: any = {
    feedback: [{ rewardSeries: [
      { availableAt: 'bad', policyReward: .1, advantage: .1 },
      { availableAt: '2026-08-05T12:00:00.000Z', policyReward: Number.NaN, advantage: .1 }
    ] }]
  };
  assert.deepEqual(buildRlRewardTrajectory(malformed), []);
  assert.deepEqual(buildRlActionDistribution(malformed), []);
  assert.deepEqual(buildRlSessionScores(malformed), []);
});
