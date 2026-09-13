import assert from 'node:assert/strict';
import test from 'node:test';
import {
  blendUnifiedRlProbabilities,
  capUnifiedRlEvidenceToSharedAdvisoryBudget,
  clearUnifiedRlFeedbackCacheForTests,
  evaluateUnifiedRlCritic,
  unifiedRlFeatureSetHash,
  unifiedRlPolicyLookupQuery,
  unifiedSharedAdvisoryBudget
} from '../src/unified-rl-critic';

const featureNames = ['m1_return_1', 'calendar_surprise'];
const input = {
  symbol: 'EURUSD',
  stateVersion: 'unified-market-v6',
  featureNames,
  features: [.01, -.2],
  baseDirection: 'buy' as const,
  baselineProbabilities: { buy: .42, flat: .40, sell: .18 },
  demoCandidate: true,
  transactionCost: .0001,
  labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1'
};

const policy = (status: 'evaluated' | 'rejected' = 'evaluated') => ({
  policyVersion: `policy-${status}`,
  algorithm: 'ppo',
  status,
  trainingConfig: {
    symbol: 'EURUSD',
    timeframe: 'M1',
    featureCount: featureNames.length,
    featureNames,
    policyContractVersion: 'unified-rl-entry-policy-v1',
    stateVersion: input.stateVersion,
    labelContractVersion: input.labelContractVersion,
    costModelVersion: input.costModelVersion,
    actionContractVersion: 'target-position-5-v1',
    rewardContractVersion: 'net-return-dd-turnover-v1',
    demoRewardDetailContractVersion: 'unified-demo-fast-profit-target-and-explicit-weight-v3',
    temporalSplitContractVersion: 'chronological-source-window-purged-locked-holdout-v2',
    featureSetHash: unifiedRlFeatureSetHash(featureNames),
    datasetLineage: 'a'.repeat(64)
  }
});

const envelope = (data: unknown): Response => new Response(JSON.stringify({
  success: true,
  data,
  error: null
}), { status: 200, headers: { 'content-type': 'application/json' } });

test('external experts and RL share one 15% advisory budget', () => {
  const saturated = unifiedSharedAdvisoryBudget(.15, .15);
  assert.equal(saturated.rlEffectiveContribution, 0);
  assert.equal(saturated.combinedAdvisoryWeight, .15);
  assert.equal(saturated.coordinatorBaselineResidual, .85);

  const shared = unifiedSharedAdvisoryBudget(.06, .15);
  assert.ok(Math.abs(shared.rlMaximumSequentialWeight - (.09 / .94)) < 1e-12);
  assert.ok(shared.combinedAdvisoryWeight <= .15 + 1e-12);
  assert.ok(shared.coordinatorBaselineResidual >= .85 - 1e-12);
  assert.ok(Math.abs(
    shared.externalEffectiveContribution
      + shared.rlEffectiveContribution
      + shared.coordinatorBaselineResidual
      - 1
  ) < 1e-12);
});

const feedback = (samples = 30) => ({
  policyVersion: 'policy-evaluated',
  symbol: 'EURUSD',
  windowLimit: 1_000,
  samples,
  wins: Math.ceil(samples * .55),
  losses: Math.floor(samples * .45),
  meanPolicyReward: .001,
  cumulativePolicyReward: samples * .001,
  meanAdvantage: .0002,
  positiveAdvantageRate: .55,
  maxDrawdown: .05,
  latestAvailableAt: '2026-08-03T12:00:00.000Z',
  stage: 'bootstrap_blend',
  insufficientSamples: samples < 30
});

test('RL policy lookup sends the complete current coordinator contract', () => {
  const query = unifiedRlPolicyLookupQuery(input);
  assert.equal(query.get('symbol'), 'EURUSD');
  assert.equal(query.get('timeframe'), 'M1');
  assert.equal(query.get('stateVersion'), input.stateVersion);
  assert.equal(query.get('featureCount'), String(featureNames.length));
  assert.equal(query.get('featureSetHash'), unifiedRlFeatureSetHash(featureNames));
  assert.equal(query.get('labelContractVersion'), input.labelContractVersion);
  assert.equal(query.get('costModelVersion'), input.costModelVersion);
  assert.equal(query.get('policyContractVersion'), 'unified-rl-entry-policy-v1');
  assert.equal(query.get('actionContractVersion'), 'target-position-5-v1');
  assert.equal(query.get('rewardContractVersion'), 'net-return-dd-turnover-v1');
  assert.equal(
    query.get('demoRewardDetailContractVersion'),
    'unified-demo-fast-profit-target-and-explicit-weight-v3'
  );
  assert.equal(
    query.get('temporalSplitContractVersion'),
    'chronological-source-window-purged-locked-holdout-v2'
  );
});

test('Unified RL critic fails open with weight zero when no policy exists', async () => {
  clearUnifiedRlFeedbackCacheForTests();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => envelope(null)) as typeof fetch;
  try {
    const evidence = await evaluateUnifiedRlCritic(input);
    assert.equal(evidence.compatibility, 'unavailable');
    assert.equal(evidence.effectiveWeight, 0);
    assert.equal(evidence.executionAuthority, false);
    assert.deepEqual(evidence.reasons, ['RL_POLICY_UNAVAILABLE']);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('Unified RL critic rejects a symbol/feature contract mismatch without calling predict', async () => {
  clearUnifiedRlFeedbackCacheForTests();
  const originalFetch = globalThis.fetch;
  let predictionCalls = 0;
  globalThis.fetch = (async (request: string | URL | Request) => {
    const url = String(request);
    if (url.includes('/models/rl/latest')) {
      const mismatched = policy();
      mismatched.trainingConfig.symbol = 'GBPUSD';
      return envelope(mismatched);
    }
    predictionCalls += 1;
    throw new Error('predict must not be called');
  }) as typeof fetch;
  try {
    const evidence = await evaluateUnifiedRlCritic(input);
    assert.equal(evidence.compatibility, 'mismatch');
    assert.equal(evidence.contractMatched, false);
    assert.equal(evidence.effectiveWeight, 0);
    assert.equal(predictionCalls, 0);
    assert.ok(evidence.reasons.includes('RL_POLICY_SYMBOL_MISMATCH'));
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('rejected compatible RL policy is recorded as shadow evidence and never influences execution', async () => {
  clearUnifiedRlFeedbackCacheForTests();
  const originalFetch = globalThis.fetch;
  let exploration: unknown;
  globalThis.fetch = (async (request: string | URL | Request, init?: RequestInit) => {
    const url = String(request);
    if (url.includes('/models/rl/latest')) return envelope(policy('rejected'));
    exploration = JSON.parse(String(init?.body ?? '{}')).exploration;
    return new Response(JSON.stringify({
      policy_version: 'policy-rejected',
      algorithm: 'ppo',
      action: 1,
      action_name: 'target_long',
      confidence: .6,
      probabilities: {
        hold: .1,
        target_long: .6,
        target_short: .1,
        target_flat: .1,
        reduce_half: .1
      },
      status: 'rejected'
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  try {
    const evidence = await evaluateUnifiedRlCritic(input);
    assert.equal(exploration, true);
    assert.equal(evidence.compatibility, 'compatible');
    assert.equal(evidence.contractMatched, true);
    assert.equal(evidence.qualityGatePassed, false);
    assert.equal(evidence.alignment, 'agree');
    assert.equal(evidence.requestedWeight, 0);
    assert.equal(evidence.effectiveWeight, 0);
    assert.equal(evidence.advisoryOnly, true);
    assert.equal(evidence.executionAuthority, false);
    assert.ok(evidence.reasons.includes('RL_POLICY_REJECTED_SHADOW_ONLY'));
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('quality-passed compatible RL policy receives weight only after mature positive feedback', async () => {
  clearUnifiedRlFeedbackCacheForTests();
  const originalFetch = globalThis.fetch;
  let feedbackCalls = 0;
  globalThis.fetch = (async (request: string | URL | Request) => {
    const url = String(request);
    if (url.includes('/models/rl/latest')) return envelope(policy('evaluated'));
    if (url.includes('/models/rl/shadow-feedback')) {
      feedbackCalls += 1;
      return envelope(feedback());
    }
    return new Response(JSON.stringify({
      policy_version: 'policy-evaluated',
      algorithm: 'ppo',
      action: 2,
      action_name: 'target_short',
      confidence: .7,
      probabilities: {
        hold: .05,
        target_long: .1,
        target_short: .7,
        target_flat: .1,
        reduce_half: .05
      },
      status: 'evaluated'
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  try {
    const evidence = await evaluateUnifiedRlCritic(input);
    assert.equal(evidence.qualityGatePassed, true);
    assert.equal(evidence.alignment, 'conflict');
    assert.equal(evidence.influenceStage, 'bootstrap_blend');
    assert.equal(evidence.effectiveWeight, .05);
    assert.equal(evidence.maximumWeight, .15);
    assert.ok(evidence.reasons.includes('RL_SHADOW_FEEDBACK_BOOTSTRAP_THRESHOLD_PASSED'));
    assert.ok(evidence.reasons.includes('RL_ENTRY_CRITIC_EXIT_OUTCOME_REWARD_CONTRACT_MATCHED'));
    assert.equal(evidence.shadowFeedback.samples, 30);
    assert.equal(evidence.shadowFeedback.stage, 'bootstrap_blend');
    assert.deepEqual(evidence.baselineProbabilities, input.baselineProbabilities);
    assert.notDeepEqual(evidence.blendedProbabilities, input.baselineProbabilities);
    assert.equal(
      Object.values(evidence.probabilities).reduce((sum, value) => sum + value, 0),
      1
    );
    const capped = capUnifiedRlEvidenceToSharedAdvisoryBudget(evidence, .12);
    assert.ok(capped.budget.combinedAdvisoryWeight <= .15 + 1e-12);
    assert.ok(capped.budget.coordinatorBaselineResidual >= .85 - 1e-12);
    assert.equal(capped.budget.rlUncappedEffectiveWeight, .05);
    assert.ok(capped.evidence.effectiveWeight < .05);
    assert.ok(capped.evidence.reasons.includes(
      'RL_WEIGHT_REDUCED_BY_SHARED_EXPERT_RL_BUDGET'
    ));
    const nonDemo = await evaluateUnifiedRlCritic({ ...input, demoCandidate: false });
    assert.equal(nonDemo.effectiveWeight, 0);
    assert.equal(nonDemo.influenceStage, 'shadow');
    assert.ok(nonDemo.reasons.includes('RL_POLICY_NON_DEMO_SHADOW_ONLY'));
    assert.equal(feedbackCalls, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('mature feedback keeps RL shadow below 30 samples and progressively raises or degrades weight', async () => {
  const originalFetch = globalThis.fetch;
  const run = async (value: ReturnType<typeof feedback>) => {
    clearUnifiedRlFeedbackCacheForTests();
    globalThis.fetch = (async (request: string | URL | Request) => {
      const url = String(request);
      if (url.includes('/models/rl/latest')) return envelope(policy('evaluated'));
      if (url.includes('/models/rl/shadow-feedback')) return envelope(value);
      return new Response(JSON.stringify({
        policy_version: 'policy-evaluated',
        algorithm: 'ppo',
        action: 1,
        action_name: 'target_long',
        confidence: .7,
        probabilities: {
          hold: .05,
          target_long: .7,
          target_short: .1,
          target_flat: .1,
          reduce_half: .05
        },
        status: 'evaluated'
      }), { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch;
    return evaluateUnifiedRlCritic(input);
  };
  try {
    const shadow = await run(feedback(29));
    assert.equal(shadow.effectiveWeight, 0);
    assert.equal(shadow.influenceStage, 'shadow');
    assert.ok(shadow.reasons.includes('RL_SHADOW_FEEDBACK_INSUFFICIENT_MATURE_SAMPLES'));

    const progressive = await run({ ...feedback(80), maxDrawdown: .07 });
    assert.equal(progressive.effectiveWeight, .10);
    assert.equal(progressive.influenceStage, 'progressive_blend');

    const maximum = await run({ ...feedback(160), maxDrawdown: .05 });
    assert.equal(maximum.effectiveWeight, .15);

    const degraded = await run({
      ...feedback(160),
      positiveAdvantageRate: .51,
      maxDrawdown: .09
    });
    assert.equal(degraded.effectiveWeight, .05);
    assert.equal(degraded.influenceStage, 'bootstrap_blend');
    assert.ok(degraded.reasons.includes('RL_SHADOW_FEEDBACK_MAX_WEIGHT_THRESHOLD_NOT_MET_STEP_DOWN'));

    const negative = await run({ ...feedback(160), meanPolicyReward: -.001 });
    assert.equal(negative.effectiveWeight, 0);
    assert.equal(negative.influenceStage, 'shadow');
  } finally {
    globalThis.fetch = originalFetch;
    clearUnifiedRlFeedbackCacheForTests();
  }
});

test('three-class RL blend is deterministic, normalized, capped, and never selects a direction itself', () => {
  const baseline = { buy: .4, flat: .4, sell: .2 };
  const policy = {
    hold: .1,
    target_long: .7,
    target_short: .05,
    target_flat: .1,
    reduce_half: .05
  };
  const blended = blendUnifiedRlProbabilities(baseline, policy, .90, .15);
  assert.ok(Math.abs(blended.buy - .445) < 1e-12);
  assert.ok(Math.abs(blended.flat - .3775) < 1e-12);
  assert.ok(Math.abs(blended.sell - .1775) < 1e-12);
  assert.ok(Math.abs(blended.buy + blended.flat + blended.sell - 1) < 1e-12);
});
