import 'reflect-metadata';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import {
  buildUnifiedHybridPolicyStatus,
  expertRouterEvidenceWindow,
  ModelRegistryService,
  sanitizeExpertBlend,
  sanitizeUnifiedRlPolicyEvidence
} from '../src/models/model-registry.module';
import { UNIFIED_MARKET_FEATURE_NAMES } from '../src/research/multi-timeframe-state';

const featureNames = ['m1_return_1', 'm5_return_1'];
const featureSetHash = createHash('sha256')
  .update(JSON.stringify(featureNames))
  .digest('hex');

const validEvidence = () => ({
  schemaVersion: 'unified-rl-policy-evidence-v1',
  hybridPolicyVersion: 'hybrid-bundle-1',
  policyVersion: 'rl-ppo-unified-v1',
  algorithm: 'ppo',
  status: 'evaluated',
  stateVersion: 'unified-market-v6',
  featureSetVersion: 'unified-market-v6',
  featureCount: featureNames.length,
  featureSetHash,
  actionContractVersion: 'target-position-5-v1',
  action: 'target_long',
  actionIndex: 1,
  probabilities: {
    hold: .10,
    target_long: .55,
    target_short: .10,
    target_flat: .20,
    reduce_half: .05
  },
  baselineProbabilities: { buy: .5, flat: .3, sell: .2 },
  blendedProbabilities: { buy: .51, flat: .29, sell: .2 },
  confidence: .55,
  alignment: 'agree',
  contractMatched: true,
  compatibility: 'compatible',
  qualityGatePassed: true,
  influenceStage: 'progressive_blend',
  maximumWeight: .15,
  requestedWeight: .25,
  effectiveWeight: .20,
  advisoryOnly: true,
  executionAuthority: false,
  shadowFeedback: {
    samples: 150,
    wins: 84,
    losses: 60,
    meanPolicyReward: .001,
    cumulativePolicyReward: .15,
    meanAdvantage: .0002,
    positiveAdvantageRate: .56,
    maxDrawdown: .05,
    latestAvailableAt: '2026-08-03T12:00:00.000Z',
    stage: 'progressive_blend'
  },
  reasons: ['RL_POLICY_SHADOW_ADVISORY']
});

test('expert router evidence window cannot be starved by recent legacy feedback', () => {
  const now = Date.parse('2026-08-09T12:00:00.000Z');
  const window = expertRouterEvidenceWindow(now);
  assert.equal(window.windowDays, 31);
  assert.equal(window.hardLimit, 120_000);
  assert.equal(window.windowStart.toISOString(), '2026-07-09T12:00:00.000Z');
  assert.equal(window.query['realizedOutcome.status'], 'labeled');
  assert.equal(window.query['metadata.feedbackEligible'], true);
  assert.deepEqual(window.query['realizedOutcome.maturedAt'], {
    $gte: window.windowStart
  });
});

const expectedContract = {
  stateVersion: 'unified-market-v6',
  featureCount: featureNames.length,
  featureSetHash,
  demoInfluenceAllowed: true
};

test('compatible evaluated RL evidence stays bounded and never receives execution authority', () => {
  const result = sanitizeUnifiedRlPolicyEvidence(validEvidence(), expectedContract)!;

  assert.equal(result.contractMatched, true);
  assert.equal(result.effectiveWeight, .15);
  assert.equal(result.maximumEffectiveWeight, .15);
  assert.equal(result.demoOnly, true);
  assert.ok((result.reasons as string[]).includes('RL_POLICY_WEIGHT_CAPPED'));
  assert.equal(result.advisoryOnly, true);
  assert.equal(result.executionAuthority, false);
  assert.equal(result.action, 'target_long');
  assert.equal(result.actionIndex, 1);
  assert.deepEqual(Object.keys(result.probabilities as object).sort(), [
    'hold',
    'reduce_half',
    'target_flat',
    'target_long',
    'target_short'
  ]);
  assert.equal((result.shadowFeedback as Record<string, unknown>).samples, 150);
});

test('non-zero influence without mature shadow feedback fails closed but remains auditable', () => {
  const { shadowFeedback: _omitted, ...legacyEvidence } = validEvidence();
  const result = sanitizeUnifiedRlPolicyEvidence(legacyEvidence, expectedContract)!;

  assert.equal(result.contractMatched, false);
  assert.equal(result.effectiveWeight, 0);
  assert.equal('shadowFeedback' in result, false);
  assert.ok((result.reasons as string[]).includes('RL_POLICY_SHADOW_FEEDBACK_REQUIRED'));
});

test('malformed or underpowered shadow feedback cannot unlock a blend tier', () => {
  const malformed = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    shadowFeedback: { ...validEvidence().shadowFeedback, wins: 151 }
  }, expectedContract)!;
  assert.equal(malformed.effectiveWeight, 0);
  assert.equal('shadowFeedback' in malformed, false);
  assert.ok((malformed.reasons as string[]).includes('RL_POLICY_SHADOW_FEEDBACK_MALFORMED'));

  const underpowered = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    requestedWeight: .15,
    effectiveWeight: .15,
    shadowFeedback: {
      ...validEvidence().shadowFeedback,
      samples: 75,
      wins: 45,
      losses: 30,
      meanPolicyReward: .001,
      cumulativePolicyReward: .075,
      positiveAdvantageRate: .54,
      maxDrawdown: .07
    }
  }, expectedContract)!;
  assert.equal(underpowered.effectiveWeight, 0);
  assert.ok((underpowered.reasons as string[]).includes('RL_POLICY_SHADOW_FEEDBACK_TIER_NOT_MET'));
});

test('rejected or contract-mismatched RL evidence is retained for audit with zero influence', () => {
  const rejected = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    status: 'rejected',
    qualityGatePassed: false,
    compatibility: 'policy_rejected',
    requestedWeight: 1,
    effectiveWeight: 1,
    executionAuthority: true
  }, expectedContract)!;
  assert.equal(rejected.effectiveWeight, 0);
  assert.equal(rejected.executionAuthority, false);
  assert.ok((rejected.reasons as string[]).includes('RL_POLICY_REJECTED'));
  assert.ok((rejected.reasons as string[]).includes('RL_POLICY_WEIGHT_FORCED_ZERO'));

  const mismatch = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    stateVersion: 'legacy-state-v1',
    featureCount: 65,
    featureSetHash: 'a'.repeat(64),
    compatibility: 'mismatch',
    requestedWeight: .9,
    effectiveWeight: .9
  }, expectedContract)!;
  assert.equal(mismatch.contractMatched, false);
  assert.equal(mismatch.effectiveWeight, 0);
  assert.ok((mismatch.reasons as string[]).includes('RL_POLICY_STATE_MISMATCH'));
  assert.ok((mismatch.reasons as string[]).includes('RL_POLICY_FEATURE_CONTRACT_MISMATCH'));
});

test('malformed five-action probabilities and action index fail the hybrid contract closed', () => {
  const result = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    actionIndex: 2,
    probabilities: { target_long: 1 },
    requestedWeight: .5,
    effectiveWeight: .5
  }, expectedContract)!;

  assert.equal(result.contractMatched, false);
  assert.equal(result.effectiveWeight, 0);
  assert.equal(result.actionIndex, 1);
  assert.deepEqual(result.probabilities, {
    hold: 0,
    target_long: 1,
    target_short: 0,
    target_flat: 0,
    reduce_half: 0
  });
});

test('Unified decision persistence round-trips sanitized RL evidence in one journal record', async () => {
  let stored: Record<string, any> | undefined;
  const unifiedDecisions = {
    findOne: () => ({ lean: async () => null }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      stored = update.$setOnInsert;
      return { upsertedCount: 1, matchedCount: 0 };
    }
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    {} as never,
    unifiedDecisions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );
  const result = await service.recordUnifiedDecision({
    symbol: 'EURUSD',
    timestamp: '2026-08-03T12:00:00.000Z',
    bundleId: 'unified-bundle-1',
    decision: 'candidate_demo',
    action: 'buy',
    dominantDirection: 'buy',
    confidence: .6,
    edgeR: .2,
    newsBlackout: false,
    newsQuality: 'observed',
    newsScore: 0,
    newsConflict: false,
    calendarQuality: 'observed',
    heads: [],
    reasons: [],
    featureNames,
    features: [.01, .02],
    stateVersion: 'unified-market-v6',
    labelContractVersion: 'cost-aware-v1',
    rlPolicyEvidence: validEvidence(),
    factorCalibration: {
      schemaVersion: 'adaptive-factor-calibrator-v1',
      applied: true,
      reason: 'CALIBRATION_APPLIED',
      session: 'new_york',
      buyProbability: .62,
      sellProbability: .18,
      directionalMass: .80,
      rawConditionalBuy: .70,
      calibratedConditionalBuy: .775,
      conditionalShift: .075,
      evidenceSamples: 125,
      independentDays: 8,
      contributions: [{
        factor: 'momentumSupport',
        buyValue: .8,
        sellValue: -.8,
        evidenceScore: .2,
        reliability: .7,
        contribution: .12
      }]
    }
  } as never);

  assert.equal(result.recorded, true);
  assert.equal(stored?.rlPolicyEvidence.policyVersion, 'rl-ppo-unified-v1');
  assert.equal(stored?.rlPolicyEvidence.effectiveWeight, .15);
  assert.equal(stored?.rlPolicyEvidence.executionAuthority, false);
  assert.equal(stored?.decisionSchemaVersion, 'unified-decision-journal-v1');
  assert.equal(stored?.factorCalibration.session, 'new_york');
  assert.equal(stored?.factorCalibration.contributions[0].factor, 'momentumSupport');
});

test('compatible RL evidence has zero influence outside the verified Demo decision lane', () => {
  const result = sanitizeUnifiedRlPolicyEvidence(validEvidence(), {
    ...expectedContract,
    demoInfluenceAllowed: false
  })!;

  assert.equal(result.contractMatched, true);
  assert.equal(result.effectiveWeight, 0);
  assert.equal(result.executionAuthority, false);
  assert.ok((result.reasons as string[]).includes('RL_POLICY_DEMO_INFLUENCE_NOT_ALLOWED'));
});

test('malformed progressive weights are rejected to zero without losing audit evidence', () => {
  const result = sanitizeUnifiedRlPolicyEvidence({
    ...validEvidence(),
    requestedWeight: 'high',
    effectiveWeight: Number.NaN
  }, expectedContract)!;

  assert.equal(result.contractMatched, true);
  assert.equal(result.requestedWeight, 0);
  assert.equal(result.effectiveWeight, 0);
  assert.ok((result.reasons as string[]).includes('RL_POLICY_WEIGHT_MALFORMED'));
});

test('bounded expert blend persists real Demo influence without granting execution authority', () => {
  const timestamp = new Date('2026-08-09T12:00:00.000Z');
  const result = sanitizeExpertBlend({
    schemaVersion: 'bounded-demo-expert-blend-v1',
    contractVersion: 'bounded-demo-expert-blend-v1',
    timestamp: timestamp.toISOString(),
    demoOnly: true,
    singleCoordinator: true,
    executionAuthority: false,
    applied: true,
    baseline: {
      probabilities: { buy: .55, flat: .25, sell: .20 },
      action: 'buy',
      edgeR: .2
    },
    final: {
      probabilities: { buy: .58, flat: .23, sell: .19 },
      action: 'buy',
      edgeR: .24
    },
    totalWeight: .05,
    effectiveExternalWeight: .05,
    disagreement: .12,
    changedAction: false,
    abstain: false,
    sourceModelVersions: ['tabm-v1'],
    perHorizon: [{
      horizon: '5m',
      totalWeight: .05,
      experts: [{
        expertId: 'tabm',
        algorithm: 'tabm',
        modelVersion: 'tabm-v1',
        rawProbabilities: { buy: .70, flat: .20, sell: .10 },
        routerWeight: .05,
        effectiveWeight: .05,
        evidence: {
          status: 'bounded_demo_cold_start',
          maturePredictions: 20,
          activePredictions: 10,
          independentDays: 3,
          activeHitRate: .60,
          netDirectionalReturn: .01,
          lastEvidenceAt: '2026-08-09T11:55:00.000Z',
          reasons: ['EVIDENCE_PASSED']
        }
      }]
    }]
  }, { timestamp, demoInfluenceAllowed: true }) as Record<string, any>;
  assert.equal(result.applied, true);
  assert.equal(result.executionAuthority, false);
  assert.equal(result.effectiveExternalWeight, .05);
  assert.equal(result.perHorizon[0].experts[0].effectiveWeight, .05);
  assert.deepEqual(result.sourceModelVersions, ['tabm-v1']);
});

test('malformed or non-Demo expert blend is retained with all influence forced to zero', () => {
  const timestamp = new Date('2026-08-09T12:00:00.000Z');
  const result = sanitizeExpertBlend({
    contractVersion: 'bounded-demo-expert-blend-v1',
    timestamp: timestamp.toISOString(),
    demoOnly: true,
    singleCoordinator: true,
    executionAuthority: false,
    applied: true,
    baseline: { probabilities: { buy: .5, flat: .3, sell: .2 }, action: 'buy', edgeR: .1 },
    final: { probabilities: { buy: .6, flat: .2, sell: .2 }, action: 'buy', edgeR: .2 },
    totalWeight: .20,
    effectiveExternalWeight: .20,
    perHorizon: []
  }, { timestamp, demoInfluenceAllowed: false }) as Record<string, any>;
  assert.equal(result.applied, false);
  assert.equal(result.totalWeight, 0);
  assert.equal(result.effectiveExternalWeight, 0);
  assert.ok(result.reasons.includes('EXPERT_BLEND_WEIGHT_CONTRACT_MISMATCH'));
  assert.ok(result.reasons.includes('EXPERT_BLEND_DEMO_INFLUENCE_NOT_ALLOWED'));
});

test('RL policy selection applies the requested symbol to evaluated policies', async () => {
  let query: Record<string, unknown> | undefined;
  const policies = {
    findOne: (value: Record<string, unknown>) => {
      query = value;
      return {
        sort: () => ({
          lean: async () => ({
            policyVersion: 'rl-xauusd-v1',
            algorithm: 'ppo',
            status: 'evaluated',
            trainingConfig: { symbol: 'XAUUSD' }
          })
        })
      };
    }
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    policies as never,
    {} as never,
    {} as never
  );

  const selected = await service.latestRlPolicy(true, false, 'xauusd');

  assert.equal(query?.['trainingConfig.symbol'], 'XAUUSD');
  assert.equal(selected?.policyVersion, 'rl-xauusd-v1');
});

test('RL policy selection filters exact inference contract before rejected exploration fallback', async () => {
  const observed: Record<string, unknown>[] = [];
  const compatible = {
    policyVersion: 'compatible-m1-rejected',
    algorithm: 'ppo',
    status: 'rejected',
    trainingConfig: {
      symbol: 'EURUSD',
      timeframe: 'M1',
      stateVersion: 'unified-market-v6',
      featureCount: 232,
      featureSetHash: 'a'.repeat(64),
      labelContractVersion: 'label-v3',
      costModelVersion: 'cost-v1',
      policyContractVersion: 'unified-rl-entry-policy-v1',
      actionContractVersion: 'target-position-5-v1',
      rewardContractVersion: 'net-return-dd-turnover-v1',
      demoRewardDetailContractVersion: 'unified-demo-fast-profit-target-and-explicit-weight-v3',
      temporalSplitContractVersion: 'chronological-source-window-purged-locked-holdout-v2'
    },
    evaluationMetrics: {
      locked_holdout_evaluated: 1,
      selection_validation_max_drawdown: .02,
      selection_walk_forward_max_drawdown: .03,
      locked_holdout_max_drawdown: .04,
      locked_holdout_stress_max_drawdown: .05,
      selection_validation_total_return: .01,
      selection_walk_forward_mean_return: .005,
      locked_holdout_total_return: .004,
      locked_holdout_stress_total_return: .002
    }
  };
  const policies = {
    findOne: (query: Record<string, unknown>) => {
      observed.push(query);
      return { sort: () => ({ lean: async () => null }) };
    },
    find: (query: Record<string, unknown>) => {
      observed.push(query);
      return {
        sort: () => ({
          limit: () => ({ lean: async () => [compatible] })
        })
      };
    }
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    policies as never,
    {} as never,
    {} as never
  );
  const contract = compatible.trainingConfig;
  const selected = await service.latestRlPolicy(true, true, 'EURUSD', contract);
  assert.equal(selected?.policyVersion, 'compatible-m1-rejected');
  assert.equal(observed[0]?.['trainingConfig.timeframe'], 'M1');
  assert.equal(observed[0]?.['trainingConfig.featureCount'], 232);
  assert.equal(observed[1]?.['trainingConfig.demoRewardDetailContractVersion'],
    'unified-demo-fast-profit-target-and-explicit-weight-v3');
  assert.equal(observed[1]?.['trainingConfig.temporalSplitContractVersion'],
    'chronological-source-window-purged-locked-holdout-v2');
});

test('hybrid status exposes one coordinator and rejects the legacy 65-feature PPO contract', () => {
  const legacy = buildUnifiedHybridPolicyStatus([{
    policyVersion: 'legacy-rl-65',
    algorithm: 'ppo',
    status: 'evaluated',
    trainingConfig: {
      symbol: 'EURUSD',
      timeframe: 'M15',
      featureCount: 65,
      featureNames: Array.from({ length: 65 }, (_, index) => `legacy_${index}`)
    },
    evaluationMetrics: { quality_gate_passed: 1 }
  }]) as Record<string, any>;

  assert.equal(legacy.singleCoordinator, true);
  assert.equal(legacy.independentRlExecutor, false);
  assert.equal(legacy.executionAuthority, false);
  assert.equal(legacy.latestPolicy.compatible, false);
  assert.equal(legacy.compatiblePolicy, null);
  assert.ok(legacy.latestPolicy.compatibilityReasons.includes('RL_POLICY_STATE_MISMATCH'));
  assert.ok(legacy.latestPolicy.compatibilityReasons.includes('RL_POLICY_FEATURE_CONTRACT_MISMATCH'));
});

test('hybrid status selects only a quality-passed exact Unified-v7 policy as compatible', () => {
  const result = buildUnifiedHybridPolicyStatus([
    {
      policyVersion: 'newer-mismatch',
      algorithm: 'ppo',
      status: 'evaluated',
      createdAt: '2026-08-03T12:01:00.000Z',
      trainingConfig: { featureCount: 65, featureNames: ['legacy'] },
      qualityGate: { passed: true }
    },
    {
      policyVersion: 'unified-rl-v7',
      algorithm: 'ppo',
      status: 'evaluated',
      createdAt: '2026-08-03T12:00:00.000Z',
      trainingConfig: {
        symbol: 'EURUSD',
        timeframe: 'M1',
        stateVersion: 'unified-market-v7',
        featureSetVersion: 'unified-market-v7',
        featureCount: UNIFIED_MARKET_FEATURE_NAMES.length,
        featureNames: [...UNIFIED_MARKET_FEATURE_NAMES],
        temporalSplitContractVersion: 'chronological-source-window-purged-locked-holdout-v2'
      },
      qualityGate: { passed: true }
    }
  ]) as Record<string, any>;

  assert.equal(result.latestPolicy.policyVersion, 'newer-mismatch');
  assert.equal(result.compatiblePolicy.policyVersion, 'unified-rl-v7');
  assert.equal(result.compatiblePolicy.contractMatched, true);
  assert.equal(result.compatiblePolicy.qualityGatePassed, true);
  assert.equal(result.executionAuthority, false);
});
