import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { UnifiedDecisionSchema } from '../src/database/schemas';
import {
  buildUnifiedRlShadowFeedback,
  ModelRegistryController,
  ModelRegistryService,
  unifiedRlEntryReward
} from '../src/models/model-registry.module';

const policyVersion = 'rl-unified-v6-001';
const symbol = 'EURUSD';
const baseRow = (overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
  decisionKey: 'decision-1',
  policyVersion,
  action: 'target_long',
  decisionSymbol: symbol,
  experienceSymbol: symbol,
  marketReturn: .01,
  actualCostReturn: .001,
  totalCostReturn: .001,
  baselineReward: .009,
  maturedAt: new Date('2026-08-03T12:01:00.000Z'),
  closedAt: new Date('2026-08-03T12:01:00.000Z'),
  ...overrides
});

test('entry-flat RL reward treats flat actions as zero and opposite direction as cost-aware loss', () => {
  assert.equal(unifiedRlEntryReward('target_flat', -.02, .001), 0);
  assert.equal(unifiedRlEntryReward('hold', .02, .001), 0);
  assert.equal(unifiedRlEntryReward('reduce_half', .02, .001), 0);
  assert.equal(unifiedRlEntryReward('target_short', .01, .001), -.011);
  assert.ok(Math.abs((unifiedRlEntryReward('target_long', .01, .001) ?? 0) - .009) < 1e-12);
});

test('shadow score captures flat avoiding a loss, flat missing a win, and opposite direction', () => {
  const avoidsLoss = buildUnifiedRlShadowFeedback([
    baseRow({ action: 'target_flat', marketReturn: -.02, baselineReward: -.021 })
  ], policyVersion, symbol, 100) as Record<string, any>;
  assert.equal(avoidsLoss.meanPolicyReward, 0);
  assert.equal(avoidsLoss.meanAdvantage, .021);
  assert.equal(avoidsLoss.positiveAdvantageRate, 1);
  assert.equal(avoidsLoss.losses, 0);

  const missesWin = buildUnifiedRlShadowFeedback([
    baseRow({ action: 'target_flat', marketReturn: .02, baselineReward: .019 })
  ], policyVersion, symbol, 100) as Record<string, any>;
  assert.equal(missesWin.meanPolicyReward, 0);
  assert.equal(missesWin.meanAdvantage, -.019);
  assert.equal(missesWin.positiveAdvantageRate, 0);

  const opposite = buildUnifiedRlShadowFeedback([
    baseRow({ action: 'target_short', marketReturn: .01, baselineReward: .009 })
  ], policyVersion, symbol, 100) as Record<string, any>;
  assert.equal(opposite.meanPolicyReward, -.011);
  assert.equal(opposite.meanAdvantage, -.02);
  assert.equal(opposite.losses, 1);
});

test('shadow score isolates exact policy and symbol, de-duplicates decisions, and uses label time', () => {
  const latest = new Date('2026-08-03T12:05:00.000Z');
  const result = buildUnifiedRlShadowFeedback([
    baseRow(),
    baseRow({ maturedAt: latest, marketReturn: .02, baselineReward: .019 }),
    baseRow({ decisionKey: 'other-policy', policyVersion: 'rl-other-v1' }),
    baseRow({ decisionKey: 'other-symbol', decisionSymbol: 'XAUUSD', experienceSymbol: 'XAUUSD' }),
    baseRow({ decisionKey: 'missing-evidence', policyVersion: null })
  ], policyVersion, symbol, 100) as Record<string, any>;

  assert.equal(result.samples, 1);
  assert.equal(result.cumulativePolicyReward, .019);
  assert.equal(result.latestAvailableAt, latest.toISOString());
  assert.equal(result.insufficientSamples, true);
  assert.equal(result.stage, 'shadow');
});

test('empty exact-policy evidence returns a compact insufficient-sample response', () => {
  const result = buildUnifiedRlShadowFeedback([], policyVersion, symbol, 250) as Record<string, any>;
  assert.deepEqual(result, {
    policyVersion,
    symbol,
    windowLimit: 250,
    samples: 0,
    wins: 0,
    losses: 0,
    meanPolicyReward: 0,
    cumulativePolicyReward: 0,
    meanAdvantage: 0,
    positiveAdvantageRate: 0,
    maxDrawdown: 0,
    latestAvailableAt: null,
    stage: 'shadow',
    insufficientSamples: true,
    actualTradeSamples: 0,
    counterfactualSamples: 0,
    rewardSeries: [],
    sessionPerformance: []
  });
});

test('mature counterfactual opinions reward RL without requiring a forced Demo trade', () => {
  const result = buildUnifiedRlShadowFeedback([
    baseRow({
      baselineReward: null,
      baselineAction: 'no_trade',
      evidenceSource: 'mature_counterfactual',
      session: 'london'
    })
  ], policyVersion, symbol, 100) as Record<string, any>;

  assert.equal(result.samples, 1);
  assert.equal(result.actualTradeSamples, 0);
  assert.equal(result.counterfactualSamples, 1);
  assert.equal(result.meanPolicyReward, .009);
  assert.equal(result.meanAdvantage, .009);
  assert.equal(result.rewardSeries[0].source, 'mature_counterfactual');
  assert.equal(result.rewardSeries[0].action, 'target_long');
  assert.equal(result.sessionPerformance[0].session, 'london');
});

test('service uses one exact aggregate join and exposes no raw feature or artifact data', async () => {
  let aggregateCalls = 0;
  let pipeline: Array<Record<string, any>> = [];
  const unifiedDecisions = {
    aggregate: (value: Array<Record<string, any>>) => {
      aggregateCalls += 1;
      pipeline = value;
      return { exec: async () => [baseRow()] };
    }
  };
  const demoExperiences = { collection: { name: 'demoexperiences' } };
  const predictions = { collection: { name: 'modelpredictions' } };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    unifiedDecisions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    demoExperiences as never
  );

  const result = await service.unifiedRlShadowFeedback(policyVersion, 'eurusd', 50) as Record<string, any>;

  assert.equal(aggregateCalls, 1);
  assert.equal(pipeline[0].$match.symbol, symbol);
  assert.equal(pipeline[0].$match['rlPolicyEvidence.policyVersion'], policyVersion);
  const lookups = pipeline.filter((stage) => stage.$lookup).map((stage) => stage.$lookup);
  assert.equal(lookups[0].from, 'demoexperiences');
  assert.equal(lookups[1].from, 'modelpredictions');
  const maturityMatch = lookups[0].pipeline[0].$match;
  assert.equal(maturityMatch.strategy, 'unified_candidate');
  assert.equal(maturityMatch.executionStatus, 'closed');
  assert.equal(maturityMatch.maturity, 'mature');
  assert.equal(maturityMatch.trainingEligible, true);
  const predictionMatch = lookups[1].pipeline[0].$match;
  assert.equal(predictionMatch.horizon, '5m');
  assert.equal(predictionMatch['realizedOutcome.status'], 'labeled');
  assert.equal(result.samples, 1);
  assert.equal('features' in result, false);
  assert.equal('artifactPath' in result, false);
  await assert.rejects(
    service.unifiedRlShadowFeedback('rl*wildcard', symbol, 50),
    /RL_SHADOW_FEEDBACK_POLICY_VERSION_INVALID/
  );
});

test('shadow-feedback endpoint requires the internal secret', async () => {
  let requested: Record<string, unknown> | undefined;
  const registry = {
    unifiedRlShadowFeedback: async (requestedPolicy: string, requestedSymbol: string, limit: number) => {
      requested = { requestedPolicy, requestedSymbol, limit };
      return {};
    }
  };
  const controller = new ModelRegistryController(
    registry as never,
    { getOrThrow: () => 'test-secret' } as never
  );

  assert.throws(
    () => controller.rlShadowFeedback(policyVersion, symbol, '25', 'wrong-secret'),
    /INTERNAL_SECRET_REQUIRED/
  );
  await controller.rlShadowFeedback(policyVersion, symbol, '25', 'test-secret');
  assert.deepEqual(requested, { requestedPolicy: policyVersion, requestedSymbol: symbol, limit: 25 });
});

test('exact-current coordinator opinions endpoint requires the internal secret', async () => {
  let requested: Record<string, unknown> | undefined;
  const registry = {
    coordinatorExpertOpinions: async (requestedSymbol: string, timestamp: string) => {
      requested = { requestedSymbol, timestamp };
      return {};
    }
  };
  const controller = new ModelRegistryController(
    registry as never,
    { getOrThrow: () => 'test-secret' } as never
  );
  const timestamp = '2026-08-09T12:00:00.000Z';
  assert.throws(
    () => controller.coordinatorExpertOpinions('XAUUSD', timestamp, 'wrong-secret'),
    /INTERNAL_SECRET_REQUIRED/
  );
  await controller.coordinatorExpertOpinions('XAUUSD', timestamp, 'test-secret');
  assert.deepEqual(requested, { requestedSymbol: 'XAUUSD', timestamp });
});

test('historical prequential opinions endpoint is internal-only and preserves the bounded batch', async () => {
  let requested: Record<string, unknown> | undefined;
  const registry = {
    historicalPrequentialShadowOpinions: async (symbol: string, timestamps: string[]) => {
      requested = { symbol, timestamps };
      return {};
    }
  };
  const controller = new ModelRegistryController(
    registry as never,
    { getOrThrow: () => 'test-secret' } as never
  );
  const body = { symbol: 'XAUUSD', timestamps: ['2026-08-09T12:00:00.000Z'] };
  assert.throws(
    () => controller.historicalPrequentialShadowOpinions(body, 'wrong-secret'),
    /INTERNAL_SECRET_REQUIRED/
  );
  await controller.historicalPrequentialShadowOpinions(body, 'test-secret');
  assert.deepEqual(requested, body);
});

test('UnifiedDecision has a sparse compound policy-symbol-time feedback index', () => {
  const index = UnifiedDecisionSchema.indexes().find(([keys]) =>
    keys['rlPolicyEvidence.policyVersion'] === 1
    && keys.symbol === 1
    && keys.timestamp === -1
  );
  assert.ok(index);
  assert.equal(index[1]?.sparse, true);
});
