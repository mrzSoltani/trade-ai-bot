import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildOfflineRlTerminalTransitions,
  OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
  type UnifiedRlTrainingDataset
} from '../src/rl-training';

const dataset = (): UnifiedRlTrainingDataset => ({
  datasetVersion: 'dataset-v1',
  manifestId: 'manifest-v1',
  featureSetVersion: 'unified-market-v6',
  costModelVersion: 'cost-v1',
  labelContractVersion: 'label-v1',
  featureNames: ['feature_a', 'feature_b'],
  marketStructureFeatureNames: [],
  metadata: {},
  rows: Array.from({ length: 12 }, (_, index) => ({
    timestamp: new Date(Date.parse('2026-08-01T10:00:00.000Z') + index * 60_000).toISOString(),
    symbol: 'XAUUSD',
    price: 3_300 + index,
    features: [index, index + .5],
    label: 0 as const,
    returnValue: 0,
    longReturn: 0,
    shortReturn: 0,
    transactionCost: .0001,
    impulseLabel: null,
    impulseDirection: null,
    impulseBarsToTarget: null,
    impulseBarsTo1R: null,
    impulseBarsTo1p5R: null,
    impulseBarsTo2R: null,
    impulseTargetRPerBar: null,
    impulseTargetRiskReward: null,
    impulseTier: null,
    impulseStrength: null,
    fastProfitBucket: null,
    impulseMaxFavorableMove5mPrice: null,
    impulseMaxAdverseMove5mPrice: null,
    impulseMaxFavorableMove5mR: null,
    impulseMaxAdverseMove5mR: null,
    xauSixDollarLabel: null,
    xauSixDollarDirection: null,
    xauSixDollarBarsToTarget: null,
    xauSixDollarThresholdPrice: null,
    impulseMaturityAt: null,
    impulseDefinitionVersion: null
  }))
});

const experience = (overrides: Record<string, unknown> = {}) => ({
  signalId: 'signal-1',
  strategy: 'unified_candidate',
  modelVersion: 'unified-v1',
  symbol: 'XAUUSD',
  timeframe: 'M1',
  timestamp: '2026-08-01T10:00:00.000Z',
  decisionTimestamp: '2026-08-01T10:00:00.000Z',
  stateTimestamp: '2026-08-01T10:00:00.000Z',
  labelAvailableAt: '2026-08-01T10:02:31.000Z',
  featureNames: ['feature_a', 'feature_b'],
  features: [.1, .2],
  rawPrediction: 1,
  executedAction: 1,
  probabilities: { '-1': .2, '0': .1, '1': .7 },
  confidence: .7,
  entryPrice: 3_300,
  exitPrice: 3_303,
  rewardReturn: .0008,
  estimatedCostReturn: .0001,
  actualCostReturn: .00012,
  labelDirection: 1,
  closedAt: '2026-08-01T10:02:30.000Z',
  maturedAt: '2026-08-01T10:02:31.000Z',
  ...overrides
});

test('offline collector reconstructs a PIT terminal next-state without inventing a trajectory', () => {
  const result = buildOfflineRlTerminalTransitions(
    dataset(),
    [experience()] as never,
    'XAUUSD'
  );
  assert.equal(result.transitions.length, 1);
  const transition = result.transitions[0]!;
  assert.equal(transition.action, 1);
  assert.equal(transition.behavior_probability, .7);
  assert.equal(transition.done, true);
  assert.equal(transition.next_state_timestamp, '2026-08-01T10:03:00.000Z');
  assert.equal(transition.label_available_at, transition.next_state_timestamp);
  assert.deepEqual(transition.next_state, [3, 3.5]);
  assert.equal(result.diagnostics.acceptedTransitions, 1);
  assert.equal(result.datasetLineage.length, 64);
  assert.equal(OFFLINE_RL_TRANSITION_CONTRACT_VERSION, 'pit-terminal-demo-trade-transition-v1');
});

test('offline collector fails closed when logged propensity or post-close state is absent', () => {
  const missingProbability = experience({
    signalId: 'missing-probability',
    probabilities: undefined
  });
  const missingNextState = experience({
    signalId: 'missing-next',
    closedAt: '2026-08-01T10:30:00.000Z',
    labelAvailableAt: '2026-08-01T10:30:01.000Z',
    maturedAt: '2026-08-01T10:30:01.000Z'
  });
  const result = buildOfflineRlTerminalTransitions(
    dataset(),
    [missingProbability, missingNextState] as never,
    'XAUUSD'
  );
  assert.equal(result.transitions.length, 0);
  assert.equal(result.diagnostics.missingLoggedBehaviorProbability, 1);
  assert.equal(result.diagnostics.missingNextState, 1);
});

test('offline transition lineage changes when factual transition identity changes', () => {
  const first = buildOfflineRlTerminalTransitions(
    dataset(),
    [experience()] as never,
    'XAUUSD'
  );
  const second = buildOfflineRlTerminalTransitions(
    dataset(),
    [experience({ signalId: 'signal-2' })] as never,
    'XAUUSD'
  );
  assert.notEqual(first.datasetLineage, second.datasetLineage);
  assert.notEqual(first.transitions[0]!.transition_id, second.transitions[0]!.transition_id);
});

