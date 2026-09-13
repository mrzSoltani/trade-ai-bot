import assert from 'node:assert/strict';
import test from 'node:test';
import {
  aggregateTrainingHeadStatus,
  buildTrainingResultNotificationPayload,
  qualityGateReasonsFromMetadata,
  trainingHeadResultReport,
  type TrainingHeadResultReport
} from '../src/training-result-report';

test('aggregate status distinguishes execution failures, quality rejection and skips', () => {
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'trained' }, { status: 'trained' }, { status: 'trained' }],
      3
    ),
    'trained'
  );
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'trained' }, { status: 'failed' }, { status: 'rejected' }],
      3
    ),
    'failed'
  );
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'trained' }, { status: 'rejected' }, { status: 'trained' }],
      3
    ),
    'rejected'
  );
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'trained' }, { status: 'skipped' }, { status: 'trained' }],
      3
    ),
    'rejected'
  );
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'skipped' }, { status: 'skipped' }, { status: 'skipped' }],
      3
    ),
    'skipped'
  );
  assert.equal(
    aggregateTrainingHeadStatus([{ status: 'skipped' }], 3),
    'failed'
  );
  assert.equal(
    aggregateTrainingHeadStatus(
      [{ status: 'trained' }, { status: 'invalid' }, { status: 'trained' }],
      3
    ),
    'failed'
  );
});

test('quality gate reasons are extracted, bounded and de-duplicated', () => {
  assert.deepEqual(
    qualityGateReasonsFromMetadata({
      quality_gate: {
        reasons: [
          'TEST_RETURN_NOT_POSITIVE',
          ' TEST_RETURN_NOT_POSITIVE ',
          'TEST_SHARPE_BELOW_MINIMUM',
          123
        ]
      }
    }),
    ['TEST_RETURN_NOT_POSITIVE', 'TEST_SHARPE_BELOW_MINIMUM']
  );
  assert.deepEqual(qualityGateReasonsFromMetadata({ quality_gate: null }), []);
  assert.deepEqual(qualityGateReasonsFromMetadata(null), []);
});

test('head report separates OOS validation, locked holdout and stress metrics', () => {
  const report = trainingHeadResultReport({
    horizonMinutes: 5,
    status: 'rejected',
    samples: 10_000,
    version: 'model-v1',
    qualityGateReasons: ['TEST_SHARPE_BELOW_MINIMUM'],
    classDistribution: {
      sell: 120,
      flat: 9_700,
      buy: 180
    },
    metrics: {
      validation_oos_net_return_proxy: 0.012,
      validation_oos_sharpe_proxy: 1.2,
      validation_oos_directional_hit_rate: 0.58,
      validation_oos_active_trade_count: 42,
      validation_oos_balanced_accuracy: 0.54,
      test_net_return_proxy: -0.003,
      test_sharpe_proxy: -0.4,
      test_directional_hit_rate: 0.49,
      test_active_trade_count: 11,
      test_max_drawdown_proxy: -0.008,
      test_balanced_accuracy: 0.51,
      stress_test_net_return_proxy: -0.006,
      stress_test_sharpe_proxy: -0.8,
      stress_test_directional_hit_rate: 0.45,
      stress_test_active_trade_count: 10,
      stress_test_max_drawdown_proxy: -0.012,
      stress_test_cost_multiplier: 1.5,
      walk_forward_fold_count: 4,
      walk_forward_seed_count: 5,
      walk_forward_evaluation_count: 20,
      train_samples: 6_000,
      validation_samples: 2_000,
      test_samples: 1_500
    }
  });

  assert.deepEqual(report.validation, {
    netReturn: 0.012,
    sharpe: 1.2,
    hitRate: 0.58,
    activeTrades: 42,
    balancedAccuracy: 0.54
  });
  assert.deepEqual(report.holdout, {
    netReturn: -0.003,
    sharpe: -0.4,
    hitRate: 0.49,
    activeTrades: 11,
    maxDrawdown: -0.008,
    balancedAccuracy: 0.51
  });
  assert.deepEqual(report.stress, {
    netReturn: -0.006,
    sharpe: -0.8,
    hitRate: 0.45,
    activeTrades: 10,
    maxDrawdown: -0.012,
    costMultiplier: 1.5
  });
  assert.deepEqual(report.evaluation, {
    folds: 4,
    seeds: 5,
    evaluations: 20,
    trainSamples: 6_000,
    validationSamples: 2_000,
    holdoutSamples: 1_500
  });
  assert.deepEqual(report.classDistribution, {
    sell: 120,
    flat: 9_700,
    buy: 180,
    directionalRate: 0.03
  });
  assert.deepEqual(report.qualityGateReasons, ['TEST_SHARPE_BELOW_MINIMUM']);
});

test('notification payload drops non-finite telemetry and summarizes all heads', () => {
  const payload = buildTrainingResultNotificationPayload({
    resultStatus: 'failed',
    bundleId: 'bundle-1',
    detail: 'BUNDLE_TRAINING_FAILED',
    durationSeconds: 123.5,
    trainingBudget: {
      algorithm: 'lightgbm',
      datasetLimit: 10_000,
      walkForwardFolds: 4,
      walkForwardSeeds: 5
    },
    horizons: [
      {
        horizonMinutes: 5,
        status: 'trained',
        samples: 10_000,
        metrics: {
          walk_forward_fold_count: 4,
          walk_forward_seed_count: 5,
          walk_forward_evaluation_count: 20,
          train_samples: 6_000,
          validation_samples: 2_000,
          test_samples: 1_500
        }
      },
      {
        horizonMinutes: 15,
        status: 'failed',
        detail: 'UNIFIED_TRAINING_HTTP_500:INTERNAL',
        samples: Number.POSITIVE_INFINITY,
        metrics: {
          test_net_return_proxy: Number.NaN,
          walk_forward_evaluation_count: Number.POSITIVE_INFINITY
        }
      },
      {
        horizonMinutes: 30,
        status: 'rejected',
        samples: 9_000,
        metrics: {
          walk_forward_fold_count: 4,
          walk_forward_seed_count: 5,
          walk_forward_evaluation_count: 20,
          train_samples: 5_000,
          validation_samples: 1_800,
          test_samples: 1_200
        }
      }
    ]
  });

  const heads = payload.headResults as TrainingHeadResultReport[];
  assert.equal(heads[1]?.samples, null);
  assert.equal(heads[1]?.holdout.netReturn, null);
  assert.equal(heads[1]?.evaluation.evaluations, null);
  assert.equal(heads[1]?.error, 'UNIFIED_TRAINING_HTTP_500:INTERNAL');
  assert.deepEqual(payload.evaluationSummary, {
    heads: 3,
    trained: 1,
    rejected: 1,
    failed: 1,
    skipped: 0,
    folds: 4,
    seeds: 5,
    evaluations: 40,
    trainSamples: 11_000,
    validationSamples: 3_800,
    holdoutSamples: 2_700
  });
  assert.equal(payload.durationSeconds, 123.5);
  assert.deepEqual(payload.trainingBudget, {
    algorithm: 'lightgbm',
    epochs: null,
    datasetLimit: 10_000,
    walkForwardFolds: 4,
    walkForwardSeeds: 5,
    sequenceLength: null
  });
});
