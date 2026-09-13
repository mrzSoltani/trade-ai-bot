import assert from 'node:assert/strict';
import test from 'node:test';
import {
  cleanEpochCurves,
  isNeuralChallengerModel,
  isSequenceNeuralModel,
  isNeuralTabmModel,
  ModelRegistryService,
  registryArchitecture,
  unifiedBundleArchitecture
} from '../src/models/model-registry.module';

test('TabM artifacts receive the canonical neural challenger architecture', () => {
  const model = {
    algorithm: 'tabm',
    architecture: 'legacy-or-incorrect-label'
  };

  assert.equal(isNeuralTabmModel(model), true);
  assert.equal(registryArchitecture(model), 'neural_tabm_v1');
});

test('training-run algorithm metadata can identify TabM without a model artifact field', () => {
  const run = {
    parameters: { algorithm: 'TaBM' }
  };

  assert.equal(isNeuralTabmModel(run), true);
  assert.equal(registryArchitecture(run), 'neural_tabm_v1');
});

test('classical bundles preserve the existing GBDT architecture label', () => {
  assert.equal(unifiedBundleArchitecture([
    { algorithm: 'lightgbm' },
    { algorithm: 'lightgbm' },
    { algorithm: 'lightgbm' }
  ]), 'shared_state_multi_horizon_gbdt_v4');
});

test('a TabM head prevents a bundle from being mislabeled as GBDT', () => {
  assert.equal(unifiedBundleArchitecture([
    { algorithm: 'lightgbm' },
    { algorithm: 'tabm' },
    { algorithm: 'lightgbm' }
  ]), 'neural_tabm_v1');
});

test('causal TCN algorithm metadata resolves to the canonical sequence architecture', () => {
  const model = { algorithm: 'temporal_cnn' };

  assert.equal(isSequenceNeuralModel(model), true);
  assert.equal(isNeuralChallengerModel(model), true);
  assert.equal(registryArchitecture(model), 'causal_tcn_v1');
});

test('PatchTST-lite is recognized only from explicit architecture metadata', () => {
  assert.equal(isSequenceNeuralModel({ algorithm: 'patchtst_lite_v1' }), false);
  assert.equal(isSequenceNeuralModel({
    algorithm: 'research_adapter',
    architecture: { id: 'patchtst_lite_v1' }
  }), true);
});

test('causal SSM is a distinct sequence challenger architecture', () => {
  const model = { algorithm: 'causal_ssm' };
  assert.equal(registryArchitecture(model), 'causal_ssm_v1');
  assert.equal(isSequenceNeuralModel(model), true);
  assert.equal(isNeuralChallengerModel(model), true);
});

test('epoch telemetry accepts finite recorded curves and rejects malformed series', () => {
  assert.deepEqual(cleanEpochCurves({
    train_loss: [1, .7, .5],
    validation_loss: [1.1, .8, .6],
    private_payload: [10, 20, 30],
    invalid_loss: [1, Number.NaN]
  }), {
    train_loss: [1, .7, .5],
    validation_loss: [1.1, .8, .6]
  });
});

test('symbol-local candidate-shadow bundle can be scoped to temporal_cnn without changing the default algorithm query', async () => {
  const queries: Array<Record<string, unknown>> = [];
  const heads = ['5m', '15m', '30m'].map((horizon, index) => ({
    modelVersion: `tcn-${horizon}`,
    modelType: `unified_market_${horizon}`,
    bundleId: 'tcn-bundle',
    trainingSymbol: 'EURUSD',
    algorithm: 'temporal_cnn',
    stateVersion: 'unified-market-state-v4',
    featureSetVersion: 'unified-market-features-v4',
    datasetVersion: index === 2
      ? 'unsafe\u0000dataset'
      : `tcn-dataset-${horizon}`,
    datasetManifestId: index === 2
      ? 'x'.repeat(161)
      : `tcn-manifest-${horizon}`,
    architecture: {
      id: 'causal_tcn_v1',
      parameterCount: 120000,
      inputContract: {
        kind: 'causal_sequence',
        sequence_length: 64,
        base_feature_count: 62,
        gap_policy: 'exact_cadence_reset'
      }
    },
    epochCurves: { training_loss: [1, .8, .65] },
    calibrationMetrics: { test_brier_score: .18 },
    inferenceLatencyMs: 6.5,
    seed: 42,
    status: 'trained',
    createdAt: new Date(2026, 6, 26, 1, index)
  }));
  const versions = {
    find: (query: Record<string, unknown>) => {
      queries.push(query);
      return { sort: () => ({ limit: () => ({ lean: async () => heads }) }) };
    }
  };
  const service = new ModelRegistryService(
    versions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const scoped = await service.latestUnifiedCandidateShadowBundle(
    'EURUSD',
    ' temporal_cnn '
  );
  await service.latestUnifiedCandidateShadowBundle('EURUSD');

  assert.equal(queries[0]?.algorithm, 'temporal_cnn');
  assert.equal(queries[0]?.trainingSymbol, 'EURUSD');
  assert.equal('algorithm' in (queries[1] ?? {}), false);
  assert.equal(queries[1]?.trainingSymbol, 'EURUSD');
  assert.equal(scoped?.requestedAlgorithm, 'temporal_cnn');
  assert.equal(scoped?.executionEligible, false);
  const firstHead = (scoped?.heads as Array<Record<string, any>>)[0]!;
  assert.equal(firstHead.architecture, 'causal_tcn_v1');
  assert.equal(firstHead.sequenceLength, 64);
  assert.equal(firstHead.stateVersion, 'unified-market-state-v4');
  assert.equal(firstHead.featureSetVersion, 'unified-market-features-v4');
  assert.equal(firstHead.datasetVersion, 'tcn-dataset-5m');
  assert.equal(firstHead.datasetManifestId, 'tcn-manifest-5m');
  assert.equal(firstHead.parameterCount, 120000);
  assert.equal(firstHead.inferenceLatencyMs, 6.5);
  assert.deepEqual(firstHead.epochCurves, { training_loss: [1, .8, .65] });
  assert.deepEqual(firstHead.calibrationMetrics, { test_brier_score: .18 });
  assert.equal(firstHead.executionEligible, false);
  const lastHead = (scoped?.heads as Array<Record<string, any>>)[2]!;
  assert.equal(lastHead.datasetVersion, null);
  assert.equal(lastHead.datasetManifestId, null);
});
