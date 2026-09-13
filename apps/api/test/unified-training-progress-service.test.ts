import 'reflect-metadata';
import assert from 'node:assert/strict';
import test from 'node:test';
import { ModelRegistryService } from '../src/models/model-registry.module';

test('training-progress service projects only compact allowlisted persistence fields', async () => {
  let runProjection: Record<string, unknown> | undefined;
  let versionProjection: Record<string, unknown> | undefined;
  let runFindCalls = 0;
  let versionFindCalls = 0;
  let predictionAggregateCalls = 0;
  const run = {
    runId: 'bundle-a-5m',
    modelType: 'unified_market_5m',
    status: 'rejected',
    startedAt: new Date('2026-01-01T00:00:00Z'),
    finishedAt: new Date('2026-01-01T00:00:01Z'),
    parameters: {
      bundleId: 'bundle-a',
      datasetVersion: 'dataset-a',
      featureNames: ['large', 'private', 'payload']
    },
    metrics: {
      samples: 1_000,
      walk_forward_evaluation_count: 9,
      test_samples: 100,
      secret_metric: 123
    },
    evaluation: { fold_seed_results: new Array(9).fill({ huge: true }) },
    logs: ['must not escape'],
    artifactPath: 'storage/private/model.joblib'
  };
  const query = <T>(value: T, capture: (projection: Record<string, unknown>) => void) => {
    const chain = {
      select(projection: Record<string, unknown>) {
        capture(projection);
        return chain;
      },
      sort() {
        return chain;
      },
      lean: async () => value
    };
    return chain;
  };
  const versions = {
    find: () => {
      versionFindCalls += 1;
      return query([], (projection) => { versionProjection = projection; });
    }
  };
  const runs = {
    find: () => {
      runFindCalls += 1;
      return query([run], (projection) => { runProjection = projection; });
    }
  };
  const predictions = {
    aggregate: () => {
      predictionAggregateCalls += 1;
      return { exec: async () => [] };
    }
  };
  const service = new ModelRegistryService(
    versions as never,
    runs as never,
    predictions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const result = await service.unifiedMarketProgress(24);
  const cached = await service.unifiedMarketProgress(1);
  const serialized = JSON.stringify(result);

  assert.equal(runProjection?.evaluation, undefined);
  assert.equal(runProjection?.logs, undefined);
  assert.equal(runProjection?.artifactPath, undefined);
  assert.equal(runProjection?.['parameters.featureNames'], undefined);
  assert.equal(runProjection?.['metrics.secret_metric'], undefined);
  assert.equal(versionProjection?.artifactPath, undefined);
  assert.equal(result.points[0]?.heads[0]?.datasetVersion, 'dataset-a');
  assert.equal(cached.summary.returnedBundles, 1);
  assert.equal(runFindCalls, 1);
  assert.equal(versionFindCalls, 1);
  assert.equal(predictionAggregateCalls, 1);
  assert.doesNotMatch(serialized, /fold_seed_results|must not escape|artifactPath|secret_metric|featureNames/);
});
