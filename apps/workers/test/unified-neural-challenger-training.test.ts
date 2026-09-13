import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  mkdir,
  mkdtemp,
  readFile,
  rm,
  writeFile
} from 'node:fs/promises';
import { createServer, type Server } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import test from 'node:test';
import {
  neuralTrainingConfigFingerprint,
  neuralArtifactRoot,
  neuralDatasetStagingDisposition,
  postTabmTraining,
  resumableNeuralCheckpoint,
  runUnifiedNeuralChallengerTraining,
  selectNeuralTrainingSliceSymbol,
  validateNeuralCheckpointSpools,
  validateTabmTrainingResponse,
  type NeuralStagedDatasetDescriptor,
  type NeuralTrainingCheckpoint
} from '../src/unified-neural-challenger-training';
import {
  UNIFIED_SAMPLE_WEIGHT_CONTRACT,
  UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES,
  UNIFIED_MARKET_FEATURE_COUNT,
  UNIFIED_STATE_VERSION,
  stageUnifiedTrainingDataset,
  unifiedDatasetFingerprint,
  unifiedTrainingAttemptFingerprint,
  type UnifiedFetchedMarketDataset,
  type UnifiedTrainingDatasetLineage
} from '../src/unified-market-training';

const v7FeatureNames = [
  ...Array.from(
    { length: UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length },
    (_, index) => `feature_${index}`
  ),
  ...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES
];

const eurusdV7Features = (seed: number): number[] => [
  seed,
  ...Array(UNIFIED_MARKET_FEATURE_COUNT - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length - 1).fill(0),
  1, 0, 0, 0, 0, 0,
  1, 0, 0, 0
];

const listen = async (server: Server): Promise<number> => {
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert.ok(address && typeof address === 'object');
  return address.port;
};

test('TabM dataset timeout is deferred instead of reported as model failure', () => {
  const timeout = new Error(
    'UNIFIED_DATASET_TRANSPORT:LONG_HTTP_TOTAL_TIMEOUT',
    { cause: Object.assign(new Error('socket timeout'), { code: 'ETIMEDOUT' }) }
  );
  assert.deepEqual(neuralDatasetStagingDisposition(timeout), {
    deferred: true,
    detail: 'UNIFIED_NEURAL_DATASET_BUILD_DEFERRED:TIMEOUT'
  });
  assert.deepEqual(
    neuralDatasetStagingDisposition(
      new Error('UNIFIED_DATASET_TRANSPORT:ECONNRESET')
    ),
    {
      deferred: true,
      detail: 'UNIFIED_NEURAL_DATASET_BUILD_DEFERRED:TRANSPORT'
    }
  );
  assert.deepEqual(
    neuralDatasetStagingDisposition(new Error('DATASET_SCHEMA_INVALID')),
    { deferred: false, detail: 'DATASET_SCHEMA_INVALID' }
  );
});

test('automatic TabM slices rotate symbols and resume a due active attempt first', () => {
  const first = selectNeuralTrainingSliceSymbol(
    ['EURUSD', 'XAUUSD', 'DJIUSD'],
    [],
    0
  );
  assert.deepEqual(first, { symbol: 'EURUSD', nextCursor: 1 });
  const second = selectNeuralTrainingSliceSymbol(
    ['EURUSD', 'XAUUSD', 'DJIUSD'],
    [],
    first.nextCursor
  );
  assert.deepEqual(second, { symbol: 'XAUUSD', nextCursor: 2 });
  const resumed = selectNeuralTrainingSliceSymbol(
    ['EURUSD', 'XAUUSD', 'DJIUSD'],
    ['DJIUSD'],
    second.nextCursor
  );
  assert.deepEqual(resumed, { symbol: 'DJIUSD', nextCursor: 0 });
});

test('relative artifact root follows the repository contract, not Worker cwd', () => {
  const previous = process.env.MODEL_ARTIFACTS_DIR;
  process.env.MODEL_ARTIFACTS_DIR = './storage/models';
  try {
    assert.equal(
      neuralArtifactRoot(),
      resolve(__dirname, '../../../storage/models')
    );
  } finally {
    if (previous === undefined) delete process.env.MODEL_ARTIFACTS_DIR;
    else process.env.MODEL_ARTIFACTS_DIR = previous;
  }
});

const close = async (server: Server): Promise<void> => {
  await new Promise<void>((resolve, reject) =>
    server.close((error) => error ? reject(error) : resolve()));
};

const fixtureDataset = (
  horizonMinutes: number,
  rows = 3
): UnifiedFetchedMarketDataset => ({
  datasetVersion: `dataset-${horizonMinutes}m-v1`,
  manifestId: `manifest-${horizonMinutes}m-v1`,
  featureSetVersion: UNIFIED_STATE_VERSION,
  costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
  labelContractVersion:
    'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  featureNames: v7FeatureNames,
  marketStructureFeatureNames: [],
  rows: Array.from({ length: rows }, (_, index) => ({
    timestamp: new Date(Date.UTC(2026, 7, 1, 0, index)).toISOString(),
    symbol: 'EURUSD',
    price: 1.1 + (index * .0001),
    features: eurusdV7Features(index),
    label: index % 3 === 0 ? -1 : index % 3 === 1 ? 0 : 1,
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
    impulseDefinitionVersion: null,
    marketStructureFeatures: []
  })),
  metadata: {
    executionPlan: {
      stopAtrMultiplier: .75,
      minimumRiskReward: 2
    }
  }
});

test('neural challenger is opt-in and can never advertise execution authority', async () => {
  const previousEnabled = process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED;
  process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED = 'false';
  try {
    const result = await runUnifiedNeuralChallengerTraining(false);
    assert.equal(result.status, 'skipped');
    assert.equal(result.algorithm, 'tabm');
    assert.equal(result.architecture, 'neural_tabm_v1');
    assert.equal(result.stage, 'research_shadow');
    assert.equal(result.executionAllowed, false);
    assert.deepEqual(result.horizons, []);
  } finally {
    if (previousEnabled === undefined) {
      delete process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED;
    } else {
      process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED = previousEnabled;
    }
  }
});

test('TabM accepts only a same-config terminal-head checkpoint for restart resume', () => {
  const fingerprint = neuralTrainingConfigFingerprint();
  const bundleId = 'unified-neural-tabm-resume-12345678';
  const datasets: NeuralStagedDatasetDescriptor[] = [5, 15, 30].map(
    (horizonMinutes) => {
      const lineage: UnifiedTrainingDatasetLineage = {
        trainingSymbol: 'EURUSD',
        horizonMinutes,
        datasetVersion: `dataset-${horizonMinutes}m`,
        manifestId: `manifest-${horizonMinutes}m`,
        featureSetVersion: UNIFIED_STATE_VERSION,
        costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
        labelContractVersion:
          'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
        featureNames: v7FeatureNames,
        rowCount: 500,
        periodStart: '2026-08-01T00:00:00.000Z',
        periodEnd: '2026-08-07T00:00:00.000Z'
      };
      return {
        trainingSymbol: 'EURUSD',
        horizonMinutes: horizonMinutes as 5 | 15 | 30,
        runId: `${bundleId}-${horizonMinutes}m`,
        spoolRelativePath: `${bundleId}/EURUSD-${horizonMinutes}m.v8`,
        spoolSha256: 'a'.repeat(64),
        samples: 500,
        classDistribution: { sell: 100, flat: 300, buy: 100 },
        fingerprint: unifiedDatasetFingerprint(lineage, fingerprint),
        lineage
      };
    }
  );
  const checkpoint: NeuralTrainingCheckpoint = {
    schemaVersion: 'unified-neural-checkpoint-v3',
    algorithm: 'tabm',
    trainingSymbol: 'EURUSD',
    runtimeVersion: process.versions.node,
    configFingerprint: fingerprint,
    attemptFingerprint: unifiedTrainingAttemptFingerprint(
      datasets.map((dataset) => ({
        trainingSymbol: dataset.trainingSymbol,
        horizonMinutes: dataset.horizonMinutes,
        fingerprint: dataset.fingerprint
      })),
      fingerprint
    ),
    bundleId,
    datasets,
    heads: [{
      trainingSymbol: 'EURUSD',
      horizonMinutes: 5,
      status: 'rejected',
      version: 'tabm-5m-v1',
      runId: `${bundleId}-5m`,
      artifactPath: 'storage/models/tabm-5m-v1.joblib',
      artifactSha256: 'b'.repeat(64),
      datasetFingerprint: datasets[0]!.fingerprint
    }],
    lifecycle: 'active',
    startedAt: '2026-08-07T18:48:00.000Z',
    updatedAt: '2026-08-07T18:55:00.000Z'
  };
  assert.equal(
    resumableNeuralCheckpoint(checkpoint, fingerprint)?.bundleId,
    checkpoint.bundleId
  );
  assert.equal(
    resumableNeuralCheckpoint(
      { ...checkpoint, configFingerprint: 'different' },
      fingerprint
    ),
    null
  );
  assert.equal(
    resumableNeuralCheckpoint(
      { ...checkpoint, schemaVersion: 'unified-neural-checkpoint-v2' } as unknown as NeuralTrainingCheckpoint,
      fingerprint,
      'EURUSD'
    ),
    null,
    'legacy pooled checkpoint schema must remain quarantined'
  );
  assert.equal(
    resumableNeuralCheckpoint({
      ...checkpoint,
      datasets: checkpoint.datasets.map((dataset, index) => index === 0
        ? { ...dataset, spoolRelativePath: '../outside/5m.v8' }
        : dataset)
    }, fingerprint),
    null
  );
});

test('TabM config fingerprint covers threads, class weighting and quality gates', () => {
  const keys = [
    'MODEL_TABM_NUM_THREADS',
    'MODEL_TABM_CLASS_WEIGHT',
    'MODEL_DECISION_THRESHOLD_MIN',
    'MODEL_MAX_VALIDATION_ACTIVE_TRADE_RATE',
    'MODEL_REQUIRE_POSITIVE_TEST_RETURN',
    'CODE_COMMIT'
  ] as const;
  const previous = Object.fromEntries(
    keys.map((key) => [key, process.env[key]])
  );
  try {
    const baseline = neuralTrainingConfigFingerprint();
    for (const [index, key] of keys.entries()) {
      process.env[key] = `changed-${index}`;
      assert.notEqual(neuralTrainingConfigFingerprint(), baseline, key);
      const oldValue = previous[key];
      if (oldValue === undefined) delete process.env[key];
      else process.env[key] = oldValue;
    }
  } finally {
    for (const key of keys) {
      const oldValue = previous[key];
      if (oldValue === undefined) delete process.env[key];
      else process.env[key] = oldValue;
    }
  }
});

test('TabM resume verifies durable spool path, sha256 and dataset fingerprint', async () => {
  const root = await mkdtemp(join(tmpdir(), 'tabm-durable-spool-'));
  const previousRoot = process.env.UNIFIED_NEURAL_SPOOL_ROOT;
  process.env.UNIFIED_NEURAL_SPOOL_ROOT = root;
  const configFingerprint = neuralTrainingConfigFingerprint();
  const bundleId = 'unified-neural-tabm-spool-12345678';
  const directory = join(root, bundleId);
  await mkdir(directory, { recursive: true });
  try {
    const datasets: NeuralStagedDatasetDescriptor[] = [];
    for (const horizonMinutes of [5, 15, 30] as const) {
      const staged = await stageUnifiedTrainingDataset(
        fixtureDataset(horizonMinutes),
        horizonMinutes,
        configFingerprint,
        directory
      );
      datasets.push({
        trainingSymbol: 'EURUSD',
        horizonMinutes,
        runId: `${bundleId}-${horizonMinutes}m`,
        spoolRelativePath: `${bundleId}/EURUSD-${horizonMinutes}m.v8`,
        spoolSha256: staged.spoolSha256,
        samples: staged.samples,
        classDistribution: staged.classDistribution,
        fingerprint: staged.fingerprint,
        lineage: staged.lineage
      });
    }
    const now = new Date().toISOString();
    const checkpoint: NeuralTrainingCheckpoint = {
      schemaVersion: 'unified-neural-checkpoint-v3',
      algorithm: 'tabm',
      trainingSymbol: 'EURUSD',
      runtimeVersion: process.versions.node,
      configFingerprint,
      attemptFingerprint: unifiedTrainingAttemptFingerprint(
        datasets.map((dataset) => ({
          trainingSymbol: dataset.trainingSymbol,
          horizonMinutes: dataset.horizonMinutes,
          fingerprint: dataset.fingerprint
        })),
        configFingerprint
      ),
      bundleId,
      datasets,
      heads: [],
      lifecycle: 'active',
      startedAt: now,
      updatedAt: now
    };
    assert.ok(resumableNeuralCheckpoint(checkpoint, configFingerprint));
    await validateNeuralCheckpointSpools(checkpoint);
    await writeFile(
      join(directory, 'EURUSD-15m.v8'),
      Buffer.from('corrupt-spool')
    );
    await assert.rejects(
      validateNeuralCheckpointSpools(checkpoint),
      /UNIFIED_NEURAL_SPOOL_SHA256_MISMATCH/
    );
  } finally {
    if (previousRoot === undefined) delete process.env.UNIFIED_NEURAL_SPOOL_ROOT;
    else process.env.UNIFIED_NEURAL_SPOOL_ROOT = previousRoot;
    await rm(root, { recursive: true, force: true });
  }
});

test('TabM terminal response is bound to run, lineage and artifact checksum', async () => {
  const root = await mkdtemp(join(tmpdir(), 'tabm-artifact-contract-'));
  const previousArtifacts = process.env.MODEL_ARTIFACTS_DIR;
  const previousCommit = process.env.CODE_COMMIT;
  process.env.MODEL_ARTIFACTS_DIR = root;
  process.env.CODE_COMMIT = 'test-commit';
  try {
    const configFingerprint = neuralTrainingConfigFingerprint();
    const bundleId = 'unified-neural-tabm-response-12345678';
    const dataset = fixtureDataset(5);
    const lineage: UnifiedTrainingDatasetLineage = {
      trainingSymbol: 'EURUSD',
      horizonMinutes: 5,
      datasetVersion: dataset.datasetVersion,
      manifestId: dataset.manifestId,
      featureSetVersion: dataset.featureSetVersion,
      costModelVersion: dataset.costModelVersion,
      labelContractVersion: dataset.labelContractVersion,
      featureNames: dataset.featureNames,
      rowCount: dataset.rows.length,
      periodStart: dataset.rows[0]!.timestamp,
      periodEnd: dataset.rows.at(-1)!.timestamp,
      executionPlan: dataset.metadata.executionPlan as Record<string, unknown>
    };
    const descriptor: NeuralStagedDatasetDescriptor = {
      trainingSymbol: 'EURUSD',
      horizonMinutes: 5,
      runId: `${bundleId}-5m`,
      spoolRelativePath: `${bundleId}/EURUSD-5m.v8`,
      spoolSha256: 'a'.repeat(64),
      samples: dataset.rows.length,
      classDistribution: { sell: 1, flat: 1, buy: 1 },
      fingerprint: unifiedDatasetFingerprint(lineage, configFingerprint),
      lineage
    };
    const modelVersion = 'unified-market-5m-tabm-test-12345678';
    const artifactPath = resolve(root, `${modelVersion}.joblib`);
    const artifact = Buffer.from('verified-tabm-artifact');
    const artifactHash = createHash('sha256').update(artifact).digest('hex');
    await writeFile(artifactPath, artifact);
    await writeFile(
      `${artifactPath}.sha256`,
      `${artifactHash}  ${modelVersion}.joblib\n`,
      'ascii'
    );
    const response = {
      run_id: descriptor.runId,
      model_version: modelVersion,
      status: 'rejected' as const,
      algorithm: 'tabm',
      artifact_path: artifactPath,
      metadata: {
        bundle_id: bundleId,
        training_symbol: 'EURUSD',
        state_version: UNIFIED_STATE_VERSION,
        dataset_version: lineage.datasetVersion,
        dataset_manifest_id: lineage.manifestId,
        feature_set_version: lineage.featureSetVersion,
        cost_model_version: lineage.costModelVersion,
        code_commit: 'test-commit',
        sample_count: descriptor.samples,
        feature_fingerprint: createHash('sha256')
          .update(lineage.featureNames.join('\x1f'))
          .digest('hex'),
        has_per_sample_weights: true,
        has_evaluation_sample_weights: true,
        artifact_hash_sha256: artifactHash,
        label_contract: {
          version:
            'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
          fillPolicy: 'next_m1_open_after_decision_v1',
          costModel: lineage.costModelVersion,
          horizonMinutes: 5,
          sampleWeightContract: UNIFIED_SAMPLE_WEIGHT_CONTRACT,
          evaluationSampleWeightContract:
            'average_inverse_label_concurrency_per_symbol_v1'
        }
      }
    };
    const terminal = await validateTabmTrainingResponse(
      response,
      descriptor,
      bundleId
    );
    assert.equal(terminal.runId, descriptor.runId);
    assert.equal(terminal.artifactSha256, artifactHash);
    await assert.rejects(
      validateTabmTrainingResponse(
        { ...response, run_id: `${bundleId}-15m` },
        descriptor,
        bundleId
      ),
      /UNIFIED_NEURAL_RESPONSE_RUN_ID_MISMATCH/
    );
  } finally {
    if (previousArtifacts === undefined) delete process.env.MODEL_ARTIFACTS_DIR;
    else process.env.MODEL_ARTIFACTS_DIR = previousArtifacts;
    if (previousCommit === undefined) delete process.env.CODE_COMMIT;
    else process.env.CODE_COMMIT = previousCommit;
    await rm(root, { recursive: true, force: true });
  }
});

test('TabM persists all three spools and stable run ids before the first fit', async () => {
  const root = await mkdtemp(join(tmpdir(), 'tabm-prefit-manifest-'));
  const spoolRoot = join(root, 'spool');
  const artifactRoot = join(root, 'models');
  const checkpointPath = join(root, 'checkpoint.json');
  const symbolCheckpointPath = join(root, 'checkpoint-eurusd.json');
  await mkdir(artifactRoot, { recursive: true });
  const environmentKeys = [
    'UNIFIED_NEURAL_CHALLENGER_ENABLED',
    'UNIFIED_NEURAL_CHALLENGER_AUTO_RUN',
    'API_URL',
    'MODEL_TRAINING_URL',
    'API_INTERNAL_SECRET',
    'MODEL_ARTIFACTS_DIR',
    'UNIFIED_NEURAL_CHECKPOINT_PATH',
    'UNIFIED_NEURAL_SPOOL_ROOT',
    'UNIFIED_MARKET_MIN_TRAINING_SAMPLES',
    'UNIFIED_NEURAL_CHALLENGER_DATASET_LIMIT',
    'TRADE_SYMBOLS',
    'CODE_COMMIT'
  ] as const;
  const previous = Object.fromEntries(
    environmentKeys.map((key) => [key, process.env[key]])
  );
  let apiServer: Server | undefined;
  let trainingServer: Server | undefined;
  let firstPostObservedDurableAttempt = false;
  const observedRunIds: string[] = [];
  const observedBundleIds = new Set<string>();
  try {
    apiServer = createServer((request, response) => {
      const target = new URL(request.url ?? '/', 'http://127.0.0.1');
      const horizonMinutes = Number.parseInt(
        target.searchParams.get('horizonMinutes') ?? '5',
        10
      );
      const dataset = fixtureDataset(horizonMinutes, 500);
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        success: true,
        data: {
          datasetVersion: dataset.datasetVersion,
          manifest: {
            manifestId: dataset.manifestId,
            symbols: ['EURUSD'],
            stateVersion: UNIFIED_STATE_VERSION,
            featureSetVersion: dataset.featureSetVersion,
            costModelVersion: dataset.costModelVersion,
            labelContractVersion: dataset.labelContractVersion
          },
          featureNames: dataset.featureNames,
          marketStructureFeatureNames: [],
          rows: dataset.rows.map((row) => ({
            timestamp: row.timestamp,
            symbol: row.symbol,
            price: row.price,
            features: row.features,
            labelDirection: row.label,
            executionReturn: row.returnValue,
            executionLongReturn: row.longReturn,
            executionShortReturn: row.shortReturn,
            transactionCost: row.transactionCost
          })),
          metadata: dataset.metadata
        }
      }));
    });
    const apiPort = await listen(apiServer);

    trainingServer = createServer((request, response) => {
      if (request.url === '/health') {
        response.writeHead(200, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ trainingBusy: false }));
        return;
      }
      if (request.url !== '/train') {
        response.writeHead(404);
        response.end();
        return;
      }
      const chunks: Buffer[] = [];
      request.on('data', (chunk: Buffer) => chunks.push(chunk));
      request.on('end', () => {
        void (async () => {
          try {
            const payload = JSON.parse(
              Buffer.concat(chunks).toString('utf8')
            ) as Record<string, unknown>;
            const runId = String(payload.run_id ?? '');
            const bundleId = String(payload.bundle_id ?? '');
            const featureNames = payload.feature_names as string[];
            const sampleWeights = payload.sample_weights as number[];
            const labels = payload.labels as number[];
            assert.equal(sampleWeights.length, labels.length);
            assert.ok(sampleWeights.every(
              (value) => Number.isFinite(value) && value > 0
            ));
            observedRunIds.push(runId);
            observedBundleIds.add(bundleId);
            if (observedRunIds.length === 1) {
              const manifest = JSON.parse(
                await readFile(symbolCheckpointPath, 'utf8')
              ) as NeuralTrainingCheckpoint;
              const spoolReads = await Promise.all(
                [5, 15, 30].map((horizonMinutes) => readFile(
                  join(spoolRoot, bundleId, `EURUSD-${horizonMinutes}m.v8`)
                ))
              );
              firstPostObservedDurableAttempt =
                manifest.bundleId === bundleId
                && manifest.lifecycle === 'active'
                && manifest.heads.length === 0
                && manifest.datasets.length === 3
                && spoolReads.every((value) => value.length > 0);
            }
            const modelType = String(payload.model_type ?? '');
            const horizonMinutes = Number.parseInt(
              modelType.match(/_(\d+)m$/)?.[1] ?? '0',
              10
            );
            const modelVersion = `${modelType}-tabm-test-${horizonMinutes}m`;
            const artifactPath = resolve(
              artifactRoot,
              `${modelVersion}.joblib`
            );
            const artifact = Buffer.from(`artifact:${runId}`);
            const artifactHash = createHash('sha256')
              .update(artifact)
              .digest('hex');
            await writeFile(artifactPath, artifact);
            await writeFile(
              `${artifactPath}.sha256`,
              `${artifactHash}  ${modelVersion}.joblib\n`,
              'ascii'
            );
            response.writeHead(200, { 'content-type': 'application/json' });
            response.end(JSON.stringify({
              run_id: runId,
              model_version: modelVersion,
              status: 'rejected',
              algorithm: 'tabm',
              metrics: {},
              artifact_path: artifactPath,
              metadata: {
                bundle_id: bundleId,
                training_symbol: 'EURUSD',
                state_version: payload.state_version,
                dataset_version: payload.dataset_version,
                dataset_manifest_id: payload.dataset_manifest_id,
                feature_set_version: payload.feature_set_version,
                cost_model_version: payload.cost_model_version,
                code_commit: payload.code_commit,
                sample_count: labels.length,
                feature_fingerprint: createHash('sha256')
                  .update(featureNames.join('\x1f'))
                  .digest('hex'),
                has_per_sample_weights: true,
                has_evaluation_sample_weights: true,
                label_contract: payload.label_contract,
                artifact_hash_sha256: artifactHash,
                quality_gate: { passed: false, reasons: ['TEST_REJECTED'] }
              }
            }));
          } catch (error) {
            response.writeHead(500, { 'content-type': 'application/json' });
            response.end(JSON.stringify({
              detail: error instanceof Error ? error.message : 'TEST_SERVER_ERROR'
            }));
          }
        })();
      });
    });
    const trainingPort = await listen(trainingServer);
    process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED = 'true';
    process.env.UNIFIED_NEURAL_CHALLENGER_AUTO_RUN = 'true';
    process.env.API_URL = `http://127.0.0.1:${apiPort}`;
    process.env.MODEL_TRAINING_URL = `http://127.0.0.1:${trainingPort}`;
    process.env.API_INTERNAL_SECRET = 'test-secret';
    process.env.MODEL_ARTIFACTS_DIR = artifactRoot;
    process.env.UNIFIED_NEURAL_CHECKPOINT_PATH = checkpointPath;
    process.env.UNIFIED_NEURAL_SPOOL_ROOT = spoolRoot;
    process.env.UNIFIED_MARKET_MIN_TRAINING_SAMPLES = '500';
    process.env.UNIFIED_NEURAL_CHALLENGER_DATASET_LIMIT = '500';
    process.env.TRADE_SYMBOLS = 'EURUSD';
    process.env.CODE_COMMIT = 'prefit-test-commit';

    const result = await runUnifiedNeuralChallengerTraining(true);
    assert.equal(result.status, 'rejected');
    assert.equal(firstPostObservedDurableAttempt, true);
    assert.equal(observedRunIds.length, 3);
    assert.equal(observedBundleIds.size, 1);
    const bundleId = [...observedBundleIds][0]!;
    assert.deepEqual(
      observedRunIds,
      [5, 15, 30].map((horizonMinutes) =>
        `${bundleId}-${horizonMinutes}m`)
    );
    const finalManifest = JSON.parse(
      await readFile(symbolCheckpointPath, 'utf8')
    ) as NeuralTrainingCheckpoint;
    assert.equal(finalManifest.lifecycle, 'complete');
    assert.equal(finalManifest.heads.length, 3);
    const notDue = await runUnifiedNeuralChallengerTraining(false);
    assert.equal(notDue.status, 'skipped');
    assert.equal(notDue.horizons.length, 3);
    assert.ok(notDue.horizons.every((head) =>
      head.trainingSymbol === 'EURUSD'
      && head.status === 'skipped'
      && head.detail === 'UNIFIED_NEURAL_CHALLENGER_INTERVAL_NOT_REACHED'
    ));
    await assert.rejects(
      readFile(join(spoolRoot, bundleId, 'EURUSD-5m.v8'))
    );
  } finally {
    if (apiServer) await close(apiServer);
    if (trainingServer) await close(trainingServer);
    for (const key of environmentKeys) {
      const oldValue = previous[key];
      if (oldValue === undefined) delete process.env[key];
      else process.env[key] = oldValue;
    }
    await rm(root, { recursive: true, force: true });
  }
});

test('TabM waits for a busy training lock before submitting the fit', async () => {
  const previousRetries = process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES;
  const previousWait = process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS;
  const previousPoll = process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS;
  process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES = '1';
  process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS = '1';
  process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS = '100';
  let trainRequests = 0;
  let healthRequests = 0;
  let busy = true;
  setTimeout(() => { busy = false; }, 20);
  const server = createServer((request, response) => {
    if (request.url === '/health') {
      healthRequests += 1;
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ trainingBusy: busy }));
      return;
    }
    if (request.url === '/train') {
      trainRequests += 1;
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ status: 'rejected', run_id: 'same-run' }));
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const port = await listen(server);
  try {
    const result = await postTabmTraining(
      { run_id: 'same-run', algorithm: 'tabm' },
      5_000,
      `http://127.0.0.1:${port}`
    );
    assert.equal(result.statusCode, 200);
    assert.equal(result.body.status, 'rejected');
    assert.equal(trainRequests, 1);
    assert.ok(healthRequests >= 1);
  } finally {
    await close(server);
    if (previousRetries === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES;
    else process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES = previousRetries;
    if (previousWait === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS;
    else process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS = previousWait;
    if (previousPoll === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS;
    else process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS = previousPoll;
  }
});

test('TabM recovers from a dropped socket without overlapping the server fit', async () => {
  const previousRetries = process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES;
  const previousWait = process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS;
  const previousPoll = process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS;
  process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES = '1';
  process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS = '1';
  process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS = '100';
  let trainRequests = 0;
  let busy = false;
  const server = createServer((request, response) => {
    if (request.url === '/health') {
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ trainingBusy: busy }));
      return;
    }
    if (request.url === '/train') {
      trainRequests += 1;
      if (trainRequests === 1) {
        busy = true;
        setTimeout(() => { busy = false; }, 20);
        request.socket.destroy();
        return;
      }
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ status: 'trained', run_id: 'same-run' }));
      return;
    }
    response.writeHead(404);
    response.end();
  });
  const port = await listen(server);
  try {
    const result = await postTabmTraining(
      { run_id: 'same-run', algorithm: 'tabm' },
      5_000,
      `http://127.0.0.1:${port}`
    );
    assert.equal(result.statusCode, 200);
    assert.equal(result.body.status, 'trained');
    assert.equal(trainRequests, 2);
  } finally {
    await close(server);
    if (previousRetries === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES;
    else process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES = previousRetries;
    if (previousWait === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS;
    else process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS = previousWait;
    if (previousPoll === undefined) delete process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS;
    else process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS = previousPoll;
  }
});
