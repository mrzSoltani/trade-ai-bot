import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  finalizePartialSequenceCheckpoint,
  isSequenceTrainingResourceGuardResponse,
  recoverFullSequenceCheckpoint,
  runUnifiedCausalSsmChallengerTraining,
  runUnifiedPatchTstChallengerTraining,
  runUnifiedSequenceChallengerTraining,
  runUnifiedSequenceTrainingSlice,
  fastProfitAuxiliaryContractVersion,
  sequenceFastProfitAuxiliaryTargets,
  sequenceResumePlan,
  sequenceCheckpointMatches,
  sequenceDatasetFingerprint,
  sequencePurgeBars,
  sequenceRegistryConfirmsCompleteBundle,
  sequenceTrainingBudget,
  sequenceTrainingConfigFingerprint,
  sequenceTrainingRequestEvaluationOptions,
  type SequenceDataset,
  type SequenceDatasetLineage,
  type SequenceRow,
  type SequenceTrainingSliceDependencies,
  type SequenceTrainingCheckpoint,
  type UnifiedSequenceTrainingResult
} from '../src/unified-sequence-challenger-training';

const auxiliaryRow = (
  overrides: Partial<SequenceRow> = {}
): SequenceRow => ({
  timestamp: '2026-08-08T12:00:00.000Z',
  availableTime: '2026-08-08T12:00:00.000Z',
  symbol: 'XAUUSD',
  sequenceWindowId: 'window-1',
  features: [0],
  label: 1,
  returnValue: 0.01,
  longReturn: 0.01,
  shortReturn: -0.01,
  transactionCost: 0.0001,
  impulseDefinitionVersion:
    'fast_profit_0p5R_1R_1p5R_2R_speed_and_xau6_within_5_m1_bars_v5',
  impulseLabel: 1,
  impulseDirection: 1,
  impulseStrength: 3,
  impulseTargetRiskReward: 2,
  impulseBarsTo0p5R: 1,
  impulseBarsTo1R: 1,
  impulseBarsTo1p5R: 2,
  impulseBarsTo2R: 3,
  impulseMaxFavorableMove5mR: 2.4,
  impulseMaxAdverseMove5mR: 0.35,
  ...overrides
});

test('five-minute sequence auxiliary targets retain speed and excursion outcomes', () => {
  const targets = sequenceFastProfitAuxiliaryTargets([
    auxiliaryRow(),
    auxiliaryRow({
      timestamp: '2026-08-08T12:01:00.000Z',
      impulseLabel: 0,
      impulseDirection: 0,
      impulseStrength: 0,
      impulseTargetRiskReward: 0,
      impulseBarsTo0p5R: null,
      impulseBarsTo1R: null,
      impulseBarsTo1p5R: null,
      impulseBarsTo2R: null,
      impulseMaxFavorableMove5mR: 0.45,
      impulseMaxAdverseMove5mR: 0.8
    })
  ], 5);
  assert.ok(targets);
  assert.equal(targets.contract_version, fastProfitAuxiliaryContractVersion);
  assert.deepEqual(targets.fast_profit_bars_to_0p5r, [1, 0]);
  assert.deepEqual(targets.fast_profit_bars_to_1r, [1, 0]);
  assert.deepEqual(targets.fast_profit_bars_to_1p5r, [2, 0]);
  assert.deepEqual(targets.fast_profit_bars_to_2r, [3, 0]);
  assert.deepEqual(targets.fast_profit_direction, [1, 0]);
  assert.deepEqual(targets.max_favorable_move_r, [2.4, 0.45]);
  assert.deepEqual(targets.max_adverse_move_r, [0.35, 0.8]);
  assert.equal(sequenceFastProfitAuxiliaryTargets([auxiliaryRow()], 15), undefined);
});

test('sequence auxiliary targets fail closed on mixed label lineage', () => {
  assert.equal(sequenceFastProfitAuxiliaryTargets([
    auxiliaryRow(),
    auxiliaryRow({ impulseDefinitionVersion: 'legacy-v1' })
  ], 5), undefined);
  assert.equal(sequenceFastProfitAuxiliaryTargets([
    auxiliaryRow({ impulseMaxFavorableMove5mR: null })
  ], 5), undefined);
});

const patchLineages = (): SequenceDatasetLineage[] =>
  ([5, 15, 30] as const).map((horizonMinutes) => ({
    trainingSymbol: 'EURUSD',
    horizonMinutes,
    datasetVersion: `patch-dataset-${horizonMinutes}`,
    datasetManifestId: `patch-manifest-${horizonMinutes}`,
    fingerprint: `fingerprint-${horizonMinutes}`
  }));

const terminalPatchTstBundle = (
  bundleId = 'unified-patchtst-20260726-existing'
): Record<string, unknown> => ({
  bundleId,
  trainingSymbol: 'EURUSD',
  candidateShadow: true,
  executionEligible: false,
  requestedAlgorithm: 'patchtst',
  heads: patchLineages().map((lineage, index) => ({
    trainingSymbol: 'EURUSD',
    datasetVersion: lineage.datasetVersion,
    datasetManifestId: lineage.datasetManifestId,
    modelVersion: `patch-${lineage.horizonMinutes}`,
    modelType: `unified_market_${lineage.horizonMinutes}m`,
    algorithm: 'patchtst',
    architecture: 'patchtst_lite_v1',
    bundleId,
    status: index === 0 ? 'trained' : 'rejected',
    researchOnly: true,
    executionEligible: false
  }))
});

test('partial resume requires a bounded existing bundle and allowed horizons', () => {
  const previousHorizons = process.env.UNIFIED_PATCHTST_RESUME_HORIZONS;
  const previousBundle = process.env.UNIFIED_PATCHTST_RESUME_BUNDLE_ID;
  try {
    process.env.UNIFIED_PATCHTST_RESUME_HORIZONS = '15,30';
    process.env.UNIFIED_PATCHTST_RESUME_BUNDLE_ID =
      'unified-patchtst-20260726-existing';
    assert.deepEqual(sequenceResumePlan('patchtst'), {
      horizons: [15, 30],
      bundleId: 'unified-patchtst-20260726-existing'
    });
    delete process.env.UNIFIED_PATCHTST_RESUME_BUNDLE_ID;
    assert.throws(
      () => sequenceResumePlan('patchtst'),
      /UNIFIED_PATCHTST_RESUME_CONFIG_INCOMPLETE/
    );
  } finally {
    if (previousHorizons === undefined) {
      delete process.env.UNIFIED_PATCHTST_RESUME_HORIZONS;
    } else {
      process.env.UNIFIED_PATCHTST_RESUME_HORIZONS = previousHorizons;
    }
    if (previousBundle === undefined) {
      delete process.env.UNIFIED_PATCHTST_RESUME_BUNDLE_ID;
    } else {
      process.env.UNIFIED_PATCHTST_RESUME_BUNDLE_ID = previousBundle;
    }
  }
});

test('partial resume registry proof requires the exact terminal three-head bundle', () => {
  const bundleId = 'unified-patchtst-20260726-existing';
  const complete = terminalPatchTstBundle(bundleId);
  const lineages = patchLineages();
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      complete,
      'patchtst',
      bundleId,
      lineages
    ),
    true
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      { ...complete, bundleId: `${bundleId}-other` },
      'patchtst',
      bundleId,
      lineages
    ),
    false
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      {
        ...complete,
        heads: (complete.heads as Array<Record<string, unknown>>).slice(0, 2)
      },
      'patchtst',
      bundleId,
      lineages
    ),
    false
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      {
        ...complete,
        heads: (complete.heads as Array<Record<string, unknown>>).map(
          (head, index) => index === 1 ? { ...head, status: 'running' } : head
        )
      },
      'patchtst',
      bundleId,
      lineages
    ),
    false
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      {
        ...complete,
        heads: (complete.heads as Array<Record<string, unknown>>).map(
          (head, index) => index === 0
            ? { ...head, datasetManifestId: 'different-manifest' }
            : head
        )
      },
      'patchtst',
      bundleId,
      lineages
    ),
    false
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      {
        ...complete,
        heads: (complete.heads as Array<Record<string, unknown>>).map(
          (head, index) => index === 2
            ? { ...head, datasetVersion: 'different-dataset' }
            : head
        )
      },
      'patchtst',
      bundleId,
      lineages
    ),
    false
  );
  assert.equal(
    sequenceRegistryConfirmsCompleteBundle(
      complete,
      'patchtst',
      bundleId,
      lineages.map((lineage, index) => index === 2
        ? { ...lineage, datasetVersion: '' }
        : lineage)
    ),
    false
  );
});

test('confirmed partial resume fingerprints missing horizons and persists a full checkpoint', async () => {
  const bundleId = 'unified-patchtst-20260726-existing';
  const missing: number[] = [];
  let persisted: SequenceTrainingCheckpoint | undefined;
  const completed = await finalizePartialSequenceCheckpoint({
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    bundleId,
    configFingerprint: 'patch-config-fingerprint',
    selectedLineages: patchLineages().filter(
      (lineage) => lineage.horizonMinutes !== 5
    )
  }, {
    registryConfirmsCompleteBundle: async (
      algorithm,
      candidateBundleId,
      expectedLineages
    ) => {
      assert.equal(algorithm, 'patchtst');
      assert.equal(candidateBundleId, bundleId);
      assert.deepEqual(expectedLineages, patchLineages());
      return true;
    },
    loadMissingHorizonLineage: async (horizonMinutes) => {
      missing.push(horizonMinutes);
      return patchLineages().find(
        (lineage) => lineage.horizonMinutes === horizonMinutes
      )!;
    },
    persistCheckpoint: async (checkpoint) => {
      persisted = checkpoint;
    },
    now: () => new Date('2026-07-26T12:00:00.000Z')
  });
  assert.equal(completed, true);
  assert.deepEqual(missing, [5]);
  assert.ok(persisted);
  assert.deepEqual(persisted.datasets, {
    '5': 'fingerprint-5',
    '15': 'fingerprint-15',
    '30': 'fingerprint-30'
  });
  assert.equal(persisted.bundleId, bundleId);
  assert.equal(persisted.completedAt, '2026-07-26T12:00:00.000Z');
});

test('partial checkpoint is fail-closed when registry proof is absent', async () => {
  let lineageCalls = 0;
  let persistCalls = 0;
  const completed = await finalizePartialSequenceCheckpoint({
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    bundleId: 'unified-patchtst-20260726-existing',
    configFingerprint: 'patch-config-fingerprint',
    selectedLineages: patchLineages().filter(
      (lineage) => lineage.horizonMinutes !== 5
    )
  }, {
    registryConfirmsCompleteBundle: async () => false,
    loadMissingHorizonLineage: async (horizonMinutes) => {
      lineageCalls += 1;
      return patchLineages().find(
        (lineage) => lineage.horizonMinutes === horizonMinutes
      )!;
    },
    persistCheckpoint: async () => {
      persistCalls += 1;
    }
  });
  assert.equal(completed, false);
  assert.equal(lineageCalls, 1);
  assert.equal(persistCalls, 0);
});

test('partial checkpoint is fail-closed on empty missing lineage', async () => {
  let registryCalls = 0;
  let persistCalls = 0;
  const completed = await finalizePartialSequenceCheckpoint({
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    bundleId: 'unified-patchtst-20260726-existing',
    configFingerprint: 'patch-config-fingerprint',
    selectedLineages: patchLineages().filter(
      (lineage) => lineage.horizonMinutes !== 5
    )
  }, {
    registryConfirmsCompleteBundle: async () => {
      registryCalls += 1;
      return true;
    },
    loadMissingHorizonLineage: async (horizonMinutes) => ({
      trainingSymbol: 'EURUSD',
      horizonMinutes,
      datasetVersion: '',
      datasetManifestId: 'manifest-5',
      fingerprint: 'fingerprint-5'
    }),
    persistCheckpoint: async () => {
      persistCalls += 1;
    }
  });
  assert.equal(completed, false);
  assert.equal(registryCalls, 0);
  assert.equal(persistCalls, 0);
});

test('full non-force recovery checkpoints an exact registry lineage match', async () => {
  let persisted: SequenceTrainingCheckpoint | undefined;
  const recovered = await recoverFullSequenceCheckpoint({
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    configFingerprint: 'patch-config-fingerprint',
    lineages: patchLineages(),
    force: false,
    partialResume: false
  }, {
    latestMatchingBundleId: async (algorithm, expectedLineages) => {
      assert.equal(algorithm, 'patchtst');
      assert.deepEqual(expectedLineages, patchLineages());
      return 'unified-patchtst-20260726-existing';
    },
    persistCheckpoint: async (checkpoint) => {
      persisted = checkpoint;
    },
    now: () => new Date('2026-07-26T13:00:00.000Z')
  });
  assert.ok(recovered);
  assert.ok(persisted);
  assert.deepEqual(recovered, persisted);
  assert.equal(recovered.bundleId, 'unified-patchtst-20260726-existing');
  assert.equal(recovered.completedAt, '2026-07-26T13:00:00.000Z');
  assert.deepEqual(recovered.datasets, {
    '5': 'fingerprint-5',
    '15': 'fingerprint-15',
    '30': 'fingerprint-30'
  });
});

test('full checkpoint recovery is disabled for force and partial resume', async () => {
  let lookupCalls = 0;
  let persistCalls = 0;
  for (const mode of [
    { force: true, partialResume: false },
    { force: false, partialResume: true }
  ]) {
    const recovered = await recoverFullSequenceCheckpoint({
      algorithm: 'patchtst',
      trainingSymbol: 'EURUSD',
      configFingerprint: 'patch-config-fingerprint',
      lineages: patchLineages(),
      ...mode
    }, {
      latestMatchingBundleId: async () => {
        lookupCalls += 1;
        return 'unified-patchtst-20260726-existing';
      },
      persistCheckpoint: async () => {
        persistCalls += 1;
      }
    });
    assert.equal(recovered, null);
  }
  assert.equal(lookupCalls, 0);
  assert.equal(persistCalls, 0);
});

test('full checkpoint recovery fails closed and leaves normal training available', async () => {
  let persistCalls = 0;
  const recovered = await recoverFullSequenceCheckpoint({
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    configFingerprint: 'patch-config-fingerprint',
    lineages: patchLineages(),
    force: false,
    partialResume: false
  }, {
    latestMatchingBundleId: async () => {
      throw new Error('REGISTRY_UNAVAILABLE');
    },
    persistCheckpoint: async () => {
      persistCalls += 1;
    }
  });
  assert.equal(recovered, null);
  assert.equal(persistCalls, 0);
});

test('TCN challenger is opt-in, research-only, and has no execution authority', async () => {
  const previous = process.env.UNIFIED_TCN_CHALLENGER_ENABLED;
  process.env.UNIFIED_TCN_CHALLENGER_ENABLED = 'false';
  try {
    const result = await runUnifiedSequenceChallengerTraining(false);
    assert.equal(result.status, 'skipped');
    assert.equal(result.algorithm, 'temporal_cnn');
    assert.equal(result.architecture, 'causal_tcn_v1');
    assert.equal(result.stage, 'candidate_shadow');
    assert.equal(result.researchOnly, true);
    assert.equal(result.executionAllowed, false);
    assert.deepEqual(
      result.trainingBudget,
      sequenceTrainingBudget('temporal_cnn')
    );
  } finally {
    if (previous === undefined) {
      delete process.env.UNIFIED_TCN_CHALLENGER_ENABLED;
    } else {
      process.env.UNIFIED_TCN_CHALLENGER_ENABLED = previous;
    }
  }
});

test('PatchTST challenger is independently opt-in and research-only', async () => {
  const previous = process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED;
  process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED = 'false';
  try {
    const result = await runUnifiedPatchTstChallengerTraining(false);
    assert.equal(result.status, 'skipped');
    assert.equal(result.algorithm, 'patchtst');
    assert.equal(result.architecture, 'patchtst_lite_v1');
    assert.equal(result.component, 'unified_patchtst_challenger_bundle');
    assert.equal(result.stage, 'candidate_shadow');
    assert.equal(result.researchOnly, true);
    assert.equal(result.executionAllowed, false);
    assert.deepEqual(result.trainingBudget, sequenceTrainingBudget('patchtst'));
  } finally {
    if (previous === undefined) {
      delete process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED;
    } else {
      process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED = previous;
    }
  }
});

test('Causal SSM is independently opt-in, isolated, and research-only', async () => {
  const previous = process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED;
  process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED = 'false';
  try {
    const result = await runUnifiedCausalSsmChallengerTraining(false);
    assert.equal(result.status, 'skipped');
    assert.equal(result.algorithm, 'causal_ssm');
    assert.equal(result.architecture, 'causal_ssm_v1');
    assert.equal(result.component, 'unified_causal_ssm_challenger_bundle');
    assert.equal(result.stage, 'candidate_shadow');
    assert.equal(result.researchOnly, true);
    assert.equal(result.executionAllowed, false);
    assert.deepEqual(result.trainingBudget, sequenceTrainingBudget('causal_ssm'));
    assert.notEqual(
      sequenceTrainingConfigFingerprint('causal_ssm'),
      sequenceTrainingConfigFingerprint('temporal_cnn')
    );
  } finally {
    if (previous === undefined) {
      delete process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED;
    } else {
      process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED = previous;
    }
  }
});

test('head-sliced sequence orchestration fails closed before any dataset work when disabled', async () => {
  const previous = process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED;
  process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED = 'false';
  try {
    const sliced = await runUnifiedSequenceTrainingSlice('causal_ssm');
    assert.equal(sliced.result.status, 'skipped');
    assert.equal(
      sliced.result.detail,
      'UNIFIED_CAUSAL_SSM_CHALLENGER_DISABLED'
    );
    assert.equal(sliced.attempt.completedHeads, 0);
    assert.equal(sliced.attempt.scheduleContinuation, false);
    assert.equal(sliced.attempt.bundleComplete, false);
  } finally {
    if (previous === undefined) {
      delete process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED;
    } else {
      process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED = previous;
    }
  }
});

test('head-sliced sequence dataset timeout is deferred without launching later horizons', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'sequence-slice-timeout-'));
  const checkpoint = join(directory, 'tcn.json');
  const previous = {
    checkpoint: process.env.UNIFIED_TCN_CHECKPOINT_PATH,
    enabled: process.env.UNIFIED_TCN_CHALLENGER_ENABLED,
    autoRun: process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN,
    runOnStart: process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START
  };
  process.env.UNIFIED_TCN_CHECKPOINT_PATH = checkpoint;
  process.env.UNIFIED_TCN_CHALLENGER_ENABLED = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START = 'true';
  let fetches = 0;
  let trainingCalls = 0;
  try {
    const timeout = Object.assign(
      new Error('The operation was aborted due to timeout'),
      { name: 'TimeoutError' }
    );
    const sliced = await runUnifiedSequenceTrainingSlice(
      'temporal_cnn',
      true,
      undefined,
      {
        fetchDataset: async () => {
          fetches += 1;
          throw timeout;
        },
        runTraining: async () => {
          trainingCalls += 1;
          throw new Error('TRAINING_MUST_NOT_START_AFTER_DATASET_TIMEOUT');
        }
      }
    );
    assert.equal(sliced.result.status, 'skipped');
    assert.equal(
      sliced.result.detail,
      'UNIFIED_TCN_DATASET_BUILD_DEFERRED:TIMEOUT'
    );
    assert.equal(sliced.attempt.action, 'retry_wait');
    assert.equal(sliced.attempt.horizonMinutes, 5);
    assert.equal(sliced.attempt.scheduleContinuation, false);
    assert.equal(sliced.attempt.bundleComplete, false);
    assert.equal(fetches, 1);
    assert.equal(trainingCalls, 0);
  } finally {
    const environmentByKey = {
      checkpoint: 'UNIFIED_TCN_CHECKPOINT_PATH',
      enabled: 'UNIFIED_TCN_CHALLENGER_ENABLED',
      autoRun: 'UNIFIED_TCN_CHALLENGER_AUTO_RUN',
      runOnStart: 'UNIFIED_TCN_CHALLENGER_RUN_ON_START'
    } as const;
    for (const [key, value] of Object.entries(previous)) {
      const environment = environmentByKey[
        key as keyof typeof environmentByKey
      ];
      if (value === undefined) delete process.env[environment];
      else process.env[environment] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});

const sliceDataset = (
  horizonMinutes: number,
  lineage: string,
  trainingSymbol = 'EURUSD'
): SequenceDataset => ({
  trainingSymbol,
  datasetVersion: `dataset-${horizonMinutes}-${lineage}`,
  manifestId: `manifest-${horizonMinutes}-${lineage}`,
  stateVersion: 'state-v1',
  featureSetVersion: 'features-v1',
  costModelVersion: 'cost-v1',
  featureNames: ['momentum'],
  rows: [auxiliaryRow({
    symbol: trainingSymbol,
    timestamp: `2026-08-08T12:${String(horizonMinutes).padStart(2, '0')}:00.000Z`,
    availableTime: `2026-08-08T12:${String(horizonMinutes).padStart(2, '0')}:00.000Z`,
    sequenceWindowId: `window-${horizonMinutes}-${lineage}`,
    features: [horizonMinutes]
  })],
  sequenceCount: 1,
  executionPlan: { horizonMinutes }
});

test('sequence slice round-robin starts each configured symbol independently', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'sequence-symbol-fairness-'));
  const checkpoint = join(directory, 'tcn.json');
  const previous = {
    checkpoint: process.env.UNIFIED_TCN_CHECKPOINT_PATH,
    enabled: process.env.UNIFIED_TCN_CHALLENGER_ENABLED,
    autoRun: process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN,
    runOnStart: process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START
  };
  process.env.UNIFIED_TCN_CHECKPOINT_PATH = checkpoint;
  process.env.UNIFIED_TCN_CHALLENGER_ENABLED = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START = 'true';
  const fetchedSymbols: string[] = [];
  const trainedSymbols: string[] = [];
  try {
    const dependencies: SequenceTrainingSliceDependencies = {
      trainingSymbols: ['EURUSD', 'GBPUSD'],
      fetchDataset: async (horizonMinutes, _limit, _asOf, requestedSymbol) => {
        const symbol = requestedSymbol?.trim().toUpperCase() ?? '';
        assert.ok(symbol);
        fetchedSymbols.push(symbol);
        return sliceDataset(horizonMinutes, 'round-robin', symbol);
      },
      runTraining: async (algorithm, _force, _progress, control) => {
        const symbol = control?.trainingSymbol ?? '';
        const horizonMinutes = control?.resumePlan?.horizons[0];
        assert.ok(symbol && horizonMinutes);
        trainedSymbols.push(symbol);
        return terminalSliceTrainingResult(
          algorithm as 'temporal_cnn',
          horizonMinutes,
          control?.resumePlan?.bundleId ?? 'missing-bundle',
          control?.datasetOverrides?.[horizonMinutes]!
        );
      }
    };
    await runUnifiedSequenceTrainingSlice(
      'temporal_cnn',
      true,
      undefined,
      dependencies
    );
    await runUnifiedSequenceTrainingSlice(
      'temporal_cnn',
      true,
      undefined,
      dependencies
    );
    assert.deepEqual(new Set(trainedSymbols), new Set(['EURUSD', 'GBPUSD']));
    assert.deepEqual(new Set(fetchedSymbols), new Set(['EURUSD', 'GBPUSD']));
    assert.equal(trainedSymbols.length, 2);
    assert.equal(fetchedSymbols.length, 6);
  } finally {
    if (previous.checkpoint === undefined) delete process.env.UNIFIED_TCN_CHECKPOINT_PATH;
    else process.env.UNIFIED_TCN_CHECKPOINT_PATH = previous.checkpoint;
    if (previous.enabled === undefined) delete process.env.UNIFIED_TCN_CHALLENGER_ENABLED;
    else process.env.UNIFIED_TCN_CHALLENGER_ENABLED = previous.enabled;
    if (previous.autoRun === undefined) delete process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN;
    else process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN = previous.autoRun;
    if (previous.runOnStart === undefined) delete process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START;
    else process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START = previous.runOnStart;
    await rm(directory, { recursive: true, force: true });
  }
});

const terminalSliceTrainingResult = (
  algorithm: 'temporal_cnn' | 'patchtst',
  horizonMinutes: 5 | 15 | 30,
  bundleId: string,
  dataset: SequenceDataset
): UnifiedSequenceTrainingResult => ({
  component: algorithm === 'patchtst'
    ? 'unified_patchtst_challenger_bundle'
    : 'unified_sequence_challenger_bundle',
  algorithm,
  architecture: algorithm === 'patchtst'
    ? 'patchtst_lite_v1'
    : 'causal_tcn_v1',
  stage: 'candidate_shadow',
  researchOnly: true,
  executionAllowed: false,
  status: 'trained',
  detail: 'HEAD_TERMINAL',
  horizons: [{
    trainingSymbol: dataset.trainingSymbol,
    horizonMinutes,
    status: 'trained',
    rows: dataset.rows.length,
    sequences: dataset.sequenceCount,
    version: `model-${horizonMinutes}`
  }],
  bundleId,
  checkpointed: false,
  configFingerprint: sequenceTrainingConfigFingerprint(algorithm),
  trainingBudget: sequenceTrainingBudget(algorithm)
});

const checkpointedPatchTstChunkResult = (
  horizonMinutes: 5 | 15 | 30,
  bundleId: string,
  dataset: SequenceDataset,
  completed = 1,
  total = 16
): UnifiedSequenceTrainingResult => ({
  component: 'unified_patchtst_challenger_bundle',
  algorithm: 'patchtst',
  architecture: 'patchtst_lite_v1',
  stage: 'candidate_shadow',
  researchOnly: true,
  executionAllowed: false,
  status: 'skipped',
  detail: 'PATCHTST_BUNDLE_TRAINING_CHUNK_CHECKPOINTED',
  horizons: [{
    trainingSymbol: dataset.trainingSymbol,
    horizonMinutes,
    status: 'skipped',
    rows: dataset.rows.length,
    sequences: dataset.sequenceCount,
    metrics: {
      walk_forward_completed_evaluation_count: completed,
      walk_forward_total_evaluation_count: total
    },
    detail: `TRAINING_CHUNK_CHECKPOINTED:${completed}/${total}`
  }],
  bundleId,
  checkpointed: false,
  configFingerprint: sequenceTrainingConfigFingerprint('patchtst'),
  trainingBudget: sequenceTrainingBudget('patchtst')
});

test('PatchTST evaluation chunks keep the frozen head pending and request a fair queue continuation', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'patchtst-evaluation-chunk-'));
  const checkpoint = join(directory, 'patchtst.json');
  const previous = {
    checkpoint: process.env.UNIFIED_PATCHTST_CHECKPOINT_PATH,
    enabled: process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED,
    autoRun: process.env.UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN,
    runOnStart: process.env.UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START
  };
  process.env.UNIFIED_PATCHTST_CHECKPOINT_PATH = checkpoint;
  process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED = 'true';
  process.env.UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN = 'true';
  process.env.UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START = 'true';
  let fetches = 0;
  let chunks = 0;
  try {
    const dependencies: SequenceTrainingSliceDependencies = {
      fetchDataset: async (horizonMinutes: number) => {
        fetches += 1;
        return sliceDataset(horizonMinutes, 'frozen-chunk');
      },
      runTraining: async (_algorithm, _force, _progress, control) => {
        chunks += 1;
        const horizonMinutes = control?.resumePlan?.horizons[0];
        assert.ok(horizonMinutes);
        const dataset = control?.datasetOverrides?.[horizonMinutes];
        assert.ok(dataset);
        return checkpointedPatchTstChunkResult(
          horizonMinutes,
          control?.resumePlan?.bundleId ?? 'missing-bundle',
          dataset,
          chunks
        );
      }
    };
    const first = await runUnifiedSequenceTrainingSlice(
      'patchtst',
      true,
      undefined,
      dependencies
    );
    assert.equal(first.attempt.action, 'evaluation_chunk_checkpointed');
    assert.equal(first.attempt.completedHeads, 0);
    assert.equal(first.attempt.horizonMinutes, 5);
    assert.equal(first.attempt.scheduleContinuation, true);
    assert.equal(first.attempt.continuationPending, true);
    assert.equal(fetches, 3);

    const resumed = await runUnifiedSequenceTrainingSlice(
      'patchtst',
      false,
      undefined,
      dependencies
    );
    assert.equal(resumed.attempt.action, 'evaluation_chunk_checkpointed');
    assert.equal(resumed.attempt.completedHeads, 0);
    assert.equal(resumed.attempt.horizonMinutes, 5);
    assert.equal(resumed.attempt.scheduleContinuation, true);
    assert.equal(fetches, 3);
    assert.equal(chunks, 2);

    const lost = await runUnifiedSequenceTrainingSlice(
      'patchtst',
      false,
      undefined,
      {
        ...dependencies,
        runTraining: async (_algorithm, _force, _progress, control) => {
          const horizonMinutes = control?.resumePlan?.horizons[0];
          assert.ok(horizonMinutes);
          const dataset = control?.datasetOverrides?.[horizonMinutes];
          assert.ok(dataset);
          const failed = checkpointedPatchTstChunkResult(
            horizonMinutes,
            control?.resumePlan?.bundleId ?? 'missing-bundle',
            dataset,
            chunks
          );
          return {
            ...failed,
            status: 'failed',
            detail: 'PATCHTST_BUNDLE_TRAINING_FAILED',
            horizons: failed.horizons.map((head) => ({
              ...head,
              status: 'failed',
              detail:
                'UNIFIED_PATCHTST_TRAINING_HTTP_422:'
                + 'WALK_FORWARD_CHUNK_INDEX_AHEAD_OF_CHECKPOINT'
            }))
          };
        }
      }
    );
    assert.equal(lost.attempt.action, 'attempt_invalidated');
    assert.equal(lost.attempt.scheduleContinuation, true);
    assert.match(lost.result.detail, /CHUNK_CHECKPOINT_LOST_INVALIDATED/);
    assert.equal(
      await readFile(`${checkpoint.slice(0, -5)}-eurusd.slice.json`)
        .then(() => true, () => false),
      false
    );
  } finally {
    const environmentByKey = {
      checkpoint: 'UNIFIED_PATCHTST_CHECKPOINT_PATH',
      enabled: 'UNIFIED_PATCHTST_CHALLENGER_ENABLED',
      autoRun: 'UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN',
      runOnStart: 'UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START'
    } as const;
    for (const [key, value] of Object.entries(previous)) {
      const environment = environmentByKey[
        key as keyof typeof environmentByKey
      ];
      if (value === undefined) delete process.env[environment];
      else process.env[environment] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});

test('head-sliced resume trains from the exact atomically staged dataset bytes', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'sequence-slice-staged-'));
  const checkpoint = join(directory, 'tcn.json');
  const previous = {
    checkpoint: process.env.UNIFIED_TCN_CHECKPOINT_PATH,
    enabled: process.env.UNIFIED_TCN_CHALLENGER_ENABLED,
    autoRun: process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN,
    runOnStart: process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START
  };
  process.env.UNIFIED_TCN_CHECKPOINT_PATH = checkpoint;
  process.env.UNIFIED_TCN_CHALLENGER_ENABLED = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_AUTO_RUN = 'true';
  process.env.UNIFIED_TCN_CHALLENGER_RUN_ON_START = 'true';
  let sourceLineage = 'original';
  let fetches = 0;
  const trained: Array<{
    horizonMinutes: number;
    datasetVersion: string;
    completeLineages: number;
  }> = [];
  try {
    const runTraining: NonNullable<
      SequenceTrainingSliceDependencies['runTraining']
    > = async (
      algorithm,
      _force,
      _progress,
      control
    ) => {
      const horizonMinutes = control?.resumePlan?.horizons[0];
      assert.ok(horizonMinutes);
      const dataset = control?.datasetOverrides?.[horizonMinutes];
      assert.ok(dataset);
      trained.push({
        horizonMinutes,
        datasetVersion: dataset.datasetVersion,
        completeLineages: Object.keys(
          control?.expectedDatasetLineages ?? {}
        ).length
      });
      return terminalSliceTrainingResult(
        algorithm as 'temporal_cnn' | 'patchtst',
        horizonMinutes,
        control?.resumePlan?.bundleId ?? 'missing-bundle',
        dataset
      );
    };
    const dependencies: SequenceTrainingSliceDependencies = {
      fetchDataset: async (horizonMinutes: number) => {
        fetches += 1;
        return sliceDataset(horizonMinutes, sourceLineage);
      },
      runTraining
    };
    const first = await runUnifiedSequenceTrainingSlice(
      'temporal_cnn',
      true,
      undefined,
      dependencies
    );
    assert.equal(first.attempt.horizonMinutes, 5);
    assert.equal(first.attempt.scheduleContinuation, true);
    assert.equal(fetches, 3);

    // Simulate late-arriving/corrected source rows after the 5m head. Resume
    // must never call the live dataset builder or mix this new lineage into
    // the already-started bundle.
    sourceLineage = 'late-correction';
    const second = await runUnifiedSequenceTrainingSlice(
      'temporal_cnn',
      false,
      undefined,
      dependencies
    );
    assert.equal(second.attempt.horizonMinutes, 15);
    assert.equal(fetches, 3);
    assert.deepEqual(trained, [
      {
        horizonMinutes: 5,
        datasetVersion: 'dataset-5-original',
        completeLineages: 3
      },
      {
        horizonMinutes: 15,
        datasetVersion: 'dataset-15-original',
        completeLineages: 3
      }
    ]);
  } finally {
    for (const [key, value] of Object.entries(previous)) {
      const environment = key === 'checkpoint'
        ? 'UNIFIED_TCN_CHECKPOINT_PATH'
        : key === 'enabled'
          ? 'UNIFIED_TCN_CHALLENGER_ENABLED'
          : key === 'autoRun'
            ? 'UNIFIED_TCN_CHALLENGER_AUTO_RUN'
            : 'UNIFIED_TCN_CHALLENGER_RUN_ON_START';
      if (value === undefined) delete process.env[environment];
      else process.env[environment] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});

test('corrupt staged dataset invalidates the partial bundle instead of mixing a rebuild', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'sequence-slice-corrupt-'));
  const checkpoint = join(directory, 'patchtst.json');
  const prefix = `${checkpoint.slice(0, -5)}-eurusd`;
  const previous = {
    checkpoint: process.env.UNIFIED_PATCHTST_CHECKPOINT_PATH,
    enabled: process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED,
    autoRun: process.env.UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN,
    runOnStart: process.env.UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START
  };
  process.env.UNIFIED_PATCHTST_CHECKPOINT_PATH = checkpoint;
  process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED = 'true';
  process.env.UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN = 'true';
  process.env.UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START = 'true';
  let trainingCalls = 0;
  try {
    const runTraining: NonNullable<
      SequenceTrainingSliceDependencies['runTraining']
    > = async (
      algorithm,
      _force,
      _progress,
      control
    ) => {
      trainingCalls += 1;
      const horizonMinutes = control?.resumePlan?.horizons[0];
      assert.ok(horizonMinutes);
      const dataset = control?.datasetOverrides?.[horizonMinutes];
      assert.ok(dataset);
      return terminalSliceTrainingResult(
        algorithm as 'temporal_cnn' | 'patchtst',
        horizonMinutes,
        control?.resumePlan?.bundleId ?? 'missing-bundle',
        dataset
      );
    };
    const dependencies: SequenceTrainingSliceDependencies = {
      fetchDataset: async (horizonMinutes: number) =>
        sliceDataset(horizonMinutes, 'frozen'),
      runTraining
    };
    await runUnifiedSequenceTrainingSlice(
      'patchtst',
      true,
      undefined,
      dependencies
    );
    assert.equal(trainingCalls, 1);
    await writeFile(`${prefix}.slice.15m.dataset.json`, '{"tampered":true}');

    const resumed = await runUnifiedSequenceTrainingSlice(
      'patchtst',
      false,
      undefined,
      dependencies
    );
    assert.equal(resumed.result.status, 'skipped');
    assert.match(resumed.result.detail, /SLICE_ATTEMPT_INVALIDATED/);
    assert.equal(resumed.attempt.action, 'attempt_invalidated');
    assert.equal(resumed.attempt.scheduleContinuation, true);
    assert.equal(trainingCalls, 1);
    assert.equal(
      await readFile(`${prefix}.slice.json`).then(() => true, () => false),
      false
    );
    assert.equal(
      await readFile(`${prefix}.slice.5m.dataset.json`)
        .then(() => true, () => false),
      false
    );
  } finally {
    const environmentByKey = {
      checkpoint: 'UNIFIED_PATCHTST_CHECKPOINT_PATH',
      enabled: 'UNIFIED_PATCHTST_CHALLENGER_ENABLED',
      autoRun: 'UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN',
      runOnStart: 'UNIFIED_PATCHTST_CHALLENGER_RUN_ON_START'
    } as const;
    for (const [key, value] of Object.entries(previous)) {
      const environment = environmentByKey[
        key as keyof typeof environmentByKey
      ];
      if (value === undefined) delete process.env[environment];
      else process.env[environment] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});

test('overlapping sequence purge includes lookback and forecast horizon', () => {
  assert.equal(sequencePurgeBars(5), 68);
  assert.equal(sequencePurgeBars(15), 78);
  assert.equal(sequencePurgeBars(30), 93);
  assert.throws(() => sequencePurgeBars(10), /UNSUPPORTED_TCN_HORIZON/);
});

test('sequence walk-forward budget defaults to three and is isolated by algorithm', () => {
  const previous = {
    global: process.env.MODEL_WALK_FORWARD_FOLDS,
    tcn: process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS,
    patchtst: process.env.UNIFIED_PATCHTST_WALK_FORWARD_FOLDS
  };
  try {
    process.env.MODEL_WALK_FORWARD_FOLDS = '4';
    delete process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS;
    delete process.env.UNIFIED_PATCHTST_WALK_FORWARD_FOLDS;

    assert.deepEqual(sequenceTrainingBudget('temporal_cnn'), {
      walkForwardFolds: 3
    });
    assert.deepEqual(
      sequenceTrainingRequestEvaluationOptions(
        sequenceTrainingBudget('temporal_cnn')
      ),
      { walk_forward_folds: 3 }
    );
    assert.deepEqual(sequenceTrainingBudget('patchtst'), {
      walkForwardFolds: 3
    });
    assert.deepEqual(
      sequenceTrainingRequestEvaluationOptions(
        sequenceTrainingBudget('patchtst'),
        'patchtst',
        0
      ),
      {
        walk_forward_folds: 3,
        walk_forward_chunk_size: 1,
        walk_forward_chunk_index: 0
      }
    );
    const tcnDefault = sequenceTrainingConfigFingerprint('temporal_cnn');
    const patchDefault = sequenceTrainingConfigFingerprint('patchtst');
    assert.equal(
      sequenceTrainingConfigFingerprint('temporal_cnn'),
      tcnDefault
    );

    process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS = '2';
    assert.deepEqual(sequenceTrainingBudget('temporal_cnn'), {
      walkForwardFolds: 2
    });
    assert.notEqual(
      sequenceTrainingConfigFingerprint('temporal_cnn'),
      tcnDefault
    );
    assert.deepEqual(sequenceTrainingBudget('patchtst'), {
      walkForwardFolds: 3
    });
    assert.equal(sequenceTrainingConfigFingerprint('patchtst'), patchDefault);

    process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS = 'not-a-number';
    assert.deepEqual(sequenceTrainingBudget('temporal_cnn'), {
      walkForwardFolds: 3
    });
  } finally {
    if (previous.global === undefined) {
      delete process.env.MODEL_WALK_FORWARD_FOLDS;
    } else {
      process.env.MODEL_WALK_FORWARD_FOLDS = previous.global;
    }
    if (previous.tcn === undefined) {
      delete process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS;
    } else {
      process.env.UNIFIED_TCN_WALK_FORWARD_FOLDS = previous.tcn;
    }
    if (previous.patchtst === undefined) {
      delete process.env.UNIFIED_PATCHTST_WALK_FORWARD_FOLDS;
    } else {
      process.env.UNIFIED_PATCHTST_WALK_FORWARD_FOLDS = previous.patchtst;
    }
  }
});

test('sequence resource retry only recognizes the fail-before-fit memory guard', () => {
  assert.equal(
    isSequenceTrainingResourceGuardResponse(
      503,
      'TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_714MB_BELOW_768MB'
    ),
    true
  );
  assert.equal(
    isSequenceTrainingResourceGuardResponse(
      500,
      'TRAINING_RESOURCE_GUARD:AVAILABLE_MEMORY_714MB_BELOW_768MB'
    ),
    false
  );
  assert.equal(
    isSequenceTrainingResourceGuardResponse(503, 'MODEL_NOT_READY'),
    false
  );
});

test('PatchTST checkpoint identity is isolated from TCN and model config changes', () => {
  const previous = process.env.MODEL_PATCHTST_D_MODEL;
  process.env.MODEL_PATCHTST_D_MODEL = '64';
  const patchConfig = sequenceTrainingConfigFingerprint('patchtst');
  const dataset = sequenceDatasetFingerprint(
    { trainingSymbol: 'EURUSD', datasetVersion: 'dataset-patch', manifestId: 'manifest-patch' },
    patchConfig,
    'patchtst'
  );
  const checkpoint: SequenceTrainingCheckpoint = {
    schemaVersion: 'unified-sequence-checkpoint-v2',
    algorithm: 'patchtst',
    trainingSymbol: 'EURUSD',
    configFingerprint: patchConfig,
    datasets: { '5': dataset, '15': 'fifteen', '30': 'thirty' },
    bundleId: 'patch-bundle',
    completedAt: '2026-07-27T00:00:00.000Z'
  };
  const lineage = [
    { horizonMinutes: 5, fingerprint: dataset },
    { horizonMinutes: 15, fingerprint: 'fifteen' },
    { horizonMinutes: 30, fingerprint: 'thirty' }
  ];
  assert.equal(
    sequenceCheckpointMatches(
      checkpoint,
      lineage,
      patchConfig,
      'patchtst',
      'EURUSD'
    ),
    true
  );
  assert.equal(
    sequenceCheckpointMatches(
      checkpoint,
      lineage,
      patchConfig,
      'temporal_cnn',
      'EURUSD'
    ),
    false
  );
  process.env.MODEL_PATCHTST_D_MODEL = '128';
  assert.notEqual(sequenceTrainingConfigFingerprint('patchtst'), patchConfig);
  if (previous === undefined) {
    delete process.env.MODEL_PATCHTST_D_MODEL;
  } else {
    process.env.MODEL_PATCHTST_D_MODEL = previous;
  }
});

test('checkpoint key changes with dataset lineage or neural configuration', () => {
  const previous = process.env.MODEL_TCN_EPOCHS;
  process.env.MODEL_TCN_EPOCHS = '24';
  const config = sequenceTrainingConfigFingerprint();
  const first = sequenceDatasetFingerprint(
    { trainingSymbol: 'EURUSD', datasetVersion: 'dataset-a', manifestId: 'manifest-a' },
    config
  );
  const checkpoint: SequenceTrainingCheckpoint = {
    schemaVersion: 'unified-sequence-checkpoint-v2',
    algorithm: 'temporal_cnn',
    trainingSymbol: 'EURUSD',
    configFingerprint: config,
    datasets: { '5': first, '15': 'fifteen', '30': 'thirty' },
    bundleId: 'bundle-a',
    completedAt: '2026-07-27T00:00:00.000Z'
  };
  assert.equal(sequenceCheckpointMatches(checkpoint, [
    { horizonMinutes: 5, fingerprint: first },
    { horizonMinutes: 15, fingerprint: 'fifteen' },
    { horizonMinutes: 30, fingerprint: 'thirty' }
  ], config, 'temporal_cnn', 'EURUSD'), true);
  assert.equal(sequenceCheckpointMatches(checkpoint, [
    { horizonMinutes: 5, fingerprint: 'changed' },
    { horizonMinutes: 15, fingerprint: 'fifteen' },
    { horizonMinutes: 30, fingerprint: 'thirty' }
  ], config, 'temporal_cnn', 'EURUSD'), false);
  assert.equal(sequenceCheckpointMatches(
    { ...checkpoint, trainingSymbol: 'GBPUSD' },
    [
      { horizonMinutes: 5, fingerprint: first },
      { horizonMinutes: 15, fingerprint: 'fifteen' },
      { horizonMinutes: 30, fingerprint: 'thirty' }
    ],
    config,
    'temporal_cnn',
    'EURUSD'
  ), false);
  assert.notEqual(
    first,
    sequenceDatasetFingerprint(
      { trainingSymbol: 'GBPUSD', datasetVersion: 'dataset-a', manifestId: 'manifest-a' },
      config
    )
  );

  process.env.MODEL_TCN_EPOCHS = '25';
  assert.notEqual(sequenceTrainingConfigFingerprint(), config);
  if (previous === undefined) {
    delete process.env.MODEL_TCN_EPOCHS;
  } else {
    process.env.MODEL_TCN_EPOCHS = previous;
  }
});
