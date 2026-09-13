import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { LongRunningJsonResponse } from './long-running-http';
import { aggregateTrainingHeadStatus, qualityGateReasonsFromMetadata } from './training-result-report';
import {
  isTrainingDeferredError,
  isTrainingResourceGuardResponse,
  postModelTrainingJson,
  TrainingDeferredError,
  trainingDeferredDetail
} from './training-http';
import {
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  IMPULSE_LABEL_CONTRACT_VERSION,
  UNIFIED_SAMPLE_WEIGHT_CONTRACT,
  UNIFIED_STATE_VERSION,
  unifiedTrainingSymbols,
  isUnifiedDatasetBuildTimeout,
  isUnifiedDatasetTransportFailure,
  unifiedAverageUniquenessWeights,
  unifiedDatasetRequestTimeoutMs,
  unifiedFastProfitSampleWeights
} from './unified-market-training';

const sequenceContractVersion = 'causal-sequence-v1';
export const fastProfitAuxiliaryContractVersion =
  'fast-profit-multitask-sequence-v2';
const sequenceLength = 64;
const cadenceSeconds = 60;
const horizons = [5, 15, 30] as const;
export type SequenceHorizon = typeof horizons[number];
export type SequenceChallengerAlgorithm =
  | 'temporal_cnn'
  | 'patchtst'
  | 'causal_ssm';

type SequenceAlgorithmConfig = {
  algorithm: SequenceChallengerAlgorithm;
  architecture: 'causal_tcn_v1' | 'patchtst_lite_v1' | 'causal_ssm_v1';
  component:
    | 'unified_sequence_challenger_bundle'
    | 'unified_patchtst_challenger_bundle'
    | 'unified_causal_ssm_challenger_bundle';
  envPrefix: 'UNIFIED_TCN' | 'UNIFIED_PATCHTST' | 'UNIFIED_CAUSAL_SSM';
  checkpointEnvironment:
    | 'UNIFIED_TCN_CHECKPOINT_PATH'
    | 'UNIFIED_PATCHTST_CHECKPOINT_PATH'
    | 'UNIFIED_CAUSAL_SSM_CHECKPOINT_PATH';
  checkpointFilename: string;
  bundlePrefix: string;
  modelConfigKeys: readonly string[];
  label: 'TCN' | 'PATCHTST' | 'CAUSAL_SSM';
};

const sequenceAlgorithmConfigs: Record<
  SequenceChallengerAlgorithm,
  SequenceAlgorithmConfig
> = {
  temporal_cnn: {
    algorithm: 'temporal_cnn',
    architecture: 'causal_tcn_v1',
    component: 'unified_sequence_challenger_bundle',
    envPrefix: 'UNIFIED_TCN',
    checkpointEnvironment: 'UNIFIED_TCN_CHECKPOINT_PATH',
    checkpointFilename: 'unified-sequence-challenger.json',
    bundlePrefix: 'unified-tcn',
    modelConfigKeys: [
      'MODEL_TCN_SEQUENCE_LENGTH',
      'MODEL_TCN_CADENCE_SECONDS',
      'MODEL_TCN_HIDDEN_CHANNELS',
      'MODEL_TCN_LEVELS',
      'MODEL_TCN_KERNEL_SIZE',
      'MODEL_TCN_DROPOUT',
      'MODEL_TCN_EPOCHS',
      'MODEL_TCN_BATCH_SIZE',
      'MODEL_TCN_LEARNING_RATE',
      'MODEL_TCN_WEIGHT_DECAY',
      'MODEL_TCN_CLASS_WEIGHT',
      'MODEL_TCN_DEVICE',
      'MODEL_TCN_NUM_THREADS',
      'MODEL_SEQUENCE_AUXILIARY_LOSS_WEIGHT',
      'MODEL_SEQUENCE_PRETRAIN_EPOCHS',
      'MODEL_SEQUENCE_PRETRAIN_MASK_RATIO'
    ],
    label: 'TCN'
  },
  patchtst: {
    algorithm: 'patchtst',
    architecture: 'patchtst_lite_v1',
    component: 'unified_patchtst_challenger_bundle',
    envPrefix: 'UNIFIED_PATCHTST',
    checkpointEnvironment: 'UNIFIED_PATCHTST_CHECKPOINT_PATH',
    checkpointFilename: 'unified-patchtst-challenger.json',
    bundlePrefix: 'unified-patchtst',
    modelConfigKeys: [
      'MODEL_PATCHTST_PATCH_LENGTH',
      'MODEL_PATCHTST_PATCH_STRIDE',
      'MODEL_PATCHTST_D_MODEL',
      'MODEL_PATCHTST_N_HEADS',
      'MODEL_PATCHTST_ENCODER_LAYERS',
      'MODEL_PATCHTST_FEEDFORWARD_MULTIPLIER',
      'MODEL_PATCHTST_DROPOUT',
      'MODEL_PATCHTST_EPOCHS',
      'MODEL_PATCHTST_BATCH_SIZE',
      'MODEL_PATCHTST_LEARNING_RATE',
      'MODEL_PATCHTST_WEIGHT_DECAY',
      'MODEL_PATCHTST_CLASS_WEIGHT',
      'MODEL_PATCHTST_DEVICE',
      'MODEL_PATCHTST_NUM_THREADS',
      'MODEL_SEQUENCE_AUXILIARY_LOSS_WEIGHT',
      'MODEL_SEQUENCE_PRETRAIN_EPOCHS',
      'MODEL_SEQUENCE_PRETRAIN_MASK_RATIO'
    ],
    label: 'PATCHTST'
  },
  causal_ssm: {
    algorithm: 'causal_ssm',
    architecture: 'causal_ssm_v1',
    component: 'unified_causal_ssm_challenger_bundle',
    envPrefix: 'UNIFIED_CAUSAL_SSM',
    checkpointEnvironment: 'UNIFIED_CAUSAL_SSM_CHECKPOINT_PATH',
    checkpointFilename: 'unified-causal-ssm-challenger.json',
    bundlePrefix: 'unified-causal-ssm',
    modelConfigKeys: [
      'MODEL_SSM_D_MODEL',
      'MODEL_SSM_D_STATE',
      'MODEL_SSM_LAYERS',
      'MODEL_SSM_FEEDFORWARD_MULTIPLIER',
      'MODEL_SSM_DROPOUT',
      'MODEL_SSM_EPOCHS',
      'MODEL_SSM_BATCH_SIZE',
      'MODEL_SSM_LEARNING_RATE',
      'MODEL_SSM_WEIGHT_DECAY',
      'MODEL_SSM_CLASS_WEIGHT',
      'MODEL_SSM_DEVICE',
      'MODEL_SSM_NUM_THREADS',
      'MODEL_SEQUENCE_AUXILIARY_LOSS_WEIGHT',
      'MODEL_SEQUENCE_PRETRAIN_EPOCHS',
      'MODEL_SEQUENCE_PRETRAIN_MASK_RATIO'
    ],
    label: 'CAUSAL_SSM'
  }
};

export type SequenceRow = {
  timestamp: string;
  availableTime: string;
  symbol: string;
  sequenceWindowId: string;
  features: number[];
  label: -1 | 0 | 1;
  returnValue: number;
  longReturn: number;
  shortReturn: number;
  transactionCost: number;
  impulseDefinitionVersion?: string | null;
  impulseLabel?: 0 | 1 | null;
  impulseDirection?: -1 | 0 | 1 | null;
  impulseStrength?: 0 | 1 | 2 | 3 | null;
  impulseTargetRiskReward?: 0 | 1 | 1.5 | 2 | null;
  impulseBarsTo0p5R?: number | null;
  impulseBarsTo1R?: number | null;
  impulseBarsTo1p5R?: number | null;
  impulseBarsTo2R?: number | null;
  impulseMaxFavorableMove5mR?: number | null;
  impulseMaxAdverseMove5mR?: number | null;
};

export type FastProfitAuxiliaryTargets = {
  contract_version: typeof fastProfitAuxiliaryContractVersion;
  fast_profit_bars_to_0p5r: number[];
  fast_profit_bars_to_1r: number[];
  fast_profit_bars_to_1p5r: number[];
  fast_profit_bars_to_2r: number[];
  fast_profit_direction: Array<-1 | 0 | 1>;
  max_favorable_move_r: number[];
  max_adverse_move_r: number[];
};

/**
 * Build leakage-safe auxiliary outcomes for the five-minute sequence head.
 *
 * A zero arrival time means the barrier was not reached inside the complete
 * five-bar label window; it is not an input feature.  The helper fails closed
 * for old/mixed label contracts so a partially upgraded API cannot silently
 * teach the neural head with incompatible semantics.
 */
export function sequenceFastProfitAuxiliaryTargets(
  rows: readonly SequenceRow[],
  horizonMinutes: number
): FastProfitAuxiliaryTargets | undefined {
  if (horizonMinutes !== 5 || rows.length === 0) return undefined;
  const compatible = rows.every((row) =>
    row.impulseDefinitionVersion === IMPULSE_LABEL_CONTRACT_VERSION
    && (row.impulseLabel === 0 || row.impulseLabel === 1)
    && (row.impulseDirection === -1
      || row.impulseDirection === 0
      || row.impulseDirection === 1)
    && (row.impulseBarsTo0p5R === null
      || (typeof row.impulseBarsTo0p5R === 'number'
        && Number.isInteger(row.impulseBarsTo0p5R)
        && row.impulseBarsTo0p5R >= 1
        && row.impulseBarsTo0p5R <= 5))
    && (row.impulseBarsTo1R === null
      || (typeof row.impulseBarsTo1R === 'number'
        && typeof row.impulseBarsTo0p5R === 'number'
        && row.impulseBarsTo0p5R <= row.impulseBarsTo1R))
    && typeof row.impulseMaxFavorableMove5mR === 'number'
    && Number.isFinite(row.impulseMaxFavorableMove5mR)
    && row.impulseMaxFavorableMove5mR >= 0
    && typeof row.impulseMaxAdverseMove5mR === 'number'
    && Number.isFinite(row.impulseMaxAdverseMove5mR)
    && row.impulseMaxAdverseMove5mR >= 0
  );
  if (!compatible) return undefined;
  const arrival = (value: number | null | undefined): number =>
    typeof value === 'number' && Number.isInteger(value) && value >= 1 && value <= 5
      ? value
      : 0;
  return {
    contract_version: fastProfitAuxiliaryContractVersion,
    fast_profit_bars_to_0p5r: rows.map(
      (row) => arrival(row.impulseBarsTo0p5R)
    ),
    fast_profit_bars_to_1r: rows.map((row) => arrival(row.impulseBarsTo1R)),
    fast_profit_bars_to_1p5r: rows.map((row) => arrival(row.impulseBarsTo1p5R)),
    fast_profit_bars_to_2r: rows.map((row) => arrival(row.impulseBarsTo2R)),
    fast_profit_direction: rows.map((row) => row.impulseDirection!),
    max_favorable_move_r: rows.map(
      (row) => row.impulseMaxFavorableMove5mR!
    ),
    max_adverse_move_r: rows.map(
      (row) => row.impulseMaxAdverseMove5mR!
    )
  };
}

export type SequenceDataset = {
  trainingSymbol: string;
  datasetVersion: string;
  manifestId: string;
  stateVersion: string;
  featureSetVersion: string;
  costModelVersion: string;
  featureNames: string[];
  rows: SequenceRow[];
  sequenceCount: number;
  executionPlan: Record<string, unknown>;
};

type TrainingResponse = {
  model_version?: string;
  status?: 'trained' | 'rejected' | 'partial';
  metrics?: Record<string, number>;
  metadata?: Record<string, unknown>;
  detail?: unknown;
};

export type SequenceTrainingCheckpoint = {
  schemaVersion: 'unified-sequence-checkpoint-v2';
  algorithm: SequenceChallengerAlgorithm;
  trainingSymbol: string;
  configFingerprint: string;
  datasets: Record<string, string>;
  bundleId: string;
  completedAt: string;
};

export type UnifiedSequenceTrainingProgress = {
  trainingSymbol?: string;
  phase:
    | 'loading_dataset'
    | 'dataset_ready'
    | 'training_head'
    | 'head_completed'
    | 'checkpointed';
  horizonMinutes: number;
  completedHeads: number;
  totalHeads: number;
  progress: number;
  rows?: number;
  sequences?: number;
  status?: string;
  version?: string;
  trainingBudget: SequenceTrainingBudget;
  liveFit?: {
    stage: string;
    percent: number;
    fold?: number;
    totalFolds?: number;
    seedIndex?: number;
    totalSeeds?: number;
    epoch?: number;
    totalEpochs?: number;
    completedEvaluations?: number;
    totalEvaluations?: number;
    elapsedSeconds?: number;
    etaSeconds?: number;
  };
};

export type SequenceTrainingBudget = {
  walkForwardFolds: number;
};

export type UnifiedSequenceTrainingResult = {
  component:
    | 'unified_sequence_challenger_bundle'
    | 'unified_patchtst_challenger_bundle'
    | 'unified_causal_ssm_challenger_bundle';
  algorithm: SequenceChallengerAlgorithm;
  architecture: 'causal_tcn_v1' | 'patchtst_lite_v1' | 'causal_ssm_v1';
  stage: 'candidate_shadow';
  researchOnly: true;
  executionAllowed: false;
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  horizons: Array<{
    trainingSymbol: string;
    horizonMinutes: number;
    status: string;
    rows?: number;
    sequences?: number;
    version?: string;
    metrics?: Record<string, number>;
    detail?: string;
    qualityGateReasons?: string[];
  }>;
  bundleId?: string;
  bundleIds?: Record<string, string>;
  bundleVersion?: string;
  checkpointed?: boolean;
  configFingerprint: string;
  trainingBudget: SequenceTrainingBudget;
};

type DatasetEnvelope = {
  success?: boolean;
  data?: {
    datasetVersion?: unknown;
    manifest?: Record<string, unknown>;
    featureNames?: unknown;
    rows?: unknown;
    sequenceContract?: Record<string, unknown>;
    metadata?: Record<string, unknown>;
  };
  error?: string | null;
};

type CandidateBundleEnvelope = {
  success?: boolean;
  data?: unknown;
  error?: string | null;
};

export type SequenceDatasetLineage = {
  trainingSymbol: string;
  horizonMinutes: SequenceHorizon;
  datasetVersion: string;
  datasetManifestId: string;
  fingerprint: string;
};

export type StagedSequenceDatasetDescriptor = SequenceDatasetLineage & {
  contentSha256: string;
  byteLength: number;
  rows: number;
  sequences: number;
};

export type SequenceAlgorithmTrainingControl = {
  trainingSymbol?: string;
  resumePlan?: { horizons: SequenceHorizon[]; bundleId?: string };
  bypassInterval?: boolean;
  asOf?: string;
  finalizePartialCheckpoint?: boolean;
  expectedDatasetFingerprints?: Partial<Record<SequenceHorizon, string>>;
  datasetOverrides?: Partial<Record<SequenceHorizon, SequenceDataset>>;
  expectedDatasetLineages?: Partial<
    Record<SequenceHorizon, SequenceDatasetLineage>
  >;
  walkForwardChunkIndex?: number;
};

export type PartialSequenceCheckpointInput = {
  algorithm: SequenceChallengerAlgorithm;
  trainingSymbol: string;
  bundleId: string;
  configFingerprint: string;
  selectedLineages: ReadonlyArray<SequenceDatasetLineage>;
};

export type PartialSequenceCheckpointDependencies = {
  registryConfirmsCompleteBundle: (
    algorithm: SequenceChallengerAlgorithm,
    bundleId: string,
    expectedLineages: ReadonlyArray<SequenceDatasetLineage>
  ) => Promise<boolean>;
  loadMissingHorizonLineage: (
    horizonMinutes: SequenceHorizon
  ) => Promise<SequenceDatasetLineage>;
  persistCheckpoint: (
    checkpoint: SequenceTrainingCheckpoint
  ) => Promise<void>;
  now?: () => Date;
};

export type FullSequenceCheckpointRecoveryInput = {
  algorithm: SequenceChallengerAlgorithm;
  trainingSymbol: string;
  configFingerprint: string;
  lineages: ReadonlyArray<SequenceDatasetLineage>;
  force: boolean;
  partialResume: boolean;
};

export type FullSequenceCheckpointRecoveryDependencies = {
  latestMatchingBundleId: (
    algorithm: SequenceChallengerAlgorithm,
    expectedLineages: ReadonlyArray<SequenceDatasetLineage>
  ) => Promise<string | null>;
  persistCheckpoint: (
    checkpoint: SequenceTrainingCheckpoint
  ) => Promise<void>;
  now?: () => Date;
};

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const trainingBase = (): string =>
  (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const internalSecret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const truthy = (name: string, fallback = false): boolean =>
  (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const finite = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : Number.NaN;
const safeDetail = (value: unknown): string =>
  typeof value === 'string'
    ? value.slice(0, 500)
    : value === undefined
      ? 'UNKNOWN'
      : JSON.stringify(value).slice(0, 500);
const delay = (milliseconds: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, milliseconds));
const retryableWindowsRenameErrors = new Set(['EPERM', 'EACCES', 'EBUSY']);

async function replaceSequenceFileAtomically(
  source: string,
  destination: string
): Promise<void> {
  for (let attempt = 0; attempt < 9; attempt += 1) {
    try {
      await rename(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (
        !retryableWindowsRenameErrors.has(code)
        || attempt === 8
      ) throw error;
      await delay(Math.min(1_000, 25 * (2 ** attempt)));
    }
  }
}

export function isSequenceTrainingResourceGuardResponse(
  statusCode: number,
  detail: unknown
): boolean {
  return isTrainingResourceGuardResponse(statusCode, { detail });
}

async function postSequenceTraining(
  config: SequenceAlgorithmConfig,
  payload: unknown,
  timeoutMs: number,
  onLiveProgress?: (progress: NonNullable<UnifiedSequenceTrainingProgress['liveFit']>) => void
): Promise<LongRunningJsonResponse<TrainingResponse>> {
  const configuredAttempts = Number.parseInt(
    process.env[`${config.envPrefix}_RESOURCE_RETRY_ATTEMPTS`] ?? '3',
    10
  );
  const maximumAttempts = Math.max(
    1,
    Math.min(10, Number.isFinite(configuredAttempts) ? configuredAttempts : 3)
  );
  const configuredDelaySeconds = Number.parseInt(
    process.env[`${config.envPrefix}_RESOURCE_RETRY_SECONDS`] ?? '30',
    10
  );
  const retryDelayMs = Math.max(
    5,
    Math.min(
      300,
      Number.isFinite(configuredDelaySeconds) ? configuredDelaySeconds : 30
    )
  ) * 1_000;
  let response: LongRunningJsonResponse<TrainingResponse>;
  for (let attempt = 1; attempt <= maximumAttempts; attempt += 1) {
    const expectedRunId = typeof payload === 'object' && payload !== null
      && typeof (payload as { run_id?: unknown }).run_id === 'string'
      ? (payload as { run_id: string }).run_id
      : null;
    let polling = false;
    const timer = onLiveProgress && expectedRunId ? setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const health = await fetch(`${trainingBase()}/health`, {
          signal: AbortSignal.timeout(2_000)
        });
        const body = await health.json() as { trainingProgress?: Record<string, unknown> | null };
        const row = body.trainingProgress;
        if (!health.ok || !row || row.runId !== expectedRunId) return;
        const percent = typeof row.percent === 'number' ? row.percent : NaN;
        const stage = typeof row.stage === 'string' ? row.stage : '';
        if (!Number.isFinite(percent) || !stage) return;
        const numberValue = (key: string): number | undefined =>
          typeof row[key] === 'number' && Number.isFinite(row[key])
            ? row[key] as number
            : undefined;
        onLiveProgress({
          stage,
          percent,
          fold: numberValue('fold'),
          totalFolds: numberValue('totalFolds'),
          seedIndex: numberValue('seedIndex'),
          totalSeeds: numberValue('totalSeeds'),
          epoch: numberValue('epoch'),
          totalEpochs: numberValue('totalEpochs'),
          completedEvaluations: numberValue('completedEvaluations'),
          totalEvaluations: numberValue('totalEvaluations'),
          elapsedSeconds: numberValue('elapsedSeconds'),
          etaSeconds: numberValue('etaSeconds')
        });
      } catch {
        // Live telemetry is advisory and must never interrupt training.
      } finally {
        polling = false;
      }
    }, 5_000) : null;
    try {
      response = await postModelTrainingJson<TrainingResponse>(
        `${trainingBase()}/train`,
        payload,
        {
        timeoutMs,
        idempotent: true,
        transportRetries: 1,
        waitForBusy: false,
        // Sequence heads retain their short memory-recovery loop below.
        deferResourceGuard: false
        }
      );
    } finally {
      if (timer) clearInterval(timer);
    }
    if (
      !isSequenceTrainingResourceGuardResponse(
        response.statusCode,
        response.body?.detail
      )
    ) return response;
    if (attempt === maximumAttempts) {
      throw new TrainingDeferredError(
        typeof response.body?.detail === 'string'
          ? response.body.detail
          : `${config.envPrefix}_RESOURCE_GUARD`
      );
    }
    // A resource-guard response means no fit started, so retrying the same
    // run id is idempotent. The pause lets Python cleanup and the OS reclaim
    // the previous neural head before this head is admitted.
    await delay(retryDelayMs);
  }
  throw new Error(`${config.envPrefix}_RESOURCE_RETRY_STATE_INVALID`);
}
const checkpointPath = (config: SequenceAlgorithmConfig, trainingSymbol?: string): string => {
  const base = resolve(
    process.env[config.checkpointEnvironment]
      ?? resolve(
        __dirname,
        `../../../storage/training-checkpoints/${config.checkpointFilename}`
      )
  );
  const symbol = trainingSymbol?.trim().toLowerCase();
  if (!symbol) return base;
  return base.endsWith('.json')
    ? `${base.slice(0, -5)}-${symbol}.json`
    : `${base}-${symbol}.json`;
};

export function sequenceResumePlan(
  algorithm: SequenceChallengerAlgorithm
): {
  horizons: SequenceHorizon[];
  bundleId?: string;
} {
  const prefix = sequenceAlgorithmConfigs[algorithm].envPrefix;
  const rawHorizons = (process.env[`${prefix}_RESUME_HORIZONS`] ?? '').trim();
  const rawBundleId = (process.env[`${prefix}_RESUME_BUNDLE_ID`] ?? '').trim();
  if (!rawHorizons && !rawBundleId) return { horizons: [...horizons] };
  if (!rawHorizons || !rawBundleId) {
    throw new Error(`${prefix}_RESUME_CONFIG_INCOMPLETE`);
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/.test(rawBundleId)) {
    throw new Error(`${prefix}_RESUME_BUNDLE_ID_INVALID`);
  }
  const tokens = rawHorizons
    .split(',')
    .map((value) => Number.parseInt(value.trim(), 10));
  if (
    !tokens.length
    || tokens.some((value) => !horizons.includes(value as SequenceHorizon))
  ) {
    throw new Error(`${prefix}_RESUME_HORIZONS_INVALID`);
  }
  const selected = horizons.filter((value) => tokens.includes(value));
  if (!selected.length || selected.length === horizons.length) {
    throw new Error(`${prefix}_RESUME_MUST_BE_PARTIAL`);
  }
  return { horizons: selected, bundleId: rawBundleId };
}

const runtimeByAlgorithm: Record<
  SequenceChallengerAlgorithm,
  {
    nextRunAtBySymbol: Map<string, number>;
    running: boolean;
    initializedSymbols: Set<string>;
  }
> = {
  temporal_cnn: {
    nextRunAtBySymbol: new Map(),
    running: false,
    initializedSymbols: new Set()
  },
  patchtst: {
    nextRunAtBySymbol: new Map(),
    running: false,
    initializedSymbols: new Set()
  },
  causal_ssm: {
    nextRunAtBySymbol: new Map(),
    running: false,
    initializedSymbols: new Set()
  }
};

export function sequenceTrainingBudget(
  algorithm: SequenceChallengerAlgorithm = 'temporal_cnn'
): SequenceTrainingBudget {
  const config = sequenceAlgorithmConfigs[algorithm];
  const parsed = Number.parseInt(
    process.env[`${config.envPrefix}_WALK_FORWARD_FOLDS`] ?? '3',
    10
  );
  return {
    walkForwardFolds: Number.isInteger(parsed) && parsed >= 1 && parsed <= 10
      ? parsed
      : 3
  };
}

export function sequenceTrainingRequestEvaluationOptions(
  trainingBudget: SequenceTrainingBudget,
  algorithm: SequenceChallengerAlgorithm = 'temporal_cnn',
  walkForwardChunkIndex?: number
): {
  walk_forward_folds: number;
  walk_forward_chunk_size?: number;
  walk_forward_chunk_index?: number;
} {
  const chunkEnabled = algorithm === 'patchtst'
    && Number.isInteger(walkForwardChunkIndex)
    && Number(walkForwardChunkIndex) >= 0;
  const chunkSize = chunkEnabled
    ? Math.max(
        1,
        Math.min(
          8,
          Number.parseInt(
            process.env.UNIFIED_PATCHTST_WALK_FORWARD_CHUNK_SIZE ?? '1',
            10
          ) || 1
        )
      )
    : undefined;
  return {
    walk_forward_folds: trainingBudget.walkForwardFolds,
    ...(chunkSize === undefined
      ? {}
      : {
          walk_forward_chunk_size: chunkSize,
          walk_forward_chunk_index: walkForwardChunkIndex
        })
  };
}

export function sequenceTrainingConfigFingerprint(
  algorithm: SequenceChallengerAlgorithm = 'temporal_cnn'
): string {
  const config = sequenceAlgorithmConfigs[algorithm];
  const trainingBudget = sequenceTrainingBudget(algorithm);
  const values = Object.fromEntries(
    config.modelConfigKeys.map((key) => [key, process.env[key] ?? null])
  );
  return createHash('sha256')
    .update(JSON.stringify({
      algorithm,
      contract: sequenceContractVersion,
      fastProfitAuxiliaryContract: fastProfitAuxiliaryContractVersion,
      impulseLabelContract: IMPULSE_LABEL_CONTRACT_VERSION,
      sampleWeightContract: UNIFIED_SAMPLE_WEIGHT_CONTRACT,
      sequenceLength,
      cadenceSeconds,
      trainingBudget,
      evaluationGate: {
        sequenceMinimumFolds:
          process.env.MODEL_SEQUENCE_MIN_WALK_FORWARD_FOLDS ?? null,
        minimumSeeds: process.env.MODEL_WALK_FORWARD_MIN_SEEDS ?? null
      },
      temporalReplay: {
        historyBars: process.env.UNIFIED_MARKET_HISTORY_BARS ?? null,
        historyWindows: process.env.UNIFIED_MARKET_HISTORY_WINDOWS ?? null,
        recentWindowShare:
          process.env.UNIFIED_MARKET_RECENT_WINDOW_SHARE ?? '0.30',
        fitRecencyHalfLifeDays:
          process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS ?? '30',
        fitRecencyMinimumMultiplier:
          process.env.UNIFIED_FIT_RECENCY_MIN_MULTIPLIER ?? '0.85',
        fitRecencyMaximumMultiplier:
          process.env.UNIFIED_FIT_RECENCY_MAX_MULTIPLIER ?? '1.25'
      },
      values
    }))
    .digest('hex');
}

export function sequenceDatasetFingerprint(
  dataset: Pick<SequenceDataset, 'trainingSymbol' | 'datasetVersion' | 'manifestId'>,
  configFingerprint: string,
  algorithm: SequenceChallengerAlgorithm = 'temporal_cnn'
): string {
  return createHash('sha256')
    .update(JSON.stringify({
      algorithm,
      trainingSymbol: dataset.trainingSymbol,
      datasetVersion: dataset.datasetVersion,
      manifestId: dataset.manifestId,
      configFingerprint
    }))
    .digest('hex');
}

export function sequenceCheckpointMatches(
  checkpoint: SequenceTrainingCheckpoint | null,
  datasets: ReadonlyArray<{
    horizonMinutes: number;
    fingerprint: string;
  }>,
  configFingerprint: string,
  algorithm: SequenceChallengerAlgorithm = 'temporal_cnn',
  expectedTrainingSymbol?: string
): boolean {
  const trainingSymbol = expectedTrainingSymbol?.trim().toUpperCase() ?? '';
  return checkpoint !== null
    && checkpoint.schemaVersion === 'unified-sequence-checkpoint-v2'
    && checkpoint.algorithm === algorithm
    && Boolean(trainingSymbol)
    && checkpoint.trainingSymbol === trainingSymbol
    && checkpoint.configFingerprint === configFingerprint
    && datasets.length === horizons.length
    && datasets.every(({ horizonMinutes, fingerprint }) =>
      checkpoint.datasets[String(horizonMinutes)] === fingerprint);
}

async function readCheckpoint(
  config: SequenceAlgorithmConfig,
  trainingSymbol?: string
): Promise<SequenceTrainingCheckpoint | null> {
  try {
    const parsed = JSON.parse(
      await readFile(checkpointPath(config, trainingSymbol), 'utf8')
    ) as SequenceTrainingCheckpoint;
    if (
      parsed?.schemaVersion !== 'unified-sequence-checkpoint-v2'
      || parsed.algorithm !== config.algorithm
      || !parsed.trainingSymbol
      || (trainingSymbol && parsed.trainingSymbol !== trainingSymbol.trim().toUpperCase())
      || typeof parsed.configFingerprint !== 'string'
      || !parsed.datasets
      || typeof parsed.datasets !== 'object'
    ) return null;
    return parsed;
  } catch {
    return null;
  }
}

async function writeCheckpoint(
  checkpoint: SequenceTrainingCheckpoint,
  config: SequenceAlgorithmConfig
): Promise<void> {
  const target = checkpointPath(config, checkpoint.trainingSymbol);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify(checkpoint, null, 2), {
    encoding: 'utf8',
    flag: 'wx'
  });
  try {
    await replaceSequenceFileAtomically(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

export function sequenceRegistryConfirmsCompleteBundle(
  value: unknown,
  algorithm: SequenceChallengerAlgorithm,
  bundleId: string,
  expectedLineages: ReadonlyArray<SequenceDatasetLineage>
): boolean {
  const validIdentifier = (identifier: string, maximumLength: number): boolean =>
    identifier.trim() === identifier
    && identifier.length > 0
    && identifier.length <= maximumLength
    && !/[\u0000-\u001f\u007f]/.test(identifier);
  if (expectedLineages.length !== horizons.length) return false;
  const trainingSymbols = new Set(expectedLineages.map((lineage) => lineage.trainingSymbol));
  if (trainingSymbols.size !== 1) return false;
  const trainingSymbol = [...trainingSymbols][0]!;
  const lineageByHorizon = new Map<SequenceHorizon, SequenceDatasetLineage>();
  for (const lineage of expectedLineages) {
    if (
      !horizons.includes(lineage.horizonMinutes)
      || lineageByHorizon.has(lineage.horizonMinutes)
      || !validIdentifier(lineage.datasetVersion, 240)
      || !validIdentifier(lineage.datasetManifestId, 160)
      || !lineage.fingerprint
    ) return false;
    lineageByHorizon.set(lineage.horizonMinutes, lineage);
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const bundle = value as Record<string, unknown>;
  if (
    bundle.bundleId !== bundleId
    || bundle.trainingSymbol !== trainingSymbol
    || bundle.candidateShadow !== true
    || bundle.executionEligible !== false
    || bundle.requestedAlgorithm !== algorithm
    || !Array.isArray(bundle.heads)
    || bundle.heads.length !== horizons.length
  ) return false;
  const architecture = sequenceAlgorithmConfigs[algorithm].architecture;
  const expectedModelTypes = new Set(
    horizons.map((horizon) => `unified_market_${horizon}m`)
  );
  const seenModelTypes = new Set<string>();
  for (const value of bundle.heads) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return false;
    }
    const head = value as Record<string, unknown>;
    const modelType = typeof head.modelType === 'string'
      ? head.modelType
      : '';
    const horizonMinutes = horizons.find(
      (horizon) => modelType === `unified_market_${horizon}m`
    );
    const expectedLineage = horizonMinutes === undefined
      ? undefined
      : lineageByHorizon.get(horizonMinutes);
    if (
      !expectedModelTypes.has(modelType)
      || seenModelTypes.has(modelType)
      || !expectedLineage
      || head.bundleId !== bundleId
      || head.trainingSymbol !== trainingSymbol
      || head.algorithm !== algorithm
      || head.architecture !== architecture
      || (head.status !== 'trained' && head.status !== 'rejected')
      || head.researchOnly !== true
      || head.executionEligible !== false
      || head.datasetVersion !== expectedLineage.datasetVersion
      || head.datasetManifestId !== expectedLineage.datasetManifestId
    ) return false;
    seenModelTypes.add(modelType);
  }
  return seenModelTypes.size === horizons.length;
}

async function fetchLatestCandidateBundle(
  algorithm: SequenceChallengerAlgorithm,
  trainingSymbol: string
): Promise<unknown | null> {
  try {
    const query = new URLSearchParams({ algorithm, symbol: trainingSymbol });
    const response = await fetch(
      `${apiBase()}/v1/models/unified-market/`
      + `latest-candidate-shadow-bundle?${query.toString()}`,
      {
        headers: { 'x-internal-secret': internalSecret() },
        signal: AbortSignal.timeout(30_000)
      }
    );
    const payload = await response.json().catch(() => null) as
      CandidateBundleEnvelope | null;
    return response.ok && payload?.success === true
      ? payload.data ?? null
      : null;
  } catch {
    return null;
  }
}

async function registryConfirmsCompleteBundle(
  algorithm: SequenceChallengerAlgorithm,
  bundleId: string,
  expectedLineages: ReadonlyArray<SequenceDatasetLineage>
): Promise<boolean> {
  const trainingSymbol = expectedLineages[0]?.trainingSymbol ?? '';
  if (!trainingSymbol) return false;
  const bundle = await fetchLatestCandidateBundle(algorithm, trainingSymbol);
  return sequenceRegistryConfirmsCompleteBundle(
    bundle,
    algorithm,
    bundleId,
    expectedLineages
  );
}

async function latestMatchingBundleId(
  algorithm: SequenceChallengerAlgorithm,
  expectedLineages: ReadonlyArray<SequenceDatasetLineage>
): Promise<string | null> {
  const trainingSymbol = expectedLineages[0]?.trainingSymbol ?? '';
  if (!trainingSymbol) return null;
  const bundle = await fetchLatestCandidateBundle(algorithm, trainingSymbol);
  if (!bundle || typeof bundle !== 'object' || Array.isArray(bundle)) {
    return null;
  }
  const bundleId = (bundle as Record<string, unknown>).bundleId;
  if (
    typeof bundleId !== 'string'
    || !/^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/.test(bundleId)
  ) return null;
  return sequenceRegistryConfirmsCompleteBundle(
    bundle,
    algorithm,
    bundleId,
    expectedLineages
  )
    ? bundleId
    : null;
}

export async function finalizePartialSequenceCheckpoint(
  input: PartialSequenceCheckpointInput,
  dependencies: PartialSequenceCheckpointDependencies
): Promise<boolean> {
  try {
    if (
      !/^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/.test(input.bundleId)
      || !input.trainingSymbol
      || !input.configFingerprint
      || input.selectedLineages.length < 1
      || input.selectedLineages.length >= horizons.length
    ) return false;
    const lineages = new Map<SequenceHorizon, SequenceDatasetLineage>();
    for (const selected of input.selectedLineages) {
      if (
        !horizons.includes(selected.horizonMinutes)
        || !selected.fingerprint
        || selected.trainingSymbol !== input.trainingSymbol
        || !selected.datasetVersion
        || !selected.datasetManifestId
        || lineages.has(selected.horizonMinutes)
      ) return false;
      lineages.set(selected.horizonMinutes, selected);
    }
    for (const horizonMinutes of horizons) {
      if (lineages.has(horizonMinutes)) continue;
      const lineage = await dependencies.loadMissingHorizonLineage(
        horizonMinutes
      );
      if (
        lineage.horizonMinutes !== horizonMinutes
        || lineage.trainingSymbol !== input.trainingSymbol
        || !lineage.datasetVersion
        || !lineage.datasetManifestId
        || !lineage.fingerprint
      ) return false;
      lineages.set(horizonMinutes, lineage);
    }
    if (lineages.size !== horizons.length) return false;
    const completeLineages = horizons.map(
      (horizonMinutes) => lineages.get(horizonMinutes)!
    );
    if (
      !await dependencies.registryConfirmsCompleteBundle(
        input.algorithm,
        input.bundleId,
        completeLineages
      )
    ) return false;
    await dependencies.persistCheckpoint({
      schemaVersion: 'unified-sequence-checkpoint-v2',
      algorithm: input.algorithm,
      trainingSymbol: input.trainingSymbol,
      configFingerprint: input.configFingerprint,
      datasets: Object.fromEntries(
        horizons.map((horizonMinutes) => [
          String(horizonMinutes),
          lineages.get(horizonMinutes)!.fingerprint
        ])
      ),
      bundleId: input.bundleId,
      completedAt: (dependencies.now?.() ?? new Date()).toISOString()
    });
    return true;
  } catch {
    // A partial resume remains successful, but it may never create a
    // skip-training checkpoint without complete registry and lineage proof.
    return false;
  }
}

export async function recoverFullSequenceCheckpoint(
  input: FullSequenceCheckpointRecoveryInput,
  dependencies: FullSequenceCheckpointRecoveryDependencies
): Promise<SequenceTrainingCheckpoint | null> {
  try {
    if (
      input.force
      || input.partialResume
      || !input.configFingerprint
      || input.lineages.length !== horizons.length
      || !input.trainingSymbol
    ) return null;
    const seen = new Set<SequenceHorizon>();
    for (const lineage of input.lineages) {
      if (
        !horizons.includes(lineage.horizonMinutes)
        || seen.has(lineage.horizonMinutes)
        || !lineage.datasetVersion
        || lineage.trainingSymbol !== input.trainingSymbol
        || !lineage.datasetManifestId
        || !lineage.fingerprint
      ) return null;
      seen.add(lineage.horizonMinutes);
    }
    const orderedLineages = horizons.map(
      (horizonMinutes) => input.lineages.find(
        (lineage) => lineage.horizonMinutes === horizonMinutes
      )!
    );
    const bundleId = await dependencies.latestMatchingBundleId(
      input.algorithm,
      orderedLineages
    );
    if (
      !bundleId
      || !/^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/.test(bundleId)
    ) return null;
    const checkpoint: SequenceTrainingCheckpoint = {
      schemaVersion: 'unified-sequence-checkpoint-v2',
      algorithm: input.algorithm,
      trainingSymbol: input.trainingSymbol,
      configFingerprint: input.configFingerprint,
      datasets: Object.fromEntries(
        orderedLineages.map((lineage) => [
          String(lineage.horizonMinutes),
          lineage.fingerprint
        ])
      ),
      bundleId,
      completedAt: (dependencies.now?.() ?? new Date()).toISOString()
    };
    await dependencies.persistCheckpoint(checkpoint);
    return checkpoint;
  } catch {
    // Registry recovery is opportunistic. Any uncertainty falls through to
    // normal training and never creates a skip-training checkpoint.
    return null;
  }
}

export function sequencePurgeBars(horizonMinutes: number): number {
  if (!horizons.includes(horizonMinutes as typeof horizons[number])) {
    throw new Error('UNSUPPORTED_TCN_HORIZON');
  }
  return sequenceLength - 1 + horizonMinutes;
}

function parseRow(value: unknown, featureCount: number): SequenceRow | null {
  if (!value || typeof value !== 'object') return null;
  const row = value as Record<string, unknown>;
  const features = Array.isArray(row.features)
    ? row.features.map(finite)
    : [];
  const label = finite(row.labelDirection);
  const timestamp = typeof row.timestamp === 'string' ? row.timestamp : '';
  const availableTime =
    typeof row.availableTime === 'string' ? row.availableTime : '';
  const symbol = typeof row.symbol === 'string'
    ? row.symbol.trim().toUpperCase()
    : '';
  const sequenceWindowId =
    typeof row.sequenceWindowId === 'string' ? row.sequenceWindowId : '';
  const decisionMs = new Date(timestamp).getTime();
  const availableMs = new Date(availableTime).getTime();
  if (
    !timestamp
    || !availableTime
    || !symbol
    || !sequenceWindowId
    || !Number.isFinite(decisionMs)
    || !Number.isFinite(availableMs)
    || availableMs > decisionMs
    || features.length !== featureCount
    || features.some((feature) => !Number.isFinite(feature))
    || ![-1, 0, 1].includes(label)
  ) return null;
  const executionReturn = finite(row.executionReturn);
  const closeReturn = finite(row.returnHorizon);
  const longReturn = finite(row.executionLongReturn);
  const shortReturn = finite(row.executionShortReturn);
  const transactionCost = finite(row.transactionCost);
  const impulseDirection = finite(row.impulseDirection);
  const impulseStrength = finite(row.impulseStrength);
  const impulseTargetRiskReward = finite(row.impulseTargetRiskReward);
  const impulseBarsTo0p5R = finite(row.impulseBarsTo0p5R);
  const impulseBarsTo1R = finite(row.impulseBarsTo1R);
  const impulseBarsTo1p5R = finite(row.impulseBarsTo1p5R);
  const impulseBarsTo2R = finite(row.impulseBarsTo2R);
  const impulseMaxFavorableMove5mR = finite(
    row.impulseMaxFavorableMove5mR
  );
  const impulseMaxAdverseMove5mR = finite(
    row.impulseMaxAdverseMove5mR
  );
  return {
    timestamp,
    availableTime,
    symbol,
    sequenceWindowId,
    features,
    label: label as -1 | 0 | 1,
    returnValue: Number.isFinite(executionReturn)
      ? executionReturn
      : Number.isFinite(closeReturn)
        ? closeReturn
        : 0,
    longReturn: Number.isFinite(longReturn)
      ? longReturn
      : Number.isFinite(executionReturn)
        ? executionReturn
        : 0,
    shortReturn: Number.isFinite(shortReturn)
      ? shortReturn
      : Number.isFinite(executionReturn)
        ? -executionReturn
        : 0,
    transactionCost: Math.max(
      0,
      Number.isFinite(transactionCost) ? transactionCost : 0
    ),
    impulseDefinitionVersion:
      typeof row.impulseDefinitionVersion === 'string'
        ? row.impulseDefinitionVersion
        : null,
    impulseLabel: finite(row.impulseLabel) === 1
      ? 1
      : finite(row.impulseLabel) === 0
        ? 0
        : null,
    impulseDirection: Number.isFinite(impulseDirection)
      ? impulseDirection > 0 ? 1 : impulseDirection < 0 ? -1 : 0
      : null,
    impulseStrength: Number.isFinite(impulseStrength)
      && impulseStrength >= 0
      && impulseStrength <= 3
      ? Math.floor(impulseStrength) as 0 | 1 | 2 | 3
      : null,
    impulseTargetRiskReward: impulseTargetRiskReward === 0
      || impulseTargetRiskReward === 1
      || impulseTargetRiskReward === 1.5
      || impulseTargetRiskReward === 2
      ? impulseTargetRiskReward as 0 | 1 | 1.5 | 2
      : null,
    impulseBarsTo0p5R: Number.isFinite(impulseBarsTo0p5R)
      ? Math.max(1, Math.min(5, Math.floor(impulseBarsTo0p5R)))
      : null,
    impulseBarsTo1R: Number.isFinite(impulseBarsTo1R)
      ? Math.max(1, Math.min(5, Math.floor(impulseBarsTo1R)))
      : null,
    impulseBarsTo1p5R: Number.isFinite(impulseBarsTo1p5R)
      ? Math.max(1, Math.min(5, Math.floor(impulseBarsTo1p5R)))
      : null,
    impulseBarsTo2R: Number.isFinite(impulseBarsTo2R)
      ? Math.max(1, Math.min(5, Math.floor(impulseBarsTo2R)))
      : null,
    impulseMaxFavorableMove5mR:
      Number.isFinite(impulseMaxFavorableMove5mR)
        ? Math.max(0, impulseMaxFavorableMove5mR)
        : null,
    impulseMaxAdverseMove5mR:
      Number.isFinite(impulseMaxAdverseMove5mR)
        ? Math.max(0, impulseMaxAdverseMove5mR)
        : null
  };
}

export async function fetchUnifiedSequenceDataset(
  horizonMinutes: number,
  limit: number,
  asOf?: string,
  requestedSymbol?: string
): Promise<SequenceDataset> {
  const query = new URLSearchParams({
    horizonMinutes: String(horizonMinutes),
    limit: String(limit)
  });
  if (asOf) query.set('asOf', asOf);
  const trainingSymbol = requestedSymbol?.trim().toUpperCase() ?? '';
  if (trainingSymbol) query.set('symbol', trainingSymbol);
  const response = await fetch(
    `${apiBase()}/v1/research/datasets/unified-sequence?${query.toString()}`,
    {
      headers: { 'x-internal-secret': internalSecret() },
      // Sequence and tabular training share the same expensive point-in-time
      // dataset producer.  Keep the caller attached for the full configured
      // build budget; abandoning it early does not cancel the CPU-bound Nest
      // build and would let the serial research queue launch another build.
      signal: AbortSignal.timeout(unifiedDatasetRequestTimeoutMs())
    }
  );
  const payload = await response.json().catch(() => null) as DatasetEnvelope | null;
  if (!response.ok || payload?.success !== true || !payload.data) {
    throw new Error(payload?.error ?? `UNIFIED_SEQUENCE_DATASET_HTTP_${response.status}`);
  }
  const contract = payload.data.sequenceContract ?? {};
  if (
    contract.version !== sequenceContractVersion
    || contract.kind !== 'causal_sequence'
    || contract.layout !== 'BTF'
    || contract.sequenceLength !== sequenceLength
    || contract.cadenceSeconds !== cadenceSeconds
    || contract.padding !== 'none'
    || contract.symbolLocal !== true
  ) throw new Error('UNIFIED_SEQUENCE_CONTRACT_MISMATCH');
  const featureNames = Array.isArray(payload.data.featureNames)
    ? payload.data.featureNames.filter(
      (value): value is string => typeof value === 'string'
    )
    : [];
  if (!featureNames.length) throw new Error('UNIFIED_SEQUENCE_FEATURES_MISSING');
  const rows = Array.isArray(payload.data.rows)
    ? payload.data.rows.flatMap((value) => {
      const parsed = parseRow(value, featureNames.length);
      return parsed ? [parsed] : [];
    })
    : [];
  const observedSymbols = new Set(rows.map((row) => row.symbol));
  if (!trainingSymbol
    || observedSymbols.size !== 1
    || !observedSymbols.has(trainingSymbol)) {
    throw new Error('UNIFIED_SEQUENCE_DATASET_NOT_SINGLE_SYMBOL');
  }
  const manifest = payload.data.manifest ?? {};
  const metadata = payload.data.metadata ?? {};
  const datasetVersion =
    typeof payload.data.datasetVersion === 'string'
      ? payload.data.datasetVersion
      : '';
  const manifestId =
    typeof manifest.manifestId === 'string' ? manifest.manifestId : '';
  if (!datasetVersion || !manifestId) {
    throw new Error('UNIFIED_SEQUENCE_LINEAGE_MISSING');
  }
  return {
    trainingSymbol,
    datasetVersion,
    manifestId,
    stateVersion:
      typeof manifest.stateVersion === 'string'
        ? manifest.stateVersion
        : UNIFIED_STATE_VERSION,
    featureSetVersion:
      typeof manifest.featureSetVersion === 'string'
        ? manifest.featureSetVersion
        : UNIFIED_STATE_VERSION,
    costModelVersion:
      typeof manifest.costModelVersion === 'string'
        ? manifest.costModelVersion
        : 'spread_plus_max_25pct_spread_3pct_risk_v1',
    featureNames,
    rows,
    sequenceCount: Math.max(0, finite(metadata.sequenceCount) || 0),
    executionPlan:
      metadata.executionPlan
      && typeof metadata.executionPlan === 'object'
      && !Array.isArray(metadata.executionPlan)
        ? metadata.executionPlan as Record<string, unknown>
        : {}
  };
}

export async function runUnifiedSequenceAlgorithmTraining(
  algorithm: SequenceChallengerAlgorithm,
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void,
  control?: SequenceAlgorithmTrainingControl
): Promise<UnifiedSequenceTrainingResult> {
  const config = sequenceAlgorithmConfigs[algorithm];
  const overrideSymbols = new Set(Object.values(control?.datasetOverrides ?? {})
    .flatMap((dataset) => dataset ? [dataset.trainingSymbol] : [])
    .map((value) => value.trim().toUpperCase()).filter(Boolean));
  const trainingSymbol = control?.trainingSymbol?.trim().toUpperCase()
    || (overrideSymbols.size === 1 ? [...overrideSymbols][0]! : '');
  const resumePlan = control?.resumePlan ?? sequenceResumePlan(algorithm);
  const selectedHorizons = resumePlan.horizons;
  const runtime = runtimeByAlgorithm[algorithm];
  const trainingBudget = sequenceTrainingBudget(algorithm);
  const configFingerprint = sequenceTrainingConfigFingerprint(algorithm);
  const base = {
    component: config.component,
    algorithm: config.algorithm,
    architecture: config.architecture,
    stage: 'candidate_shadow' as const,
    researchOnly: true as const,
    executionAllowed: false as const,
    configFingerprint,
    trainingBudget
  };
  if (!trainingSymbol) return { ...base, status: 'failed', detail: 'UNIFIED_SEQUENCE_TRAINING_SYMBOL_REQUIRED', horizons: [] };
  const enabledKey = `${config.envPrefix}_CHALLENGER_ENABLED`;
  const autoRunKey = `${config.envPrefix}_CHALLENGER_AUTO_RUN`;
  const runOnStartKey = `${config.envPrefix}_CHALLENGER_RUN_ON_START`;
  const intervalMs = Math.max(
    3_600,
    Number.parseInt(
      process.env[`${config.envPrefix}_CHALLENGER_INTERVAL_SECONDS`]
        ?? '21600',
      10
    ) || 21_600
  ) * 1_000;
  const retryMs = Math.max(
    900,
    Number.parseInt(
      process.env[`${config.envPrefix}_CHALLENGER_RETRY_SECONDS`]
        ?? '1800',
      10
    ) || 1_800
  ) * 1_000;
  const minimumSequences = Math.max(
    500,
    Number.parseInt(
      process.env[`${config.envPrefix}_MIN_SEQUENCES`] ?? '2000',
      10
    ) || 2_000
  );
  const datasetLimit = Math.max(
    2_000,
    Math.min(
      50_000,
      Number.parseInt(
        process.env[`${config.envPrefix}_DATASET_LIMIT`] ?? '20000',
        10
      ) || 20_000
    )
  );
  const timeoutMs = Math.max(
    900,
    Math.min(
      86_400,
      Number.parseInt(
        process.env[`${config.envPrefix}_TIMEOUT_SECONDS`] ?? '14400',
        10
      ) || 14_400
    )
  ) * 1_000;

  if (!truthy(enabledKey, false)) {
    return {
      ...base,
      status: 'skipped',
      detail: `${config.envPrefix}_CHALLENGER_DISABLED`,
      horizons: []
    };
  }
  if (!force && !truthy(autoRunKey, false)) {
    return {
      ...base,
      status: 'skipped',
      detail: `${config.envPrefix}_CHALLENGER_AUTO_RUN_DISABLED`,
      horizons: []
    };
  }
  if (runtime.running) {
    return {
      ...base,
      status: 'skipped',
      detail: `${config.envPrefix}_CHALLENGER_ALREADY_RUNNING`,
      horizons: []
    };
  }
  if (!force && !control?.bypassInterval
    && !runtime.initializedSymbols.has(trainingSymbol)) {
    runtime.initializedSymbols.add(trainingSymbol);
    if (!truthy(runOnStartKey, false)) {
      runtime.nextRunAtBySymbol.set(trainingSymbol, Date.now() + intervalMs);
    }
  }
  if (!force && !control?.bypassInterval
    && Date.now() < (runtime.nextRunAtBySymbol.get(trainingSymbol) ?? 0)) {
    return {
      ...base,
      status: 'skipped',
      detail: `${config.envPrefix}_CHALLENGER_INTERVAL_NOT_REACHED`,
      horizons: []
    };
  }

  runtime.running = true;
  runtime.initializedSymbols.add(trainingSymbol);
  const datasets: Array<{
    horizonMinutes: SequenceHorizon;
    dataset: SequenceDataset;
    fingerprint: string;
  }> = [];
  const results: UnifiedSequenceTrainingResult['horizons'] = [];
  const bundleId = resumePlan.bundleId
    ?? (
      `${config.bundlePrefix}-${trainingSymbol.toLowerCase()}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}-`
      + randomUUID().slice(0, 8)
    );
  let terminal = false;
  let trainingChunkCheckpointed = false;

  try {
    for (const horizonMinutes of selectedHorizons) {
      onProgress?.({
        trainingSymbol,
        phase: 'loading_dataset',
        horizonMinutes,
        completedHeads: 0,
        totalHeads: selectedHorizons.length,
        progress: 0,
        trainingBudget
      });
      const dataset = control?.datasetOverrides?.[horizonMinutes]
        ?? await fetchUnifiedSequenceDataset(
          horizonMinutes,
          datasetLimit,
          control?.asOf
          , trainingSymbol
        );
      if (dataset.trainingSymbol !== trainingSymbol || dataset.rows.some((row) => row.symbol !== trainingSymbol)) throw new Error('UNIFIED_SEQUENCE_DATASET_TRAINING_SYMBOL_MISMATCH');
      datasets.push({
        horizonMinutes,
        dataset,
        fingerprint: sequenceDatasetFingerprint(
          dataset,
          configFingerprint,
          algorithm
        )
      });
      const expectedFingerprint =
        control?.expectedDatasetFingerprints?.[horizonMinutes];
      if (
        expectedFingerprint
        && datasets.at(-1)!.fingerprint !== expectedFingerprint
      ) {
        throw new Error(
          `${config.envPrefix}_SLICE_DATASET_FINGERPRINT_DRIFT_${horizonMinutes}M`
        );
      }
      onProgress?.({
        trainingSymbol,
        phase: 'dataset_ready',
        horizonMinutes,
        completedHeads: 0,
        totalHeads: selectedHorizons.length,
        progress: 10,
        rows: dataset.rows.length,
        sequences: dataset.sequenceCount,
        trainingBudget
      });
    }

    const previous = await readCheckpoint(config, trainingSymbol);
    if (
      !force
      && sequenceCheckpointMatches(
        previous,
        datasets,
        configFingerprint,
        algorithm,
        trainingSymbol
      )
    ) {
      runtime.nextRunAtBySymbol.set(trainingSymbol, Date.now() + intervalMs);
      terminal = true;
      return {
        ...base,
        status: 'skipped',
        detail: 'UNCHANGED_DATASET',
        horizons: datasets.map(({ horizonMinutes, dataset }) => ({
          trainingSymbol,
          horizonMinutes,
          status: 'skipped',
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          detail: 'UNCHANGED_DATASET'
        })),
        bundleId: previous?.bundleId
      };
    }
    const recovered = await recoverFullSequenceCheckpoint({
      algorithm,
      trainingSymbol,
      configFingerprint,
      force,
      partialResume: resumePlan.bundleId !== undefined,
      lineages: datasets.map(
        ({ horizonMinutes, dataset, fingerprint }) => ({
          trainingSymbol,
          horizonMinutes,
          datasetVersion: dataset.datasetVersion,
          datasetManifestId: dataset.manifestId,
          fingerprint
        })
      )
    }, {
      latestMatchingBundleId,
      persistCheckpoint: (checkpoint) =>
        writeCheckpoint(checkpoint, config)
    });
    if (recovered) {
      runtime.nextRunAtBySymbol.set(trainingSymbol, Date.now() + intervalMs);
      terminal = true;
      onProgress?.({
        trainingSymbol,
        phase: 'checkpointed',
        horizonMinutes: selectedHorizons.at(-1)!,
        completedHeads: selectedHorizons.length,
        totalHeads: selectedHorizons.length,
        progress: 100,
        status: 'skipped',
        trainingBudget
      });
      return {
        ...base,
        status: 'skipped',
        detail: 'UNCHANGED_DATASET',
        horizons: datasets.map(({ horizonMinutes, dataset }) => ({
          trainingSymbol,
          horizonMinutes,
          status: 'skipped',
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          detail: 'UNCHANGED_DATASET'
        })),
        bundleId: recovered.bundleId
      };
    }

    for (const { horizonMinutes, dataset } of datasets) {
      if (dataset.sequenceCount < minimumSequences) {
        results.push({
          trainingSymbol,
          horizonMinutes,
          status: 'skipped',
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          detail: 'INSUFFICIENT_CAUSAL_SEQUENCES'
        });
        onProgress?.({
          trainingSymbol,
          phase: 'head_completed',
          horizonMinutes,
          completedHeads: results.length,
          totalHeads: selectedHorizons.length,
          progress: Math.round(results.length / selectedHorizons.length * 100),
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          status: 'skipped',
          trainingBudget
        });
        continue;
      }
      onProgress?.({
        trainingSymbol,
        phase: 'training_head',
        horizonMinutes,
        completedHeads: results.length,
        totalHeads: selectedHorizons.length,
        progress: Math.round(results.length / selectedHorizons.length * 100),
        rows: dataset.rows.length,
        sequences: dataset.sequenceCount,
        trainingBudget
      });
      try {
        const purgeBars = sequencePurgeBars(horizonMinutes);
        const auxiliaryTargets = sequenceFastProfitAuxiliaryTargets(
          dataset.rows,
          horizonMinutes
        );
        const response = await postSequenceTraining(
          config,
          {
            run_id: `${bundleId}-${horizonMinutes}m`,
            bundle_id: bundleId,
            training_symbol: trainingSymbol,
            model_type: `unified_market_${horizonMinutes}m`,
            algorithm: config.algorithm,
            features: dataset.rows.map((row) => row.features),
            labels: dataset.rows.map((row) => row.label),
            timestamps: dataset.rows.map((row) => row.timestamp),
            symbols: dataset.rows.map((row) => row.symbol),
            sequence_window_ids: dataset.rows.map(
              (row) => row.sequenceWindowId
            ),
            sequence_available_times: dataset.rows.map(
              (row) => row.availableTime
            ),
            sequence_length: sequenceLength,
            sequence_cadence_seconds: cadenceSeconds,
            returns: dataset.rows.map((row) => row.returnValue),
            returns_long: dataset.rows.map((row) => row.longReturn),
            returns_short: dataset.rows.map((row) => row.shortReturn),
            transaction_costs: dataset.rows.map(
              (row) => row.transactionCost
            ),
            sample_weights: unifiedFastProfitSampleWeights(
              dataset.rows,
              horizonMinutes
            ),
            evaluation_sample_weights: unifiedAverageUniquenessWeights(
              dataset.rows,
              horizonMinutes
            ),
            ...(auxiliaryTargets
              ? { auxiliary_targets: auxiliaryTargets }
              : {}),
            feature_names: dataset.featureNames,
            state_version: dataset.stateVersion,
            dataset_version: dataset.datasetVersion,
            dataset_manifest_id: dataset.manifestId,
            feature_set_version: dataset.featureSetVersion,
            cost_model_version: dataset.costModelVersion,
            code_commit: process.env.CODE_COMMIT ?? 'unknown',
            label_contract: {
              version: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
              fillPolicy: 'next_m1_open_after_decision_v1',
              costModel: dataset.costModelVersion,
              horizonMinutes,
              sequenceContractVersion,
              sequenceLength,
              cadenceSeconds,
              impulseLabelContractVersion: IMPULSE_LABEL_CONTRACT_VERSION,
              fastProfitAuxiliaryContractVersion:
                auxiliaryTargets?.contract_version ?? null,
              fastProfitAuxiliaryEnabled: auxiliaryTargets !== undefined,
              sampleWeightContract: UNIFIED_SAMPLE_WEIGHT_CONTRACT,
              instrumentIdentityContract: {
                version: UNIFIED_STATE_VERSION,
                trainingSymbol,
                exactRowMatchRequired: true
              },
              evaluationSampleWeightContract:
                'average_inverse_label_concurrency_per_symbol_v1',
              sampleWeightPolicy:
                'average_uniqueness_plus_aligned_2R_first_passage_speed_5m_only',
              ...dataset.executionPlan
            },
            purge_bars: purgeBars,
            embargo_bars: purgeBars,
            purge_gap_samples: purgeBars,
            ...sequenceTrainingRequestEvaluationOptions(
              trainingBudget,
              algorithm,
              control?.walkForwardChunkIndex
            ),
            transaction_cost_bps: 0
          },
          timeoutMs,
          (liveFit) => onProgress?.({
            trainingSymbol,
            phase: 'training_head',
            horizonMinutes,
            completedHeads: results.length,
            totalHeads: selectedHorizons.length,
            progress: Math.round(
              ((results.length + liveFit.percent / 100)
                / selectedHorizons.length) * 100
            ),
            rows: dataset.rows.length,
            sequences: dataset.sequenceCount,
            trainingBudget,
            liveFit
          })
        );
        const training = response.body;
        if (response.statusCode < 200 || response.statusCode >= 300) {
          throw new Error(
            `${config.envPrefix}_TRAINING_HTTP_${response.statusCode}:`
            + safeDetail(training?.detail)
          );
        }
        const status = training?.status ?? 'invalid';
        if (status === 'partial') {
          const chunk = training?.metadata?.training_chunk;
          const record = chunk && typeof chunk === 'object'
            && !Array.isArray(chunk)
            ? chunk as Record<string, unknown>
            : null;
          const completedEvaluations = finite(
            record?.completed_evaluations
          );
          const totalEvaluations = finite(record?.total_evaluations);
          const percent = finite(record?.percent);
          if (
            record?.contract_version
              !== 'walk-forward-fold-seed-checkpoint-v1'
            || record.checkpointed !== true
            || record.partial_model_persisted !== false
            || !Number.isInteger(completedEvaluations)
            || !Number.isInteger(totalEvaluations)
            || completedEvaluations < 1
            || totalEvaluations <= completedEvaluations
            || !Number.isFinite(percent)
            || percent <= 0
            || percent >= 100
          ) {
            throw new Error(
              `${config.envPrefix}_TRAINING_CHUNK_RESPONSE_INVALID`
            );
          }
          trainingChunkCheckpointed = true;
          results.push({
            trainingSymbol,
            horizonMinutes,
            status: 'skipped',
            rows: dataset.rows.length,
            sequences: dataset.sequenceCount,
            metrics: training?.metrics,
            detail:
              `TRAINING_CHUNK_CHECKPOINTED:${completedEvaluations}/`
              + `${totalEvaluations}`
          });
          onProgress?.({
            trainingSymbol,
            phase: 'training_head',
            horizonMinutes,
            completedHeads: results.length - 1,
            totalHeads: selectedHorizons.length,
            progress: Math.round(
              ((results.length - 1 + percent / 100)
                / selectedHorizons.length) * 100
            ),
            rows: dataset.rows.length,
            sequences: dataset.sequenceCount,
            trainingBudget,
            liveFit: {
              stage: typeof record.next_stage === 'string'
                ? `chunk_checkpointed_waiting_${record.next_stage}`
                : 'chunk_checkpointed',
              percent,
              completedEvaluations,
              totalEvaluations
            }
          });
          // A partial response owns no estimator/artifact. Release the heavy
          // queue now; this exact frozen head will resume on a later turn.
          break;
        }
        if (status !== 'trained' && status !== 'rejected') {
          throw new Error(`${config.envPrefix}_TRAINING_STATUS_INVALID`);
        }
        const qualityGateReasons = qualityGateReasonsFromMetadata(
          training?.metadata
        );
        results.push({
          trainingSymbol,
          horizonMinutes,
          status,
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          version: training?.model_version,
          metrics: training?.metrics,
          detail: status === 'trained'
            ? `${config.label}_HEAD_PASSED_GATES_CANDIDATE_SHADOW_ONLY`
            : `${config.label}_HEAD_REJECTED_BY_QUALITY_GATE`,
          ...(qualityGateReasons.length > 0 ? { qualityGateReasons } : {})
        });
        onProgress?.({
          trainingSymbol,
          phase: 'head_completed',
          horizonMinutes,
          completedHeads: results.length,
          totalHeads: selectedHorizons.length,
          progress: Math.round(results.length / selectedHorizons.length * 100),
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          status,
          version: training?.model_version,
          trainingBudget
        });
      } catch (error) {
        const deferred = isTrainingDeferredError(error);
        results.push({
          trainingSymbol,
          horizonMinutes,
          status: deferred ? 'skipped' : 'failed',
          rows: dataset.rows.length,
          sequences: dataset.sequenceCount,
          detail: deferred
            ? trainingDeferredDetail(error)
            : error instanceof Error
              ? error.message
              : `${config.envPrefix}_HEAD_TRAINING_ERROR`
        });
        if (deferred) {
          for (const pending of datasets) {
            if (results.some(
              (item) => item.horizonMinutes === pending.horizonMinutes
            )) continue;
            results.push({
              trainingSymbol,
              horizonMinutes: pending.horizonMinutes,
              status: 'skipped',
              rows: pending.dataset.rows.length,
              sequences: pending.dataset.sequenceCount,
              detail: trainingDeferredDetail(error)
            });
          }
          break;
        }
      }
    }

    const failed = results.some((result) => result.status === 'failed');
    const trained = results.filter((result) => result.status === 'trained');
    const rejected = results.filter((result) => result.status === 'rejected');
    const skipped = results.filter((result) => result.status === 'skipped');
    const status: UnifiedSequenceTrainingResult['status'] = failed
      ? 'failed'
      : trained.length === selectedHorizons.length
        ? 'trained'
        : rejected.length > 0 || trained.length > 0
          ? 'rejected'
          : 'skipped';
    const allHeadsTerminal = results.length === selectedHorizons.length
      && results.every((result) =>
        result.status === 'trained' || result.status === 'rejected');
    let checkpointed = false;
    if (
      selectedHorizons.length === horizons.length
      && !failed
      && skipped.length === 0
      && allHeadsTerminal
    ) {
      await writeCheckpoint({
        schemaVersion: 'unified-sequence-checkpoint-v2',
        algorithm: config.algorithm,
        trainingSymbol,
        configFingerprint,
        datasets: Object.fromEntries(
          datasets.map(({ horizonMinutes, fingerprint }) => [
            String(horizonMinutes),
            fingerprint
          ])
        ),
        bundleId,
        completedAt: new Date().toISOString()
      }, config);
      checkpointed = true;
    } else if (
      selectedHorizons.length < horizons.length
      && allHeadsTerminal
      && control?.finalizePartialCheckpoint !== false
    ) {
      checkpointed = await finalizePartialSequenceCheckpoint({
        algorithm,
        trainingSymbol,
        bundleId,
        configFingerprint,
        selectedLineages: datasets.map(
          ({ horizonMinutes, dataset, fingerprint }) => ({
            trainingSymbol,
            horizonMinutes,
            datasetVersion: dataset.datasetVersion,
            datasetManifestId: dataset.manifestId,
            fingerprint
          })
        )
      }, {
        registryConfirmsCompleteBundle,
        loadMissingHorizonLineage: async (horizonMinutes) => {
          const expected = control?.expectedDatasetLineages?.[horizonMinutes];
          if (expected) return expected;
          const dataset = await fetchUnifiedSequenceDataset(
            horizonMinutes,
            datasetLimit,
            control?.asOf
            , trainingSymbol
          );
          return {
            trainingSymbol,
            horizonMinutes,
            datasetVersion: dataset.datasetVersion,
            datasetManifestId: dataset.manifestId,
            fingerprint: sequenceDatasetFingerprint(
              dataset,
              configFingerprint,
              algorithm
            )
          };
        },
        persistCheckpoint: (checkpoint) =>
          writeCheckpoint(checkpoint, config)
      });
    }
    if (checkpointed) {
      onProgress?.({
        trainingSymbol,
        phase: 'checkpointed',
        horizonMinutes: selectedHorizons.at(-1)!,
        completedHeads: results.length,
        totalHeads: selectedHorizons.length,
        progress: 100,
        status,
        trainingBudget
      });
    }
    const deferred = results.length === selectedHorizons.length
      && results.every((result) =>
        result.status === 'skipped'
        && result.detail?.startsWith('TRAINING_DEFERRED:'));
    const output: UnifiedSequenceTrainingResult = {
      ...base,
      status,
      detail: status === 'trained'
        ? `${config.label}_BUNDLE_EVALUATED_CANDIDATE_SHADOW_ONLY`
        : status === 'rejected'
          ? `${config.label}_BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS`
          : status === 'skipped'
            ? trainingChunkCheckpointed
              ? `${config.label}_BUNDLE_TRAINING_CHUNK_CHECKPOINTED`
              : deferred
              ? `${config.label}_BUNDLE_TRAINING_DEFERRED`
              : `${config.label}_BUNDLE_INSUFFICIENT_SEQUENCE_EVIDENCE`
            : `${config.label}_BUNDLE_TRAINING_FAILED`,
      horizons: results,
      bundleId,
      bundleVersion: trained
        .map((result) => result.version ?? '')
        .filter(Boolean)
        .join('|') || undefined,
      checkpointed
    };
    runtime.nextRunAtBySymbol.set(
      trainingSymbol,
      Date.now() + (failed ? retryMs : intervalMs)
    );
    terminal = true;
    return output;
  } catch (error) {
    runtime.nextRunAtBySymbol.set(trainingSymbol, Date.now() + retryMs);
    terminal = true;
    return {
      ...base,
      status: 'failed',
      detail: error instanceof Error
        ? error.message
        : `${config.envPrefix}_CHALLENGER_TRAINING_ERROR`,
      horizons: results,
      bundleId
    };
  } finally {
    if (!terminal) {
      runtime.nextRunAtBySymbol.set(trainingSymbol, Date.now() + retryMs);
    }
    runtime.running = false;
  }
}

export type SequenceTrainingSliceAttempt = {
  schemaVersion: 'unified-sequence-slice-attempt-v3';
  algorithm: SequenceChallengerAlgorithm;
  trainingSymbol: string;
  configFingerprint: string;
  bundleId: string;
  asOf: string;
  expectedDatasetFingerprints: Record<string, string>;
  stagedDatasets: Record<string, StagedSequenceDatasetDescriptor>;
  completedHorizons: SequenceHorizon[];
  headResults: UnifiedSequenceTrainingResult['horizons'];
  pendingHorizon: SequenceHorizon;
  pendingEvaluationIndex?: number;
  startedAt: string;
  updatedAt: string;
  retryAt: string | null;
};

export type UnifiedSequenceTrainingSliceResult = {
  result: UnifiedSequenceTrainingResult;
  attempt: {
    bundleId: string | null;
    asOf: string | null;
    horizonMinutes: SequenceHorizon | null;
    completedHeads: number;
    totalHeads: 3;
    action:
      | 'evaluation_chunk_checkpointed'
      | 'head_terminal'
      | 'bundle_unchanged'
      | 'attempt_invalidated'
      | 'retry_wait'
      | 'retry_scheduled'
      | 'not_due_or_disabled';
    continuationPending: boolean;
    scheduleContinuation: boolean;
    bundleComplete: boolean;
  };
};

const sequenceSliceAttemptPath = (config: SequenceAlgorithmConfig, trainingSymbol: string): string => {
  const checkpoint = checkpointPath(config, trainingSymbol);
  return checkpoint.endsWith('.json')
    ? `${checkpoint.slice(0, -5)}.slice.json`
    : `${checkpoint}.slice.json`;
};

const sequenceStagedDatasetPath = (
  config: SequenceAlgorithmConfig,
  trainingSymbol: string,
  horizonMinutes: SequenceHorizon
): string => {
  const checkpoint = checkpointPath(config, trainingSymbol);
  const prefix = checkpoint.endsWith('.json')
    ? checkpoint.slice(0, -5)
    : checkpoint;
  return `${prefix}.slice.${horizonMinutes}m.dataset.json`;
};

function validStagedSequenceDataset(value: unknown): value is SequenceDataset {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const dataset = value as Record<string, unknown>;
  if (
    typeof dataset.datasetVersion !== 'string'
    || dataset.datasetVersion.length === 0
    || typeof dataset.manifestId !== 'string'
    || dataset.manifestId.length === 0
    || typeof dataset.stateVersion !== 'string'
    || dataset.stateVersion.length === 0
    || typeof dataset.featureSetVersion !== 'string'
    || dataset.featureSetVersion.length === 0
    || typeof dataset.costModelVersion !== 'string'
    || dataset.costModelVersion.length === 0
    || !Array.isArray(dataset.featureNames)
    || dataset.featureNames.length === 0
    || dataset.featureNames.some((name) => typeof name !== 'string' || !name)
    || !Array.isArray(dataset.rows)
    || typeof dataset.trainingSymbol !== 'string'
    || !dataset.trainingSymbol
    || !Number.isInteger(dataset.sequenceCount)
    || (dataset.sequenceCount as number) < 0
    || !dataset.executionPlan
    || typeof dataset.executionPlan !== 'object'
    || Array.isArray(dataset.executionPlan)
  ) return false;
  const featureCount = dataset.featureNames.length;
  return dataset.rows.every((value) => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return false;
    }
    const row = value as Record<string, unknown>;
    const timestampMs = typeof row.timestamp === 'string'
      ? Date.parse(row.timestamp)
      : Number.NaN;
    const availableMs = typeof row.availableTime === 'string'
      ? Date.parse(row.availableTime)
      : Number.NaN;
    return Number.isFinite(timestampMs)
      && Number.isFinite(availableMs)
      && availableMs <= timestampMs
      && typeof row.symbol === 'string'
      && row.symbol === dataset.trainingSymbol
      && typeof row.sequenceWindowId === 'string'
      && row.sequenceWindowId.length > 0
      && Array.isArray(row.features)
      && row.features.length === featureCount
      && row.features.every(
        (feature) => typeof feature === 'number' && Number.isFinite(feature)
      )
      && (row.label === -1 || row.label === 0 || row.label === 1)
      && typeof row.returnValue === 'number'
      && Number.isFinite(row.returnValue)
      && typeof row.longReturn === 'number'
      && Number.isFinite(row.longReturn)
      && typeof row.shortReturn === 'number'
      && Number.isFinite(row.shortReturn)
      && typeof row.transactionCost === 'number'
      && Number.isFinite(row.transactionCost)
      && row.transactionCost >= 0;
  });
}

async function writeStagedSequenceDataset(
  config: SequenceAlgorithmConfig,
  trainingSymbol: string,
  horizonMinutes: SequenceHorizon,
  dataset: SequenceDataset,
  fingerprint: string
): Promise<StagedSequenceDatasetDescriptor> {
  if (dataset.trainingSymbol !== trainingSymbol) throw new Error('UNIFIED_SEQUENCE_STAGED_TRAINING_SYMBOL_MISMATCH');
  const target = sequenceStagedDatasetPath(config, trainingSymbol, horizonMinutes);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  const serialized = JSON.stringify(dataset);
  const contentSha256 = createHash('sha256')
    .update(serialized, 'utf8')
    .digest('hex');
  const byteLength = Buffer.byteLength(serialized, 'utf8');
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, serialized, { encoding: 'utf8', flag: 'wx' });
  try {
    await replaceSequenceFileAtomically(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
  return {
    trainingSymbol,
    horizonMinutes,
    datasetVersion: dataset.datasetVersion,
    datasetManifestId: dataset.manifestId,
    fingerprint,
    contentSha256,
    byteLength,
    rows: dataset.rows.length,
    sequences: dataset.sequenceCount
  };
}

async function readStagedSequenceDataset(
  config: SequenceAlgorithmConfig,
  attempt: SequenceTrainingSliceAttempt,
  horizonMinutes: SequenceHorizon
): Promise<SequenceDataset> {
  const descriptor = attempt.stagedDatasets[String(horizonMinutes)];
  if (!descriptor) {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_DESCRIPTOR_MISSING_`
      + `${horizonMinutes}M`
    );
  }
  let content: Buffer;
  try {
    content = await readFile(sequenceStagedDatasetPath(config, attempt.trainingSymbol, horizonMinutes));
  } catch {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_UNAVAILABLE_${horizonMinutes}M`
    );
  }
  const checksum = createHash('sha256').update(content).digest('hex');
  if (
    content.byteLength !== descriptor.byteLength
    || checksum !== descriptor.contentSha256
  ) {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_CHECKSUM_MISMATCH_`
      + `${horizonMinutes}M`
    );
  }
  let dataset: unknown;
  try {
    dataset = JSON.parse(content.toString('utf8'));
  } catch {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_JSON_INVALID_`
      + `${horizonMinutes}M`
    );
  }
  if (!validStagedSequenceDataset(dataset)) {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_CONTRACT_INVALID_`
      + `${horizonMinutes}M`
    );
  }
  const fingerprint = sequenceDatasetFingerprint(
    dataset,
    attempt.configFingerprint,
    attempt.algorithm
  );
  if (
    dataset.datasetVersion !== descriptor.datasetVersion
    || dataset.trainingSymbol !== attempt.trainingSymbol
    || dataset.manifestId !== descriptor.datasetManifestId
    || dataset.rows.length !== descriptor.rows
    || dataset.sequenceCount !== descriptor.sequences
    || fingerprint !== descriptor.fingerprint
    || fingerprint
      !== attempt.expectedDatasetFingerprints[String(horizonMinutes)]
  ) {
    throw new Error(
      `${config.envPrefix}_SLICE_STAGED_DATASET_LINEAGE_MISMATCH_`
      + `${horizonMinutes}M`
    );
  }
  return dataset;
}

async function readSequenceSliceAttempt(
  config: SequenceAlgorithmConfig,
  configFingerprint: string,
  trainingSymbol: string
): Promise<SequenceTrainingSliceAttempt | null> {
  try {
    const parsed = JSON.parse(
      await readFile(sequenceSliceAttemptPath(config, trainingSymbol), 'utf8')
    ) as SequenceTrainingSliceAttempt;
    const asOf = new Date(parsed.asOf);
    const retryAt = parsed.retryAt === null ? null : new Date(parsed.retryAt);
    const startedAt = new Date(parsed.startedAt);
    const updatedAt = new Date(parsed.updatedAt);
    if (
      parsed.schemaVersion !== 'unified-sequence-slice-attempt-v3'
      || parsed.algorithm !== config.algorithm
      || parsed.trainingSymbol !== trainingSymbol
      || parsed.configFingerprint !== configFingerprint
      || !/^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/.test(parsed.bundleId)
      || !Number.isFinite(asOf.getTime())
      || (retryAt !== null && !Number.isFinite(retryAt.getTime()))
      || !Number.isFinite(startedAt.getTime())
      || !Number.isFinite(updatedAt.getTime())
      || !parsed.expectedDatasetFingerprints
      || !parsed.stagedDatasets
      || horizons.some((horizon) =>
        !/^[a-f0-9]{64}$/.test(
          parsed.expectedDatasetFingerprints[String(horizon)] ?? ''
        ))
      || horizons.some((horizon) => {
        const descriptor = parsed.stagedDatasets[String(horizon)];
        return !descriptor
          || descriptor.horizonMinutes !== horizon
          || !descriptor.datasetVersion
          || !descriptor.datasetManifestId
          || descriptor.fingerprint
            !== parsed.expectedDatasetFingerprints[String(horizon)]
          || !/^[a-f0-9]{64}$/.test(descriptor.fingerprint)
          || !/^[a-f0-9]{64}$/.test(descriptor.contentSha256)
          || !Number.isInteger(descriptor.byteLength)
          || descriptor.byteLength <= 0
          || !Number.isInteger(descriptor.rows)
          || descriptor.rows < 0
          || !Number.isInteger(descriptor.sequences)
          || descriptor.sequences < 0;
      })
      || !Array.isArray(parsed.completedHorizons)
      || parsed.completedHorizons.some((horizon) => !horizons.includes(horizon))
      || !Array.isArray(parsed.headResults)
      || !horizons.includes(parsed.pendingHorizon)
      || (
        parsed.pendingEvaluationIndex !== undefined
        && (
          !Number.isInteger(parsed.pendingEvaluationIndex)
          || parsed.pendingEvaluationIndex < 0
          || parsed.pendingEvaluationIndex > 80
        )
      )
    ) return null;
    const pendingIndex = horizons.indexOf(parsed.pendingHorizon);
    const expectedCompleted = horizons.slice(0, pendingIndex);
    if (
      parsed.completedHorizons.length !== expectedCompleted.length
      || parsed.completedHorizons.some(
        (horizon, index) => horizon !== expectedCompleted[index]
      )
      || parsed.headResults.length !== expectedCompleted.length
      || parsed.headResults.some((head, index) =>
        head.horizonMinutes !== expectedCompleted[index]
        || (head.status !== 'trained' && head.status !== 'rejected'))
    ) return null;
    return parsed;
  } catch {
    return null;
  }
}

async function writeSequenceSliceAttempt(
  config: SequenceAlgorithmConfig,
  attempt: SequenceTrainingSliceAttempt
): Promise<void> {
  const target = sequenceSliceAttemptPath(config, attempt.trainingSymbol);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify(attempt, null, 2), {
    encoding: 'utf8',
    flag: 'wx'
  });
  try {
    await replaceSequenceFileAtomically(temporary, target);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

async function clearSequenceSliceAttempt(
  config: SequenceAlgorithmConfig,
  trainingSymbol: string
): Promise<void> {
  const targets = [
    sequenceSliceAttemptPath(config, trainingSymbol),
    ...horizons.map((horizonMinutes) =>
      sequenceStagedDatasetPath(config, trainingSymbol, horizonMinutes))
  ];
  await Promise.all(targets.map((target) =>
    unlink(target).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    })
  ));
}

const sequenceIntervalMs = (config: SequenceAlgorithmConfig): number =>
  Math.max(
    3_600,
    Number.parseInt(
      process.env[`${config.envPrefix}_CHALLENGER_INTERVAL_SECONDS`]
        ?? '21600',
      10
    ) || 21_600
  ) * 1_000;

const sequenceRetryMs = (config: SequenceAlgorithmConfig): number =>
  Math.max(
    900,
    Number.parseInt(
      process.env[`${config.envPrefix}_CHALLENGER_RETRY_SECONDS`]
        ?? '1800',
      10
    ) || 1_800
  ) * 1_000;

const sequenceDatasetLimit = (config: SequenceAlgorithmConfig): number =>
  Math.max(
    2_000,
    Math.min(
      50_000,
      Number.parseInt(
        process.env[`${config.envPrefix}_DATASET_LIMIT`] ?? '20000',
        10
      ) || 20_000
    )
  );

function sliceStatusResult(
  config: SequenceAlgorithmConfig,
  configFingerprint: string,
  detail: string,
  bundleId?: string,
  horizonRows: UnifiedSequenceTrainingResult['horizons'] = []
): UnifiedSequenceTrainingResult {
  return {
    component: config.component,
    algorithm: config.algorithm,
    architecture: config.architecture,
    stage: 'candidate_shadow',
    researchOnly: true,
    executionAllowed: false,
    status: 'skipped',
    detail,
    horizons: horizonRows,
    bundleId,
    configFingerprint,
    trainingBudget: sequenceTrainingBudget(config.algorithm)
  };
}

/**
 * Train one 5/15/30m head per heavy-queue turn. A fixed `asOf` and three
 * atomically staged, checksummed datasets make the bundle immutable across
 * restarts while the durable attempt lets Unified/RL/news/exit work run
 * between neural heads.
 */
export type SequenceTrainingSliceDependencies = {
  fetchDataset?: typeof fetchUnifiedSequenceDataset;
  runTraining?: typeof runUnifiedSequenceAlgorithmTraining;
  /** Bounded harness override; production always uses configured symbols. */
  trainingSymbols?: readonly string[];
};

async function runUnifiedSequenceTrainingSliceForSymbol(
  algorithm: SequenceChallengerAlgorithm,
  trainingSymbol: string,
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void,
  dependencies: SequenceTrainingSliceDependencies = {}
): Promise<UnifiedSequenceTrainingSliceResult> {
  const config = sequenceAlgorithmConfigs[algorithm];
  const symbol = trainingSymbol.trim().toUpperCase();
  if (!symbol) throw new Error('UNIFIED_SEQUENCE_TRAINING_SYMBOL_REQUIRED');
  const configFingerprint = sequenceTrainingConfigFingerprint(algorithm);
  const fetchDataset = dependencies.fetchDataset
    ?? fetchUnifiedSequenceDataset;
  const runTraining = dependencies.runTraining
    ?? runUnifiedSequenceAlgorithmTraining;
  let attempt = force
    ? null
    : await readSequenceSliceAttempt(config, configFingerprint, symbol);
  const resumedAttempt = attempt !== null;
  if (force) await clearSequenceSliceAttempt(config, symbol);

  const enabledKey = `${config.envPrefix}_CHALLENGER_ENABLED`;
  const autoRunKey = `${config.envPrefix}_CHALLENGER_AUTO_RUN`;
  const runOnStartKey = `${config.envPrefix}_CHALLENGER_RUN_ON_START`;
  const disabledDetail = !truthy(enabledKey, false)
    ? `${config.envPrefix}_CHALLENGER_DISABLED`
    : !force && !truthy(autoRunKey, false)
      ? `${config.envPrefix}_CHALLENGER_AUTO_RUN_DISABLED`
      : null;
  if (disabledDetail) {
    return {
      result: sliceStatusResult(config, configFingerprint, disabledDetail),
      attempt: {
        bundleId: attempt?.bundleId ?? null,
        asOf: attempt?.asOf ?? null,
        horizonMinutes: attempt?.pendingHorizon ?? null,
        completedHeads: attempt?.completedHorizons.length ?? 0,
        totalHeads: 3,
        action: 'not_due_or_disabled',
        continuationPending: false,
        scheduleContinuation: false,
        bundleComplete: false
      }
    };
  }
  const runtime = runtimeByAlgorithm[algorithm];
  if (!force && !resumedAttempt) {
    if (!runtime.initializedSymbols.has(symbol)) {
      runtime.initializedSymbols.add(symbol);
      if (!truthy(runOnStartKey, false)) {
        runtime.nextRunAtBySymbol.set(
          symbol,
          Date.now() + sequenceIntervalMs(config)
        );
      }
    }
    if (Date.now() < (runtime.nextRunAtBySymbol.get(symbol) ?? 0)) {
      return {
        result: sliceStatusResult(
          config,
          configFingerprint,
          `${config.envPrefix}_CHALLENGER_INTERVAL_NOT_REACHED`
        ),
        attempt: {
          bundleId: null,
          asOf: null,
          horizonMinutes: null,
          completedHeads: 0,
          totalHeads: 3,
          action: 'not_due_or_disabled',
          continuationPending: false,
          scheduleContinuation: false,
          bundleComplete: false
        }
      };
    }
  }

  if (attempt?.retryAt && Date.now() < Date.parse(attempt.retryAt)) {
    return {
      result: sliceStatusResult(
        config,
        configFingerprint,
        `${config.envPrefix}_SLICE_RETRY_NOT_REACHED`,
        attempt.bundleId
      ),
      attempt: {
        bundleId: attempt.bundleId,
        asOf: attempt.asOf,
        horizonMinutes: attempt.pendingHorizon,
        completedHeads: attempt.completedHorizons.length,
        totalHeads: 3,
        action: 'retry_wait',
        continuationPending: true,
        scheduleContinuation: false,
        bundleComplete: false
      }
    };
  }

  if (!attempt) {
    const asOf = new Date().toISOString();
    const descriptors: StagedSequenceDatasetDescriptor[] = [];
    // A missing/legacy/invalid attempt cannot prove the lineage of any
    // already-fitted partial bundle. Abandon it and atomically replace every
    // staged file before assigning a fresh bundle id.
    await clearSequenceSliceAttempt(config, symbol);
    for (const horizonMinutes of horizons) {
      try {
        const dataset = await fetchDataset(
          horizonMinutes,
          sequenceDatasetLimit(config),
          asOf,
          symbol
        );
        const fingerprint = sequenceDatasetFingerprint(
          dataset,
          configFingerprint,
          algorithm
        );
        descriptors.push(await writeStagedSequenceDataset(
          config,
          symbol,
          horizonMinutes,
          dataset,
          fingerprint
        ));
      } catch (error) {
        if (!isUnifiedDatasetTransportFailure(error)) throw error;
        const reason = isUnifiedDatasetBuildTimeout(error)
          ? 'TIMEOUT'
          : 'TRANSPORT';
        // A disconnected/timed-out HTTP client does not cancel the API's
        // CPU-bound single-flight build.  Release this queue turn as deferred
        // and, critically, do not request the remaining horizons.  This keeps
        // a recoverable capacity event out of red crash semantics and avoids
        // multiplying abandoned builds behind the serial scheduler.
        runtime.initializedSymbols.add(symbol);
        runtime.nextRunAtBySymbol.set(
          symbol,
          Date.now() + sequenceRetryMs(config)
        );
        await clearSequenceSliceAttempt(config, symbol);
        return {
          result: sliceStatusResult(
            config,
            configFingerprint,
            `${config.envPrefix}_DATASET_BUILD_DEFERRED:${reason}`
          ),
          attempt: {
            bundleId: null,
            asOf,
            horizonMinutes,
            completedHeads: 0,
            totalHeads: 3,
            action: 'retry_wait',
            continuationPending: false,
            scheduleContinuation: false,
            bundleComplete: false
          }
        };
      }
    }
    const previous = await readCheckpoint(config, symbol);
    if (
      !force
      && sequenceCheckpointMatches(
        previous,
        descriptors,
        configFingerprint,
        algorithm,
        symbol
      )
    ) {
      runtimeByAlgorithm[algorithm].initializedSymbols.add(symbol);
      runtimeByAlgorithm[algorithm].nextRunAtBySymbol.set(
        symbol,
        Date.now() + sequenceIntervalMs(config)
      );
      await clearSequenceSliceAttempt(config, symbol);
      return {
        result: {
          ...sliceStatusResult(
            config,
            configFingerprint,
            'UNCHANGED_DATASET',
            previous?.bundleId,
            descriptors.map((descriptor) => ({
              trainingSymbol: symbol,
              horizonMinutes: descriptor.horizonMinutes,
              status: 'skipped',
              rows: descriptor.rows,
              sequences: descriptor.sequences,
              detail: 'UNCHANGED_DATASET'
            }))
          ),
          checkpointed: true
        },
        attempt: {
          bundleId: previous?.bundleId ?? null,
          asOf,
          horizonMinutes: null,
          completedHeads: 3,
          totalHeads: 3,
          action: 'bundle_unchanged',
          continuationPending: false,
          scheduleContinuation: false,
          bundleComplete: true
        }
      };
    }
    const bundleId =
      `${config.bundlePrefix}-${symbol.toLowerCase()}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}-`
      + randomUUID().slice(0, 8);
    attempt = {
      schemaVersion: 'unified-sequence-slice-attempt-v3',
      algorithm,
      trainingSymbol: symbol,
      configFingerprint,
      bundleId,
      asOf,
      expectedDatasetFingerprints: Object.fromEntries(
        descriptors.map((descriptor) => [
          String(descriptor.horizonMinutes),
          descriptor.fingerprint
        ])
      ),
      stagedDatasets: Object.fromEntries(
        descriptors.map((descriptor) => [
          String(descriptor.horizonMinutes),
          descriptor
        ])
      ),
      completedHorizons: [],
      headResults: [],
      pendingHorizon: 5,
      pendingEvaluationIndex: 0,
      startedAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      retryAt: null
    };
    await writeSequenceSliceAttempt(config, attempt);
  }

  const horizonMinutes = attempt.pendingHorizon;
  const expectedDatasetFingerprints = Object.fromEntries(
    horizons.map((horizon) => [
      horizon,
      attempt!.expectedDatasetFingerprints[String(horizon)]
    ])
  ) as Record<SequenceHorizon, string>;
  let stagedDataset: SequenceDataset;
  try {
    stagedDataset = await readStagedSequenceDataset(
      config,
      attempt,
      horizonMinutes
    );
  } catch (error) {
    const invalidatedBundleId = attempt.bundleId;
    const invalidatedAsOf = attempt.asOf;
    const completedHeads = attempt.completedHorizons.length;
    const detail = error instanceof Error
      ? error.message
      : `${config.envPrefix}_SLICE_STAGED_DATASET_INVALID`;
    await clearSequenceSliceAttempt(config, symbol);
    runtime.initializedSymbols.add(symbol);
    runtime.nextRunAtBySymbol.set(symbol, 0);
    return {
      result: sliceStatusResult(
        config,
        configFingerprint,
        `${config.envPrefix}_SLICE_ATTEMPT_INVALIDATED:${detail}`,
        invalidatedBundleId
      ),
      attempt: {
        bundleId: invalidatedBundleId,
        asOf: invalidatedAsOf,
        horizonMinutes,
        completedHeads,
        totalHeads: 3,
        action: 'attempt_invalidated',
        continuationPending: true,
        scheduleContinuation: true,
        bundleComplete: false
      }
    };
  }
  const expectedDatasetLineages = Object.fromEntries(
    horizons.map((horizon) => {
      const descriptor = attempt!.stagedDatasets[String(horizon)];
      return [horizon, {
        horizonMinutes: horizon,
        trainingSymbol: symbol,
        datasetVersion: descriptor.datasetVersion,
        datasetManifestId: descriptor.datasetManifestId,
        fingerprint: descriptor.fingerprint
      }];
    })
  ) as Record<SequenceHorizon, SequenceDatasetLineage>;
  const result = await runTraining(
    algorithm,
    force,
    (progress) => onProgress?.({
      ...progress,
      completedHeads: Math.min(
        3,
        attempt!.completedHorizons.length + progress.completedHeads
      ),
      totalHeads: 3,
      progress: Math.round(
        (
          attempt!.completedHorizons.length + progress.completedHeads
        ) / 3 * 100
      )
    }),
    {
      trainingSymbol: symbol,
      resumePlan: {
        horizons: [horizonMinutes],
        bundleId: attempt.bundleId
      },
      bypassInterval: resumedAttempt
        || attempt.completedHorizons.length > 0
        || force,
      asOf: attempt.asOf,
      finalizePartialCheckpoint: horizonMinutes === 30,
      expectedDatasetFingerprints,
      datasetOverrides: { [horizonMinutes]: stagedDataset },
      expectedDatasetLineages,
      walkForwardChunkIndex: attempt.pendingEvaluationIndex ?? 0
    }
  );
  const head = result.horizons.find(
    (candidate) => candidate.horizonMinutes === horizonMinutes
  );
  const evaluationChunkCheckpointed = head?.status === 'skipped'
    && head.detail?.startsWith('TRAINING_CHUNK_CHECKPOINTED:') === true;
  if (evaluationChunkCheckpointed) {
    const completedEvaluations = finite(
      head.metrics?.walk_forward_completed_evaluation_count
    );
    const previousEvaluationIndex = attempt.pendingEvaluationIndex ?? 0;
    if (
      !Number.isInteger(completedEvaluations)
      || completedEvaluations <= previousEvaluationIndex
      || completedEvaluations > 80
    ) {
      const invalidatedBundleId = attempt.bundleId;
      const invalidatedAsOf = attempt.asOf;
      await clearSequenceSliceAttempt(config, symbol);
      return {
        result: sliceStatusResult(
          config,
          configFingerprint,
          `${config.envPrefix}_SLICE_CHUNK_CURSOR_INVALIDATED`,
          invalidatedBundleId
        ),
        attempt: {
          bundleId: invalidatedBundleId,
          asOf: invalidatedAsOf,
          horizonMinutes,
          completedHeads: attempt.completedHorizons.length,
          totalHeads: 3,
          action: 'attempt_invalidated',
          continuationPending: true,
          scheduleContinuation: true,
          bundleComplete: false
        }
      };
    }
    attempt = {
      ...attempt,
      pendingHorizon: horizonMinutes,
      pendingEvaluationIndex: completedEvaluations,
      updatedAt: new Date().toISOString(),
      retryAt: null
    };
    await writeSequenceSliceAttempt(config, attempt);
    return {
      result,
      attempt: {
        bundleId: attempt.bundleId,
        asOf: attempt.asOf,
        horizonMinutes,
        completedHeads: attempt.completedHorizons.length,
        totalHeads: 3,
        action: 'evaluation_chunk_checkpointed',
        continuationPending: true,
        scheduleContinuation: true,
        bundleComplete: false
      }
    };
  }
  const evaluationCheckpointLost = head?.status === 'failed'
    && head.detail?.includes(
      'WALK_FORWARD_CHUNK_INDEX_AHEAD_OF_CHECKPOINT'
    ) === true;
  if (evaluationCheckpointLost) {
    const invalidatedBundleId = attempt.bundleId;
    const invalidatedAsOf = attempt.asOf;
    const completedHeads = attempt.completedHorizons.length;
    await clearSequenceSliceAttempt(config, symbol);
    return {
      result: sliceStatusResult(
        config,
        configFingerprint,
        `${config.envPrefix}_SLICE_CHUNK_CHECKPOINT_LOST_INVALIDATED`,
        invalidatedBundleId
      ),
      attempt: {
        bundleId: invalidatedBundleId,
        asOf: invalidatedAsOf,
        horizonMinutes,
        completedHeads,
        totalHeads: 3,
        action: 'attempt_invalidated',
        continuationPending: true,
        scheduleContinuation: true,
        bundleComplete: false
      }
    };
  }
  const terminal = head?.status === 'trained' || head?.status === 'rejected';
  if (terminal) {
    const headResults = [
      ...attempt.headResults.filter(
        (candidate) => candidate.horizonMinutes !== horizonMinutes
      ),
      head!
    ].sort((left, right) => left.horizonMinutes - right.horizonMinutes);
    const completedHorizons = [...new Set([
      ...attempt.completedHorizons,
      horizonMinutes
    ])].sort((left, right) => left - right) as SequenceHorizon[];
    const nextHorizon = horizons.find(
      (candidate) => !completedHorizons.includes(candidate)
    );
    if (nextHorizon !== undefined) {
      attempt = {
        ...attempt,
        completedHorizons,
        headResults,
        pendingHorizon: nextHorizon,
        pendingEvaluationIndex: 0,
        updatedAt: new Date().toISOString(),
        retryAt: null
      };
      await writeSequenceSliceAttempt(config, attempt);
      return {
        result,
        attempt: {
          bundleId: attempt.bundleId,
          asOf: attempt.asOf,
          horizonMinutes,
          completedHeads: completedHorizons.length,
          totalHeads: 3,
          action: 'head_terminal',
          continuationPending: true,
          scheduleContinuation: true,
          bundleComplete: false
        }
      };
    }
    if (result.checkpointed === true) {
      await clearSequenceSliceAttempt(config, symbol);
      const aggregateStatus = headResults.every(
        (candidate) => candidate.status === 'trained'
      ) ? 'trained' : 'rejected';
      const aggregateResult: UnifiedSequenceTrainingResult = {
        ...result,
        status: aggregateStatus,
        detail: aggregateStatus === 'trained'
          ? `${config.label}_BUNDLE_EVALUATED_CANDIDATE_SHADOW_ONLY`
          : `${config.label}_BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS`,
        horizons: headResults,
        bundleVersion: headResults
          .map((candidate) => candidate.version ?? '')
          .filter(Boolean)
          .join('|') || undefined,
        checkpointed: true
      };
      return {
        result: aggregateResult,
        attempt: {
          bundleId: attempt.bundleId,
          asOf: attempt.asOf,
          horizonMinutes,
          completedHeads: 3,
          totalHeads: 3,
          action: 'head_terminal',
          continuationPending: false,
          scheduleContinuation: false,
          bundleComplete: true
        }
      };
    }
  }

  const nonRetryableSkip = result.status === 'skipped'
    && (
      result.detail.endsWith('_DISABLED')
      || result.detail.endsWith('_AUTO_RUN_DISABLED')
      || result.detail.endsWith('_INTERVAL_NOT_REACHED')
    );
  if (nonRetryableSkip && attempt.completedHorizons.length === 0) {
    await clearSequenceSliceAttempt(config, symbol);
    return {
      result,
      attempt: {
        bundleId: attempt.bundleId,
        asOf: attempt.asOf,
        horizonMinutes,
        completedHeads: 0,
        totalHeads: 3,
        action: 'not_due_or_disabled',
        continuationPending: false,
        scheduleContinuation: false,
        bundleComplete: false
      }
    };
  }
  attempt = {
    ...attempt,
    pendingHorizon: horizonMinutes,
    updatedAt: new Date().toISOString(),
    retryAt: new Date(Date.now() + sequenceRetryMs(config)).toISOString()
  };
  await writeSequenceSliceAttempt(config, attempt);
  return {
    result,
    attempt: {
      bundleId: attempt.bundleId,
      asOf: attempt.asOf,
      horizonMinutes,
      completedHeads: attempt.completedHorizons.length,
      totalHeads: 3,
      action: 'retry_scheduled',
      continuationPending: true,
      scheduleContinuation: false,
      bundleComplete: false
    }
  };
}

const sequenceSliceSymbolCursor: Record<SequenceChallengerAlgorithm, number> = {
  temporal_cnn: 0,
  patchtst: 0,
  causal_ssm: 0
};

/**
 * Advance one durable, symbol-local sequence bundle per heavy queue turn.
 * Existing partial attempts finish first; otherwise symbols rotate fairly.
 */
export async function runUnifiedSequenceTrainingSlice(
  algorithm: SequenceChallengerAlgorithm,
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void,
  dependencies: SequenceTrainingSliceDependencies = {}
): Promise<UnifiedSequenceTrainingSliceResult> {
  const targetSymbols = dependencies.trainingSymbols
    ? [...new Set(dependencies.trainingSymbols
      .map((value) => value.trim().toUpperCase())
      .filter(Boolean))]
    : unifiedTrainingSymbols();
  if (targetSymbols.length === 0) throw new Error('UNIFIED_SEQUENCE_TRAINING_SYMBOLS_EMPTY');
  const config = sequenceAlgorithmConfigs[algorithm];
  const fingerprint = sequenceTrainingConfigFingerprint(algorithm);
  const active: string[] = [];
  if (!force) {
    for (const symbol of targetSymbols) {
      if (await readSequenceSliceAttempt(config, fingerprint, symbol)) active.push(symbol);
    }
  }
  const cursor = sequenceSliceSymbolCursor[algorithm] % targetSymbols.length;
  // Injected dependencies are deterministic test/research harnesses and are
  // conventionally scoped to the first configured symbol. Production queue
  // turns (no injections) retain fair per-symbol rotation.
  const injectedHarness = Boolean(
    (dependencies.fetchDataset || dependencies.runTraining)
    && !dependencies.trainingSymbols
  );
  const symbol = active[0] ?? targetSymbols[injectedHarness ? 0 : cursor]!;
  sequenceSliceSymbolCursor[algorithm] = (targetSymbols.indexOf(symbol) + 1) % targetSymbols.length;
  return runUnifiedSequenceTrainingSliceForSymbol(
    algorithm,
    symbol,
    force,
    onProgress,
    dependencies
  );
}

async function runUnifiedSequenceForAllSymbols(
  algorithm: SequenceChallengerAlgorithm,
  force: boolean,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void
): Promise<UnifiedSequenceTrainingResult> {
  const targetSymbols = unifiedTrainingSymbols();
  const rows: UnifiedSequenceTrainingResult[] = [];
  for (const trainingSymbol of targetSymbols) {
    rows.push(await runUnifiedSequenceAlgorithmTraining(
      algorithm,
      force,
      onProgress,
      { trainingSymbol, bypassInterval: true }
    ));
  }
  const config = sequenceAlgorithmConfigs[algorithm];
  const heads = rows.flatMap((row) => row.horizons);
  const status = rows.length > 0 && rows.every((row) => row.status === 'skipped')
    ? 'skipped'
    : aggregateTrainingHeadStatus(heads, targetSymbols.length * horizons.length);
  return {
    component: config.component,
    algorithm,
    architecture: config.architecture,
    stage: 'candidate_shadow',
    researchOnly: true,
    executionAllowed: false,
    status,
    detail: `${config.label}_PER_SYMBOL_${status.toUpperCase()}`,
    horizons: heads,
    bundleIds: Object.fromEntries(rows.flatMap((row, index) => row.bundleId ? [[targetSymbols[index]!, row.bundleId]] : [])),
    bundleVersion: rows.map((row) => row.bundleVersion ?? '').filter(Boolean).join('|') || undefined,
    configFingerprint: sequenceTrainingConfigFingerprint(algorithm),
    trainingBudget: sequenceTrainingBudget(algorithm),
    checkpointed: rows.length > 0 && rows.every((row) => row.checkpointed === true)
  };
}

export function runUnifiedSequenceChallengerTraining(
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void
): Promise<UnifiedSequenceTrainingResult> {
  return runUnifiedSequenceForAllSymbols('temporal_cnn', force, onProgress);
}

export function runUnifiedPatchTstChallengerTraining(
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void
): Promise<UnifiedSequenceTrainingResult> {
  return runUnifiedSequenceForAllSymbols('patchtst', force, onProgress);
}

export function runUnifiedCausalSsmChallengerTraining(
  force = false,
  onProgress?: (progress: UnifiedSequenceTrainingProgress) => void
): Promise<UnifiedSequenceTrainingResult> {
  return runUnifiedSequenceForAllSymbols('causal_ssm', force, onProgress);
}
