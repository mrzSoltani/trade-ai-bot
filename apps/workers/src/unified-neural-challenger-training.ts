import { createHash, randomUUID } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, relative, resolve } from 'node:path';
import {
  fetchUnifiedMarketDataset,
  isUnifiedDatasetBuildTimeout,
  isUnifiedDatasetTransportFailure,
  readStagedUnifiedTrainingDataset,
  stageUnifiedTrainingDataset,
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_SAMPLE_WEIGHT_CONTRACT,
  UNIFIED_STATE_VERSION,
  unifiedDatasetFingerprint,
  unifiedAverageUniquenessWeights,
  unifiedFastProfitSampleWeights,
  unifiedTrainingAttemptFingerprint,
  unifiedTrainingDatasetLineage,
  unifiedTrainingSymbols,
  type UnifiedTrainingDatasetLineage
} from './unified-market-training';
import type { LongRunningJsonResponse } from './long-running-http';
import {
  aggregateTrainingHeadStatus,
  qualityGateReasonsFromMetadata
} from './training-result-report';
import {
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingDeferredDetail,
  waitForTrainingAvailability
} from './training-http';

type TrainingResponse = {
  run_id?: string;
  model_version?: string;
  status?: 'trained' | 'rejected';
  metrics?: Record<string, number>;
  artifact_path?: string | null;
  algorithm?: string;
  metadata?: Record<string, unknown>;
  detail?: unknown;
};

/**
 * The model-training service owns a process-wide lock.  A request can lose
 * its client socket while the server keeps fitting (large neural payloads can
 * take several minutes), so immediately posting the next head produces a
 * misleading 409/`TRAINING_ALREADY_RUNNING`.  Keep the request itself on the
 * long-running HTTP client and, after a transport/lock error, wait for the
 * service to report that its lock is free before retrying the same idempotent
 * run id.
 */
const trainingBusyWaitMs = (): number =>
  Math.max(
    1_000,
    Math.min(
      600_000,
      (Number.parseInt(
        process.env.UNIFIED_NEURAL_TRAINING_BUSY_WAIT_SECONDS ?? '180',
        10
      ) || 180) * 1_000
    )
  );

const trainingBusyPollMs = (): number =>
  Math.max(
    100,
    Math.min(
      10_000,
      Number.parseInt(
        process.env.UNIFIED_NEURAL_TRAINING_BUSY_POLL_MS ?? '2_000',
        10
      ) || 2_000
    )
  );

const trainingTransportRetries = (): number =>
  Math.max(
    0,
    Math.min(
      3,
      Number.parseInt(
        process.env.UNIFIED_NEURAL_TRAINING_TRANSPORT_RETRIES ?? '1',
        10
      ) || 1
    )
  );

/**
 * Wait until model-training's process-wide lock is released.  Health polling
 * deliberately requires an explicit `trainingBusy: false`; treating a
 * malformed/old health response as idle could overlap two fits.
 */
export async function waitForNeuralTrainingAvailability(
  baseUrl = apiTrainingBase()
): Promise<void> {
  await waitForTrainingAvailability(
    `${baseUrl.replace(/\/$/, '')}/health`,
    trainingBusyWaitMs(),
    trainingBusyPollMs()
  );
}

/**
 * Submit one TabM head with a transport-safe client.  At most the configured
 * number of retries is made, and each retry is gated by `/health` so a socket
 * reset cannot start overlapping model fits.
 */
export async function postTabmTraining(
  payload: unknown,
  timeoutMs: number,
  baseUrl = apiTrainingBase()
): Promise<LongRunningJsonResponse<TrainingResponse>> {
  return postModelTrainingJson<TrainingResponse>(
    `${baseUrl.replace(/\/$/, '')}/train`,
    payload,
    {
      timeoutMs,
      // Neural evaluation metadata includes fold/seed diagnostics and epoch
      // curves. Keep a bounded but generous response envelope.
      maximumResponseBytes: 64 * 1024 * 1024,
      idempotent: true,
      transportRetries: trainingTransportRetries(),
      waitForBusy: true,
      busyWaitMs: trainingBusyWaitMs(),
      busyPollMs: trainingBusyPollMs(),
      healthUrl: `${baseUrl.replace(/\/$/, '')}/health`
    }
  );
}

export type UnifiedNeuralTrainingResult = {
  component: 'unified_neural_challenger_bundle';
  algorithm: 'tabm';
  architecture: 'neural_tabm_v1';
  stage: 'research_shadow';
  executionAllowed: false;
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  horizons: Array<{
    trainingSymbol: string;
    horizonMinutes: number;
    status: string;
    samples?: number;
    version?: string;
    metrics?: Record<string, number>;
    detail?: string;
    qualityGateReasons?: string[];
  }>;
  bundleId?: string;
  bundleIds?: Record<string, string>;
  bundleVersion?: string;
};

export type UnifiedNeuralTrainingProgress = {
  trainingSymbol?: string;
  phase: 'loading_dataset' | 'training_head' | 'head_completed';
  horizonMinutes: number;
  completedHeads: number;
  totalHeads: number;
  progress: number;
  status?: string;
  samples?: number;
  version?: string;
};

const apiTrainingBase = (): string =>
  (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const truthy = (name: string, fallback = false): boolean =>
  (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const horizons = [5, 15, 30] as const;
type NeuralHorizon = typeof horizons[number];
const nextRunAtBySymbol = new Map<string, number>();
let neuralSliceSymbolCursor = 0;
let running = false;

export function selectNeuralTrainingSliceSymbol(
  targetSymbols: readonly string[],
  activeSymbols: readonly string[],
  cursor: number
): { symbol: string; nextCursor: number } {
  const symbols = [...new Set(targetSymbols
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean))];
  if (symbols.length === 0) throw new Error('UNIFIED_NEURAL_TRAINING_SYMBOLS_EMPTY');
  const active = new Set(activeSymbols.map((value) => value.trim().toUpperCase()));
  const normalizedCursor = Number.isFinite(cursor)
    ? ((Math.trunc(cursor) % symbols.length) + symbols.length) % symbols.length
    : 0;
  const symbol = symbols.find((candidate) => active.has(candidate))
    ?? symbols[normalizedCursor]!;
  return {
    symbol,
    nextCursor: (symbols.indexOf(symbol) + 1) % symbols.length
  };
}

const neuralSkippedSymbolHeads = (
  trainingSymbol: string,
  detail: string
): UnifiedNeuralTrainingResult['horizons'] => horizons.map(
  (horizonMinutes) => ({
    trainingSymbol,
    horizonMinutes,
    status: 'skipped',
    detail
  })
);

export type NeuralStagedDatasetDescriptor = {
  trainingSymbol: string;
  horizonMinutes: NeuralHorizon;
  runId: string;
  spoolRelativePath: string;
  spoolSha256: string;
  samples: number;
  classDistribution: { sell: number; flat: number; buy: number };
  fingerprint: string;
  lineage: UnifiedTrainingDatasetLineage;
};

export type NeuralTerminalHead = UnifiedNeuralTrainingResult['horizons'][number] & {
  status: 'trained' | 'rejected';
  version: string;
  runId: string;
  artifactPath: string;
  artifactSha256: string;
  datasetFingerprint: string;
};

export type NeuralTrainingCheckpoint = {
  schemaVersion: 'unified-neural-checkpoint-v3';
  algorithm: 'tabm';
  trainingSymbol: string;
  runtimeVersion: string;
  configFingerprint: string;
  attemptFingerprint: string;
  bundleId: string;
  datasets: NeuralStagedDatasetDescriptor[];
  heads: NeuralTerminalHead[];
  lifecycle: 'active' | 'complete' | 'abandoned';
  startedAt: string;
  updatedAt: string;
  completedAt?: string;
  abandonedAt?: string;
  abandonReason?: string;
};

const checkpointPath = (trainingSymbol: string): string => {
  const symbol = trainingSymbol.trim().toLowerCase();
  const configured = process.env.UNIFIED_NEURAL_CHECKPOINT_PATH;
  if (configured) {
    const target = resolve(configured);
    return resolve(dirname(target), `${target.slice(target.lastIndexOf('\\') + 1).replace(/\.json$/i, '')}-${symbol}.json`);
  }
  return resolve(__dirname, `../../../storage/training-checkpoints/unified-neural-challenger-${symbol}.json`);
};

const spoolRoot = (): string => resolve(
  process.env.UNIFIED_NEURAL_SPOOL_ROOT
    ?? resolve(
      __dirname,
      '../../../storage/training-spool/unified-neural-challenger'
    )
);

/**
 * Python resolves MODEL_ARTIFACTS_DIR relative to the repository root. The
 * managed Worker intentionally runs with apps/workers as its current working
 * directory, so resolving the same relative value against process.cwd()
 * rejects a perfectly valid trainer artifact. Keep both services on the same
 * project-root contract without allowing paths outside the configured root.
 */
export const neuralArtifactRoot = (): string => {
  const projectRoot = resolve(__dirname, '../../..');
  const configured = (process.env.MODEL_ARTIFACTS_DIR ?? './storage/models')
    .trim();
  return isAbsolute(configured)
    ? resolve(configured)
    : resolve(projectRoot, configured);
};

const sha256Pattern = /^[a-f0-9]{64}$/;
const bundleIdPattern = /^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$/;
const NEURAL_SAMPLE_WEIGHT_CONTRACT = UNIFIED_SAMPLE_WEIGHT_CONTRACT;

const normalizedPathEquals = (left: string, right: string): boolean =>
  process.platform === 'win32'
    ? resolve(left).toLowerCase() === resolve(right).toLowerCase()
    : resolve(left) === resolve(right);

const pathWithin = (root: string, candidate: string): boolean => {
  const child = relative(resolve(root), resolve(candidate));
  return child === '' || (!child.startsWith('..') && !isAbsolute(child));
};

const expectedSpoolRelativePath = (
  bundleId: string,
  trainingSymbol: string,
  horizonMinutes: NeuralHorizon
): string => `${bundleId}/${trainingSymbol.trim().toUpperCase()}-${horizonMinutes}m.v8`;

function resolveSpoolRelativePath(relativePath: string): string {
  const target = resolve(spoolRoot(), relativePath);
  if (!pathWithin(spoolRoot(), target)) {
    throw new Error('UNIFIED_NEURAL_SPOOL_PATH_OUTSIDE_ROOT');
  }
  return target;
}

export function neuralTrainingConfigFingerprint(): string {
  const defaults: Readonly<Record<string, string>> = {
    MODEL_TABM_EPOCHS: '24',
    MODEL_TABM_BATCH_SIZE: '256',
    MODEL_TABM_LEARNING_RATE: '0.002',
    MODEL_TABM_WEIGHT_DECAY: '0.00001',
    MODEL_TABM_ENSEMBLE_SIZE: '8',
    MODEL_TABM_N_BLOCKS: '2',
    MODEL_TABM_D_BLOCK: '128',
    MODEL_TABM_DROPOUT: '0.1',
    MODEL_TABM_CLASS_WEIGHT: 'sqrt_balanced',
    MODEL_TABM_DEVICE: 'auto',
    MODEL_TABM_NUM_THREADS: '2',
    SCIENTIFIC_CPU_THREADS: '2',
    TORCH_NUM_INTEROP_THREADS: '1',
    MODEL_MIN_TRAINING_SAMPLES: '1000',
    MODEL_MIN_AVAILABLE_MEMORY_MB: '768',
    MODEL_VALIDATION_SPLIT: '0.2',
    MODEL_TEST_SPLIT: '0.15',
    MODEL_PURGE_GAP_SAMPLES: '4',
    MODEL_WALK_FORWARD_FOLDS: '3',
    MODEL_WALK_FORWARD_MIN_SEEDS: '3',
    MODEL_EMBARGO_BARS: '2',
    MODEL_REQUIRE_WALK_FORWARD: 'true',
    MODEL_DECISION_THRESHOLD_MIN: '-1.0',
    MODEL_DECISION_THRESHOLD_MAX: '0.50',
    MODEL_DECISION_THRESHOLD_STEPS: '21',
    MODEL_THRESHOLD_MIN_FEASIBLE_TRADE_FRACTION: '0.25',
    MODEL_MAX_VALIDATION_ACTIVE_TRADE_RATE: '0.15',
    MODEL_MIN_VALIDATION_ACTIVE_TRADES: '60',
    MODEL_MIN_TEST_ACTIVE_TRADES: '40',
    MODEL_REQUIRE_RETURN_METRICS: 'true',
    MODEL_REQUIRE_POSITIVE_VALIDATION_RETURN: 'true',
    MODEL_REQUIRE_POSITIVE_TEST_RETURN: 'true',
    MODEL_MIN_TEST_BALANCED_ACCURACY: '0.0',
    MODEL_MIN_TEST_ROC_AUC: '0.55',
    MODEL_MIN_VALIDATION_DIRECTIONAL_HIT_RATE: '0.52',
    MODEL_MIN_TEST_DIRECTIONAL_HIT_RATE: '0.52',
    MODEL_MIN_TEST_SHARPE: '0.0',
    MODEL_MAX_TEST_DRAWDOWN: '0.15',
    MODEL_STRESS_COST_MULTIPLIER: '1.5',
    MODEL_MIN_STRESS_TEST_RETURN: '0.0',
    MODEL_REQUIRE_OUTPERFORM_TREND_BASELINE: 'true',
    UNIFIED_MARKET_MIN_TRAINING_SAMPLES: '2000',
    UNIFIED_NEURAL_CHALLENGER_DATASET_LIMIT:
      process.env.UNIFIED_MARKET_DATASET_LIMIT ?? '30000',
    UNIFIED_STOP_ATR_MULTIPLIER: '0.75',
    MINIMUM_EFFECTIVE_RISK_REWARD: '2',
    UNIFIED_MARKET_HISTORY_BARS:
      process.env.MARKET_DATA_BACKFILL_M1_BARS
        ?? process.env.MARKET_DATA_BACKFILL_TOTAL_BARS
        ?? '500000',
    UNIFIED_MARKET_HISTORY_WINDOWS: '4',
    UNIFIED_MARKET_RECENT_WINDOW_SHARE: '0.30',
    UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS: '30',
    UNIFIED_FIT_RECENCY_MIN_MULTIPLIER: '0.85',
    UNIFIED_FIT_RECENCY_MAX_MULTIPLIER: '1.25'
  };
  return createHash('sha256').update(JSON.stringify({
    contract: 'unified-neural-durable-attempt-v2',
    algorithm: 'tabm',
    sampleWeightContract: NEURAL_SAMPLE_WEIGHT_CONTRACT,
    codeCommit: process.env.CODE_COMMIT ?? 'unknown',
    stateVersion: UNIFIED_STATE_VERSION,
    labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    values: Object.fromEntries(
      Object.entries(defaults)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([key, fallback]) => [key, process.env[key] ?? fallback])
    )
  })).digest('hex');
}

export function resumableNeuralCheckpoint(
  value: NeuralTrainingCheckpoint | null,
  configFingerprint: string,
  expectedTrainingSymbol?: string
): NeuralTrainingCheckpoint | null {
  const trainingSymbol = String(value?.trainingSymbol ?? '').trim().toUpperCase();
  if (
    value?.schemaVersion !== 'unified-neural-checkpoint-v3'
    || value.algorithm !== 'tabm'
    || !trainingSymbol
    || (expectedTrainingSymbol
      && trainingSymbol !== expectedTrainingSymbol.trim().toUpperCase())
    || value.runtimeVersion !== process.versions.node
    || value.configFingerprint !== configFingerprint
    || !bundleIdPattern.test(value.bundleId)
    || !sha256Pattern.test(value.attemptFingerprint)
    || !['active', 'complete'].includes(value.lifecycle)
    || !Array.isArray(value.datasets)
    || value.datasets.length !== horizons.length
    || !Array.isArray(value.heads)
    || !Number.isFinite(Date.parse(value.startedAt))
    || !Number.isFinite(Date.parse(value.updatedAt))
  ) return null;
  const seenDatasets = new Set<number>();
  for (const dataset of value.datasets) {
    const horizonMinutes = dataset.horizonMinutes as NeuralHorizon;
    const distribution = dataset.classDistribution;
    if (
      !horizons.includes(horizonMinutes)
      || seenDatasets.has(horizonMinutes)
      || dataset.runId !== `${value.bundleId}-${horizonMinutes}m`
      || dataset.spoolRelativePath !== expectedSpoolRelativePath(
        value.bundleId,
        trainingSymbol,
        horizonMinutes
      )
      || !sha256Pattern.test(dataset.spoolSha256)
      || !sha256Pattern.test(dataset.fingerprint)
      || !Number.isInteger(dataset.samples)
      || dataset.samples <= 0
      || !distribution
      || !Number.isInteger(distribution.sell)
      || !Number.isInteger(distribution.flat)
      || !Number.isInteger(distribution.buy)
      || distribution.sell < 0
      || distribution.flat < 0
      || distribution.buy < 0
      || distribution.sell + distribution.flat + distribution.buy
        !== dataset.samples
      || dataset.lineage?.horizonMinutes !== horizonMinutes
      || dataset.trainingSymbol !== trainingSymbol
      || dataset.lineage?.trainingSymbol !== trainingSymbol
      || dataset.lineage.rowCount !== dataset.samples
      || typeof dataset.lineage.datasetVersion !== 'string'
      || !dataset.lineage.datasetVersion
      || typeof dataset.lineage.manifestId !== 'string'
      || !dataset.lineage.manifestId
      || typeof dataset.lineage.featureSetVersion !== 'string'
      || !dataset.lineage.featureSetVersion
      || typeof dataset.lineage.costModelVersion !== 'string'
      || !dataset.lineage.costModelVersion
      || typeof dataset.lineage.labelContractVersion !== 'string'
      || dataset.lineage.labelContractVersion
        !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
      || !Array.isArray(dataset.lineage.featureNames)
      || dataset.lineage.featureNames.length === 0
      || dataset.lineage.featureNames.some((name) => typeof name !== 'string')
      || unifiedDatasetFingerprint(dataset.lineage, configFingerprint)
        !== dataset.fingerprint
    ) return null;
    seenDatasets.add(horizonMinutes);
  }
  if (
    unifiedTrainingAttemptFingerprint(
      value.datasets.map((dataset) => ({
        trainingSymbol: dataset.trainingSymbol,
        horizonMinutes: dataset.horizonMinutes,
        fingerprint: dataset.fingerprint
      })),
      configFingerprint
    ) !== value.attemptFingerprint
  ) return null;

  const seenHeads = new Set<number>();
  for (const head of value.heads) {
    const horizonMinutes = head.horizonMinutes as NeuralHorizon;
    const dataset = value.datasets.find(
      (item) => item.horizonMinutes === horizonMinutes
    );
    if (
      !horizons.includes(horizonMinutes)
      || seenHeads.has(horizonMinutes)
      || !['trained', 'rejected'].includes(head.status)
      || typeof head.version !== 'string'
      || !head.version
      || head.runId !== `${value.bundleId}-${horizonMinutes}m`
      || typeof head.artifactPath !== 'string'
      || !head.artifactPath
      || !sha256Pattern.test(head.artifactSha256)
      || !dataset
      || head.datasetFingerprint !== dataset.fingerprint
    ) return null;
    seenHeads.add(horizonMinutes);
  }
  if (
    value.lifecycle === 'complete'
    && (
      value.heads.length !== horizons.length
      || !Number.isFinite(Date.parse(value.completedAt ?? ''))
    )
  ) return null;
  if (value.lifecycle === 'active' && value.heads.length === horizons.length) {
    return null;
  }
  return value;
}

async function readCheckpoint(trainingSymbol: string): Promise<NeuralTrainingCheckpoint | null> {
  try {
    return JSON.parse(
      await readFile(checkpointPath(trainingSymbol), 'utf8')
    ) as NeuralTrainingCheckpoint;
  } catch {
    return null;
  }
}

async function writeCheckpoint(
  checkpoint: NeuralTrainingCheckpoint
): Promise<void> {
  const target = checkpointPath(checkpoint.trainingSymbol);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify(checkpoint, null, 2), 'utf8');
  await rename(temporary, target);
}

async function fileSha256(path: string): Promise<string> {
  return new Promise((resolveHash, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(path);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolveHash(hash.digest('hex')));
  });
}

const classDistribution = (
  labels: ReadonlyArray<{ label: -1 | 0 | 1 }>
): { sell: number; flat: number; buy: number } => labels.reduce(
  (counts, row) => {
    if (row.label > 0) counts.buy += 1;
    else if (row.label < 0) counts.sell += 1;
    else counts.flat += 1;
    return counts;
  },
  { sell: 0, flat: 0, buy: 0 }
);

const equalDistribution = (
  left: { sell: number; flat: number; buy: number },
  right: { sell: number; flat: number; buy: number }
): boolean => left.sell === right.sell
  && left.flat === right.flat
  && left.buy === right.buy;

async function validateStagedDataset(
  descriptor: NeuralStagedDatasetDescriptor,
  configFingerprint: string,
  bundleId: string
): Promise<void> {
  const expectedRelative = expectedSpoolRelativePath(
    bundleId,
    descriptor.trainingSymbol,
    descriptor.horizonMinutes
  );
  if (
    descriptor.runId !== `${bundleId}-${descriptor.horizonMinutes}m`
    || descriptor.spoolRelativePath !== expectedRelative
  ) {
    throw new Error('UNIFIED_NEURAL_SPOOL_DESCRIPTOR_PATH_INVALID');
  }
  const spoolPath = resolveSpoolRelativePath(descriptor.spoolRelativePath);
  const actualSha256 = await fileSha256(spoolPath).catch((error: unknown) => {
    throw new Error(
      `UNIFIED_NEURAL_SPOOL_UNREADABLE:${
        error instanceof Error ? error.message : 'UNKNOWN'
      }`
    );
  });
  if (actualSha256 !== descriptor.spoolSha256) {
    throw new Error('UNIFIED_NEURAL_SPOOL_SHA256_MISMATCH');
  }
  const dataset = await readStagedUnifiedTrainingDataset(spoolPath);
  const lineage = unifiedTrainingDatasetLineage(
    dataset,
    descriptor.horizonMinutes,
    descriptor.trainingSymbol
  );
  const fingerprint = unifiedDatasetFingerprint(lineage, configFingerprint);
  if (
    dataset.rows.length !== descriptor.samples
    || fingerprint !== descriptor.fingerprint
    || !equalDistribution(
      classDistribution(dataset.rows),
      descriptor.classDistribution
    )
  ) {
    throw new Error('UNIFIED_NEURAL_STAGED_DATASET_FINGERPRINT_MISMATCH');
  }
}

export async function validateNeuralCheckpointSpools(
  checkpoint: NeuralTrainingCheckpoint
): Promise<void> {
  const completed = new Set(
    checkpoint.heads.map((head) => head.horizonMinutes)
  );
  for (const dataset of checkpoint.datasets) {
    if (completed.has(dataset.horizonMinutes)) continue;
    await validateStagedDataset(
      dataset,
      checkpoint.configFingerprint,
      checkpoint.bundleId
    );
  }
  for (const head of checkpoint.heads) {
    await validateRecordedArtifact(
      head.artifactPath,
      head.version,
      head.artifactSha256
    );
  }
}

async function removeAttemptDirectory(bundleId: string): Promise<void> {
  if (!bundleIdPattern.test(bundleId)) return;
  const directory = resolve(spoolRoot(), bundleId);
  if (!pathWithin(spoolRoot(), directory) || normalizedPathEquals(directory, spoolRoot())) {
    return;
  }
  await rm(directory, { recursive: true, force: true }).catch(() => undefined);
}

async function removeTerminalSpools(
  checkpoint: NeuralTrainingCheckpoint
): Promise<void> {
  const completed = new Set(
    checkpoint.heads.map((head) => head.horizonMinutes)
  );
  for (const dataset of checkpoint.datasets) {
    if (!completed.has(dataset.horizonMinutes)) continue;
    const spoolPath = resolveSpoolRelativePath(dataset.spoolRelativePath);
    await rm(spoolPath, { force: true }).catch(() => undefined);
  }
}

async function abandonCheckpoint(
  checkpoint: NeuralTrainingCheckpoint,
  reason: string
): Promise<void> {
  const now = new Date().toISOString();
  await writeCheckpoint({
    ...checkpoint,
    lifecycle: 'abandoned',
    updatedAt: now,
    abandonedAt: now,
    abandonReason: reason.slice(0, 500)
  });
  await removeAttemptDirectory(checkpoint.bundleId);
}

function trainingMetadata(training: TrainingResponse): Record<string, unknown> {
  return training.metadata && typeof training.metadata === 'object'
    && !Array.isArray(training.metadata)
    ? training.metadata
    : {};
}

const metadataRecord = (
  value: unknown
): Record<string, unknown> => value && typeof value === 'object'
  && !Array.isArray(value)
  ? value as Record<string, unknown>
  : {};

async function validateTrainingArtifact(
  training: TrainingResponse,
  modelVersion: string
): Promise<{ artifactPath: string; artifactSha256: string }> {
  if (typeof training.artifact_path !== 'string' || !training.artifact_path) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_PATH_MISSING');
  }
  const root = neuralArtifactRoot();
  const candidate = resolve(training.artifact_path);
  const expected = resolve(root, `${modelVersion}.joblib`);
  if (!pathWithin(root, candidate) || !normalizedPathEquals(candidate, expected)) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_PATH_INVALID');
  }
  const metadata = trainingMetadata(training);
  const declaredHash = metadata.artifact_hash_sha256;
  if (typeof declaredHash !== 'string' || !sha256Pattern.test(declaredHash)) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_HASH_MISSING');
  }
  await validateRecordedArtifact(candidate, modelVersion, declaredHash);
  return { artifactPath: candidate, artifactSha256: declaredHash };
}

async function validateRecordedArtifact(
  rawArtifactPath: string,
  modelVersion: string,
  declaredHash: string
): Promise<void> {
  const root = neuralArtifactRoot();
  const candidate = resolve(rawArtifactPath);
  const expected = resolve(root, `${modelVersion}.joblib`);
  if (
    !sha256Pattern.test(declaredHash)
    || !pathWithin(root, candidate)
    || !normalizedPathEquals(candidate, expected)
  ) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_PATH_INVALID');
  }
  const checksumPath = `${candidate}.sha256`;
  const checksumText = await readFile(checksumPath, 'ascii').catch(() => '');
  const checksumHash = checksumText.trim().split(/\s+/)[0] ?? '';
  if (checksumHash !== declaredHash) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_CHECKSUM_MISMATCH');
  }
  const actualHash = await fileSha256(candidate).catch(() => '');
  if (actualHash !== declaredHash) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ARTIFACT_SHA256_MISMATCH');
  }
}

export async function validateTabmTrainingResponse(
  training: TrainingResponse,
  descriptor: NeuralStagedDatasetDescriptor,
  bundleId: string
): Promise<NeuralTerminalHead> {
  const status = training.status;
  if (status !== 'trained' && status !== 'rejected') {
    throw new Error('UNIFIED_NEURAL_TRAINING_STATUS_INVALID');
  }
  if (training.run_id !== descriptor.runId) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_RUN_ID_MISMATCH');
  }
  if (training.algorithm !== 'tabm') {
    throw new Error('UNIFIED_NEURAL_RESPONSE_ALGORITHM_MISMATCH');
  }
  const modelVersion = training.model_version;
  if (
    typeof modelVersion !== 'string'
    || !/^[A-Za-z0-9][A-Za-z0-9._-]{7,199}$/.test(modelVersion)
  ) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_MODEL_VERSION_INVALID');
  }
  const metadata = trainingMetadata(training);
  const labelContract = metadataRecord(metadata.label_contract);
  const lineage = descriptor.lineage;
  const featureFingerprint = createHash('sha256')
    .update(lineage.featureNames.join('\x1f'))
    .digest('hex');
  if (
    descriptor.lineage.trainingSymbol !== descriptor.trainingSymbol
    || metadata.bundle_id !== bundleId
    || metadata.training_symbol !== descriptor.trainingSymbol
    || metadata.state_version !== UNIFIED_STATE_VERSION
    || metadata.dataset_version !== lineage.datasetVersion
    || metadata.dataset_manifest_id !== lineage.manifestId
    || metadata.feature_set_version !== lineage.featureSetVersion
    || metadata.cost_model_version !== lineage.costModelVersion
    || metadata.code_commit !== (process.env.CODE_COMMIT ?? 'unknown')
    || metadata.sample_count !== descriptor.samples
    || metadata.feature_fingerprint !== featureFingerprint
    || metadata.has_per_sample_weights !== true
    || metadata.has_evaluation_sample_weights !== true
    || labelContract.version !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION
    || labelContract.fillPolicy !== 'next_m1_open_after_decision_v1'
    || labelContract.costModel !== lineage.costModelVersion
    || labelContract.horizonMinutes !== descriptor.horizonMinutes
    || labelContract.sampleWeightContract !== NEURAL_SAMPLE_WEIGHT_CONTRACT
    || labelContract.evaluationSampleWeightContract
      !== 'average_inverse_label_concurrency_per_symbol_v1'
  ) {
    throw new Error('UNIFIED_NEURAL_RESPONSE_LINEAGE_MISMATCH');
  }
  const artifact = await validateTrainingArtifact(training, modelVersion);
  const qualityGateReasons = qualityGateReasonsFromMetadata(training.metadata);
  return {
    trainingSymbol: descriptor.trainingSymbol,
    horizonMinutes: descriptor.horizonMinutes,
    status,
    samples: descriptor.samples,
    version: modelVersion,
    metrics: training.metrics,
    detail: status === 'trained'
      ? 'TABM_HEAD_PASSED_GATES_RESEARCH_SHADOW_ONLY'
      : 'TABM_HEAD_REJECTED_BY_QUALITY_GATE',
    ...(qualityGateReasons.length > 0 ? { qualityGateReasons } : {}),
    runId: descriptor.runId,
    artifactPath: artifact.artifactPath,
    artifactSha256: artifact.artifactSha256,
    datasetFingerprint: descriptor.fingerprint
  };
}

async function createNeuralAttempt(
  trainingSymbol: string,
  configFingerprint: string,
  limit: number,
  onProgress?: (progress: UnifiedNeuralTrainingProgress) => void
): Promise<NeuralTrainingCheckpoint> {
  const symbol = trainingSymbol.trim().toUpperCase();
  const bundleId = `unified-neural-tabm-${symbol.toLowerCase()}-${new Date()
    .toISOString()
    .replace(/[-:.TZ]/g, '')}-${randomUUID().slice(0, 8)}`;
  const directory = resolve(spoolRoot(), bundleId);
  await mkdir(directory, { recursive: true });
  const datasets: NeuralStagedDatasetDescriptor[] = [];
  try {
    for (const horizonMinutes of horizons) {
      onProgress?.({
        trainingSymbol: symbol,
        phase: 'loading_dataset',
        horizonMinutes,
        completedHeads: 0,
        totalHeads: horizons.length,
        progress: 0
      });
      const dataset = await fetchUnifiedMarketDataset(horizonMinutes, limit, symbol);
      const staged = await stageUnifiedTrainingDataset(
        dataset,
        symbol,
        horizonMinutes,
        configFingerprint,
        directory
      );
      datasets.push({
        trainingSymbol: symbol,
        horizonMinutes,
        runId: `${bundleId}-${horizonMinutes}m`,
        spoolRelativePath: expectedSpoolRelativePath(bundleId, symbol, horizonMinutes),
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
      trainingSymbol: symbol,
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
    // This durable manifest is the idempotency boundary. It must exist before
    // the first HTTP POST so a lost socket/process always reuses the same run.
    await writeCheckpoint(checkpoint);
    return checkpoint;
  } catch (error) {
    await removeAttemptDirectory(bundleId);
    throw error;
  }
}

const safeDetail = (value: unknown): string =>
  typeof value === 'string'
    ? value
    : value === undefined
      ? 'UNKNOWN'
      : JSON.stringify(value);

export function neuralDatasetStagingDisposition(error: unknown): {
  deferred: boolean;
  detail: string;
} {
  if (!isUnifiedDatasetTransportFailure(error)) {
    return {
      deferred: false,
      detail: error instanceof Error
        ? error.message
        : 'UNIFIED_NEURAL_DATASET_STAGING_FAILED'
    };
  }
  return {
    deferred: true,
    detail: `UNIFIED_NEURAL_DATASET_BUILD_DEFERRED:${
      isUnifiedDatasetBuildTimeout(error) ? 'TIMEOUT' : 'TRANSPORT'
    }`
  };
}

/**
 * Train the official TabM neural model as a coordinated research challenger.
 *
 * It deliberately reuses the exact same point-in-time state, labels, folds and
 * cost model as the GBDT lane.  The bundle is registered under a distinct ID
 * and remains candidate-shadow even when all statistical quality gates pass.
 */
async function runUnifiedNeuralChallengerTrainingForSymbol(
  trainingSymbol: string,
  force = false,
  onProgress?: (progress: UnifiedNeuralTrainingProgress) => void
): Promise<UnifiedNeuralTrainingResult> {
  const base: Pick<
    UnifiedNeuralTrainingResult,
    'component' | 'algorithm' | 'architecture' | 'stage' | 'executionAllowed'
  > = {
    component: 'unified_neural_challenger_bundle',
    algorithm: 'tabm',
    architecture: 'neural_tabm_v1',
    stage: 'research_shadow',
    executionAllowed: false
  };
  const symbol = trainingSymbol.trim().toUpperCase();
  const interval = Math.max(
    3_600,
    Number.parseInt(
      process.env.UNIFIED_NEURAL_CHALLENGER_INTERVAL_SECONDS ?? '21600',
      10
    ) || 21_600
  ) * 1_000;
  const retryInterval = Math.max(
    900,
    Number.parseInt(
      process.env.UNIFIED_NEURAL_CHALLENGER_RETRY_SECONDS ?? '1800',
      10
    ) || 1_800
  ) * 1_000;
  if (!force && Date.now() < (nextRunAtBySymbol.get(symbol) ?? 0)) {
    return {
      ...base,
      status: 'skipped',
      detail: 'UNIFIED_NEURAL_CHALLENGER_INTERVAL_NOT_REACHED',
      horizons: neuralSkippedSymbolHeads(
        symbol,
        'UNIFIED_NEURAL_CHALLENGER_INTERVAL_NOT_REACHED'
      )
    };
  }
  const configFingerprint = neuralTrainingConfigFingerprint();
  const minimum = Math.max(
    500,
    Number.parseInt(
      process.env.UNIFIED_MARKET_MIN_TRAINING_SAMPLES ?? '2000',
      10
    ) || 2_000
  );
  const limit = Math.max(
    minimum,
    Math.min(
      100_000,
      Number.parseInt(
        process.env.UNIFIED_NEURAL_CHALLENGER_DATASET_LIMIT
          ?? process.env.UNIFIED_MARKET_DATASET_LIMIT
          ?? '30000',
        10
      ) || 30_000
    )
  );
  const timeoutMs = Math.max(
    900,
    Math.min(
      14_400,
      Number.parseInt(
        process.env.UNIFIED_NEURAL_CHALLENGER_TIMEOUT_SECONDS ?? '7200',
        10
      ) || 7_200
    )
  ) * 1_000;
  let completed = false;

  try {
    const rawCheckpoint = await readCheckpoint(symbol);
    let checkpoint = !force
      ? resumableNeuralCheckpoint(rawCheckpoint, configFingerprint, symbol)
      : null;
    if (checkpoint) {
      try {
        // Complete manifests still have to prove that every recorded artifact
        // is present and unchanged before their interval can suppress a fit.
        await validateNeuralCheckpointSpools(checkpoint);
        await removeTerminalSpools(checkpoint);
      } catch (error) {
        await abandonCheckpoint(
          checkpoint,
          error instanceof Error
            ? error.message
            : 'UNIFIED_NEURAL_CHECKPOINT_VALIDATION_FAILED'
        );
        checkpoint = null;
      }
    }
    const storedCompletedAt = checkpoint?.lifecycle === 'complete'
      ? new Date(checkpoint.completedAt ?? '').getTime()
      : Number.NaN;
    if (
      !force
      && Number.isFinite(storedCompletedAt)
      && storedCompletedAt + interval > Date.now()
    ) {
      await removeAttemptDirectory(checkpoint!.bundleId);
      nextRunAtBySymbol.set(symbol, storedCompletedAt + interval);
      completed = true;
      return {
        ...base,
        status: 'skipped',
        detail: 'UNIFIED_NEURAL_CHALLENGER_INTERVAL_NOT_REACHED',
        horizons: neuralSkippedSymbolHeads(
          symbol,
          'UNIFIED_NEURAL_CHALLENGER_INTERVAL_NOT_REACHED'
        ),
        bundleId: checkpoint?.bundleId
      };
    }

    if (checkpoint?.lifecycle === 'complete') {
      await removeAttemptDirectory(checkpoint.bundleId);
      checkpoint = null;
    }
    if (!checkpoint && rawCheckpoint?.bundleId) {
      // Atomically mark invalid/config-changed/forced attempts abandoned
      // before deleting any workspace-local spool directory.
      await abandonCheckpoint(
        rawCheckpoint,
        force
          ? 'UNIFIED_NEURAL_ATTEMPT_SUPERSEDED_BY_FORCE'
          : 'UNIFIED_NEURAL_CHECKPOINT_NOT_RESUMABLE'
      );
    }
    if (!checkpoint) {
      try {
        checkpoint = await createNeuralAttempt(
          symbol,
          configFingerprint,
          limit,
          onProgress
        );
      } catch (error) {
        const disposition = neuralDatasetStagingDisposition(error);
        const output: UnifiedNeuralTrainingResult = {
          ...base,
          status: disposition.deferred ? 'skipped' : 'failed',
          detail: disposition.deferred
            ? 'TABM_BUNDLE_TRAINING_DEFERRED'
            : 'TABM_BUNDLE_TRAINING_FAILED',
          horizons: horizons.map((horizonMinutes) => ({
            trainingSymbol: symbol,
            horizonMinutes,
            status: disposition.deferred ? 'skipped' : 'failed',
            detail: disposition.detail
          }))
        };
        nextRunAtBySymbol.set(symbol, Date.now() + retryInterval);
        completed = true;
        return output;
      }
    }

    const bundleId = checkpoint.bundleId;
    const results: UnifiedNeuralTrainingResult['horizons'] = checkpoint.heads
      .map((head) => ({ ...head }));
    const insufficient = checkpoint.datasets.filter(
      (dataset) => dataset.samples < minimum
    );
    if (insufficient.length > 0 && checkpoint.heads.length === 0) {
      const insufficientHorizons = new Set(
        insufficient.map((dataset) => dataset.horizonMinutes)
      );
      const skipped = checkpoint.datasets.map((dataset) => ({
        trainingSymbol: symbol,
        horizonMinutes: dataset.horizonMinutes,
        status: 'skipped',
        samples: dataset.samples,
        detail: insufficientHorizons.has(dataset.horizonMinutes)
          ? 'INSUFFICIENT_UNIFIED_SAMPLES'
          : 'BUNDLE_PREFLIGHT_ABORTED_FOR_INSUFFICIENT_HEAD'
      }));
      await abandonCheckpoint(
        checkpoint,
        'INSUFFICIENT_UNIFIED_SAMPLES'
      );
      nextRunAtBySymbol.set(symbol, Date.now() + interval);
      completed = true;
      return {
        ...base,
        status: 'skipped',
        detail: 'TABM_BUNDLE_TRAINING_SKIPPED',
        horizons: skipped,
        bundleId
      };
    }

    let deferredEncountered = false;
    let attemptAbandoned = false;
    for (const descriptor of checkpoint.datasets) {
      const horizonMinutes = descriptor.horizonMinutes;
      if (checkpoint.heads.some(
        (head) => head.horizonMinutes === horizonMinutes
      )) continue;
      try {
        onProgress?.({
          trainingSymbol: symbol,
          phase: 'training_head',
          horizonMinutes,
          completedHeads: checkpoint.heads.length,
          totalHeads: horizons.length,
          progress: Math.round(
            (checkpoint.heads.length / horizons.length) * 100
          ),
          samples: descriptor.samples,
          version: descriptor.runId
        });
        const spoolPath = resolveSpoolRelativePath(
          descriptor.spoolRelativePath
        );
        const dataset = await readStagedUnifiedTrainingDataset(spoolPath);
        const modelType = `unified_market_${horizonMinutes}m`;
        const trainingPayload = {
          run_id: descriptor.runId,
          bundle_id: bundleId,
          training_symbol: symbol,
          model_type: modelType,
          algorithm: 'tabm',
          features: dataset.rows.map((row) => row.features),
          labels: dataset.rows.map((row) => row.label),
          timestamps: dataset.rows.map((row) => row.timestamp),
          symbols: dataset.rows.map((row) => row.symbol),
          returns: dataset.rows.map((row) => row.returnValue),
          returns_long: dataset.rows.map((row) => row.longReturn),
          returns_short: dataset.rows.map((row) => row.shortReturn),
          transaction_costs: dataset.rows.map((row) => row.transactionCost),
          sample_weights: unifiedFastProfitSampleWeights(
            dataset.rows,
            horizonMinutes
          ),
          evaluation_sample_weights: unifiedAverageUniquenessWeights(
            dataset.rows,
            horizonMinutes
          ),
          feature_names: dataset.featureNames,
          state_version: UNIFIED_STATE_VERSION,
          dataset_version: dataset.datasetVersion,
          dataset_manifest_id: dataset.manifestId,
          feature_set_version: dataset.featureSetVersion,
          cost_model_version: dataset.costModelVersion,
          code_commit: process.env.CODE_COMMIT ?? 'unknown',
          label_contract: {
            ...(
              dataset.metadata.executionPlan
              && typeof dataset.metadata.executionPlan === 'object'
                ? dataset.metadata.executionPlan as Record<string, unknown>
                : {}
            ),
            version: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
            fillPolicy: 'next_m1_open_after_decision_v1',
            costModel: dataset.costModelVersion,
            horizonMinutes,
            sampleWeightContract: NEURAL_SAMPLE_WEIGHT_CONTRACT,
            instrumentIdentityContract: {
              version: UNIFIED_STATE_VERSION,
              trainingSymbol: symbol,
              exactRowMatchRequired: true
            },
            evaluationSampleWeightContract:
              'average_inverse_label_concurrency_per_symbol_v1'
          },
          purge_bars: horizonMinutes,
          embargo_bars: horizonMinutes,
          purge_gap_samples: horizonMinutes * 2,
          transaction_cost_bps: 0
        };
        const response = await postTabmTraining(
          trainingPayload,
          timeoutMs
        );
        const training = response.body;
        if (response.statusCode < 200 || response.statusCode >= 300) {
          throw new Error(
            `UNIFIED_NEURAL_TRAINING_HTTP_${response.statusCode}:${
              safeDetail(training?.detail)
            }`
          );
        }
        const terminal = await validateTabmTrainingResponse(
          training,
          descriptor,
          bundleId
        );
        checkpoint.heads.push(terminal);
        const now = new Date().toISOString();
        const allTerminal: boolean = checkpoint.heads.length === horizons.length;
        checkpoint = {
          ...checkpoint,
          heads: [...checkpoint.heads],
          lifecycle: allTerminal ? 'complete' : 'active',
          updatedAt: now,
          ...(allTerminal ? { completedAt: now } : {})
        };
        await writeCheckpoint(checkpoint);
        results.push({ ...terminal });
        await rm(spoolPath, { force: true }).catch(() => undefined);
        onProgress?.({
          trainingSymbol: symbol,
          phase: 'head_completed',
          horizonMinutes,
          completedHeads: checkpoint.heads.length,
          totalHeads: horizons.length,
          progress: Math.round(
            (checkpoint.heads.length / horizons.length) * 100
          ),
          status: terminal.status,
          samples: descriptor.samples,
          version: terminal.version
        });
      } catch (error) {
        const deferred = isTrainingDeferredError(error);
        const responseContractFailure = error instanceof Error
          && (
            error.message.startsWith('UNIFIED_NEURAL_RESPONSE_')
            || error.message === 'UNIFIED_NEURAL_TRAINING_STATUS_INVALID'
          );
        results.push({
          trainingSymbol: symbol,
          horizonMinutes,
          status: deferred ? 'skipped' : 'failed',
          samples: descriptor.samples,
          detail: deferred
            ? trainingDeferredDetail(error)
            : error instanceof Error
              ? error.message
              : 'UNIFIED_NEURAL_HEAD_TRAINING_ERROR'
        });
        onProgress?.({
          trainingSymbol: symbol,
          phase: 'head_completed',
          horizonMinutes,
          completedHeads: results.length,
          totalHeads: horizons.length,
          progress: Math.round((results.length / horizons.length) * 100),
          status: deferred ? 'skipped' : 'failed'
        });
        if (deferred) {
          deferredEncountered = true;
          for (const pendingHorizon of horizons) {
            if (results.some(
              (item) => item.horizonMinutes === pendingHorizon
            )) continue;
            results.push({
              trainingSymbol: symbol,
              horizonMinutes: pendingHorizon,
              status: 'skipped',
              detail: trainingDeferredDetail(error)
            });
          }
          break;
        }
        if (responseContractFailure) {
          attemptAbandoned = true;
          await abandonCheckpoint(
            checkpoint,
            error instanceof Error
              ? error.message
              : 'UNIFIED_NEURAL_RESPONSE_CONTRACT_INVALID'
          );
          for (const pendingHorizon of horizons) {
            if (results.some(
              (item) => item.horizonMinutes === pendingHorizon
            )) continue;
            results.push({
              trainingSymbol: symbol,
              horizonMinutes: pendingHorizon,
              status: 'skipped',
              detail: 'UNIFIED_NEURAL_ATTEMPT_ABANDONED'
            });
          }
          break;
        }
      }
    }

    const trained = results.filter((item) => item.status === 'trained');
    const status = aggregateTrainingHeadStatus(results, horizons.length);
    const deferred = deferredEncountered;
    const output: UnifiedNeuralTrainingResult = {
      ...base,
      status,
      detail: deferred
        ? 'TABM_BUNDLE_TRAINING_DEFERRED'
        : status === 'trained'
          ? 'TABM_BUNDLE_EVALUATED_RESEARCH_SHADOW_ONLY'
          : status === 'rejected'
            ? 'TABM_BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS'
            : status === 'skipped'
              ? 'TABM_BUNDLE_TRAINING_SKIPPED'
              : 'TABM_BUNDLE_TRAINING_FAILED',
      horizons: results,
      bundleId,
      bundleVersion: trained
        .map((item) => item.version ?? '')
        .filter(Boolean)
        .join('|') || undefined
    };
    if (checkpoint.lifecycle === 'complete' && !attemptAbandoned) {
      await removeAttemptDirectory(checkpoint.bundleId);
    }
    nextRunAtBySymbol.set(symbol, Date.now()
      + (
        output.status === 'failed' || deferred || attemptAbandoned
          ? retryInterval
          : interval
      ));
    completed = true;
    return output;
  } finally {
    if (!completed) nextRunAtBySymbol.set(symbol, Date.now() + retryInterval);
  }
}

/** Train one completely isolated TabM bundle for every configured symbol. */
export async function runUnifiedNeuralChallengerTraining(
  force = false,
  onProgress?: (progress: UnifiedNeuralTrainingProgress) => void
): Promise<UnifiedNeuralTrainingResult> {
  const base = {
    component: 'unified_neural_challenger_bundle' as const,
    algorithm: 'tabm' as const,
    architecture: 'neural_tabm_v1' as const,
    stage: 'research_shadow' as const,
    executionAllowed: false as const
  };
  if (!truthy('UNIFIED_NEURAL_CHALLENGER_ENABLED', false)) return { ...base, status: 'skipped', detail: 'UNIFIED_NEURAL_CHALLENGER_DISABLED', horizons: [] };
  if (!force && !truthy('UNIFIED_NEURAL_CHALLENGER_AUTO_RUN', false)) return { ...base, status: 'skipped', detail: 'UNIFIED_NEURAL_CHALLENGER_AUTO_RUN_DISABLED', horizons: [] };
  if (running) return { ...base, status: 'skipped', detail: 'UNIFIED_NEURAL_CHALLENGER_ALREADY_RUNNING', horizons: [] };
  const targetSymbols = unifiedTrainingSymbols();
  if (targetSymbols.length === 0) return { ...base, status: 'failed', detail: 'UNIFIED_NEURAL_TRAINING_SYMBOLS_EMPTY', horizons: [] };
  running = true;
  try {
    const symbolResults: UnifiedNeuralTrainingResult[] = [];
    for (const symbol of targetSymbols) {
      symbolResults.push(await runUnifiedNeuralChallengerTrainingForSymbol(symbol, force, onProgress));
    }
    const allHeads = symbolResults.flatMap((result) => result.horizons);
    // Intentional symbol-local interval skips are not missing heads and must
    // not turn a healthy batch into a false failure. Preserve actual failure
    // and quality rejection, otherwise report whether any symbol trained.
    const status = symbolResults.some((result) => result.status === 'failed')
      ? 'failed'
      : symbolResults.some((result) => result.status === 'rejected')
        ? 'rejected'
        : symbolResults.some((result) => result.status === 'trained')
          ? 'trained'
          : 'skipped';
    return {
      ...base,
      status,
      detail: status === 'trained' ? 'TABM_PER_SYMBOL_BUNDLES_EVALUATED_RESEARCH_SHADOW_ONLY' : status === 'rejected' ? 'TABM_PER_SYMBOL_BUNDLES_NOT_PROMOTED' : status === 'skipped' ? 'TABM_PER_SYMBOL_TRAINING_SKIPPED' : 'TABM_PER_SYMBOL_TRAINING_FAILED',
      horizons: allHeads,
      bundleIds: Object.fromEntries(symbolResults.flatMap((result, index) => result.bundleId ? [[targetSymbols[index]!, result.bundleId]] : [])),
      bundleVersion: symbolResults.map((result) => result.bundleVersion ?? '').filter(Boolean).join('|') || undefined
    };
  } finally {
    running = false;
  }
}

/**
 * Advance exactly one symbol-local TabM bundle per serialized queue turn.
 *
 * The manual entry point above intentionally retains an all-symbol run. The
 * automatic scheduler uses this bounded slice so a five-symbol TabM batch
 * cannot monopolise the shared heavy lane. A durable active attempt is
 * resumed first once its retry deadline is due; otherwise symbols rotate.
 */
export async function runUnifiedNeuralChallengerTrainingSlice(
  force = false,
  onProgress?: (progress: UnifiedNeuralTrainingProgress) => void
): Promise<UnifiedNeuralTrainingResult> {
  const base = {
    component: 'unified_neural_challenger_bundle' as const,
    algorithm: 'tabm' as const,
    architecture: 'neural_tabm_v1' as const,
    stage: 'research_shadow' as const,
    executionAllowed: false as const
  };
  if (!truthy('UNIFIED_NEURAL_CHALLENGER_ENABLED', false)) {
    return {
      ...base,
      status: 'skipped',
      detail: 'UNIFIED_NEURAL_CHALLENGER_DISABLED',
      horizons: []
    };
  }
  if (!force && !truthy('UNIFIED_NEURAL_CHALLENGER_AUTO_RUN', false)) {
    return {
      ...base,
      status: 'skipped',
      detail: 'UNIFIED_NEURAL_CHALLENGER_AUTO_RUN_DISABLED',
      horizons: []
    };
  }
  if (running) {
    return {
      ...base,
      status: 'skipped',
      detail: 'UNIFIED_NEURAL_CHALLENGER_ALREADY_RUNNING',
      horizons: []
    };
  }
  const targetSymbols = unifiedTrainingSymbols();
  if (targetSymbols.length === 0) {
    return {
      ...base,
      status: 'failed',
      detail: 'UNIFIED_NEURAL_TRAINING_SYMBOLS_EMPTY',
      horizons: []
    };
  }

  const configFingerprint = neuralTrainingConfigFingerprint();
  const now = Date.now();
  const active: string[] = [];
  if (!force) {
    for (const symbol of targetSymbols) {
      if (now < (nextRunAtBySymbol.get(symbol) ?? 0)) continue;
      const checkpoint = await readCheckpoint(symbol);
      if (resumableNeuralCheckpoint(
        checkpoint,
        configFingerprint,
        symbol
      )?.lifecycle === 'active') active.push(symbol);
    }
  }
  const selected = selectNeuralTrainingSliceSymbol(
    targetSymbols,
    active,
    neuralSliceSymbolCursor
  );
  const symbol = selected.symbol;
  neuralSliceSymbolCursor = selected.nextCursor;

  running = true;
  try {
    const result = await runUnifiedNeuralChallengerTrainingForSymbol(
      symbol,
      force,
      onProgress
    );
    return {
      ...result,
      bundleIds: result.bundleId ? { [symbol]: result.bundleId } : undefined
    };
  } finally {
    running = false;
  }
}
