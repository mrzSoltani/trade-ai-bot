import { randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { unifiedTrainingSymbols } from './unified-market-training';
import {
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingDeferredDetail
} from './training-http';

type ExitDatasetRow = {
  observationId: string;
  positionId: string;
  symbol: string;
  timestamp: string;
  stateTimestamp: string;
  barIndex: number;
  features: number[];
  label: -1 | 1;
  returnValue: number;
  transactionCost: number;
};

type ExitDataset = {
  ready?: boolean;
  rows?: unknown[];
  featureNames?: unknown;
  datasetVersion?: unknown;
  stateVersion?: unknown;
  labelContractVersion?: unknown;
  costModelVersion?: unknown;
  distinctPositions?: unknown;
  labelCounts?: unknown;
  reasons?: unknown;
  trainingSymbol?: unknown;
  trainingScopeContractVersion?: unknown;
};

type TrainingResponse = {
  run_id?: string;
  model_version?: string;
  status?: 'trained' | 'rejected';
  algorithm?: string;
  metrics?: Record<string, number>;
  trainingSymbol?: string;
  metadata?: Record<string, unknown>;
  detail?: unknown;
};

export type ExitPolicyTrainingResult = {
  status: 'trained' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  samples: number;
  distinctPositions: number;
  datasetVersion?: string;
  modelVersion?: string;
  metrics?: Record<string, number>;
  trainingSymbol?: string;
  researchOnly: true;
  executionAllowed: false;
};

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const trainingBase = (): string =>
  (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const secret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const finite = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : Number.NaN;
const enabled = (name: string, fallback = false): boolean =>
  (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const boundedInteger = (
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(process.env[name] ?? String(fallback), 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

let running = false;
let nextRunAt = 0;
const lastDatasetVersion = new Map<string, string>();

type ExitPolicySymbolCheckpoint = {
  schemaVersion: 1;
  lastAttemptedSymbol: string;
  updatedAt: string;
};

const exitPolicySymbolCheckpointPath = (): string => resolve(
  __dirname,
  '../../../storage/training-checkpoints/exit-policy-symbol.json'
);

export function selectExitPolicyTrainingSymbol(
  symbols: readonly string[],
  lastAttemptedSymbol?: string | null
): string {
  const normalized = [...new Set(symbols
    .map((value) => value.trim().toUpperCase())
    .filter(Boolean))];
  if (!normalized.length) throw new Error('EXIT_POLICY_TRAINING_SYMBOLS_EMPTY');
  const index = lastAttemptedSymbol
    ? normalized.indexOf(lastAttemptedSymbol.trim().toUpperCase())
    : -1;
  return normalized[(index + 1) % normalized.length]!;
}

async function readExitPolicySymbolCheckpoint(): Promise<ExitPolicySymbolCheckpoint | null> {
  try {
    const value = JSON.parse(
      await readFile(exitPolicySymbolCheckpointPath(), 'utf8')
    ) as Partial<ExitPolicySymbolCheckpoint>;
    if (value.schemaVersion !== 1
      || typeof value.lastAttemptedSymbol !== 'string'
      || !value.lastAttemptedSymbol.trim()) return null;
    return {
      schemaVersion: 1,
      lastAttemptedSymbol: value.lastAttemptedSymbol.trim().toUpperCase(),
      updatedAt: typeof value.updatedAt === 'string' ? value.updatedAt : ''
    };
  } catch {
    return null;
  }
}

async function writeExitPolicySymbolCheckpoint(trainingSymbol: string): Promise<void> {
  const target = exitPolicySymbolCheckpointPath();
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify({
    schemaVersion: 1,
    lastAttemptedSymbol: trainingSymbol,
    updatedAt: new Date().toISOString()
  } satisfies ExitPolicySymbolCheckpoint, null, 2), 'utf8');
  await rename(temporary, target);
}

export async function fetchExitPolicyDataset(
  limit = 50_000,
  trainingSymbol: string
): Promise<{
  ready: boolean;
  rows: ExitDatasetRow[];
  featureNames: string[];
  datasetVersion: string;
  stateVersion: string;
  labelContractVersion: string;
  costModelVersion: string;
  distinctPositions: number;
  reasons: string[];
  trainingSymbol: string;
}> {
  const normalizedTrainingSymbol = trainingSymbol.trim().toUpperCase();
  if (!normalizedTrainingSymbol) throw new Error('EXIT_POLICY_TRAINING_SYMBOL_REQUIRED');
  const query = new URLSearchParams({
    limit: String(Math.max(1_000, Math.min(100_000, limit))),
    symbol: normalizedTrainingSymbol
  });
  const response = await fetch(
    `${apiBase()}/v1/paper/exit-learning/dataset?${query.toString()}`,
    {
      headers: { 'x-internal-secret': secret() },
      signal: AbortSignal.timeout(120_000)
    }
  );
  const envelope = await response.json().catch(() => null) as {
    success?: boolean;
    data?: ExitDataset;
    error?: string;
  } | null;
  if (!response.ok || envelope?.success !== true || !envelope.data) {
    throw new Error(envelope?.error ?? `EXIT_DATASET_HTTP_${response.status}`);
  }
  const featureNames = Array.isArray(envelope.data.featureNames)
    ? envelope.data.featureNames.filter((value): value is string => typeof value === 'string')
    : [];
  const rows = (envelope.data.rows ?? []).flatMap((raw): ExitDatasetRow[] => {
    if (!raw || typeof raw !== 'object') return [];
    const row = raw as Record<string, unknown>;
    const features = Array.isArray(row.features) ? row.features.map(finite) : [];
    const label = finite(row.label);
    const returnValue = finite(row.returnValue);
    const transactionCost = finite(row.transactionCost);
    if (
      typeof row.observationId !== 'string'
      || typeof row.positionId !== 'string'
      || typeof row.symbol !== 'string'
      || typeof row.timestamp !== 'string'
      || typeof row.stateTimestamp !== 'string'
      || features.length !== featureNames.length
      || features.some((value) => !Number.isFinite(value))
      || (label !== -1 && label !== 1)
      || !Number.isFinite(returnValue)
      || !Number.isFinite(transactionCost)
      || transactionCost < 0
    ) return [];
    return [{
      observationId: row.observationId,
      positionId: row.positionId,
      symbol: row.symbol.trim().toUpperCase(),
      timestamp: row.timestamp,
      stateTimestamp: row.stateTimestamp,
      barIndex: Math.max(0, Math.trunc(finite(row.barIndex))),
      features,
      label,
      returnValue,
      transactionCost
    }];
  });
  const responseTrainingSymbol = typeof envelope.data.trainingSymbol === 'string'
    ? envelope.data.trainingSymbol.trim().toUpperCase()
    : '';
  if (responseTrainingSymbol !== normalizedTrainingSymbol
    || envelope.data.trainingScopeContractVersion !== 'single-symbol-exit-policy-v1'
    || rows.some((row) => row.symbol !== normalizedTrainingSymbol)) {
    throw new Error('EXIT_POLICY_SINGLE_SYMBOL_DATASET_CONTRACT_MISMATCH');
  }
  return {
    ready: envelope.data.ready === true,
    rows,
    featureNames,
    datasetVersion: typeof envelope.data.datasetVersion === 'string'
      ? envelope.data.datasetVersion
      : 'unknown',
    stateVersion: typeof envelope.data.stateVersion === 'string'
      ? envelope.data.stateVersion
      : 'exit-policy-state-v4',
    labelContractVersion: typeof envelope.data.labelContractVersion === 'string'
      ? envelope.data.labelContractVersion
      : 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4',
    costModelVersion: typeof envelope.data.costModelVersion === 'string'
      ? envelope.data.costModelVersion
      : 'source_specific_executable_quote_and_estimated_net_liquidation_v4',
    distinctPositions: Math.max(0, Math.trunc(finite(envelope.data.distinctPositions) || 0)),
    reasons: Array.isArray(envelope.data.reasons)
      ? envelope.data.reasons.map(String).slice(0, 20)
      : [],
    trainingSymbol: normalizedTrainingSymbol
  };
}

export async function runExitPolicyTraining(
  force = false
): Promise<ExitPolicyTrainingResult> {
  if (!enabled('EXIT_POLICY_TRAINING_ENABLED', true)) {
    return {
      status: 'skipped',
      detail: 'EXIT_POLICY_TRAINING_DISABLED',
      samples: 0,
      distinctPositions: 0,
      researchOnly: true,
      executionAllowed: false
    };
  }
  if (!force && !enabled('EXIT_POLICY_TRAINING_AUTO_RUN', true)) {
    return {
      status: 'skipped',
      detail: 'EXIT_POLICY_TRAINING_AUTO_RUN_DISABLED',
      samples: 0,
      distinctPositions: 0,
      researchOnly: true,
      executionAllowed: false
    };
  }
  if (running) {
    return {
      status: 'skipped',
      detail: 'EXIT_POLICY_TRAINING_ALREADY_RUNNING',
      samples: 0,
      distinctPositions: 0,
      researchOnly: true,
      executionAllowed: false
    };
  }
  if (!force && Date.now() < nextRunAt) {
    return {
      status: 'skipped',
      detail: 'EXIT_POLICY_TRAINING_INTERVAL_NOT_REACHED',
      samples: 0,
      distinctPositions: 0,
      researchOnly: true,
      executionAllowed: false
    };
  }

  running = true;
  const intervalMs = boundedInteger(
    'EXIT_POLICY_TRAINING_INTERVAL_SECONDS',
    3_600,
    900,
    86_400
  ) * 1_000;
  const retryMs = boundedInteger(
    'EXIT_POLICY_TRAINING_RETRY_SECONDS',
    900,
    300,
    21_600
  ) * 1_000;
  let trainingSymbol = '';
  try {
    const checkpoint = await readExitPolicySymbolCheckpoint();
    trainingSymbol = selectExitPolicyTrainingSymbol(
      unifiedTrainingSymbols(),
      checkpoint?.lastAttemptedSymbol
    );
    const dataset = await fetchExitPolicyDataset(
      boundedInteger('EXIT_POLICY_DATASET_LIMIT', 50_000, 1_000, 100_000),
      trainingSymbol
    );
    if (!dataset.ready) {
      nextRunAt = Date.now() + retryMs;
      return {
        status: 'skipped',
        detail: dataset.reasons.join(',') || 'EXIT_POLICY_DATASET_NOT_READY',
        samples: dataset.rows.length,
        distinctPositions: dataset.distinctPositions,
        datasetVersion: dataset.datasetVersion,
        trainingSymbol,
        researchOnly: true,
        executionAllowed: false
      };
    }
    if (!force && dataset.datasetVersion === lastDatasetVersion.get(trainingSymbol)) {
      nextRunAt = Date.now() + intervalMs;
      return {
        status: 'skipped',
        detail: 'EXIT_POLICY_DATASET_UNCHANGED',
        samples: dataset.rows.length,
        distinctPositions: dataset.distinctPositions,
        datasetVersion: dataset.datasetVersion,
        trainingSymbol,
        researchOnly: true,
        executionAllowed: false
      };
    }
    const rowsPerPosition = new Map<string, number>();
    for (const row of dataset.rows) {
      rowsPerPosition.set(
        row.positionId,
        (rowsPerPosition.get(row.positionId) ?? 0) + 1
      );
    }
    // Keep the average weight at one while making the total loss contribution
    // of every completed position equal. Otherwise a slow trade with sixty
    // minute states can overwhelm several short trades in the classifier.
    const episodeWeightScale = dataset.rows.length / Math.max(1, dataset.distinctPositions);
    const sampleWeights = dataset.rows.map((row) =>
      episodeWeightScale / Math.max(1, rowsPerPosition.get(row.positionId) ?? 1)
    );
    const runId = `exit-policy-${trainingSymbol.toLowerCase()}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}-${randomUUID().slice(0, 8)}`;
    const response = await postModelTrainingJson<TrainingResponse | { detail?: unknown }>(
      `${trainingBase()}/train`,
      {
        run_id: runId,
        model_type: 'exit_decision_model',
        training_symbol: trainingSymbol,
        algorithm: process.env.EXIT_POLICY_TRAINING_ALGORITHM ?? 'lightgbm',
        features: dataset.rows.map((row) => row.features),
        labels: dataset.rows.map((row) => row.label),
        timestamps: dataset.rows.map((row) => row.timestamp),
        symbols: dataset.rows.map((row) => row.symbol),
        observation_ids: dataset.rows.map((row) => row.observationId),
        group_ids: dataset.rows.map((row) => row.positionId),
        state_timestamps: dataset.rows.map((row) => row.stateTimestamp),
        sample_weights: sampleWeights,
        returns: dataset.rows.map((row) => row.returnValue),
        transaction_costs: dataset.rows.map((row) => row.transactionCost),
        feature_names: dataset.featureNames,
        state_version: dataset.stateVersion || 'exit-policy-state-v7-current-unified',
        dataset_version: dataset.datasetVersion,
        feature_set_version: 'exit-policy-features-v7-current-unified',
        cost_model_version: dataset.costModelVersion,
        code_commit: process.env.CODE_COMMIT ?? 'unknown',
        label_contract: {
          version: dataset.labelContractVersion,
          availabilityTime: 'position_closed_at',
          horizonMinutes: boundedInteger(
            'EXIT_POLICY_LABEL_HORIZON_BARS',
            5,
            1,
            30
          ),
          groupContract: 'all_observations_from_one_position_share_label_time',
          positiveClass: 'adverse_giveback_hits_before_recovery_or_exit_now_beats_5bar_continuation',
          negativeClass: 'defer_to_baseline_for_favorable_recovery_or_indifferent_state',
          replayUtility: 'first_model_exit_net_r_minus_actual_deterministic_baseline_final_net_r',
          holdSemantics: 'defer_to_deterministic_baseline_never_cancel_or_loosen_protection',
          cohortContract: 'profit_protection_only_mfe_activated_and_exit_now_net_positive',
          indifferentExcluded: false,
          positionBalancedLoss: 'each_completed_position_has_equal_total_sample_weight',
          perPositionObservationCap: Number.parseInt(
            process.env.EXIT_POLICY_MAX_OBSERVATIONS_PER_POSITION ?? '60',
            10
          ) || 24,
          shadowOnly: true,
          evaluationPathContract: 'complete_position_paths_only_no_sampled_oos_replay',
          trainingScope: {
            version: 'single-symbol-exit-policy-v1',
            trainingSymbol,
            pooledEstimator: false
          }
        },
        validation_mode: 'purged_walk_forward',
        walk_forward_folds: boundedInteger('EXIT_POLICY_WALK_FORWARD_FOLDS', 3, 2, 8),
        walk_forward_seeds: [41, 43, 47],
        purge_bars: boundedInteger('EXIT_POLICY_LABEL_HORIZON_BARS', 5, 1, 30),
        embargo_bars: boundedInteger('EXIT_POLICY_LABEL_HORIZON_BARS', 5, 1, 30),
        locked_holdout_fraction: .20,
        transaction_cost_bps: 0
      },
      {
        timeoutMs: boundedInteger(
          'EXIT_POLICY_TRAINING_TIMEOUT_SECONDS',
          1_800,
          60,
          7_200
        ) * 1_000,
        idempotent: true,
        transportRetries: 1,
        waitForBusy: false
      }
    );
    if (
      response.statusCode < 200
      || response.statusCode >= 300
      || !response.body
      || !('status' in response.body)
    ) {
      throw new Error(
        `EXIT_POLICY_TRAINING_HTTP_${response.statusCode}:${
          'detail' in response.body ? String(response.body.detail) : 'INVALID_RESPONSE'
        }`
      );
    }
    const training = response.body as TrainingResponse;
    if (training.status !== 'trained' && training.status !== 'rejected') {
      throw new Error('EXIT_POLICY_TRAINING_STATUS_INVALID');
    }
    lastDatasetVersion.set(trainingSymbol, dataset.datasetVersion);
    nextRunAt = Date.now() + intervalMs;
    return {
      status: training.status,
      detail: training.status === 'trained'
        ? 'EXIT_POLICY_TRAINED_RESEARCH_SHADOW_ONLY'
        : 'EXIT_POLICY_REJECTED_BY_OOS_QUALITY_GATE',
      samples: dataset.rows.length,
      distinctPositions: dataset.distinctPositions,
      datasetVersion: dataset.datasetVersion,
      modelVersion: training.model_version,
      metrics: training.metrics,
      trainingSymbol,
      researchOnly: true,
      executionAllowed: false
    };
  } catch (error) {
    nextRunAt = Date.now() + retryMs;
    if (isTrainingDeferredError(error)) {
      return {
        status: 'skipped',
        detail: trainingDeferredDetail(error),
        samples: 0,
        distinctPositions: 0,
        ...(trainingSymbol ? { trainingSymbol } : {}),
        researchOnly: true,
        executionAllowed: false
      };
    }
    return {
      status: 'failed',
      detail: error instanceof Error ? error.message : 'EXIT_POLICY_TRAINING_FAILED',
      samples: 0,
      distinctPositions: 0,
      ...(trainingSymbol ? { trainingSymbol } : {}),
      researchOnly: true,
      executionAllowed: false
    };
  } finally {
    if (trainingSymbol) {
      await writeExitPolicySymbolCheckpoint(trainingSymbol).catch(() => undefined);
    }
    running = false;
  }
}
