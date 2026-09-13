import { createHash, randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { deserialize, serialize } from 'node:v8';
import { getLongRunningJson } from './long-running-http';
import {
  aggregateTrainingHeadStatus,
  qualityGateReasonsFromMetadata
} from './training-result-report';
import {
  isTrainingDeferredError,
  postModelTrainingJson,
  trainingDeferredDetail
} from './training-http';

type UnifiedRow = {
  timestamp?: unknown;
  symbol?: unknown;
  sourceWindowId?: unknown;
  sourceWindowTemporalRole?: unknown;
  price?: unknown;
  riskDistance?: unknown;
  targetDistance?: unknown;
  minimumRiskReward?: unknown;
  labelMaturityAt?: unknown;
  impulseMaturityAt?: unknown;
  features?: unknown;
  labelDirection?: unknown;
  returnHorizon?: unknown;
  executionReturn?: unknown;
  executionLongReturn?: unknown;
  executionShortReturn?: unknown;
  transactionCost?: unknown;
  impulseLabel?: unknown;
  impulseDirection?: unknown;
  impulseBarsToTarget?: unknown;
  impulseBarsTo0p5R?: unknown;
  impulseBarsTo1R?: unknown;
  impulseBarsTo1p5R?: unknown;
  impulseBarsTo2R?: unknown;
  impulseTargetRPerBar?: unknown;
  impulseTargetRiskReward?: unknown;
  impulseTier?: unknown;
  impulseStrength?: unknown;
  fastProfitBucket?: unknown;
  impulseMaxFavorableMove5mPrice?: unknown;
  impulseMaxAdverseMove5mPrice?: unknown;
  impulseMaxFavorableMove5mR?: unknown;
  impulseMaxAdverseMove5mR?: unknown;
  xauSixDollarLabel?: unknown;
  xauSixDollarDirection?: unknown;
  xauSixDollarBarsToTarget?: unknown;
  xauSixDollarThresholdPrice?: unknown;
  impulseDefinitionVersion?: unknown;
  marketStructureFeatures?: unknown;
};

type UnifiedDataset = {
  datasetVersion?: unknown;
  manifest?: {
    manifestId?: unknown;
    stateVersion?: unknown;
    featureSetVersion?: unknown;
    costModelVersion?: unknown;
    labelContractVersion?: unknown;
    symbols?: unknown;
  };
  featureNames?: unknown;
  marketStructureFeatureNames?: unknown;
  rows?: unknown[];
  metadata?: Record<string, unknown>;
  horizonMinutes?: unknown;
};
type TrainingResponse = {
  run_id?: string;
  model_version?: string;
  status?: 'trained' | 'rejected';
  metrics?: Record<string, number>;
  artifact_path?: string | null;
  metadata?: Record<string, unknown>;
  detail?: unknown;
};
export type UnifiedTrainingResult = {
  component: 'unified_market_bundle';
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
    classDistribution?: { sell: number; flat: number; buy: number };
  }>;
  bundleId?: string;
  bundleIds?: Record<string, string>;
  bundleVersion?: string;
  attemptFingerprint?: string;
  configFingerprint?: string;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const trainingBase = (): string => (process.env.MODEL_TRAINING_URL ?? 'http://localhost:5006').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const truthy = (name: string, fallback = false): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const numeric = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : Number.NaN;
const horizons = [5, 15, 30] as const;
export const unifiedTrainingSymbols = (
  environment: NodeJS.ProcessEnv = process.env
): string[] => [...new Set(
  (environment.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD')
    .split(',')
    .map((value) => value.trim().toUpperCase())
    .filter((value) => value.length > 0 && value.length <= 24 && /^[A-Z0-9._-]+$/.test(value))
)];
export const UNIFIED_STATE_VERSION = 'unified-market-v7';
export const UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION = 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3';
export const IMPULSE_LABEL_CONTRACT_VERSION =
  'fast_profit_0p5R_1R_1p5R_2R_speed_and_xau6_within_5_m1_bars_v5';
export const UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES = [
  'symbol_eurusd',
  'symbol_gbpusd',
  'symbol_usdjpy',
  'symbol_xauusd',
  'symbol_djiusd',
  'symbol_other',
  'asset_class_fx',
  'asset_class_metal',
  'asset_class_equity_index',
  'asset_class_other'
] as const;
const unifiedKnownSymbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'] as const;
export const UNIFIED_MARKET_FEATURE_COUNT = 242;

const expectedUnifiedInstrumentIdentity = (symbol: string): number[] => {
  const normalized = symbol.trim().toUpperCase();
  const symbolIndex = unifiedKnownSymbols.indexOf(
    normalized as typeof unifiedKnownSymbols[number]
  );
  const selectedSymbolIndex = symbolIndex >= 0
    ? symbolIndex
    : unifiedKnownSymbols.length;
  const assetClassIndex = symbolIndex >= 0 && symbolIndex <= 2
    ? 0
    : normalized === 'XAUUSD'
      ? 1
      : normalized === 'DJIUSD'
        ? 2
        : 3;
  return [
    ...Array.from(
      { length: unifiedKnownSymbols.length + 1 },
      (_, index) => index === selectedSymbolIndex ? 1 : 0
    ),
    ...Array.from({ length: 4 }, (_, index) => index === assetClassIndex ? 1 : 0)
  ];
};

export function unifiedSymbolIdentityMatches(
  featureNames: readonly string[],
  features: readonly number[],
  symbol: string
): boolean {
  if (!symbol.trim() || featureNames.length !== UNIFIED_MARKET_FEATURE_COUNT
    || features.length !== featureNames.length) return false;
  const offset = featureNames.length - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length;
  if (offset < 0 || !UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.every(
    (name, index) => featureNames[offset + index] === name
  )) return false;
  const expected = expectedUnifiedInstrumentIdentity(symbol);
  return expected.every((value, index) => features[offset + index] === value);
}
// Bump this revision whenever fit/evaluation semantics change without a new
// CODE_COMMIT value. Production should set CODE_COMMIT to the deployed source
// revision; this explicit revision is the fail-safe for local builds where it
// remains `unknown`.
const UNIFIED_TRAINING_FINGERPRINT_CONTRACT = 'unified-tabular-attempt-v2';
export const UNIFIED_SAMPLE_WEIGHT_CONTRACT =
  'average_inverse_concurrency_plus_bounded_recency_plus_aligned_tier_speed_v4';
let nextRunAt = 0;
let running = false;
let consecutiveFailedAttempts = 0;

export type UnifiedTrainingDatasetLineage = {
  trainingSymbol: string;
  horizonMinutes: number;
  datasetVersion: string;
  manifestId: string;
  featureSetVersion: string;
  costModelVersion: string;
  labelContractVersion: string;
  featureNames: string[];
  rowCount: number;
  periodStart: string | null;
  periodEnd: string | null;
  executionPlan?: Record<string, unknown>;
};

export type UnifiedTrainingAttemptCheckpoint = {
  schemaVersion: 'unified-market-attempt-checkpoint-v2';
  attemptFingerprint: string;
  configFingerprint: string;
  datasets: Record<string, string>;
  bundleId: string;
  attemptedAt: string;
  outcome: UnifiedTrainingResult['status'];
  headStatuses: Record<string, string>;
};

const trainingSettingDefaults: Readonly<Record<string, string>> = {
  MODEL_MIN_TRAINING_SAMPLES: '1000',
  MODEL_VALIDATION_SPLIT: '0.2',
  MODEL_TEST_SPLIT: '0.15',
  MODEL_PURGE_GAP_SAMPLES: '4',
  MODEL_WALK_FORWARD_FOLDS: '3',
  MODEL_WALK_FORWARD_MIN_SEEDS: '3',
  MODEL_EMBARGO_BARS: '2',
  MODEL_REQUIRE_WALK_FORWARD: 'true',
  MODEL_DECISION_THRESHOLD_MAX: '0.50',
  MODEL_DECISION_THRESHOLD_STEPS: '21',
  MODEL_THRESHOLD_MIN_FEASIBLE_TRADE_FRACTION: '0.25',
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
  MODEL_REQUIRE_OUTPERFORM_TREND_BASELINE: 'true'
};

const stableValue = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.map(stableValue);
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([key, item]) => [key, stableValue(item)])
    );
  }
  if (typeof value === 'number' && !Number.isFinite(value)) return String(value);
  return value;
};

const stableHash = (value: unknown): string => createHash('sha256')
  .update(JSON.stringify(stableValue(value)))
  .digest('hex');

const effectiveTrainingSetting = (raw: string, fallback: string): unknown => {
  if (fallback === 'true' || fallback === 'false') {
    const normalized = raw.trim().toLowerCase();
    return normalized === 'true'
      ? true
      : normalized === 'false'
        ? false
        : raw;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : raw;
};

export function unifiedTrainingConfigFingerprint(
  minimum = Math.max(
    500,
    Number.parseInt(
      process.env.UNIFIED_MARKET_MIN_TRAINING_SAMPLES ?? '2000',
      10
    ) || 2_000
  ),
  limit = Math.max(
    minimum,
    Math.min(
      50_000,
      Number.parseInt(
        process.env.UNIFIED_MARKET_DATASET_LIMIT ?? '30000',
        10
      ) || 30_000
    )
  )
): string {
  const trainerSettings = Object.fromEntries(
    Object.entries(trainingSettingDefaults).map(([key, fallback]) => [
      key,
      effectiveTrainingSetting(process.env[key] ?? fallback, fallback)
    ])
  );
  return stableHash({
    contract: UNIFIED_TRAINING_FINGERPRINT_CONTRACT,
    algorithm: process.env.UNIFIED_MARKET_TRAINING_ALGORITHM ?? 'lightgbm',
    codeCommit: process.env.CODE_COMMIT ?? 'unknown',
    stateVersion: UNIFIED_STATE_VERSION,
    directionLabelContractVersion:
      UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    minimumSamples: minimum,
    datasetLimit: limit,
    trainingSymbols: unifiedTrainingSymbols(),
    horizons: [...horizons],
    requestContract: {
      fillPolicy: 'next_m1_open_after_decision_v1',
      purgeBars: 'horizon_minutes',
      embargoBars: 'horizon_minutes',
      purgeGapSamples: 'horizon_minutes_x2',
      transactionCostBps: 0,
      sampleWeightContract: UNIFIED_SAMPLE_WEIGHT_CONTRACT,
      fitRecencyHalfLifeDays: Number.parseFloat(
        process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS ?? '30'
      ),
      fitRecencyMinimumMultiplier: Number.parseFloat(
        process.env.UNIFIED_FIT_RECENCY_MIN_MULTIPLIER ?? '0.85'
      ),
      fitRecencyMaximumMultiplier: Number.parseFloat(
        process.env.UNIFIED_FIT_RECENCY_MAX_MULTIPLIER ?? '1.25'
      )
    },
    trainerSettings
  });
}

export function unifiedDatasetFingerprint(
  lineage: UnifiedTrainingDatasetLineage,
  configFingerprint: string
): string {
  return stableHash({
    contract: UNIFIED_TRAINING_FINGERPRINT_CONTRACT,
    configFingerprint,
    ...lineage
  });
}

export function unifiedTrainingAttemptFingerprint(
  datasets: ReadonlyArray<{
    trainingSymbol: string;
    horizonMinutes: number;
    fingerprint: string;
  }>,
  configFingerprint: string
): string {
  return stableHash({
    contract: UNIFIED_TRAINING_FINGERPRINT_CONTRACT,
    configFingerprint,
    datasets: [...datasets]
      .sort((left, right) =>
        left.trainingSymbol.localeCompare(right.trainingSymbol)
        || left.horizonMinutes - right.horizonMinutes)
      .map(({ trainingSymbol, horizonMinutes, fingerprint }) => ({
        trainingSymbol,
        horizonMinutes,
        fingerprint
      }))
  });
}

export function unifiedTrainingCheckpointMatches(
  checkpoint: UnifiedTrainingAttemptCheckpoint | null,
  attemptFingerprint: string,
  configFingerprint: string
): boolean {
  return checkpoint !== null
    && checkpoint.schemaVersion === 'unified-market-attempt-checkpoint-v2'
    && checkpoint.attemptFingerprint === attemptFingerprint
    && checkpoint.configFingerprint === configFingerprint;
}

const checkpointPath = (): string => resolve(
  process.env.UNIFIED_MARKET_CHECKPOINT_PATH
    ?? resolve(
      __dirname,
      '../../../storage/training-checkpoints/unified-market.json'
    )
);

export async function readUnifiedTrainingAttemptCheckpoint(): Promise<UnifiedTrainingAttemptCheckpoint | null> {
  try {
    const parsed = JSON.parse(
      await readFile(checkpointPath(), 'utf8')
    ) as UnifiedTrainingAttemptCheckpoint;
    if (
      parsed?.schemaVersion !== 'unified-market-attempt-checkpoint-v2'
      || typeof parsed.attemptFingerprint !== 'string'
      || typeof parsed.configFingerprint !== 'string'
      || typeof parsed.bundleId !== 'string'
      || !parsed.datasets
      || typeof parsed.datasets !== 'object'
      || !parsed.headStatuses
      || typeof parsed.headStatuses !== 'object'
    ) return null;
    return parsed;
  } catch {
    return null;
  }
}

export async function writeUnifiedTrainingAttemptCheckpoint(
  checkpoint: UnifiedTrainingAttemptCheckpoint
): Promise<void> {
  const target = checkpointPath();
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify(checkpoint, null, 2), 'utf8');
  await rename(temporary, target);
}

const boundedInteger = (
  value: string | undefined,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(value ?? '', 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

/**
 * Failed transport/resource cycles must not immediately start another large
 * dataset build. Successful/rejected quality evaluations still keep the
 * configured normal cadence; only genuine failed cycles use this bounded
 * exponential delay.
 */
export function unifiedTrainingRetryDelayMs(
  baseDelayMs: number,
  consecutiveFailures: number,
  maximumDelayMs: number
): number {
  const base = Math.max(1_000, Math.trunc(baseDelayMs));
  const maximum = Math.max(base, Math.trunc(maximumDelayMs));
  const exponent = Math.max(0, Math.min(8, Math.trunc(consecutiveFailures) - 1));
  return Math.min(maximum, base * (2 ** exponent));
}

export function unifiedDatasetRequestTimeoutMs(
  environment: NodeJS.ProcessEnv = process.env
): number {
  return boundedInteger(
    environment.UNIFIED_MARKET_DATASET_TIMEOUT_SECONDS,
    600,
    180,
    1_800
  ) * 1_000;
}

export function isUnifiedDatasetBuildTimeout(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const details: string[] = [];
  const visited = new Set<unknown>();
  let current: unknown = error;
  while (current && typeof current === 'object' && !visited.has(current)) {
    visited.add(current);
    const candidate = current as {
      name?: unknown;
      message?: unknown;
      code?: unknown;
      cause?: unknown;
    };
    details.push(
      [candidate.name, candidate.code, candidate.message]
        .filter((value): value is string => typeof value === 'string')
        .join(':')
    );
    current = candidate.cause;
  }
  const detail = details.join(':').toLowerCase();
  return detail.includes('timeouterror')
    || detail.includes('aborted due to timeout')
    || detail.includes('operation timed out')
    || detail.includes('long_http_socket_timeout')
    || detail.includes('long_http_total_timeout')
    || detail.includes('und_err_headers_timeout')
    || detail.includes('etimedout');
}

export function isUnifiedDatasetTransportFailure(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  if (isUnifiedDatasetBuildTimeout(error)) return true;
  const details: string[] = [];
  const visited = new Set<unknown>();
  let current: unknown = error;
  while (current && typeof current === 'object' && !visited.has(current)) {
    visited.add(current);
    const candidate = current as {
      message?: unknown;
      code?: unknown;
      cause?: unknown;
    };
    if (typeof candidate.message === 'string') details.push(candidate.message);
    if (typeof candidate.code === 'string') details.push(candidate.code);
    current = candidate.cause;
  }
  return /fetch failed|ECONNRESET|ECONNREFUSED|EPIPE|UND_ERR|LONG_HTTP_RESPONSE_INVALID_JSON/i
    .test(details.join(':'));
}

export function unifiedDatasetTransportDetail(error: unknown): string {
  const details: string[] = [];
  const visited = new Set<unknown>();
  let current: unknown = error;
  while (current && typeof current === 'object' && !visited.has(current)) {
    visited.add(current);
    const candidate = current as {
      name?: unknown;
      message?: unknown;
      code?: unknown;
      cause?: unknown;
    };
    const code = typeof candidate.code === 'string'
      ? candidate.code
      : undefined;
    const message = typeof candidate.message === 'string'
      ? candidate.message
      : undefined;
    const name = typeof candidate.name === 'string'
      ? candidate.name
      : undefined;
    const segment = [name, code, message].filter(Boolean).join(':');
    if (segment) details.push(segment);
    current = candidate.cause;
  }
  return (details.join(' <- ') || 'UNKNOWN_TRANSPORT_ERROR').slice(0, 500);
}

/**
 * Submit a stable-id head through the shared long-running client. A busy
 * process-wide trainer is surfaced as TrainingDeferredError and handled as a
 * scheduler wait, never as a model-quality or execution failure.
 */
async function postUnifiedTraining(
  payload: Record<string, unknown>
): Promise<{ statusCode: number; body: TrainingResponse | null }> {
  const timeoutMs = boundedInteger(
    process.env.UNIFIED_MARKET_TRAINING_TIMEOUT_SECONDS,
    1_200,
    300,
    3_600
  ) * 1_000;
  return postModelTrainingJson<TrainingResponse | null>(
    `${trainingBase()}/train`,
    payload,
    {
      timeoutMs,
      idempotent: true,
      transportRetries: 1,
      waitForBusy: false
    }
  );
}

export type UnifiedTrainingRow = {
  timestamp: string;
  symbol: string;
  sourceWindowId?: string;
  sourceWindowTemporalRole?: 'recent_regime' | 'historical_replay' | null;
  price: number;
  riskDistance: number;
  targetDistance: number;
  minimumRiskReward: number;
  labelMaturityAt: string;
  features: number[];
  label: -1 | 0 | 1;
  returnValue: number;
  longReturn: number;
  shortReturn: number;
  transactionCost: number;
  impulseLabel: 0 | 1 | null;
  impulseDirection: -1 | 0 | 1 | null;
  impulseBarsToTarget: number | null;
  impulseBarsTo0p5R: number | null;
  impulseBarsTo1R: number | null;
  impulseBarsTo1p5R: number | null;
  impulseBarsTo2R: number | null;
  impulseTargetRPerBar: number | null;
  impulseTargetRiskReward: 0 | 1 | 1.5 | 2 | null;
  impulseTier: 'quiet' | 'medium' | 'strong' | 'exceptional' | null;
  impulseStrength: 0 | 1 | 2 | 3 | null;
  fastProfitBucket:
    | 'no_fast_profit'
    | 'immediate_1_2'
    | 'fast_3'
    | 'late_4_5'
    | null;
  impulseMaxFavorableMove5mPrice: number | null;
  impulseMaxAdverseMove5mPrice: number | null;
  impulseMaxFavorableMove5mR: number | null;
  impulseMaxAdverseMove5mR: number | null;
  xauSixDollarLabel: 0 | 1 | null;
  xauSixDollarDirection: -1 | 0 | 1 | null;
  xauSixDollarBarsToTarget: number | null;
  xauSixDollarThresholdPrice: 6 | null;
  impulseMaturityAt: string | null;
  impulseDefinitionVersion: string | null;
  marketStructureFeatures?: number[];
};

export type UnifiedFetchedMarketDataset = {
  datasetVersion: string;
  manifestId: string;
  stateVersion: string;
  featureSetVersion: string;
  costModelVersion: string;
  labelContractVersion: string;
  horizonMinutes: number;
  featureNames: string[];
  /**
   * Auxiliary, research-only liquidity/market-structure feature contract.
   * Primary unified heads must continue to use `featureNames`/`row.features`
   * only; consumers that opt into this sidecar must validate it separately.
   */
  marketStructureFeatureNames: string[];
  rows: UnifiedTrainingRow[];
  metadata: Record<string, unknown>;
};

export function assertUnifiedSymbolAwareDataset(
  dataset: UnifiedFetchedMarketDataset,
  expectedTrainingSymbol?: string
): void {
  if (dataset.featureSetVersion !== UNIFIED_STATE_VERSION) {
    throw new Error('UNIFIED_DATASET_FEATURE_SET_VERSION_MISMATCH');
  }
  const normalizedExpected = expectedTrainingSymbol?.trim().toUpperCase();
  const observedSymbols = new Set(dataset.rows.map((row) => row.symbol.trim().toUpperCase()));
  if (normalizedExpected && (
    observedSymbols.size !== 1
    || !observedSymbols.has(normalizedExpected)
  )) throw new Error('UNIFIED_DATASET_NOT_SINGLE_SYMBOL');
  if (dataset.labelContractVersion !== UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION) {
    throw new Error('UNIFIED_DATASET_LABEL_CONTRACT_MISMATCH');
  }
  if (dataset.featureNames.length !== UNIFIED_MARKET_FEATURE_COUNT
    || !UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.every(
      (name, index) => dataset.featureNames[
        dataset.featureNames.length - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length + index
      ] === name
    )) {
    throw new Error('UNIFIED_DATASET_SYMBOL_IDENTITY_CONTRACT_MISSING');
  }
  for (const row of dataset.rows) {
    if (!unifiedSymbolIdentityMatches(dataset.featureNames, row.features, row.symbol)) {
      throw new Error('UNIFIED_DATASET_ROW_SYMBOL_IDENTITY_MISMATCH');
    }
    if (row.symbol.trim().toUpperCase() !== 'XAUUSD'
      && (row.xauSixDollarLabel !== null
        || row.xauSixDollarDirection !== null
        || row.xauSixDollarBarsToTarget !== null
        || row.xauSixDollarThresholdPrice !== null)) {
      throw new Error('UNIFIED_DATASET_XAU_AUDIT_TARGET_ON_NON_XAU_ROW');
    }
  }
}

/**
 * Lightweight descriptor retained between the bundle-wide fingerprint pass
 * and per-head fitting. The feature matrix lives in an atomic V8 spool, never
 * in this object, so three 30k x 232 matrices cannot remain reachable from the
 * worker heap at the same time. Callers choose an ephemeral or durable parent
 * directory according to their restart contract.
 */
export type StagedUnifiedTrainingDataset = {
  trainingSymbol: string;
  horizonMinutes: number;
  spoolPath: string;
  spoolSha256: string;
  samples: number;
  classDistribution: { sell: number; flat: number; buy: number };
  fingerprint: string;
  lineage: UnifiedTrainingDatasetLineage;
};

export async function fetchUnifiedMarketDataset(
  horizonMinutes: number,
  limit: number,
  requestedSymbol?: string
): Promise<UnifiedFetchedMarketDataset> {
  const query = new URLSearchParams({ limit: String(limit), horizonMinutes: String(horizonMinutes) });
  if (requestedSymbol?.trim()) query.set('symbol', requestedSymbol.trim().toUpperCase());
  let response: {
    statusCode: number;
    body: { success?: boolean; data?: UnifiedDataset; error?: string } | null;
  };
  try {
    response = await getLongRunningJson(
      `${apiBase()}/v1/research/datasets/unified-market?${query.toString()}`,
      {
        headers: { 'x-internal-secret': secret() },
        timeoutMs: unifiedDatasetRequestTimeoutMs(),
        maximumResponseBytes: boundedInteger(
          process.env.UNIFIED_MARKET_DATASET_MAX_RESPONSE_MB,
          512,
          64,
          1_024
        ) * 1024 * 1024
      }
    );
  } catch (error) {
    throw new Error(
      `UNIFIED_DATASET_TRANSPORT:${unifiedDatasetTransportDetail(error)}`,
      { cause: error }
    );
  }
  const payload = response.body;
  if (
    response.statusCode < 200
    || response.statusCode >= 300
    || !payload?.success
    || !payload.data
  ) {
    throw new Error(
      payload?.error ?? `UNIFIED_DATASET_HTTP_${response.statusCode}`
    );
  }
  const featureNames = Array.isArray(payload.data.featureNames) ? payload.data.featureNames.filter((value): value is string => typeof value === 'string') : [];
  const normalizedRequestedSymbol = requestedSymbol?.trim().toUpperCase();
  const manifestSymbols = Array.isArray(payload.data.manifest?.symbols)
    ? payload.data.manifest.symbols
      .filter((value): value is string => typeof value === 'string')
      .map((value) => value.trim().toUpperCase())
      .filter(Boolean)
    : [];
  if (normalizedRequestedSymbol && (
    manifestSymbols.length !== 1
    || manifestSymbols[0] !== normalizedRequestedSymbol
  )) throw new Error('UNIFIED_DATASET_MANIFEST_SYMBOL_MISMATCH');
  const stateVersion = typeof payload.data.manifest?.stateVersion === 'string'
    ? payload.data.manifest.stateVersion
    : '';
  const featureSetVersion = typeof payload.data.manifest?.featureSetVersion === 'string'
    ? payload.data.manifest.featureSetVersion
    : '';
  if (stateVersion !== UNIFIED_STATE_VERSION
    || featureSetVersion !== UNIFIED_STATE_VERSION) {
    throw new Error('UNIFIED_DATASET_STATE_CONTRACT_MISMATCH');
  }
  if (featureNames.length !== UNIFIED_MARKET_FEATURE_COUNT
    || !UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.every(
      (name, index) => featureNames[
        featureNames.length - UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES.length + index
      ] === name
    )) {
    throw new Error('UNIFIED_DATASET_SYMBOL_IDENTITY_CONTRACT_MISSING');
  }
  const marketStructureFeatureNames = Array.isArray(payload.data.marketStructureFeatureNames)
    ? payload.data.marketStructureFeatureNames.filter((value): value is string => typeof value === 'string')
    : [];
  const rows = (payload.data.rows ?? []).flatMap((value): UnifiedTrainingRow[] => {
    if (!value || typeof value !== 'object') return [];
    const item = value as UnifiedRow;
    const features = Array.isArray(item.features) ? item.features.map(numeric) : [];
    const marketStructureFeatures = Array.isArray(item.marketStructureFeatures)
      ? item.marketStructureFeatures.map(numeric)
      : [];
    const labelValue = numeric(item.labelDirection);
    const price = numeric(item.price);
    const timestamp = typeof item.timestamp === 'string' ? item.timestamp : '';
    const symbol = typeof item.symbol === 'string'
      ? item.symbol.trim().toUpperCase()
      : '';
    if (!timestamp || !symbol || !(price > 0)
      || features.some((feature) => !Number.isFinite(feature))
      || !Number.isFinite(labelValue) || labelValue < -1 || labelValue > 1) return [];
    if (!unifiedSymbolIdentityMatches(featureNames, features, symbol)) {
      throw new Error('UNIFIED_DATASET_ROW_SYMBOL_IDENTITY_MISMATCH');
    }
    const xauAuditPresent = [
      item.xauSixDollarLabel,
      item.xauSixDollarDirection,
      item.xauSixDollarBarsToTarget,
      item.xauSixDollarThresholdPrice
    ].some((value) => Number.isFinite(numeric(value)));
    if (symbol !== 'XAUUSD' && xauAuditPresent) {
      throw new Error('UNIFIED_DATASET_XAU_AUDIT_TARGET_ON_NON_XAU_ROW');
    }
    const executionReturn = numeric(item.executionReturn);
    const executionLongReturn = numeric(item.executionLongReturn);
    const executionShortReturn = numeric(item.executionShortReturn);
    const closeReturn = numeric(item.returnHorizon);
    return [{
      timestamp,
      symbol,
      sourceWindowId: typeof item.sourceWindowId === 'string'
        ? item.sourceWindowId.trim()
        : '',
      sourceWindowTemporalRole: item.sourceWindowTemporalRole === 'recent_regime'
        || item.sourceWindowTemporalRole === 'historical_replay'
        ? item.sourceWindowTemporalRole
        : null,
      price,
      riskDistance: Math.max(
        0,
        Number.isFinite(numeric(item.riskDistance)) ? numeric(item.riskDistance) : 0
      ),
      targetDistance: Math.max(
        0,
        Number.isFinite(numeric(item.targetDistance)) ? numeric(item.targetDistance) : 0
      ),
      minimumRiskReward: Math.max(
        1,
        Number.isFinite(numeric(item.minimumRiskReward))
          ? numeric(item.minimumRiskReward)
          : 2
      ),
      labelMaturityAt: typeof item.labelMaturityAt === 'string'
        ? item.labelMaturityAt
        : typeof item.impulseMaturityAt === 'string'
          ? item.impulseMaturityAt
          : new Date(Date.parse(timestamp) + 5 * 60_000).toISOString(),
      features,
      label: labelValue > 0 ? 1 : labelValue < 0 ? -1 : 0,
      // Prefer the cost-aware first-passage outcome.  The close return is a
      // compatibility fallback for older API rows; it is not used when the
      // new field is present.
      returnValue: Number.isFinite(executionReturn) ? executionReturn : Number.isFinite(closeReturn) ? closeReturn : 0,
      longReturn: Number.isFinite(executionLongReturn) ? executionLongReturn : Number.isFinite(executionReturn) ? executionReturn : Number.isFinite(closeReturn) ? closeReturn : 0,
      shortReturn: Number.isFinite(executionShortReturn) ? executionShortReturn : Number.isFinite(executionReturn) ? -executionReturn : Number.isFinite(closeReturn) ? -closeReturn : 0,
      transactionCost: Math.max(0, Number.isFinite(numeric(item.transactionCost)) ? numeric(item.transactionCost) : 0),
      impulseLabel: numeric(item.impulseLabel) === 1
        ? 1
        : numeric(item.impulseLabel) === 0
          ? 0
          : null,
      impulseDirection: Number.isFinite(numeric(item.impulseDirection))
        ? numeric(item.impulseDirection) > 0
          ? 1
          : numeric(item.impulseDirection) < 0
            ? -1
            : 0
        : null,
      impulseBarsToTarget: Number.isFinite(numeric(item.impulseBarsToTarget))
        ? Math.max(1, Math.floor(numeric(item.impulseBarsToTarget)))
        : null,
      impulseBarsTo0p5R: Number.isFinite(numeric(item.impulseBarsTo0p5R))
        ? Math.max(1, Math.min(5, Math.floor(numeric(item.impulseBarsTo0p5R))))
        : null,
      impulseBarsTo1R: Number.isFinite(numeric(item.impulseBarsTo1R))
        ? Math.max(1, Math.min(5, Math.floor(numeric(item.impulseBarsTo1R))))
        : null,
      impulseBarsTo1p5R: Number.isFinite(numeric(item.impulseBarsTo1p5R))
        ? Math.max(1, Math.min(5, Math.floor(numeric(item.impulseBarsTo1p5R))))
        : null,
      impulseBarsTo2R: Number.isFinite(numeric(item.impulseBarsTo2R))
        ? Math.max(1, Math.min(5, Math.floor(numeric(item.impulseBarsTo2R))))
        : null,
      impulseTargetRPerBar: Number.isFinite(numeric(item.impulseTargetRPerBar))
        ? Math.max(0, numeric(item.impulseTargetRPerBar))
        : null,
      impulseTargetRiskReward: numeric(item.impulseTargetRiskReward) === 1
        || numeric(item.impulseTargetRiskReward) === 1.5
        || numeric(item.impulseTargetRiskReward) === 2
        || numeric(item.impulseTargetRiskReward) === 0
        ? numeric(item.impulseTargetRiskReward) as 0 | 1 | 1.5 | 2
        : null,
      impulseTier: item.impulseTier === 'quiet'
        || item.impulseTier === 'medium'
        || item.impulseTier === 'strong'
        || item.impulseTier === 'exceptional'
        ? item.impulseTier
        : null,
      impulseStrength: Number.isFinite(numeric(item.impulseStrength))
        && numeric(item.impulseStrength) >= 0
        && numeric(item.impulseStrength) <= 3
        ? Math.floor(numeric(item.impulseStrength)) as 0 | 1 | 2 | 3
        : null,
      fastProfitBucket: item.fastProfitBucket === 'no_fast_profit'
        || item.fastProfitBucket === 'immediate_1_2'
        || item.fastProfitBucket === 'fast_3'
        || item.fastProfitBucket === 'late_4_5'
        ? item.fastProfitBucket
        : null,
      impulseMaxFavorableMove5mPrice:
        Number.isFinite(numeric(item.impulseMaxFavorableMove5mPrice))
          ? Math.max(0, numeric(item.impulseMaxFavorableMove5mPrice))
          : null,
      impulseMaxAdverseMove5mPrice:
        Number.isFinite(numeric(item.impulseMaxAdverseMove5mPrice))
          ? Math.max(0, numeric(item.impulseMaxAdverseMove5mPrice))
          : null,
      impulseMaxFavorableMove5mR:
        Number.isFinite(numeric(item.impulseMaxFavorableMove5mR))
          ? Math.max(0, numeric(item.impulseMaxFavorableMove5mR))
          : null,
      impulseMaxAdverseMove5mR:
        Number.isFinite(numeric(item.impulseMaxAdverseMove5mR))
          ? Math.max(0, numeric(item.impulseMaxAdverseMove5mR))
          : null,
      xauSixDollarLabel: numeric(item.xauSixDollarLabel) === 1
        ? 1
        : numeric(item.xauSixDollarLabel) === 0
          ? 0
          : null,
      xauSixDollarDirection:
        Number.isFinite(numeric(item.xauSixDollarDirection))
          ? numeric(item.xauSixDollarDirection) > 0
            ? 1
            : numeric(item.xauSixDollarDirection) < 0
              ? -1
              : 0
          : null,
      xauSixDollarBarsToTarget:
        Number.isFinite(numeric(item.xauSixDollarBarsToTarget))
          ? Math.max(
              1,
              Math.min(5, Math.floor(numeric(item.xauSixDollarBarsToTarget)))
            )
          : null,
      xauSixDollarThresholdPrice:
        numeric(item.xauSixDollarThresholdPrice) === 6 ? 6 : null,
      impulseMaturityAt: typeof item.impulseMaturityAt === 'string'
        ? item.impulseMaturityAt
        : null,
      impulseDefinitionVersion: typeof item.impulseDefinitionVersion === 'string'
        ? item.impulseDefinitionVersion
        : null,
      marketStructureFeatures: marketStructureFeatures.length === marketStructureFeatureNames.length
        && marketStructureFeatures.every(Number.isFinite)
        ? marketStructureFeatures
        : []
    }];
  });
  if (normalizedRequestedSymbol && rows.some((row) => row.symbol !== normalizedRequestedSymbol)) {
    throw new Error('UNIFIED_DATASET_ROW_TRAINING_SYMBOL_MISMATCH');
  }
  return {
    datasetVersion: typeof payload.data.datasetVersion === 'string' ? payload.data.datasetVersion : 'unknown',
    manifestId: typeof payload.data.manifest?.manifestId === 'string' ? payload.data.manifest.manifestId : 'unknown',
    stateVersion,
    featureSetVersion,
    costModelVersion: typeof payload.data.manifest?.costModelVersion === 'string' ? payload.data.manifest.costModelVersion : 'spread_plus_max_25pct_spread_3pct_risk_v1',
    labelContractVersion: typeof payload.data.manifest?.labelContractVersion === 'string'
      ? payload.data.manifest.labelContractVersion
      : 'unknown',
    horizonMinutes: numeric(payload.data.horizonMinutes),
    featureNames,
    marketStructureFeatureNames,
    rows,
    metadata: payload.data.metadata ?? {}
  };
}

const unifiedClassDistribution = (
  rows: readonly UnifiedTrainingRow[]
): { sell: number; flat: number; buy: number } => rows.reduce(
  (counts, row) => {
    if (row.label > 0) counts.buy += 1;
    else if (row.label < 0) counts.sell += 1;
    else counts.flat += 1;
    return counts;
  },
  { sell: 0, flat: 0, buy: 0 }
);

/**
 * Average sample uniqueness from the label-event concurrency path.
 *
 * M1 rows whose 15m/30m outcome windows overlap are not independent market
 * evidence. Following the event-concurrency weighting used in financial ML,
 * every row receives the mean inverse number of simultaneously open label
 * intervals for the same symbol. We normalize to mean one so the estimator's
 * regularization scale remains stable. Only timestamps, symbols and the
 * already-declared horizon are used; no future return or class value enters
 * the weight.
 */
export function unifiedAverageUniquenessWeights(
  rows: readonly Pick<UnifiedTrainingRow, 'timestamp' | 'symbol'>[],
  horizonMinutes: number
): number[] {
  if (!rows.length) return [];
  const horizonMs = Math.max(1, Math.trunc(horizonMinutes)) * 60_000;
  const weights = Array<number>(rows.length).fill(1);
  const groups = new Map<string, Array<{ index: number; time: number }>>();
  rows.forEach((row, index) => {
    const time = Date.parse(row.timestamp);
    const symbol = row.symbol.trim().toUpperCase();
    if (!symbol || !Number.isFinite(time)) return;
    const group = groups.get(symbol) ?? [];
    group.push({ index, time });
    groups.set(symbol, group);
  });
  for (const group of groups.values()) {
    group.sort((left, right) => left.time - right.time || left.index - right.index);
    const difference = Array<number>(group.length + 1).fill(0);
    const ends = Array<number>(group.length).fill(0);
    let end = 0;
    for (let start = 0; start < group.length; start += 1) {
      end = Math.max(end, start + 1);
      const expiresAt = group[start]!.time + horizonMs;
      while (end < group.length && group[end]!.time < expiresAt) end += 1;
      ends[start] = end;
      difference[start] += 1;
      difference[end] -= 1;
    }
    const inverseConcurrency = Array<number>(group.length).fill(1);
    let concurrency = 0;
    for (let index = 0; index < group.length; index += 1) {
      concurrency += difference[index]!;
      inverseConcurrency[index] = 1 / Math.max(1, concurrency);
    }
    const prefix = Array<number>(group.length + 1).fill(0);
    for (let index = 0; index < group.length; index += 1) {
      prefix[index + 1] = prefix[index]! + inverseConcurrency[index]!;
    }
    for (let start = 0; start < group.length; start += 1) {
      const stop = ends[start]!;
      const average = (prefix[stop]! - prefix[start]!) / Math.max(1, stop - start);
      weights[group[start]!.index] = Math.max(Number.EPSILON, average);
    }
  }
  const center = weights.reduce((sum, value) => sum + value, 0) / weights.length;
  return weights.map((value) => value / Math.max(center, Number.EPSILON));
}

/**
 * Bounded recency multiplier used only by estimator fitting.
 *
 * Each symbol is aged against its own latest training observation.  Recent
 * regimes receive a gradual boost, while old regimes retain a strict floor so
 * the model cannot catastrophically forget history.  This multiplier is not
 * used for validation, locked holdout or stress metrics.
 */
export function unifiedBoundedRecencyMultipliers(
  rows: readonly Pick<UnifiedTrainingRow, 'timestamp' | 'symbol'>[],
  halfLifeDays = Number.parseFloat(
    process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS ?? '30'
  ),
  minimumMultiplier = Number.parseFloat(
    process.env.UNIFIED_FIT_RECENCY_MIN_MULTIPLIER ?? '0.85'
  ),
  maximumMultiplier = Number.parseFloat(
    process.env.UNIFIED_FIT_RECENCY_MAX_MULTIPLIER ?? '1.25'
  )
): number[] {
  if (!rows.length) return [];
  const halfLifeMs = Math.max(1, Number.isFinite(halfLifeDays) ? halfLifeDays : 30)
    * 86_400_000;
  const lower = Math.max(
    .5,
    Math.min(1, Number.isFinite(minimumMultiplier) ? minimumMultiplier : .85)
  );
  const upper = Math.max(
    1,
    Math.min(2, Number.isFinite(maximumMultiplier) ? maximumMultiplier : 1.25)
  );
  const latestBySymbol = new Map<string, number>();
  rows.forEach((row) => {
    const symbol = row.symbol.trim().toUpperCase();
    const time = Date.parse(row.timestamp);
    if (!symbol || !Number.isFinite(time)) return;
    latestBySymbol.set(symbol, Math.max(latestBySymbol.get(symbol) ?? -Infinity, time));
  });
  return rows.map((row) => {
    const symbol = row.symbol.trim().toUpperCase();
    const time = Date.parse(row.timestamp);
    const latest = latestBySymbol.get(symbol);
    if (!symbol || !Number.isFinite(time) || latest === undefined) return 1;
    const age = Math.max(0, latest - time);
    const decay = 2 ** (-age / halfLifeMs);
    return lower + ((upper - lower) * decay);
  });
}

/**
 * Fit weights for the unified five-minute direction head.
 *
 * The bounded hierarchy rewards repeatable direction-aligned 1R, 1.5R and 2R
 * evidence, then adds a smaller arrival-speed multiplier.  This is gradual by
 * design: one lucky candle cannot dominate the loss, overlapping labels are
 * still discounted by average uniqueness, and OOS metrics use the separate
 * uniqueness-only weights. Raw XAUUSD six-dollar labels remain audit-only by
 * policy even though v7 now encodes instrument identity; they are null for
 * every non-XAUUSD row and do not alter this shared-head sample weight.
 */
export function unifiedFastProfitSampleWeights(
  rows: ReadonlyArray<Pick<
    UnifiedTrainingRow,
    'timestamp' | 'symbol' | 'label'
  > & Partial<Pick<
    UnifiedTrainingRow,
    | 'impulseDefinitionVersion'
    | 'impulseLabel'
    | 'impulseDirection'
    | 'impulseStrength'
    | 'impulseTargetRiskReward'
    | 'impulseBarsTo1R'
    | 'impulseBarsTo1p5R'
    | 'impulseBarsTo2R'
  >>>,
  horizonMinutes: number
): number[] {
  const uniqueness = unifiedAverageUniquenessWeights(rows, horizonMinutes);
  if (rows.length === 0) return uniqueness;
  const recency = unifiedBoundedRecencyMultipliers(rows);
  const base = uniqueness.map((value, index) => value * (recency[index] ?? 1));
  if (horizonMinutes !== 5) {
    const average = base.reduce((sum, value) => sum + value, 0) / base.length;
    return base.map((value) => value / Math.max(average, Number.EPSILON));
  }
  const raw = rows.map((row, index) => {
    const alignedOpportunity = row.label !== 0
      && row.impulseDefinitionVersion === IMPULSE_LABEL_CONTRACT_VERSION
      && row.impulseLabel === 1
      && row.impulseDirection === row.label
      && (row.impulseStrength === 1
        || row.impulseStrength === 2
        || row.impulseStrength === 3);
    if (!alignedOpportunity) return base[index] ?? 1;
    const tierMultiplier = row.impulseStrength === 3
      && row.impulseTargetRiskReward === 2
      ? 1.18
      : row.impulseStrength === 2
        && row.impulseTargetRiskReward === 1.5
        ? 1.12
        : 1.06;
    const arrival = row.impulseStrength === 3
      ? row.impulseBarsTo2R
      : row.impulseStrength === 2
        ? row.impulseBarsTo1p5R
        : row.impulseBarsTo1R;
    const speedMultiplier = arrival === 1
      ? 1.1
      : arrival === 2
        ? 1.08
        : arrival === 3
          ? 1.05
          : arrival === 4
            ? 1.02
            : 1;
    return Math.max(
      .25,
      Math.min(
        2,
        (base[index] ?? 1) * tierMultiplier * speedMultiplier
      )
    );
  });
  const average = raw.reduce((sum, value) => sum + value, 0) / raw.length;
  return raw.map((value) => value / Math.max(average, Number.EPSILON));
}

export async function stageUnifiedTrainingDataset(
  dataset: UnifiedFetchedMarketDataset,
  trainingSymbolOrHorizon: string | number,
  horizonOrConfig: number | string,
  configOrSpool: string,
  maybeSpoolDirectory?: string
): Promise<StagedUnifiedTrainingDataset> {
  const legacyCall = typeof trainingSymbolOrHorizon === 'number';
  const observed = [...new Set(dataset.rows.map((row) => row.symbol.trim().toUpperCase()))];
  const symbol = (legacyCall ? (observed.length === 1 ? observed[0] : '') : trainingSymbolOrHorizon).trim().toUpperCase();
  const horizonMinutes = legacyCall ? trainingSymbolOrHorizon : horizonOrConfig as number;
  const configFingerprint = legacyCall ? horizonOrConfig as string : configOrSpool;
  const spoolDirectory = legacyCall ? configOrSpool : maybeSpoolDirectory ?? '';
  if (!symbol) throw new Error('UNIFIED_TRAINING_SYMBOL_REQUIRED');
  if (!spoolDirectory) throw new Error('UNIFIED_TRAINING_SPOOL_DIRECTORY_REQUIRED');
  assertUnifiedSymbolAwareDataset(dataset, symbol);
  const classDistribution = unifiedClassDistribution(dataset.rows);
  const lineage = unifiedTrainingDatasetLineage(dataset, horizonMinutes, symbol);
  const fingerprint = unifiedDatasetFingerprint(lineage, configFingerprint);
  const spoolPath = join(spoolDirectory, `${symbol}-${horizonMinutes}m.v8`);
  const temporaryPath = `${spoolPath}.${process.pid}.${randomUUID()}.tmp`;
  // V8's binary serializer avoids constructing a second giant JSON string
  // while the normalized dataset is still resident in memory.
  const serialized = serialize(dataset);
  const spoolSha256 = createHash('sha256').update(serialized).digest('hex');
  await mkdir(spoolDirectory, { recursive: true });
  try {
    await writeFile(temporaryPath, serialized);
    await rename(temporaryPath, spoolPath);
  } catch (error) {
    await rm(temporaryPath, { force: true }).catch(() => undefined);
    throw error;
  }
  return {
    trainingSymbol: symbol,
    horizonMinutes,
    spoolPath,
    spoolSha256,
    samples: dataset.rows.length,
    classDistribution,
    fingerprint,
    lineage
  };
}

export function unifiedTrainingDatasetLineage(
  dataset: UnifiedFetchedMarketDataset,
  horizonMinutes: number,
  trainingSymbol?: string
): UnifiedTrainingDatasetLineage {
  const symbol = trainingSymbol?.trim().toUpperCase()
    || (dataset.rows.length > 0
      && new Set(dataset.rows.map((row) => row.symbol.trim().toUpperCase())).size === 1
      ? dataset.rows[0]!.symbol.trim().toUpperCase()
      : '');
  if (!symbol) throw new Error('UNIFIED_TRAINING_SYMBOL_REQUIRED');
  const executionPlan = dataset.metadata.executionPlan;
  return {
    trainingSymbol: symbol,
    horizonMinutes,
    datasetVersion: dataset.datasetVersion,
    manifestId: dataset.manifestId,
    featureSetVersion: dataset.featureSetVersion,
    costModelVersion: dataset.costModelVersion,
    labelContractVersion: dataset.labelContractVersion,
    featureNames: dataset.featureNames,
    rowCount: dataset.rows.length,
    periodStart: dataset.rows[0]?.timestamp ?? null,
    periodEnd: dataset.rows.at(-1)?.timestamp ?? null,
    ...(executionPlan && typeof executionPlan === 'object'
      && !Array.isArray(executionPlan)
      ? { executionPlan: executionPlan as Record<string, unknown> }
      : {})
  };
}

export async function readStagedUnifiedTrainingDataset(
  spoolPath: string
): Promise<UnifiedFetchedMarketDataset> {
  const restored = deserialize(await readFile(spoolPath)) as unknown;
  if (!restored || typeof restored !== 'object') {
    throw new Error('UNIFIED_STAGED_DATASET_INVALID');
  }
  const dataset = restored as Partial<UnifiedFetchedMarketDataset>;
  if (
    typeof dataset.datasetVersion !== 'string'
    || typeof dataset.manifestId !== 'string'
    || typeof dataset.featureSetVersion !== 'string'
    || typeof dataset.costModelVersion !== 'string'
    || typeof dataset.labelContractVersion !== 'string'
    || !Array.isArray(dataset.featureNames)
    || !Array.isArray(dataset.rows)
    || !dataset.metadata
    || typeof dataset.metadata !== 'object'
    || Array.isArray(dataset.metadata)
  ) {
    throw new Error('UNIFIED_STAGED_DATASET_INVALID');
  }
  const validated = dataset as UnifiedFetchedMarketDataset;
  assertUnifiedSymbolAwareDataset(validated);
  return validated;
}

type UnifiedTrainingHeadResult = UnifiedTrainingResult['horizons'][number];

type UnifiedPreparedTrainingTarget = {
  trainingSymbol: string;
  horizonMinutes: typeof horizons[number];
  staged?: StagedUnifiedTrainingDataset;
  classDistribution?: { sell: number; flat: number; buy: number };
  samples?: number;
  error?: unknown;
  fingerprint?: string;
};

export function unifiedDeferredRemainingHeads(
  prepared: ReadonlyArray<UnifiedPreparedTrainingTarget>,
  currentIndex: number,
  detail: string
): UnifiedTrainingResult['horizons'] {
  return prepared.slice(currentIndex + 1).map((pending) => ({
    trainingSymbol: pending.trainingSymbol,
    horizonMinutes: pending.horizonMinutes,
    status: 'skipped',
    samples: pending.samples,
    detail,
    ...(pending.classDistribution
      ? { classDistribution: pending.classDistribution }
      : {})
  }));
}

export function unifiedAttemptCheckpointEligible(
  attemptFingerprint: string | undefined,
  results: ReadonlyArray<UnifiedTrainingHeadResult>,
  expectedHeads: number
): boolean {
  return Boolean(attemptFingerprint)
    && results.length === expectedHeads
    // A rejected head completed fitting and quality evaluation on this exact
    // immutable dataset, so remembering it prevents repeated holdout peeking.
    // A technical failure did not complete that contract and must remain
    // retryable; otherwise one broken symbol can be suppressed forever by an
    // "unchanged dataset" checkpoint.
    && !results.some((item) => item.status === 'failed')
    && !results.some((item) =>
      item.detail?.startsWith('TRAINING_DEFERRED:')
      || item.detail?.startsWith('UNIFIED_DATASET_BUILD_DEFERRED:')
    );
}

async function fitStagedUnifiedTrainingHead(
  staged: StagedUnifiedTrainingDataset,
  bundleId: string
): Promise<UnifiedTrainingHeadResult> {
  const dataset = await readStagedUnifiedTrainingDataset(staged.spoolPath);
  if (dataset.rows.length !== staged.samples) {
    throw new Error('UNIFIED_STAGED_DATASET_SAMPLE_COUNT_MISMATCH');
  }
  const horizonMinutes = staged.horizonMinutes;
  const trainingSymbol = staged.trainingSymbol.trim().toUpperCase();
  assertUnifiedSymbolAwareDataset(dataset, trainingSymbol);
  const sampleWeights = unifiedFastProfitSampleWeights(
    dataset.rows,
    horizonMinutes
  );
  const evaluationSampleWeights = unifiedAverageUniquenessWeights(
    dataset.rows,
    horizonMinutes
  );
  const runId = `${bundleId}-${horizonMinutes}m`;
  const modelType = `unified_market_${horizonMinutes}m`;
  const response = await postUnifiedTraining({
    run_id: runId,
    bundle_id: bundleId,
    training_symbol: trainingSymbol,
    model_type: modelType,
    algorithm: process.env.UNIFIED_MARKET_TRAINING_ALGORITHM ?? 'lightgbm',
    features: dataset.rows.map((row) => row.features),
    labels: dataset.rows.map((row) => row.label),
    timestamps: dataset.rows.map((row) => row.timestamp),
    symbols: dataset.rows.map((row) => row.symbol),
    returns: dataset.rows.map((row) => row.returnValue),
    returns_long: dataset.rows.map((row) => row.longReturn),
    returns_short: dataset.rows.map((row) => row.shortReturn),
    transaction_costs: dataset.rows.map((row) => row.transactionCost),
    sample_weights: sampleWeights,
    evaluation_sample_weights: evaluationSampleWeights,
    feature_names: dataset.featureNames,
    state_version: UNIFIED_STATE_VERSION,
    dataset_version: dataset.datasetVersion,
    dataset_manifest_id: dataset.manifestId,
    feature_set_version: dataset.featureSetVersion,
    cost_model_version: dataset.costModelVersion,
    code_commit: process.env.CODE_COMMIT ?? 'unknown',
    label_contract: {
      version: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
      costModel: dataset.costModelVersion,
      horizonMinutes,
      fillPolicy: 'next_m1_open_after_decision_v1',
      sampleWeightContract: UNIFIED_SAMPLE_WEIGHT_CONTRACT,
      evaluationSampleWeightContract:
        'average_inverse_label_concurrency_per_symbol_v1',
      instrumentIdentityContract: {
        version: UNIFIED_STATE_VERSION,
        trainingSymbol,
        featureNames: [...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES],
        exactRowMatchRequired: true,
        brokerSecretFields: false
      },
      perSymbolOosRequired: true,
      xauSixDollarTarget: {
        symbol: 'XAUUSD',
        thresholdQuotePrice: 6,
        trainingAuthority: false,
        nonXauValue: null
      },
      fitRecencyContract: {
        version: 'bounded_per_symbol_exponential_recency_v1',
        halfLifeDays: Number.parseFloat(
          process.env.UNIFIED_FIT_RECENCY_HALF_LIFE_DAYS ?? '30'
        ),
        minimumMultiplier: Number.parseFloat(
          process.env.UNIFIED_FIT_RECENCY_MIN_MULTIPLIER ?? '0.85'
        ),
        maximumMultiplier: Number.parseFloat(
          process.env.UNIFIED_FIT_RECENCY_MAX_MULTIPLIER ?? '1.25'
        ),
        evaluationAuthority: false
      },
      ...((dataset.metadata.executionPlan
        && typeof dataset.metadata.executionPlan === 'object')
        ? dataset.metadata.executionPlan as Record<string, unknown>
        : {})
    },
    purge_bars: horizonMinutes,
    embargo_bars: horizonMinutes,
    purge_gap_samples: horizonMinutes * 2,
    transaction_cost_bps: 0
  });
  const training = response.body;
  if (response.statusCode < 200 || response.statusCode >= 300) {
    const detail = typeof training?.detail === 'string'
      ? training.detail
      : training?.detail === undefined
        ? 'UNKNOWN'
        : JSON.stringify(training.detail);
    throw new Error(`UNIFIED_TRAINING_HTTP_${response.statusCode}:${detail}`);
  }
  const status = training?.status;
  if (status !== 'trained' && status !== 'rejected') {
    throw new Error('UNIFIED_TRAINING_STATUS_INVALID');
  }
  const qualityGateReasons = qualityGateReasonsFromMetadata(
    training?.metadata
  );
  return {
    trainingSymbol,
    horizonMinutes,
    status,
    samples: staged.samples,
    version: training?.model_version,
    metrics: training?.metrics,
    detail: status === 'trained'
      ? 'SHARED_STATE_HEAD_TRAINED_SHADOW_ONLY'
      : 'HEAD_REJECTED_BY_QUALITY_GATE',
    classDistribution: staged.classDistribution,
    ...(qualityGateReasons.length > 0 ? { qualityGateReasons } : {})
  };
}

export async function runUnifiedMarketTraining(
  force = false,
  onTrainingStart?: () => void | Promise<void>
): Promise<UnifiedTrainingResult> {
  if (!truthy('UNIFIED_MARKET_TRAINING_ENABLED', true)) return { component: 'unified_market_bundle', status: 'skipped', detail: 'UNIFIED_MARKET_TRAINING_DISABLED', horizons: [] };
  if (!force && !truthy('UNIFIED_MARKET_TRAINING_AUTO_RUN', true)) return { component: 'unified_market_bundle', status: 'skipped', detail: 'UNIFIED_MARKET_TRAINING_AUTO_RUN_DISABLED', horizons: [] };
  if (running) return { component: 'unified_market_bundle', status: 'skipped', detail: 'UNIFIED_MARKET_TRAINING_ALREADY_RUNNING', horizons: [] };
  if (!force && Date.now() < nextRunAt) return { component: 'unified_market_bundle', status: 'skipped', detail: 'UNIFIED_MARKET_TRAINING_INTERVAL_NOT_REACHED', horizons: [] };
  running = true;
  const interval = Math.max(1_800, Number.parseInt(process.env.UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS ?? '3600', 10) || 3_600) * 1_000;
  const retryInterval = Math.max(300, Number.parseInt(process.env.UNIFIED_MARKET_TRAINING_RETRY_SECONDS ?? '900', 10) || 900) * 1_000;
  const maximumRetryInterval = Math.max(
    retryInterval,
    Math.min(
      21_600,
      Number.parseInt(
        process.env.UNIFIED_MARKET_TRAINING_RETRY_MAX_SECONDS ?? '7200',
        10
      ) || 7_200
    ) * 1_000
  );
  const minimum = Math.max(500, Number.parseInt(process.env.UNIFIED_MARKET_MIN_TRAINING_SAMPLES ?? '2000', 10) || 2_000);
  const limit = Math.max(minimum, Math.min(50_000, Number.parseInt(process.env.UNIFIED_MARKET_DATASET_LIMIT ?? '30000', 10) || 30_000));
  const trainingSymbols = unifiedTrainingSymbols();
  if (trainingSymbols.length === 0) return { component: 'unified_market_bundle', status: 'failed', detail: 'UNIFIED_TRAINING_SYMBOLS_EMPTY', horizons: [] };
  const results: UnifiedTrainingResult['horizons'] = [];
  const attemptId = `${new Date().toISOString().replace(/[-:.TZ]/g, '')}-${randomUUID().slice(0, 8)}`;
  const bundleId = `unified-per-symbol-${attemptId}`;
  const bundleIds = Object.fromEntries(trainingSymbols.map((symbol) => [
    symbol,
    `unified-${symbol.toLowerCase()}-${attemptId}`
  ]));
  const configFingerprint = unifiedTrainingConfigFingerprint(minimum, limit);
  const prepared: UnifiedPreparedTrainingTarget[] = [];
  let attemptFingerprint: string | undefined;
  let completed = false;
  let spoolDirectory: string | null = null;
  try {
    spoolDirectory = await mkdtemp(join(tmpdir(), 'forex-ai-unified-'));
    // Stage one immutable head at a time. Only its lightweight fingerprint,
    // sample counts and spool path survive the iteration. This preserves the
    // bundle-wide unchanged guard without retaining three feature matrices.
    const trainingTargets = trainingSymbols.flatMap((trainingSymbol) =>
      horizons.map((horizonMinutes) => ({ trainingSymbol, horizonMinutes }))
    );
    for (let targetIndex = 0; targetIndex < trainingTargets.length; targetIndex += 1) {
      const { trainingSymbol, horizonMinutes } = trainingTargets[targetIndex]!;
      try {
        const dataset = await fetchUnifiedMarketDataset(horizonMinutes, limit, trainingSymbol);
        const staged = await stageUnifiedTrainingDataset(
          dataset,
          trainingSymbol,
          horizonMinutes,
          configFingerprint,
          spoolDirectory
        );
        prepared.push({
          trainingSymbol,
          horizonMinutes,
          staged,
          samples: staged.samples,
          classDistribution: staged.classDistribution,
          fingerprint: staged.fingerprint
        });
      } catch (error) {
        if (isUnifiedDatasetTransportFailure(error)) {
          const deferredReason = isUnifiedDatasetBuildTimeout(error)
            ? 'TIMEOUT'
            : 'TRANSPORT';
          const deferred = new Error(
            `UNIFIED_DATASET_BUILD_DEFERRED:${deferredReason}`,
            { cause: error }
          );
          prepared.push({ trainingSymbol, horizonMinutes, error: deferred });
          // A lost/timed-out HTTP client does not cancel the CPU-bound Nest
          // build. Do not launch the remaining horizons into the same API.
          for (const pending of trainingTargets.slice(targetIndex + 1)) {
            prepared.push({
              trainingSymbol: pending.trainingSymbol,
              horizonMinutes: pending.horizonMinutes,
              error: new Error(
                `UNIFIED_DATASET_BUILD_DEFERRED:EARLIER_${deferredReason}`,
                { cause: error }
              )
            });
          }
          break;
        }
        prepared.push({ trainingSymbol, horizonMinutes, error });
      }
    }

    if (prepared.every((item) => item.staged && item.fingerprint)) {
      const datasetFingerprints = prepared.map((item) => ({
        trainingSymbol: item.trainingSymbol,
        horizonMinutes: item.horizonMinutes,
        fingerprint: item.fingerprint!
      }));
      attemptFingerprint = unifiedTrainingAttemptFingerprint(
        datasetFingerprints,
        configFingerprint
      );
      const previous = await readUnifiedTrainingAttemptCheckpoint();
      if (
        !force
        && unifiedTrainingCheckpointMatches(
          previous,
          attemptFingerprint,
          configFingerprint
        )
      ) {
        nextRunAt = Date.now() + interval;
        consecutiveFailedAttempts = 0;
        completed = true;
        return {
          component: 'unified_market_bundle',
          status: 'skipped',
          detail: 'UNCHANGED_DATASET_AND_TRAINING_CONFIG',
          horizons: prepared.map((item) => ({
            trainingSymbol: item.trainingSymbol,
            horizonMinutes: item.horizonMinutes,
            status: 'skipped',
            samples: item.samples,
            detail: 'UNCHANGED_DATASET_AND_TRAINING_CONFIG',
            classDistribution: item.classDistribution
          })),
          bundleId: previous?.bundleId,
          bundleIds,
          attemptFingerprint,
          configFingerprint
        };
      }
    }

    if (prepared.some((item) =>
      item.staged && (item.samples ?? 0) >= minimum)) {
      await onTrainingStart?.();
    }

    for (let preparedIndex = 0; preparedIndex < prepared.length; preparedIndex += 1) {
      const item = prepared[preparedIndex]!;
      const { trainingSymbol, horizonMinutes, staged, classDistribution } = item;
      if (!staged) {
        const detail = item.error instanceof Error
          ? item.error.message
          : 'UNIFIED_DATASET_LOADING_ERROR';
        results.push({
          trainingSymbol,
          horizonMinutes,
          status: detail.startsWith('UNIFIED_DATASET_BUILD_DEFERRED:')
            ? 'skipped'
            : 'failed',
          detail
        });
        continue;
      }
      try {
        if (staged.samples < minimum) {
          results.push({
            trainingSymbol,
            horizonMinutes,
            status: 'skipped',
            samples: staged.samples,
            detail: 'INSUFFICIENT_UNIFIED_SAMPLES',
            classDistribution
          });
          continue;
        }
        results.push(await fitStagedUnifiedTrainingHead(staged, bundleIds[trainingSymbol]!));
      } catch (error) {
        const deferred = isTrainingDeferredError(error);
        results.push({
          trainingSymbol,
          horizonMinutes,
          status: deferred ? 'skipped' : 'failed',
          samples: staged.samples,
          detail: deferred
            ? trainingDeferredDetail(error)
            : error instanceof Error
              ? error.message
              : 'UNIFIED_HEAD_TRAINING_ERROR',
          ...(classDistribution ? { classDistribution } : {})
        });
        if (deferred) {
          // The trainer lock/resource guard is process-wide. Once one head is
          // deferred, no later symbol/head in this coordinated attempt was
          // evaluated. Materialize every remaining target as deferred so the
          // bundle cannot look complete or become an unchanged checkpoint.
          results.push(...unifiedDeferredRemainingHeads(
            prepared,
            preparedIndex,
            trainingDeferredDetail(error)
          ));
          break;
        }
      } finally {
        // Remove each completed head immediately; the directory-level cleanup
        // below remains the crash/error safety net for pending heads.
        await rm(staged.spoolPath, { force: true }).catch(() => undefined);
      }
    }
    const trained = results.filter((item) => item.status === 'trained');
    const expectedHeads = trainingSymbols.length * horizons.length;
    const deferred = results.some((item) =>
      item.detail?.startsWith('TRAINING_DEFERRED:')
      || item.detail?.startsWith('UNIFIED_DATASET_BUILD_DEFERRED:')
    );
    const hasFailedHead = results.some((item) => item.status === 'failed');
    const status = hasFailedHead
      ? 'failed'
      : deferred
        ? 'skipped'
        : aggregateTrainingHeadStatus(results, expectedHeads);
    const detail = hasFailedHead
      ? 'BUNDLE_TRAINING_FAILED'
      : deferred
      ? 'BUNDLE_TRAINING_DEFERRED'
      : status === 'trained'
      ? 'ALL_SHARED_HORIZON_HEADS_TRAINED_SHADOW_ONLY'
      : status === 'rejected'
        ? 'BUNDLE_NOT_PROMOTED_UNTIL_ALL_HEADS_PASS'
        : status === 'skipped'
          ? 'BUNDLE_TRAINING_SKIPPED'
          : 'BUNDLE_TRAINING_FAILED';
    const output: UnifiedTrainingResult = {
      component: 'unified_market_bundle',
      status,
      detail,
      horizons: results,
      bundleId,
      bundleIds,
      attemptFingerprint,
      configFingerprint,
      bundleVersion: trained
        .map((item) => item.version ?? '')
        .filter(Boolean)
        .join('|') || undefined
    };
    // A rejected quality evaluation is still an evaluation of this exact
    // immutable evidence. Remember it as well as a successful fit so a
    // 30-minute timer cannot manufacture repeated holdout evidence. A trainer
    // resource deferral or technical failure is excluded because the complete
    // fit/evaluation contract was not satisfied and must remain retryable.
    if (attemptFingerprint && unifiedAttemptCheckpointEligible(
      attemptFingerprint,
      results,
      expectedHeads
    )) {
      try {
        await writeUnifiedTrainingAttemptCheckpoint({
          schemaVersion: 'unified-market-attempt-checkpoint-v2',
          attemptFingerprint,
          configFingerprint,
          datasets: Object.fromEntries(
            prepared.map((item) => [
              `${item.trainingSymbol}:${item.horizonMinutes}`,
              item.fingerprint ?? 'unavailable'
            ])
          ),
          bundleId,
          attemptedAt: new Date().toISOString(),
          outcome: output.status,
          headStatuses: Object.fromEntries(
            results.map((item) => [
              `${item.trainingSymbol}:${item.horizonMinutes}`,
              item.status
            ])
          )
        });
      } catch (error) {
        // Observability/checkpoint storage must never rewrite the actual model
        // outcome. Failing open here means the next automatic cycle may retry,
        // which is safer than incorrectly suppressing a changed dataset.
        console.warn(JSON.stringify({
          service: 'workers',
          event: 'unified_market_attempt_checkpoint_failed',
          error: error instanceof Error
            ? error.message
            : 'UNIFIED_MARKET_ATTEMPT_CHECKPOINT_ERROR'
        }));
      }
    }
    if (output.status === 'failed' || deferred) {
      consecutiveFailedAttempts += 1;
      nextRunAt = Date.now() + unifiedTrainingRetryDelayMs(
        retryInterval,
        consecutiveFailedAttempts,
        maximumRetryInterval
      );
    } else {
      consecutiveFailedAttempts = 0;
      nextRunAt = Date.now() + interval;
    }
    completed = true;
    return output;
  } finally {
    if (spoolDirectory) {
      await rm(spoolDirectory, { recursive: true, force: true }).catch(
        () => undefined
      );
    }
    if (!completed) {
      consecutiveFailedAttempts += 1;
      nextRunAt = Date.now() + unifiedTrainingRetryDelayMs(
        retryInterval,
        consecutiveFailedAttempts,
        maximumRetryInterval
      );
    }
    running = false;
  }
}
