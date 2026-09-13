import { createHash, randomUUID } from 'node:crypto';
import {
  mkdir,
  open,
  readFile,
  rename,
  stat,
  unlink,
  utimes,
  writeFile
} from 'node:fs/promises';
import { dirname } from 'node:path';
import {
  checkMarketDataBackfillDiskFloor,
  marketDataBackfillReportPath,
  marketDataBackfillTargetBars,
  marketDataBackfillTimeframes,
  type MarketDataBackfillDiskStatus
} from './market-data-backfill';
import {
  BROKER_METADATA_VERSION,
  MARKET_SYMBOLS,
  normalizeMt5Candles,
  syncMt5BrokerMetadata
} from './mt5-market-data';

export const MARKET_DATA_DEEP_BACKFILL_SCHEMA = 'market-data-deep-backfill-v2' as const;
export const MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT =
  'mt5-closed-bars-backward-timestamp-cursor-v1' as const;
export const TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT =
  'technical-feature-rebuild-slice-v1' as const;

type BackfillTimeframe = typeof marketDataBackfillTimeframes[number];

export type MarketDataDeepBackfillStream = {
  symbol: string;
  timeframe: BackfillTimeframe;
  targetBars: number;
  pageSize: number;
  phase: 'candles' | 'features' | 'complete';
  nextStartPosition: number;
  pagesFetched: number;
  sourceRowsFetched: number;
  acceptedRows: number;
  candlesUpserted: number;
  candlesUpdated: number;
  featureRows: number;
  featureChunks: number;
  featureContractVersion: typeof TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT;
  featureRangeStartAt: string | null;
  featureRangeEndAt: string | null;
  featureCursorAt: string | null;
  featureCandlesTarget: number;
  featureCandlesProcessed: number;
  featurePages: number;
  oldestAcceptedAt: string | null;
  newestAcceptedAt: string | null;
  brokerExhausted: boolean;
  featureRebuildSkipped?: string;
  lastError: string | null;
};

export type MarketDataDeepBackfillSnapshot = {
  schemaVersion: typeof MARKET_DATA_DEEP_BACKFILL_SCHEMA;
  sourceContract: typeof MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT;
  status: 'partial' | 'complete' | 'blocked' | 'failed';
  runId: string;
  startedAt: string;
  updatedAt: string;
  completedAt: string | null;
  executionAuthority: false;
  config: {
    fingerprint: string;
    symbols: string[];
    timeframes: BackfillTimeframe[];
    pageSize: number;
    targetBars: Record<BackfillTimeframe, number>;
  };
  streams: MarketDataDeepBackfillStream[];
  summary: {
    streams: number;
    completedStreams: number;
    pagesFetched: number;
    sourceRowsFetched: number;
    acceptedRows: number;
    candlesUpserted: number;
    candlesUpdated: number;
    featureRows: number;
  };
  brokerMetadata: {
    version: string;
    inserted: number;
    error?: string;
    synchronizedAt: string;
  } | null;
  diskGuard?: MarketDataBackfillDiskStatus;
  lastError: {
    at: string;
    symbol: string | null;
    timeframe: string | null;
    phase: string;
    message: string;
  } | null;
};

export type MarketDataDeepBackfillRunResult = {
  outcome: 'updated' | 'not_due' | 'locked' | 'blocked';
  pagesProcessed: number;
  featureRebuilds: number;
  snapshot: MarketDataDeepBackfillSnapshot | null;
  snapshotPath: string;
};

export type MarketDataDeepBackfillRunOptions = {
  environment?: NodeJS.ProcessEnv;
  maxPages?: number;
  now?: () => Date;
  snapshotPath?: string;
  onCheckpoint?: (snapshot: MarketDataDeepBackfillSnapshot) => void | Promise<void>;
  dependencies?: Partial<MarketDataDeepBackfillDependencies>;
};

type ApiEnvelope = {
  success?: boolean;
  data?: Record<string, unknown>;
  error?: string | null;
};

type MarketDataDeepBackfillDependencies = {
  fetcher: typeof fetch;
  diskGuard: (
    environment?: NodeJS.ProcessEnv
  ) => Promise<MarketDataBackfillDiskStatus>;
  syncMetadata: (input: {
    engineBase: string;
    apiBase: string;
    internalSecret: string;
    timeoutMs: number;
  }) => Promise<{ inserted: number; error?: string }>;
};

type BackfillPlan = MarketDataDeepBackfillSnapshot['config'];

const projectReportPath = (environment: NodeJS.ProcessEnv): string =>
  marketDataBackfillReportPath(environment);
const apiBase = (environment: NodeJS.ProcessEnv): string =>
  (environment.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const engineBase = (environment: NodeJS.ProcessEnv): string =>
  (environment.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (environment: NodeJS.ProcessEnv): string =>
  environment.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const boundedInteger = (
  raw: string | undefined,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseInt(raw ?? '', 10);
  return Math.max(
    minimum,
    Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback)
  );
};
const distinctList = (value: string | undefined, fallback: readonly string[]): string[] =>
  (value ?? fallback.join(','))
    .split(',')
    .map((item) => item.trim().toUpperCase())
    .filter((item, index, values) => item && values.indexOf(item) === index);
const finiteCount = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? Math.max(0, value) : 0;
const exactCount = (value: unknown): number | null =>
  typeof value === 'number'
    && Number.isFinite(value)
    && Number.isInteger(value)
    && value >= 0
    ? value
    : null;
const exactIso = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const milliseconds = Date.parse(value);
  return Number.isFinite(milliseconds) ? new Date(milliseconds).toISOString() : null;
};

export type TechnicalFeatureRebuildSlice = {
  contractVersion: typeof TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT;
  symbol: string;
  timeframe: string;
  historyLimit: number;
  pageLimit: number;
  rangeStartTimestamp: string | null;
  rangeEndTimestamp: string | null;
  requestCursorTimestamp: string | null;
  nextCursorTimestamp: string | null;
  candlesTarget: number;
  processedCandles: number;
  candlesRead: number;
  featureRows: number;
  chunksWritten: number;
  complete: boolean;
  skipped?: string;
};

/** Strictly validate the API acknowledgement before advancing a durable cursor. */
export function validateTechnicalFeatureRebuildSlice(
  value: Record<string, unknown>,
  stream: MarketDataDeepBackfillStream
): TechnicalFeatureRebuildSlice {
  const historyLimit = exactCount(value.historyLimit);
  const pageLimit = exactCount(value.pageLimit);
  const candlesTarget = exactCount(value.candlesTarget);
  const processedCandles = exactCount(value.processedCandles);
  const candlesRead = exactCount(value.candlesRead);
  const featureRows = exactCount(value.featureRows);
  const chunksWritten = exactCount(value.chunksWritten);
  const complete = value.complete;
  if (
    value.contractVersion !== TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT
    || value.symbol !== stream.symbol
    || value.timeframe !== stream.timeframe
    || historyLimit !== stream.targetBars
    || pageLimit === null || pageLimit < 100 || pageLimit > stream.pageSize
    || candlesTarget === null || candlesTarget > stream.targetBars
    || processedCandles === null
    || candlesRead === null || candlesRead > pageLimit
    || featureRows === null || featureRows !== candlesRead
    || chunksWritten === null
    || typeof complete !== 'boolean'
  ) throw new Error('TECHNICAL_FEATURE_REBUILD_RESPONSE_CONTRACT_INVALID');

  const skipped = typeof value.skipped === 'string' ? value.skipped : undefined;
  if (candlesTarget === 0) {
    if (
      complete !== true
      || processedCandles !== 0
      || candlesRead !== 0
      || featureRows !== 0
      || value.rangeStartTimestamp !== null
      || value.rangeEndTimestamp !== null
      || value.requestCursorTimestamp !== null
      || value.nextCursorTimestamp !== null
      || (skipped !== undefined
        && !(stream.timeframe === 'M1' && skipped === 'M1_FEATURES_SKIPPED'))
    ) throw new Error('TECHNICAL_FEATURE_REBUILD_EMPTY_RESPONSE_INVALID');
    return {
      contractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
      symbol: stream.symbol,
      timeframe: stream.timeframe,
      historyLimit,
      pageLimit,
      rangeStartTimestamp: null,
      rangeEndTimestamp: null,
      requestCursorTimestamp: null,
      nextCursorTimestamp: null,
      candlesTarget,
      processedCandles,
      candlesRead,
      featureRows,
      chunksWritten,
      complete,
      ...(skipped ? { skipped } : {})
    };
  }

  const rangeStartTimestamp = exactIso(value.rangeStartTimestamp);
  const rangeEndTimestamp = exactIso(value.rangeEndTimestamp);
  const requestCursorTimestamp = value.requestCursorTimestamp === null
    ? null
    : exactIso(value.requestCursorTimestamp);
  const nextCursorTimestamp = exactIso(value.nextCursorTimestamp);
  if (
    rangeStartTimestamp === null
    || rangeEndTimestamp === null
    || nextCursorTimestamp === null
    || Date.parse(rangeStartTimestamp) > Date.parse(rangeEndTimestamp)
    || Date.parse(nextCursorTimestamp) < Date.parse(rangeStartTimestamp)
    || Date.parse(nextCursorTimestamp) > Date.parse(rangeEndTimestamp)
    || requestCursorTimestamp !== stream.featureCursorAt
    || (stream.featureRangeStartAt !== null
      && rangeStartTimestamp !== stream.featureRangeStartAt)
    || (stream.featureRangeEndAt !== null
      && rangeEndTimestamp !== stream.featureRangeEndAt)
    || (stream.featureCandlesTarget > 0
      && candlesTarget !== stream.featureCandlesTarget)
    || processedCandles !== stream.featureCandlesProcessed + candlesRead
    || (stream.featureCursorAt === null
      ? Date.parse(nextCursorTimestamp) < Date.parse(rangeStartTimestamp)
      : Date.parse(nextCursorTimestamp) <= Date.parse(stream.featureCursorAt))
  ) throw new Error('TECHNICAL_FEATURE_REBUILD_CURSOR_CONTRACT_INVALID');
  if (
    (complete && (
      processedCandles !== candlesTarget
      || nextCursorTimestamp !== rangeEndTimestamp
    ))
    || (!complete && (
      candlesRead === 0
      || processedCandles >= candlesTarget
    ))
  ) throw new Error('TECHNICAL_FEATURE_REBUILD_COMPLETION_CONTRACT_INVALID');

  return {
    contractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
    symbol: stream.symbol,
    timeframe: stream.timeframe,
    historyLimit,
    pageLimit,
    rangeStartTimestamp,
    rangeEndTimestamp,
    requestCursorTimestamp,
    nextCursorTimestamp,
    candlesTarget,
    processedCandles,
    candlesRead,
    featureRows,
    chunksWritten,
    complete,
    ...(skipped ? { skipped } : {})
  };
}

export function marketDataDeepBackfillMaxPagesPerCycle(
  environment: NodeJS.ProcessEnv = process.env
): number {
  return boundedInteger(
    environment.MARKET_DATA_BACKFILL_MAX_PAGES_PER_CYCLE,
    2,
    1,
    20
  );
}

export function marketDataDeepBackfillPollSeconds(
  environment: NodeJS.ProcessEnv = process.env
): number {
  return boundedInteger(
    environment.MARKET_DATA_BACKFILL_POLL_SECONDS,
    900,
    300,
    86_400
  );
}

export function marketDataDeepBackfillPlan(
  environment: NodeJS.ProcessEnv = process.env
): BackfillPlan {
  const symbols = distinctList(
    environment.MARKET_DATA_BACKFILL_SYMBOLS,
    distinctList(environment.MARKET_DATA_SYMBOLS, MARKET_SYMBOLS)
  ).filter((symbol) => MARKET_SYMBOLS.includes(symbol as typeof MARKET_SYMBOLS[number]));
  const timeframes = distinctList(
    environment.MARKET_DATA_BACKFILL_TIMEFRAMES,
    distinctList(environment.MARKET_DATA_TIMEFRAMES, marketDataBackfillTimeframes)
  ).filter((timeframe): timeframe is BackfillTimeframe =>
    marketDataBackfillTimeframes.includes(timeframe as BackfillTimeframe)
  );
  const pageSize = boundedInteger(
    environment.MARKET_DATA_BACKFILL_CHUNK_BARS,
    2_000,
    100,
    5_000
  );
  const targetBars = Object.fromEntries(
    marketDataBackfillTimeframes.map((timeframe) => [
      timeframe,
      marketDataBackfillTargetBars(timeframe, environment)
    ])
  ) as Record<BackfillTimeframe, number>;
  const fingerprint = createHash('sha256').update(JSON.stringify({
    schemaVersion: MARKET_DATA_DEEP_BACKFILL_SCHEMA,
    sourceContract: MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT,
    brokerMetadataVersion: BROKER_METADATA_VERSION,
    symbols,
    timeframes,
    pageSize,
    targetBars: Object.fromEntries(timeframes.map((timeframe) => [
      timeframe,
      targetBars[timeframe]
    ])),
    featureContract: 'deferred-stream-rebuild-after-candle-coverage-v1'
  })).digest('hex');
  return { fingerprint, symbols, timeframes, pageSize, targetBars };
}

const summarize = (
  streams: readonly MarketDataDeepBackfillStream[]
): MarketDataDeepBackfillSnapshot['summary'] => ({
  streams: streams.length,
  completedStreams: streams.filter((stream) => stream.phase === 'complete').length,
  pagesFetched: streams.reduce((sum, stream) => sum + stream.pagesFetched, 0),
  sourceRowsFetched: streams.reduce((sum, stream) => sum + stream.sourceRowsFetched, 0),
  acceptedRows: streams.reduce((sum, stream) => sum + stream.acceptedRows, 0),
  candlesUpserted: streams.reduce((sum, stream) => sum + stream.candlesUpserted, 0),
  candlesUpdated: streams.reduce((sum, stream) => sum + stream.candlesUpdated, 0),
  featureRows: streams.reduce((sum, stream) => sum + stream.featureRows, 0)
});

const createSnapshot = (
  plan: BackfillPlan,
  now: Date
): MarketDataDeepBackfillSnapshot => {
  const streams = plan.symbols.flatMap((symbol) => plan.timeframes.map((timeframe) => ({
    symbol,
    timeframe,
    targetBars: plan.targetBars[timeframe],
    pageSize: Math.min(plan.pageSize, plan.targetBars[timeframe]),
    phase: 'candles' as const,
    nextStartPosition: 0,
    pagesFetched: 0,
    sourceRowsFetched: 0,
    acceptedRows: 0,
    candlesUpserted: 0,
    candlesUpdated: 0,
    featureRows: 0,
    featureChunks: 0,
    featureContractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
    featureRangeStartAt: null,
    featureRangeEndAt: null,
    featureCursorAt: null,
    featureCandlesTarget: 0,
    featureCandlesProcessed: 0,
    featurePages: 0,
    oldestAcceptedAt: null,
    newestAcceptedAt: null,
    brokerExhausted: false,
    lastError: null
  })));
  return {
    schemaVersion: MARKET_DATA_DEEP_BACKFILL_SCHEMA,
    sourceContract: MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT,
    status: 'partial',
    runId: randomUUID(),
    startedAt: now.toISOString(),
    updatedAt: now.toISOString(),
    completedAt: null,
    executionAuthority: false,
    config: plan,
    streams,
    summary: summarize(streams),
    brokerMetadata: null,
    lastError: null
  };
};

const isSnapshot = (value: unknown): value is MarketDataDeepBackfillSnapshot => {
  if (!value || typeof value !== 'object') return false;
  const candidate = value as Partial<MarketDataDeepBackfillSnapshot>;
  return candidate.schemaVersion === MARKET_DATA_DEEP_BACKFILL_SCHEMA
    && candidate.sourceContract === MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT
    && candidate.executionAuthority === false
    && typeof candidate.config?.fingerprint === 'string'
    && Array.isArray(candidate.streams);
};

export async function readMarketDataDeepBackfillSnapshot(
  path = projectReportPath(process.env)
): Promise<MarketDataDeepBackfillSnapshot | null> {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as unknown;
    if (!isSnapshot(parsed)) return null;
    // Backwards-compatible in-place migration for v2 snapshots created before
    // the resumable feature sub-contract was introduced. Candle cursors remain
    // valid; only missing feature-page state is initialized.
    for (const stream of parsed.streams) {
      stream.featureContractVersion = TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT;
      stream.featureRangeStartAt = typeof stream.featureRangeStartAt === 'string'
        ? stream.featureRangeStartAt
        : null;
      stream.featureRangeEndAt = typeof stream.featureRangeEndAt === 'string'
        ? stream.featureRangeEndAt
        : null;
      stream.featureCursorAt = typeof stream.featureCursorAt === 'string'
        ? stream.featureCursorAt
        : null;
      stream.featureCandlesTarget = finiteCount(stream.featureCandlesTarget);
      stream.featureCandlesProcessed = finiteCount(stream.featureCandlesProcessed);
      stream.featurePages = finiteCount(stream.featurePages);
    }
    return parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
}

const RETRYABLE_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);

async function atomicReplace(source: string, destination: string): Promise<void> {
  for (let attempt = 0; attempt < 9; attempt += 1) {
    try {
      await rename(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (!RETRYABLE_RENAME_ERRORS.has(code) || attempt === 8) throw error;
      await new Promise((resolveWait) => setTimeout(
        resolveWait,
        Math.min(1_000, 25 * (2 ** attempt))
      ));
    }
  }
}

export async function writeMarketDataDeepBackfillSnapshot(
  snapshot: MarketDataDeepBackfillSnapshot,
  path = projectReportPath(process.env)
): Promise<string> {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${process.pid}.${Date.now()}.${randomUUID()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, {
    encoding: 'utf8',
    flag: 'wx'
  });
  try {
    await atomicReplace(temporary, path);
  } finally {
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
  return path;
}

type LockHandle = { path: string; token: string };
const lockStaleMs = 30 * 60_000;

const lockTimestamp = async (path: string): Promise<number> => {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as { heartbeatAt?: string };
    const timestamp = Date.parse(parsed.heartbeatAt ?? '');
    if (Number.isFinite(timestamp)) return timestamp;
  } catch {
    // Fall back to the file timestamp for a torn legacy lock.
  }
  return (await stat(path)).mtimeMs;
};

const acquireLock = async (snapshotPath: string, now: Date): Promise<LockHandle | null> => {
  const path = `${snapshotPath}.lock`;
  await mkdir(dirname(path), { recursive: true });
  const token = randomUUID();
  const record = JSON.stringify({ token, pid: process.pid, heartbeatAt: now.toISOString() });
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const handle = await open(path, 'wx');
      try { await handle.writeFile(record, 'utf8'); } finally { await handle.close(); }
      return { path, token };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      const age = now.getTime() - await lockTimestamp(path);
      if (age <= lockStaleMs || attempt > 0) return null;
      const checkedAge = now.getTime() - await lockTimestamp(path);
      if (checkedAge <= lockStaleMs) return null;
      await unlink(path).catch((unlinkError: NodeJS.ErrnoException) => {
        if (unlinkError.code !== 'ENOENT') throw unlinkError;
      });
    }
  }
  return null;
};

const touchLock = async (lock: LockHandle, now: Date): Promise<void> => {
  const parsed = JSON.parse(await readFile(lock.path, 'utf8')) as { token?: string };
  if (parsed.token !== lock.token) throw new Error('MARKET_DATA_DEEP_BACKFILL_LOCK_LOST');
  await writeFile(lock.path, JSON.stringify({
    token: lock.token,
    pid: process.pid,
    heartbeatAt: now.toISOString()
  }), 'utf8');
  await utimes(lock.path, now, now);
};

const releaseLock = async (lock: LockHandle): Promise<void> => {
  try {
    const parsed = JSON.parse(await readFile(lock.path, 'utf8')) as { token?: string };
    if (parsed.token === lock.token) await unlink(lock.path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
};

const checkpoint = async (
  snapshot: MarketDataDeepBackfillSnapshot,
  path: string,
  now: () => Date,
  onCheckpoint?: MarketDataDeepBackfillRunOptions['onCheckpoint']
): Promise<void> => {
  snapshot.updatedAt = now().toISOString();
  snapshot.summary = summarize(snapshot.streams);
  await writeMarketDataDeepBackfillSnapshot(snapshot, path);
  await onCheckpoint?.(snapshot);
};

const postResearch = async (
  path: string,
  body: Record<string, unknown>,
  environment: NodeJS.ProcessEnv,
  timeoutMs: number,
  fetcher: typeof fetch
): Promise<Record<string, unknown>> => {
  const response = await fetcher(`${apiBase(environment)}/v1${path}`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-internal-secret': internalSecret(environment)
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs)
  });
  const payload = await response.json().catch(() => null) as ApiEnvelope | null;
  if (!response.ok || payload?.success !== true || !payload.data) {
    throw new Error(payload?.error ?? `API_HTTP_${response.status}`);
  }
  return payload.data;
};

const markFailure = (
  snapshot: MarketDataDeepBackfillSnapshot,
  stream: MarketDataDeepBackfillStream | null,
  phase: string,
  message: string,
  now: Date
): void => {
  snapshot.status = 'failed';
  snapshot.lastError = {
    at: now.toISOString(),
    symbol: stream?.symbol ?? null,
    timeframe: stream?.timeframe ?? null,
    phase,
    message
  };
  if (stream) stream.lastError = message;
};

const resetFeatureCheckpoint = (
  stream: MarketDataDeepBackfillStream
): void => {
  stream.featureContractVersion = TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT;
  stream.featureRangeStartAt = null;
  stream.featureRangeEndAt = null;
  stream.featureCursorAt = null;
  stream.featureCandlesTarget = 0;
  stream.featureCandlesProcessed = 0;
  stream.featurePages = 0;
  stream.featureRows = 0;
  stream.featureChunks = 0;
  delete stream.featureRebuildSkipped;
};

const featureRangeDrift = (message: string): boolean => [
  'TECHNICAL_FEATURE_REBUILD_TARGET_CHANGED',
  'TECHNICAL_FEATURE_REBUILD_CURSOR_COUNT_MISMATCH',
  'TECHNICAL_FEATURE_REBUILD_RANGE_EXCEEDS_HISTORY_LIMIT',
  'TECHNICAL_FEATURE_REBUILD_NO_PROGRESS'
].some((reason) => message.includes(reason));

/**
 * Persist a bounded, strictly backward slice of broker history.
 *
 * `start_pos` moves when fresh bars arrive. The durable timestamp cursor
 * removes overlap at every restart, while the unique Mongo index makes a
 * repeated page harmless. Feature rebuild is a separate single operation, so
 * a scheduled turn never combines a large rebuild with its page budget.
 */
export async function runMarketDataDeepBackfillSlice(
  options: MarketDataDeepBackfillRunOptions = {}
): Promise<MarketDataDeepBackfillRunResult> {
  const environment = options.environment ?? process.env;
  const now = options.now ?? (() => new Date());
  const snapshotPath = options.snapshotPath ?? projectReportPath(environment);
  const maximumPages = options.maxPages === undefined
    ? marketDataDeepBackfillMaxPagesPerCycle(environment)
    : Math.max(1, Math.min(100, Math.floor(options.maxPages)));
  const dependencies: MarketDataDeepBackfillDependencies = {
    fetcher: options.dependencies?.fetcher ?? fetch,
    diskGuard: options.dependencies?.diskGuard ?? checkMarketDataBackfillDiskFloor,
    syncMetadata: options.dependencies?.syncMetadata ?? syncMt5BrokerMetadata
  };
  const plan = marketDataDeepBackfillPlan(environment);
  if (!plan.symbols.length || !plan.timeframes.length) {
    throw new Error('MARKET_DATA_DEEP_BACKFILL_PLAN_EMPTY');
  }
  const lock = await acquireLock(snapshotPath, now());
  if (!lock) {
    return {
      outcome: 'locked',
      pagesProcessed: 0,
      featureRebuilds: 0,
      snapshot: await readMarketDataDeepBackfillSnapshot(snapshotPath),
      snapshotPath
    };
  }

  let snapshot: MarketDataDeepBackfillSnapshot | null = null;
  let pagesProcessed = 0;
  let featureRebuilds = 0;
  const requestTimeout = boundedInteger(
    environment.MARKET_DATA_BACKFILL_REQUEST_TIMEOUT_MS,
    120_000,
    10_000,
    300_000
  );
  try {
    const existing = await readMarketDataDeepBackfillSnapshot(snapshotPath);
    if (
      existing?.status === 'complete'
      && existing.config.fingerprint === plan.fingerprint
    ) {
      return {
        outcome: 'not_due',
        pagesProcessed,
        featureRebuilds,
        snapshot: existing,
        snapshotPath
      };
    }
    const resumable = existing
      && existing.config.fingerprint === plan.fingerprint
      && existing.sourceContract === MARKET_DATA_DEEP_BACKFILL_SOURCE_CONTRACT;
    snapshot = resumable ? existing : createSnapshot(plan, now());
    snapshot.status = 'partial';
    snapshot.diskGuard = undefined;
    snapshot.lastError = null;
    for (const stream of snapshot.streams) stream.lastError = null;
    if (!resumable) await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);

    const disk = await dependencies.diskGuard(environment);
    if (!disk.ok) {
      snapshot.status = 'blocked';
      snapshot.diskGuard = disk;
      snapshot.lastError = {
        at: now().toISOString(),
        symbol: null,
        timeframe: null,
        phase: 'disk_guard',
        message: 'DISK_FREE_SPACE_GUARD'
      };
      await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
      return {
        outcome: 'blocked',
        pagesProcessed,
        featureRebuilds,
        snapshot,
        snapshotPath
      };
    }

    if (!snapshot.brokerMetadata) {
      const metadata = await dependencies.syncMetadata({
        engineBase: engineBase(environment),
        apiBase: apiBase(environment),
        internalSecret: internalSecret(environment),
        timeoutMs: requestTimeout
      });
      snapshot.brokerMetadata = {
        version: BROKER_METADATA_VERSION,
        inserted: metadata.inserted,
        ...(metadata.error ? { error: metadata.error } : {}),
        synchronizedAt: now().toISOString()
      };
      await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
    }

    while (pagesProcessed < maximumPages) {
      const stream = snapshot.streams.find((candidate) => candidate.phase !== 'complete');
      if (!stream) break;

      if (stream.phase === 'features') {
        const featureDisk = await dependencies.diskGuard(environment);
        if (!featureDisk.ok) {
          snapshot.status = 'blocked';
          snapshot.diskGuard = featureDisk;
          snapshot.lastError = {
            at: now().toISOString(),
            symbol: stream.symbol,
            timeframe: stream.timeframe,
            phase: 'features_disk_guard',
            message: 'DISK_FREE_SPACE_GUARD'
          };
          await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
          return {
            outcome: 'blocked', pagesProcessed, featureRebuilds, snapshot, snapshotPath
          };
        }
        try {
          const rebuilt = await postResearch(
            '/research/market/features/rebuild',
            {
              symbol: stream.symbol,
              timeframe: stream.timeframe,
              historyLimit: stream.targetBars,
              pageLimit: stream.pageSize,
              processedCandles: stream.featureCandlesProcessed,
              ...(stream.featureRangeStartAt
                ? { rangeStartTimestamp: stream.featureRangeStartAt }
                : stream.oldestAcceptedAt
                  ? { rangeStartTimestamp: stream.oldestAcceptedAt }
                  : {}),
              ...(stream.featureRangeEndAt
                ? { rangeEndTimestamp: stream.featureRangeEndAt }
                : stream.newestAcceptedAt
                  ? { rangeEndTimestamp: stream.newestAcceptedAt }
                  : {}),
              ...(stream.featureCursorAt
                ? { cursorTimestamp: stream.featureCursorAt }
                : {}),
              ...(stream.featureCandlesTarget > 0
                ? { expectedCandlesTarget: stream.featureCandlesTarget }
                : {})
            },
            environment,
            requestTimeout,
            dependencies.fetcher
          );
          const acknowledged = validateTechnicalFeatureRebuildSlice(
            rebuilt,
            stream
          );
          stream.featureContractVersion = acknowledged.contractVersion;
          stream.featureRangeStartAt = acknowledged.rangeStartTimestamp;
          stream.featureRangeEndAt = acknowledged.rangeEndTimestamp;
          stream.featureCursorAt = acknowledged.nextCursorTimestamp;
          stream.featureCandlesTarget = acknowledged.candlesTarget;
          stream.featureCandlesProcessed = acknowledged.processedCandles;
          stream.featureRows += acknowledged.featureRows;
          stream.featureChunks += acknowledged.chunksWritten;
          stream.featurePages += 1;
          if (acknowledged.skipped) {
            stream.featureRebuildSkipped = acknowledged.skipped;
          }
          if (acknowledged.complete) stream.phase = 'complete';
          stream.lastError = null;
          featureRebuilds += 1;
          await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
          await touchLock(lock, now());
          // Exactly one acknowledged feature page is the entire scheduled
          // slice. Its durable cursor is checkpointed before this lock moves.
          break;
        } catch (error) {
          const message = error instanceof Error
            ? error.message
            : 'TECHNICAL_FEATURE_REBUILD_ERROR';
          if (featureRangeDrift(message)) {
            // Gap repair may insert a candle inside an already-counted range.
            // Abandon only the feature attempt, preserve all candle progress,
            // and let the next slice establish a fresh immutable range.
            resetFeatureCheckpoint(stream);
            snapshot.status = 'partial';
            snapshot.lastError = {
              at: now().toISOString(),
              symbol: stream.symbol,
              timeframe: stream.timeframe,
              phase: 'features_range_drift_reset',
              message
            };
            stream.lastError = message;
            await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
            await touchLock(lock, now());
            break;
          }
          markFailure(snapshot, stream, 'features', message, now());
          await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
          throw error;
        }
      }

      const pageDisk = await dependencies.diskGuard(environment);
      if (!pageDisk.ok) {
        snapshot.status = 'blocked';
        snapshot.diskGuard = pageDisk;
        snapshot.lastError = {
          at: now().toISOString(),
          symbol: stream.symbol,
          timeframe: stream.timeframe,
          phase: 'candles_disk_guard',
          message: 'DISK_FREE_SPACE_GUARD'
        };
        await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
        return {
          outcome: 'blocked', pagesProcessed, featureRebuilds, snapshot, snapshotPath
        };
      }

      const remaining = Math.max(1, stream.targetBars - stream.acceptedRows);
      const requestLimit = Math.min(stream.pageSize, Math.max(100, remaining));
      const query = new URLSearchParams({
        symbol: stream.symbol,
        timeframe: stream.timeframe,
        limit: String(requestLimit),
        start_pos: String(stream.nextStartPosition),
        include_current: 'false'
      });
      try {
        const source = await dependencies.fetcher(
          `${engineBase(environment)}/candles?${query.toString()}`,
          { signal: AbortSignal.timeout(requestTimeout) }
        );
        if (!source.ok) {
          const failure = await source.json().catch(() => null) as { detail?: unknown } | null;
          throw new Error(
            `MT5_CANDLES_HTTP_${source.status}:${String(failure?.detail ?? 'UNKNOWN')}`
          );
        }
        const normalized = normalizeMt5Candles(await source.json());
        const candles = [...new Map(
          normalized.map((candle) => [candle.timestamp, candle])
        ).values()].sort(
          (left, right) => Date.parse(left.timestamp) - Date.parse(right.timestamp)
        );
        pagesProcessed += 1;
        if (!candles.length) {
          if (stream.pagesFetched === 0) throw new Error('MT5_BACKFILL_NO_CLOSED_CANDLES');
          stream.pagesFetched += 1;
          stream.nextStartPosition += requestLimit;
          stream.brokerExhausted = true;
          stream.phase = 'features';
          await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
          await touchLock(lock, now());
          continue;
        }

        const oldestClock = stream.oldestAcceptedAt
          ? Date.parse(stream.oldestAcceptedAt)
          : Number.POSITIVE_INFINITY;
        const accepted = candles.filter((candle) =>
          Date.parse(candle.timestamp) < oldestClock
        );
        if (accepted.length) {
          const stored = await postResearch(
            '/research/market/candles',
            {
              symbol: stream.symbol,
              timeframe: stream.timeframe,
              calculateFeatures: false,
              brokerMetadataVersion: BROKER_METADATA_VERSION,
              candles: accepted
            },
            environment,
            requestTimeout,
            dependencies.fetcher
          );
          // Advance the durable source cursor only after the idempotent Mongo
          // write succeeds. A failed API write must retry this exact page.
          stream.acceptedRows += accepted.length;
          stream.candlesUpserted += finiteCount(stored.candlesUpserted);
          stream.candlesUpdated += finiteCount(stored.candlesUpdated);
          stream.oldestAcceptedAt = accepted[0]!.timestamp;
          stream.newestAcceptedAt ??= accepted.at(-1)!.timestamp;
        }
        stream.pagesFetched += 1;
        stream.sourceRowsFetched += candles.length;
        stream.nextStartPosition += requestLimit;
        if (candles.length < requestLimit) stream.brokerExhausted = true;
        if (stream.brokerExhausted || stream.acceptedRows >= stream.targetBars) {
          stream.phase = 'features';
        }
        stream.lastError = null;
        await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
        await touchLock(lock, now());
      } catch (error) {
        const message = error instanceof Error
          ? error.message
          : 'MARKET_DATA_DEEP_BACKFILL_PAGE_ERROR';
        markFailure(snapshot, stream, 'candles', message, now());
        await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
        throw error;
      }
    }

    if (snapshot.streams.every((stream) => stream.phase === 'complete')) {
      snapshot.status = 'complete';
      snapshot.completedAt = now().toISOString();
      snapshot.lastError = null;
      await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
    } else {
      snapshot.status = 'partial';
      await checkpoint(snapshot, snapshotPath, now, options.onCheckpoint);
    }
    return {
      outcome: 'updated',
      pagesProcessed,
      featureRebuilds,
      snapshot,
      snapshotPath
    };
  } finally {
    await releaseLock(lock);
  }
}
