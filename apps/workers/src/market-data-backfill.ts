import { mkdir, rename, statfs, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, resolve } from 'node:path';
import { BROKER_METADATA_VERSION, MARKET_SYMBOLS, normalizeMt5Candles, syncMt5BrokerMetadata } from './mt5-market-data';

type ApiEnvelope = { success?: boolean; data?: Record<string, unknown>; error?: string | null };

export type MarketDataBackfillResult = {
  source: 'MT5_MARKET_DATA_BACKFILL';
  symbol: string;
  timeframe: string;
  targetBars: number;
  pageSize: number;
  pages: number;
  fetched: number;
  candlesUpserted: number;
  candlesUpdated: number;
  featureRows: number;
  featureChunks: number;
  exhausted: boolean;
  brokerMetadataVersion?: string;
  brokerMetadataInserted?: number;
  brokerMetadataError?: string;
  featureRebuildSkipped?: string;
  errors: string[];
  idempotentUpsert: true;
  stopReason?: 'DISK_FREE_SPACE_GUARD';
  diskFreeGb?: number;
  diskFloorGb?: number;
  diskProbePath?: string;
  diskProbeError?: string;
};

export type MarketDataBackfillDiskStatus = {
  ok: boolean;
  availableGb?: number;
  floorGb: number;
  path: string;
  error?: string;
};

export type MarketDataBackfillRunReport = {
  schemaVersion: 'market-data-backfill-run-v1';
  status: 'running' | 'completed' | 'failed';
  startedAt: string;
  updatedAt: string;
  completedAt?: string;
  results: MarketDataBackfillResult[];
  error?: string;
};

export type MarketDataBackfillOptions = {
  onCheckpoint?: (results: readonly MarketDataBackfillResult[]) => Promise<void>;
};

const allowedSymbols: readonly string[] = MARKET_SYMBOLS;
export const marketDataBackfillTimeframes = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'] as const;
export const marketDataBackfillStartPositionCap = 2_000_000;
const defaultBarsByTimeframe: Record<
  typeof marketDataBackfillTimeframes[number],
  number
> = {
  M1: 500_000,
  M5: 250_000,
  M15: 150_000,
  H1: 80_000,
  H4: 30_000,
  D1: 10_000
};
const list = (name: string, fallback: string[]): string[] => (process.env[name] ?? fallback.join(','))
  .split(',')
  .map((value) => value.trim().toUpperCase())
  .filter(Boolean);
const boundedInteger = (name: string, fallback: number, minimum: number, maximum: number): number => {
  const parsed = Number.parseInt(process.env[name] ?? '', 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const engineBase = (): string => (process.env.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const count = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : 0;
const gibibyte = 1024 ** 3;
const projectRoot = resolve(__dirname, '../../..');

export function marketDataBackfillReportPath(
  environment: NodeJS.ProcessEnv = process.env
): string {
  const configured = environment.MARKET_DATA_BACKFILL_REPORT_PATH
    ?? 'storage/runtime/market-data-backfill.last.json';
  return isAbsolute(configured) ? resolve(configured) : resolve(projectRoot, configured);
}

export async function writeMarketDataBackfillRunReport(
  report: MarketDataBackfillRunReport,
  environment: NodeJS.ProcessEnv = process.env
): Promise<string> {
  const path = marketDataBackfillReportPath(environment);
  await mkdir(dirname(path), { recursive: true });
  const temporaryPath = `${path}.${process.pid}.${Date.now()}.tmp`;
  const payload = `${JSON.stringify(report, null, 2)}\n`;
  await writeFile(temporaryPath, payload, { encoding: 'utf8', flag: 'wx' });
  await rename(temporaryPath, path);
  return path;
}

export function marketDataBackfillMinFreeDiskGb(
  environment: NodeJS.ProcessEnv = process.env
): number {
  const parsed = Number.parseFloat(
    environment.MARKET_DATA_BACKFILL_MIN_FREE_DISK_GB ?? ''
  );
  return Math.max(0, Math.min(1_024, Number.isFinite(parsed) ? parsed : 5));
}

const defaultAvailableBytesProbe = async (path: string): Promise<number> => {
  const filesystem = await statfs(path);
  return filesystem.bavail * filesystem.bsize;
};

export async function checkMarketDataBackfillDiskFloor(
  environment: NodeJS.ProcessEnv = process.env,
  availableBytesProbe: (path: string) => Promise<number> = defaultAvailableBytesProbe
): Promise<MarketDataBackfillDiskStatus> {
  const floorGb = marketDataBackfillMinFreeDiskGb(environment);
  const configuredPath = environment.MARKET_DATA_BACKFILL_DISK_PATH
    ?? environment.MODEL_ARTIFACTS_DIR;
  const path = configuredPath
    ? isAbsolute(configuredPath)
      ? resolve(configuredPath)
      : resolve(projectRoot, configuredPath)
    : projectRoot;
  if (floorGb === 0) return { ok: true, floorGb, path };
  try {
    const availableBytes = await availableBytesProbe(path);
    const availableGb = availableBytes / gibibyte;
    if (!Number.isFinite(availableGb) || availableGb < 0) {
      throw new Error('INVALID_DISK_SPACE_PROBE');
    }
    return { ok: availableGb >= floorGb, availableGb, floorGb, path };
  } catch (error) {
    // Fail closed. A backfill can be resumed idempotently after the filesystem
    // probe is repaired, while continuing blindly can exhaust the host disk.
    return {
      ok: false,
      floorGb,
      path,
      error: error instanceof Error ? error.message : 'DISK_SPACE_PROBE_ERROR'
    };
  }
}

const recordDiskGuard = (
  result: MarketDataBackfillResult,
  status: MarketDataBackfillDiskStatus
): void => {
  result.stopReason = 'DISK_FREE_SPACE_GUARD';
  result.diskFloorGb = status.floorGb;
  result.diskProbePath = status.path;
  if (status.availableGb !== undefined) {
    result.diskFreeGb = Number(status.availableGb.toFixed(3));
  }
  if (status.error) result.diskProbeError = status.error;
};

export function marketDataBackfillTargetBars(
  timeframe: typeof marketDataBackfillTimeframes[number],
  environment: NodeJS.ProcessEnv = process.env
): number {
  const specific = Number.parseInt(
    environment[`MARKET_DATA_BACKFILL_${timeframe}_BARS`] ?? '',
    10
  );
  const common = Number.parseInt(
    environment.MARKET_DATA_BACKFILL_TOTAL_BARS ?? '',
    10
  );
  const selected = Number.isFinite(specific)
    ? specific
    : Number.isFinite(common)
      ? common
      : defaultBarsByTimeframe[timeframe];
  return Math.max(
    300,
    Math.min(marketDataBackfillStartPositionCap, selected)
  );
}

const apiPost = async (path: string, body: Record<string, unknown>, timeoutMs: number): Promise<Record<string, unknown>> => {
  const response = await fetch(`${apiBase()}/v1${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-internal-secret': internalSecret() },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs)
  });
  const payload = await response.json().catch(() => null) as ApiEnvelope | null;
  if (!response.ok || !payload?.success || !payload.data) throw new Error(payload?.error ?? `API_HTTP_${response.status}`);
  return payload.data;
};

export async function backfillMarketData(
  options: MarketDataBackfillOptions = {}
): Promise<MarketDataBackfillResult[]> {
  const symbols = list('MARKET_DATA_BACKFILL_SYMBOLS', list('MARKET_DATA_SYMBOLS', [...allowedSymbols])).filter((symbol) => allowedSymbols.includes(symbol));
  const timeframes = list('MARKET_DATA_BACKFILL_TIMEFRAMES', list('MARKET_DATA_TIMEFRAMES', ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']))
    .filter((timeframe) => marketDataBackfillTimeframes.includes(timeframe as typeof marketDataBackfillTimeframes[number]));
  const configuredPageSize = boundedInteger(
    'MARKET_DATA_BACKFILL_CHUNK_BARS',
    2_000,
    100,
    5_000
  );
  const requestTimeout = boundedInteger('MARKET_DATA_BACKFILL_REQUEST_TIMEOUT_MS', 120_000, 10_000, 300_000);
  const results: MarketDataBackfillResult[] = [];
  const checkpoint = async (active?: MarketDataBackfillResult): Promise<void> => {
    if (!options.onCheckpoint) return;
    await options.onCheckpoint(active ? [...results, active] : [...results]);
  };
  const metadata = await syncMt5BrokerMetadata({
    engineBase: engineBase(),
    apiBase: apiBase(),
    internalSecret: internalSecret(),
    timeoutMs: requestTimeout
  });

  // Intentionally sequential: MT5, the API process, and MongoDB only hold one
  // bounded page at a time. This command is separate from the normal scheduler.
  for (const symbol of symbols) {
    for (const timeframe of timeframes) {
      const normalizedTimeframe =
        timeframe as typeof marketDataBackfillTimeframes[number];
      const targetBars = marketDataBackfillTargetBars(normalizedTimeframe);
      const pageSize = Math.min(targetBars, configuredPageSize);
      const result: MarketDataBackfillResult = {
        source: 'MT5_MARKET_DATA_BACKFILL', symbol, timeframe, targetBars, pageSize,
        pages: 0, fetched: 0, candlesUpserted: 0, candlesUpdated: 0,
        featureRows: 0, featureChunks: 0, exhausted: false,
        brokerMetadataVersion: BROKER_METADATA_VERSION,
        brokerMetadataInserted: metadata.inserted,
        brokerMetadataError: metadata.error,
        errors: [],
        idempotentUpsert: true
      };

      const timeframeDiskStatus = await checkMarketDataBackfillDiskFloor();
      if (!timeframeDiskStatus.ok) {
        recordDiskGuard(result, timeframeDiskStatus);
        results.push(result);
        await checkpoint();
        return results;
      }

      for (let startPos = 0; startPos < targetBars; startPos += pageSize) {
        const pageDiskStatus = await checkMarketDataBackfillDiskFloor();
        if (!pageDiskStatus.ok) {
          recordDiskGuard(result, pageDiskStatus);
          break;
        }
        const limit = Math.min(pageSize, targetBars - startPos);
        try {
          const query = new URLSearchParams({ symbol, timeframe, limit: String(limit), start_pos: String(startPos), include_current: 'false' });
          const sourceResponse = await fetch(`${engineBase()}/candles?${query.toString()}`, { signal: AbortSignal.timeout(requestTimeout) });
          if (!sourceResponse.ok) {
            const failure = await sourceResponse.json().catch(() => null) as { detail?: unknown } | null;
            throw new Error(`MT5_CANDLES_HTTP_${sourceResponse.status}:${String(failure?.detail ?? 'UNKNOWN')}`);
          }
          const candles = normalizeMt5Candles(await sourceResponse.json());
          if (!candles.length) { result.exhausted = true; break; }
          result.pages += 1;
          result.fetched += candles.length;

          const stored = await apiPost('/research/market/candles', { symbol, timeframe, calculateFeatures: false, brokerMetadataVersion: BROKER_METADATA_VERSION, candles }, requestTimeout);
          result.candlesUpserted += count(stored.candlesUpserted);
          result.candlesUpdated += count(stored.candlesUpdated);
          await checkpoint(result);
          if (candles.length < limit) { result.exhausted = true; break; }
        } catch (error) {
          result.errors.push(error instanceof Error ? error.message : 'MARKET_DATA_BACKFILL_PAGE_ERROR');
          break;
        }
      }

      if (result.stopReason === 'DISK_FREE_SPACE_GUARD') {
        results.push(result);
        await checkpoint();
        return results;
      }

      // Feature generation can be substantially larger than the raw page that
      // preceded it. Probe again immediately before that write-heavy phase.
      const featureDiskStatus = await checkMarketDataBackfillDiskFloor();
      if (!featureDiskStatus.ok) {
        recordDiskGuard(result, featureDiskStatus);
        result.featureRebuildSkipped = 'DISK_FREE_SPACE_GUARD';
        results.push(result);
        await checkpoint();
        return results;
      }

      try {
        let rangeStartTimestamp: string | null = null;
        let rangeEndTimestamp: string | null = null;
        let cursorTimestamp: string | null = null;
        let processedCandles = 0;
        let expectedCandlesTarget: number | null = null;
        let complete = false;
        const maximumFeaturePages = Math.ceil(targetBars / pageSize) + 2;
        for (let page = 0; page < maximumFeaturePages && !complete; page += 1) {
          const rebuilt = await apiPost('/research/market/features/rebuild', {
            symbol,
            timeframe,
            historyLimit: targetBars,
            pageLimit: pageSize,
            processedCandles,
            ...(rangeStartTimestamp ? { rangeStartTimestamp } : {}),
            ...(rangeEndTimestamp ? { rangeEndTimestamp } : {}),
            ...(cursorTimestamp ? { cursorTimestamp } : {}),
            ...(expectedCandlesTarget === null
              ? {}
              : { expectedCandlesTarget })
          }, requestTimeout);
          if (
            rebuilt.contractVersion !== 'technical-feature-rebuild-slice-v1'
            || rebuilt.symbol !== symbol
            || rebuilt.timeframe !== timeframe
            || typeof rebuilt.complete !== 'boolean'
          ) throw new Error('TECHNICAL_FEATURE_REBUILD_RESPONSE_CONTRACT_INVALID');
          const pageRows = count(rebuilt.featureRows);
          const pageCandles = count(rebuilt.candlesRead);
          const nextProcessed = count(rebuilt.processedCandles);
          const target = count(rebuilt.candlesTarget);
          if (
            pageRows !== pageCandles
            || nextProcessed !== processedCandles + pageCandles
            || (expectedCandlesTarget !== null && target !== expectedCandlesTarget)
          ) throw new Error('TECHNICAL_FEATURE_REBUILD_PROGRESS_CONTRACT_INVALID');
          result.featureRows += pageRows;
          result.featureChunks += count(rebuilt.chunksWritten);
          if (typeof rebuilt.skipped === 'string') {
            result.featureRebuildSkipped = rebuilt.skipped;
          }
          rangeStartTimestamp = typeof rebuilt.rangeStartTimestamp === 'string'
            ? rebuilt.rangeStartTimestamp
            : null;
          rangeEndTimestamp = typeof rebuilt.rangeEndTimestamp === 'string'
            ? rebuilt.rangeEndTimestamp
            : null;
          cursorTimestamp = typeof rebuilt.nextCursorTimestamp === 'string'
            ? rebuilt.nextCursorTimestamp
            : null;
          processedCandles = nextProcessed;
          expectedCandlesTarget = target;
          complete = rebuilt.complete;
          if (!complete && pageCandles === 0) {
            throw new Error('TECHNICAL_FEATURE_REBUILD_NO_PROGRESS');
          }
        }
        if (!complete) throw new Error('TECHNICAL_FEATURE_REBUILD_PAGE_BUDGET_EXHAUSTED');
      } catch (error) {
        result.errors.push(error instanceof Error ? error.message : 'TECHNICAL_FEATURE_REBUILD_ERROR');
      }
      results.push(result);
      await checkpoint();
    }
  }
  return results;
}
