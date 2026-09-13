import { randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, resolve } from 'node:path';
import { checkMarketDataBackfillDiskFloor } from './market-data-backfill';
import { BROKER_METADATA_VERSION, MARKET_SYMBOLS, normalizeMt5Candles } from './mt5-market-data';

export type MarketGapRepairStream = {
  symbol: string;
  timeframe: string;
  requestedBars: number;
  fetched: number;
  inserted: number;
  updated: number;
  unchanged: number;
  featureRows: number;
  periodStart: string | null;
  periodEnd: string | null;
  repaired: boolean;
  errors: string[];
};

export type MarketGapRepairSnapshot = {
  schemaVersion: 'market-data-recent-gap-repair-v1';
  status: 'running' | 'completed' | 'failed' | 'blocked';
  startedAt: string;
  updatedAt: string;
  completedAt?: string;
  barsPerStream: number;
  streams: MarketGapRepairStream[];
  summary: {
    streams: number;
    fetched: number;
    inserted: number;
    updated: number;
    featureRows: number;
    repairedStreams: number;
    errors: number;
  };
  diskGuard?: Record<string, unknown>;
  error?: string;
};

type GapRepairDependencies = {
  fetcher: typeof fetch;
  now: () => Date;
  diskGuard: typeof checkMarketDataBackfillDiskFloor;
};

const root = resolve(__dirname, '../../..');
const list = (value: string | undefined, fallback: readonly string[]): string[] =>
  (value ?? fallback.join(','))
    .split(',')
    .map((item) => item.trim().toUpperCase())
    .filter((item, index, values) => item && values.indexOf(item) === index);
const finiteCount = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? Math.max(0, value) : 0;
const apiBase = (environment: NodeJS.ProcessEnv): string =>
  (environment.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const engineBase = (environment: NodeJS.ProcessEnv): string =>
  (environment.TRADING_ENGINE_URL ?? 'http://localhost:5002').replace(/\/$/, '');
const secret = (environment: NodeJS.ProcessEnv): string =>
  environment.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

export function marketGapRepairSnapshotPath(
  environment: NodeJS.ProcessEnv = process.env
): string {
  const configured = environment.MARKET_DATA_GAP_REPAIR_SNAPSHOT_PATH
    ?? 'storage/runtime/market-data-gap-repair.last.json';
  return isAbsolute(configured) ? resolve(configured) : resolve(root, configured);
}

export async function readMarketGapRepairSnapshot(
  environment: NodeJS.ProcessEnv = process.env
): Promise<MarketGapRepairSnapshot | null> {
  try {
    const parsed = JSON.parse(
      await readFile(marketGapRepairSnapshotPath(environment), 'utf8')
    ) as Partial<MarketGapRepairSnapshot>;
    return parsed.schemaVersion === 'market-data-recent-gap-repair-v1'
      && typeof parsed.updatedAt === 'string'
      ? parsed as MarketGapRepairSnapshot
      : null;
  } catch {
    return null;
  }
}

export function marketGapRepairDue(
  snapshot: MarketGapRepairSnapshot | null,
  nowMs = Date.now(),
  intervalSeconds = 86_400
): boolean {
  if (!snapshot) return true;
  const updated = Date.parse(snapshot.completedAt ?? snapshot.updatedAt);
  return !Number.isFinite(updated)
    || nowMs - updated >= Math.max(21_600, intervalSeconds) * 1_000;
}

async function persist(
  snapshot: MarketGapRepairSnapshot,
  environment: NodeJS.ProcessEnv
): Promise<void> {
  const target = marketGapRepairSnapshotPath(environment);
  await mkdir(dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, {
    encoding: 'utf8',
    flag: 'wx'
  });
  await rename(temporary, target);
}

const summarize = (streams: readonly MarketGapRepairStream[]) => ({
  streams: streams.length,
  fetched: streams.reduce((sum, item) => sum + item.fetched, 0),
  inserted: streams.reduce((sum, item) => sum + item.inserted, 0),
  updated: streams.reduce((sum, item) => sum + item.updated, 0),
  featureRows: streams.reduce((sum, item) => sum + item.featureRows, 0),
  repairedStreams: streams.filter((item) => item.repaired).length,
  errors: streams.reduce((sum, item) => sum + item.errors.length, 0)
});

/**
 * Audit and idempotently repair the bounded recent broker window.
 *
 * The broker supplies the authoritative list of closed candles, so weekend
 * gaps are not mistaken for missing data. Reposting that exact list repairs
 * only genuinely absent/changed Mongo rows and cannot touch broker orders.
 */
export async function runMarketGapRepair(
  environment: NodeJS.ProcessEnv = process.env,
  dependencies: GapRepairDependencies = {
    fetcher: fetch,
    now: () => new Date(),
    diskGuard: checkMarketDataBackfillDiskFloor
  }
): Promise<MarketGapRepairSnapshot> {
  const startedAt = dependencies.now().toISOString();
  const bars = Math.max(300, Math.min(
    5_000,
    Number.parseInt(environment.MARKET_DATA_GAP_REPAIR_BARS ?? '2000', 10)
      || 2_000
  ));
  const symbols = list(environment.MARKET_DATA_GAP_REPAIR_SYMBOLS, MARKET_SYMBOLS)
    .filter((symbol) => MARKET_SYMBOLS.includes(symbol as typeof MARKET_SYMBOLS[number]));
  const allowedTimeframes = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'];
  const timeframes = list(
    environment.MARKET_DATA_GAP_REPAIR_TIMEFRAMES,
    allowedTimeframes
  ).filter((timeframe) => allowedTimeframes.includes(timeframe));
  const timeout = Math.max(10_000, Math.min(
    300_000,
    Number.parseInt(environment.MARKET_DATA_GAP_REPAIR_TIMEOUT_MS ?? '120000', 10)
      || 120_000
  ));
  const streams: MarketGapRepairStream[] = [];
  let snapshot: MarketGapRepairSnapshot = {
    schemaVersion: 'market-data-recent-gap-repair-v1',
    status: 'running',
    startedAt,
    updatedAt: startedAt,
    barsPerStream: bars,
    streams,
    summary: summarize(streams)
  };
  await persist(snapshot, environment);
  const disk = await dependencies.diskGuard(environment);
  if (!disk.ok) {
    snapshot = {
      ...snapshot,
      status: 'blocked',
      updatedAt: dependencies.now().toISOString(),
      completedAt: dependencies.now().toISOString(),
      diskGuard: disk,
      error: 'DISK_FREE_SPACE_GUARD'
    };
    await persist(snapshot, environment);
    return snapshot;
  }

  for (const symbol of symbols) {
    for (const timeframe of timeframes) {
      const result: MarketGapRepairStream = {
        symbol,
        timeframe,
        requestedBars: bars,
        fetched: 0,
        inserted: 0,
        updated: 0,
        unchanged: 0,
        featureRows: 0,
        periodStart: null,
        periodEnd: null,
        repaired: false,
        errors: []
      };
      try {
        const query = new URLSearchParams({
          symbol,
          timeframe,
          limit: String(bars),
          start_pos: '0',
          include_current: 'false'
        });
        const source = await dependencies.fetcher(
          `${engineBase(environment)}/candles?${query.toString()}`,
          { signal: AbortSignal.timeout(timeout) }
        );
        if (!source.ok) throw new Error(`MT5_GAP_AUDIT_HTTP_${source.status}`);
        const candles = normalizeMt5Candles(await source.json());
        if (!candles.length) throw new Error('MT5_GAP_AUDIT_NO_CLOSED_CANDLES');
        result.fetched = candles.length;
        result.periodStart = candles[0]!.timestamp;
        result.periodEnd = candles.at(-1)!.timestamp;
        const stored = await dependencies.fetcher(
          `${apiBase(environment)}/v1/research/market/candles`,
          {
            method: 'POST',
            headers: {
              'content-type': 'application/json',
              'x-internal-secret': secret(environment)
            },
            body: JSON.stringify({
              symbol,
              timeframe,
              brokerMetadataVersion: BROKER_METADATA_VERSION,
              calculateFeatures: true,
              candles
            }),
            signal: AbortSignal.timeout(timeout)
          }
        );
        const envelope = await stored.json().catch(() => null) as {
          success?: boolean;
          data?: Record<string, unknown>;
          error?: string;
        } | null;
        if (!stored.ok || envelope?.success !== true || !envelope.data) {
          throw new Error(envelope?.error ?? `GAP_REPAIR_API_HTTP_${stored.status}`);
        }
        result.inserted = finiteCount(envelope.data.candlesUpserted);
        result.updated = finiteCount(envelope.data.candlesUpdated);
        result.unchanged = finiteCount(envelope.data.unchanged);
        result.featureRows = finiteCount(envelope.data.featureRows);
        result.repaired = result.inserted + result.updated > 0;
      } catch (error) {
        result.errors.push(
          error instanceof Error ? error.message : 'MARKET_GAP_REPAIR_ERROR'
        );
      }
      streams.push(result);
      snapshot = {
        ...snapshot,
        updatedAt: dependencies.now().toISOString(),
        streams: [...streams],
        summary: summarize(streams)
      };
      await persist(snapshot, environment);
    }
  }
  const completedAt = dependencies.now().toISOString();
  snapshot = {
    ...snapshot,
    status: snapshot.summary.errors > 0 ? 'failed' : 'completed',
    updatedAt: completedAt,
    completedAt,
    ...(snapshot.summary.errors > 0
      ? { error: 'ONE_OR_MORE_GAP_REPAIR_STREAMS_FAILED' }
      : {})
  };
  await persist(snapshot, environment);
  return snapshot;
}
