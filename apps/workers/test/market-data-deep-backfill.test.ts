import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  MARKET_DATA_DEEP_BACKFILL_SCHEMA,
  TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
  marketDataDeepBackfillMaxPagesPerCycle,
  marketDataDeepBackfillPlan,
  marketDataDeepBackfillPollSeconds,
  readMarketDataDeepBackfillSnapshot,
  runMarketDataDeepBackfillSlice
} from '../src/market-data-deep-backfill';

const json = (payload: unknown, status = 200): Response => new Response(
  JSON.stringify(payload),
  { status, headers: { 'content-type': 'application/json' } }
);

const candleRange = (firstMinute: number, count: number): Record<string, unknown>[] =>
  Array.from({ length: count }, (_, index) => ({
    timestamp: new Date(Date.UTC(2026, 0, 1, 0, firstMinute + index)).toISOString(),
    open: 1.1,
    high: 1.101,
    low: 1.099,
    close: 1.1005,
    tickVolume: 100,
    spread: 12
  }));

const environment = (snapshotPath: string): NodeJS.ProcessEnv => ({
  API_URL: 'http://api.test',
  TRADING_ENGINE_URL: 'http://engine.test',
  API_INTERNAL_SECRET: 'test-secret',
  MARKET_DATA_BACKFILL_REPORT_PATH: snapshotPath,
  MARKET_DATA_BACKFILL_SYMBOLS: 'EURUSD',
  MARKET_DATA_BACKFILL_TIMEFRAMES: 'M1',
  MARKET_DATA_BACKFILL_M1_BARS: '300',
  MARKET_DATA_BACKFILL_CHUNK_BARS: '100',
  MARKET_DATA_BACKFILL_REQUEST_TIMEOUT_MS: '10000'
});

const m5Environment = (snapshotPath: string): NodeJS.ProcessEnv => ({
  ...environment(snapshotPath),
  MARKET_DATA_BACKFILL_TIMEFRAMES: 'M5',
  MARKET_DATA_BACKFILL_M5_BARS: '300',
  MARKET_DATA_BACKFILL_CHUNK_BARS: '100'
});

const minute = (index: number): string =>
  new Date(Date.UTC(2026, 0, 1, 0, index)).toISOString();

const featureAcknowledgement = (
  page: number,
  complete: boolean,
  candlesTarget = 300
): Record<string, unknown> => ({
  contractVersion: TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT,
  symbol: 'EURUSD',
  timeframe: 'M5',
  historyLimit: 300,
  pageLimit: 100,
  rangeStartTimestamp: minute(0),
  rangeEndTimestamp: minute(299),
  requestCursorTimestamp: page === 1 ? null : minute(((page - 1) * 100) - 1),
  nextCursorTimestamp: minute(Math.min((page * 100) - 1, 299)),
  candlesTarget,
  processedCandles: Math.min(page * 100, candlesTarget),
  candlesRead: Math.min(100, Math.max(0, candlesTarget - ((page - 1) * 100))),
  featureRows: Math.min(100, Math.max(0, candlesTarget - ((page - 1) * 100))),
  chunksWritten: 1,
  complete
});

test('deep backfill defaults are deliberately low-pressure and fingerprint the exact plan', () => {
  assert.equal(marketDataDeepBackfillMaxPagesPerCycle({}), 2);
  assert.equal(marketDataDeepBackfillMaxPagesPerCycle({
    MARKET_DATA_BACKFILL_MAX_PAGES_PER_CYCLE: '999'
  }), 20);
  assert.equal(marketDataDeepBackfillPollSeconds({}), 900);
  assert.equal(marketDataDeepBackfillPollSeconds({
    MARKET_DATA_BACKFILL_POLL_SECONDS: '1'
  }), 300);
  const first = marketDataDeepBackfillPlan({
    MARKET_DATA_BACKFILL_SYMBOLS: 'EURUSD',
    MARKET_DATA_BACKFILL_TIMEFRAMES: 'M1',
    MARKET_DATA_BACKFILL_M1_BARS: '300'
  });
  const changed = marketDataDeepBackfillPlan({
    MARKET_DATA_BACKFILL_SYMBOLS: 'EURUSD',
    MARKET_DATA_BACKFILL_TIMEFRAMES: 'M1',
    MARKET_DATA_BACKFILL_M1_BARS: '301'
  });
  assert.notEqual(first.fingerprint, changed.fingerprint);
});

test('a later slice resumes the exact MT5 position and filters moving-head overlap by timestamp', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-backfill-resume-'));
  const snapshotPath = join(directory, 'backfill.json');
  const startPositions: number[] = [];
  const storedBatchSizes: number[] = [];
  let sourcePage = 0;
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      startPositions.push(Number(url.searchParams.get('start_pos')));
      sourcePage += 1;
      // The second broker page overlaps the first page by ten bars because
      // fresh bars moved start_pos while the durable job was paused.
      return json(sourcePage === 1
        ? candleRange(200, 100)
        : candleRange(110, 100));
    }
    if (url.pathname.endsWith('/research/market/candles') && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as { candles: unknown[] };
      storedBatchSizes.push(body.candles.length);
      assert.equal(url.pathname.includes('/order'), false);
      return json({
        success: true,
        data: { candlesUpserted: body.candles.length, candlesUpdated: 0 }
      });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    const first = await runMarketDataDeepBackfillSlice({
      environment: environment(snapshotPath),
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.equal(first.pagesProcessed, 1);
    assert.equal(first.snapshot?.streams[0]?.acceptedRows, 100);
    assert.equal(first.snapshot?.streams[0]?.nextStartPosition, 100);

    const second = await runMarketDataDeepBackfillSlice({
      environment: environment(snapshotPath),
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.deepEqual(startPositions, [0, 100]);
    assert.deepEqual(storedBatchSizes, [100, 90]);
    assert.equal(second.snapshot?.streams[0]?.acceptedRows, 190);
    assert.equal(second.snapshot?.streams[0]?.nextStartPosition, 200);
    assert.equal(second.snapshot?.executionAuthority, false);

    const persisted = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      schemaVersion?: string;
      status?: string;
      executionAuthority?: boolean;
    };
    assert.equal(persisted.schemaVersion, MARKET_DATA_DEEP_BACKFILL_SCHEMA);
    assert.equal(persisted.status, 'partial');
    assert.equal(persisted.executionAuthority, false);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('legacy v2 snapshot migration preserves candle cursor and initializes only feature state', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-backfill-v2-migration-'));
  const snapshotPath = join(directory, 'backfill.json');
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      return json(candleRange(200, 100));
    }
    if (url.pathname.endsWith('/research/market/candles') && init?.method === 'POST') {
      return json({ success: true, data: { candlesUpserted: 100, candlesUpdated: 0 } });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  try {
    await runMarketDataDeepBackfillSlice({
      environment: environment(snapshotPath),
      snapshotPath,
      maxPages: 1,
      dependencies: {
        fetcher,
        diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
        syncMetadata: async () => ({ inserted: 0 })
      }
    });
    const legacy = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      streams: Array<Record<string, unknown>>;
    };
    for (const stream of legacy.streams) {
      delete stream.featureContractVersion;
      delete stream.featureRangeStartAt;
      delete stream.featureRangeEndAt;
      delete stream.featureCursorAt;
      delete stream.featureCandlesTarget;
      delete stream.featureCandlesProcessed;
      delete stream.featurePages;
    }
    await writeFile(snapshotPath, JSON.stringify(legacy), 'utf8');
    const migrated = await readMarketDataDeepBackfillSnapshot(snapshotPath);
    assert.equal(migrated?.streams[0]?.nextStartPosition, 100);
    assert.equal(migrated?.streams[0]?.acceptedRows, 100);
    assert.equal(
      migrated?.streams[0]?.featureContractVersion,
      TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT
    );
    assert.equal(migrated?.streams[0]?.featureCursorAt, null);
    assert.equal(migrated?.streams[0]?.featureCandlesProcessed, 0);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('feature rebuild is deferred to its own slice and completion becomes not-due', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-backfill-features-'));
  const snapshotPath = join(directory, 'backfill.json');
  const paths: string[] = [];
  const testEnvironment = {
    ...environment(snapshotPath),
    MARKET_DATA_BACKFILL_CHUNK_BARS: '500'
  };
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    paths.push(`${init?.method ?? 'GET'} ${url.pathname}`);
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      return json(candleRange(0, 300));
    }
    if (url.pathname.endsWith('/research/market/candles')) {
      return json({ success: true, data: { candlesUpserted: 300, candlesUpdated: 0 } });
    }
    if (url.pathname.endsWith('/research/market/features/rebuild')) {
      return json({
        success: true,
        data: {
          contractVersion: 'technical-feature-rebuild-slice-v1',
          symbol: 'EURUSD',
          timeframe: 'M1',
          historyLimit: 300,
          pageLimit: 300,
          rangeStartTimestamp: null,
          rangeEndTimestamp: null,
          requestCursorTimestamp: null,
          nextCursorTimestamp: null,
          candlesTarget: 0,
          processedCandles: 0,
          candlesRead: 0,
          featureRows: 0,
          chunksWritten: 0,
          complete: true,
          skipped: 'M1_FEATURES_SKIPPED'
        }
      });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    const candleSlice = await runMarketDataDeepBackfillSlice({
      environment: testEnvironment,
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.equal(candleSlice.pagesProcessed, 1);
    assert.equal(candleSlice.featureRebuilds, 0);
    assert.equal(candleSlice.snapshot?.streams[0]?.phase, 'features');

    const featureSlice = await runMarketDataDeepBackfillSlice({
      environment: testEnvironment,
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.equal(featureSlice.pagesProcessed, 0);
    assert.equal(featureSlice.featureRebuilds, 1);
    assert.equal(featureSlice.snapshot?.status, 'complete');
    assert.equal(featureSlice.snapshot?.streams[0]?.featureRebuildSkipped, 'M1_FEATURES_SKIPPED');

    const noWork = await runMarketDataDeepBackfillSlice({
      environment: testEnvironment,
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.equal(noWork.outcome, 'not_due');
    assert.deepEqual(paths, [
      'GET /candles',
      'POST /v1/research/market/candles',
      'POST /v1/research/market/features/rebuild'
    ]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('feature pages checkpoint atomically and resume the exact cursor after restart', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-feature-resume-'));
  const snapshotPath = join(directory, 'backfill.json');
  const featureRequests: Array<Record<string, unknown>> = [];
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      const start = Number(url.searchParams.get('start_pos'));
      return json(candleRange(200 - start, 100));
    }
    if (url.pathname.endsWith('/research/market/candles')) {
      const body = JSON.parse(String(init?.body)) as { candles: unknown[] };
      return json({
        success: true,
        data: { candlesUpserted: body.candles.length, candlesUpdated: 0 }
      });
    }
    if (url.pathname.endsWith('/research/market/features/rebuild')) {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      featureRequests.push(body);
      const page = featureRequests.length;
      return json({
        success: true,
        data: featureAcknowledgement(page, page === 3)
      });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    for (let page = 0; page < 3; page += 1) {
      await runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      });
    }
    const ready = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      streams: Array<{ phase: string }>;
    };
    assert.equal(ready.streams[0]?.phase, 'features');

    const first = await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    assert.equal(first.snapshot?.streams[0]?.featureCandlesProcessed, 100);
    assert.equal(first.snapshot?.streams[0]?.featureCursorAt, minute(99));
    assert.equal(first.snapshot?.streams[0]?.phase, 'features');

    const second = await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    assert.equal(second.snapshot?.streams[0]?.featureCandlesProcessed, 200);
    assert.equal(second.snapshot?.streams[0]?.featureCursorAt, minute(199));
    assert.equal(second.snapshot?.streams[0]?.phase, 'features');

    const third = await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    assert.equal(third.snapshot?.streams[0]?.featureCandlesProcessed, 300);
    assert.equal(third.snapshot?.streams[0]?.featurePages, 3);
    assert.equal(third.snapshot?.streams[0]?.phase, 'complete');
    assert.equal(third.snapshot?.status, 'complete');
    assert.deepEqual(featureRequests.map((request) => ({
      cursor: request.cursorTimestamp ?? null,
      processed: request.processedCandles,
      expected: request.expectedCandlesTarget ?? null
    })), [
      { cursor: null, processed: 0, expected: null },
      { cursor: minute(99), processed: 100, expected: 300 },
      { cursor: minute(199), processed: 200, expected: 300 }
    ]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('a failed feature request does not advance its cursor and retry is identical', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-feature-retry-'));
  const snapshotPath = join(directory, 'backfill.json');
  const featureRequests: string[] = [];
  let featureAttempt = 0;
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      const start = Number(url.searchParams.get('start_pos'));
      return json(candleRange(200 - start, 100));
    }
    if (url.pathname.endsWith('/research/market/candles')) {
      const body = JSON.parse(String(init?.body)) as { candles: unknown[] };
      return json({ success: true, data: { candlesUpserted: body.candles.length, candlesUpdated: 0 } });
    }
    if (url.pathname.endsWith('/research/market/features/rebuild')) {
      featureAttempt += 1;
      featureRequests.push(String(init?.body));
      if (featureAttempt === 1) return json({ success: false, error: 'FEATURE_TIMEOUT' }, 503);
      return json({ success: true, data: featureAcknowledgement(1, false) });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    for (let page = 0; page < 3; page += 1) {
      await runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      });
    }
    await assert.rejects(
      runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      }),
      /FEATURE_TIMEOUT/
    );
    const failed = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      streams: Array<{ featureCursorAt: string | null; featureCandlesProcessed: number }>;
    };
    assert.equal(failed.streams[0]?.featureCursorAt, null);
    assert.equal(failed.streams[0]?.featureCandlesProcessed, 0);

    const retried = await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    assert.equal(retried.snapshot?.streams[0]?.featureCandlesProcessed, 100);
    assert.equal(featureRequests.length, 2);
    assert.equal(featureRequests[0], featureRequests[1]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('range drift resets only feature progress and never completes the stream', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-feature-drift-'));
  const snapshotPath = join(directory, 'backfill.json');
  let featureAttempt = 0;
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      const start = Number(url.searchParams.get('start_pos'));
      return json(candleRange(200 - start, 100));
    }
    if (url.pathname.endsWith('/research/market/candles')) {
      const body = JSON.parse(String(init?.body)) as { candles: unknown[] };
      return json({ success: true, data: { candlesUpserted: body.candles.length, candlesUpdated: 0 } });
    }
    if (url.pathname.endsWith('/research/market/features/rebuild')) {
      featureAttempt += 1;
      if (featureAttempt === 1) {
        return json({ success: true, data: featureAcknowledgement(1, false) });
      }
      return json({ success: false, error: 'TECHNICAL_FEATURE_REBUILD_TARGET_CHANGED' }, 400);
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    for (let page = 0; page < 3; page += 1) {
      await runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      });
    }
    await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    const drifted = await runMarketDataDeepBackfillSlice({
      environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
    });
    const stream = drifted.snapshot?.streams[0];
    assert.equal(stream?.phase, 'features');
    assert.equal(stream?.featureCursorAt, null);
    assert.equal(stream?.featureCandlesProcessed, 0);
    assert.equal(stream?.featurePages, 0);
    assert.equal(stream?.acceptedRows, 300);
    assert.equal(drifted.snapshot?.lastError?.phase, 'features_range_drift_reset');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('an invalid early-complete acknowledgement is rejected without cursor advance', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-feature-contract-'));
  const snapshotPath = join(directory, 'backfill.json');
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      const start = Number(url.searchParams.get('start_pos'));
      return json(candleRange(200 - start, 100));
    }
    if (url.pathname.endsWith('/research/market/candles')) {
      const body = JSON.parse(String(init?.body)) as { candles: unknown[] };
      return json({ success: true, data: { candlesUpserted: body.candles.length, candlesUpdated: 0 } });
    }
    if (url.pathname.endsWith('/research/market/features/rebuild')) {
      return json({ success: true, data: featureAcknowledgement(1, true) });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    for (let page = 0; page < 3; page += 1) {
      await runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      });
    }
    await assert.rejects(
      runMarketDataDeepBackfillSlice({
        environment: m5Environment(snapshotPath), snapshotPath, maxPages: 1, dependencies
      }),
      /TECHNICAL_FEATURE_REBUILD_COMPLETION_CONTRACT_INVALID/
    );
    const failed = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      streams: Array<{ phase: string; featureCursorAt: string | null }>;
    };
    assert.equal(failed.streams[0]?.phase, 'features');
    assert.equal(failed.streams[0]?.featureCursorAt, null);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('a failed Mongo write never advances the durable broker cursor', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-backfill-retry-'));
  const snapshotPath = join(directory, 'backfill.json');
  const startPositions: number[] = [];
  let failWrite = true;
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test' && url.pathname === '/candles') {
      startPositions.push(Number(url.searchParams.get('start_pos')));
      return json(candleRange(200, 100));
    }
    if (url.pathname.endsWith('/research/market/candles') && init?.method === 'POST') {
      if (failWrite) return json({ success: false, error: 'MONGO_TEMPORARY' }, 503);
      return json({ success: true, data: { candlesUpserted: 100, candlesUpdated: 0 } });
    }
    return json({ success: false, error: `UNEXPECTED:${url.pathname}` }, 500);
  }) as typeof fetch;
  const dependencies = {
    fetcher,
    diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
    syncMetadata: async () => ({ inserted: 0 })
  };
  try {
    await assert.rejects(
      runMarketDataDeepBackfillSlice({
        environment: environment(snapshotPath),
        snapshotPath,
        maxPages: 1,
        dependencies
      }),
      /MONGO_TEMPORARY/
    );
    const failed = JSON.parse(await readFile(snapshotPath, 'utf8')) as {
      streams: Array<{ nextStartPosition: number; pagesFetched: number; acceptedRows: number }>;
    };
    assert.equal(failed.streams[0]?.nextStartPosition, 0);
    assert.equal(failed.streams[0]?.pagesFetched, 0);
    assert.equal(failed.streams[0]?.acceptedRows, 0);

    failWrite = false;
    const retried = await runMarketDataDeepBackfillSlice({
      environment: environment(snapshotPath),
      snapshotPath,
      maxPages: 1,
      dependencies
    });
    assert.deepEqual(startPositions, [0, 0]);
    assert.equal(retried.snapshot?.streams[0]?.nextStartPosition, 100);
    assert.equal(retried.snapshot?.streams[0]?.acceptedRows, 100);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('disk guard blocks before metadata, candle, feature or execution access', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'deep-market-backfill-disk-'));
  const snapshotPath = join(directory, 'backfill.json');
  let fetched = false;
  let metadata = false;
  try {
    const result = await runMarketDataDeepBackfillSlice({
      environment: environment(snapshotPath),
      snapshotPath,
      maxPages: 1,
      dependencies: {
        fetcher: (async () => {
          fetched = true;
          return json({}, 500);
        }) as typeof fetch,
        diskGuard: async () => ({
          ok: false,
          availableGb: 2,
          floorGb: 12,
          path: directory
        }),
        syncMetadata: async () => {
          metadata = true;
          return { inserted: 0 };
        }
      }
    });
    assert.equal(result.outcome, 'blocked');
    assert.equal(result.snapshot?.status, 'blocked');
    assert.equal(result.snapshot?.lastError?.message, 'DISK_FREE_SPACE_GUARD');
    assert.equal(result.snapshot?.executionAuthority, false);
    assert.equal(fetched, false);
    assert.equal(metadata, false);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
