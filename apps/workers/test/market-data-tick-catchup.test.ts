import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isMarketTimeframeSyncDue,
  marketTimeframeBoundaryMs,
  syncCurrentMarketTickForSymbol,
  syncDecisionMarketCandles,
  syncMarketResearch,
  syncMarketTicksForSymbol,
  tickCatchupStart
} from '../src/market-data-research';

const json = (payload: unknown, status = 200): Response => new Response(JSON.stringify(payload), {
  status,
  headers: { 'content-type': 'application/json' }
});

const tick = (timestamp: string, bid: number) => ({
  timestamp,
  bid,
  ask: bid + .0001,
  last: bid + .00005,
  volume: 1,
  volumeReal: 1,
  flags: 2
});

test('tick catch-up resumes from the persisted cursor with overlap and only uses lookback on bootstrap', () => {
  const now = new Date('2026-08-03T12:00:00.000Z').getTime();
  assert.equal(
    tickCatchupStart('2026-08-03T10:00:00.000Z', now, 300, 2_000),
    '2026-08-03T09:59:58.000Z'
  );
  assert.equal(
    tickCatchupStart(null, now, 300, 2_000),
    '2026-08-03T11:55:00.000Z'
  );
});

test('candle streams synchronize once per native timeframe boundary', () => {
  const at = Date.parse('2026-08-03T12:07:30.000Z');
  assert.equal(
    marketTimeframeBoundaryMs('M1', at),
    Date.parse('2026-08-03T12:07:00.000Z')
  );
  assert.equal(
    marketTimeframeBoundaryMs('M5', at),
    Date.parse('2026-08-03T12:05:00.000Z')
  );
  assert.equal(
    marketTimeframeBoundaryMs('H1', at),
    Date.parse('2026-08-03T12:00:00.000Z')
  );
  assert.equal(isMarketTimeframeSyncDue('M5', at, null), true);
  assert.equal(isMarketTimeframeSyncDue(
    'M5',
    at,
    Date.parse('2026-08-03T12:05:00.000Z')
  ), false);
  assert.equal(isMarketTimeframeSyncDue(
    'M5',
    Date.parse('2026-08-03T12:10:01.000Z'),
    Date.parse('2026-08-03T12:05:00.000Z')
  ), true);
});

test('tick catch-up drains multiple MT5 pages and persists every page before advancing', async () => {
  const historyFrom: string[] = [];
  const ingested: Array<Array<{ timestamp: string }>> = [];
  let historyPage = 0;
  const fetcher = (async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.pathname.endsWith('/market/ticks/cursor')) {
      return json({ success: true, data: { symbol: 'EURUSD', latestTickAt: '2026-08-03T09:00:00.000Z' } });
    }
    if (url.pathname === '/ticks/history') {
      historyFrom.push(url.searchParams.get('from_timestamp') ?? '');
      historyPage += 1;
      return historyPage === 1
        ? json([
            tick('2026-08-03T09:00:01.000Z', 1.1),
            tick('2026-08-03T09:00:01.500Z', 1.1001)
          ])
        : json([tick('2026-08-03T09:00:01.750Z', 1.1002)]);
    }
    if (url.pathname.endsWith('/market/ticks') && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as { ticks: Array<{ timestamp: string }> };
      ingested.push(body.ticks);
      return json({ success: true, data: { ticksInserted: body.ticks.length } });
    }
    return json({ error: 'UNEXPECTED_TEST_URL' }, 500);
  }) as typeof fetch;

  const result = await syncMarketTicksForSymbol({
    symbol: 'EURUSD',
    apiBase: 'http://api.test',
    engineBase: 'http://engine.test',
    internalSecret: 'test-secret',
    requestTimeout: 5_000,
    lookbackSeconds: 300,
    tickLimit: 2,
    maxPages: 4,
    overlapMilliseconds: 2_000,
    nowMs: new Date('2026-08-03T12:00:00.000Z').getTime(),
    fetcher
  });

  assert.deepEqual(historyFrom, [
    '2026-08-03T08:59:58.000Z',
    '2026-08-03T09:00:01.501Z'
  ]);
  assert.deepEqual(ingested.map((page) => page.length), [2, 1]);
  assert.equal(result.fetched, 3);
  assert.equal(result.stored, 3);
  assert.equal(result.pages, 2);
  assert.equal(result.persistedCursor, '2026-08-03T09:00:00.000Z');
  assert.equal(result.catchupThrough, '2026-08-03T09:00:01.750Z');
  assert.equal(result.catchupPending, false);
  assert.deepEqual(result.errors, []);
});

test('tick sync fails closed when the durable cursor cannot be read', async () => {
  let engineCalled = false;
  const fetcher = (async (input: string | URL | Request): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.host === 'engine.test') engineCalled = true;
    return json({ success: false, data: null, error: 'CURSOR_STORAGE_UNAVAILABLE' }, 503);
  }) as typeof fetch;

  const result = await syncMarketTicksForSymbol({
    symbol: 'XAUUSD',
    apiBase: 'http://api.test',
    engineBase: 'http://engine.test',
    internalSecret: 'test-secret',
    requestTimeout: 5_000,
    lookbackSeconds: 300,
    tickLimit: 100,
    maxPages: 4,
    overlapMilliseconds: 2_000,
    fetcher
  });

  assert.equal(engineCalled, false);
  assert.deepEqual(result.errors, ['CURSOR_STORAGE_UNAVAILABLE']);
  assert.equal(result.fetched, 0);
});

test('a bounded catch-up cycle reports pending work so the next durable-cursor cycle continues', async () => {
  const fetcher = (async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.pathname.endsWith('/market/ticks/cursor')) return json({ success: true, data: { latestTickAt: null } });
    if (url.pathname === '/ticks/history') return json([
      tick('2026-08-03T11:59:00.000Z', 1.1),
      tick('2026-08-03T11:59:00.500Z', 1.1001)
    ]);
    if (url.pathname.endsWith('/market/ticks') && init?.method === 'POST') {
      return json({ success: true, data: { ticksInserted: 2 } });
    }
    return json({}, 500);
  }) as typeof fetch;

  const result = await syncMarketTicksForSymbol({
    symbol: 'EURUSD',
    apiBase: 'http://api.test',
    engineBase: 'http://engine.test',
    internalSecret: 'test-secret',
    requestTimeout: 5_000,
    lookbackSeconds: 300,
    tickLimit: 2,
    maxPages: 1,
    overlapMilliseconds: 2_000,
    nowMs: new Date('2026-08-03T12:00:00.000Z').getTime(),
    fetcher
  });

  assert.equal(result.catchupPending, true);
  assert.equal(result.catchupThrough, '2026-08-03T11:59:00.500Z');
  assert.deepEqual(result.errors, []);
});

test('current decision tick is persisted separately and cannot advance history cursor', async () => {
  let observedBody: Record<string, unknown> | null = null;
  const now = Date.parse('2026-08-03T12:00:00.000Z');
  const fetcher = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.pathname === '/tick') {
      return json({
        available: true,
        symbol: 'EURUSD',
        brokerSymbol: 'EURUSD!',
        timestamp: '2026-08-03T11:59:59.000Z',
        brokerTimeOffsetSeconds: 10_800,
        bid: 1.1,
        ask: 1.1001,
        last: 0
      });
    }
    if (url.pathname.endsWith('/market/ticks') && init?.method === 'POST') {
      observedBody = JSON.parse(String(init.body)) as Record<string, unknown>;
      return json({ success: true, data: { ticksInserted: 1 } });
    }
    return json({ error: 'UNEXPECTED_TEST_URL' }, 500);
  }) as typeof fetch;

  const result = await syncCurrentMarketTickForSymbol({
    symbol: 'EURUSD',
    apiBase: 'http://api.test',
    engineBase: 'http://engine.test',
    internalSecret: 'test-secret',
    requestTimeout: 5_000,
    nowMs: now,
    fetcher
  });

  assert.equal(result.source, 'MT5_DECISION_TICK');
  assert.equal(result.fetched, 1);
  assert.equal(result.stored, 1);
  assert.deepEqual(result.errors, []);
  assert.equal(observedBody?.captureMode, 'live_snapshot');
  assert.equal(observedBody?.symbol, 'EURUSD');
});

test('live candle streams are persisted before historical tick catch-up starts', async () => {
  const environmentKeys = [
    'API_URL',
    'TRADING_ENGINE_URL',
    'API_INTERNAL_SECRET',
    'MARKET_DATA_SYMBOLS',
    'MARKET_DATA_TIMEFRAMES',
    'MARKET_DATA_HISTORY_BARS',
    'MARKET_TICK_SYNC_ENABLED',
    'MARKET_TICK_SYNC_LIMIT',
    'MARKET_TICK_CATCHUP_MAX_PAGES',
    'ECONOMIC_EVENT_REACTION_LABEL_ENABLED'
  ] as const;
  const previousEnvironment = Object.fromEntries(
    environmentKeys.map((key) => [key, process.env[key]])
  );
  const previousFetch = globalThis.fetch;
  const phases: string[] = [];
  process.env.API_URL = 'http://api.test';
  process.env.TRADING_ENGINE_URL = 'http://engine.test';
  process.env.API_INTERNAL_SECRET = 'test-secret';
  process.env.MARKET_DATA_SYMBOLS = 'EURUSD';
  process.env.MARKET_DATA_TIMEFRAMES = 'M1';
  process.env.MARKET_DATA_HISTORY_BARS = '300';
  process.env.MARKET_TICK_SYNC_ENABLED = 'true';
  process.env.MARKET_TICK_SYNC_LIMIT = '100';
  process.env.MARKET_TICK_CATCHUP_MAX_PAGES = '1';
  process.env.ECONOMIC_EVENT_REACTION_LABEL_ENABLED = 'false';
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    if (url.pathname === '/symbols') return json([{
      symbol: 'EURUSD',
      brokerSymbol: 'EURUSD',
      accountServer: 'Demo',
      observedAt: new Date().toISOString(),
      digits: 5,
      point: .00001,
      tickSize: .00001,
      tickValue: 1,
      contractSize: 100_000,
      volumeMin: .01,
      volumeMax: 100,
      volumeStep: .01,
      stopsLevel: 0,
      freezeLevel: 0,
      tradeMode: 4,
      fillingMode: 1,
      brokerTimeOffsetSeconds: 0
    }]);
    if (url.pathname.endsWith('/market/broker-symbols') && init?.method === 'POST') {
      return json({ success: true, data: { metadataInserted: 1, metadataMatched: 0 } });
    }
    if (url.pathname === '/candles') {
      phases.push('candles');
      return json([{
        timestamp: new Date(Date.now() - 60_000).toISOString(),
        open: 1.1,
        high: 1.101,
        low: 1.099,
        close: 1.1005,
        tickVolume: 100,
        spread: 12,
        qualityFlags: []
      }]);
    }
    if (url.pathname.endsWith('/market/candles') && init?.method === 'POST') {
      return json({ success: true, data: { candlesUpserted: 1, candlesUpdated: 0, featureRows: 1 } });
    }
    if (url.pathname.endsWith('/market/ticks/cursor')) {
      return json({ success: true, data: { latestTickAt: null } });
    }
    if (url.pathname === '/ticks/history') {
      phases.push('ticks');
      return json([]);
    }
    if (url.pathname.endsWith('/news-reactions/label') && init?.method === 'POST') {
      return json({ success: true, data: { labeled: 0 } });
    }
    return json({ success: false, error: `UNEXPECTED_TEST_URL:${url.pathname}` }, 500);
  }) as typeof fetch;

  try {
    const result = await syncMarketResearch();
    assert.deepEqual(phases, ['candles', 'ticks']);
    assert.ok(result.find((item) => item.source === 'MT5_MARKET_DATA'));
    assert.ok(result.find((item) => item.source === 'MT5_TICK_DATA'));
  } finally {
    globalThis.fetch = previousFetch;
    for (const key of environmentKeys) {
      const prior = previousEnvironment[key];
      if (prior === undefined) delete process.env[key];
      else process.env[key] = prior;
    }
  }
});

test('decision refresh captures a current tick plus M1 candles without draining archival jobs', async () => {
  const environmentKeys = [
    'API_URL',
    'TRADING_ENGINE_URL',
    'API_INTERNAL_SECRET',
    'MARKET_DATA_SYMBOLS',
    'MARKET_DATA_DECISION_BARS',
    'MARKET_TICK_SYNC_ENABLED',
    'ECONOMIC_EVENT_REACTION_LABEL_ENABLED'
  ] as const;
  const previousEnvironment = Object.fromEntries(
    environmentKeys.map((key) => [key, process.env[key]])
  );
  const previousFetch = globalThis.fetch;
  const paths: string[] = [];
  process.env.API_URL = 'http://api.test';
  process.env.TRADING_ENGINE_URL = 'http://engine.test';
  process.env.API_INTERNAL_SECRET = 'test-secret';
  process.env.MARKET_DATA_SYMBOLS = 'GBPUSD';
  process.env.MARKET_DATA_DECISION_BARS = '300';
  process.env.MARKET_TICK_SYNC_ENABLED = 'true';
  process.env.ECONOMIC_EVENT_REACTION_LABEL_ENABLED = 'true';
  globalThis.fetch = (async (
    input: string | URL | Request,
    init?: RequestInit
  ): Promise<Response> => {
    const url = new URL(input instanceof Request ? input.url : String(input));
    paths.push(url.pathname);
    if (url.pathname === '/tick') {
      return json({
        available: true,
        symbol: 'GBPUSD',
        brokerSymbol: 'GBPUSD!',
        timestamp: new Date(Date.now() - 1_000).toISOString(),
        brokerTimeOffsetSeconds: 10_800,
        bid: 1.25,
        ask: 1.2502,
        last: 0
      });
    }
    if (url.pathname.endsWith('/market/ticks') && init?.method === 'POST') {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      assert.equal(body.captureMode, 'live_snapshot');
      return json({ success: true, data: { ticksInserted: 1 } });
    }
    if (url.pathname === '/candles') {
      assert.equal(url.searchParams.get('timeframe'), 'M1');
      return json([{
        timestamp: new Date(Date.now() - 60_000).toISOString(),
        open: 1.25,
        high: 1.251,
        low: 1.249,
        close: 1.2505,
        tickVolume: 100,
        spread: 12,
        qualityFlags: []
      }]);
    }
    if (url.pathname.endsWith('/market/candles') && init?.method === 'POST') {
      return json({
        success: true,
        data: { candlesUpserted: 1, candlesUpdated: 0, featureRows: 1 }
      });
    }
    return json({ success: false, error: `UNEXPECTED_TEST_URL:${url.pathname}` }, 500);
  }) as typeof fetch;

  try {
    const result = await syncDecisionMarketCandles();
    assert.deepEqual(paths, [
      '/tick',
      '/v1/research/market/ticks',
      '/candles',
      '/v1/research/market/candles'
    ]);
    assert.equal(result.length, 2);
    assert.equal(result[0]?.source, 'MT5_DECISION_TICK');
    assert.equal(result[1]?.source, 'MT5_DECISION_M1');
    assert.equal(result[1]?.features, 1);
    assert.deepEqual(result.flatMap((item) => item.errors), []);
  } finally {
    globalThis.fetch = previousFetch;
    for (const key of environmentKeys) {
      const prior = previousEnvironment[key];
      if (prior === undefined) delete process.env[key];
      else process.env[key] = prior;
    }
  }
});
