import assert from 'node:assert/strict';
import test from 'node:test';
import { BROKER_METADATA_VERSION, normalizeMt5Candles, normalizeMt5Ticks, syncMt5BrokerMetadata } from '../src/mt5-market-data';

test('MT5 candle normalization preserves broker clocks and does not turn missing real volume into zero', () => {
  const [candle] = normalizeMt5Candles([{
    timestamp: 1_753_267_200,
    sourceTimestamp: '2025-07-23T00:00:00.000Z',
    brokerTimestamp: '2025-07-23T03:00:00.000Z',
    brokerTimeOffsetSeconds: 10_800,
    brokerSymbol: 'EURUSD.a',
    open: 1.1,
    high: 1.2,
    low: 1.0,
    close: 1.15,
    tickVolume: 123,
    realVolume: null,
    spread: 9
  }]);

  assert.ok(candle);
  assert.equal(candle.brokerTimeOffsetSeconds, 10_800);
  assert.equal(candle.brokerSymbol, 'EURUSD.a');
  assert.equal(candle.realVolume, undefined);
  assert.equal(normalizeMt5Candles([{ timestamp: 'invalid', open: 1, high: 2, low: 0, close: 1, tickVolume: 1, spread: 1 }]).length, 0);
  assert.equal(normalizeMt5Candles([{ timestamp: 1_753_267_200, open: 1.1, high: 1.09, low: 1.0, close: 1.1, tickVolume: 1, spread: 1 }]).length, 0);
  assert.equal(normalizeMt5Candles([{ timestamp: 1_753_267_200, open: 1.1, high: 1.2, low: 1.0, close: 1.1, tickVolume: -1, spread: 1 }]).length, 0);
  assert.equal(normalizeMt5Candles([{ timestamp: 1_753_267_200, open: 1.1, high: 1.2, low: 1.0, close: 1.1, tickVolume: 1, spread: -1 }]).length, 0);
});

test('MT5 tick normalization preserves millisecond timestamps and rejects crossed quotes', () => {
  const ticks = normalizeMt5Ticks([{
    timestamp: '2026-07-23T12:00:00.123Z',
    brokerTimestamp: '2026-07-23T15:00:00.123Z',
    brokerTimeOffsetSeconds: 10_800,
    bid: 1.1,
    ask: 1.1001,
    last: 1.10005,
    flags: 134
  }, {
    timestamp: '2026-07-23T12:00:01.000Z',
    bid: 1.2,
    ask: 1.1
  }]);
  assert.equal(ticks.length, 1);
  assert.equal(ticks[0]?.timestamp, '2026-07-23T12:00:00.123Z');
  assert.equal(ticks[0]?.flags, 134);
});

test('MT5 tick normalization accepts the normal Forex last=0 sentinel', () => {
  const ticks = normalizeMt5Ticks([{
    timestamp: '2026-08-03T15:00:00.066Z',
    bid: 1.15135,
    ask: 1.15147,
    last: 0,
    volume: 0,
    volumeReal: 0,
    flags: 1026
  }]);

  assert.equal(ticks.length, 1);
  assert.equal(ticks[0]?.bid, 1.15135);
  assert.equal(ticks[0]?.ask, 1.15147);
  assert.equal(ticks[0]?.last, undefined);
  assert.equal(ticks[0]?.volume, 0);
  assert.equal(normalizeMt5Ticks([{
    timestamp: '2026-08-03T15:00:00.066Z', bid: 1.1, ask: 1.2, last: -1
  }]).length, 0);
});

test('broker metadata synchronization validates MT5 fields and writes the versioned contract', async () => {
  const originalFetch = globalThis.fetch;
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    requests.push({ url, init });
    if (url.endsWith('/symbols')) {
      return new Response(JSON.stringify([{
        symbol: 'EURUSD',
        brokerSymbol: 'EURUSD.a',
        accountServer: 'demo-server',
        observedAt: '2026-07-23T12:00:00.000Z',
        digits: 5,
        point: .00001,
        tickSize: .00001,
        tickValue: 1,
        contractSize: 100_000,
        volumeMin: .01,
        volumeMax: 100,
        volumeStep: .01,
        stopsLevel: 10,
        freezeLevel: 0,
        tradeMode: 4,
        fillingMode: 2,
        brokerTimeOffsetSeconds: 10_800
      }]), { status: 200, headers: { 'content-type': 'application/json' } });
    }
    return new Response(JSON.stringify({
      success: true,
      data: { metadataInserted: 1, metadataMatched: 0 },
      error: null
    }), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  try {
    const result = await syncMt5BrokerMetadata({
      engineBase: 'http://engine',
      apiBase: 'http://api',
      internalSecret: 'test-secret',
      timeoutMs: 5_000
    });
    assert.deepEqual(result, { inserted: 1, matched: 0 });
    const body = JSON.parse(String(requests[1]?.init?.body)) as Record<string, unknown>;
    assert.equal(body.metadataVersion, BROKER_METADATA_VERSION);
    assert.equal((requests[1]?.init?.headers as Record<string, string>)['x-internal-secret'], 'test-secret');
  } finally {
    globalThis.fetch = originalFetch;
  }
});
