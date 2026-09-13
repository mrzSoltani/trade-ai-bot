import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildFoundationHistoricalCase,
  evaluateFoundationForecast,
  fetchFoundationHistoricalCandles,
  replaceFoundationHistoricalSnapshotFile,
  runFoundationHistoricalEvaluation,
  selectFoundationHistoricalCases
} from '../src/foundation-historical-evaluation';
import type {
  FoundationForecast,
  FoundationProviderJob,
  FoundationResponse
} from '../src/foundation-inference';

const candles = (count = 800, offset = 0) => Array.from({ length: count }, (_, index) => {
  const close = 1.10 + offset + index * .00001;
  return {
    timestamp: new Date(Date.UTC(2026, 0, 1) + index * 15 * 60_000).toISOString(),
    open: close - .000002,
    high: close + .00002,
    low: close - .00002,
    close,
    tickVolume: 100 + index,
    spread: 2
  };
});

test('historical candle loading is bounded and paginates beyond the broker 5000-bar cap', async () => {
  const starts: number[] = [];
  const requested: number[] = [];
  const fakeFetch = (async (input: string | URL | Request) => {
    const url = new URL(String(input));
    const start = Number(url.searchParams.get('start_pos'));
    const limit = Number(url.searchParams.get('limit'));
    starts.push(start);
    requested.push(limit);
    return {
      ok: true,
      status: 200,
      json: async () => Array.from({ length: limit }, (_, index) => ({
        timestamp: start + index,
        close: 1
      }))
    } as Response;
  }) as typeof fetch;
  const rows = await fetchFoundationHistoricalCandles('EURUSD', 11_000, fakeFetch);
  assert.equal(rows.length, 11_000);
  assert.deepEqual(starts, [0, 5_000, 10_000]);
  assert.deepEqual(requested, [5_000, 5_000, 1_000]);
});

test('historical snapshot replacement retries transient Windows reader locks', async () => {
  let attempts = 0;
  const waits: number[] = [];
  await replaceFoundationHistoricalSnapshotFile(
    'source.tmp',
    'snapshot.json',
    async () => {
      attempts += 1;
      if (attempts < 3) {
        const error = new Error('busy') as NodeJS.ErrnoException;
        error.code = 'EPERM';
        throw error;
      }
    },
    async (milliseconds) => { waits.push(milliseconds); }
  );
  assert.equal(attempts, 3);
  assert.deepEqual(waits, [25, 50]);
});

test('historical foundation cases are point-in-time safe and span old plus recent origins', () => {
  const rows = candles();
  const one = buildFoundationHistoricalCase(rows, 'EURUSD', 100, 64, 4);
  assert.ok(one);
  assert.equal(one.series.closes.length, 64);
  assert.equal(one.series.futureTimestamps.length, 4);
  assert.ok(Date.parse(one.originAt) < Date.parse(one.outcomeAt));
  assert.equal(one.series.marketDataContract.noFutureTargetLeakage, true);

  const selected = selectFoundationHistoricalCases(
    { EURUSD: rows, XAUUSD: candles(800, 100) },
    {
      contextLength: 64,
      predictionLength: 4,
      originStrideBars: 16,
      originsPerSymbol: 3
    }
  );
  assert.equal(selected.length, 6);
  assert.equal(new Set(selected.map((item) => item.caseKey)).size, 6);
  assert.equal(new Set(selected.map((item) => item.symbol)).size, 2);
  const eurusd = selected.filter((item) => item.symbol === 'EURUSD');
  assert.ok(Date.parse(eurusd.at(-1)!.originAt) > Date.parse(eurusd[0]!.originAt));
});

test('historical scoring keeps execution disabled and evaluates cost-aware direction', () => {
  const evaluationCase = buildFoundationHistoricalCase(candles(), 'EURUSD', 100, 64, 4)!;
  const job: FoundationProviderJob = {
    key: 'chronos_test', provider: 'chronos', modelId: 'amazon/chronos-bolt-tiny', optional: false
  };
  const response: FoundationResponse = {
    modelVersion: 'chronos-test-v1',
    modelType: 'pretrained_foundation_forecast',
    modelFamily: 'chronos_bolt',
    researchOnly: true,
    executionAllowed: false,
    shadowOnly: true,
    license: 'Apache-2.0',
    results: []
  };
  const forecast: FoundationForecast = {
    symbol: evaluationCase.symbol,
    timeframe: 'M15',
    timestamp: evaluationCase.originAt,
    prediction: 1,
    confidence: .8,
    probabilities: { '-1': .1, '0': .1, '1': .8 },
    expectedReturn: evaluationCase.actualReturn,
    medianReturn: evaluationCase.actualReturn,
    lowerReturn: -.01,
    upperReturn: .01,
    edgeReturn: 1e-7,
    predictionLength: 4,
    contextLength: 64
  };
  const point = evaluateFoundationForecast(job, response, forecast, evaluationCase);
  assert.equal(point.actual, 1);
  assert.equal(point.activeDirectionHit, true);
  assert.ok(point.directionalReturnAfterCost < evaluationCase.actualReturn);
  assert.equal(point.intervalCovered, true);
});

test('rolling-origin runner persists bounded diagnostic evidence without router promotion authority', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'foundation-history-'));
  const snapshot = path.join(directory, 'snapshot.json');
  const revision = '1d952420fba87f3c6dee4f240de0f1a0fbc790e3';
  const providerEnvironments: Array<Record<string, string>> = [];
  const previous = {
    FOUNDATION_HISTORICAL_EVAL_SNAPSHOT_PATH: process.env.FOUNDATION_HISTORICAL_EVAL_SNAPSHOT_PATH,
    FOUNDATION_MODEL_SYMBOLS: process.env.FOUNDATION_MODEL_SYMBOLS,
    FOUNDATION_MODEL_JOBS: process.env.FOUNDATION_MODEL_JOBS,
    FOUNDATION_HISTORICAL_EVAL_CONTEXT_LENGTH: process.env.FOUNDATION_HISTORICAL_EVAL_CONTEXT_LENGTH,
    FOUNDATION_HISTORICAL_EVAL_PREDICTION_LENGTH: process.env.FOUNDATION_HISTORICAL_EVAL_PREDICTION_LENGTH,
    FOUNDATION_HISTORICAL_EVAL_ORIGINS_PER_SYMBOL: process.env.FOUNDATION_HISTORICAL_EVAL_ORIGINS_PER_SYMBOL,
    FOUNDATION_HISTORICAL_EVAL_HISTORY_BARS: process.env.FOUNDATION_HISTORICAL_EVAL_HISTORY_BARS
  };
  try {
    process.env.FOUNDATION_HISTORICAL_EVAL_SNAPSHOT_PATH = snapshot;
    process.env.FOUNDATION_MODEL_SYMBOLS = 'EURUSD,XAUUSD';
    process.env.FOUNDATION_MODEL_JOBS = JSON.stringify([{
      key: 'chronos_test', provider: 'chronos', modelId: 'amazon/chronos-bolt-tiny',
      intervalSeconds: 604_800, revision
    }]);
    process.env.FOUNDATION_HISTORICAL_EVAL_CONTEXT_LENGTH = '64';
    process.env.FOUNDATION_HISTORICAL_EVAL_PREDICTION_LENGTH = '4';
    process.env.FOUNDATION_HISTORICAL_EVAL_ORIGINS_PER_SYMBOL = '2';
    process.env.FOUNDATION_HISTORICAL_EVAL_HISTORY_BARS = '800';
    const result = await runFoundationHistoricalEvaluation({
      now: () => new Date('2026-08-09T07:00:00Z'),
      fetchCandles: async (symbol) => candles(800, symbol === 'XAUUSD' ? 100 : 0),
      infer: async (payload, environment): Promise<FoundationResponse> => {
        providerEnvironments.push(environment);
        const series = payload.series as Array<Record<string, any>>;
        return {
          modelVersion: 'chronos-test-v1',
          modelType: 'pretrained_foundation_forecast',
          modelFamily: 'chronos_bolt',
          researchOnly: true,
          executionAllowed: false,
          shadowOnly: true,
          license: 'Apache-2.0',
          results: series.map((item): FoundationForecast => ({
            symbol: item.symbol,
            timeframe: 'M15',
            timestamp: item.timestamp,
            prediction: 1,
            confidence: .8,
            probabilities: { '-1': .1, '0': .1, '1': .8 },
            expectedReturn: .00004,
            medianReturn: .00004,
            lowerReturn: -.01,
            upperReturn: .01,
            edgeReturn: 1e-7,
            predictionLength: 4,
            contextLength: 64
          }))
        };
      }
    });
    assert.equal(result.status, 'completed');
    assert.equal(result.promotionEvidence, false);
    assert.equal(result.executionAllowed, false);
    assert.equal(result.points.length, 4);
    assert.equal(result.providers[0]?.metrics?.samples, 4);
    assert.deepEqual(providerEnvironments, [{
      FOUNDATION_MODEL_PROVIDER: 'chronos',
      FOUNDATION_MODEL_ID: 'amazon/chronos-bolt-tiny',
      FOUNDATION_MODEL_REVISION: revision
    }]);
    const stored = JSON.parse(await readFile(snapshot, 'utf8')) as Record<string, unknown>;
    assert.equal(stored.schemaVersion, 'foundation-rolling-origin-evaluation-v1');
  } finally {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await rm(directory, { recursive: true, force: true });
  }
});
