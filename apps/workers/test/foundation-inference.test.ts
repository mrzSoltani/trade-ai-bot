import assert from 'node:assert/strict';
import test from 'node:test';
import {
  FOUNDATION_COORDINATOR_COMPATIBILITY,
  FOUNDATION_OHLCV_CONTRACT_VERSION,
  executeFoundationProviderJobs,
  foundationCliTimeoutMs,
  foundationProviderJobs,
  isFoundationInferenceTimeout,
  kronosCapabilityBlock,
  prepareFoundationCandleSeries
} from '../src/foundation-inference';

const M15_MS = 15 * 60 * 1_000;
const TIMESFM_REVISION = '1d952420fba87f3c6dee4f240de0f1a0fbc790e3';

test('foundation forecasts remain explicitly fail-closed for the M1 first-passage coordinator', () => {
  assert.equal(FOUNDATION_COORDINATOR_COMPATIBILITY.eligible, false);
  assert.equal(FOUNDATION_COORDINATOR_COMPATIBILITY.executionAuthority, false);
  assert.deepEqual(FOUNDATION_COORDINATOR_COMPATIBILITY.reasons, [
    'FOUNDATION_TIMEFRAME_NOT_EXACT_M1',
    'FOUNDATION_HORIZON_NOT_EXACT_COORDINATOR_HORIZON',
    'FOUNDATION_FIRST_PASSAGE_LABEL_FILL_COST_CONTRACT_UNAVAILABLE'
  ]);
});

const candles = (count = 70) => {
  const start = Date.parse('2026-08-08T00:00:00.000Z');
  return Array.from({ length: count }, (_, index) => {
    const close = 100 + index * 0.1;
    const open = close - 0.02;
    return {
      timestamp: (start + index * M15_MS) / 1_000,
      open,
      high: close + 0.08,
      low: open - 0.08,
      close,
      tickVolume: 1_000 + index,
      realVolume: null,
      spread: 12
    };
  });
};

test('foundation payload contains only causal closed OHLCV bars and future timestamps', () => {
  const source = candles();
  const latestOpen = Number(source.at(-1)!.timestamp) * 1_000;
  const prepared = prepareFoundationCandleSeries(
    source,
    'XAUUSD',
    64,
    4,
    latestOpen + M15_MS
  );

  assert.ok(prepared);
  assert.equal(prepared.marketDataContract.version, FOUNDATION_OHLCV_CONTRACT_VERSION);
  assert.equal(prepared.marketDataContract.pointInTimeSafe, true);
  assert.equal(prepared.marketDataContract.closedCandlesOnly, true);
  assert.equal(prepared.marketDataContract.timestampsAreBarOpen, true);
  assert.equal(prepared.marketDataContract.noFutureTargetLeakage, true);
  assert.equal(prepared.opens.length, 64);
  assert.equal(prepared.highs.length, 64);
  assert.equal(prepared.lows.length, 64);
  assert.equal(prepared.closes.length, 64);
  assert.equal(prepared.volumes.length, 64);
  assert.equal(prepared.volumeSemantics, 'broker_tick_volume');
  assert.equal(prepared.closes[0], source[6]!.close);
  assert.equal(prepared.volumes[0], source[6]!.tickVolume);
  assert.equal(prepared.timestamp, new Date(latestOpen + M15_MS).toISOString());
  assert.deepEqual(prepared.futureTimestamps, Array.from(
    { length: 4 },
    (_, index) => new Date(latestOpen + M15_MS + index * M15_MS).toISOString()
  ));
  assert.ok(prepared.transactionCostReturn > 0);
  assert.ok(prepared.fastProfitRiskReturn > 0);
});

test('foundation payload rejects a current candle that has not closed yet', () => {
  const source = candles(64);
  const latestOpen = Number(source.at(-1)!.timestamp) * 1_000;
  assert.equal(
    prepareFoundationCandleSeries(source, 'EURUSD', 64, 4, latestOpen + M15_MS - 1),
    null
  );
});

test('foundation payload rejects stale history instead of inventing gap candles', () => {
  const source = candles(64);
  const latestOpen = Number(source.at(-1)!.timestamp) * 1_000;
  assert.equal(
    prepareFoundationCandleSeries(source, 'EURUSD', 64, 4, latestOpen + M15_MS * 4),
    null
  );
});

test('foundation payload fails closed on invalid geometry or non-monotonic timestamps', () => {
  const invalidGeometry = candles(64);
  invalidGeometry[10]!.high = invalidGeometry[10]!.close - 1;
  const now = Number(invalidGeometry.at(-1)!.timestamp) * 1_000 + M15_MS;
  assert.equal(
    prepareFoundationCandleSeries(invalidGeometry, 'EURUSD', 64, 4, now),
    null
  );

  const duplicate = candles(64);
  duplicate[20]!.timestamp = duplicate[19]!.timestamp;
  assert.equal(
    prepareFoundationCandleSeries(duplicate, 'EURUSD', 64, 4, now),
    null
  );
});

test('foundation payload keeps broker tick volume semantics even when realVolume exists', () => {
  const source = candles(64).map((candle, index) => ({
    ...candle,
    realVolume: 200 + index
  }));
  const now = Number(source.at(-1)!.timestamp) * 1_000 + M15_MS;
  const prepared = prepareFoundationCandleSeries(source, 'EURUSD', 64, 2, now);
  assert.ok(prepared);
  assert.equal(prepared.volumeSemantics, 'broker_tick_volume');
  assert.equal(prepared.volumes[0], source[0]!.tickVolume);
});

test('missing official Kronos dependency or checkpoint maps to a blocked capability', () => {
  assert.equal(
    kronosCapabilityBlock(new Error('FOUNDATION_MODEL_CLI_1:{"detail":"KRONOS_OFFICIAL_DEPENDENCY_MISSING_SET_KRONOS_REPOSITORY_PATH"}')),
    'KRONOS_OFFICIAL_DEPENDENCY_MISSING'
  );
  assert.equal(
    kronosCapabilityBlock(new Error('KRONOS_CHECKPOINT_UNAVAILABLE:NeoQuasar/Kronos-mini:LOCAL_ONLY:FileNotFoundError')),
    'KRONOS_CHECKPOINT_UNAVAILABLE'
  );
  assert.equal(
    kronosCapabilityBlock(new Error('KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION')),
    'KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION'
  );
  assert.equal(kronosCapabilityBlock(new Error('FOUNDATION_MODEL_INVALID_JSON')), null);
});

test('foundation providers default to serial primary plus optional Kronos shadow', () => {
  assert.deepEqual(foundationProviderJobs({
    FOUNDATION_MODEL_PROVIDER: 'auto',
    FOUNDATION_MODEL_ID: 'amazon/chronos-bolt-tiny'
  }), [{
    key: 'foundation_primary',
    provider: 'auto',
    modelId: 'amazon/chronos-bolt-tiny',
    optional: false
  }, {
    key: 'kronos_optional_shadow',
    provider: 'kronos',
    modelId: 'NeoQuasar/Kronos-mini',
    optional: true
  }]);
  assert.equal(foundationProviderJobs({
    FOUNDATION_MODEL_PROVIDER: 'kronos',
    FOUNDATION_MODEL_ID: 'NeoQuasar/Kronos-small'
  }).length, 1);
});

test('foundation CLI has a bounded cold-start budget and recognizes timeout causes', () => {
  assert.equal(foundationCliTimeoutMs({}), 900_000);
  assert.equal(foundationCliTimeoutMs({
    FOUNDATION_MODEL_CLI_TIMEOUT_SECONDS: '60'
  }), 240_000);
  assert.equal(foundationCliTimeoutMs({
    FOUNDATION_MODEL_CLI_TIMEOUT_SECONDS: '9999'
  }), 3_600_000);
  assert.equal(
    isFoundationInferenceTimeout(new Error('FOUNDATION_MODEL_CLI_TIMEOUT')),
    true
  );
  assert.equal(
    isFoundationInferenceTimeout(new Error('FOUNDATION_MODEL_INVALID_JSON')),
    false
  );
});

test('explicit foundation job list is validated and does not gain implicit jobs', () => {
  const jobs = foundationProviderJobs({
    FOUNDATION_MODEL_JOBS: JSON.stringify([
      { key: 'bolt', provider: 'chronos', modelId: 'amazon/chronos-bolt-tiny' },
      {
        key: 'timesfm', provider: 'timesfm', modelId: 'google/timesfm-2.5-200m-pytorch',
        optional: true, intervalSeconds: 21_600, revision: TIMESFM_REVISION.toUpperCase()
      }
    ])
  });
  assert.equal(jobs.length, 2);
  assert.equal(jobs[1]?.optional, true);
  assert.equal(jobs[1]?.intervalSeconds, 21_600);
  assert.equal(jobs[1]?.revision, TIMESFM_REVISION);
  assert.throws(
    () => foundationProviderJobs({ FOUNDATION_MODEL_JOBS: '{bad json' }),
    /FOUNDATION_MODEL_JOBS_INVALID_JSON/
  );
  for (const intervalSeconds of [899, 604_801, 900.5, '21600', null]) {
    assert.throws(
      () => foundationProviderJobs({
        FOUNDATION_MODEL_JOBS: JSON.stringify([{
          provider: 'timesfm', modelId: 'google/timesfm-2.5-200m-pytorch', intervalSeconds
        }])
      }),
      /FOUNDATION_MODEL_JOB_INTERVAL_SECONDS_INVALID/
    );
  }
  for (const revision of ['', 'abc', `${TIMESFM_REVISION}0`, null, 42]) {
    assert.throws(
      () => foundationProviderJobs({
        FOUNDATION_MODEL_JOBS: JSON.stringify([{
          provider: 'timesfm', modelId: 'google/timesfm-2.5-200m-pytorch', revision
        }])
      }),
      /FOUNDATION_MODEL_JOB_REVISION_INVALID/
    );
  }
});

test('live provider cadence runs first, waits until due and keeps revision pinned', async () => {
  const series = prepareFoundationCandleSeries(
    candles(64),
    'XAUUSD',
    64,
    4,
    Number(candles(64).at(-1)!.timestamp) * 1_000 + M15_MS
  );
  assert.ok(series);
  let nowMs = Date.parse('2026-08-16T12:00:00.000Z');
  const calls: Array<Record<string, string>> = [];
  let recorded = 0;
  const runtime = {
    nowMs: () => nowMs,
    cadenceState: { lastStartedAtMs: new Map<string, number>() },
    infer: async (_payload: Record<string, unknown>, overrides: Record<string, string>) => {
      calls.push(overrides);
      return {
        modelVersion: 'google/timesfm-2.5-200m-pytorch@test',
        modelType: 'pretrained_foundation_forecast',
        modelFamily: 'timesfm_2_5',
        researchOnly: true as const,
        executionAllowed: false as const,
        shadowOnly: true as const,
        license: 'Apache-2.0',
        results: [{
          symbol: 'XAUUSD', timeframe: 'M15', prediction: 1 as const, confidence: 0.6,
          probabilities: { '-1': 0.2, '0': 0.2, '1': 0.6 }, expectedReturn: 0.001,
          medianReturn: 0.001, lowerReturn: -0.001, upperReturn: 0.002,
          edgeReturn: 0.0001, predictionLength: 4, contextLength: 64
        }]
      };
    },
    record: async () => {
      recorded += 1;
      return true;
    }
  };
  const jobs = [{
    key: 'timesfm', provider: 'timesfm' as const,
    modelId: 'google/timesfm-2.5-200m-pytorch', optional: true,
    intervalSeconds: 900, revision: TIMESFM_REVISION
  }];
  const payload = {
    predictionLength: 4,
    series: [{ symbol: 'XAUUSD', timeframe: 'M15', ...series }]
  };
  const available = [{ symbol: 'XAUUSD', series }];

  const first = await executeFoundationProviderJobs(jobs, payload, available, runtime);
  nowMs += 899_999;
  const waiting = await executeFoundationProviderJobs(jobs, payload, available, runtime);
  nowMs += 1;
  const due = await executeFoundationProviderJobs(jobs, payload, available, runtime);

  assert.equal(first[0]?.status, 'predicted');
  assert.deepEqual(waiting, [{
    symbol: 'XAUUSD',
    status: 'skipped',
    detail: 'FOUNDATION_PROVIDER_CADENCE_WAITING:timesfm'
  }]);
  assert.equal(due[0]?.status, 'predicted');
  assert.equal(calls.length, 2);
  assert.equal(recorded, 2);
  assert.deepEqual(calls[0], {
    FOUNDATION_MODEL_PROVIDER: 'timesfm',
    FOUNDATION_MODEL_ID: 'google/timesfm-2.5-200m-pytorch',
    FOUNDATION_MODEL_REVISION: TIMESFM_REVISION
  });
});

test('blocked optional Kronos is skipped after Chronos and cannot erase its prediction', async () => {
  const series = prepareFoundationCandleSeries(
    candles(64),
    'XAUUSD',
    64,
    4,
    Number(candles(64).at(-1)!.timestamp) * 1_000 + M15_MS
  );
  assert.ok(series);
  const calls: string[] = [];
  const results = await executeFoundationProviderJobs(
    [
      { key: 'chronos', provider: 'chronos', modelId: 'amazon/chronos-bolt-tiny', optional: false },
      { key: 'kronos', provider: 'kronos', modelId: 'NeoQuasar/Kronos-mini', optional: true }
    ],
    { predictionLength: 4, series: [{ symbol: 'XAUUSD', timeframe: 'M15', ...series }] },
    [{ symbol: 'XAUUSD', series }],
    {
      infer: async (_payload, overrides) => {
        calls.push(overrides.FOUNDATION_MODEL_PROVIDER!);
        if (overrides.FOUNDATION_MODEL_PROVIDER === 'kronos') {
          throw new Error('KRONOS_REPOSITORY_PATH_REQUIRED_FOR_OFFICIAL_SOURCE_VERIFICATION');
        }
        return {
          modelVersion: 'amazon/chronos-bolt-tiny@test',
          modelType: 'pretrained_foundation_forecast',
          modelFamily: 'amazon_chronos_bolt',
          researchOnly: true,
          executionAllowed: false,
          shadowOnly: true,
          license: 'Apache-2.0',
          results: [{
            symbol: 'XAUUSD', timeframe: 'M15', prediction: 1, confidence: 0.6,
            probabilities: { '-1': 0.2, '0': 0.2, '1': 0.6 }, expectedReturn: 0.001,
            medianReturn: 0.001, lowerReturn: -0.001, upperReturn: 0.002,
            edgeReturn: 0.0001, predictionLength: 4, contextLength: 64
          }]
        };
      },
      record: async () => true
    }
  );

  assert.deepEqual(calls, ['chronos', 'kronos']);
  assert.equal(results.length, 2);
  assert.equal(results[0]?.status, 'predicted');
  assert.match(results[0]?.detail ?? '', /FOUNDATION_SHADOW_PREDICTION_RECORDED:chronos/);
  assert.equal(results[1]?.status, 'skipped');
  assert.match(results[1]?.detail ?? '', /FOUNDATION_CAPABILITY_BLOCKED:kronos:KRONOS_REPOSITORY_PATH_REQUIRED/);
});

test('foundation timeout is deferred and does not launch another local provider', async () => {
  const series = prepareFoundationCandleSeries(
    candles(64),
    'XAUUSD',
    64,
    4,
    Number(candles(64).at(-1)!.timestamp) * 1_000 + M15_MS
  );
  assert.ok(series);
  const calls: string[] = [];
  const results = await executeFoundationProviderJobs(
    [
      { key: 'chronos', provider: 'chronos', modelId: 'amazon/chronos-bolt-tiny', optional: false },
      { key: 'kronos', provider: 'kronos', modelId: 'NeoQuasar/Kronos-mini', optional: true }
    ],
    { predictionLength: 4, series: [{ symbol: 'XAUUSD', timeframe: 'M15', ...series }] },
    [{ symbol: 'XAUUSD', series }],
    {
      infer: async (_payload, overrides) => {
        calls.push(overrides.FOUNDATION_MODEL_PROVIDER!);
        throw new Error('FOUNDATION_MODEL_CLI_TIMEOUT');
      },
      record: async () => {
        throw new Error('RECORD_MUST_NOT_RUN_AFTER_TIMEOUT');
      }
    }
  );
  assert.deepEqual(calls, ['chronos']);
  assert.deepEqual(results, [{
    symbol: 'XAUUSD',
    status: 'skipped',
    detail: 'FOUNDATION_INFERENCE_DEFERRED_TIMEOUT:chronos'
  }]);
});
