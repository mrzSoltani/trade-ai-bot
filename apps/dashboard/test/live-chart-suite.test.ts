import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CHART_TELEMETRY_SOURCE_TOTAL,
  chartTelemetryAvailability,
  chartTelemetryStatusText,
  latestTelemetryWatermark
} from '../lib/chart-telemetry';

test('chart telemetry is live only when every configured source is available', () => {
  const complete = chartTelemetryAvailability({
    available: CHART_TELEMETRY_SOURCE_TOTAL,
    total: CHART_TELEMETRY_SOURCE_TOTAL
  });
  assert.equal(complete.connection, 'live');
  assert.equal(
    chartTelemetryStatusText(complete.connection, complete),
    `اتصال ${CHART_TELEMETRY_SOURCE_TOTAL} منبع برقرار است`
  );

  const partial = chartTelemetryAvailability({
    available: CHART_TELEMETRY_SOURCE_TOTAL - 1,
    total: CHART_TELEMETRY_SOURCE_TOTAL
  });
  assert.equal(partial.connection, 'partial');
  assert.equal(
    chartTelemetryStatusText(partial.connection, partial),
    `دادهٔ ناقص ${CHART_TELEMETRY_SOURCE_TOTAL - 1}/${CHART_TELEMETRY_SOURCE_TOTAL}`
  );

  const unexpectedContract = chartTelemetryAvailability({
    available: CHART_TELEMETRY_SOURCE_TOTAL,
    total: CHART_TELEMETRY_SOURCE_TOTAL + 1
  });
  assert.equal(unexpectedContract.connection, 'partial');
  assert.notEqual(
    chartTelemetryStatusText(unexpectedContract.connection, unexpectedContract),
    `اتصال ${CHART_TELEMETRY_SOURCE_TOTAL} منبع برقرار است`
  );

  const malformedCount = chartTelemetryAvailability({
    available: CHART_TELEMETRY_SOURCE_TOTAL + 1,
    total: CHART_TELEMETRY_SOURCE_TOTAL
  });
  assert.equal(malformedCount.connection, 'stale');
  assert.equal(malformedCount.available, 0);
});

test('data freshness comes from observation watermarks, never response generatedAt', () => {
  assert.equal(latestTelemetryWatermark({
    brokerAccount: '2026-08-08T12:00:00Z',
    marketDecision: '2026-08-08T12:05:00Z',
    historicalFastProfit: '2026-08-07T23:59:00Z',
    rlFeedback: 'invalid'
  }), '2026-08-08T12:05:00.000Z');
  assert.equal(latestTelemetryWatermark({}), null);
});

test('missing telemetry stays stale and reports the last known source coverage', () => {
  const missing = chartTelemetryAvailability({});
  assert.deepEqual(missing, {
    available: 0,
    total: CHART_TELEMETRY_SOURCE_TOTAL,
    connection: 'stale'
  });
  assert.equal(
    chartTelemetryStatusText(missing.connection, missing),
    `نمایش آخرین دادهٔ معتبر · منابع 0/${CHART_TELEMETRY_SOURCE_TOTAL}`
  );
  assert.equal(
    chartTelemetryStatusText('refreshing', { available: 4, total: CHART_TELEMETRY_SOURCE_TOTAL }),
    'در حال دریافت دادهٔ تازه'
  );
});
