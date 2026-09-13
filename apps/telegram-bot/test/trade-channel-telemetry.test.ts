import test from 'node:test';
import assert from 'node:assert/strict';
import { TradeChannelPollTelemetry } from '../src/trade-channel-telemetry';

test('trade-channel telemetry exposes an explicit never-polled state', () => {
  const telemetry = new TradeChannelPollTelemetry();
  assert.deepEqual(telemetry.metrics(), {
    tradeChannelLastPollAt: 'never',
    tradeChannelLastSuccessAt: 'never',
    tradeChannelLastStatus: 'never',
    tradeChannelLastLoaded: 0,
    tradeChannelLastSent: 0,
    tradeChannelLastAcknowledged: 0,
    tradeChannelLastFailed: 0,
    tradeChannelLastError: 'none'
  });
});

test('clean and partial poll outcomes update heartbeat counters without inventing success', () => {
  const telemetry = new TradeChannelPollTelemetry();
  telemetry.recordResult({
    status: 'completed', loaded: 3, sent: 2, acknowledged: 2, failed: 0
  }, new Date('2026-08-13T10:00:00.000Z'));
  assert.equal(telemetry.metrics().tradeChannelLastSuccessAt, '2026-08-13T10:00:00.000Z');
  assert.equal(telemetry.metrics().tradeChannelLastError, 'none');

  telemetry.recordResult({
    status: 'completed', loaded: 4, sent: 2, acknowledged: 1, failed: 1
  }, new Date('2026-08-13T10:01:00.000Z'));
  assert.deepEqual(telemetry.metrics(), {
    tradeChannelLastPollAt: '2026-08-13T10:01:00.000Z',
    tradeChannelLastSuccessAt: '2026-08-13T10:00:00.000Z',
    tradeChannelLastStatus: 'completed',
    tradeChannelLastLoaded: 4,
    tradeChannelLastSent: 2,
    tradeChannelLastAcknowledged: 1,
    tradeChannelLastFailed: 1,
    tradeChannelLastError: 'TRADE_CHANNEL_EVENT_FAILURES:1'
  });
});

test('malformed payloads and thrown polls remain visible until a clean poll succeeds', () => {
  const telemetry = new TradeChannelPollTelemetry();
  telemetry.recordResult({
    status: 'malformed', loaded: 0, sent: 0, acknowledged: 0, failed: 1
  }, new Date('2026-08-13T10:02:00.000Z'));
  assert.equal(telemetry.metrics().tradeChannelLastError, 'TRADE_CHANNEL_PENDING_PAYLOAD_MALFORMED');

  telemetry.recordException(
    new Error(`API_ACK_TIMEOUT\n${'x'.repeat(240)}`),
    new Date('2026-08-13T10:03:00.000Z')
  );
  const metrics = telemetry.metrics();
  assert.equal(metrics.tradeChannelLastStatus, 'exception');
  assert.equal(metrics.tradeChannelLastFailed, 1);
  assert.match(metrics.tradeChannelLastError, /^API_ACK_TIMEOUT x+$/);
  assert.ok(metrics.tradeChannelLastError.length <= 200);
  assert.equal(metrics.tradeChannelLastSuccessAt, 'never');
});
