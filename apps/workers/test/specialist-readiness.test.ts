import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertSpecialistShadowScope,
  specialistStatus
} from '../src/specialist-shadow-contract';
import {
  TrueL2Collector,
  buildCausalCandlestickTensor,
  buildPitGraphManifest,
  validateL2Snapshots,
  validatePitGraphManifest,
  validateVisionManifest,
  type ClosedCandle,
  type L2Snapshot,
  type PitGraphObservation
} from '../src/specialist-readiness';

const iso = (minute: number): string =>
  new Date(Date.UTC(2026, 0, 5, 0, minute)).toISOString();

test('common specialist contract permanently blocks execution authority', () => {
  const status = specialistStatus('cross_asset_gnn', 'blocked', ['NO_DATA']);
  assert.doesNotThrow(() => assertSpecialistShadowScope(status));
  assert.throws(
    () => assertSpecialistShadowScope({ ...status, executionAllowed: true }),
    /SPECIALIST_SHADOW_SCOPE_VIOLATION/
  );
  assert.equal(status.effectiveDecisionWeight, 0);
});

test('PIT graph builder aligns three assets and excludes unavailable observations', () => {
  const symbols = ['EURUSD', 'GBPUSD', 'XAUUSD'];
  const rows: PitGraphObservation[] = [];
  for (let minute = 0; minute < 300; minute += 1) {
    for (let index = 0; index < symbols.length; index += 1) {
      rows.push({
        symbol: symbols[index]!,
        timestamp: iso(minute),
        availableAt: iso(minute),
        logReturn: Math.sin(minute / 9) * (index + 1) * 0.0001
      });
    }
  }
  rows.push({
    symbol: 'EURUSD',
    timestamp: iso(300),
    availableAt: iso(301),
    logReturn: 999
  });
  const manifest = buildPitGraphManifest(rows, iso(301));
  assert.ok(manifest);
  assert.equal(manifest.alignment.commonTimestampCount, 300);
  assert.equal(manifest.provenance.pointInTimeSafe, true);
  assert.equal(validatePitGraphManifest(manifest).status, 'ready');
  assert.equal(validatePitGraphManifest(null).status, 'blocked');
});

test('vision tensor is causal but remains blocked without paired OOS incremental value', () => {
  const candles: ClosedCandle[] = Array.from({ length: 64 }, (_, index) => {
    const open = 2_000 + index;
    const close = open + (index % 2 === 0 ? 0.4 : -0.3);
    return {
      timestamp: iso(index),
      availableAt: iso(index + 1),
      open,
      high: Math.max(open, close) + 0.2,
      low: Math.min(open, close) - 0.2,
      close,
      tickVolume: 100 + index
    };
  });
  const manifest = buildCausalCandlestickTensor('XAUUSD', candles, iso(64));
  assert.ok(manifest);
  assert.deepEqual(manifest.shape, [5, 64]);
  const waiting = validateVisionManifest(manifest);
  assert.equal(waiting.status, 'blocked');
  assert.ok(waiting.readiness.blockers.includes('VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN'));
  const proven = validateVisionManifest({
    ...manifest,
    oosIncrementalValue: {
      baselineModelVersion: 'causal-tcn-v1',
      pairedPurgedFolds: 4,
      pairedOosSamples: 800,
      netReturnDifference: 0.01,
      confidenceIntervalLower: 0.001
    }
  });
  assert.equal(proven.status, 'ready');
  assert.equal(buildCausalCandlestickTensor('XAUUSD', candles, iso(50)), null);
});

const l2Snapshot = (sequence: number): L2Snapshot => ({
  symbol: 'TEST',
  eventTime: new Date(Date.UTC(2026, 0, 5, 0, 0, 0, sequence)).toISOString(),
  receivedAt: new Date(Date.UTC(2026, 0, 5, 0, 0, 0, sequence + 1)).toISOString(),
  sequence,
  sourceKind: 'exchange_or_broker_true_l2',
  bids: Array.from({ length: 10 }, (_, index) => ({ price: 100 - index * 0.01, quantity: 1 + index })),
  asks: Array.from({ length: 10 }, (_, index) => ({ price: 100.01 + index * 0.01, quantity: 1 + index }))
});

test('TLOB/LiT readiness accepts true sequenced L2 only, never a candle proxy', () => {
  const snapshots = Array.from({ length: 256 }, (_, index) => l2Snapshot(index));
  assert.equal(validateL2Snapshots(snapshots).status, 'ready');
  const collector = new TrueL2Collector();
  snapshots.forEach((snapshot) => assert.equal(collector.append(snapshot), true));
  assert.equal(collector.readiness().status, 'ready');
  assert.equal(collector.append(l2Snapshot(200)), false);
  const candleProxy = snapshots.map((snapshot) => ({ ...snapshot, sourceKind: 'candle_proxy' as never }));
  const blocked = validateL2Snapshots(candleProxy);
  assert.equal(blocked.status, 'blocked');
  assert.equal(blocked.readiness.evidence?.candleProxyAccepted, false);
});

