import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildCrossMarketContext
} from '../src/research/cross-market-context';
import type {
  UnifiedCandle,
  UnifiedTimeframe
} from '../src/research/multi-timeframe-state';

function series(
  timeframe: 'M5' | 'M15' | 'H1',
  direction: 1 | -1
): UnifiedCandle[] {
  const minutes = timeframe === 'M5' ? 5 : timeframe === 'M15' ? 15 : 60;
  const start = Date.parse('2026-08-01T00:00:00.000Z');
  return Array.from({ length: 24 }, (_, index) => {
    const wave = ((index % 4) - 1.5) * .00002;
    const close = 100 * Math.exp((direction * index * .0002) + wave);
    const timestamp = new Date(start + (index * minutes * 60_000));
    return {
      timestamp,
      availableTime: new Date(timestamp.getTime() + (minutes * 60_000)),
      open: close * .9999,
      high: close * 1.0002,
      low: close * .9998,
      close
    };
  });
}

test('cross-market context is causal, excludes the target and maps broad USD strength', () => {
  const map = new Map<string, Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>>();
  for (const timeframe of ['M5', 'M15', 'H1'] as const) {
    map.set('GBPUSD', { ...map.get('GBPUSD'), [timeframe]: series(timeframe, -1) });
    map.set('USDJPY', { ...map.get('USDJPY'), [timeframe]: series(timeframe, 1) });
    map.set('XAUUSD', { ...map.get('XAUUSD'), [timeframe]: series(timeframe, -1) });
  }
  const decisionAt = new Date('2026-08-02T06:00:00.000Z');
  const context = buildCrossMarketContext('EURUSD', decisionAt, map);
  assert.equal(context.schemaVersion, 'cross-market-context-v1');
  assert.equal(context.contributorCount, 9);
  assert.equal(context.coverage, 1);
  assert.ok(context.usdStrength > 0);
  assert.ok(context.targetDirectionalSupport < 0);
});

test('missing feeds shrink cross-market authority instead of fabricating coverage', () => {
  const map = new Map<string, Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>>();
  map.set('USDJPY', { M5: series('M5', 1) });
  const context = buildCrossMarketContext(
    'EURUSD',
    new Date('2026-08-02T06:00:00.000Z'),
    map
  );
  assert.equal(context.contributorCount, 1);
  assert.equal(context.coverage, 1 / 9);
  assert.ok(Math.abs(context.targetDirectionalSupport) < .12);
});

test('Dow Jones receives cross-market regime coverage without a fabricated USD direction', () => {
  const map = new Map<string, Partial<Record<UnifiedTimeframe, UnifiedCandle[]>>>();
  for (const timeframe of ['M5', 'M15', 'H1'] as const) {
    map.set('EURUSD', { ...map.get('EURUSD'), [timeframe]: series(timeframe, -1) });
    map.set('GBPUSD', { ...map.get('GBPUSD'), [timeframe]: series(timeframe, -1) });
    map.set('USDJPY', { ...map.get('USDJPY'), [timeframe]: series(timeframe, 1) });
    map.set('XAUUSD', { ...map.get('XAUUSD'), [timeframe]: series(timeframe, -1) });
  }
  const context = buildCrossMarketContext(
    'DJIUSD',
    new Date('2026-08-02T06:00:00.000Z'),
    map
  );
  assert.equal(context.contributorCount, 12);
  assert.equal(context.coverage, 1);
  assert.ok(context.usdStrength > 0);
  assert.equal(context.targetDirectionalSupport, 0);
});
