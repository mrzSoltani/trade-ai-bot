import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isForexWeekendSessionClosed,
  isMarketResearchSyncDue
} from '../src/forex-market-session';
import { isConservativeForexSessionClosed } from '../src/unified-market-inference';
import { sequenceMarketSessionClosed } from '../src/unified-sequence-challenger-inference';

test('New York summer weekend boundary maps to 21:00 UTC', () => {
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-07-24T20:59:59Z')),
    false
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-07-24T21:00:00Z')),
    true
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-07-26T20:59:59Z')),
    true
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-07-26T21:00:00Z')),
    false
  );
});

test('New York winter weekend boundary maps to 22:00 UTC', () => {
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-01-09T21:59:59Z')),
    false
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-01-09T22:00:00Z')),
    true
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-01-11T21:59:59Z')),
    true
  );
  assert.equal(
    isForexWeekendSessionClosed(Date.parse('2026-01-11T22:00:00Z')),
    false
  );
});

test('Unified and sequence inference share the same fail-closed session gate', () => {
  const samples = [
    Date.parse('2026-07-22T12:00:00Z'),
    Date.parse('2026-07-25T12:00:00Z'),
    Date.parse('2026-07-26T21:00:00Z'),
    Date.parse('2026-01-11T21:59:59Z'),
    Number.NaN
  ];

  for (const sample of samples) {
    const expected = isForexWeekendSessionClosed(sample);
    assert.equal(isConservativeForexSessionClosed(sample), expected);
    assert.equal(sequenceMarketSessionClosed(sample), expected);
  }
});

test('market research sync backs off while the Forex session is closed', () => {
  const saturday = Date.parse('2026-08-01T16:00:00.000Z');
  assert.equal(isMarketResearchSyncDue({
    nowMs: saturday,
    lastCompletedAtMs: 0,
    openIntervalMs: 60_000,
    closedIntervalMs: 900_000
  }), true);
  assert.equal(isMarketResearchSyncDue({
    nowMs: saturday,
    lastCompletedAtMs: saturday - 60_000,
    openIntervalMs: 60_000,
    closedIntervalMs: 900_000
  }), false);
  assert.equal(isMarketResearchSyncDue({
    nowMs: saturday,
    lastCompletedAtMs: saturday - 900_000,
    openIntervalMs: 60_000,
    closedIntervalMs: 900_000
  }), true);
});

test('market research sync keeps the fast cadence while the session is open', () => {
  const monday = Date.parse('2026-08-03T16:00:00.000Z');
  assert.equal(isMarketResearchSyncDue({
    nowMs: monday,
    lastCompletedAtMs: monday - 59_999,
    openIntervalMs: 60_000,
    closedIntervalMs: 900_000
  }), false);
  assert.equal(isMarketResearchSyncDue({
    nowMs: monday,
    lastCompletedAtMs: monday - 60_000,
    openIntervalMs: 60_000,
    closedIntervalMs: 900_000
  }), true);
});
