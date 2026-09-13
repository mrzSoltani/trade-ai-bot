import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CAUSAL_SEQUENCE_CONTRACT_VERSION,
  prepareCausalSequenceLane
} from '../src/research/causal-sequence-contract';

const minuteRows = (
  count: number,
  options: {
    symbol?: string;
    start?: string;
    windowId?: string;
    gapAt?: number;
    nextWindowAt?: number;
  } = {}
): Array<Record<string, unknown>> => {
  const start = new Date(options.start ?? '2026-07-27T08:00:00.000Z').getTime();
  return Array.from({ length: count }, (_, index) => {
    const gap = options.gapAt !== undefined && index >= options.gapAt ? 60_000 : 0;
    const timestamp = new Date(start + index * 60_000 + gap).toISOString();
    return {
      symbol: options.symbol ?? 'EURUSD',
      timestamp,
      availableTime: timestamp,
      sourceWindowId:
        options.nextWindowAt !== undefined && index >= options.nextWindowAt
          ? `${options.windowId ?? 'window-a'}-next`
          : options.windowId ?? 'window-a',
      features: [index / 100, 1],
      labelDirection: index % 3 === 0 ? 1 : 0
    };
  });
};

test('builds exact 64-step symbol-local sequences without padding', () => {
  const lane = prepareCausalSequenceLane([
    ...minuteRows(65, { symbol: 'EURUSD', windowId: 'eur-window' }),
    ...minuteRows(64, { symbol: 'GBPUSD', windowId: 'gbp-window' })
  ], 2);

  assert.equal(lane.contract.version, CAUSAL_SEQUENCE_CONTRACT_VERSION);
  assert.equal(lane.contract.sequenceLength, 64);
  assert.equal(lane.contract.padding, 'none');
  assert.equal(lane.anchors.length, 3);
  assert.equal(
    lane.anchors.filter((anchor) => anchor.symbol === 'EURUSD').length,
    2
  );
  assert.equal(
    lane.anchors.filter((anchor) => anchor.symbol === 'GBPUSD').length,
    1
  );
  assert.ok(lane.anchors.every((anchor) => anchor.sequenceLength === 64));
});

test('resets on exact-cadence gaps and explicit source-window boundaries', () => {
  const gapLane = prepareCausalSequenceLane(
    minuteRows(80, { gapAt: 40 }),
    2
  );
  const boundaryLane = prepareCausalSequenceLane(
    minuteRows(80, { nextWindowAt: 40 }),
    2
  );

  assert.equal(gapLane.anchors.length, 0);
  assert.equal(gapLane.diagnostics.gapResets, 1);
  assert.equal(boundaryLane.anchors.length, 0);
  assert.equal(boundaryLane.diagnostics.windowResets, 1);
});

test('fails closed on future availability and never pads a shortened run', () => {
  const rows = minuteRows(64);
  rows[20] = {
    ...rows[20],
    availableTime: new Date(
      new Date(String(rows[20]?.timestamp)).getTime() + 1
    ).toISOString()
  };
  const lane = prepareCausalSequenceLane(rows, 2);

  assert.equal(lane.diagnostics.futureAvailabilityRows, 1);
  assert.equal(lane.rows.length, 63);
  assert.equal(lane.anchors.length, 0);
});

test('excludes synthetic weekend rows and deduplicates symbol timestamps', () => {
  const weekday = minuteRows(64);
  const duplicate = { ...weekday[0], sourceWindowId: 'window-z' };
  const weekend = minuteRows(5, {
    start: '2026-08-01T12:00:00.000Z',
    windowId: 'weekend'
  });
  const lane = prepareCausalSequenceLane(
    [...weekday, duplicate, ...weekend],
    2
  );

  assert.equal(lane.diagnostics.duplicateRows, 1);
  assert.equal(lane.diagnostics.closedSessionRows, 5);
  assert.equal(lane.anchors.length, 1);
  assert.ok(lane.rows.every((row) => row.symbol === 'EURUSD'));
});
