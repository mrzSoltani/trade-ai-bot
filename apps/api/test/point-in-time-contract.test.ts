import assert from 'node:assert/strict';
import test from 'node:test';
import {
  candlePointInTimeFields,
  datasetRowsHash,
  isPointInTimeVisible,
  MARKET_OBSERVATION_SCHEMA_VERSION,
  semanticTrainingRowsHash,
  semanticTrainingRowsHashCooperative,
  stableContentHash
} from '../src/research/point-in-time-contract';

test('closed candle availability begins at bar close and never at bar open', () => {
  const fields = candlePointInTimeFields({
    timestamp: '2026-07-23T10:00:00.000Z',
    timeframe: 'M5',
    ingestionTime: '2026-07-24T00:00:00.000Z'
  });

  assert.equal(fields.eventTime.toISOString(), '2026-07-23T10:00:00.000Z');
  assert.equal(fields.availableTime.toISOString(), '2026-07-23T10:05:00.000Z');
  assert.equal(fields.ingestionTime.toISOString(), '2026-07-24T00:00:00.000Z');
  assert.equal(fields.schemaVersion, MARKET_OBSERVATION_SCHEMA_VERSION);
  assert.equal(isPointInTimeVisible(fields, '2026-07-23T10:04:59.999Z'), false);
  assert.equal(isPointInTimeVisible(fields, '2026-07-23T10:05:00.000Z'), true);
});

test('cooperative training hash is identical to the synchronous contract', async () => {
  const context = { dataset: 'unified', stateVersion: 'v6' };
  const rows = Array.from({ length: 37 }, (_, index) => ({
    timestamp: new Date(1_700_000_000_000 + index * 60_000).toISOString(),
    symbol: index % 2 ? 'EURUSD' : 'XAUUSD',
    features: [index / 10, index / 20],
    labelDirection: index % 3 - 1,
    executionReturn: index / 10_000,
    transactionCost: .0001,
    processingTime: new Date().toISOString()
  }));
  assert.equal(
    await semanticTrainingRowsHashCooperative(context, rows, 4),
    semanticTrainingRowsHash(context, rows)
  );
});

test('a delayed source availability is retained instead of backdating knowledge', () => {
  const fields = candlePointInTimeFields({
    timestamp: '2026-07-23T10:00:00.000Z',
    timeframe: 'M1',
    availableTime: '2026-07-23T10:03:30.000Z'
  });
  assert.equal(fields.availableTime.toISOString(), '2026-07-23T10:03:30.000Z');
});

test('unknown availability is not point-in-time visible', () => {
  assert.equal(isPointInTimeVisible({}, '2026-07-23T10:00:00.000Z'), false);
  assert.equal(isPointInTimeVisible({ availableTime: null }, '2026-07-23T10:00:00.000Z'), false);
});

test('content hashes are stable across object key order and sensitive to row changes', () => {
  assert.equal(stableContentHash({ b: 2, a: 1 }), stableContentHash({ a: 1, b: 2 }));
  const left = datasetRowsHash({ stateVersion: 'v1' }, [{ timestamp: 'a', features: [1, 2] }]);
  const same = datasetRowsHash({ stateVersion: 'v1' }, [{ features: [1, 2], timestamp: 'a' }]);
  const changed = datasetRowsHash({ stateVersion: 'v1' }, [{ timestamp: 'a', features: [1, 3] }]);
  assert.equal(left, same);
  assert.notEqual(left, changed);
});

test('semantic training hash ignores operational clocks but tracks primary and impulse training inputs', () => {
  const context = { stateVersion: 'v5', featureNames: ['trend'] };
  const base = {
    timestamp: '2026-07-23T10:00:00.000Z',
    symbol: 'EURUSD',
    features: [0.5],
    labelDirection: 1,
    executionReturn: 0.002,
    executionLongReturn: 0.002,
    executionShortReturn: -0.002,
    transactionCost: 0.0001,
    impulseLabel: 1,
    impulseTier: 'strong',
    impulseTargetRiskReward: 1.5,
    impulseDefinitionVersion: 'impulse-v3',
    marketStructureFeatures: [0.2, 0.3],
    processingTime: '2026-07-25T10:00:00.000Z'
  };
  const initial = semanticTrainingRowsHash(context, [base]);
  const laterRequest = semanticTrainingRowsHash(context, [{
    ...base,
    processingTime: '2026-07-25T11:00:00.000Z',
    ingestionTime: '2026-07-25T10:59:59.000Z'
  }]);
  const changedFeature = semanticTrainingRowsHash(context, [{ ...base, features: [0.6] }]);
  const changedLabel = semanticTrainingRowsHash(context, [{ ...base, labelDirection: -1 }]);
  const changedCost = semanticTrainingRowsHash(context, [{ ...base, transactionCost: 0.0002 }]);
  const changedImpulse = semanticTrainingRowsHash(context, [{
    ...base,
    impulseTier: 'exceptional',
    impulseTargetRiskReward: 2
  }]);
  const changedSidecar = semanticTrainingRowsHash(context, [{
    ...base,
    marketStructureFeatures: [0.2, 0.4]
  }]);

  assert.equal(initial, laterRequest);
  assert.notEqual(initial, changedFeature);
  assert.notEqual(initial, changedLabel);
  assert.notEqual(initial, changedCost);
  assert.notEqual(initial, changedImpulse);
  assert.notEqual(initial, changedSidecar);
});

test('unsupported timeframes fail rather than assuming a duration', () => {
  assert.throws(
    () => candlePointInTimeFields({ timestamp: '2026-07-23T10:00:00.000Z', timeframe: 'M2' }),
    /UNSUPPORTED_POINT_IN_TIME_TIMEFRAME/
  );
});
