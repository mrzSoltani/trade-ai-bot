import assert from 'node:assert/strict';
import test from 'node:test';
import {
  brokerMinimumDistanceLineageFromPlan
} from '../src/broker-minimum-distance-lineage';

const observedAt = '2026-08-21T12:34:56.000Z';
const plan = (overrides: Record<string, unknown> = {}) => ({
  broker_symbol: 'XAUUSD',
  broker_minimum_distance_lineage: {
    contract_version: 'broker-minimum-distance-lineage-v1',
    broker_symbol: 'XAUUSD',
    stops_level: 25,
    point: .01,
    broker_minimum_distance_price: .25,
    observed_at: observedAt,
    metadata_version: 'mt5-symbol-info-runtime-v1',
    provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point',
    ...overrides
  }
});

test('parses the exact versioned MT5 stops-level observation', () => {
  assert.deepEqual(brokerMinimumDistanceLineageFromPlan(plan()), {
    contractVersion: 'broker-minimum-distance-lineage-v1',
    brokerSymbol: 'XAUUSD',
    stopsLevel: 25,
    point: .01,
    brokerMinimumDistancePrice: .25,
    observedAt,
    metadataVersion: 'mt5-symbol-info-runtime-v1',
    provenance: 'MetaTrader5.symbol_info.trade_stops_level_x_point'
  });
});

test('fails closed on inconsistent arithmetic or unversioned telemetry', () => {
  assert.equal(brokerMinimumDistanceLineageFromPlan(plan({
    broker_minimum_distance_price: .20
  })), null);
  assert.equal(brokerMinimumDistanceLineageFromPlan(plan({
    contract_version: undefined
  })), null);
  assert.equal(brokerMinimumDistanceLineageFromPlan({
    broker_symbol: 'XAUUSD',
    broker_minimum_distance_price: .25
  }), null);
});

test('rejects broker-symbol conflicts without changing the order plan', () => {
  const value = plan({ broker_symbol: 'GOLD' });
  assert.equal(brokerMinimumDistanceLineageFromPlan(value), null);
  assert.equal(value.broker_symbol, 'XAUUSD');
});
