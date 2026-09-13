import assert from 'node:assert/strict';
import test from 'node:test';
import { buildForexFactoryFeatures, FOREX_FACTORY_FEATURE_NAMES, parseEconomicNumber } from '../src/research/economic-event-features';

test('economic number parser handles common calendar values', () => {
  assert.equal(parseEconomicNumber('1.2K'), 1200);
  assert.equal(parseEconomicNumber('(2.5%)'), -2.5);
  assert.equal(parseEconomicNumber('N/A'), null);
});

test('future actual value never leaks into surprise features', () => {
  const decisionAt = new Date('2026-07-20T12:00:00.000Z');
  const context = buildForexFactoryFeatures('EURUSD', decisionAt, [{
    source: 'FOREX_FACTORY', currency: 'USD', scheduledAt: '2026-07-20T12:10:00.000Z', impactLevel: 'high', actual: '9', forecast: '1', previous: '1'
  }]);
  assert.equal(context.blackout, true);
  assert.equal(context.features[0], 1);
  assert.equal(context.features[8], 0);
  assert.equal(context.features.length, FOREX_FACTORY_FEATURE_NAMES.length);
});

test('released quote-currency surprise is oriented to the traded symbol', () => {
  const context = buildForexFactoryFeatures('EURUSD', new Date('2026-07-20T12:15:00.000Z'), [{
    source: 'FOREX_FACTORY', currency: 'USD', scheduledAt: '2026-07-20T12:00:00.000Z', impactLevel: 'high', actual: '2', forecast: '1', previous: '1'
  }]);
  assert.equal(context.features[5], 1);
  assert.ok(context.features[8] < 0, 'positive USD surprise should be bearish for EURUSD');
});
