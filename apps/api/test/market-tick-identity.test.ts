import assert from 'node:assert/strict';
import test from 'node:test';
import {
  MARKET_TICK_IDENTITY_VERSION,
  marketTickIdentityKey,
  ResearchService
} from '../src/research/research.module';

const identity = (brokerSymbol: string) => marketTickIdentityKey({
  symbol: 'XAUUSD',
  brokerSymbol,
  accountServer: 'Demo-Server',
  eventTime: '2026-08-12T10:00:00.123Z',
  bid: 4380,
  ask: 4380.1,
  last: null,
  flags: 6
});

test('market tick v2 identity is deterministic and broker-qualified', () => {
  assert.match(identity('XAUUSD.raw'), /^[a-f0-9]{64}$/);
  assert.equal(identity('XAUUSD.raw'), identity('XAUUSD.raw'));
  assert.notEqual(identity('XAUUSD.raw'), identity('GOLD.pro'));
});

test('same event and quote from two broker symbols produce two insert identities', async () => {
  let writes: Array<Record<string, any>> = [];
  const metadata = {
    find: () => ({ sort: () => ({ lean: async () => [] }) })
  };
  const ticks = {
    bulkWrite: async (value: Array<Record<string, any>>) => {
      writes = value;
      return { upsertedCount: value.length, matchedCount: 0 };
    }
  };
  const service = new ResearchService(
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    metadata as never,
    {} as never,
    ticks as never
  );
  const result = await service.ingestMarketTicks({
    symbol: 'XAUUSD',
    captureMode: 'history',
    ticks: [{
      timestamp: '2026-08-12T10:00:00.123Z',
      brokerSymbol: 'XAUUSD.raw', bid: 4380, ask: 4380.1, flags: 6
    }, {
      timestamp: '2026-08-12T10:00:00.123Z',
      brokerSymbol: 'GOLD.pro', bid: 4380, ask: 4380.1, flags: 6
    }]
  });

  assert.equal(result.accepted, 2);
  assert.equal(writes.length, 2);
  const documents = writes.map((write) => write.updateOne.update.$setOnInsert);
  assert.deepEqual(documents.map((row) => row.brokerSymbol).sort(), ['GOLD.pro', 'XAUUSD.raw']);
  assert.equal(new Set(documents.map((row) => row.tickKey)).size, 2);
  assert.ok(documents.every((row) => row.qualityFlags.includes(MARKET_TICK_IDENTITY_VERSION)));
  assert.ok(writes.every((write) => write.updateOne.filter.$or.length === 2));
  // The legacy key is equal for these two rows, but brokerSymbol in the
  // fallback predicate prevents the old collision from suppressing either.
  assert.equal(
    writes[0]!.updateOne.filter.$or[1].tickKey,
    writes[1]!.updateOne.filter.$or[1].tickKey
  );
  assert.notEqual(
    writes[0]!.updateOne.filter.$or[1].brokerSymbol,
    writes[1]!.updateOne.filter.$or[1].brokerSymbol
  );
});
