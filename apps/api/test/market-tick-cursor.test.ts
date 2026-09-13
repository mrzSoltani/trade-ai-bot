import assert from 'node:assert/strict';
import test from 'node:test';
import { ResearchService } from '../src/research/research.module';

const serviceWithTicks = (latest: Record<string, unknown> | null, observed: Array<Record<string, unknown>>): ResearchService => {
  const ticks = {
    findOne(query: Record<string, unknown>) {
      observed.push(query);
      return {
        sort(sort: Record<string, unknown>) {
          assert.deepEqual(sort, { eventTime: -1 });
          return { lean: async () => latest };
        }
      };
    }
  };
  return new ResearchService(
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    ticks as never
  );
};

test('market tick cursor is the latest persisted event time for that symbol', async () => {
  const observed: Array<Record<string, unknown>> = [];
  const service = serviceWithTicks({ eventTime: new Date('2026-08-03T12:00:00.123Z') }, observed);

  const result = await service.marketTickCursor(' eurusd ');

  assert.deepEqual(observed, [{
    symbol: 'EURUSD',
    captureMode: { $ne: 'live_snapshot' }
  }]);
  assert.equal(result.symbol, 'EURUSD');
  assert.deepEqual(result.latestTickAt, new Date('2026-08-03T12:00:00.123Z'));
  assert.equal(result.cursorDurable, true);
  assert.equal(
    result.cursorSource,
    'PERSISTED_HISTORICAL_MARKET_TICK_EVENT_TIME'
  );
});

test('market tick cursor rejects unsupported symbols before querying storage', async () => {
  const observed: Array<Record<string, unknown>> = [];
  const service = serviceWithTicks(null, observed);

  await assert.rejects(() => service.marketTickCursor('BTCUSD'), /UNSUPPORTED_RESEARCH_SYMBOL/);
  assert.deepEqual(observed, []);
});
