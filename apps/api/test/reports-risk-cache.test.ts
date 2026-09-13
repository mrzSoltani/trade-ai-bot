import assert from 'node:assert/strict';
import test from 'node:test';
import { ReportsService } from '../src/reports/reports.module';

test('compact risk status coalesces concurrent dashboard requests and limits events', async () => {
  let eventQueries = 0;
  let blockedCounts = 0;
  let runtimeSnapshots = 0;
  let observedLimit = 0;
  const riskEvents = {
    find: (_filter: unknown, projection: Record<string, unknown>) => {
      eventQueries += 1;
      assert.equal(projection.auditLineage, undefined);
      return {
        sort: () => ({
          limit: (limit: number) => {
            observedLimit = limit;
            return { lean: async () => [] };
          }
        })
      };
    }
  };
  const signals = {
    countDocuments: async () => {
      blockedCounts += 1;
      return 3;
    }
  };
  const runtime = {
    snapshot: async () => {
      runtimeSnapshots += 1;
      return { revision: 9, application: {}, settings: [] };
    }
  };
  const config = {
    get: (_key: string, fallback?: unknown) => fallback
  };
  const unused = {} as never;
  const service = new ReportsService(
    unused,
    unused,
    unused,
    signals as never,
    unused,
    unused,
    unused,
    unused,
    unused,
    unused,
    riskEvents as never,
    unused,
    unused,
    unused,
    config as never,
    runtime as never,
    undefined
  );

  const [first, concurrent] = await Promise.all([
    service.riskSummary(true),
    service.riskSummary(true)
  ]);
  const cached = await service.riskSummary(true);

  assert.equal(first, concurrent);
  assert.equal(first, cached);
  assert.equal(first.compact, true);
  assert.equal(first.blockedSignalsLast24h, 3);
  assert.equal(observedLimit, 10);
  assert.equal(eventQueries, 1);
  assert.equal(blockedCounts, 1);
  assert.equal(runtimeSnapshots, 1);
});
