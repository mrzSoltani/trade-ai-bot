import assert from 'node:assert/strict';
import test from 'node:test';
import { ModelRegistryService } from '../src/models/model-registry.module';

const emptyFind = () => ({
  sort: () => ({
    limit: () => ({ lean: async () => [] })
  })
});

test('compact Unified status projects large documents and coalesces dashboard polling', async () => {
  let versionFindCalls = 0;
  let decisionFindCalls = 0;
  const versionProjections: unknown[] = [];
  const versions = {
    findOne: (_filter: unknown, projection: unknown) => {
      versionProjections.push(projection);
      return { sort: () => ({ lean: async () => null }) };
    },
    find: (_filter: unknown, projection: unknown) => {
      versionFindCalls += 1;
      versionProjections.push(projection);
      return emptyFind();
    }
  };
  const runs = {
    findOne: () => ({ sort: () => ({ lean: async () => null }) })
  };
  const decisions = {
    find: (_filter: unknown, projection: unknown) => {
      decisionFindCalls += 1;
      assert.ok(projection && typeof projection === 'object');
      assert.equal((projection as Record<string, unknown>).features, undefined);
      return emptyFind();
    }
  };
  const policies = { find: emptyFind };
  const runtime = {
    values: async () => ({
      unifiedCandidateDemoExecutionEnabled: false,
      unifiedCandidateDemoAllowRejectedExploration: false
    })
  };
  const service = new ModelRegistryService(
    versions as never,
    runs as never,
    {} as never,
    decisions as never,
    {} as never,
    policies as never,
    {} as never,
    runtime as never
  );

  const [first, concurrent] = await Promise.all([
    service.unifiedMarketStatus(true),
    service.unifiedMarketStatus(true)
  ]);
  const cached = await service.unifiedMarketStatus(true);

  assert.equal(first, concurrent);
  assert.equal(first, cached);
  assert.equal(first.compact, true);
  assert.equal(versionFindCalls, 2);
  assert.equal(decisionFindCalls, 1);
  assert.ok(versionProjections.every((projection) => projection && typeof projection === 'object'));
});
