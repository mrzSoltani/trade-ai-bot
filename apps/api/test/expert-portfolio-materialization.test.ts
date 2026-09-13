import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildCoordinatorExpertRouter,
  buildExpertPortfolio,
  COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT
} from '../src/models/expert-portfolio';
import {
  boundedExpertRouterEvidenceRows,
  expertRouterEvidenceAggregationPipeline,
  ModelRegistryService
} from '../src/models/model-registry.module';

const query = <T>(value: T) => ({
  select() { return this; },
  sort() { return this; },
  limit() { return this; },
  lean: async () => value
});

const aggregate = <T>(value: T) => ({
  allowDiskUse() { return this; },
  option() { return this; },
  exec: async () => value
});

const neverAggregate = () => ({
  allowDiskUse() { return this; },
  option() { return this; },
  exec: () => new Promise<never>(() => undefined)
});

const within = async <T>(promise: Promise<T>, milliseconds = 500): Promise<T> =>
  Promise.race([
    promise,
    new Promise<never>((_resolve, reject) => setTimeout(
      () => reject(new Error('HOT_PATH_WAITED_FOR_BACKGROUND_REBUILD')),
      milliseconds
    ))
  ]);

const serviceWith = (input: {
  predictions?: Record<string, unknown>;
  settings?: Record<string, unknown>;
  versions?: Record<string, unknown>;
}) => new ModelRegistryService(
  (input.versions ?? { find: () => query([]) }) as never,
  {} as never,
  (input.predictions ?? {
    find: () => query([]),
    aggregate: () => aggregate([])
  }) as never,
  { find: () => query([]) } as never,
  {} as never,
  { find: () => query([]) } as never,
  {} as never,
  {
    snapshot: async () => ({
      configuredMode: 'demo',
      liveTradingEnabled: false,
      settings: [{ key: 'unifiedCandidateDemoExecutionEnabled', value: true }]
    })
  } as never,
  undefined,
  input.settings as never
);

test('global analytics first miss returns fail-closed without awaiting 31-day scan', async () => {
  let scans = 0;
  const service = serviceWith({
    predictions: { aggregate: () => { scans += 1; return neverAggregate(); } },
    settings: {
      findOne: () => query(null),
      findOneAndUpdate: async () => undefined
    }
  });

  const first = await within(service.expertPortfolio()) as Record<string, any>;
  const second = await within(service.expertPortfolio()) as Record<string, any>;
  await Promise.resolve();

  assert.equal(first.materialization.complete, false);
  assert.equal(first.materialization.refreshInProgress, true);
  assert.equal(first.routing.scopes.length, 0);
  assert.equal(second.routing.scopes.length, 0);
  assert.equal(scans, 1, 'concurrent dashboard reads share one background rebuild');
});

test('fresh durable global analytics snapshot avoids a collection scan after restart', async () => {
  const now = new Date();
  const stored = {
    ...buildExpertPortfolio({ now }),
    materialization: {
      contractVersion: 'expert-portfolio-materialization-v1',
      generatedAt: now.toISOString(),
      complete: true,
      refreshInProgress: false,
      statusReason: 'COMPLETE_31_DAY_ANALYTICS_EVIDENCE_WINDOW',
      rowsLoaded: 0,
      hardLimit: 120_000,
      truncated: false
    }
  };
  let scans = 0;
  const service = serviceWith({
    predictions: { aggregate: () => { scans += 1; return neverAggregate(); } },
    settings: { findOne: () => query({ value: stored }) }
  });

  const value = await within(service.expertPortfolio()) as Record<string, any>;

  assert.equal(value.materialization.complete, true);
  assert.equal(value.materialization.stale, false);
  assert.equal(value.materialization.refreshInProgress, false);
  assert.equal(scans, 0);
});

test('coordinator first miss returns zero weight and materializes in background', async () => {
  let scans = 0;
  const service = serviceWith({
    predictions: { aggregate: () => { scans += 1; return neverAggregate(); } },
    settings: {
      findOne: () => query(null),
      findOneAndUpdate: async () => undefined
    }
  });

  const first = await within(service.coordinatorExpertRouter('XAUUSD')) as Record<string, any>;
  const second = await within(service.coordinatorExpertRouter('XAUUSD')) as Record<string, any>;
  await Promise.resolve();

  assert.equal(first.materialization.complete, false);
  assert.equal(first.routing.scopes.length, 0);
  assert.equal(second.routing.scopes.length, 0);
  assert.equal(scans, 1);
});

test('fresh symbol-scoped durable Router snapshot is the restart fast path', async () => {
  const now = new Date();
  const stored = {
    ...buildCoordinatorExpertRouter({ now }),
    materialization: {
      contractVersion: COORDINATOR_EXPERT_ROUTER_MATERIALIZATION_CONTRACT,
      symbol: 'XAUUSD',
      generatedAt: now.toISOString(),
      complete: true,
      refreshInProgress: false,
      statusReason: 'COMPLETE_SYMBOL_SCOPED_31_DAY_EVIDENCE_WINDOW',
      rowsLoaded: 0,
      hardLimit: 120_000,
      truncated: false,
      evidenceWindowStart: new Date(now.getTime() - 31 * 86_400_000).toISOString(),
      evidenceWindowEnd: now.toISOString()
    }
  };
  let scans = 0;
  const service = serviceWith({
    predictions: { aggregate: () => { scans += 1; return neverAggregate(); } },
    settings: { findOne: () => query({ value: stored }) }
  });

  const value = await within(
    service.coordinatorExpertRouter('XAUUSD')
  ) as Record<string, any>;

  assert.equal(value.materialization.complete, true);
  assert.equal(value.materialization.symbol, 'XAUUSD');
  assert.equal(scans, 0);
});

test('Router evidence is independently bucketed per scope lineage before the global cap', () => {
  const pipeline = expertRouterEvidenceAggregationPipeline({ symbol: 'XAUUSD' }, 17);
  const groups = pipeline.filter((stage) => '$group' in stage) as Array<Record<string, any>>;
  assert.equal(groups.length, 2);
  assert.equal(groups[1]?.$group?.predictions?.$topN?.n, 1_024);
  assert.equal((pipeline.at(-1) as Record<string, any>).$limit, 18);

  const bounded = boundedExpertRouterEvidenceRows(['a', 'b', 'c'], 2);
  assert.deepEqual(bounded.rows, ['a', 'b']);
  assert.equal(bounded.truncated, true);
  assert.ok(bounded.rows.length > 0, 'a global cap must not erase all Router evidence');
});

test('duplicate prediction retry is immutable and reported unchanged, not newly recorded', async () => {
  let update: Record<string, any> | null = null;
  const service = serviceWith({
    predictions: {
      aggregate: () => aggregate([]),
      updateOne: async (_filter: Record<string, unknown>, value: Record<string, any>) => {
        update = value;
        return { upsertedCount: 0 };
      }
    }
  });
  const result = await service.recordPrediction({
    modelVersion: 'specialist-v1',
    modelType: 'specialist_shadow',
    symbol: 'XAUUSD',
    timeframe: 'M1',
    timestamp: '2026-08-10T12:00:00.000Z',
    horizon: '5m',
    prediction: 1,
    probabilityUp: .7,
    probabilityDown: .1,
    probabilityNoTrade: .2,
    confidence: .7
  });

  assert.equal(result.recorded, false);
  assert.equal(result.created, false);
  assert.equal(result.unchanged, true);
  assert.ok(update?.$setOnInsert);
  assert.equal(update?.$set, undefined);
});
