import assert from 'node:assert/strict';
import test from 'node:test';
import { ResearchService } from '../src/research/research.module';

test('sequence dataset preserves execution plan and emits only a flat PIT lane', async () => {
  const start = new Date('2026-07-27T08:00:00.000Z').getTime();
  const rows = Array.from({ length: 64 }, (_, index) => {
    const timestamp = new Date(start + index * 60_000).toISOString();
    return {
      symbol: 'EURUSD',
      timestamp,
      availableTime: timestamp,
      sourceWindowId: 'EURUSD:history-window:0:offset:0',
      features: [index / 100, 1],
      labelDirection: index % 2 === 0 ? 1 : 0
    };
  });
  let persistedManifest: Record<string, unknown> | null = null;
  const manifests = {
    updateOne: async (
      _filter: unknown,
      update: { $setOnInsert: Record<string, unknown> }
    ) => {
      persistedManifest = update.$setOnInsert;
      return { upsertedCount: 1 };
    }
  };
  const service = new ResearchService(
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never,
    manifests as never,
    {} as never
  );
  Object.defineProperty(service, 'unifiedMarketDataset', {
    value: async () => ({
      datasetVersion: 'base-dataset',
      horizonMinutes: 5,
      featureNames: ['feature-a', 'feature-b'],
      rows,
      manifest: {
        manifestId: 'base-manifest',
        contentHash: 'base-content',
        stateVersion: 'unified-market-v6',
        featureSetVersion: 'unified-market-v6',
        labelContractVersion: 'label-v2',
        costModelVersion: 'cost-v1'
      },
      metadata: {
        executionPlan: {
          stopAtrMultiplier: 0.75,
          minimumRiskReward: 2,
          targetAtrMultiplier: 1.5
        }
      }
    })
  });

  const result = await service.unifiedSequenceDataset(
    2_000,
    false,
    'EURUSD',
    5
  );
  const metadata = result.metadata as Record<string, unknown>;
  const executionPlan = metadata.executionPlan as Record<string, unknown>;
  const outputRows = result.rows as Array<Record<string, unknown>>;

  assert.equal(executionPlan.minimumRiskReward, 2);
  assert.equal(metadata.sequenceCount, 1);
  assert.equal(metadata.overlappingTensorPayload, false);
  assert.equal(outputRows.length, 64);
  assert.ok(outputRows.every((row) => Array.isArray(row.features)));
  assert.ok(outputRows.every((row) => row.sequenceWindowId));
  assert.equal(
    (persistedManifest as Record<string, unknown>)?.researchOnly,
    true
  );
});
