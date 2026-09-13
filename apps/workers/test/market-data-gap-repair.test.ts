import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  marketGapRepairDue,
  runMarketGapRepair
} from '../src/market-data-gap-repair';

test('recent broker coverage repairs only real missing rows and persists evidence', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'market-gap-repair-'));
  const snapshotPath = join(directory, 'gap.json');
  const requests: string[] = [];
  const now = new Date('2026-08-08T12:00:00.000Z');
  try {
    const result = await runMarketGapRepair({
      MARKET_DATA_GAP_REPAIR_SNAPSHOT_PATH: snapshotPath,
      MARKET_DATA_GAP_REPAIR_SYMBOLS: 'EURUSD',
      MARKET_DATA_GAP_REPAIR_TIMEFRAMES: 'M1',
      MARKET_DATA_GAP_REPAIR_BARS: '300',
      API_INTERNAL_SECRET: 'test-secret'
    }, {
      now: () => now,
      diskGuard: async () => ({ ok: true, floorGb: 5, path: directory }),
      fetcher: (async (input: string | URL | Request, init?: RequestInit) => {
        requests.push(String(input));
        if (!init?.method) {
          return new Response(JSON.stringify([
            { timestamp: '2026-08-08T11:58:00.000Z', open: 1, high: 1.1, low: .9, close: 1.05, tickVolume: 10, spread: 2 },
            { timestamp: '2026-08-08T11:59:00.000Z', open: 1.05, high: 1.2, low: 1, close: 1.1, tickVolume: 12, spread: 2 }
          ]), { status: 200 });
        }
        const body = JSON.parse(String(init.body)) as Record<string, unknown>;
        assert.equal(body.calculateFeatures, true);
        return new Response(JSON.stringify({
          success: true,
          data: {
            candlesUpserted: 1,
            candlesUpdated: 0,
            unchanged: 1,
            featureRows: 0
          }
        }), { status: 200 });
      }) as typeof fetch
    });
    assert.equal(result.status, 'completed');
    assert.equal(result.summary.inserted, 1);
    assert.equal(result.summary.repairedStreams, 1);
    assert.equal(requests.length, 2);
    const persisted = JSON.parse(await readFile(snapshotPath, 'utf8')) as Record<string, unknown>;
    assert.equal(persisted.schemaVersion, 'market-data-recent-gap-repair-v1');
    assert.equal(marketGapRepairDue(result, now.getTime(), 86_400), false);
    assert.equal(marketGapRepairDue(null, now.getTime(), 86_400), true);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
