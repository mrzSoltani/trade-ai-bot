import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  checkMarketDataBackfillDiskFloor,
  marketDataBackfillMinFreeDiskGb,
  marketDataBackfillReportPath,
  marketDataBackfillStartPositionCap,
  marketDataBackfillTargetBars,
  marketDataBackfillTimeframes,
  writeMarketDataBackfillRunReport
} from '../src/market-data-backfill';

test('market-data backfill allowlist includes M5 and daily context', () => {
  assert.ok(marketDataBackfillTimeframes.includes('M5'));
  assert.ok(marketDataBackfillTimeframes.includes('H4'));
  assert.ok(marketDataBackfillTimeframes.includes('D1'));
});

test('backfill uses independent multi-year targets per timeframe', () => {
  const environment: NodeJS.ProcessEnv = {
    MARKET_DATA_BACKFILL_M1_BARS: '750000',
    MARKET_DATA_BACKFILL_M5_BARS: '300000',
    MARKET_DATA_BACKFILL_H1_BARS: '90000'
  };
  assert.equal(marketDataBackfillTargetBars('M1', environment), 750_000);
  assert.equal(marketDataBackfillTargetBars('M5', environment), 300_000);
  assert.equal(marketDataBackfillTargetBars('H1', environment), 90_000);
  assert.equal(marketDataBackfillTargetBars('D1', environment), 10_000);
});

test('legacy common target remains supported and start_pos never exceeds endpoint cap', () => {
  assert.equal(
    marketDataBackfillTargetBars('M15', {
      MARKET_DATA_BACKFILL_TOTAL_BARS: '125000'
    }),
    125_000
  );
  assert.equal(
    marketDataBackfillTargetBars('M1', {
      MARKET_DATA_BACKFILL_M1_BARS: '999999999'
    }),
    marketDataBackfillStartPositionCap
  );
});

test('disk floor defaults to 5 GiB and can be explicitly disabled', () => {
  assert.equal(marketDataBackfillMinFreeDiskGb({}), 5);
  assert.equal(
    marketDataBackfillMinFreeDiskGb({
      MARKET_DATA_BACKFILL_MIN_FREE_DISK_GB: '7.5'
    }),
    7.5
  );
  assert.equal(
    marketDataBackfillMinFreeDiskGb({
      MARKET_DATA_BACKFILL_MIN_FREE_DISK_GB: '0'
    }),
    0
  );
});

test('disk guard fails closed below its floor or when the probe fails', async () => {
  let resolvedProbePath = '';
  const guarded = await checkMarketDataBackfillDiskFloor(
    {
      MARKET_DATA_BACKFILL_MIN_FREE_DISK_GB: '5',
      MODEL_ARTIFACTS_DIR: './storage/models'
    },
    async (path) => {
      resolvedProbePath = path;
      return 4 * (1024 ** 3);
    }
  );
  assert.equal(guarded.ok, false);
  assert.equal(guarded.availableGb, 4);
  assert.equal(guarded.floorGb, 5);
  assert.match(
    resolvedProbePath.replaceAll('\\', '/'),
    /\/storage\/models$/
  );
  assert.equal(
    resolvedProbePath.replaceAll('\\', '/').includes('/apps/workers/storage/'),
    false
  );

  const probeFailure = await checkMarketDataBackfillDiskFloor(
    { MARKET_DATA_BACKFILL_MIN_FREE_DISK_GB: '5' },
    async () => {
      throw new Error('PROBE_UNAVAILABLE');
    }
  );
  assert.equal(probeFailure.ok, false);
  assert.equal(probeFailure.error, 'PROBE_UNAVAILABLE');
});

test('backfill run report is written atomically to the configured durable path', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'forex-ai-backfill-report-'));
  const path = join(directory, 'runtime', 'last.json');
  try {
    assert.equal(marketDataBackfillReportPath({ MARKET_DATA_BACKFILL_REPORT_PATH: path }), path);
    await writeMarketDataBackfillRunReport({
      schemaVersion: 'market-data-backfill-run-v1',
      status: 'running',
      startedAt: '2026-08-05T00:00:00.000Z',
      updatedAt: '2026-08-05T00:00:01.000Z',
      results: []
    }, { MARKET_DATA_BACKFILL_REPORT_PATH: path });
    const written = await writeMarketDataBackfillRunReport({
      schemaVersion: 'market-data-backfill-run-v1',
      status: 'completed',
      startedAt: '2026-08-05T00:00:00.000Z',
      updatedAt: '2026-08-05T00:01:00.000Z',
      completedAt: '2026-08-05T00:01:00.000Z',
      results: []
    }, { MARKET_DATA_BACKFILL_REPORT_PATH: path });
    assert.equal(written, path);
    const report = JSON.parse(await readFile(path, 'utf8')) as Record<string, unknown>;
    assert.equal(report.schemaVersion, 'market-data-backfill-run-v1');
    assert.equal(report.status, 'completed');
    assert.deepEqual(report.results, []);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
