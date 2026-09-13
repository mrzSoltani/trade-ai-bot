import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION,
  FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT,
  fastOpportunityCensusMaxPagesPerScheduledCycle,
  fastOpportunityCensusPageLimit,
  fastOpportunityCensusRefreshIntervalMs,
  readFastOpportunityCensusSnapshot,
  replaceFastOpportunitySnapshotFile,
  runFastOpportunityCensus,
  type FastOpportunitySourcePage
} from '../src/fast-opportunity-census';

const AS_OF = '2026-08-08T12:00:00.000Z';

test('atomic snapshot replace retries transient Windows reader locks without deleting the valid destination', async () => {
  const waits: number[] = [];
  let attempts = 0;
  await replaceFastOpportunitySnapshotFile(
    'snapshot.tmp',
    'snapshot.json',
    async () => {
      attempts += 1;
      if (attempts < 4) {
        const error = new Error('destination is briefly locked') as NodeJS.ErrnoException;
        error.code = attempts === 1 ? 'EPERM' : attempts === 2 ? 'EACCES' : 'EBUSY';
        throw error;
      }
    },
    async (milliseconds) => { waits.push(milliseconds); }
  );
  assert.equal(attempts, 4);
  assert.deepEqual(waits, [25, 50, 100]);
});

test('atomic snapshot replace does not retry a non-transient filesystem error', async () => {
  let attempts = 0;
  await assert.rejects(
    replaceFastOpportunitySnapshotFile(
      'snapshot.tmp',
      'snapshot.json',
      async () => {
        attempts += 1;
        const error = new Error('invalid path') as NodeJS.ErrnoException;
        error.code = 'EINVAL';
        throw error;
      },
      async () => undefined
    ),
    /invalid path/
  );
  assert.equal(attempts, 1);
});

const row = (
  candleTimestamp: string,
  overrides: Partial<FastOpportunitySourcePage['rows'][number]> = {}
): FastOpportunitySourcePage['rows'][number] => ({
  symbol: 'XAUUSD',
  candleTimestamp,
  label: 1,
  tier: 'strong',
  barsTo1R: 2,
  barsTo1p5R: 3,
  barsTo2R: 5,
  fastProfitBucket: 'immediate_1_2',
  targetBeforeStop: { oneR: true, onePointFiveR: true, twoR: true },
  maxFavorableMove5mR: 2.4,
  maxAdverseMove5mR: .3,
  xauSixDollarLabel: 1,
  session: 'london_new_york_overlap',
  regime: 'trend',
  hardNegative: false,
  hardNegativeReason: 'none',
  ...overrides
});

const page = (input: {
  cursor: string | null;
  terminalCursor: string | null;
  hasMore: boolean;
  rows: FastOpportunitySourcePage['rows'];
  scanned?: number;
  limit?: number;
  asOf?: string;
  earliest?: string;
  latest?: string;
}): FastOpportunitySourcePage => ({
  contractVersion: FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT,
  symbol: 'XAUUSD',
  asOf: input.asOf ?? AS_OF,
  page: {
    requestedCursor: input.cursor,
    terminalCursor: input.terminalCursor,
    nextCursor: input.hasMore ? input.terminalCursor : null,
    hasMore: input.hasMore,
    limit: input.limit ?? 100,
    scannedCandidates: input.scanned ?? input.rows.length,
    acceptedRows: input.rows.length,
    ...(input.earliest ? { earliestScannedCandle: input.earliest } : {}),
    ...(input.latest ? { latestScannedCandle: input.latest } : {})
  },
  skippedByReason: (input.scanned ?? input.rows.length) > input.rows.length
    ? { M1_WARMUP_INSUFFICIENT: (input.scanned ?? 0) - input.rows.length }
    : {},
  rows: input.rows,
  pointInTime: true,
  executionAuthority: false
});

const environment = (path: string): NodeJS.ProcessEnv => ({
  MARKET_DATA_SYMBOLS: 'XAUUSD',
  FAST_OPPORTUNITY_CENSUS_PAGE_LIMIT: '100',
  FAST_OPPORTUNITY_CENSUS_SNAPSHOT_PATH: path,
  FAST_OPPORTUNITY_CENSUS_REFRESH_INTERVAL_SECONDS: '86400'
});

test('scheduled defaults are bounded for an 8-core/20-GB host', () => {
  assert.equal(fastOpportunityCensusPageLimit({}), 500);
  assert.equal(fastOpportunityCensusMaxPagesPerScheduledCycle({}), 8);
  assert.equal(fastOpportunityCensusRefreshIntervalMs({}), 86_400_000);
  assert.equal(fastOpportunityCensusPageLimit({ FAST_OPPORTUNITY_CENSUS_PAGE_LIMIT: '999999' }), 2_000);
  assert.equal(fastOpportunityCensusMaxPagesPerScheduledCycle({ FAST_OPPORTUNITY_CENSUS_MAX_PAGES_PER_CYCLE: '0' }), 1);
});

test('bounded slice writes an explicit partial snapshot and resumes the exact cursor/asOf', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'fast-opportunity-census-'));
  const path = join(directory, 'runtime', 'snapshot.json');
  const requests: Array<{ symbol: string; asOf: string; cursor: string | null; limit: number }> = [];
  try {
    const fetchPage = async (request: typeof requests[number]): Promise<FastOpportunitySourcePage> => {
      requests.push(request);
      if (request.cursor === null) return page({
        cursor: null,
        terminalCursor: '2026-07-01T00:01:00.000Z',
        hasMore: true,
        scanned: 3,
        rows: [
          row('2026-07-01T00:00:00.000Z'),
          row('2026-07-01T00:01:00.000Z', {
            label: 0,
            tier: 'quiet',
            barsTo1R: null,
            barsTo1p5R: null,
            barsTo2R: null,
            fastProfitBucket: 'no_fast_profit',
            targetBeforeStop: { oneR: false, onePointFiveR: false, twoR: false },
            maxFavorableMove5mR: .2,
            maxAdverseMove5mR: 1,
            xauSixDollarLabel: 0,
            hardNegative: true,
            hardNegativeReason: 'stop_before_1R',
            regime: 'range'
          })
        ],
        earliest: '2026-07-01T00:00:00.000Z',
        latest: '2026-07-01T00:02:00.000Z'
      });
      return page({
        cursor: '2026-07-01T00:01:00.000Z',
        terminalCursor: '2026-07-01T00:03:00.000Z',
        hasMore: false,
        rows: [row('2026-07-01T00:03:00.000Z', {
          barsTo1R: 1,
          barsTo1p5R: 2,
          barsTo2R: 4,
          tier: 'exceptional'
        })],
        earliest: '2026-07-01T00:03:00.000Z',
        latest: '2026-07-01T00:03:00.000Z'
      });
    };

    const first = await runFastOpportunityCensus({
      environment: environment(path), snapshotPath: path, asOf: AS_OF,
      maxPages: 1, fetchPage
    });
    assert.equal(first.outcome, 'updated');
    assert.equal(first.snapshot?.schemaVersion, FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION);
    assert.equal(first.snapshot?.status, 'partial');
    assert.equal(first.snapshot?.coverage.complete, false);
    assert.equal(first.snapshot?.symbols[0]?.cursor, '2026-07-01T00:01:00.000Z');
    assert.equal(first.snapshot?.source.rowStoragePolicy, 'aggregated_only_no_raw_rows');
    assert.equal(first.snapshot?.coverage.pages, 1);
    assert.equal(first.snapshot?.coverage.scannedCandidates, 3);
    assert.equal(first.snapshot?.coverage.acceptedRows, 2);
    assert.equal(first.snapshot?.coverage.skippedByReason.M1_WARMUP_INSUFFICIENT, 1);

    const resumed = await runFastOpportunityCensus({
      environment: environment(path), snapshotPath: path, maxPages: 1, fetchPage
    });
    assert.equal(resumed.snapshot?.status, 'complete');
    assert.ok(resumed.snapshot?.completedAt);
    assert.equal(resumed.snapshot?.coverage.pages, 2);
    assert.equal(resumed.snapshot?.coverage.scannedCandidates, 4);
    assert.equal(resumed.snapshot?.coverage.acceptedRows, 3);
    assert.equal(resumed.snapshot?.coverage.periodStart, '2026-07-01T00:00:00.000Z');
    assert.equal(resumed.snapshot?.coverage.periodEnd, '2026-07-01T00:03:00.000Z');
    assert.equal(resumed.snapshot?.overall.rows, 3);
    assert.equal(resumed.snapshot?.overall.positives, 2);
    assert.equal(resumed.snapshot?.aggregates.speedCdf.oneR.firstArrivalCounts[0], 1);
    assert.equal(resumed.snapshot?.aggregates.speedCdf.oneR.firstArrivalCounts[1], 1);
    assert.equal(resumed.snapshot?.aggregates.speedCdf.oneR.cumulative[4]?.count, 2);
    assert.equal(resumed.snapshot?.aggregates.targetVsStop.twoR.targetBeforeStop, 2);
    assert.equal(resumed.snapshot?.aggregates.cohorts.byRegime.range?.rows, 1);
    assert.equal(resumed.snapshot?.aggregates.cohorts.byMonth['XAUUSD|2026-07']?.rows, 3);
    assert.equal(requests.length, 2);
    assert.equal(requests[0]?.asOf, AS_OF);
    assert.equal(requests[1]?.asOf, AS_OF);
    assert.equal(requests[1]?.cursor, '2026-07-01T00:01:00.000Z');

    const persisted = await readFastOpportunityCensusSnapshot(path);
    assert.deepEqual(persisted, resumed.snapshot);
    const files = await readdir(join(directory, 'runtime'));
    assert.deepEqual(files, ['snapshot.json']);
    assert.equal('rows' in (persisted as unknown as Record<string, unknown>), false);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('config or requested asOf mismatch starts a new census instead of mixing snapshots', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'fast-opportunity-census-identity-'));
  const path = join(directory, 'snapshot.json');
  try {
    const seen: Array<{ asOf: string; cursor: string | null; limit: number }> = [];
    const fetchPage = async (request: { symbol: string; asOf: string; cursor: string | null; limit: number }): Promise<FastOpportunitySourcePage> => {
      seen.push(request);
      return page({
        cursor: request.cursor,
        terminalCursor: '2026-07-01T00:00:00.000Z',
        hasMore: true,
        rows: [row('2026-07-01T00:00:00.000Z')],
        limit: request.limit,
        asOf: request.asOf
      });
    };
    await runFastOpportunityCensus({
      environment: environment(path), snapshotPath: path, asOf: AS_OF,
      maxPages: 1, fetchPage
    });
    const nextAsOf = '2026-08-09T12:00:00.000Z';
    const replaced = await runFastOpportunityCensus({
      environment: { ...environment(path), FAST_OPPORTUNITY_CENSUS_PAGE_LIMIT: '200' },
      snapshotPath: path, asOf: nextAsOf, maxPages: 1, fetchPage
    });
    assert.equal(replaced.snapshot?.asOf, nextAsOf);
    assert.equal(replaced.snapshot?.config.pageLimit, 200);
    assert.equal(replaced.snapshot?.coverage.pages, 1);
    assert.equal(replaced.snapshot?.overall.rows, 1);
    assert.equal(seen[1]?.cursor, null);
    assert.equal(seen[1]?.limit, 200);
    assert.equal(seen[1]?.asOf, nextAsOf);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('uncapped manual mode walks every page sequentially while holding only one page', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'fast-opportunity-census-full-'));
  const path = join(directory, 'snapshot.json');
  try {
    let calls = 0;
    const fetchPage = async (request: { symbol: string; asOf: string; cursor: string | null; limit: number }): Promise<FastOpportunitySourcePage> => {
      calls += 1;
      const timestamp = `2026-07-01T00:0${calls - 1}:00.000Z`;
      return page({
        cursor: request.cursor,
        terminalCursor: timestamp,
        hasMore: calls < 3,
        rows: [row(timestamp)],
        limit: request.limit,
        asOf: request.asOf
      });
    };
    const result = await runFastOpportunityCensus({
      environment: environment(path), snapshotPath: path, asOf: AS_OF,
      // Deliberately omitted: undefined is the full/manual mode.
      fetchPage
    });
    assert.equal(result.pagesProcessed, 3);
    assert.equal(result.snapshot?.status, 'complete');
    assert.equal(result.snapshot?.coverage.pages, 3);
    assert.equal(calls, 3);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('a page failure preserves the last atomic partial checkpoint and cursor', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'fast-opportunity-census-failure-'));
  const path = join(directory, 'snapshot.json');
  try {
    await assert.rejects(
      runFastOpportunityCensus({
        environment: environment(path), snapshotPath: path, asOf: AS_OF,
        maxPages: 1,
        fetchPage: async () => { throw new Error('SOURCE_TEMPORARILY_UNAVAILABLE'); }
      }),
      /SOURCE_TEMPORARILY_UNAVAILABLE/
    );
    const snapshot = JSON.parse(await readFile(path, 'utf8')) as Record<string, unknown>;
    assert.equal(snapshot.status, 'partial');
    assert.equal((snapshot.coverage as Record<string, unknown>).pages, 0);
    assert.equal((snapshot.lastError as Record<string, unknown>).message, 'SOURCE_TEMPORARILY_UNAVAILABLE');
    assert.equal(((snapshot.symbols as Array<Record<string, unknown>>)[0]?.cursor), null);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
