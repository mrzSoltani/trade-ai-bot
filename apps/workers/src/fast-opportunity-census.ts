import { createHash, randomUUID } from 'node:crypto';
import {
  mkdir,
  open,
  readFile,
  rename,
  stat,
  unlink,
  utimes,
  writeFile
} from 'node:fs/promises';
import { dirname, isAbsolute, resolve } from 'node:path';
import { MARKET_SYMBOLS } from './mt5-market-data';

export const FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION =
  'fast-opportunity-census-snapshot-v1' as const;
export const FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT =
  'historical-fast-opportunity-census-pit-v1' as const;

type BarrierKey = 'oneR' | 'onePointFiveR' | 'twoR';
type SpeedBucket = 'immediate_1_2' | 'fast_3' | 'late_4_5' | 'no_fast_profit';
type Tier = 'quiet' | 'medium' | 'strong' | 'exceptional';

export type FastOpportunitySnapshotStatus = 'partial' | 'complete';

export type FastOpportunityCohort = {
  rows: number;
  positives: number;
  positiveRate: number;
  exceptional: number;
  hardNegatives: number;
  targetBeforeStop2R: number;
  targetBeforeStop2RRate: number;
  mfeR: { count: number; sum: number; mean: number };
  maeR: { count: number; sum: number; mean: number };
  fiveBarMfeVelocityRPerBar: { count: number; sum: number; mean: number };
  oneRArrivalVelocityRPerBar: { count: number; sum: number; mean: number };
};

export type FastOpportunityBarrierCdf = {
  eligibleRows: number;
  firstArrivalCounts: [number, number, number, number, number];
  cumulative: Array<{ bar: 1 | 2 | 3 | 4 | 5; count: number; rate: number }>;
  noHit: number;
};

export type FastOpportunityHistogram = {
  count: number;
  sum: number;
  mean: number;
  bins: Array<{
    label: string;
    minInclusive: number | null;
    maxExclusive: number | null;
    count: number;
  }>;
};

export type FastOpportunityAggregates = {
  speedCdf: Record<BarrierKey, FastOpportunityBarrierCdf>;
  speedBuckets: Record<SpeedBucket, number>;
  tierCounts: Record<Tier, number>;
  targetVsStop: Record<BarrierKey, {
    eligibleRows: number;
    targetBeforeStop: number;
    stopOrNoTarget: number;
    targetBeforeStopRate: number;
  }>;
  mfeMae: {
    favorableR: FastOpportunityHistogram;
    adverseR: FastOpportunityHistogram;
  };
  profitVelocity: {
    fiveBarMfeRPerBar: FastOpportunityHistogram;
    oneRArrivalRPerBar: FastOpportunityHistogram;
  };
  cohorts: {
    bySymbol: Record<string, FastOpportunityCohort>;
    bySession: Record<string, FastOpportunityCohort>;
    byRegime: Record<string, FastOpportunityCohort>;
    bySessionRegime: Record<string, FastOpportunityCohort>;
    byMonth: Record<string, FastOpportunityCohort>;
  };
  hardNegativeCounts: Record<string, number>;
};

export type FastOpportunityCoverage = {
  complete: boolean;
  pages: number;
  scannedCandidates: number;
  acceptedRows: number;
  skippedByReason: Record<string, number>;
  periodStart: string | null;
  periodEnd: string | null;
};

export type FastOpportunitySymbolSnapshot = {
  symbol: string;
  status: 'pending' | 'partial' | 'complete';
  cursor: string | null;
  coverage: FastOpportunityCoverage;
};

export type FastOpportunityCensusSnapshot = {
  schemaVersion: typeof FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION;
  status: FastOpportunitySnapshotStatus;
  asOf: string;
  generatedAt: string;
  updatedAt: string;
  completedAt: string | null;
  symbols: FastOpportunitySymbolSnapshot[];
  overall: {
    rows: number;
    positives: number;
    positiveRate: number;
    exceptional: number;
    hardNegatives: number;
    xauSixDollar: { eligible: number; positives: number; positiveRate: number };
  };
  coverage: FastOpportunityCoverage;
  aggregates: FastOpportunityAggregates;
  source: {
    contractVersion: typeof FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT;
    pointInTime: true;
    executionAuthority: false;
    rowStoragePolicy: 'aggregated_only_no_raw_rows';
  };
  config: {
    fingerprint: string;
    pageLimit: number;
    symbols: string[];
  };
  progress: {
    completedSymbols: number;
    totalSymbols: number;
    exactCompletedSymbolPercent: number;
    mode: 'completed_symbols_only_no_total_history_estimate';
  };
  lastError: { at: string; symbol: string | null; cursor: string | null; message: string } | null;
};

type FastOpportunitySourceRow = {
  symbol: string;
  candleTimestamp: string;
  label: 0 | 1;
  tier: Tier;
  barsTo1R: number | null;
  barsTo1p5R: number | null;
  barsTo2R: number | null;
  fastProfitBucket: SpeedBucket;
  targetBeforeStop: { oneR: boolean; onePointFiveR: boolean; twoR: boolean };
  maxFavorableMove5mR: number;
  maxAdverseMove5mR: number;
  xauSixDollarLabel: 0 | 1 | null;
  session: string;
  regime: string;
  hardNegative: boolean;
  hardNegativeReason: string;
};

export type FastOpportunitySourcePage = {
  contractVersion: string;
  symbol: string;
  asOf: string;
  page: {
    requestedCursor: string | null;
    terminalCursor: string | null;
    nextCursor: string | null;
    hasMore: boolean;
    limit: number;
    scannedCandidates: number;
    acceptedRows: number;
    earliestScannedCandle?: string;
    latestScannedCandle?: string;
  };
  skippedByReason: Record<string, number>;
  rows: FastOpportunitySourceRow[];
  pointInTime: boolean;
  executionAuthority: boolean;
};

type ApiEnvelope<T> = {
  success?: boolean;
  data?: T;
  error?: string | null;
};

export type FastOpportunityCensusRunOptions = {
  environment?: NodeJS.ProcessEnv;
  /** Undefined means an uncapped manual/full crawl. */
  maxPages?: number;
  forceNew?: boolean;
  asOf?: string;
  snapshotPath?: string;
  now?: () => Date;
  fetchPage?: (input: {
    symbol: string;
    asOf: string;
    cursor: string | null;
    limit: number;
  }) => Promise<FastOpportunitySourcePage>;
  onCheckpoint?: (snapshot: FastOpportunityCensusSnapshot) => Promise<void> | void;
};

export type FastOpportunityCensusRunResult = {
  outcome: 'updated' | 'not_due' | 'locked';
  pagesProcessed: number;
  snapshot: FastOpportunityCensusSnapshot | null;
  snapshotPath: string;
};

const projectRoot = resolve(__dirname, '../../..');
const allowedSessions = new Set([
  'asia',
  'london',
  'new_york',
  'london_new_york_overlap',
  'off_hours'
]);
const allowedRegimes = new Set([
  'trend',
  'range',
  'high_volatility',
  'low_volatility'
]);
const allowedHardNegativeReasons = new Set([
  'none',
  'same_bar_ambiguous',
  'directional_tie',
  'stop_before_1R',
  'near_miss_0p75R',
  'quiet'
]);
const finite = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const count = (value: unknown): number => Math.max(0, Math.floor(finite(value)));
const ratio = (numerator: number, denominator: number): number =>
  denominator > 0 ? numerator / denominator : 0;
const iso = (value: string | Date): string => {
  const parsed = new Date(value);
  if (!Number.isFinite(parsed.getTime())) throw new Error('FAST_OPPORTUNITY_CENSUS_TIMESTAMP_INVALID');
  return parsed.toISOString();
};
const list = (name: string, fallback: readonly string[], environment: NodeJS.ProcessEnv): string[] =>
  (environment[name] ?? fallback.join(','))
    .split(',')
    .map((value) => value.trim().toUpperCase())
    .filter((value, index, values) => Boolean(value) && values.indexOf(value) === index);
const integer = (
  name: string,
  fallback: number,
  minimum: number,
  maximum: number,
  environment: NodeJS.ProcessEnv
): number => {
  const parsed = Number.parseInt(environment[name] ?? '', 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};

export function fastOpportunityCensusSnapshotPath(
  environment: NodeJS.ProcessEnv = process.env
): string {
  const configured = environment.FAST_OPPORTUNITY_CENSUS_SNAPSHOT_PATH
    ?? 'storage/runtime/fast-opportunity-census.snapshot.json';
  return isAbsolute(configured) ? resolve(configured) : resolve(projectRoot, configured);
}

export function fastOpportunityCensusSymbols(
  environment: NodeJS.ProcessEnv = process.env
): string[] {
  return list('MARKET_DATA_SYMBOLS', MARKET_SYMBOLS, environment)
    .filter((symbol) => MARKET_SYMBOLS.includes(symbol as typeof MARKET_SYMBOLS[number]));
}

export function fastOpportunityCensusPageLimit(
  environment: NodeJS.ProcessEnv = process.env
): number {
  // One page is deliberately modest because every accepted row contains two
  // audited directional paths. Only this page is resident in memory.
  return integer('FAST_OPPORTUNITY_CENSUS_PAGE_LIMIT', 500, 100, 2_000, environment);
}

export function fastOpportunityCensusMaxPagesPerScheduledCycle(
  environment: NodeJS.ProcessEnv = process.env
): number {
  return integer('FAST_OPPORTUNITY_CENSUS_MAX_PAGES_PER_CYCLE', 8, 1, 100, environment);
}

export function fastOpportunityCensusRefreshIntervalMs(
  environment: NodeJS.ProcessEnv = process.env
): number {
  return integer(
    'FAST_OPPORTUNITY_CENSUS_REFRESH_INTERVAL_SECONDS',
    86_400,
    21_600,
    2_592_000,
    environment
  ) * 1_000;
}

const configFingerprint = (symbols: readonly string[], pageLimit: number): string =>
  createHash('sha256').update(JSON.stringify({
    schemaVersion: FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION,
    sourceContract: FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT,
    symbols,
    pageLimit,
    aggregationContract: 'fast-opportunity-chart-aggregates-v1'
  })).digest('hex');

const emptyCoverage = (): FastOpportunityCoverage => ({
  complete: false,
  pages: 0,
  scannedCandidates: 0,
  acceptedRows: 0,
  skippedByReason: {},
  periodStart: null,
  periodEnd: null
});

const emptyCohort = (): FastOpportunityCohort => ({
  rows: 0,
  positives: 0,
  positiveRate: 0,
  exceptional: 0,
  hardNegatives: 0,
  targetBeforeStop2R: 0,
  targetBeforeStop2RRate: 0,
  mfeR: { count: 0, sum: 0, mean: 0 },
  maeR: { count: 0, sum: 0, mean: 0 },
  fiveBarMfeVelocityRPerBar: { count: 0, sum: 0, mean: 0 },
  oneRArrivalVelocityRPerBar: { count: 0, sum: 0, mean: 0 }
});

const emptyBarrierCdf = (): FastOpportunityBarrierCdf => ({
  eligibleRows: 0,
  firstArrivalCounts: [0, 0, 0, 0, 0],
  cumulative: [1, 2, 3, 4, 5].map((bar) => ({
    bar: bar as 1 | 2 | 3 | 4 | 5,
    count: 0,
    rate: 0
  })),
  noHit: 0
});

const histogram = (
  boundaries: readonly number[],
  labels: readonly string[]
): FastOpportunityHistogram => ({
  count: 0,
  sum: 0,
  mean: 0,
  bins: labels.map((label, index) => ({
    label,
    minInclusive: index === 0 ? null : boundaries[index - 1]!,
    maxExclusive: index < boundaries.length ? boundaries[index]! : null,
    count: 0
  }))
});

const R_BOUNDARIES = [.25, .5, 1, 1.5, 2, 3, 5];
const R_LABELS = ['<0.25R', '0.25-0.5R', '0.5-1R', '1-1.5R', '1.5-2R', '2-3R', '3-5R', '>=5R'];
const VELOCITY_BOUNDARIES = [.1, .2, .3, .5, .75, 1, 1.5];
const VELOCITY_LABELS = ['<0.1R/bar', '0.1-0.2', '0.2-0.3', '0.3-0.5', '0.5-0.75', '0.75-1', '1-1.5', '>=1.5R/bar'];

const emptyAggregates = (): FastOpportunityAggregates => ({
  speedCdf: {
    oneR: emptyBarrierCdf(),
    onePointFiveR: emptyBarrierCdf(),
    twoR: emptyBarrierCdf()
  },
  speedBuckets: {
    immediate_1_2: 0,
    fast_3: 0,
    late_4_5: 0,
    no_fast_profit: 0
  },
  tierCounts: { quiet: 0, medium: 0, strong: 0, exceptional: 0 },
  targetVsStop: {
    oneR: { eligibleRows: 0, targetBeforeStop: 0, stopOrNoTarget: 0, targetBeforeStopRate: 0 },
    onePointFiveR: { eligibleRows: 0, targetBeforeStop: 0, stopOrNoTarget: 0, targetBeforeStopRate: 0 },
    twoR: { eligibleRows: 0, targetBeforeStop: 0, stopOrNoTarget: 0, targetBeforeStopRate: 0 }
  },
  mfeMae: {
    favorableR: histogram(R_BOUNDARIES, R_LABELS),
    adverseR: histogram(R_BOUNDARIES, R_LABELS)
  },
  profitVelocity: {
    fiveBarMfeRPerBar: histogram(VELOCITY_BOUNDARIES, VELOCITY_LABELS),
    oneRArrivalRPerBar: histogram(VELOCITY_BOUNDARIES, VELOCITY_LABELS)
  },
  cohorts: { bySymbol: {}, bySession: {}, byRegime: {}, bySessionRegime: {}, byMonth: {} },
  hardNegativeCounts: {}
});

const createSnapshot = (
  symbols: readonly string[],
  pageLimit: number,
  asOf: string,
  generatedAt: string
): FastOpportunityCensusSnapshot => ({
  schemaVersion: FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION,
  status: 'partial',
  asOf,
  generatedAt,
  updatedAt: generatedAt,
  completedAt: null,
  symbols: symbols.map((symbol) => ({
    symbol,
    status: 'pending',
    cursor: null,
    coverage: emptyCoverage()
  })),
  overall: {
    rows: 0,
    positives: 0,
    positiveRate: 0,
    exceptional: 0,
    hardNegatives: 0,
    xauSixDollar: { eligible: 0, positives: 0, positiveRate: 0 }
  },
  coverage: emptyCoverage(),
  aggregates: emptyAggregates(),
  source: {
    contractVersion: FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT,
    pointInTime: true,
    executionAuthority: false,
    rowStoragePolicy: 'aggregated_only_no_raw_rows'
  },
  config: {
    fingerprint: configFingerprint(symbols, pageLimit),
    pageLimit,
    symbols: [...symbols]
  },
  progress: {
    completedSymbols: 0,
    totalSymbols: symbols.length,
    exactCompletedSymbolPercent: symbols.length ? 0 : 100,
    mode: 'completed_symbols_only_no_total_history_estimate'
  },
  lastError: null
});

const normalizeMean = (metric: { count: number; sum: number; mean: number }): void => {
  metric.mean = ratio(metric.sum, metric.count);
};

const addMetric = (metric: { count: number; sum: number; mean: number }, value: number): void => {
  if (!Number.isFinite(value) || value < 0) return;
  metric.count += 1;
  metric.sum += value;
  normalizeMean(metric);
};

const addHistogram = (metric: FastOpportunityHistogram, value: number): void => {
  if (!Number.isFinite(value) || value < 0) return;
  metric.count += 1;
  metric.sum += value;
  metric.mean = ratio(metric.sum, metric.count);
  const selected = metric.bins.find((bin) =>
    (bin.minInclusive === null || value >= bin.minInclusive)
    && (bin.maxExclusive === null || value < bin.maxExclusive)
  );
  if (!selected) throw new Error('FAST_OPPORTUNITY_HISTOGRAM_BIN_MISSING');
  selected.count += 1;
};

const updateBarrier = (barrier: FastOpportunityBarrierCdf, bars: number | null): void => {
  barrier.eligibleRows += 1;
  if (bars === null) barrier.noHit += 1;
  else barrier.firstArrivalCounts[bars - 1] += 1;
  let cumulative = 0;
  barrier.cumulative = barrier.firstArrivalCounts.map((arrivals, index) => {
    cumulative += arrivals;
    return {
      bar: (index + 1) as 1 | 2 | 3 | 4 | 5,
      count: cumulative,
      rate: ratio(cumulative, barrier.eligibleRows)
    };
  });
};

const updateTargetVsStop = (
  aggregate: FastOpportunityAggregates['targetVsStop'][BarrierKey],
  targetBeforeStop: boolean
): void => {
  aggregate.eligibleRows += 1;
  if (targetBeforeStop) aggregate.targetBeforeStop += 1;
  else aggregate.stopOrNoTarget += 1;
  aggregate.targetBeforeStopRate = ratio(aggregate.targetBeforeStop, aggregate.eligibleRows);
};

const updateCohort = (cohort: FastOpportunityCohort, row: FastOpportunitySourceRow): void => {
  cohort.rows += 1;
  cohort.positives += row.label;
  cohort.positiveRate = ratio(cohort.positives, cohort.rows);
  cohort.exceptional += row.tier === 'exceptional' ? 1 : 0;
  cohort.hardNegatives += row.hardNegative ? 1 : 0;
  cohort.targetBeforeStop2R += row.targetBeforeStop.twoR ? 1 : 0;
  cohort.targetBeforeStop2RRate = ratio(cohort.targetBeforeStop2R, cohort.rows);
  addMetric(cohort.mfeR, row.maxFavorableMove5mR);
  addMetric(cohort.maeR, row.maxAdverseMove5mR);
  addMetric(cohort.fiveBarMfeVelocityRPerBar, row.maxFavorableMove5mR / 5);
  if (row.barsTo1R !== null) addMetric(cohort.oneRArrivalVelocityRPerBar, 1 / row.barsTo1R);
};

const cohortAt = (map: Record<string, FastOpportunityCohort>, key: string): FastOpportunityCohort => {
  map[key] ??= emptyCohort();
  return map[key]!;
};

const validBar = (value: unknown): value is number | null =>
  value === null || (Number.isInteger(value) && Number(value) >= 1 && Number(value) <= 5);

const validateRow = (value: unknown, symbol: string): FastOpportunitySourceRow => {
  if (!value || typeof value !== 'object') throw new Error('FAST_OPPORTUNITY_ROW_INVALID');
  const row = value as FastOpportunitySourceRow;
  if (
    row.symbol !== symbol
    || !Number.isFinite(new Date(row.candleTimestamp).getTime())
    || (row.label !== 0 && row.label !== 1)
    || !(['quiet', 'medium', 'strong', 'exceptional'] as string[]).includes(row.tier)
    || !validBar(row.barsTo1R)
    || !validBar(row.barsTo1p5R)
    || !validBar(row.barsTo2R)
    || !(['immediate_1_2', 'fast_3', 'late_4_5', 'no_fast_profit'] as string[]).includes(row.fastProfitBucket)
    || !row.targetBeforeStop
    || typeof row.targetBeforeStop.oneR !== 'boolean'
    || typeof row.targetBeforeStop.onePointFiveR !== 'boolean'
    || typeof row.targetBeforeStop.twoR !== 'boolean'
    || !Number.isFinite(row.maxFavorableMove5mR)
    || row.maxFavorableMove5mR < 0
    || !Number.isFinite(row.maxAdverseMove5mR)
    || row.maxAdverseMove5mR < 0
    || !allowedSessions.has(row.session)
    || !allowedRegimes.has(row.regime)
    || typeof row.hardNegative !== 'boolean'
    || !allowedHardNegativeReasons.has(row.hardNegativeReason)
    || (row.xauSixDollarLabel !== null && row.xauSixDollarLabel !== 0 && row.xauSixDollarLabel !== 1)
  ) throw new Error('FAST_OPPORTUNITY_ROW_CONTRACT_INVALID');
  return row;
};

export function aggregateFastOpportunityRows(
  snapshot: FastOpportunityCensusSnapshot,
  rows: readonly FastOpportunitySourceRow[]
): void {
  for (const raw of rows) {
    const row = validateRow(raw, raw.symbol);
    if (!snapshot.config.symbols.includes(row.symbol)) {
      throw new Error('FAST_OPPORTUNITY_ROW_SYMBOL_NOT_CONFIGURED');
    }
    snapshot.overall.rows += 1;
    snapshot.overall.positives += row.label;
    snapshot.overall.exceptional += row.tier === 'exceptional' ? 1 : 0;
    snapshot.overall.hardNegatives += row.hardNegative ? 1 : 0;
    snapshot.overall.positiveRate = ratio(snapshot.overall.positives, snapshot.overall.rows);
    if (row.xauSixDollarLabel !== null) {
      snapshot.overall.xauSixDollar.eligible += 1;
      snapshot.overall.xauSixDollar.positives += row.xauSixDollarLabel;
      snapshot.overall.xauSixDollar.positiveRate = ratio(
        snapshot.overall.xauSixDollar.positives,
        snapshot.overall.xauSixDollar.eligible
      );
    }

    const aggregate = snapshot.aggregates;
    aggregate.speedBuckets[row.fastProfitBucket] += 1;
    aggregate.tierCounts[row.tier] += 1;
    updateBarrier(aggregate.speedCdf.oneR, row.barsTo1R);
    updateBarrier(aggregate.speedCdf.onePointFiveR, row.barsTo1p5R);
    updateBarrier(aggregate.speedCdf.twoR, row.barsTo2R);
    updateTargetVsStop(aggregate.targetVsStop.oneR, row.targetBeforeStop.oneR);
    updateTargetVsStop(aggregate.targetVsStop.onePointFiveR, row.targetBeforeStop.onePointFiveR);
    updateTargetVsStop(aggregate.targetVsStop.twoR, row.targetBeforeStop.twoR);
    addHistogram(aggregate.mfeMae.favorableR, row.maxFavorableMove5mR);
    addHistogram(aggregate.mfeMae.adverseR, row.maxAdverseMove5mR);
    addHistogram(aggregate.profitVelocity.fiveBarMfeRPerBar, row.maxFavorableMove5mR / 5);
    if (row.barsTo1R !== null) {
      addHistogram(aggregate.profitVelocity.oneRArrivalRPerBar, 1 / row.barsTo1R);
    }
    aggregate.hardNegativeCounts[row.hardNegativeReason] =
      (aggregate.hardNegativeCounts[row.hardNegativeReason] ?? 0) + 1;

    const month = row.candleTimestamp.slice(0, 7);
    updateCohort(cohortAt(aggregate.cohorts.bySymbol, row.symbol), row);
    updateCohort(cohortAt(aggregate.cohorts.bySession, row.session), row);
    updateCohort(cohortAt(aggregate.cohorts.byRegime, row.regime), row);
    updateCohort(cohortAt(aggregate.cohorts.bySessionRegime, `${row.session}|${row.regime}`), row);
    updateCohort(cohortAt(aggregate.cohorts.byMonth, `${row.symbol}|${month}`), row);
  }
}

const earlier = (left: string | null, right: string | null): string | null => {
  if (!left) return right;
  if (!right) return left;
  return Date.parse(left) <= Date.parse(right) ? left : right;
};
const later = (left: string | null, right: string | null): string | null => {
  if (!left) return right;
  if (!right) return left;
  return Date.parse(left) >= Date.parse(right) ? left : right;
};

const mergeCoverage = (
  coverage: FastOpportunityCoverage,
  page: FastOpportunitySourcePage['page'],
  skippedByReason: Record<string, number>
): void => {
  coverage.pages += 1;
  coverage.scannedCandidates += page.scannedCandidates;
  coverage.acceptedRows += page.acceptedRows;
  for (const [reason, value] of Object.entries(skippedByReason)) {
    coverage.skippedByReason[reason] = (coverage.skippedByReason[reason] ?? 0) + count(value);
  }
  coverage.periodStart = earlier(
    coverage.periodStart,
    page.earliestScannedCandle ? iso(page.earliestScannedCandle) : null
  );
  coverage.periodEnd = later(
    coverage.periodEnd,
    page.latestScannedCandle ? iso(page.latestScannedCandle) : null
  );
};

const refreshProgress = (snapshot: FastOpportunityCensusSnapshot): void => {
  const completedSymbols = snapshot.symbols.filter((item) => item.status === 'complete').length;
  snapshot.progress.completedSymbols = completedSymbols;
  snapshot.progress.totalSymbols = snapshot.symbols.length;
  snapshot.progress.exactCompletedSymbolPercent = snapshot.symbols.length
    ? (completedSymbols / snapshot.symbols.length) * 100
    : 100;
  snapshot.coverage.complete = completedSymbols === snapshot.symbols.length;
  snapshot.status = snapshot.coverage.complete ? 'complete' : 'partial';
};

const validatePage = (
  page: FastOpportunitySourcePage,
  input: { symbol: string; asOf: string; cursor: string | null; limit: number }
): FastOpportunitySourcePage => {
  if (!page || typeof page !== 'object') throw new Error('FAST_OPPORTUNITY_PAGE_INVALID');
  if (page.contractVersion !== FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT) {
    throw new Error('FAST_OPPORTUNITY_SOURCE_CONTRACT_MISMATCH');
  }
  if (page.symbol !== input.symbol) throw new Error('FAST_OPPORTUNITY_PAGE_SYMBOL_MISMATCH');
  if (iso(page.asOf) !== input.asOf) throw new Error('FAST_OPPORTUNITY_PAGE_AS_OF_MISMATCH');
  if (page.pointInTime !== true || page.executionAuthority !== false) {
    throw new Error('FAST_OPPORTUNITY_PAGE_RESEARCH_POLICY_INVALID');
  }
  if (!page.page || !Array.isArray(page.rows) || !page.skippedByReason || typeof page.skippedByReason !== 'object') {
    throw new Error('FAST_OPPORTUNITY_PAGE_SHAPE_INVALID');
  }
  const scanned = count(page.page.scannedCandidates);
  const accepted = count(page.page.acceptedRows);
  if (
    scanned !== page.page.scannedCandidates
    || accepted !== page.page.acceptedRows
    || accepted !== page.rows.length
    || accepted > scanned
    || page.page.limit !== input.limit
    || page.page.requestedCursor !== input.cursor
  ) throw new Error('FAST_OPPORTUNITY_PAGE_COUNTS_INVALID');
  page.rows.forEach((row) => validateRow(row, input.symbol));

  if (scanned === 0 && page.page.hasMore) throw new Error('FAST_OPPORTUNITY_EMPTY_PAGE_HAS_MORE');
  if (scanned > 0 && !page.page.terminalCursor) throw new Error('FAST_OPPORTUNITY_TERMINAL_CURSOR_MISSING');
  if (page.page.hasMore && page.page.nextCursor !== page.page.terminalCursor) {
    throw new Error('FAST_OPPORTUNITY_NEXT_CURSOR_INVALID');
  }
  if (!page.page.hasMore && page.page.nextCursor !== null) {
    throw new Error('FAST_OPPORTUNITY_TERMINAL_PAGE_CURSOR_INVALID');
  }
  if (
    input.cursor
    && page.page.terminalCursor
    && Date.parse(page.page.terminalCursor) <= Date.parse(input.cursor)
  ) throw new Error('FAST_OPPORTUNITY_CURSOR_DID_NOT_ADVANCE');
  return page;
};

const defaultFetchPage = async (input: {
  symbol: string;
  asOf: string;
  cursor: string | null;
  limit: number;
}): Promise<FastOpportunitySourcePage> => {
  const base = (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
  const query = new URLSearchParams({
    symbol: input.symbol,
    limit: String(input.limit),
    asOf: input.asOf
  });
  if (input.cursor) query.set('cursor', input.cursor);
  const timeoutMs = integer(
    'FAST_OPPORTUNITY_CENSUS_REQUEST_TIMEOUT_MS',
    120_000,
    10_000,
    300_000,
    process.env
  );
  const response = await fetch(
    `${base}/v1/research/datasets/fast-opportunity-census?${query.toString()}`,
    {
      headers: {
        accept: 'application/json',
        'x-internal-secret': process.env.API_INTERNAL_SECRET
          ?? 'change_me_internal_secret_please_change'
      },
      signal: AbortSignal.timeout(timeoutMs)
    }
  );
  const payload = await response.json().catch(() => null) as ApiEnvelope<FastOpportunitySourcePage> | null;
  if (!response.ok || !payload?.success || !payload.data) {
    throw new Error(payload?.error ?? `FAST_OPPORTUNITY_API_HTTP_${response.status}`);
  }
  return payload.data;
};

export async function writeFastOpportunityCensusSnapshot(
  snapshot: FastOpportunityCensusSnapshot,
  path = fastOpportunityCensusSnapshotPath()
): Promise<string> {
  await mkdir(dirname(path), { recursive: true });
  const temporary = `${path}.${process.pid}.${Date.now()}.${randomUUID()}.tmp`;
  await writeFile(temporary, `${JSON.stringify(snapshot, null, 2)}\n`, {
    encoding: 'utf8',
    flag: 'wx'
  });
  try {
    await replaceFastOpportunitySnapshotFile(temporary, path);
  } finally {
    // rename removes the temporary file on success.  On a terminal failure,
    // never leave an unbounded trail of large census snapshots behind.
    await unlink(temporary).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
  return path;
}

const RETRYABLE_WINDOWS_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);

/**
 * Windows can transiently reject an otherwise valid atomic replace while a
 * dashboard reader or antivirus scanner has the destination open.  Retry the
 * same rename without deleting the last valid snapshot; readers therefore see
 * either the old complete JSON or the new complete JSON, never a partial file.
 */
export async function replaceFastOpportunitySnapshotFile(
  source: string,
  destination: string,
  renameFile: (from: string, to: string) => Promise<void> = rename,
  wait: (milliseconds: number) => Promise<void> = (milliseconds) =>
    new Promise((resolveWait) => setTimeout(resolveWait, milliseconds))
): Promise<void> {
  const maximumAttempts = 9;
  for (let attempt = 0; attempt < maximumAttempts; attempt += 1) {
    try {
      await renameFile(source, destination);
      return;
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code ?? '';
      if (!RETRYABLE_WINDOWS_RENAME_ERRORS.has(code) || attempt === maximumAttempts - 1) {
        throw error;
      }
      await wait(Math.min(1_000, 25 * (2 ** attempt)));
    }
  }
}

const isSnapshot = (value: unknown): value is FastOpportunityCensusSnapshot => {
  if (!value || typeof value !== 'object') return false;
  const candidate = value as Partial<FastOpportunityCensusSnapshot>;
  return candidate.schemaVersion === FAST_OPPORTUNITY_CENSUS_SNAPSHOT_VERSION
    && (candidate.status === 'partial' || candidate.status === 'complete')
    && typeof candidate.asOf === 'string'
    && Array.isArray(candidate.symbols)
    && Boolean(candidate.coverage)
    && Boolean(candidate.aggregates)
    && candidate.source?.contractVersion === FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT
    && typeof candidate.config?.fingerprint === 'string';
};

export async function readFastOpportunityCensusSnapshot(
  path = fastOpportunityCensusSnapshotPath()
): Promise<FastOpportunityCensusSnapshot | null> {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as unknown;
    if (!isSnapshot(parsed)) throw new Error('FAST_OPPORTUNITY_SNAPSHOT_CONTRACT_INVALID');
    return parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
}

type LockHandle = { path: string; token: string };
const lockStaleMs = 30 * 60_000;

const lockTimestamp = async (path: string): Promise<number> => {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as { heartbeatAt?: string };
    const timestamp = Date.parse(parsed.heartbeatAt ?? '');
    if (Number.isFinite(timestamp)) return timestamp;
  } catch {
    // A torn lock record still has a filesystem timestamp for stale recovery.
  }
  return (await stat(path)).mtimeMs;
};

const acquireLock = async (snapshotPath: string, now: Date): Promise<LockHandle | null> => {
  const path = `${snapshotPath}.lock`;
  await mkdir(dirname(path), { recursive: true });
  const token = randomUUID();
  const record = JSON.stringify({ token, pid: process.pid, heartbeatAt: now.toISOString() });
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const handle = await open(path, 'wx');
      try { await handle.writeFile(record, 'utf8'); } finally { await handle.close(); }
      return { path, token };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      const age = now.getTime() - await lockTimestamp(path);
      if (age <= lockStaleMs || attempt > 0) return null;
      // Recheck the timestamp immediately before stale cleanup so a live full
      // crawl that just heartbeated cannot lose its lock.
      const checkedAge = now.getTime() - await lockTimestamp(path);
      if (checkedAge <= lockStaleMs) return null;
      await unlink(path).catch((unlinkError) => {
        if ((unlinkError as NodeJS.ErrnoException).code !== 'ENOENT') throw unlinkError;
      });
    }
  }
  return null;
};

const touchLock = async (lock: LockHandle, now: Date): Promise<void> => {
  const parsed = JSON.parse(await readFile(lock.path, 'utf8')) as { token?: string };
  if (parsed.token !== lock.token) throw new Error('FAST_OPPORTUNITY_CENSUS_LOCK_LOST');
  await writeFile(lock.path, JSON.stringify({
    token: lock.token,
    pid: process.pid,
    heartbeatAt: now.toISOString()
  }), 'utf8');
  await utimes(lock.path, now, now);
};

const releaseLock = async (lock: LockHandle): Promise<void> => {
  try {
    const parsed = JSON.parse(await readFile(lock.path, 'utf8')) as { token?: string };
    if (parsed.token === lock.token) await unlink(lock.path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
};

const checkpoint = async (
  snapshot: FastOpportunityCensusSnapshot,
  path: string,
  now: () => Date,
  onCheckpoint?: FastOpportunityCensusRunOptions['onCheckpoint']
): Promise<void> => {
  snapshot.updatedAt = now().toISOString();
  refreshProgress(snapshot);
  await writeFastOpportunityCensusSnapshot(snapshot, path);
  await onCheckpoint?.(snapshot);
};

export async function runFastOpportunityCensus(
  options: FastOpportunityCensusRunOptions = {}
): Promise<FastOpportunityCensusRunResult> {
  const environment = options.environment ?? process.env;
  const now = options.now ?? (() => new Date());
  const path = options.snapshotPath ?? fastOpportunityCensusSnapshotPath(environment);
  const symbols = fastOpportunityCensusSymbols(environment);
  if (!symbols.length) throw new Error('FAST_OPPORTUNITY_CENSUS_NO_SYMBOLS');
  const pageLimit = fastOpportunityCensusPageLimit(environment);
  const fingerprint = configFingerprint(symbols, pageLimit);
  const maximumPages = options.maxPages === undefined
    ? Number.POSITIVE_INFINITY
    : Math.max(1, Math.floor(options.maxPages));
  const lock = await acquireLock(path, now());
  if (!lock) {
    return {
      outcome: 'locked',
      pagesProcessed: 0,
      snapshot: await readFastOpportunityCensusSnapshot(path),
      snapshotPath: path
    };
  }

  let snapshot: FastOpportunityCensusSnapshot | null = null;
  let pagesProcessed = 0;
  try {
    const existing = await readFastOpportunityCensusSnapshot(path);
    const requestedAsOf = options.asOf ? iso(options.asOf) : null;
    const resumable = !options.forceNew
      && existing?.status === 'partial'
      && existing.config.fingerprint === fingerprint
      && existing.source.contractVersion === FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT
      && (!requestedAsOf || requestedAsOf === existing.asOf);
    if (resumable) snapshot = existing;
    else {
      const isSameCompletedContract = !options.forceNew
        && existing?.status === 'complete'
        && existing.config.fingerprint === fingerprint
        && existing.source.contractVersion === FAST_OPPORTUNITY_CENSUS_SOURCE_CONTRACT
        && (!requestedAsOf || requestedAsOf === existing.asOf);
      if (isSameCompletedContract) {
        const completedClock = Date.parse(existing.completedAt ?? existing.updatedAt);
        if (now().getTime() - completedClock < fastOpportunityCensusRefreshIntervalMs(environment)) {
          return { outcome: 'not_due', pagesProcessed: 0, snapshot: existing, snapshotPath: path };
        }
      }
      const generatedAt = now().toISOString();
      snapshot = createSnapshot(
        symbols,
        pageLimit,
        requestedAsOf ?? generatedAt,
        generatedAt
      );
      await checkpoint(snapshot, path, now, options.onCheckpoint);
    }

    const fetchPage = options.fetchPage ?? defaultFetchPage;
    while (pagesProcessed < maximumPages && snapshot.status !== 'complete') {
      const symbolState = snapshot.symbols.find((item) => item.status !== 'complete');
      if (!symbolState) {
        snapshot.status = 'complete';
        snapshot.coverage.complete = true;
        break;
      }
      symbolState.status = 'partial';
      const request = {
        symbol: symbolState.symbol,
        asOf: snapshot.asOf,
        cursor: symbolState.cursor,
        limit: snapshot.config.pageLimit
      };
      try {
        const page = validatePage(await fetchPage(request), request);
        aggregateFastOpportunityRows(snapshot, page.rows);
        mergeCoverage(symbolState.coverage, page.page, page.skippedByReason);
        mergeCoverage(snapshot.coverage, page.page, page.skippedByReason);
        symbolState.cursor = page.page.hasMore ? page.page.nextCursor : null;
        if (!page.page.hasMore) {
          symbolState.status = 'complete';
          symbolState.coverage.complete = true;
        }
        snapshot.lastError = null;
        pagesProcessed += 1;
        await checkpoint(snapshot, path, now, options.onCheckpoint);
        await touchLock(lock, now());
      } catch (error) {
        snapshot.lastError = {
          at: now().toISOString(),
          symbol: symbolState.symbol,
          cursor: symbolState.cursor,
          message: error instanceof Error ? error.message : 'FAST_OPPORTUNITY_CENSUS_PAGE_ERROR'
        };
        await checkpoint(snapshot, path, now, options.onCheckpoint);
        throw error;
      }
    }

    refreshProgress(snapshot);
    if (snapshot.status === 'complete' && !snapshot.completedAt) {
      snapshot.completedAt = now().toISOString();
      await checkpoint(snapshot, path, now, options.onCheckpoint);
    }
    return { outcome: 'updated', pagesProcessed, snapshot, snapshotPath: path };
  } finally {
    await releaseLock(lock);
  }
}
