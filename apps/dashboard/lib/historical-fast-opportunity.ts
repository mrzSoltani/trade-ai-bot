export type HistoricalFastCdfPoint = {
  bar: 1 | 2 | 3 | 4 | 5;
  count: number;
  rate: number;
};

export type HistoricalFastHistogramBin = {
  label: string;
  minInclusive: number | null;
  maxExclusive: number | null;
  count: number;
};

export type HistoricalFastHistogram = {
  count: number;
  mean: number | null;
  bins: HistoricalFastHistogramBin[];
};

export type HistoricalFastCohort = {
  key: string;
  rows: number;
  positives: number;
  positiveRate: number;
  exceptional: number;
  hardNegatives: number;
  targetBeforeStop2RRate: number | null;
  meanMfeR: number | null;
  meanMaeR: number | null;
  meanProfitVelocityRPerBar: number | null;
};

export type HistoricalFastOpportunityTelemetry = {
  schemaVersion: 'dashboard-fast-opportunity-v1';
  source: 'worker_snapshot' | 'bounded_api_fallback';
  sourceContract: string;
  status: 'partial' | 'complete' | 'failed';
  asOf: string;
  dataWatermark: string | null;
  coverage: {
    complete: boolean;
    hasMore: boolean;
    pages: number;
    scanned: number;
    accepted: number;
    periodStart: string | null;
    periodEnd: string | null;
    completedSymbols: number | null;
    totalSymbols: number | null;
  };
  overall: {
    rows: number;
    positives: number;
    positiveRate: number | null;
    exceptional: number;
    hardNegatives: number;
    xauSixDollar: { eligible: number; positives: number; positiveRate: number | null };
  };
  speedCdf: {
    oneR: { eligibleRows: number; noHit: number; cumulative: HistoricalFastCdfPoint[] };
    onePointFiveR: { eligibleRows: number; noHit: number; cumulative: HistoricalFastCdfPoint[] };
    twoR: { eligibleRows: number; noHit: number; cumulative: HistoricalFastCdfPoint[] };
  };
  targetVsStop: {
    oneR: { eligibleRows: number; targetBeforeStop: number; stopOrNoTarget: number; targetBeforeStopRate: number | null };
    onePointFiveR: { eligibleRows: number; targetBeforeStop: number; stopOrNoTarget: number; targetBeforeStopRate: number | null };
    twoR: { eligibleRows: number; targetBeforeStop: number; stopOrNoTarget: number; targetBeforeStopRate: number | null };
  };
  histograms: {
    mfeR: HistoricalFastHistogram;
    maeR: HistoricalFastHistogram;
    fiveBarVelocityRPerBar: HistoricalFastHistogram;
    oneRArrivalVelocityRPerBar: HistoricalFastHistogram;
  };
  cohorts: {
    bySymbol: HistoricalFastCohort[];
    bySession: HistoricalFastCohort[];
    byRegime: HistoricalFastCohort[];
    byMonth: HistoricalFastCohort[];
  };
  skippedByReason: Record<string, number>;
  reason: string | null;
};

type RecordLike = Record<string, unknown>;

const record = (value: unknown): RecordLike => value && typeof value === 'object' && !Array.isArray(value)
  ? value as RecordLike
  : {};
const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value)
  ? value
  : null;
const count = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && Number.isInteger(parsed) && parsed >= 0 ? parsed : null;
};
const ratio = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 && parsed <= 1 ? parsed : null;
};
const clock = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : null;
};

const histogram = (value: unknown): HistoricalFastHistogram => {
  const source = record(value);
  const validCount = count(source.count) ?? 0;
  return {
    count: validCount,
    mean: validCount > 0 ? finite(source.mean) : null,
    bins: Array.isArray(source.bins) ? source.bins.flatMap((candidate, index) => {
      const bin = record(candidate);
      const label = typeof bin.label === 'string' && bin.label ? bin.label : null;
      const binCount = count(bin.count);
      if (!label || binCount === null) return [];
      return [{
        label,
        minInclusive: bin.minInclusive === null ? null : finite(bin.minInclusive),
        maxExclusive: bin.maxExclusive === null ? null : finite(bin.maxExclusive),
        count: binCount,
        index
      }];
    }).sort((left, right) => left.index - right.index).map(({ index: _index, ...bin }) => bin) : []
  };
};

const cdf = (value: unknown): HistoricalFastOpportunityTelemetry['speedCdf']['oneR'] => {
  const source = record(value);
  const eligibleRows = count(source.eligibleRows) ?? 0;
  return {
    eligibleRows,
    noHit: count(source.noHit) ?? 0,
    cumulative: eligibleRows > 0 && Array.isArray(source.cumulative)
      ? source.cumulative.flatMap((candidate) => {
          const row = record(candidate);
          const bar = count(row.bar);
          const hits = count(row.count);
          const rateValue = ratio(row.rate);
          if (bar === null || bar < 1 || bar > 5 || hits === null || rateValue === null) return [];
          return [{ bar: bar as 1 | 2 | 3 | 4 | 5, count: hits, rate: rateValue }];
        }).sort((left, right) => left.bar - right.bar)
      : []
  };
};

const targetRisk = (value: unknown): HistoricalFastOpportunityTelemetry['targetVsStop']['oneR'] => {
  const source = record(value);
  const eligibleRows = count(source.eligibleRows) ?? 0;
  return {
    eligibleRows,
    targetBeforeStop: count(source.targetBeforeStop) ?? 0,
    stopOrNoTarget: count(source.stopOrNoTarget) ?? 0,
    targetBeforeStopRate: eligibleRows > 0 ? ratio(source.targetBeforeStopRate) : null
  };
};

const cohortList = (value: unknown): HistoricalFastCohort[] => Object.entries(record(value)).flatMap(([key, candidate]) => {
  const source = record(candidate);
  const rows = count(source.rows);
  const positives = count(source.positives);
  const positiveRate = ratio(source.positiveRate);
  if (rows === null || rows <= 0 || positives === null || positiveRate === null) return [];
  const metricMean = (metric: unknown): number | null => {
    const item = record(metric);
    return (count(item.count) ?? 0) > 0 ? finite(item.mean) : null;
  };
  return [{
    key,
    rows,
    positives,
    positiveRate,
    exceptional: count(source.exceptional) ?? 0,
    hardNegatives: count(source.hardNegatives) ?? 0,
    targetBeforeStop2RRate: ratio(source.targetBeforeStop2RRate),
    meanMfeR: metricMean(source.mfeR),
    meanMaeR: metricMean(source.maeR),
    meanProfitVelocityRPerBar: metricMean(source.fiveBarMfeVelocityRPerBar)
  }];
}).sort((left, right) => left.key.localeCompare(right.key));

const countMap = (value: unknown): Record<string, number> => Object.fromEntries(
  Object.entries(record(value)).flatMap(([key, item]) => {
    const parsed = count(item);
    return parsed === null ? [] : [[key, parsed]];
  })
);

/** Strictly narrows the durable worker snapshot to the aggregate-only client contract. */
export function parseHistoricalFastOpportunitySnapshot(
  value: unknown,
  source: HistoricalFastOpportunityTelemetry['source'] = 'worker_snapshot'
): HistoricalFastOpportunityTelemetry | null {
  const snapshot = record(value);
  if (snapshot.schemaVersion !== 'fast-opportunity-census-snapshot-v1') return null;
  const status = snapshot.status === 'complete' || snapshot.status === 'partial' || snapshot.status === 'failed'
    ? snapshot.status
    : null;
  const asOf = clock(snapshot.asOf);
  const sourceInfo = record(snapshot.source);
  if (!status || !asOf || sourceInfo.pointInTime !== true || sourceInfo.executionAuthority !== false) return null;
  const coverage = record(snapshot.coverage);
  const aggregates = record(snapshot.aggregates);
  const speed = record(aggregates.speedCdf);
  const target = record(aggregates.targetVsStop);
  const mfeMae = record(aggregates.mfeMae);
  const velocity = record(aggregates.profitVelocity);
  const cohorts = record(aggregates.cohorts);
  const overall = record(snapshot.overall);
  const xau = record(overall.xauSixDollar);
  const progress = record(snapshot.progress);
  const accepted = count(coverage.acceptedRows) ?? 0;
  const complete = status === 'complete' && coverage.complete === true;
  const periodEnd = clock(coverage.periodEnd);
  const lastError = record(snapshot.lastError);
  return {
    schemaVersion: 'dashboard-fast-opportunity-v1',
    source,
    sourceContract: typeof sourceInfo.contractVersion === 'string' ? sourceInfo.contractVersion : 'N/A',
    status,
    asOf,
    dataWatermark: periodEnd,
    coverage: {
      complete,
      hasMore: !complete,
      pages: count(coverage.pages) ?? 0,
      scanned: count(coverage.scannedCandidates) ?? 0,
      accepted,
      periodStart: clock(coverage.periodStart),
      periodEnd,
      completedSymbols: count(progress.completedSymbols),
      totalSymbols: count(progress.totalSymbols)
    },
    overall: {
      rows: count(overall.rows) ?? accepted,
      positives: count(overall.positives) ?? 0,
      positiveRate: accepted > 0 ? ratio(overall.positiveRate) : null,
      exceptional: count(overall.exceptional) ?? 0,
      hardNegatives: count(overall.hardNegatives) ?? 0,
      xauSixDollar: {
        eligible: count(xau.eligible) ?? 0,
        positives: count(xau.positives) ?? 0,
        positiveRate: (count(xau.eligible) ?? 0) > 0 ? ratio(xau.positiveRate) : null
      }
    },
    speedCdf: {
      oneR: cdf(speed.oneR),
      onePointFiveR: cdf(speed.onePointFiveR),
      twoR: cdf(speed.twoR)
    },
    targetVsStop: {
      oneR: targetRisk(target.oneR),
      onePointFiveR: targetRisk(target.onePointFiveR),
      twoR: targetRisk(target.twoR)
    },
    histograms: {
      mfeR: histogram(mfeMae.favorableR),
      maeR: histogram(mfeMae.adverseR),
      fiveBarVelocityRPerBar: histogram(velocity.fiveBarMfeRPerBar),
      oneRArrivalVelocityRPerBar: histogram(velocity.oneRArrivalRPerBar)
    },
    cohorts: {
      bySymbol: cohortList(cohorts.bySymbol),
      bySession: cohortList(cohorts.bySession),
      byRegime: cohortList(cohorts.byRegime),
      byMonth: cohortList(cohorts.byMonth)
    },
    skippedByReason: countMap(coverage.skippedByReason),
    reason: status === 'failed'
      ? (typeof lastError.message === 'string' ? lastError.message : 'CENSUS_FAILED')
      : accepted > 0 ? null : 'CENSUS_HAS_NO_ACCEPTED_ROWS'
  };
}

export type BoundedFastOpportunityPage = {
  contractVersion?: unknown;
  asOf?: unknown;
  symbol?: unknown;
  pointInTime?: unknown;
  executionAuthority?: unknown;
  page?: unknown;
  skippedByReason?: unknown;
  rows?: unknown;
};

const R_BOUNDS = [.25, .5, 1, 1.5, 2, 3, 5] as const;
const R_LABELS = ['<0.25R', '0.25-0.5R', '0.5-1R', '1-1.5R', '1.5-2R', '2-3R', '3-5R', '>=5R'] as const;
const V_BOUNDS = [.1, .2, .3, .5, .75, 1, 1.5] as const;
const V_LABELS = ['<0.1R/bar', '0.1-0.2', '0.2-0.3', '0.3-0.5', '0.5-0.75', '0.75-1', '1-1.5', '>=1.5R/bar'] as const;

const makeHistogram = (bounds: readonly number[], labels: readonly string[]) => ({
  count: 0,
  sum: 0,
  mean: 0,
  bins: labels.map((label, index) => ({
    label,
    minInclusive: index === 0 ? null : bounds[index - 1]!,
    maxExclusive: index < bounds.length ? bounds[index]! : null,
    count: 0
  }))
});

const addHistogram = (histogramValue: ReturnType<typeof makeHistogram>, value: number): void => {
  histogramValue.count += 1;
  histogramValue.sum += value;
  histogramValue.mean = histogramValue.sum / histogramValue.count;
  const bin = histogramValue.bins.find((item) =>
    (item.minInclusive === null || value >= item.minInclusive)
    && (item.maxExclusive === null || value < item.maxExclusive));
  if (bin) bin.count += 1;
};

type MutableCohort = {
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

const newCohort = (): MutableCohort => ({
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

const addMetric = (metric: MutableCohort['mfeR'], value: number): void => {
  metric.count += 1;
  metric.sum += value;
  metric.mean = metric.sum / metric.count;
};
const earlierClock = (left: string | null, right: string): string =>
  left === null || Date.parse(right) < Date.parse(left) ? right : left;
const laterClock = (left: string | null, right: string): string =>
  left === null || Date.parse(right) > Date.parse(left) ? right : left;

/**
 * Aggregates only the bounded rows actually returned by the API fallback. It
 * deliberately returns partial coverage whenever the cursor says more data
 * exists and never extrapolates the unseen history.
 */
export function buildBoundedFastOpportunityTelemetry(
  pages: readonly BoundedFastOpportunityPage[]
): HistoricalFastOpportunityTelemetry | null {
  if (!pages.length) return null;
  const first = pages[0]!;
  const asOf = clock(first.asOf);
  if (!asOf) return null;
  const speedKeys = ['oneR', 'onePointFiveR', 'twoR'] as const;
  const barsFields = { oneR: 'barsTo1R', onePointFiveR: 'barsTo1p5R', twoR: 'barsTo2R' } as const;
  const firstArrivals = Object.fromEntries(speedKeys.map((key) => [key, [0, 0, 0, 0, 0]])) as Record<typeof speedKeys[number], number[]>;
  const noHit = Object.fromEntries(speedKeys.map((key) => [key, 0])) as Record<typeof speedKeys[number], number>;
  const targetCounts = Object.fromEntries(speedKeys.map((key) => [key, 0])) as Record<typeof speedKeys[number], number>;
  const histMfe = makeHistogram(R_BOUNDS, R_LABELS);
  const histMae = makeHistogram(R_BOUNDS, R_LABELS);
  const histFiveVelocity = makeHistogram(V_BOUNDS, V_LABELS);
  const histArrivalVelocity = makeHistogram(V_BOUNDS, V_LABELS);
  const cohortMaps = {
    bySymbol: {} as Record<string, MutableCohort>,
    bySession: {} as Record<string, MutableCohort>,
    byRegime: {} as Record<string, MutableCohort>,
    bySessionRegime: {} as Record<string, MutableCohort>,
    byMonth: {} as Record<string, MutableCohort>
  };
  const skipped: Record<string, number> = {};
  let rows = 0;
  let positives = 0;
  let exceptional = 0;
  let hardNegatives = 0;
  let xauEligible = 0;
  let xauPositive = 0;
  let scanned = 0;
  let periodStart: string | null = null;
  let periodEnd: string | null = null;
  let hasMore = false;
  const addCohort = (map: Record<string, MutableCohort>, key: string, row: RecordLike, mfe: number, mae: number, oneRBar: number | null): void => {
    const cohort = map[key] ??= newCohort();
    const label = row.label as 0 | 1;
    cohort.rows += 1;
    cohort.positives += label;
    cohort.positiveRate = cohort.positives / cohort.rows;
    cohort.exceptional += row.tier === 'exceptional' ? 1 : 0;
    cohort.hardNegatives += row.hardNegative === true ? 1 : 0;
    cohort.targetBeforeStop2R += record(row.targetBeforeStop).twoR === true ? 1 : 0;
    cohort.targetBeforeStop2RRate = cohort.targetBeforeStop2R / cohort.rows;
    addMetric(cohort.mfeR, mfe);
    addMetric(cohort.maeR, mae);
    addMetric(cohort.fiveBarMfeVelocityRPerBar, mfe / 5);
    if (oneRBar !== null) addMetric(cohort.oneRArrivalVelocityRPerBar, 1 / oneRBar);
  };

  for (const rawPage of pages) {
    if (clock(rawPage.asOf) !== asOf || rawPage.pointInTime !== true || rawPage.executionAuthority !== false) return null;
    const page = record(rawPage.page);
    const pageScanned = count(page.scannedCandidates);
    const pageAccepted = count(page.acceptedRows);
    const pageRows = Array.isArray(rawPage.rows) ? rawPage.rows : null;
    if (pageScanned === null || pageAccepted === null || !pageRows || pageAccepted !== pageRows.length) return null;
    scanned += pageScanned;
    hasMore = page.hasMore === true;
    for (const [reason, rawCount] of Object.entries(record(rawPage.skippedByReason))) {
      const parsed = count(rawCount);
      if (parsed !== null) skipped[reason] = (skipped[reason] ?? 0) + parsed;
    }
    for (const candidate of pageRows) {
      const row = record(candidate);
      const symbol = typeof row.symbol === 'string' && row.symbol ? row.symbol : null;
      const timestamp = clock(row.candleTimestamp);
      const label = row.label === 0 || row.label === 1 ? row.label : null;
      const mfe = finite(row.maxFavorableMove5mR);
      const mae = finite(row.maxAdverseMove5mR);
      const session = typeof row.session === 'string' && row.session ? row.session : null;
      const regime = typeof row.regime === 'string' && row.regime ? row.regime : null;
      const target = record(row.targetBeforeStop);
      if (!symbol || !timestamp || label === null || mfe === null || mae === null || mfe < 0 || mae < 0 || !session || !regime) continue;
      const bars: Record<typeof speedKeys[number], number | null> = { oneR: null, onePointFiveR: null, twoR: null };
      let barsValid = true;
      for (const key of speedKeys) {
        const rawBar = row[barsFields[key]];
        if (rawBar !== null && !(Number.isInteger(rawBar) && Number(rawBar) >= 1 && Number(rawBar) <= 5)) barsValid = false;
        else bars[key] = rawBar === null ? null : Number(rawBar);
        if (typeof target[key] !== 'boolean') barsValid = false;
      }
      if (!barsValid) continue;
      rows += 1;
      positives += label;
      exceptional += row.tier === 'exceptional' ? 1 : 0;
      hardNegatives += row.hardNegative === true ? 1 : 0;
      periodStart = earlierClock(periodStart, timestamp);
      periodEnd = laterClock(periodEnd, timestamp);
      for (const key of speedKeys) {
        const bar = bars[key];
        if (bar === null) noHit[key] += 1;
        else firstArrivals[key][bar - 1] = (firstArrivals[key][bar - 1] ?? 0) + 1;
        if (target[key] === true) targetCounts[key] += 1;
      }
      addHistogram(histMfe, mfe);
      addHistogram(histMae, mae);
      addHistogram(histFiveVelocity, mfe / 5);
      if (bars.oneR !== null) addHistogram(histArrivalVelocity, 1 / bars.oneR);
      const xauLabel = row.xauSixDollarLabel;
      if (xauLabel === 0 || xauLabel === 1) { xauEligible += 1; xauPositive += xauLabel; }
      addCohort(cohortMaps.bySymbol, symbol, row, mfe, mae, bars.oneR);
      addCohort(cohortMaps.bySession, session, row, mfe, mae, bars.oneR);
      addCohort(cohortMaps.byRegime, regime, row, mfe, mae, bars.oneR);
      addCohort(cohortMaps.bySessionRegime, `${session}|${regime}`, row, mfe, mae, bars.oneR);
      addCohort(cohortMaps.byMonth, `${symbol}|${timestamp.slice(0, 7)}`, row, mfe, mae, bars.oneR);
    }
  }
  const makeBarrier = (key: typeof speedKeys[number]) => {
    let running = 0;
    return {
      eligibleRows: rows,
      firstArrivalCounts: firstArrivals[key],
      cumulative: firstArrivals[key].map((value, index) => ({
        bar: index + 1,
        count: (running += value),
        rate: rows > 0 ? running / rows : 0
      })),
      noHit: noHit[key]
    };
  };
  const makeTarget = (key: typeof speedKeys[number]) => ({
    eligibleRows: rows,
    targetBeforeStop: targetCounts[key],
    stopOrNoTarget: rows - targetCounts[key],
    targetBeforeStopRate: rows > 0 ? targetCounts[key] / rows : 0
  });
  const complete = !hasMore;
  return parseHistoricalFastOpportunitySnapshot({
    schemaVersion: 'fast-opportunity-census-snapshot-v1',
    status: complete ? 'complete' : 'partial',
    asOf,
    source: {
      contractVersion: typeof first.contractVersion === 'string' ? first.contractVersion : 'historical-fast-opportunity-census-pit-v1',
      pointInTime: true,
      executionAuthority: false
    },
    coverage: {
      complete,
      pages: pages.length,
      scannedCandidates: scanned,
      acceptedRows: rows,
      skippedByReason: skipped,
      periodStart,
      periodEnd
    },
    overall: {
      rows,
      positives,
      positiveRate: rows > 0 ? positives / rows : 0,
      exceptional,
      hardNegatives,
      xauSixDollar: { eligible: xauEligible, positives: xauPositive, positiveRate: xauEligible > 0 ? xauPositive / xauEligible : 0 }
    },
    progress: { completedSymbols: complete ? 1 : 0, totalSymbols: 1 },
    aggregates: {
      speedCdf: { oneR: makeBarrier('oneR'), onePointFiveR: makeBarrier('onePointFiveR'), twoR: makeBarrier('twoR') },
      targetVsStop: { oneR: makeTarget('oneR'), onePointFiveR: makeTarget('onePointFiveR'), twoR: makeTarget('twoR') },
      mfeMae: { favorableR: histMfe, adverseR: histMae },
      profitVelocity: { fiveBarMfeRPerBar: histFiveVelocity, oneRArrivalRPerBar: histArrivalVelocity },
      cohorts: cohortMaps
    }
  }, 'bounded_api_fallback');
}
