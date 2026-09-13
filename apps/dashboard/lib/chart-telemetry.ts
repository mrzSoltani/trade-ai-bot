export const CHART_TELEMETRY_SOURCE_TOTAL = 9;

export type ChartTelemetryConnection = 'live' | 'refreshing' | 'partial' | 'stale';

export type ChartTelemetryAvailability = {
  available: number;
  total: number;
  connection: Exclude<ChartTelemetryConnection, 'refreshing'>;
};

export type ChartTelemetryWatermarks = {
  brokerAccount?: string | null;
  demoExecution?: string | null;
  marketDecision?: string | null;
  modelTraining?: string | null;
  modelTrainingActive?: string | null;
  languageAttempt?: string | null;
  languageModel?: string | null;
  rlFeedback?: string | null;
  historicalFastProfit?: string | null;
  expertPortfolio?: string | null;
};

/** Latest real observation clock; API response generation time is not data freshness. */
export function latestTelemetryWatermark(watermarks: ChartTelemetryWatermarks | null | undefined): string | null {
  if (!watermarks) return null;
  const clocks = Object.values(watermarks).flatMap((value) => {
    if (typeof value !== 'string') return [];
    const timestamp = new Date(value).getTime();
    return Number.isFinite(timestamp) ? [{ value: new Date(timestamp).toISOString(), timestamp }] : [];
  });
  return clocks.sort((left, right) => left.timestamp - right.timestamp).at(-1)?.value ?? null;
}

const validCount = (value: unknown, maximum: number): number =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= maximum
    ? value
    : 0;

/**
 * A green status is deliberately strict: all independent API sources must be
 * present. This indicates transport availability, not that an event-driven
 * series received a new market observation during this refresh.
 */
export function chartTelemetryAvailability(input: {
  available?: unknown;
  total?: unknown;
}): ChartTelemetryAvailability {
  const reportedTotal = typeof input.total === 'number' && Number.isInteger(input.total) && input.total > 0
    ? input.total
    : CHART_TELEMETRY_SOURCE_TOTAL;
  const available = validCount(input.available, reportedTotal);
  const complete = reportedTotal === CHART_TELEMETRY_SOURCE_TOTAL
    && available === CHART_TELEMETRY_SOURCE_TOTAL;
  return {
    available,
    total: reportedTotal,
    connection: complete ? 'live' : available > 0 ? 'partial' : 'stale'
  };
}

export function chartTelemetryStatusText(
  connection: ChartTelemetryConnection,
  availability: Pick<ChartTelemetryAvailability, 'available' | 'total'>
): string {
  if (connection === 'live') return `اتصال ${availability.total} منبع برقرار است`;
  if (connection === 'refreshing') return 'در حال دریافت دادهٔ تازه';
  if (connection === 'partial') {
    return `دادهٔ ناقص ${availability.available}/${availability.total}`;
  }
  return `نمایش آخرین دادهٔ معتبر · منابع ${availability.available}/${availability.total}`;
}
