import { createHash } from 'node:crypto';

export const MARKET_OBSERVATION_SCHEMA_VERSION = 'market-observation-v2';
export const DATASET_MANIFEST_SCHEMA_VERSION = 'dataset-manifest-v2';

export const timeframeDurationMs = {
  M1: 60_000,
  M5: 5 * 60_000,
  M15: 15 * 60_000,
  H1: 60 * 60_000,
  H4: 4 * 60 * 60_000,
  D1: 24 * 60 * 60_000
} as const;

export type PointInTimeframe = keyof typeof timeframeDurationMs;

export type PointInTimeFields = {
  eventTime: Date;
  availableTime: Date;
  sourceTime: Date;
  ingestionTime: Date;
  processingTime: Date;
  brokerTime: Date | null;
  brokerTimeOffsetSeconds: number | null;
  schemaVersion: typeof MARKET_OBSERVATION_SCHEMA_VERSION;
};

const validDate = (value: Date | string | undefined): Date | null => {
  if (value === undefined) return null;
  const parsed = value instanceof Date ? new Date(value.getTime()) : new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed : null;
};

export function candlePointInTimeFields(input: {
  timestamp: Date | string;
  timeframe: string;
  sourceTime?: Date | string;
  availableTime?: Date | string;
  ingestionTime?: Date | string;
  processingTime?: Date | string;
  brokerTime?: Date | string;
  brokerTimeOffsetSeconds?: number | null;
}): PointInTimeFields {
  const eventTime = validDate(input.timestamp);
  if (!eventTime) throw new Error('INVALID_MARKET_EVENT_TIME');
  const normalizedTimeframe = input.timeframe.toUpperCase() as PointInTimeframe;
  const duration = timeframeDurationMs[normalizedTimeframe];
  if (!duration) throw new Error('UNSUPPORTED_POINT_IN_TIME_TIMEFRAME');

  const earliestAvailability = new Date(eventTime.getTime() + duration);
  const suppliedAvailability = validDate(input.availableTime);
  const availableTime = suppliedAvailability && suppliedAvailability > earliestAvailability
    ? suppliedAvailability
    : earliestAvailability;
  const sourceTime = validDate(input.sourceTime) ?? eventTime;
  const ingestionTime = validDate(input.ingestionTime) ?? new Date();
  const processingTime = validDate(input.processingTime) ?? ingestionTime;
  const brokerTime = validDate(input.brokerTime);
  const rawOffset = input.brokerTimeOffsetSeconds;
  const brokerTimeOffsetSeconds = typeof rawOffset === 'number' && Number.isInteger(rawOffset) && Math.abs(rawOffset) <= 14 * 60 * 60
    ? rawOffset
    : null;

  return {
    eventTime,
    availableTime,
    sourceTime,
    ingestionTime,
    processingTime,
    brokerTime,
    brokerTimeOffsetSeconds,
    schemaVersion: MARKET_OBSERVATION_SCHEMA_VERSION
  };
}

export function isPointInTimeVisible(
  observation: { availableTime?: Date | string | null },
  asOf: Date | string
): boolean {
  const availableTime = observation.availableTime ? validDate(observation.availableTime) : null;
  const decisionTime = validDate(asOf);
  return availableTime !== null && decisionTime !== null && availableTime.getTime() <= decisionTime.getTime();
}

function stableValue(value: unknown): unknown {
  if (value instanceof Date) return value.toISOString();
  if (Array.isArray(value)) return value.map(stableValue);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([left], [right]) => left.localeCompare(right))
        .map(([key, item]) => [key, stableValue(item)])
    );
  }
  if (typeof value === 'number' && !Number.isFinite(value)) return String(value);
  return value;
}

export function stableContentHash(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(stableValue(value))).digest('hex');
}

export function datasetRowsHash(
  context: Record<string, unknown>,
  rows: ReadonlyArray<Record<string, unknown>>
): string {
  const hash = createHash('sha256');
  hash.update(JSON.stringify(stableValue(context)));
  for (const row of rows) hash.update(JSON.stringify(stableValue(row)));
  return hash.digest('hex');
}

/**
 * Hash only fields that can change the payload consumed by model training.
 *
 * Operational clocks such as processingTime are deliberately excluded. They
 * change on every API request and would otherwise make an unchanged dataset
 * look new, inflating the apparent amount of validation evidence.
 */
export function semanticTrainingRowsHash(
  context: Record<string, unknown>,
  rows: ReadonlyArray<Record<string, unknown>>
): string {
  const hash = createHash('sha256');
  hash.update(JSON.stringify(stableValue({
    ...context,
    hashSemantics: 'model-training-and-fast-profit-auxiliary-payload-v3'
  })));
  for (const row of rows) {
    hash.update(JSON.stringify(stableValue(semanticTrainingRow(row))));
  }
  return hash.digest('hex');
}

const semanticTrainingRow = (row: Record<string, unknown>) => ({
  timestamp: row.timestamp ?? null,
  symbol: row.symbol ?? null,
  features: row.features ?? null,
  labelDirection: row.labelDirection ?? null,
  returnHorizon: row.returnHorizon ?? null,
  executionReturn: row.executionReturn ?? null,
  executionLongReturn: row.executionLongReturn ?? null,
  executionShortReturn: row.executionShortReturn ?? null,
  transactionCost: row.transactionCost ?? null,
  impulseLabel: row.impulseLabel ?? null,
  impulseDirection: row.impulseDirection ?? null,
  impulseBarsToTarget: row.impulseBarsToTarget ?? null,
  impulseBarsTo1R: row.impulseBarsTo1R ?? null,
  impulseBarsTo1p5R: row.impulseBarsTo1p5R ?? null,
  impulseBarsTo2R: row.impulseBarsTo2R ?? null,
  impulseTargetRPerBar: row.impulseTargetRPerBar ?? null,
  impulseTargetRiskReward: row.impulseTargetRiskReward ?? null,
  impulseTier: row.impulseTier ?? null,
  impulseStrength: row.impulseStrength ?? null,
  fastProfitBucket: row.fastProfitBucket ?? null,
  impulseMaxFavorableMove5mPrice:
    row.impulseMaxFavorableMove5mPrice ?? null,
  impulseMaxAdverseMove5mPrice:
    row.impulseMaxAdverseMove5mPrice ?? null,
  impulseMaxFavorableMove5mR: row.impulseMaxFavorableMove5mR ?? null,
  impulseMaxAdverseMove5mR: row.impulseMaxAdverseMove5mR ?? null,
  xauSixDollarLabel: row.xauSixDollarLabel ?? null,
  xauSixDollarDirection: row.xauSixDollarDirection ?? null,
  xauSixDollarBarsToTarget: row.xauSixDollarBarsToTarget ?? null,
  xauSixDollarThresholdPrice: row.xauSixDollarThresholdPrice ?? null,
  impulseMaturityAt: row.impulseMaturityAt ?? null,
  impulseDefinitionVersion: row.impulseDefinitionVersion ?? null,
  marketStructureFeatures: row.marketStructureFeatures ?? null
});

/** Same semantic hash with bounded event-loop yielding for large API builds. */
export async function semanticTrainingRowsHashCooperative(
  context: Record<string, unknown>,
  rows: ReadonlyArray<Record<string, unknown>>,
  yieldEvery = 16
): Promise<string> {
  const hash = createHash('sha256');
  hash.update(JSON.stringify(stableValue({
    ...context,
    hashSemantics: 'model-training-and-fast-profit-auxiliary-payload-v3'
  })));
  const cadence = Math.max(1, Math.trunc(yieldEvery));
  for (let index = 0; index < rows.length; index += 1) {
    hash.update(JSON.stringify(stableValue(semanticTrainingRow(rows[index]!))));
    if ((index + 1) % cadence === 0) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }
  return hash.digest('hex');
}
