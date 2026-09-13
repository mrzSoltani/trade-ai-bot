import assert from 'node:assert/strict';
import test from 'node:test';
import { validate } from 'class-validator';
import { TechnicalFeatureSchema } from '../src/database/schemas';
import { ResearchService, TECHNICAL_FEATURE_SET_VERSION } from '../src/research/research.module';
import { RebuildTechnicalFeaturesDto, TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT } from '../src/research/market-data.dto';

type CandleRow = {
  timestamp: Date;
  open: number;
  high: number;
  low: number;
  close: number;
  tickVolume: number;
  spread: number;
};
type TimeBounds = { $gt?: Date; $gte?: Date; $lt?: Date; $lte?: Date; $in?: Date[] };
type CandleQuery = { timestamp?: TimeBounds };
type FeatureWrite = {
  updateOne: {
    filter: { symbol?: string; timeframe?: string; timestamp: Date };
    update: { $set: Record<string, unknown> };
  };
};
type SliceResult = {
  contractVersion: string;
  rangeStartTimestamp: string | null;
  rangeEndTimestamp: string | null;
  nextCursorTimestamp: string | null;
  candlesTarget: number;
  processedCandles: number;
  candlesRead: number;
  featureRows: number;
  chunksWritten: number;
  complete: boolean;
};

const rows = (count: number, firstIndex = 0): CandleRow[] =>
  Array.from({ length: count }, (_, offset) => {
    const index = firstIndex + offset;
    const close = 1.1 + (index * 0.00001) + (Math.sin(index / 9) * 0.0002);
    return {
      timestamp: new Date(Date.UTC(2026, 0, 1, 0, index * 15)),
      open: close - 0.00001,
      high: close + 0.00003,
      low: close - 0.00003,
      close,
      tickVolume: 100 + (index % 37),
      spread: 10 + (index % 3)
    };
  });

const matches = (row: CandleRow, query: CandleQuery): boolean => {
  const value = row.timestamp.getTime();
  const bounds = query.timestamp;
  if (!bounds) return true;
  return !(
    (bounds.$in && !bounds.$in.some((item) => item.getTime() === value))
    ||
    (bounds.$gt && value <= bounds.$gt.getTime())
    || (bounds.$gte && value < bounds.$gte.getTime())
    || (bounds.$lt && value >= bounds.$lt.getTime())
    || (bounds.$lte && value > bounds.$lte.getTime())
  );
};

const liveHarness = (sourceRows: CandleRow[]) => {
  const chunks: FeatureWrite[][] = [];
  const matching = (query: CandleQuery): CandleRow[] =>
    sourceRows.filter((row) => matches(row, query));
  const candleModel = {
    find: (query: CandleQuery = {}) => ({
      lean: async () => matching(query),
      sort: (order: { timestamp: number }) => ({
        limit: (limit: number) => ({
          lean: async () => matching(query)
            .sort((left, right) => order.timestamp * (left.timestamp.getTime() - right.timestamp.getTime()))
            .slice(0, limit)
        })
      })
    }),
    bulkWrite: async (writes: Array<{
      updateOne: {
        filter: { timestamp: Date };
        update: { $set: Record<string, unknown> };
      };
    }>) => {
      for (const write of writes) {
        const next = write.updateOne.update.$set as unknown as CandleRow;
        const index = sourceRows.findIndex((row) =>
          row.timestamp.getTime() === write.updateOne.filter.timestamp.getTime()
        );
        if (index >= 0) sourceRows[index] = next;
        else sourceRows.push(next);
      }
      return { upsertedCount: writes.length, modifiedCount: 0 };
    }
  };
  const featureModel = {
    bulkWrite: async (writes: FeatureWrite[]) => {
      chunks.push(writes);
      return { upsertedCount: writes.length, modifiedCount: 0 };
    }
  };
  return {
    service: new ResearchService(candleModel as never, featureModel as never, {} as never, {} as never, {} as never),
    chunks
  };
};

const harness = (sourceRows: CandleRow[]) => {
  const queries: Array<{ query: CandleQuery; direction: number; limit: number }> = [];
  const chunks: FeatureWrite[][] = [];
  const model = {
    countDocuments: async (query: CandleQuery = {}) => sourceRows.filter((row) => matches(row, query)).length,
    findOne: (query: CandleQuery = {}) => ({
      sort: (order: { timestamp: number }) => ({
        skip: (skip: number) => ({
          lean: async () => [...sourceRows]
            .filter((row) => matches(row, query))
            .sort((left, right) => order.timestamp * (left.timestamp.getTime() - right.timestamp.getTime()))[skip] ?? null
        })
      })
    }),
    find: (query: CandleQuery = {}) => ({
      sort: (order: { timestamp: number }) => ({
        limit: (limit: number) => ({
          lean: async () => {
            queries.push({ query, direction: order.timestamp, limit });
            return [...sourceRows]
              .filter((row) => matches(row, query))
              .sort((left, right) => order.timestamp * (left.timestamp.getTime() - right.timestamp.getTime()))
              .slice(0, limit);
          }
        })
      })
    })
  };
  const featureModel = {
    bulkWrite: async (writes: FeatureWrite[]) => {
      chunks.push(writes);
      return { upsertedCount: writes.length, modifiedCount: 0 };
    }
  };
  return {
    service: new ResearchService(model as never, featureModel as never, {} as never, {} as never, {} as never),
    queries,
    chunks
  };
};

const slice = (value: Record<string, unknown>): SliceResult => value as unknown as SliceResult;

async function rebuildAll(
  service: ResearchService,
  historyLimit: number,
  pageLimit: number
): Promise<SliceResult[]> {
  const output: SliceResult[] = [];
  let previous: SliceResult | null = null;
  for (let attempt = 0; attempt < 20; attempt += 1) {
    const response = slice(await service.rebuildTechnicalFeatures({
      symbol: 'EURUSD',
      timeframe: 'M15',
      historyLimit,
      pageLimit,
      processedCandles: previous?.processedCandles ?? 0,
      ...(previous?.rangeStartTimestamp
        ? { rangeStartTimestamp: previous.rangeStartTimestamp }
        : {}),
      ...(previous?.rangeEndTimestamp
        ? { rangeEndTimestamp: previous.rangeEndTimestamp }
        : {}),
      ...(previous?.nextCursorTimestamp
        ? { cursorTimestamp: previous.nextCursorTimestamp }
        : {}),
      ...(previous ? { expectedCandlesTarget: previous.candlesTarget } : {})
    }));
    output.push(response);
    if (response.complete) return output;
    previous = response;
  }
  throw new Error('TEST_REBUILD_DID_NOT_COMPLETE');
}

const normalizedFeatures = (chunks: FeatureWrite[][]): Record<string, unknown>[] =>
  chunks.flat().map((write) => {
    const feature = { ...write.updateOne.update.$set };
    delete feature.processingTime;
    return feature;
  }).sort((left, right) =>
    new Date(String(left.timestamp)).getTime() - new Date(String(right.timestamp)).getTime()
  );

const technicalProjection = (feature: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries([
    'timestamp', 'emaFast', 'emaSlow', 'rsi', 'atr', 'macd', 'macdSignal',
    'bollingerUpper', 'bollingerMiddle', 'bollingerLower', 'volatility',
    'trendStrength', 'regime', 'supportLevels', 'resistanceLevels',
    'featureSetVersion'
  ].map((key) => [key, feature[key]]));

test('bounded slices are resume-safe and numerically equal to one larger slice', async () => {
  const source = rows(1_460);
  const paged = harness(source);
  const pagedResults = await rebuildAll(paged.service, 1_220, 500);
  assert.deepEqual(pagedResults.map((result) => result.candlesRead), [500, 500, 220]);
  assert.deepEqual(pagedResults.map((result) => result.processedCandles), [500, 1_000, 1_220]);
  assert.equal(pagedResults.at(-1)?.complete, true);
  assert.equal(pagedResults[0]?.contractVersion, TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT);
  assert.deepEqual(paged.chunks.map((chunk) => chunk.length), [500, 500, 220]);

  const firstRangeStart = pagedResults[0]?.rangeStartTimestamp;
  assert.ok(paged.queries.some(({ query, direction, limit }) =>
    direction === -1
    && limit === 240
    && query.timestamp?.$lt?.toISOString() === firstRangeStart
    && query.timestamp?.$gte === undefined
  ), 'first rebuild page must load pre-range causal warm-up');

  const oneSlice = harness(source);
  const oneSliceResults = await rebuildAll(oneSlice.service, 1_220, 5_000);
  assert.equal(oneSliceResults.length, 1);
  assert.deepEqual(
    normalizedFeatures(paged.chunks),
    normalizedFeatures(oneSlice.chunks)
  );
  assert.ok(normalizedFeatures(paged.chunks).every((feature) =>
    feature.featureSetVersion === TECHNICAL_FEATURE_SET_VERSION
  ));
  assert.ok(paged.chunks.flat().every((write) =>
    write.updateOne.filter.symbol === 'EURUSD'
    && write.updateOne.filter.timeframe === 'M15'
    && write.updateOne.filter.timestamp instanceof Date
  ), 'every idempotent upsert must use the compound unique key');
});

test('live tail and sliced rebuild share the exact bounded-240 feature contract', async () => {
  const completeHistory = rows(1_460);
  const rebuilt = harness(completeHistory);
  await rebuildAll(rebuilt.service, 1_220, 500);
  const rebuiltLatest = normalizedFeatures(rebuilt.chunks).at(-1)!;

  const live = liveHarness(rows(1_459));
  const incoming = completeHistory.at(-1)!;
  const liveResult = await live.service.ingestMarketCandles({
    symbol: 'EURUSD',
    timeframe: 'M15',
    calculateFeatures: true,
    candles: [{
      timestamp: incoming.timestamp.toISOString(),
      open: incoming.open,
      high: incoming.high,
      low: incoming.low,
      close: incoming.close,
      tickVolume: incoming.tickVolume,
      spread: incoming.spread
    }]
  });
  assert.equal(liveResult.featureRows, 1);
  const liveLatest = normalizedFeatures(live.chunks).at(-1)!;
  assert.deepEqual(
    technicalProjection(liveLatest),
    technicalProjection(rebuiltLatest)
  );
  assert.equal(liveLatest.featureSetVersion, TECHNICAL_FEATURE_SET_VERSION);

  // Index 1,219 is immediately outside current+239 for the latest row. A
  // radical mutation there must not alter the live-tail feature vector.
  const noisyHistory = rows(1_459);
  noisyHistory[1_219] = {
    ...noisyHistory[1_219]!,
    open: 9,
    high: 10,
    low: 8,
    close: 9,
    tickVolume: 9_999_999
  };
  const noisyLive = liveHarness(noisyHistory);
  await noisyLive.service.ingestMarketCandles({
    symbol: 'EURUSD',
    timeframe: 'M15',
    calculateFeatures: true,
    candles: [{
      timestamp: incoming.timestamp.toISOString(),
      open: incoming.open,
      high: incoming.high,
      low: incoming.low,
      close: incoming.close,
      tickVolume: incoming.tickVolume,
      spread: incoming.spread
    }]
  });
  assert.deepEqual(
    technicalProjection(normalizedFeatures(noisyLive.chunks).at(-1)!),
    technicalProjection(liveLatest)
  );
});

test('a new head candle between slices stays outside the fixed rebuild range', async () => {
  const source = rows(700);
  const current = harness(source);
  const [first] = await rebuildAll(current.service, 500, 500);
  assert.equal(first?.complete, true);

  const paged = harness(source);
  const initial = slice(await paged.service.rebuildTechnicalFeatures({
    symbol: 'EURUSD', timeframe: 'M15', historyLimit: 500, pageLimit: 200
  }));
  source.push(rows(1, 700)[0]!);
  const rest = await rebuildAllFrom(paged.service, initial, 500, 200);
  const final = rest.at(-1)!;
  assert.equal(final.candlesTarget, 500);
  assert.equal(final.rangeEndTimestamp, initial.rangeEndTimestamp);
  assert.equal(final.processedCandles, 500);
});

async function rebuildAllFrom(
  service: ResearchService,
  initial: SliceResult,
  historyLimit: number,
  pageLimit: number
): Promise<SliceResult[]> {
  const output = [initial];
  let previous = initial;
  for (let attempt = 0; attempt < 20 && !previous.complete; attempt += 1) {
    previous = slice(await service.rebuildTechnicalFeatures({
      symbol: 'EURUSD', timeframe: 'M15', historyLimit, pageLimit,
      rangeStartTimestamp: previous.rangeStartTimestamp!,
      rangeEndTimestamp: previous.rangeEndTimestamp!,
      cursorTimestamp: previous.nextCursorTimestamp!,
      processedCandles: previous.processedCandles,
      expectedCandlesTarget: previous.candlesTarget
    }));
    output.push(previous);
  }
  return output;
}

test('an insertion inside processed range rejects the stale cursor contract', async () => {
  const source = rows(700);
  const current = harness(source);
  const first = slice(await current.service.rebuildTechnicalFeatures({
    symbol: 'EURUSD', timeframe: 'M15', historyLimit: 500, pageLimit: 200
  }));
  const insertedAt = new Date(Date.parse(first.rangeStartTimestamp!) + 30_000);
  source.push({ ...source[0]!, timestamp: insertedAt });
  await assert.rejects(
    current.service.rebuildTechnicalFeatures({
      symbol: 'EURUSD', timeframe: 'M15', historyLimit: 500, pageLimit: 200,
      rangeStartTimestamp: first.rangeStartTimestamp!,
      rangeEndTimestamp: first.rangeEndTimestamp!,
      cursorTimestamp: first.nextCursorTimestamp!,
      processedCandles: first.processedCandles,
      expectedCandlesTarget: first.candlesTarget
    }),
    /TECHNICAL_FEATURE_REBUILD_TARGET_CHANGED/
  );
});

test('M1 technical feature rebuild is explicitly complete and skipped', async () => {
  const service = new ResearchService({ find: () => { throw new Error('M1 must not query history'); } } as never, {} as never, {} as never, {} as never, {} as never);
  const result = await service.rebuildTechnicalFeatures({ symbol: 'EURUSD', timeframe: 'M1', historyLimit: 20_000 });
  assert.equal(result.contractVersion, TECHNICAL_FEATURE_REBUILD_SLICE_CONTRACT);
  assert.equal(result.skipped, 'M1_FEATURES_SKIPPED');
  assert.equal(result.complete, true);
});

test('DTO bounds feature pages and TechnicalFeature key is uniquely indexed', async () => {
  const dto = Object.assign(new RebuildTechnicalFeaturesDto(), {
    symbol: 'EURUSD',
    timeframe: 'M15',
    historyLimit: 20_000,
    pageLimit: 5_001,
    processedCandles: 0
  });
  const errors = await validate(dto);
  assert.ok(errors.some((error) => error.property === 'pageLimit'));
  const index = TechnicalFeatureSchema.indexes().find(([keys]) =>
    keys.symbol === 1 && keys.timeframe === 1 && keys.timestamp === 1
  );
  assert.equal(index?.[1]?.unique, true);
});
