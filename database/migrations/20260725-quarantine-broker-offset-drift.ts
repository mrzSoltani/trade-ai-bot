import { MongoClient, type Collection, type Document, type ObjectId } from 'mongodb';
import { loadProjectEnvironment } from '../../packages/utils/src/env';

loadProjectEnvironment();

const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const apply = process.argv.includes('--apply');
const expectedOffset = Number.parseInt(
  process.env.MT5_SERVER_TIME_OFFSET_FALLBACK_SECONDS ?? '0',
  10
);
const batchSize = 250;
const migrationId = '20260725-broker-offset-drift';

type CandleKey = { symbol?: string; timeframe?: string; timestamp?: Date };

async function quarantineBatch(
  target: Collection<Document>,
  documents: Document[],
  reason: string
): Promise<void> {
  if (!documents.length) return;
  const quarantinedAt = new Date();
  await target.bulkWrite(documents.map((document) => ({
    replaceOne: {
      filter: { _id: document._id },
      replacement: {
        ...document,
        quarantine: { migrationId, reason, expectedOffset, quarantinedAt }
      },
      upsert: true
    }
  })), { ordered: false });
}

async function quarantineSimpleCollection(
  source: Collection<Document>,
  target: Collection<Document>,
  query: Document,
  reason: string
): Promise<number> {
  let moved = 0;
  let batch: Document[] = [];
  for await (const document of source.find(query).sort({ _id: 1 }).batchSize(batchSize)) {
    batch.push(document);
    if (batch.length < batchSize) continue;
    await quarantineBatch(target, batch, reason);
    const ids = batch.map((item) => item._id);
    moved += (await source.deleteMany({ _id: { $in: ids } })).deletedCount;
    batch = [];
  }
  if (batch.length) {
    await quarantineBatch(target, batch, reason);
    const ids = batch.map((item) => item._id);
    moved += (await source.deleteMany({ _id: { $in: ids } })).deletedCount;
  }
  return moved;
}

async function migrate(): Promise<void> {
  if (!Number.isFinite(expectedOffset) || Math.abs(expectedOffset) > 14 * 60 * 60) {
    throw new Error('INVALID_EXPECTED_BROKER_OFFSET');
  }
  const client = new MongoClient(uri);
  await client.connect();
  try {
    const database = client.db(databaseName);
    const candles = database.collection<Document>('marketcandles');
    const ticks = database.collection<Document>('marketticks');
    const metadata = database.collection<Document>('brokersymbolmetadatas');
    const features = database.collection<Document>('technicalfeatures');
    const candleQuery = {
      brokerTimeOffsetSeconds: { $exists: true, $ne: expectedOffset }
    };
    const tickQuery = {
      brokerTimeOffsetSeconds: { $exists: true, $ne: expectedOffset }
    };
    const metadataQuery = {
      brokerTimeOffsetSeconds: { $exists: true, $ne: expectedOffset }
    };
    const [candleCount, tickCount, metadataCount] = await Promise.all([
      candles.countDocuments(candleQuery),
      ticks.countDocuments(tickQuery),
      metadata.countDocuments(metadataQuery)
    ]);
    process.stdout.write(
      `${apply ? 'APPLY' : 'DRY_RUN'} broker-offset quarantine expected=${expectedOffset}: `
      + `candles=${candleCount}, ticks=${tickCount}, metadata=${metadataCount}\n`
    );
    if (!apply) return;

    const quarantinedCandles = database.collection<Document>(
      'quarantine_broker_time_20260725_marketcandles'
    );
    const quarantinedFeatures = database.collection<Document>(
      'quarantine_broker_time_20260725_technicalfeatures'
    );
    let movedCandles = 0;
    let movedFeatures = 0;
    let candleBatch: Document[] = [];
    for await (const candle of candles.find(candleQuery).sort({ _id: 1 }).batchSize(batchSize)) {
      candleBatch.push(candle);
      if (candleBatch.length < batchSize) continue;
      const keys = candleBatch.flatMap((item): CandleKey[] =>
        typeof item.symbol === 'string'
        && typeof item.timeframe === 'string'
        && item.timestamp instanceof Date
          ? [{ symbol: item.symbol, timeframe: item.timeframe, timestamp: item.timestamp }]
          : []
      );
      const affectedFeatures = keys.length ? await features.find({ $or: keys }).toArray() : [];
      await quarantineBatch(quarantinedFeatures, affectedFeatures, 'DERIVED_FROM_OFFSET_DRIFT_CANDLE');
      if (affectedFeatures.length) {
        movedFeatures += (await features.deleteMany({
          _id: { $in: affectedFeatures.map((item) => item._id as ObjectId) }
        })).deletedCount;
      }
      await quarantineBatch(quarantinedCandles, candleBatch, 'BROKER_OFFSET_DRIFT');
      movedCandles += (await candles.deleteMany({
        _id: { $in: candleBatch.map((item) => item._id as ObjectId) }
      })).deletedCount;
      candleBatch = [];
    }
    if (candleBatch.length) {
      const keys = candleBatch.flatMap((item): CandleKey[] =>
        typeof item.symbol === 'string'
        && typeof item.timeframe === 'string'
        && item.timestamp instanceof Date
          ? [{ symbol: item.symbol, timeframe: item.timeframe, timestamp: item.timestamp }]
          : []
      );
      const affectedFeatures = keys.length ? await features.find({ $or: keys }).toArray() : [];
      await quarantineBatch(quarantinedFeatures, affectedFeatures, 'DERIVED_FROM_OFFSET_DRIFT_CANDLE');
      if (affectedFeatures.length) {
        movedFeatures += (await features.deleteMany({
          _id: { $in: affectedFeatures.map((item) => item._id as ObjectId) }
        })).deletedCount;
      }
      await quarantineBatch(quarantinedCandles, candleBatch, 'BROKER_OFFSET_DRIFT');
      movedCandles += (await candles.deleteMany({
        _id: { $in: candleBatch.map((item) => item._id as ObjectId) }
      })).deletedCount;
    }

    const movedTicks = await quarantineSimpleCollection(
      ticks,
      database.collection('quarantine_broker_time_20260725_marketticks'),
      tickQuery,
      'BROKER_OFFSET_DRIFT'
    );
    const movedMetadata = await quarantineSimpleCollection(
      metadata,
      database.collection('quarantine_broker_time_20260725_brokersymbolmetadatas'),
      metadataQuery,
      'BROKER_OFFSET_DRIFT'
    );
    await database.collection('systemlogs').insertOne({
      timestamp: new Date(),
      level: 'warn',
      service: 'database-migration',
      message: 'BROKER_OFFSET_DRIFT_QUARANTINED',
      context: {
        migrationId,
        expectedOffset,
        movedCandles,
        movedTicks,
        movedMetadata,
        movedFeatures,
        reversible: true
      }
    });
    process.stdout.write(
      `Broker-offset quarantine moved candles=${movedCandles}, ticks=${movedTicks}, `
      + `metadata=${movedMetadata}, derivedFeatures=${movedFeatures}\n`
    );
  } finally {
    await client.close();
  }
}

migrate().catch((error: unknown) => {
  process.stderr.write(
    `Broker-offset quarantine failed: ${error instanceof Error ? error.message : 'UNKNOWN_ERROR'}\n`
  );
  process.exitCode = 1;
});
