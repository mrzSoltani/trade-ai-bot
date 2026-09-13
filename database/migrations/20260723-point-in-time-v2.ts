import { MongoClient } from 'mongodb';
import { timeframeDurationMs } from '../../apps/api/src/research/point-in-time-contract';

const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const apply = process.argv.includes('--apply');
const batchSize = 500;

type LegacyCandle = {
  _id: unknown;
  timestamp?: Date;
  timeframe?: string;
  createdAt?: Date;
  updatedAt?: Date;
  eventTime?: Date;
  availableTime?: Date;
};

async function migrate(): Promise<void> {
  const client = new MongoClient(uri);
  await client.connect();
  try {
    const collection = client.db(databaseName).collection<LegacyCandle>('marketcandles');
    const query = {
      $or: [
        { eventTime: { $exists: false } },
        { availableTime: { $exists: false } },
        { schemaVersion: { $ne: 'market-observation-v2' } }
      ]
    };
    const total = await collection.countDocuments(query);
    process.stdout.write(`${apply ? 'APPLY' : 'DRY_RUN'} PIT candle migration: ${total} candidate rows\n`);
    if (!apply || total === 0) return;

    const cursor = collection.find(query).sort({ _id: 1 }).batchSize(batchSize);
    let operations: Array<Record<string, unknown>> = [];
    let migrated = 0;
    for await (const candle of cursor) {
      const timestamp = candle.timestamp instanceof Date ? candle.timestamp : null;
      const timeframe = String(candle.timeframe ?? '').toUpperCase() as keyof typeof timeframeDurationMs;
      const duration = timeframeDurationMs[timeframe];
      if (!timestamp || !Number.isFinite(timestamp.getTime()) || !duration) continue;
      const ingestionTime = candle.createdAt instanceof Date ? candle.createdAt : new Date();
      const processingTime = candle.updatedAt instanceof Date ? candle.updatedAt : ingestionTime;
      operations.push({
        updateOne: {
          filter: { _id: candle._id },
          update: {
            $set: {
              eventTime: candle.eventTime ?? timestamp,
              availableTime: candle.availableTime ?? new Date(timestamp.getTime() + duration),
              sourceTime: timestamp,
              ingestionTime,
              processingTime,
              timeframeDurationMs: duration,
              isClosed: true,
              schemaVersion: 'market-observation-v2'
            }
          }
        }
      });
      if (operations.length >= batchSize) {
        const result = await collection.bulkWrite(operations as never[], { ordered: false });
        migrated += result.modifiedCount;
        operations = [];
      }
    }
    if (operations.length) {
      const result = await collection.bulkWrite(operations as never[], { ordered: false });
      migrated += result.modifiedCount;
    }
    process.stdout.write(`PIT candle migration modified ${migrated} rows\n`);
  } finally {
    await client.close();
  }
}

migrate().catch((error: unknown) => {
  process.stderr.write(`PIT migration failed: ${error instanceof Error ? error.message : 'UNKNOWN_ERROR'}\n`);
  process.exitCode = 1;
});

