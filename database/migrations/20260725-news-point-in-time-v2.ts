import { MongoClient, type ObjectId } from 'mongodb';
import { loadProjectEnvironment } from '../../packages/utils/src/env';

loadProjectEnvironment();

const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const apply = process.argv.includes('--apply');
const batchSize = 250;

type NewsRaw = {
  _id: ObjectId;
  publishedAt?: Date;
  eventTime?: Date;
  availableTime?: Date;
  collectedAt?: Date;
  ingestionTime?: Date;
  processingTime?: Date;
  sourceTime?: Date;
  createdAt?: Date;
  updatedAt?: Date;
  observationSchemaVersion?: string;
};

type NewsCluster = {
  _id: ObjectId;
  newsIds?: ObjectId[];
  eventTime?: Date;
  availableTime?: Date;
  firstSeenAt?: Date;
  lastSeenAt?: Date;
  createdAt?: Date;
  updatedAt?: Date;
  observationSchemaVersion?: string;
};

const validDate = (value: unknown): Date | null => {
  const parsed = value instanceof Date ? value : new Date(String(value ?? ''));
  return Number.isFinite(parsed.getTime()) ? parsed : null;
};
const earliest = (values: unknown[]): Date | null => {
  const dates = values.map(validDate).filter((value): value is Date => value !== null);
  return dates.length ? new Date(Math.min(...dates.map((value) => value.getTime()))) : null;
};
const latest = (values: unknown[]): Date | null => {
  const dates = values.map(validDate).filter((value): value is Date => value !== null);
  return dates.length ? new Date(Math.max(...dates.map((value) => value.getTime()))) : null;
};
const notBefore = (candidate: Date, lowerBound: Date): Date =>
  candidate.getTime() < lowerBound.getTime() ? lowerBound : candidate;

async function migrate(): Promise<void> {
  const client = new MongoClient(uri);
  await client.connect();
  try {
    const database = client.db(databaseName);
    const rawNews = database.collection<NewsRaw>('newsraws');
    const clusters = database.collection<NewsCluster>('newsclusters');
    const rawQuery = { observationSchemaVersion: { $ne: 'news-observation-v2' } };
    const clusterQuery = { observationSchemaVersion: { $ne: 'news-cluster-observation-v2' } };
    const [rawCandidates, clusterCandidates] = await Promise.all([
      rawNews.countDocuments(rawQuery),
      clusters.countDocuments(clusterQuery)
    ]);
    process.stdout.write(`${apply ? 'APPLY' : 'DRY_RUN'} news PIT migration: raw=${rawCandidates}, clusters=${clusterCandidates}\n`);
    if (!apply) return;

    let rawModified = 0;
    for await (const raw of rawNews.find(rawQuery).sort({ _id: 1 }).batchSize(batchSize)) {
      const eventTime = validDate(raw.eventTime ?? raw.publishedAt ?? raw.sourceTime ?? raw.createdAt);
      if (!eventTime) continue;
      const observed = validDate(raw.availableTime ?? raw.collectedAt ?? raw.ingestionTime ?? raw.createdAt) ?? eventTime;
      const availableTime = notBefore(observed, eventTime);
      const result = await rawNews.updateOne({ _id: raw._id }, {
        $set: {
          eventTime,
          sourceTime: validDate(raw.sourceTime) ?? eventTime,
          availableTime,
          collectedAt: validDate(raw.collectedAt) ?? availableTime,
          ingestionTime: validDate(raw.ingestionTime) ?? validDate(raw.createdAt) ?? availableTime,
          processingTime: validDate(raw.processingTime) ?? validDate(raw.updatedAt) ?? availableTime,
          observationSchemaVersion: 'news-observation-v2'
        }
      });
      rawModified += result.modifiedCount;
    }

    let clusterModified = 0;
    for await (const cluster of clusters.find(clusterQuery).sort({ _id: 1 }).batchSize(batchSize)) {
      const newsIds = Array.isArray(cluster.newsIds) ? cluster.newsIds : [];
      const sourceRows = newsIds.length
        ? await rawNews.find({ _id: { $in: newsIds } }).project({
          eventTime: 1,
          publishedAt: 1,
          availableTime: 1,
          collectedAt: 1,
          ingestionTime: 1,
          createdAt: 1
        }).toArray()
        : [];
      const eventTime = earliest(sourceRows.flatMap((row) => [row.eventTime, row.publishedAt]))
        ?? validDate(cluster.eventTime)
        ?? validDate(cluster.createdAt);
      if (!eventTime) continue;
      const observedTimes = sourceRows.map((row) =>
        validDate(row.availableTime ?? row.collectedAt ?? row.ingestionTime ?? row.createdAt)
      ).filter((value): value is Date => value !== null).map((value) => notBefore(value, eventTime));
      const fallbackObserved = validDate(cluster.createdAt)
        ?? validDate(cluster.availableTime ?? cluster.firstSeenAt)
        ?? eventTime;
      const availableTime = earliest(observedTimes) ?? notBefore(fallbackObserved, eventTime);
      const lastSeenAt = latest(observedTimes) ?? availableTime;
      const result = await clusters.updateOne({ _id: cluster._id }, {
        $set: {
          eventTime,
          availableTime,
          firstSeenAt: availableTime,
          lastSeenAt,
          processingTime: validDate(cluster.updatedAt) ?? new Date(),
          observationSchemaVersion: 'news-cluster-observation-v2'
        }
      });
      clusterModified += result.modifiedCount;
    }
    process.stdout.write(`News PIT migration modified raw=${rawModified}, clusters=${clusterModified}\n`);
  } finally {
    await client.close();
  }
}

migrate().catch((error: unknown) => {
  process.stderr.write(`News PIT migration failed: ${error instanceof Error ? error.message : 'UNKNOWN_ERROR'}\n`);
  process.exitCode = 1;
});
