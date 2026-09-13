import { MongoClient, type IndexDescription } from 'mongodb';

const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const definitions: Record<string, IndexDescription[]> = {
  marketcandles: [{ key: { symbol: 1, timeframe: 1, timestamp: 1 }, unique: true }, { key: { symbol: 1, timeframe: 1, availableTime: 1 } }, { key: { eventTime: -1 } }, { key: { ingestionTime: -1 } }],
  marketticks: [{ key: { tickKey: 1 }, unique: true, sparse: true }, { key: { symbol: 1, eventTime: -1 } }, { key: { symbol: 1, captureMode: 1, eventTime: -1 } }, { key: { symbol: 1, availableTime: -1 } }],
  brokersymbolmetadatas: [{ key: { metadataKey: 1 }, unique: true }, { key: { symbol: 1, availableTime: -1 } }],
  newsraws: [{ key: { contentHash: 1 }, unique: true }, { key: { source: 1, publishedAt: -1 } }, { key: { availableTime: -1 } }, { key: { isDuplicate: 1 } }, { key: { telegramDeliveredAt: 1, createdAt: -1 } }],
  newsaianalyses: [{ key: { newsId: 1 } }, { key: { contentHash: 1, modelVersion: 1, promptVersion: 1 } }, { key: { eventType: 1, currency: 1, analyzedAt: -1 } }, { key: { affectedSymbols: 1 } }],
  economicevents: [{ key: { sourceEventKey: 1 }, unique: true }, { key: { canonicalReleaseKey: 1, scheduledAt: 1 } }, { key: { currency: 1, scheduledAt: 1 } }, { key: { impactLevel: 1, scheduledAt: 1 } }, { key: { telegramDeliveredAt: 1, createdAt: -1 } }],
  economiceventobservations: [{ key: { observationKey: 1 }, unique: true }, { key: { canonicalReleaseKey: 1, availableAt: 1 } }],
  macroseries: [{ key: { seriesId: 1, observationDate: 1, vintageDate: 1 }, unique: true, sparse: true }, { key: { seriesId: 1, availableTime: 1 } }],
  technicalfeatures: [{ key: { symbol: 1, timeframe: 1, timestamp: 1 }, unique: true }, { key: { featureSetVersion: 1, availableTime: 1 } }],
  datasetmanifests: [{ key: { manifestId: 1 }, unique: true }, { key: { datasetName: 1, generatedAt: -1 } }],
  signals: [{ key: { signalId: 1 }, unique: true }, { key: { symbol: 1, timestamp: -1 } }, { key: { riskStatus: 1 } }, { key: { telegramDeliveredAt: 1, createdAt: -1 } }],
  orders: [
    { key: { orderId: 1 }, unique: true },
    { key: { executionId: 1 }, unique: true, sparse: true },
    { key: { source: 1, paperDecisionKey: 1 }, unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } }
  ],
  positions: [
    { key: { positionId: 1 }, unique: true },
    { key: { signalId: 1, source: 1 }, unique: true, sparse: true },
    { key: { source: 1, paperDecisionKey: 1 }, unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } },
    { key: { source: 1, status: 1, symbol: 1 } },
    { key: { source: 1, tradeChannelPublicationEligible: 1, tradeChannelPublicationVersion: 1, tradeChannelEntryDeliveredAt: 1, openedAt: 1 } }
  ],
  trades: [
    { key: { tradeId: 1 }, unique: true },
    { key: { source: 1, positionId: 1 }, unique: true, partialFilterExpression: { source: 'paper', positionId: { $type: 'string' } } },
    { key: { source: 1, paperDecisionKey: 1 }, unique: true, partialFilterExpression: { source: 'paper', paperDecisionKey: { $type: 'string' } } },
    { key: { source: 1, closedAt: -1 } },
    { key: { source: 1, telegramDeliveredAt: 1, createdAt: -1 } },
    { key: { source: 1, tradeChannelPublicationEligible: 1, tradeChannelPublicationVersion: 1, realizedPnlHistoryAvailable: 1, tradeChannelExitDeliveredAt: 1, closedAt: 1 } }
  ],
  modelversions: [{ key: { modelVersion: 1 }, unique: true }, { key: { datasetManifestId: 1 } }], trainingruns: [{ key: { runId: 1 }, unique: true }, { key: { modelType: 1, finishedAt: 1 } }],
  modelpredictions: [{ key: { predictionKey: 1 }, unique: true, sparse: true }, { key: { modelVersion: 1, timestamp: -1 } }, { key: { symbol: 1, timeframe: 1, timestamp: -1 } }, { key: { 'metadata.bundleId': 1, modelType: 1, 'realizedOutcome.status': 1 } }, { key: { 'realizedOutcome.status': 1, 'metadata.feedbackEligible': 1, 'realizedOutcome.maturedAt': -1, timestamp: -1 } }, { key: { 'realizedOutcome.status': 1, 'metadata.feedbackEligible': 1, symbol: 1, timeframe: 1, horizon: 1, 'realizedOutcome.maturedAt': -1, timestamp: -1 } }, { key: { 'realizedOutcome.status': 1, feedbackNextAttemptAt: 1, feedbackAttemptedAt: 1, timestamp: 1 } }],
  unifieddecisions: [{ key: { decisionKey: 1 }, unique: true }, { key: { symbol: 1, timestamp: -1 } }],
  rlepisodes: [{ key: { episodeId: 1 }, unique: true }], rlpolicies: [{ key: { policyVersion: 1 }, unique: true }],
  riskevents: [{ key: { eventId: 1 }, unique: true }, { key: { timestamp: -1 } }, { key: { telegramDeliveredAt: 1, createdAt: -1 } }],
  operationalnotifications: [{ key: { eventKey: 1 }, unique: true }, { key: { telegramDeliveredAt: 1, occurredAt: -1 } }, { key: { source: 1, occurredAt: -1 } }],
  systemlogs: [{ key: { timestamp: -1 } }],
  systemsettings: [{ key: { key: 1 }, unique: true }]
};

async function createIndexes(): Promise<void> {
  const client = new MongoClient(uri);
  try {
    await client.connect();
    const db = client.db(databaseName);
    const technical = db.collection('technicalfeatures');
  const technicalExists = await db.listCollections(
    { name: 'technicalfeatures' },
    { nameOnly: true }
  ).hasNext();
  const duplicate = technicalExists ? await technical.aggregate<{
    _id: { symbol: string; timeframe: string; timestamp: Date };
    count: number;
  }>([
    {
      $group: {
        _id: { symbol: '$symbol', timeframe: '$timeframe', timestamp: '$timestamp' },
        count: { $sum: 1 }
      }
    },
    { $match: { count: { $gt: 1 } } },
    { $limit: 1 }
  ], { allowDiskUse: true }).next() : null;
  if (duplicate) {
    throw new Error(
      `TECHNICAL_FEATURE_UNIQUE_INDEX_BLOCKED_BY_DUPLICATE:${JSON.stringify(duplicate)}`
    );
  }
  const exactTechnicalKey = JSON.stringify({ symbol: 1, timeframe: 1, timestamp: 1 });
  const existingTechnicalIndexes = technicalExists
    ? await technical.listIndexes().toArray()
    : [];
  const conflicting = existingTechnicalIndexes.filter((index) =>
    JSON.stringify(index.key) === exactTechnicalKey && index.unique !== true
  );
  for (const index of conflicting) {
    if (typeof index.name !== 'string') {
      throw new Error('TECHNICAL_FEATURE_NONUNIQUE_INDEX_NAME_MISSING');
    }
    await technical.dropIndex(index.name);
    console.log(JSON.stringify({
      event: 'technical_feature_nonunique_index_dropped',
      collection: 'technicalfeatures',
      index: index.name,
      duplicateGroups: 0
    }));
  }
    for (const [collection, indexes] of Object.entries(definitions)) {
      await db.collection(collection).createIndexes(indexes);
      console.log(`indexes ensured: ${collection}`);
    }
  } finally {
    await client.close();
  }
}
createIndexes().catch((error: unknown) => { console.error(error); process.exitCode = 1; });
