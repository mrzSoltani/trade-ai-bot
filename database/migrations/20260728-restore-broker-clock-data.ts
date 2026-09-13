import { MongoClient, type Collection, type Document, type Db } from 'mongodb';
import { loadProjectEnvironment } from '../../packages/utils/src/env';

loadProjectEnvironment();

const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const apply = process.argv.includes('--apply');
const expectedSummerOffset = 10_800;
const migrationId = '20260728-restore-broker-clock-data-v1';

const names = {
  candles: 'marketcandles',
  ticks: 'marketticks',
  metadata: 'brokersymbolmetadatas',
  features: 'technicalfeatures',
  sourceCandles: 'quarantine_broker_time_20260725_marketcandles',
  sourceTicks: 'quarantine_broker_time_20260725_marketticks',
  sourceMetadata: 'quarantine_broker_time_20260725_brokersymbolmetadatas',
  backupCandles: 'quarantine_broker_time_20260728_replaced_marketcandles',
  backupTicks: 'quarantine_broker_time_20260728_replaced_marketticks',
  backupMetadata: 'quarantine_broker_time_20260728_replaced_brokersymbolmetadatas',
  backupFeatures: 'quarantine_broker_time_20260728_replaced_technicalfeatures'
} as const;

async function materialize(
  source: Collection<Document>,
  pipeline: Document[]
): Promise<void> {
  await source.aggregate(pipeline, { allowDiskUse: true }).toArray();
}

async function backupActive(
  database: Db,
  sourceName: string,
  targetName: string
): Promise<number> {
  const source = database.collection<Document>(sourceName);
  const count = await source.countDocuments();
  if (!count) return 0;
  await materialize(source, [
    {
      $set: {
        restoreBackup: {
          migrationId,
          backedUpAt: '$$NOW',
          sourceCollection: sourceName
        }
      }
    },
    {
      $merge: {
        into: targetName,
        on: '_id',
        whenMatched: 'replace',
        whenNotMatched: 'insert'
      }
    }
  ]);
  const backedUp = await database.collection(targetName).countDocuments({
    'restoreBackup.migrationId': migrationId
  });
  if (backedUp < count) {
    throw new Error(`ACTIVE_BACKUP_INCOMPLETE:${sourceName}:${backedUp}/${count}`);
  }
  return count;
}

const brokerTimeExpression: Document = {
  $ifNull: [
    '$brokerTime',
    {
      $dateAdd: {
        startDate: '$timestamp',
        unit: 'second',
        amount: '$brokerTimeOffsetSeconds'
      }
    }
  ]
};

const firstOfMonth = (month: number): Document => ({
  $dateFromParts: {
    year: { $year: { date: '$_restoreBrokerTime', timezone: 'UTC' } },
    month,
    day: 1,
    timezone: 'UTC'
  }
});

const firstSunday = (month: number): Document => ({
  $dateAdd: {
    startDate: firstOfMonth(month),
    unit: 'day',
    amount: {
      $mod: [
        {
          $subtract: [
            8,
            { $dayOfWeek: { date: firstOfMonth(month), timezone: 'UTC' } }
          ]
        },
        7
      ]
    }
  }
});

const secondSundayInMarch: Document = {
  $dateAdd: {
    startDate: firstSunday(3),
    unit: 'day',
    amount: 7
  }
};

const firstSundayInNovember: Document = firstSunday(11);

const scheduledOffsetExpression: Document = {
  $cond: [
    {
      $and: [
        { $gte: ['$_restoreBrokerTime', secondSundayInMarch] },
        { $lt: ['$_restoreBrokerTime', firstSundayInNovember] }
      ]
    },
    10_800,
    7_200
  ]
};

const normalizedTimeExpression: Document = {
  $dateSubtract: {
    startDate: '$_restoreBrokerTime',
    unit: 'second',
    amount: '$_restoreOffset'
  }
};

const timeframeDurationExpression: Document = {
  $ifNull: [
    '$timeframeDurationMs',
    {
      $switch: {
        branches: [
          { case: { $eq: ['$timeframe', 'M1'] }, then: 60_000 },
          { case: { $eq: ['$timeframe', 'M5'] }, then: 300_000 },
          { case: { $eq: ['$timeframe', 'M15'] }, then: 900_000 },
          { case: { $eq: ['$timeframe', 'H1'] }, then: 3_600_000 },
          { case: { $eq: ['$timeframe', 'H4'] }, then: 14_400_000 },
          { case: { $eq: ['$timeframe', 'D1'] }, then: 86_400_000 }
        ],
        default: 0
      }
    }
  ]
};

async function restoreCandles(database: Db): Promise<number> {
  const source = database.collection<Document>(names.sourceCandles);
  const expected = await source.countDocuments({
    brokerTimeOffsetSeconds: expectedSummerOffset
  });
  if (expected < 1_000) throw new Error(`CANDLE_RESTORE_SOURCE_TOO_SMALL:${expected}`);

  await materialize(source, [
    { $match: { brokerTimeOffsetSeconds: expectedSummerOffset } },
    { $set: { _restoreBrokerTime: brokerTimeExpression } },
    { $set: { _restoreOffset: scheduledOffsetExpression } },
    {
      $set: {
        timestamp: normalizedTimeExpression,
        eventTime: normalizedTimeExpression,
        sourceTime: normalizedTimeExpression,
        availableTime: {
          $dateAdd: {
            startDate: normalizedTimeExpression,
            unit: 'millisecond',
            amount: timeframeDurationExpression
          }
        },
        brokerTime: '$_restoreBrokerTime',
        brokerTimeOffsetSeconds: '$_restoreOffset',
        brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1',
        qualityFlags: {
          $setUnion: [
            { $ifNull: ['$qualityFlags', []] },
            ['BROKER_TIME_NORMALIZED_US_DST_EET_V1']
          ]
        }
      }
    },
    { $unset: ['_restoreBrokerTime', '_restoreOffset', 'quarantine'] },
    {
      $merge: {
        into: names.candles,
        on: '_id',
        whenMatched: 'replace',
        whenNotMatched: 'insert'
      }
    }
  ]);
  const restored = await database.collection(names.candles).countDocuments({
    brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1'
  });
  if (restored !== expected) {
    throw new Error(`CANDLE_RESTORE_COUNT_MISMATCH:${restored}/${expected}`);
  }
  return restored;
}

async function restoreTicks(database: Db): Promise<number> {
  const source = database.collection<Document>(names.sourceTicks);
  const expected = await source.countDocuments({
    brokerTimeOffsetSeconds: expectedSummerOffset
  });
  if (!expected) return 0;

  // The quarantined tick history currently covers July only. Refuse to reuse
  // content hashes if a future run includes winter ticks whose normalized
  // timestamp (and therefore tickKey) would need to change.
  const nonSummerTicks = await source.countDocuments({
    brokerTimeOffsetSeconds: expectedSummerOffset,
    brokerTime: {
      $not: {
        $gte: new Date('2026-03-08T00:00:00.000Z'),
        $lt: new Date('2026-11-01T00:00:00.000Z')
      }
    }
  });
  if (nonSummerTicks) {
    throw new Error(`TICK_KEY_REHASH_REQUIRED:${nonSummerTicks}`);
  }

  await materialize(source, [
    { $match: { brokerTimeOffsetSeconds: expectedSummerOffset } },
    {
      $set: {
        brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1',
        qualityFlags: {
          $setUnion: [
            { $ifNull: ['$qualityFlags', []] },
            ['BROKER_TIME_NORMALIZED_US_DST_EET_V1']
          ]
        }
      }
    },
    { $unset: 'quarantine' },
    {
      $merge: {
        into: names.ticks,
        on: '_id',
        whenMatched: 'replace',
        whenNotMatched: 'insert'
      }
    }
  ]);
  const restored = await database.collection(names.ticks).countDocuments({
    brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1'
  });
  if (restored !== expected) {
    throw new Error(`TICK_RESTORE_COUNT_MISMATCH:${restored}/${expected}`);
  }
  return restored;
}

async function restoreMetadata(database: Db): Promise<number> {
  const source = database.collection<Document>(names.sourceMetadata);
  const expected = await source.countDocuments({
    brokerTimeOffsetSeconds: expectedSummerOffset
  });
  if (!expected) return 0;
  await materialize(source, [
    { $match: { brokerTimeOffsetSeconds: expectedSummerOffset } },
    {
      $set: {
        brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1'
      }
    },
    { $unset: 'quarantine' },
    {
      $merge: {
        into: names.metadata,
        on: '_id',
        whenMatched: 'replace',
        whenNotMatched: 'insert'
      }
    }
  ]);
  return database.collection(names.metadata).countDocuments({
    brokerTimeNormalizationVersion: 'capitalxtend-us-dst-eet-v1'
  });
}

async function migrate(): Promise<void> {
  const client = new MongoClient(uri);
  await client.connect();
  try {
    const database = client.db(databaseName);
    const sourceCounts = {
      candles: await database.collection(names.sourceCandles).countDocuments({
        brokerTimeOffsetSeconds: expectedSummerOffset
      }),
      ticks: await database.collection(names.sourceTicks).countDocuments({
        brokerTimeOffsetSeconds: expectedSummerOffset
      }),
      metadata: await database.collection(names.sourceMetadata).countDocuments({
        brokerTimeOffsetSeconds: expectedSummerOffset
      })
    };
    const activeCounts = {
      candles: await database.collection(names.candles).countDocuments(),
      ticks: await database.collection(names.ticks).countDocuments(),
      metadata: await database.collection(names.metadata).countDocuments(),
      features: await database.collection(names.features).countDocuments()
    };
    process.stdout.write(
      `${apply ? 'APPLY' : 'DRY_RUN'} ${migrationId} `
      + `source=${JSON.stringify(sourceCounts)} active=${JSON.stringify(activeCounts)}\n`
    );
    if (!apply) return;

    const backedUp = {
      candles: await backupActive(database, names.candles, names.backupCandles),
      ticks: await backupActive(database, names.ticks, names.backupTicks),
      metadata: await backupActive(database, names.metadata, names.backupMetadata),
      features: await backupActive(database, names.features, names.backupFeatures)
    };
    await Promise.all([
      database.collection(names.candles).deleteMany({}),
      database.collection(names.ticks).deleteMany({}),
      database.collection(names.metadata).deleteMany({}),
      // Technical features are deliberately rebuilt from corrected candles;
      // restoring timestamp-shifted derived rows would reintroduce leakage.
      database.collection(names.features).deleteMany({})
    ]);

    const restored = {
      candles: await restoreCandles(database),
      ticks: await restoreTicks(database),
      metadata: await restoreMetadata(database),
      features: 0
    };
    await database.collection('systemlogs').insertOne({
      timestamp: new Date(),
      level: 'warn',
      service: 'database-migration',
      message: 'BROKER_CLOCK_DATA_RESTORED_WITH_DST_NORMALIZATION',
      context: {
        migrationId,
        schedule: 'US_DST_GMT_PLUS_2_3',
        sourceCounts,
        activeCounts,
        backedUp,
        restored,
        derivedFeaturesRequireRebuild: true,
        reversible: true
      }
    });
    process.stdout.write(
      `Restored broker-clock observations ${JSON.stringify(restored)}; `
      + `backedUp=${JSON.stringify(backedUp)}; feature rebuild required.\n`
    );
  } finally {
    await client.close();
  }
}

migrate().catch((error: unknown) => {
  process.stderr.write(
    `Broker-clock restore failed: ${error instanceof Error ? error.message : 'UNKNOWN_ERROR'}\n`
  );
  process.exitCode = 1;
});
