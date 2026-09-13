import { MongoClient, type Document } from 'mongodb';
import { loadProjectEnvironment } from '../../packages/utils/src/env';

loadProjectEnvironment();

const apply = process.argv.includes('--apply');
const uri = process.env.MONGO_URI ?? 'mongodb://127.0.0.1:27017';
const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
const stateVersion = 'unified-market-v7';

const publicMetric = (key: string): boolean => key.startsWith(
  'validation_'
) || key.startsWith(
  'test_'
) || key.startsWith(
  'stress_'
) || key.startsWith(
  'promotion_'
) || key.startsWith(
  'selection_'
) || key.startsWith(
  'feature_stability_'
) || key.startsWith(
  'feature_ablation_'
) || key.startsWith('quality_gate_');

const record = (value: unknown): Document =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Document
    : {};

const promotionGate = (metadata: unknown): Document | null => {
  const gate = record(record(metadata).quality_gate);
  if (!Object.keys(gate).length) return null;
  const rawReasons = Array.isArray(gate.reasons) ? gate.reasons : [];
  const reasons = [...new Set(rawReasons
    .filter((reason): reason is string => typeof reason === 'string')
    .map((reason) => reason.trim())
    .filter((reason) => /^[A-Z0-9_:-]{1,160}$/.test(reason)))]
    .slice(0, 64);
  return {
    contractVersion: 'unified-hard-promotion-v1',
    passed: gate.passed === true,
    reasons,
    requireHardPromotionEvidence: gate.require_hard_promotion_evidence === true,
    accuracyOrAucCanGrantPromotion: gate.accuracy_or_auc_can_grant_promotion === true
  };
};

async function migrate(): Promise<void> {
  const client = new MongoClient(uri);
  await client.connect();
  try {
    const database = client.db(databaseName);
    const versions = database.collection<Document>('modelversions');
    const runs = database.collection<Document>('trainingruns');
    const candidates = await versions.find({
      stateVersion,
      modelType: { $in: ['unified_market_5m', 'unified_market_15m', 'unified_market_30m'] }
    }).project({
      _id: 1,
      modelVersion: 1,
      modelType: 1,
      status: 1,
      validationMetrics: 1,
      promotionGate: 1
    }).toArray();

    const updates: Array<{ updateOne: { filter: Document; update: Document } }> = [];
    let missingRun = 0;
    for (const version of candidates) {
      const modelVersion = String(version.modelVersion ?? '').trim();
      if (!modelVersion) continue;
      const run = await runs.findOne({
        modelVersion,
        modelType: version.modelType,
        status: version.status
      }, { projection: { metrics: 1, metadata: 1 } });
      if (!run) {
        missingRun += 1;
        continue;
      }
      const metrics = Object.fromEntries(Object.entries(record(run.metrics))
        .filter(([key, value]) => publicMetric(key) && typeof value === 'number' && Number.isFinite(value)));
      const gate = promotionGate(run.metadata);
      if (!Object.keys(metrics).length && !gate) continue;
      updates.push({
        updateOne: {
          filter: { _id: version._id, modelVersion, stateVersion },
          update: {
            $set: {
              validationMetrics: { ...record(version.validationMetrics), ...metrics },
              ...(gate ? { promotionGate: gate } : {})
            }
          }
        }
      });
    }

    process.stdout.write(JSON.stringify({
      mode: apply ? 'apply' : 'dry_run',
      stateVersion,
      scanned: candidates.length,
      eligibleUpdates: updates.length,
      missingRun
    }) + '\n');
    if (apply && updates.length) {
      const result = await versions.bulkWrite(updates, { ordered: false });
      process.stdout.write(JSON.stringify({ modified: result.modifiedCount }) + '\n');
    }
  } finally {
    await client.close();
  }
}

migrate().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.message : 'UNKNOWN_ERROR'}\n`);
  process.exitCode = 1;
});
