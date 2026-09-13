import { readFile } from 'node:fs/promises';
import path from 'node:path';

import { MongoClient, type Document } from 'mongodb';

import {
  labelExitPath
} from '../apps/api/src/execution/exit-path-labeling';

function parseEnv(text: string): void {
  for (const line of text.split(/\r?\n/u)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const separator = trimmed.indexOf('=');
    if (separator < 1) continue;
    const key = trimmed.slice(0, separator).trim();
    let value = trimmed.slice(separator + 1).trim();
    if (
      value.length >= 2
      && ((value.startsWith('"') && value.endsWith('"'))
        || (value.startsWith("'") && value.endsWith("'")))
    ) value = value.slice(1, -1);
    if (process.env[key] === undefined) process.env[key] = value;
  }
}

const numeric = (name: string, fallback: number): number => {
  const value = Number(process.env[name]);
  return Number.isFinite(value) ? value : fallback;
};

async function main(): Promise<void> {
  parseEnv(await readFile(path.resolve('.env'), 'utf8'));
  const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
  const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
  const apply = process.argv.includes('--apply');
  const client = new MongoClient(uri, { serverSelectionTimeoutMS: 5_000 });
  try {
  await client.connect();
  const collection = client.db(databaseName).collection('exitlearningobservations');
  const rows = await collection.find({
    finalR: { $type: 'number' },
    observationKey: { $type: 'string' },
    positionId: { $type: 'string' }
  }).sort({ positionId: 1, observedAt: 1 }).toArray();
  const grouped = new Map<string, Document[]>();
  for (const row of rows) {
    const positionId = String(row.positionId);
    const group = grouped.get(positionId) ?? [];
    group.push(row);
    grouped.set(positionId, group);
  }
  const operations: Parameters<typeof collection.bulkWrite>[0] = [];
  const eventCounts: Record<string, number> = {};
  for (const [positionId, observations] of grouped) {
    const terminal = observations.at(-1);
    if (!terminal) continue;
    const labels = labelExitPath(
      observations.map((observation) => ({
        observationKey: String(observation.observationKey),
        observedAt: observation.observedAt as Date,
        currentR: Number(observation.hypotheticalExitR ?? observation.currentR ?? 0),
        intervalHighR: Number(observation.intervalHighR ?? observation.currentR ?? 0),
        intervalLowR: Number(observation.intervalLowR ?? observation.currentR ?? 0)
      })),
      Number(terminal.finalR ?? 0),
      {
        horizonBars: numeric('EXIT_POLICY_LABEL_HORIZON_BARS', 5),
        adverseMoveR: numeric('EXIT_POLICY_LABEL_ADVERSE_MOVE_R', .25),
        recoveryMoveR: numeric('EXIT_POLICY_LABEL_RECOVERY_MOVE_R', .15),
        advantageMarginR: numeric('EXIT_POLICY_LABEL_ADVANTAGE_MARGIN_R', .10),
        maximumGapMs: numeric('EXIT_POLICY_LABEL_MAXIMUM_GAP_SECONDS', 90) * 1_000
      }
    );
    for (const label of labels) {
      eventCounts[label.firstPassageEvent] = (eventCounts[label.firstPassageEvent] ?? 0) + 1;
      operations.push({
        updateOne: {
          filter: { observationKey: label.observationKey, positionId },
          update: {
            $set: {
              exitAdvantageR: label.exitAdvantageR,
              continuationR: label.continuationR,
              downsideBarrierR: label.downsideBarrierR,
              upsideBarrierR: label.upsideBarrierR,
              labelHorizonBars: label.labelHorizonBars,
              firstPassageEvent: label.firstPassageEvent,
              labelContractVersion: label.labelContractVersion,
              label: label.label,
              maturity: label.maturity,
              exclusionReason: label.exclusionReason,
              labelAvailableAt: terminal.maturedAt ?? terminal.labelAvailableAt,
              maturedAt: terminal.maturedAt ?? terminal.labelAvailableAt
            }
          }
        }
      });
    }
  }
  if (apply && operations.length > 0) await collection.bulkWrite(operations, { ordered: false });
  console.log(JSON.stringify({
    mode: apply ? 'apply' : 'check',
    positions: grouped.size,
    observations: operations.length,
    eventCounts
  }, null, 2));
  } finally {
    await client.close();
  }
}

void main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
});
