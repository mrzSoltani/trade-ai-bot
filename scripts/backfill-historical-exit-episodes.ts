import { readFile } from 'node:fs/promises';
import path from 'node:path';

import { MongoClient, type Document } from 'mongodb';

import {
  buildHistoricalExitEpisode,
  HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION,
  HISTORICAL_EXIT_REPLAY_SOURCE,
  type HistoricalExitCandle,
  type HistoricalExitObservation,
  type HistoricalExitTrade
} from '../apps/api/src/execution/historical-exit-episode';
import { EXIT_PATH_LABEL_CONTRACT_VERSION } from '../apps/api/src/execution/exit-path-labeling';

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

const finite = (value: unknown, fallback = 0): number => {
  const parsed = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
};
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === 'object'
    ? value as Record<string, unknown>
    : {};
const numericArgument = (
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const prefix = `--${name}=`;
  const raw = process.argv.find((value) => value.startsWith(prefix))?.slice(prefix.length);
  const parsed = Number.parseInt(raw ?? '', 10);
  return Math.max(minimum, Math.min(maximum, Number.isFinite(parsed) ? parsed : fallback));
};
const configuredNumber = (name: string, fallback: number): number => {
  const parsed = Number(process.env[name]);
  return Number.isFinite(parsed) ? parsed : fallback;
};

type ReadinessRow = HistoricalExitObservation | Document;

const cohortEligible = (row: ReadinessRow): boolean => {
  const activationR = row.source === 'demo'
    ? configuredNumber('DEMO_PROFIT_PROTECTION_ACTIVATION_R', .75)
    : configuredNumber('PAPER_EXIT_PROTECTION_ACTIVATION_R', .75);
  const exitNowNetR = finite(row.hypotheticalExitR, finite(row.currentR));
  const executionBufferR = Math.max(0, finite(row.executionCostR)) + .05;
  return row.maturity === 'matured'
    && row.labelContractVersion === EXIT_PATH_LABEL_CONTRACT_VERSION
    && row.transactionCostEstimateComplete === true
    && finite(row.maxFavorableR) >= activationR
    && exitNowNetR > executionBufferR
    && ['exit_now', 'hold', 'indifferent'].includes(String(row.label));
};

const readiness = (rows: ReadinessRow[]): Record<string, unknown> => {
  const eligible = rows.filter(cohortEligible);
  const distinctPositions = new Set(eligible.map((row) => String(row.positionId))).size;
  const availabilityMinuteGroups = new Set(eligible.map((row) => {
    const timestamp = row.maturedAt instanceof Date
      ? row.maturedAt
      : new Date(String(row.maturedAt ?? ''));
    return Number.isFinite(timestamp.getTime())
      ? timestamp.toISOString().slice(0, 16)
      : 'invalid';
  })).size;
  const exitNow = eligible.filter((row) => row.label === 'exit_now').length;
  const defer = eligible.length - exitNow;
  return {
    ready: eligible.length >= 1_000
      && distinctPositions >= 100
      && availabilityMinuteGroups >= 80
      && exitNow >= 50
      && defer >= 50,
    eligibleRows: eligible.length,
    distinctPositions,
    availabilityMinuteGroups,
    labelCounts: { exitNow, defer },
    thresholds: {
      minimumRows: 1_000,
      minimumPositions: 100,
      minimumAvailabilityMinuteGroups: 80,
      minimumExitNow: 50,
      minimumDefer: 50
    },
    reasons: [
      ...(eligible.length < 1_000 ? ['EXIT_POLICY_OBSERVATIONS_BELOW_1000'] : []),
      ...(distinctPositions < 100 ? ['EXIT_POLICY_POSITIONS_BELOW_100'] : []),
      ...(availabilityMinuteGroups < 80
        ? ['EXIT_POLICY_AVAILABILITY_MINUTE_GROUPS_BELOW_80']
        : []),
      ...(exitNow < 50 ? ['EXIT_POLICY_EXIT_LABELS_BELOW_50'] : []),
      ...(defer < 50 ? ['EXIT_POLICY_DEFER_LABELS_BELOW_50'] : [])
    ]
  };
};

async function main(): Promise<void> {
  parseEnv(await readFile(path.resolve('.env'), 'utf8'));
  const apply = process.argv.includes('--apply');
  const limit = numericArgument('limit', 250, 1, 1_000);
  const maximumBars = numericArgument('max-bars-per-position', 60, 2, 240);
  const uri = process.env.MONGO_URI ?? 'mongodb://localhost:27017';
  const databaseName = process.env.MONGO_DB_NAME ?? 'forex_ai_trader';
  const client = new MongoClient(uri, { serverSelectionTimeoutMS: 5_000 });
  try {
    await client.connect();
    const database = client.db(databaseName);
    const positionsCollection = database.collection('positions');
    const tradesCollection = database.collection('trades');
    const ordersCollection = database.collection('orders');
    const candlesCollection = database.collection('marketcandles');
    const observationsCollection = database.collection('exitlearningobservations');

    const positions = await positionsCollection.find({
      source: 'paper',
      status: 'closed',
      openedAt: { $type: 'date' },
      closedAt: { $type: 'date' }
    }).sort({ closedAt: 1, positionId: 1 }).limit(limit).toArray();
    const positionIds = positions.map((position) => String(position.positionId));
    const signalIds = positions.map((position) => String(position.signalId ?? '')).filter(Boolean);
    const orderIds = positions.map((position) => String(position.orderId ?? '')).filter(Boolean);
    const [trades, orders, existingObservations, existingHybridRows] = await Promise.all([
      tradesCollection.find({ positionId: { $in: positionIds } }).toArray(),
      ordersCollection.find({
        $or: [
          { orderId: { $in: orderIds } },
          { signalId: { $in: signalIds } }
        ]
      }).toArray(),
      observationsCollection.find({ positionId: { $in: positionIds } }, {
        projection: { positionId: 1, source: 1, observationKey: 1 }
      }).toArray(),
      observationsCollection.find({
        source: { $in: ['demo', HISTORICAL_EXIT_REPLAY_SOURCE] },
        maturity: 'matured',
        labelContractVersion: EXIT_PATH_LABEL_CONTRACT_VERSION,
        transactionCostEstimateComplete: true
      }).limit(100_000).toArray()
    ]);
    const tradeByPosition = new Map(trades.map((trade) => [String(trade.positionId), trade]));
    const orderById = new Map(orders.map((order) => [String(order.orderId), order]));
    const orderBySignal = new Map(orders.map((order) => [String(order.signalId), order]));
    const existingSourcesByPosition = new Map<string, Set<string>>();
    for (const observation of existingObservations) {
      const positionId = String(observation.positionId);
      const sources = existingSourcesByPosition.get(positionId) ?? new Set<string>();
      sources.add(String(observation.source ?? 'legacy_missing_source'));
      existingSourcesByPosition.set(positionId, sources);
    }

    const reasonCounts: Record<string, number> = {};
    const prepared: HistoricalExitObservation[] = [];
    let eligibleEpisodes = 0;
    let skippedNonReplayExistingEpisodes = 0;
    let resumableReplayEpisodes = 0;
    for (const position of positions) {
      const positionId = String(position.positionId);
      const existingSources = existingSourcesByPosition.get(positionId);
      if (
        existingSources
        && [...existingSources].some((source) => source !== HISTORICAL_EXIT_REPLAY_SOURCE)
      ) {
        skippedNonReplayExistingEpisodes += 1;
        reasonCounts.EXISTING_NON_REPLAY_EPISODE_PRESERVED =
          (reasonCounts.EXISTING_NON_REPLAY_EPISODE_PRESERVED ?? 0) + 1;
        continue;
      }
      if (existingSources?.has(HISTORICAL_EXIT_REPLAY_SOURCE)) resumableReplayEpisodes += 1;
      const trade = tradeByPosition.get(positionId);
      const order = orderById.get(String(position.orderId))
        ?? orderBySignal.get(String(position.signalId));
      if (!trade || !order) {
        const reason = !trade ? 'TRADE_LEDGER_MISSING' : 'ORDER_LEDGER_MISSING';
        reasonCounts[reason] = (reasonCounts[reason] ?? 0) + 1;
        continue;
      }
      const openedAt = new Date(position.openedAt);
      const closedAt = new Date(position.closedAt);
      const candles = await candlesCollection.find({
        symbol: position.symbol,
        timeframe: 'M1',
        timestamp: {
          // Include a causal warm-up so rolling volume and prior-extreme
          // features are available from the first post-entry observation.
          $gte: new Date(
            Math.floor(openedAt.getTime() / 60_000) * 60_000
              - (25 * 60_000)
          ),
          $lt: closedAt
        }
      }).sort({ timestamp: 1 }).limit(maximumBars + 28).toArray() as HistoricalExitCandle[];
      const auditLineage = record(position.auditLineage);
      const episodeTrade: HistoricalExitTrade = {
        positionId,
        tradeId: String(trade.tradeId ?? ''),
        paperDecisionKey: typeof position.paperDecisionKey === 'string'
          ? position.paperDecisionKey
          : null,
        symbol: String(position.symbol),
        strategy: String(position.strategy ?? 'standard'),
        source: String(position.source),
        direction: position.direction === 'sell' ? 'sell' : 'buy',
        lot: finite(position.lot),
        entryPrice: finite(position.entryPrice),
        initialStopLoss: finite(position.initialStopLoss, Number.NaN),
        positionStopLoss: finite(position.stopLoss, Number.NaN),
        orderStopLoss: finite(order.stopLoss, Number.NaN),
        tradeStopLoss: finite(trade.stopLoss, Number.NaN),
        takeProfit: finite(position.takeProfit),
        initialRisk: finite(position.initialRisk),
        openedAt,
        closedAt,
        finalExitPrice: finite(trade.exitPrice),
        finalPnl: finite(trade.pnl, Number.NaN),
        finalR: finite(trade.rMultiple, Number.NaN),
        finalReason: String(trade.reason ?? 'historical_paper_baseline_exit'),
        factorSnapshot: record(auditLineage.factorSnapshot),
        stateVersion: typeof record(auditLineage.factorSnapshot).contract === 'object'
          ? String(record(record(auditLineage.factorSnapshot).contract).stateVersion ?? 'historical-paper-m1-pit-state-v1')
          : 'historical-paper-m1-pit-state-v1',
        mt5OrderAllowed: auditLineage.mt5OrderAllowed === false ? false : null
      };
      const episode = buildHistoricalExitEpisode(episodeTrade, candles, {
        maximumBars,
        horizonBars: configuredNumber('EXIT_POLICY_LABEL_HORIZON_BARS', 5),
        adverseMoveR: configuredNumber('EXIT_POLICY_LABEL_ADVERSE_MOVE_R', .25),
        recoveryMoveR: configuredNumber('EXIT_POLICY_LABEL_RECOVERY_MOVE_R', .15),
        advantageMarginR: configuredNumber('EXIT_POLICY_LABEL_ADVANTAGE_MARGIN_R', .10)
      });
      if (!episode.eligible) {
        for (const reason of episode.reasons) {
          reasonCounts[reason] = (reasonCounts[reason] ?? 0) + 1;
        }
        continue;
      }
      eligibleEpisodes += 1;
      prepared.push(...episode.observations);
    }

    const preparedByKey = new Map(prepared.map((row) => [row.observationKey, row]));
    const projectedByKey = new Map<string, ReadinessRow>();
    for (const row of existingHybridRows) {
      projectedByKey.set(String(row.observationKey), row);
    }
    for (const row of preparedByKey.values()) projectedByKey.set(row.observationKey, row);
    let inserted = 0;
    let matched = 0;
    if (apply && preparedByKey.size > 0) {
      const rows = [...preparedByKey.values()];
      for (let offset = 0; offset < rows.length; offset += 500) {
        const now = new Date();
        const result = await observationsCollection.bulkWrite(
          rows.slice(offset, offset + 500).map((row) => ({
            updateOne: {
              filter: { observationKey: row.observationKey },
              update: {
                $setOnInsert: { ...row, createdAt: now, updatedAt: now }
              },
              upsert: true
            }
          })),
          { ordered: false }
        );
        inserted += result.upsertedCount;
        matched += result.matchedCount;
      }
    }
    const projectedRows = [...projectedByKey.values()];
    console.log(JSON.stringify({
      mode: apply ? 'apply' : 'check',
      contractVersion: HISTORICAL_EXIT_REPLAY_CONTRACT_VERSION,
      source: HISTORICAL_EXIT_REPLAY_SOURCE,
      researchOnly: true,
      executionAllowed: false,
      boundedInput: { limit, maximumBarsPerPosition: maximumBars },
      scannedClosedPaperPositions: positions.length,
      eligibleEpisodes,
      preparedObservations: preparedByKey.size,
      skippedNonReplayExistingEpisodes,
      resumableReplayEpisodes,
      reasonCounts,
      writes: { inserted, matched },
      currentHybridReadiness: readiness(existingHybridRows),
      projectedHybridReadiness: readiness(projectedRows),
      exclusions: {
        fastScalpDemo: 'EXCLUDED_SUB_MINUTE_PATH_CANNOT_BE_RECONSTRUCTED_FROM_M1_WITHOUT_SYNTHETIC_LEAKAGE',
        partialOpeningMinute: 'EXCLUDED',
        terminalDecisionBar: 'EXCLUDED',
        missingMinute: 'REJECT_WHOLE_EPISODE',
        longEpisodeAboveBound: 'REJECT_WHOLE_EPISODE',
        existingNonReplayEpisode: 'PRESERVED_AND_NOT_OVERWRITTEN'
      }
    }, null, 2));
  } finally {
    await client.close();
  }
}

void main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
