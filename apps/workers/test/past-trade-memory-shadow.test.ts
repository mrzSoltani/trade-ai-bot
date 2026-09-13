import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildPastTradeMemoryShadow,
  pastTradeMemoryShadowPath,
  persistPastTradeMemoryShadow
} from '../src/past-trade-memory-shadow';

const names = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
names[0] = 'session_asia';
names[1] = 'session_london';
names[2] = 'session_new_york';
names[3] = 'session_overlap';

function state(session: 'asia' | 'london' | 'new_york' | 'overlap'): number[] {
  const values = Array.from({ length: 242 }, () => 0);
  values[session === 'asia' ? 0 : session === 'london' ? 1 : session === 'new_york' ? 2 : 3] = 1;
  return values;
}

function experience(
  index: number,
  overrides: Record<string, unknown> = {}
): Record<string, unknown> {
  const day = 1 + index;
  const featureValues = state('london');
  const stateTimestamp = new Date(Date.UTC(2026, 7, day, 10, 0, 0)).toISOString();
  const decisionTimestamp = new Date(Date.UTC(2026, 7, day, 10, 0, 5)).toISOString();
  const openedAt = new Date(Date.UTC(2026, 7, day, 10, 0, 6)).toISOString();
  const closedAt = new Date(Date.UTC(2026, 7, day, 10, 10, 6)).toISOString();
  const labelAvailableAt = new Date(Date.UTC(2026, 7, day, 10, 10, 7)).toISOString();
  const maxFavorableR = index % 2 ? 1.5 : .6;
  const maxAdverseR = index % 2 ? -.2 : -.9;
  const realizedR = index % 2 ? 1 : -.6;
  return {
    experienceId: `experience-${index}`,
    signalId: `signal-${index}`,
    decisionKey: `decision-${index}`,
    source: 'demo',
    strategy: 'unified_learning_canary',
    executionStatus: 'closed',
    maturity: 'mature',
    direction: 'buy',
    executedAction: 1,
    symbol: 'XAUUSD',
    trainingSymbol: 'XAUUSD',
    stateVersion: 'unified-market-v7',
    coordinatorBundleId: 'bundle-v7-test',
    sourceModelVersionsHash: 'b'.repeat(64),
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    featureNames: names,
    features: featureValues,
    featureVectorHash: createHash('sha256')
      .update(JSON.stringify([names, featureValues]))
      .digest('hex'),
    stateTimestamp,
    decisionTimestamp,
    decisionClockSource: 'experience_decision_timestamp',
    openedAt,
    closedAt,
    labelAvailableAt,
    maxFavorableAt: new Date(Date.UTC(2026, 7, day, 10, index % 2 ? 2 : 8, 6)).toISOString(),
    maxAdverseAt: new Date(Date.UTC(2026, 7, day, 10, index % 2 ? 1 : 4, 6)).toISOString(),
    peakUnrealizedPnl: index % 2 ? 15 : 6,
    troughUnrealizedPnl: index % 2 ? -2 : -9,
    outcomeContract: {
      schemaVersion: 'causal-trade-outcome-v1',
      realizedR,
      maxFavorableR,
      maxAdverseR,
      openedAt,
      closedAt
    },
    pathTelemetry: {
      schemaVersion: 'trade-path-telemetry-v2',
      provenance: 'persisted_exit_learning_observations',
      observationCount: 10,
      durationSeconds: 600,
      timeUnderWaterSeconds: index % 2 ? 120 : 420,
      pathCoverageRatio: .9,
      timeUnderWaterRatio: index % 2 ? .2 : .7,
      timePositiveRatio: index % 2 ? .8 : .3,
      timeToObservedPeakSeconds: index % 2 ? 120 : 480,
      totalVariationR: index % 2 ? 1.8 : 2.4,
      favorablePathEfficiency: index % 2 ? .8 : .25,
      netPathEfficiency: index % 2 ? .7 : .2,
      materialDirectionChanges: index % 2 ? 1 : 5,
      oscillationRate: index % 2 ? .125 : .625,
      stagnationRatio: index % 2 ? .1 : .55,
      pathQualityStatus: 'usable'
    },
    ...overrides
  };
}

test('memory keeps mature causal experience separate by exact symbol and decision session', () => {
  const london = [0, 1, 2, 3].map((index) => experience(index));
  const asiaValues = state('asia');
  const asia = experience(5, {
    experienceId: 'experience-asia',
    features: asiaValues,
    featureVectorHash: createHash('sha256')
      .update(JSON.stringify([names, asiaValues]))
      .digest('hex')
  });
  const snapshot = buildPastTradeMemoryShadow([...london, asia], {
    generatedAt: '2026-08-20T00:00:00.000Z',
    minimumOutcomeSamples: 2,
    minimumOutcomeDays: 2,
    minimumUsablePathSamples: 2,
    minimumUsablePathDays: 2
  });

  assert.equal(snapshot.executionAllowed, false);
  assert.equal(snapshot.promotionAuthority, false);
  assert.equal(snapshot.automaticWeightMutation, false);
  assert.equal(snapshot.rawExperienceRetention, false);
  assert.equal(snapshot.acceptedRows, 5);
  assert.equal(snapshot.scopes.length, 2);
  const scope = snapshot.scopes.find((item) => item.scopeKey === 'XAUUSD|london|buy')!;
  assert.equal(scope.direction, 'buy');
  assert.equal(scope.outcomeStatus, 'research_ready');
  assert.equal(scope.pathStatus, 'research_ready');
  assert.equal(scope.excursionMemory.observedHighestFavorableR, 1.5);
  assert.equal(scope.excursionMemory.observedDeepestAdverseR, -.9);
  assert.equal(scope.excursionMemory.observedHighestUnrealizedPnl, 15);
  assert.equal(scope.excursionMemory.observedDeepestUnrealizedPnl, -9);
  assert.equal(scope.excursionMemory.medianTimeToExactMfeSeconds, 300);
  assert.equal(scope.pathMemory.medianTimeToObservedPeakSeconds, 300);
  assert.equal(scope.pathMemory.medianTimeUnderWaterRatio, .45);
  assert.equal(scope.pathMemory.medianOscillationRate, .375);
  assert.equal(JSON.stringify(snapshot).includes('experience-0'), false);
  assert.match(snapshot.evidenceChecksum, /^[a-f0-9]{64}$/);
});

test('BUY and SELL memories never borrow evidence within the same symbol and session', () => {
  const buy = experience(0);
  const sell = experience(1, { direction: 'sell', executedAction: -1 });
  const snapshot = buildPastTradeMemoryShadow([buy, sell], {
    generatedAt: '2026-08-20T00:00:00.000Z',
    minimumOutcomeSamples: 1,
    minimumOutcomeDays: 1,
    minimumUsablePathSamples: 1,
    minimumUsablePathDays: 1
  });

  assert.deepEqual(
    snapshot.scopes.map((scope) => scope.scopeKey),
    ['XAUUSD|london|buy', 'XAUUSD|london|sell']
  );
  const buyMemory = snapshot.scopes.find((scope) => scope.direction === 'buy')!;
  const sellMemory = snapshot.scopes.find((scope) => scope.direction === 'sell')!;
  assert.equal(buyMemory.evidence.retainedSamples, 1);
  assert.equal(sellMemory.evidence.retainedSamples, 1);
  assert.equal(buyMemory.excursionMemory.observedHighestFavorableR, .6);
  assert.equal(sellMemory.excursionMemory.observedHighestFavorableR, 1.5);
});

test('direction and executed action must agree exactly', () => {
  const mismatch = experience(0, { direction: 'sell', executedAction: 1 });
  const snapshot = buildPastTradeMemoryShadow([mismatch], {
    generatedAt: '2026-08-20T00:00:00.000Z'
  });

  assert.equal(snapshot.acceptedRows, 0);
  assert.equal(snapshot.scopes.length, 0);
  assert.equal(snapshot.exclusionReasonCounts.DIRECTION_ACTION_MISMATCH, 1);
});

test('missing, sparse and invalid paths remain nonranking without erasing mature outcomes', () => {
  const missing = experience(0, { pathTelemetry: null });
  const sparse = experience(1, {
    pathTelemetry: {
      schemaVersion: 'trade-path-telemetry-v2',
      provenance: 'persisted_exit_learning_observations',
      observationCount: 2,
      pathQualityStatus: 'sparse'
    }
  });
  const invalid = experience(2, {
    pathTelemetry: {
      ...(experience(2).pathTelemetry as Record<string, unknown>),
      timeToObservedPeakSeconds: 700
    }
  });
  const usable = experience(3);
  const snapshot = buildPastTradeMemoryShadow([missing, sparse, invalid, usable], {
    generatedAt: '2026-08-20T00:00:00.000Z',
    minimumOutcomeSamples: 2,
    minimumOutcomeDays: 2,
    minimumUsablePathSamples: 2,
    minimumUsablePathDays: 2
  });
  const scope = snapshot.scopes[0]!;

  assert.equal(snapshot.acceptedRows, 4);
  assert.equal(snapshot.excludedRows, 0);
  assert.equal(scope.evidence.usablePathSamples, 1);
  assert.equal(scope.pathStatus, 'insufficient_evidence');
  assert.equal(scope.pathMemory.medianTimeToObservedPeakSeconds, 120);
  assert.equal(snapshot.pathNonrankingReasonCounts.PATH_TELEMETRY_MISSING_NONRANKING, 1);
  assert.equal(snapshot.pathNonrankingReasonCounts.PATH_TELEMETRY_SPARSE_NONRANKING, 1);
  assert.equal(snapshot.pathNonrankingReasonCounts.PATH_TELEMETRY_INVALID_NONRANKING, 1);
});

test('flat loss and one-move paths keep nullable efficiency without selection bias', () => {
  const flatPath = experience(0).pathTelemetry as Record<string, unknown>;
  const flatLoss = experience(0, {
    pathTelemetry: {
      ...flatPath,
      totalVariationR: 0,
      favorablePathEfficiency: null,
      netPathEfficiency: null,
      materialDirectionChanges: 0,
      oscillationRate: null,
      stagnationRatio: 1
    }
  });
  const oneMovePath = experience(1).pathTelemetry as Record<string, unknown>;
  const oneMove = experience(1, {
    pathTelemetry: {
      ...oneMovePath,
      favorablePathEfficiency: .9,
      netPathEfficiency: .9,
      materialDirectionChanges: 0,
      oscillationRate: null,
      stagnationRatio: 0
    }
  });
  const snapshot = buildPastTradeMemoryShadow([flatLoss, oneMove], {
    generatedAt: '2026-08-20T00:00:00.000Z',
    minimumUsablePathSamples: 2,
    minimumUsablePathDays: 2
  });
  const scope = snapshot.scopes[0]!;

  assert.equal(snapshot.acceptedRows, 2);
  assert.equal(scope.evidence.usablePathSamples, 2);
  assert.equal(scope.evidence.pathMetricSamples.favorablePathEfficiency, 1);
  assert.equal(scope.evidence.pathMetricSamples.netPathEfficiency, 1);
  assert.equal(scope.evidence.pathMetricSamples.oscillation, 0);
  assert.equal(scope.pathMemory.medianFavorablePathEfficiency, .9);
  assert.equal(scope.pathMemory.medianOscillationRate, null);
  assert.equal(snapshot.pathNonrankingReasonCounts.PATH_TELEMETRY_INVALID_NONRANKING, undefined);
});

test('future labels, wrong lineages and duplicate IDs fail closed', () => {
  const future = experience(0, { labelAvailableAt: '2026-09-01T00:00:00.000Z' });
  const wrongHash = experience(1, { featureVectorHash: 'a'.repeat(64) });
  const duplicate = experience(2, { experienceId: 'duplicate' });
  const snapshot = buildPastTradeMemoryShadow(
    [future, wrongHash, duplicate, { ...duplicate }],
    { generatedAt: '2026-08-20T00:00:00.000Z' }
  );

  assert.equal(snapshot.acceptedRows, 0);
  assert.equal(snapshot.excludedRows, 4);
  assert.equal(snapshot.scopes.length, 0);
  assert.equal(snapshot.exclusionReasonCounts.CAUSAL_CLOCK_INVALID, 1);
  assert.equal(snapshot.exclusionReasonCounts.DECISION_STATE_LINEAGE_INVALID, 1);
  assert.equal(snapshot.exclusionReasonCounts.DUPLICATE_EXPERIENCE_ID, 2);
});

test('out-of-window extrema timestamps stay nonranking while the R outcome remains usable', () => {
  const row = experience(0, {
    maxFavorableAt: '2026-08-01T09:59:00.000Z',
    maxAdverseAt: null,
    troughUnrealizedPnl: null
  });
  const snapshot = buildPastTradeMemoryShadow([row], {
    generatedAt: '2026-08-20T00:00:00.000Z'
  });
  const memory = snapshot.scopes[0]!.excursionMemory;

  assert.equal(snapshot.acceptedRows, 1);
  assert.equal(memory.observedHighestFavorableR, .6);
  assert.equal(memory.exactPeakUnrealizedSamples, 0);
  assert.equal(memory.exactTroughUnrealizedSamples, 0);
  assert.equal(snapshot.extremaNonrankingReasonCounts.FAVORABLE_EXTREMUM_INVALID_NONRANKING, 1);
  assert.equal(snapshot.extremaNonrankingReasonCounts.ADVERSE_EXTREMUM_MISSING_NONRANKING, 1);
});

test('bounded retention is deterministic and input overflow refuses all evidence', () => {
  const rows = [0, 1, 2, 3].map((index) => experience(index));
  const retained = buildPastTradeMemoryShadow(rows, {
    generatedAt: '2026-08-20T00:00:00.000Z',
    maxRowsPerScope: 2
  });
  assert.equal(retained.acceptedRows, 4);
  assert.equal(retained.scopes[0]!.evidence.retainedSamples, 2);
  assert.equal(retained.scopes[0]!.evidence.truncatedByScopeCap, 2);
  assert.equal(retained.scopes[0]!.evidence.periodStart, '2026-08-03T10:10:07.000Z');

  const overflow = buildPastTradeMemoryShadow(rows, {
    generatedAt: '2026-08-20T00:00:00.000Z',
    maxInputRows: 3
  });
  assert.equal(overflow.acceptedRows, 0);
  assert.equal(overflow.excludedRows, 4);
  assert.equal(overflow.exclusionReasonCounts.INPUT_ROW_CAP_EXCEEDED, 4);
});

test('snapshot persistence is atomic, bounded and preserves zero authority', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'past-trade-memory-'));
  const target = path.join(directory, 'memory.json');
  try {
    const snapshot = buildPastTradeMemoryShadow([experience(0)], {
      generatedAt: '2026-08-20T00:00:00.000Z'
    });
    await persistPastTradeMemoryShadow(snapshot, target);
    const persisted = JSON.parse(await readFile(target, 'utf8')) as Record<string, unknown>;
    assert.equal(persisted.schemaVersion, 'past-trade-memory-shadow-v1');
    assert.equal(persisted.executionAllowed, false);
    assert.equal(pastTradeMemoryShadowPath(target), path.resolve(target));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
