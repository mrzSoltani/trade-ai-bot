import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  buildTradePathQualityShadow,
  persistTradePathQualityShadow,
  tradePathQualityShadowPath
} from '../src/trade-path-quality-shadow';

const sourceHash = 'a'.repeat(64);
const names = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
names[238] = 'session_asia';
names[239] = 'session_london';
names[240] = 'session_new_york';
names[241] = 'session_overlap';

type RowOptions = {
  symbol?: string;
  session?: 'asia' | 'london' | 'new_york' | 'overlap' | 'off';
  day?: number;
  durationSeconds?: number;
  maxFavorableR?: number;
  maxAdverseR?: number;
  realizedR?: number;
  path?: Record<string, unknown>;
  featureZero?: number;
};

function row(index: number, options: RowOptions = {}): Record<string, unknown> {
  const symbol = options.symbol ?? 'EURUSD';
  const day = options.day ?? index + 1;
  const durationSeconds = options.durationSeconds ?? 10 * 60;
  const decision = new Date(Date.UTC(2026, 7, day, 8, 0, 0));
  const opened = new Date(decision.getTime() + 30_000);
  const closed = new Date(opened.getTime() + durationSeconds * 1_000);
  const maxFavorableR = options.maxFavorableR ?? 1.2;
  const maxAdverseR = options.maxAdverseR ?? -.2;
  const realizedR = options.realizedR ?? .8;
  const features = Array.from({ length: 242 }, () => 0);
  features[0] = options.featureZero ?? index / 10;
  const session = options.session ?? 'london';
  features[238] = session === 'asia' ? 1 : 0;
  features[239] = session === 'london' ? 1 : 0;
  features[240] = session === 'new_york' ? 1 : 0;
  features[241] = session === 'overlap' ? 1 : 0;
  const defaultPath = {
    schemaVersion: 'trade-path-telemetry-v2',
    provenance: 'persisted_exit_learning_observations',
    observationCount: 10,
    durationSeconds,
    timeToFirstPositiveSeconds: 60,
    timeTo025RSeconds: 120,
    timeTo05RSeconds: 180,
    timeTo1RSeconds: 360,
    timeUnderWaterSeconds: durationSeconds * .2,
    adverseBeforeRecovery: false,
    pathCoverageRatio: .8,
    timeUnderWaterRatio: .2,
    timePositiveRatio: .8,
    timeToObservedPeakSeconds: Math.min(420, durationSeconds),
    totalVariationR: 2,
    favorablePathEfficiency: .8,
    netPathEfficiency: .6,
    materialDirectionChanges: 2,
    oscillationRate: .2,
    stagnationRatio: .1,
    medianObservationCadenceSeconds: 60,
    observationGapsOver90Seconds: 0,
    pathQualityStatus: 'usable',
    ...options.path
  };
  return {
    experienceId: `experience-${symbol}-${index}`,
    signalId: `signal-${symbol}-${index}`,
    decisionKey: `decision-${symbol}-${index}`,
    symbol,
    trainingSymbol: symbol,
    coordinatorBundleId: `bundle-${symbol}`,
    sourceModelVersionsHash: sourceHash,
    featureVectorHash: createHash('sha256')
      .update(JSON.stringify([names, features]))
      .digest('hex'),
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    timestamp: decision.toISOString(),
    stateTimestamp: decision.toISOString(),
    decisionTimestamp: decision.toISOString(),
    decisionClockSource: 'experience_decision_timestamp',
    openedAt: opened.toISOString(),
    closedAt: closed.toISOString(),
    labelAvailableAt: closed.toISOString(),
    featureNames: [...names],
    features,
    source: 'demo',
    strategy: 'unified_learning_canary',
    executionStatus: 'closed',
    maturity: 'mature',
    mature: true,
    executedAction: 1,
    direction: 'buy',
    maxFavorableR,
    maxAdverseR,
    realizedR,
    rMultiple: realizedR,
    barsHeld: Math.ceil(durationSeconds / 60),
    outcomeContract: {
      schemaVersion: 'causal-trade-outcome-v1',
      maxFavorableR,
      maxAdverseR,
      realizedR
    },
    pathTelemetry: defaultPath
  };
}

test('shadow contract separates direction, adverse entry timing and directional grind per symbol/session', () => {
  const clean = row(1);
  const grind = row(2, {
    durationSeconds: 30 * 60,
    maxFavorableR: .8,
    maxAdverseR: -.7,
    realizedR: .3,
    path: {
      timeTo05RSeconds: 15 * 60,
      timeTo1RSeconds: null,
      timeUnderWaterSeconds: 1_260,
      timeUnderWaterRatio: .7,
      timePositiveRatio: .3,
      adverseBeforeRecovery: true,
      favorablePathEfficiency: .3,
      netPathEfficiency: .2,
      oscillationRate: .6,
      stagnationRatio: .5
    }
  });
  const flatLoss = row(3, {
    maxFavorableR: .1,
    maxAdverseR: -1,
    realizedR: -1,
    path: {
      timeToFirstPositiveSeconds: null,
      timeTo025RSeconds: null,
      timeTo05RSeconds: null,
      timeTo1RSeconds: null,
      timeUnderWaterSeconds: 480,
      timeUnderWaterRatio: 1,
      timePositiveRatio: 0,
      adverseBeforeRecovery: null,
      timeToObservedPeakSeconds: 0,
      totalVariationR: 0,
      favorablePathEfficiency: null,
      netPathEfficiency: null,
      materialDirectionChanges: 0,
      oscillationRate: null,
      stagnationRatio: 1
    }
  });
  const productiveSlow = row(4, {
    symbol: 'XAUUSD',
    session: 'asia',
    durationSeconds: 30 * 60,
    maxFavorableR: 1.6,
    maxAdverseR: -1.2,
    realizedR: 1,
    path: {
      timeTo05RSeconds: 180,
      timeTo1RSeconds: 480,
      timeUnderWaterSeconds: 180,
      timeUnderWaterRatio: .1,
      timePositiveRatio: .9
    }
  });
  const snapshot = buildTradePathQualityShadow(
    [clean, grind, flatLoss, productiveSlow],
    { generatedAt: '2026-09-30T00:00:00.000Z' }
  );

  assert.equal(snapshot.contractVersion, 'trade-path-quality-shadow-v1');
  assert.equal(snapshot.authority.researchOnly, true);
  assert.equal(snapshot.authority.executionAllowed, false);
  assert.equal(snapshot.authority.orderAuthority, false);
  assert.equal(snapshot.authority.riskAuthority, false);
  assert.equal(snapshot.authority.directionAuthority, false);
  assert.equal(snapshot.authority.exitAuthority, false);
  assert.equal(snapshot.summary.acceptedRows, 4);
  assert.equal(snapshot.summary.highestFavorableR, 1.6);
  assert.equal(snapshot.summary.worstAdverseR, -1.2);
  assert.equal(snapshot.summary.largestAdverseExcursionR, 1.2);
  assert.equal(snapshot.summary.directionOpportunities, 3);
  assert.equal(snapshot.summary.directionFailures, 1);
  assert.equal(snapshot.summary.adverseEntryPaths, 1);
  assert.equal(snapshot.summary.directionallyValidGrinds, 1);
  assert.deepEqual(snapshot.scopes.map((scope) => scope.scopeKey), [
    'EURUSD:london', 'XAUUSD:asia'
  ]);
  const eurusd = snapshot.scopes[0]!;
  assert.equal(eurusd.labels.directionQuality.direction_opportunity, 2);
  assert.equal(eurusd.labels.directionQuality.direction_failure, 1);
  assert.equal(eurusd.labels.entryTiming.adverse_before_recovery, 1);
  assert.equal(eurusd.labels.holdingFriction.directionally_valid_grind, 1);
  assert.equal(
    eurusd.labels.holdingFriction.not_applicable_direction_unresolved,
    1
  );
  assert.equal(snapshot.causalContract.aggregateExtremaNeverUsedToInferEventOrder, true);
  assert.equal(snapshot.labelContract.exitQualityExcluded, true);
  assert.doesNotMatch(JSON.stringify(snapshot), /"features"\s*:/);
});

test('missing, legacy, sparse or incomplete path telemetry fails closed', () => {
  const missing = row(10);
  delete missing.pathTelemetry;
  const legacy = row(11);
  (legacy.pathTelemetry as Record<string, unknown>).schemaVersion = 'trade-path-telemetry-v1';
  const sparse = row(12);
  (sparse.pathTelemetry as Record<string, unknown>).pathQualityStatus = 'sparse';
  const incomplete = row(13);
  delete (incomplete.pathTelemetry as Record<string, unknown>).oscillationRate;
  const result = buildTradePathQualityShadow(
    [missing, legacy, sparse, incomplete],
    { generatedAt: '2026-09-30T00:00:00.000Z' }
  );
  assert.equal(result.summary.acceptedRows, 0);
  assert.equal(result.summary.excludedRows, 4);
  assert.equal(
    result.exclusionReasonCounts.PATH_TELEMETRY_V2_UNAVAILABLE_OR_SPARSE,
    4
  );
  assert.deepEqual(result.scopes, []);
});

test('nullable efficiency and oscillation remain missing evidence, never fabricated zeroes', () => {
  const flat = row(20, {
    maxFavorableR: .1,
    maxAdverseR: -1,
    realizedR: -1,
    path: {
      timeToFirstPositiveSeconds: null,
      timeTo025RSeconds: null,
      timeTo05RSeconds: null,
      timeTo1RSeconds: null,
      timeUnderWaterSeconds: 480,
      timeUnderWaterRatio: 1,
      timePositiveRatio: 0,
      adverseBeforeRecovery: null,
      totalVariationR: 0,
      favorablePathEfficiency: null,
      netPathEfficiency: null,
      materialDirectionChanges: 0,
      oscillationRate: null,
      stagnationRatio: 1
    }
  });
  const oneMove = row(21, {
    path: {
      materialDirectionChanges: 0,
      oscillationRate: null,
      favorablePathEfficiency: null,
      netPathEfficiency: .9
    }
  });
  const result = buildTradePathQualityShadow(
    [flat, oneMove],
    { generatedAt: '2026-09-30T00:00:00.000Z' }
  );
  assert.equal(result.summary.acceptedRows, 2);
  assert.equal(result.summary.directionFailures, 1);
  assert.equal(result.scopes[0]?.labels.holdingFriction.directionally_valid_grind, 0);
  assert.equal(result.scopes[0]?.pathMetricCoverage.usableCorePaths, 2);
  assert.equal(result.scopes[0]?.pathMetricCoverage.favorablePathEfficiency, 0);
  assert.equal(result.scopes[0]?.pathMetricCoverage.oscillationRate, 0);
  assert.equal(result.scopes[0]?.pathMetricCoverage.nullMetricsNeverImputed, true);
});

test('causal clocks, mature labels, outcome consistency and leaky feature names fail closed', () => {
  const futureLabel = row(30);
  futureLabel.labelAvailableAt = '2027-01-01T00:00:00.000Z';
  const openBeforeDecision = row(31);
  openBeforeDecision.openedAt = '2026-08-01T00:00:00.000Z';
  const outcomeMismatch = row(32);
  (outcomeMismatch.outcomeContract as Record<string, unknown>).maxFavorableR = 9;
  const leaky = row(33);
  const leakyNames = [...(leaky.featureNames as string[])];
  leakyNames[0] = 'trade.realized_r';
  leaky.featureNames = leakyNames;
  leaky.featureVectorHash = createHash('sha256')
    .update(JSON.stringify([leakyNames, leaky.features]))
    .digest('hex');
  const result = buildTradePathQualityShadow(
    [futureLabel, openBeforeDecision, outcomeMismatch, leaky],
    { generatedAt: '2026-09-30T00:00:00.000Z' }
  );
  assert.equal(result.summary.acceptedRows, 0);
  assert.equal(result.exclusionReasonCounts.CAUSAL_ENTRY_OR_LABEL_CLOCK_INVALID, 2);
  assert.equal(result.exclusionReasonCounts.IMMUTABLE_TRADE_EXTREMA_OR_OUTCOME_INVALID, 1);
  assert.equal(result.exclusionReasonCounts.ENTRY_FEATURE_CONTRACT_INVALID_OR_LEAKY, 1);
});

test('aggregate MFE/MAE never fabricates adverse-before-recovery ordering', () => {
  const unknownOrder = row(40, {
    maxFavorableR: 1.2,
    maxAdverseR: -.9,
    path: {
      adverseBeforeRecovery: null,
      timeUnderWaterRatio: .6,
      timePositiveRatio: .4,
      favorablePathEfficiency: .2
    }
  });
  const result = buildTradePathQualityShadow(
    [unknownOrder],
    { generatedAt: '2026-09-30T00:00:00.000Z' }
  );
  assert.equal(result.summary.acceptedRows, 1);
  assert.equal(result.summary.adverseEntryPaths, 0);
  assert.equal(result.scopes[0]?.labels.entryTiming.mixed_entry_path, 1);
});

test('feature associations use selection days and keep locked holdout unevaluated', () => {
  const values = Array.from({ length: 30 }, (_, index) => {
    const grind = index % 2 === 0;
    return row(100 + index, {
      day: index + 1,
      durationSeconds: grind ? 30 * 60 : 10 * 60,
      maxFavorableR: 1,
      maxAdverseR: -.2,
      realizedR: .6,
      featureZero: grind ? 1 : -1,
      path: grind
        ? {
            timeTo05RSeconds: 15 * 60,
            timeUnderWaterSeconds: 1_080,
            timeUnderWaterRatio: .6,
            timePositiveRatio: .4,
            oscillationRate: .6,
            stagnationRatio: .5,
            netPathEfficiency: .2
          }
        : {}
    });
  });
  const result = buildTradePathQualityShadow(values, {
    generatedAt: '2026-10-01T00:00:00.000Z'
  });
  const scope = result.scopes[0]!;
  assert.equal(scope.temporalSplit.discovery.independentDays, 18);
  assert.equal(scope.temporalSplit.validation.independentDays, 6);
  assert.equal(scope.temporalSplit.lockedHoldout.independentDays, 6);
  assert.equal(scope.temporalSplit.lockedHoldoutUsedForFeatureSelection, false);
  assert.equal(scope.temporalSplit.lockedHoldoutEvaluated, false);
  assert.equal(scope.classifierResearch.holdingFriction.selectionSamples, 24);
  assert.equal(scope.classifierResearch.holdingFriction.associations[0]?.feature, 'feature_0');
  assert.equal(scope.classifierResearch.holdingFriction.modelFitted, false);
  assert.equal(scope.classifierResearch.holdingFriction.executionAuthority, false);
});

test('snapshot persistence is atomic and retains research-only authority', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'trade-path-quality-'));
  const target = path.join(directory, 'snapshot.json');
  try {
    const snapshot = buildTradePathQualityShadow([row(200)], {
      generatedAt: '2026-09-30T00:00:00.000Z'
    });
    assert.equal(await persistTradePathQualityShadow(snapshot, target), target);
    const persisted = JSON.parse(await readFile(target, 'utf8')) as Record<string, any>;
    assert.equal(persisted.contractVersion, 'trade-path-quality-shadow-v1');
    assert.equal(persisted.authority.executionAllowed, false);
    assert.equal(persisted.authority.orderAuthority, false);
    assert.equal(tradePathQualityShadowPath(target), target);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
