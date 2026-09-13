import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  applyTradePathClassifierPrequentialEvidence,
  buildTradePathClassifierShadow,
  inferTradePathClassifierShadow,
  loadTradePathClassifierPredictionLedger,
  persistTradePathClassifierShadow,
  recordTradePathClassifierDecisionShadow,
  runTradePathClassifierShadowSuite,
  scheduleTradePathClassifierDecisionShadow,
  tradePathClassifierShadowPath,
  type TradePathClassifierHeadName,
  type TradePathClassifierPrequentialEvidence
} from '../src/trade-path-classifier-shadow';
import { buildTradePathQualityTrainingDataset } from '../src/trade-path-quality-shadow';

const sourceHash = 'b'.repeat(64);
const names = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
names[238] = 'session_asia';
names[239] = 'session_london';
names[240] = 'session_new_york';
names[241] = 'session_overlap';

type Kind = 'clean' | 'grind' | 'failure';

function experience(
  index: number,
  dayOffset: number,
  kind: Kind,
  options: {
    invertSignals?: boolean;
    symbol?: string;
    direction?: 'buy' | 'sell';
  } = {}
): Record<string, unknown> {
  const symbol = options.symbol ?? 'XAUUSD';
  const direction = options.direction ?? 'buy';
  const decision = new Date(Date.UTC(2026, 0, 1 + dayOffset, 8, index % 30));
  const opened = new Date(decision.getTime() + 30_000);
  const durationSeconds = kind === 'grind' ? 30 * 60 : 10 * 60;
  const closed = new Date(opened.getTime() + durationSeconds * 1_000);
  const directionOpportunity = kind !== 'failure';
  const signal = options.invertSignals ? -1 : 1;
  const features = Array.from({ length: 242 }, () => 0);
  features[0] = signal * (directionOpportunity ? 2 : -2);
  features[1] = signal * (kind === 'grind' ? 2 : kind === 'clean' ? -2 : 0);
  features[2] = signal * (kind === 'grind' ? 3 : kind === 'clean' ? -3 : 0);
  features[239] = 1;
  const maxFavorableR = kind === 'failure' ? .1 : kind === 'grind' ? .9 : 1.3;
  const maxAdverseR = kind === 'failure' ? -1 : kind === 'grind' ? -.7 : -.2;
  const realizedR = kind === 'failure' ? -1 : kind === 'grind' ? .3 : .8;
  const pathTelemetry: Record<string, unknown> = {
    schemaVersion: 'trade-path-telemetry-v2',
    provenance: 'persisted_exit_learning_observations',
    observationCount: 12,
    durationSeconds,
    timeToFirstPositiveSeconds: kind === 'failure' ? null : 60,
    timeTo025RSeconds: kind === 'failure' ? null : 120,
    timeTo05RSeconds: kind === 'failure' ? null : kind === 'grind' ? 15 * 60 : 180,
    timeTo1RSeconds: kind === 'clean' ? 360 : null,
    timeUnderWaterSeconds: kind === 'failure'
      ? durationSeconds : kind === 'grind' ? durationSeconds * .7 : durationSeconds * .2,
    adverseBeforeRecovery: kind === 'failure' ? null : kind === 'grind',
    pathCoverageRatio: .9,
    timeUnderWaterRatio: kind === 'failure' ? 1 : kind === 'grind' ? .7 : .2,
    timePositiveRatio: kind === 'failure' ? 0 : kind === 'grind' ? .3 : .8,
    timeToObservedPeakSeconds: kind === 'failure' ? 0 : Math.min(420, durationSeconds),
    totalVariationR: kind === 'failure' ? 0 : 2,
    favorablePathEfficiency: kind === 'failure' ? null : kind === 'grind' ? .3 : .8,
    netPathEfficiency: kind === 'failure' ? null : kind === 'grind' ? .2 : .7,
    materialDirectionChanges: kind === 'grind' ? 8 : kind === 'clean' ? 2 : 0,
    oscillationRate: kind === 'failure' ? null : kind === 'grind' ? .7 : .2,
    stagnationRatio: kind === 'failure' ? 1 : kind === 'grind' ? .6 : .1,
    medianObservationCadenceSeconds: 60,
    observationGapsOver90Seconds: 0,
    pathQualityStatus: 'usable'
  };
  return {
    experienceId: `experience-${symbol}-${direction}-${index}`,
    signalId: `signal-${symbol}-${direction}-${index}`,
    decisionKey: `decision-${symbol}-${direction}-${index}`,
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
    executedAction: direction === 'buy' ? 1 : -1,
    direction,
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
    pathTelemetry
  };
}

function trainingRows(options: {
  invertLocked?: boolean;
  invertSignals?: boolean;
  direction?: 'buy' | 'sell';
} = {}): Record<string, unknown>[] {
  return Array.from({ length: 50 }, (_, day) => ([
    experience(day * 3, day, 'clean', {
      direction: options.direction,
      invertSignals: options.invertSignals || (options.invertLocked && day >= 40)
    }),
    experience(day * 3 + 1, day, 'grind', {
      direction: options.direction,
      invertSignals: options.invertSignals || (options.invertLocked && day >= 40)
    }),
    experience(day * 3 + 2, day, 'failure', {
      direction: options.direction,
      invertSignals: options.invertSignals || (options.invertLocked && day >= 40)
    })
  ])).flat();
}

const artifactTime = '2026-03-01T00:00:00.000Z';

test('fits three distinct per-symbol/session research heads with strict temporal OOS gates', () => {
  const snapshot = buildTradePathClassifierShadow(trainingRows(), {
    generatedAt: artifactTime
  });
  assert.equal(snapshot.contractVersion, 'trade-path-classifier-shadow-v1');
  assert.equal(snapshot.authority.executionAllowed, false);
  assert.equal(snapshot.authority.orderAuthority, false);
  assert.equal(snapshot.authority.riskAuthority, false);
  assert.equal(snapshot.authority.directionAuthority, false);
  assert.equal(snapshot.authority.exitAuthority, false);
  assert.equal(snapshot.summary.matureValidatedExamples, 150);
  assert.equal(snapshot.summary.fittedHeads, 3);
  assert.equal(snapshot.summary.validationPassedHeads, 3);
  assert.equal(snapshot.summary.lockedPassedHeads, 3);
  assert.equal(snapshot.summary.prospectivePassedHeads, 0);
  assert.equal(snapshot.summary.promotionEligibleScopes, 0);
  const scope = snapshot.scopes[0]!;
  assert.equal(scope.scopeKey, 'XAUUSD:london:buy');
  assert.equal(scope.direction, 'buy');
  for (const head of Object.values(scope.heads)) {
    assert.equal(head.status, 'fitted_research_shadow');
    assert.equal(head.split.discovery.independentDays, 30);
    assert.equal(head.split.validation.independentDays, 10);
    assert.equal(head.split.lockedHoldout.independentDays, 10);
    assert.equal(head.split.dayOverlap, false);
    assert.equal(head.split.discoveryOnlyFeatureSelection, true);
    assert.equal(head.split.validationOnlyHyperparameterSelection, true);
    assert.equal(head.split.lockedHoldoutExcludedFromTrainingAndTuning, true);
    assert.equal(head.gates.validationOos.status, 'passed');
    assert.equal(head.gates.lockedOos.status, 'passed');
    assert.equal(head.gates.prospectivePrequential.status, 'not_evaluated');
    assert.equal(head.promotionEligible, false);
    assert.equal(head.executionAuthority, false);
    assert.ok(head.model?.selectedFeatures.length);
  }
  assert.equal(scope.promotion.lockedOosAllHeadsPassed, true);
  assert.equal(scope.promotion.prospectivePrequentialAllHeadsPassed, false);
  assert.equal(scope.promotion.eligible, false);
  assert.ok(scope.promotion.blockers.some((value) =>
    value.includes('PROSPECTIVE_PREQUENTIAL_EVIDENCE_REQUIRED')
  ));
  const serialized = JSON.stringify(snapshot);
  assert.doesNotMatch(serialized, /"experienceId"|"signalId"|"realizedR"|"pathTelemetry"/);
  assert.doesNotMatch(serialized, /"features"\s*:/);
});

test('ephemeral label export contains no identity, outcome, extrema, exit or path values', () => {
  const dataset = buildTradePathQualityTrainingDataset([experience(1, 0, 'grind')], {
    generatedAt: artifactTime
  });
  assert.equal(dataset.acceptedRows, 1);
  assert.deepEqual(Object.keys(dataset.examples[0]!).sort(), [
    'decisionDay', 'decisionTimestamp', 'direction', 'directionQuality', 'entryTiming',
    'featureNames', 'featureSetHash', 'featureVectorHash', 'features',
    'holdingFriction', 'labelAvailableAt', 'session', 'stateTimestamp', 'symbol'
  ]);
  const serialized = JSON.stringify(dataset.examples[0]);
  assert.doesNotMatch(
    serialized,
    /experienceId|signalId|maxFavorable|maxAdverse|realized|closedAt|pathTelemetry/
  );
  assert.equal(dataset.causalContract.persistenceAllowed, false);
  assert.equal(dataset.causalContract.aggregateExtremaNeverUsedToInferEventOrder, true);
});

test('locked feature changes alter only locked metrics, never fitted model fingerprints', () => {
  const normal = buildTradePathClassifierShadow(trainingRows(), {
    generatedAt: artifactTime
  });
  const invertedLocked = buildTradePathClassifierShadow(
    trainingRows({ invertLocked: true }),
    { generatedAt: artifactTime }
  );
  const normalHeads = normal.scopes[0]!.heads;
  const invertedHeads = invertedLocked.scopes[0]!.heads;
  for (const headName of Object.keys(normalHeads) as TradePathClassifierHeadName[]) {
    assert.equal(
      normalHeads[headName].model?.modelFingerprint,
      invertedHeads[headName].model?.modelFingerprint
    );
    assert.ok(
      (normalHeads[headName].evaluation.lockedHoldout?.rocAuc ?? 0)
        > (invertedHeads[headName].evaluation.lockedHoldout?.rocAuc ?? 1)
    );
  }
});

test('current-decision inference is deterministic, Shadow-only and fails closed on contract drift', () => {
  const snapshot = buildTradePathClassifierShadow(trainingRows(), {
    generatedAt: artifactTime
  });
  const current = experience(999, 70, 'grind');
  const input = {
    symbol: 'XAUUSD',
    direction: 'buy' as const,
    stateVersion: 'unified-market-v7' as const,
    featureCount: 242 as const,
    featureNames: current.featureNames as string[],
    features: current.features as number[],
    stateTimestamp: current.stateTimestamp as string,
    decisionTimestamp: current.decisionTimestamp as string
  };
  const first = inferTradePathClassifierShadow(snapshot, input, {
    generatedAt: '2026-04-01T00:00:00.000Z'
  });
  const second = inferTradePathClassifierShadow(snapshot, input, {
    generatedAt: '2026-04-01T00:00:00.000Z'
  });
  assert.equal(first.status, 'scored');
  assert.equal(first.recommendation, 'observe_only');
  assert.equal(first.authority.executionAllowed, false);
  assert.equal(first.authority.orderAuthority, false);
  assert.deepEqual(first.predictions, second.predictions);
  assert.ok(first.predictions.directional_grind?.probability);
  assert.equal(first.predictions.directional_grind?.lockedOosStatus, 'passed');

  const driftedNames = [...input.featureNames];
  driftedNames[0] = 'trade.realized_r';
  const drifted = inferTradePathClassifierShadow(snapshot, {
    ...input,
    featureNames: driftedNames
  }, { generatedAt: '2026-04-01T00:00:00.000Z' });
  assert.equal(drifted.status, 'blocked');
  assert.equal(drifted.blocker, 'CURRENT_ENTRY_FEATURE_CONTRACT_INVALID');
  assert.equal(drifted.recommendation, 'observe_only');
});

test('BUY and SELL are isolated scopes and can never borrow the opposite-side classifier', () => {
  const buyOnly = buildTradePathClassifierShadow(trainingRows(), {
    generatedAt: artifactTime
  });
  const current = experience(8_888, 70, 'grind');
  const baseInput = {
    symbol: 'XAUUSD',
    stateVersion: 'unified-market-v7' as const,
    featureCount: 242 as const,
    featureNames: current.featureNames as string[],
    features: current.features as number[],
    stateTimestamp: current.stateTimestamp as string,
    decisionTimestamp: current.decisionTimestamp as string
  };
  const wrongSide = inferTradePathClassifierShadow(buyOnly, {
    ...baseInput,
    direction: 'sell'
  }, { generatedAt: '2026-04-01T00:00:00.000Z' });
  assert.equal(wrongSide.status, 'blocked');
  assert.equal(
    wrongSide.blocker,
    'SYMBOL_SESSION_DIRECTION_SCOPE_UNAVAILABLE'
  );

  const bothSides = buildTradePathClassifierShadow([
    ...trainingRows(),
    ...trainingRows({ direction: 'sell', invertSignals: true })
  ], { generatedAt: artifactTime });
  assert.deepEqual(bothSides.scopes.map((scope) => scope.scopeKey), [
    'XAUUSD:london:buy', 'XAUUSD:london:sell'
  ]);
  const buy = inferTradePathClassifierShadow(bothSides, {
    ...baseInput,
    direction: 'buy'
  }, { generatedAt: '2026-04-01T00:00:00.000Z' });
  const sell = inferTradePathClassifierShadow(bothSides, {
    ...baseInput,
    direction: 'sell'
  }, { generatedAt: '2026-04-01T00:00:00.000Z' });
  assert.equal(buy.status, 'scored');
  assert.equal(sell.status, 'scored');
  assert.notEqual(
    buy.predictions.directional_grind?.modelFingerprint,
    sell.predictions.directional_grind?.modelFingerprint
  );
  assert.ok(
    (buy.predictions.directional_grind?.probability ?? 0)
      > (sell.predictions.directional_grind?.probability ?? 1)
  );
});

test('later prequential evidence can pass its gate but never grants promotion or execution authority', () => {
  const snapshot = buildTradePathClassifierShadow(trainingRows(), {
    generatedAt: artifactTime
  });
  const scope = snapshot.scopes[0]!;
  const evidence: TradePathClassifierPrequentialEvidence[] = [];
  for (const head of Object.values(scope.heads)) {
    const model = head.model!;
    for (let index = 0; index < 120; index += 1) {
      const actualPositive = index % 2 === 0;
      const decision = new Date(Date.UTC(2026, 2, 2 + Math.floor(index / 4), 8));
      const predicted = new Date(decision.getTime() + 1_000);
      const label = new Date(decision.getTime() + 60 * 60_000);
      evidence.push({
        contractVersion: 'trade-path-classifier-prequential-evidence-v1',
        predictionId: `${head.head}-${index}`,
        modelFingerprint: model.modelFingerprint,
        head: head.head,
        symbol: scope.symbol,
        session: scope.session,
        direction: scope.direction,
        decisionTimestamp: decision.toISOString(),
        predictedAt: predicted.toISOString(),
        labelAvailableAt: label.toISOString(),
        probability: actualPositive ? .9 : .1,
        threshold: model.threshold,
        actualPositive
      });
    }
  }
  const evaluated = applyTradePathClassifierPrequentialEvidence(snapshot, evidence, {
    evaluatedAt: '2026-05-01T00:00:00.000Z'
  });
  assert.equal(evaluated.summary.prospectivePassedHeads, 3);
  for (const head of Object.values(evaluated.scopes[0]!.heads)) {
    assert.equal(head.gates.prospectivePrequential.status, 'passed');
    assert.equal(head.gates.prospectivePrequential.evidence?.samples, 120);
    assert.equal(head.promotionEligible, false);
    assert.ok(head.promotionBlockers.includes(
      'MANUAL_REVIEW_AND_EXPLICIT_PROMOTION_PATH_REQUIRED'
    ));
  }
  assert.equal(evaluated.scopes[0]!.promotion.prospectivePrequentialAllHeadsPassed, true);
  assert.equal(evaluated.scopes[0]!.promotion.eligible, false);
  assert.equal(evaluated.summary.promotionEligibleScopes, 0);
  assert.equal(evaluated.authority.executionAllowed, false);
});

test('small samples stay explicitly blocked instead of fabricating a model', () => {
  const snapshot = buildTradePathClassifierShadow([
    experience(1, 0, 'clean'), experience(2, 1, 'grind'), experience(3, 2, 'failure')
  ], { generatedAt: artifactTime });
  assert.equal(snapshot.summary.fittedHeads, 0);
  for (const head of Object.values(snapshot.scopes[0]!.heads)) {
    assert.equal(head.model, null);
    assert.equal(head.status, 'blocked');
    assert.equal(head.gates.researchFit.status, 'failed');
    assert.ok(head.gates.researchFit.blockers.length);
    assert.equal(head.executionAuthority, false);
  }
});

test('frozen fitted lifecycle reuses fingerprints when one new mature row arrives', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'trade-path-frozen-'));
  const artifactPath = path.join(directory, 'artifact.json');
  const ledgerPath = path.join(directory, 'ledger.json');
  try {
    const first = await runTradePathClassifierShadowSuite(trainingRows(), {
      generatedAt: artifactTime,
      artifactPath,
      ledgerPath
    });
    const fingerprints = Object.values(first.artifact.scopes[0]!.heads).map((head) =>
      head.model?.modelFingerprint
    );
    const future = experience(9_002, 80, 'clean');
    const pendingRecord = await recordTradePathClassifierDecisionShadow({
      symbol: 'XAUUSD',
      direction: 'buy',
      stateVersion: 'unified-market-v7',
      featureCount: 242,
      featureNames: future.featureNames as string[],
      features: future.features as number[],
      stateTimestamp: future.stateTimestamp as string,
      decisionTimestamp: future.decisionTimestamp as string
    }, {
      generatedAt: new Date(
        Date.parse(future.decisionTimestamp as string) + 1_000
      ).toISOString(),
      artifactPath,
      ledgerPath
    });
    assert.equal(pendingRecord.status, 'recorded');
    const additional = experience(9_001, 70, 'grind');
    const second = await runTradePathClassifierShadowSuite(
      [...trainingRows(), additional],
      {
        generatedAt: '2026-04-01T00:00:00.000Z',
        artifactPath,
        ledgerPath
      }
    );
    assert.equal(second.artifactLifecycle, 'reused_frozen_candidate');
    assert.equal(
      second.artifact.lifecycle.candidateId,
      first.artifact.lifecycle.candidateId
    );
    assert.deepEqual(Object.values(second.artifact.scopes[0]!.heads).map((head) =>
      head.model?.modelFingerprint
    ), fingerprints);
    assert.equal(second.modelFingerprintsChanged, false);
    assert.equal(second.artifact.summary.matureValidatedExamples, 150);
    const stableLedger = await loadTradePathClassifierPredictionLedger(ledgerPath);
    assert.equal(stableLedger?.entries.length, 1);
    assert.equal(stableLedger?.entries[0]?.entryId, pendingRecord.entryId);
    assert.equal(stableLedger?.entries[0]?.maturity, 'pending');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('unissued zero-model artifact refreshes only as a new bounded candidate after gates are crossed', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'trade-path-refresh-'));
  const artifactPath = path.join(directory, 'artifact.json');
  const ledgerPath = path.join(directory, 'ledger.json');
  try {
    const blocked = await runTradePathClassifierShadowSuite([
      experience(1, 0, 'clean'), experience(2, 1, 'grind'), experience(3, 2, 'failure')
    ], { generatedAt: artifactTime, artifactPath, ledgerPath });
    assert.equal(blocked.artifact.stage, 'blocked_research_shadow');
    assert.equal(blocked.artifact.summary.fittedHeads, 0);
    const refreshed = await runTradePathClassifierShadowSuite(trainingRows(), {
      generatedAt: '2026-09-01T00:00:00.000Z',
      artifactPath,
      ledgerPath
    });
    assert.equal(
      refreshed.artifactLifecycle,
      'refreshed_unissued_blocked_candidate'
    );
    assert.equal(refreshed.artifact.stage, 'fitted_research_shadow');
    assert.equal(refreshed.artifact.summary.fittedHeads, 3);
    assert.notEqual(
      refreshed.artifact.lifecycle.candidateId,
      blocked.artifact.lifecycle.candidateId
    );
    assert.equal(refreshed.artifact.lifecycle.implicitRefitAllowed, false);
    assert.equal(
      refreshed.artifact.lifecycle.blockedNoModelRefreshPolicy,
      'bounded_new_version_when_unissued_and_fit_gate_crossed_v1'
    );
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('detached decision ledger joins only an exact later mature label without storing vectors', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'trade-path-ledger-'));
  const artifactPath = path.join(directory, 'artifact.json');
  const ledgerPath = path.join(directory, 'ledger.json');
  try {
    const initial = await runTradePathClassifierShadowSuite(trainingRows(), {
      generatedAt: artifactTime,
      artifactPath,
      ledgerPath
    });
    const current = experience(9_999, 70, 'grind');
    const decisionTimestamp = current.decisionTimestamp as string;
    const predictedAt = new Date(Date.parse(decisionTimestamp) + 1_000).toISOString();
    const recorded = await recordTradePathClassifierDecisionShadow({
      symbol: 'XAUUSD',
      direction: 'buy',
      decisionKey: 'exact-canary-decision',
      stateVersion: 'unified-market-v7',
      featureCount: 242,
      featureNames: current.featureNames as string[],
      features: current.features as number[],
      stateTimestamp: current.stateTimestamp as string,
      decisionTimestamp
    }, { generatedAt: predictedAt, artifactPath, ledgerPath });
    assert.equal(recorded.status, 'recorded');
    const pending = await loadTradePathClassifierPredictionLedger(ledgerPath);
    assert.equal(pending?.entries.length, 1);
    assert.equal(pending?.entries[0]?.maturity, 'pending');
    assert.doesNotMatch(JSON.stringify(pending), /"features"\s*:/);
    assert.doesNotMatch(JSON.stringify(pending), /maxFavorable|maxAdverse|realizedR/);

    const evaluatedAt = new Date(
      Date.parse(current.labelAvailableAt as string) + 1_000
    ).toISOString();
    const oppositeSideOnly = experience(9_999, 70, 'grind', {
      direction: 'sell'
    });
    const notJoined = await runTradePathClassifierShadowSuite(
      [...trainingRows(), oppositeSideOnly],
      { generatedAt: evaluatedAt, artifactPath, ledgerPath }
    );
    assert.equal(notJoined.joinedPredictions, 0);
    assert.equal(notJoined.pendingPredictions, 1);
    const joined = await runTradePathClassifierShadowSuite(
      [...trainingRows(), current],
      { generatedAt: evaluatedAt, artifactPath, ledgerPath }
    );
    assert.equal(joined.artifactLifecycle, 'reused_frozen_candidate');
    assert.equal(joined.joinedPredictions, 1);
    assert.equal(joined.pendingPredictions, 0);
    assert.equal(joined.matureEvidenceRows, 3);
    assert.equal(
      joined.artifact.lifecycle.candidateId,
      initial.artifact.lifecycle.candidateId
    );
    const mature = await loadTradePathClassifierPredictionLedger(ledgerPath);
    assert.equal(mature?.entries[0]?.maturity, 'mature_joined');
    assert.deepEqual(mature?.entries[0]?.actual, {
      direction_opportunity: true,
      adverse_entry_timing: true,
      directional_grind: true
    });
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('live hook is microtask-detached and rejection or nonresponse cannot mutate cycle state', async () => {
  const current = experience(7_777, 70, 'grind');
  const input = {
    symbol: 'XAUUSD',
    direction: 'buy' as const,
    stateVersion: 'unified-market-v7' as const,
    featureCount: 242 as const,
    featureNames: current.featureNames as string[],
    features: current.features as number[],
    stateTimestamp: current.stateTimestamp as string,
    decisionTimestamp: current.decisionTimestamp as string
  };
  const cycle = { decision: 'buy', riskAllowed: true, orderIntent: 'demo' };
  const before = { ...cycle };
  let invoked = 0;
  assert.equal(scheduleTradePathClassifierDecisionShadow(input, async () => {
    invoked += 1;
    return await new Promise<never>(() => undefined);
  }), undefined);
  assert.equal(invoked, 0);
  assert.deepEqual(cycle, before);
  await Promise.resolve();
  assert.equal(invoked, 1);
  assert.deepEqual(cycle, before);
  scheduleTradePathClassifierDecisionShadow(input, async () => {
    throw new Error('LEDGER_FAILURE');
  });
  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(cycle, before);
  const source = await readFile(
    path.resolve(__dirname, '../src/unified-market-inference.ts'), 'utf8'
  );
  assert.match(source, /if \(learningCanaryMode\)[\s\S]*scheduleTradePathClassifierDecisionShadow\(\{/);
  assert.doesNotMatch(source, /await\s+scheduleTradePathClassifierDecisionShadow/);
});

test('artifact persistence is atomic, bounded and retains no-authority contract', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'trade-path-classifier-'));
  const target = path.join(directory, 'artifact.json');
  try {
    const snapshot = buildTradePathClassifierShadow(trainingRows(), {
      generatedAt: artifactTime
    });
    assert.equal(await persistTradePathClassifierShadow(snapshot, target), target);
    const persisted = JSON.parse(await readFile(target, 'utf8')) as Record<string, any>;
    assert.equal(persisted.contractVersion, 'trade-path-classifier-shadow-v1');
    assert.equal(persisted.authority.executionAllowed, false);
    assert.equal(persisted.authority.automaticPromotionAllowed, false);
    assert.ok(Buffer.byteLength(JSON.stringify(persisted), 'utf8') < 500_000);
    assert.equal(tradePathClassifierShadowPath(target), target);
    (snapshot as unknown as Record<string, unknown>).padding = 'x'.repeat(
      4 * 1024 * 1024
    );
    await assert.rejects(
      persistTradePathClassifierShadow(snapshot, target),
      /ARTIFACT_BYTE_CAP_EXCEEDED/
    );
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
