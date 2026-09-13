import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import {
  buildEntryQualityShadowChallenger,
  ENTRY_QUALITY_SHADOW_POLICY,
  extractVisionSharpTelemetry,
  isEmptyLegacyEntryQualitySnapshot
} from '../src/entry-quality-shadow-challenger';

const sourceHash = 'b'.repeat(64);
const featureNames = Array.from({ length: 242 }, (_, index) => `feature_${index}`);
featureNames[0] = 'session_asia';
featureNames[1] = 'session_london';
featureNames[2] = 'session_new_york';
featureNames[3] = 'session_overlap';

test('only an evidence-free v1 split snapshot can bootstrap into the current manifest', () => {
  const empty = {
    schemaVersion: 'entry-quality-shadow-challenger-v1',
    acceptedDecisions: 0,
    qualifiedScopes: 0,
    scopes: [],
    researchRanking: [],
    splitManifest: {
      contractVersion: 'entry-quality-longitudinal-split-manifest-v1',
      scopes: []
    }
  };
  assert.equal(isEmptyLegacyEntryQualitySnapshot(empty), true);
  assert.equal(isEmptyLegacyEntryQualitySnapshot({ ...empty, acceptedDecisions: 1 }), false);
  assert.equal(isEmptyLegacyEntryQualitySnapshot({
    ...empty,
    splitManifest: { ...empty.splitManifest, scopes: [{ scopeKey: 'XAUUSD|asia' }] }
  }), false);
});

function experience(
  index: number,
  options: {
    symbol?: string;
    session?: 'asia' | 'london';
    dayCount?: number;
    dayOverride?: number;
    minuteOverride?: number;
  } = {}
): Record<string, unknown> {
  const symbol = options.symbol ?? 'XAUUSD';
  const dayCount = options.dayCount ?? 20;
  const day = options.dayOverride ?? index % dayCount;
  const minute = options.minuteOverride ?? Math.floor(index / dayCount);
  const decisionTimestamp = new Date(Date.UTC(2026, 6, 1 + day, 8, minute)).toISOString();
  const features = Array.from({ length: 242 }, () => 0);
  features[options.session === 'asia' ? 0 : 1] = 1;
  const featureVectorHash = createHash('sha256')
    .update(JSON.stringify([featureNames, features]))
    .digest('hex');
  return {
    experienceId: `experience-${symbol}-${index}`,
    signalId: `signal-${symbol}-${index}`,
    decisionKey: `unified:${symbol}:${decisionTimestamp}:${index}`,
    symbol,
    trainingSymbol: symbol,
    coordinatorBundleId: `bundle-${symbol}`,
    sourceModelVersionsHash: sourceHash,
    featureVectorHash,
    stateVersion: 'unified-market-v7',
    featureCount: 242,
    trainingScopeContract: 'single-symbol-supervised-v1',
    featureNames,
    features,
    direction: index % 2 ? 'sell' : 'buy',
    executedAction: index % 2 ? -1 : 1,
    decisionTimestamp,
    stateTimestamp: decisionTimestamp,
    closedAt: new Date(Date.parse(decisionTimestamp) + 60 * 60_000).toISOString()
  };
}

function variant(
  id: string,
  net: number | null,
  openedAt: string,
  triggerOffsetMinutes = 0,
  includeFillSpecificCost = true,
  symbol = 'XAUUSD'
): Record<string, unknown> {
  const evaluated = net !== null;
  const triggerAt = evaluated
    ? new Date(Date.parse(openedAt) + triggerOffsetMinutes * 60_000).toISOString()
    : null;
  const originalFillArm = id === 'immediate' || id === 'market_now';
  const fillAt = evaluated
    ? originalFillArm ? triggerAt : new Date(Date.parse(triggerAt!) + 60_000).toISOString()
    : null;
  return {
    id,
    triggered: evaluated,
    filled: evaluated,
    status: evaluated ? 'evaluated' : 'no_trigger',
    outcome: evaluated ? net > 0 ? 'take_profit' : 'stop_loss' : 'no_trigger',
    triggerAt,
    fillAt,
    rMultipleGross: evaluated ? net + .05 : null,
    rMultipleNet: net,
    costR: .05,
    costStatus: 'known_bounded_entry_factor',
    barsEvaluated: evaluated ? 3 : 0,
    pathContract: 'fixed_original_risk_and_reward_distances_first_passage_v1'
    ,...(evaluated && originalFillArm ? {
      controlPathEvidence: {
        contractVersion: 'entry-replay-hybrid-control-path-v1',
        status: 'exact_materialized',
        pointInTimeSafe: true,
        materializedAtDecision: false,
        materializedByEvaluationHorizon: true,
        promotionEligible: true,
        onlinePrequential: true,
        eventTimeCausal: true,
        evidenceMode: 'materialized_by_control_horizon',
        usedAsDecisionTimeFeature: false,
        openedAt,
        horizonAt: new Date(Date.parse(openedAt) + 30 * 60_000).toISOString(),
        horizonDurationMs: 30 * 60_000,
        symbol,
        brokerSymbol: symbol,
        coverageComplete: true,
        pathStartsStrictlyAtOriginalFill: true,
        preFillTicksUsed: false,
        closedBarAmbiguityPolicy: 'fail_closed_non_rankable',
        ambiguousBarsFailedClosed: 0,
        terminalPriceSource: 'terminal_partial_exact_broker_tick',
        lastAvailableAt: new Date(Date.parse(openedAt) + 29 * 60_000).toISOString(),
        lastProcessingAt: new Date(Date.parse(openedAt) + 29 * 60_000).toISOString(),
        sourceChecksum: 'c'.repeat(64),
        researchOnly: true,
        executionAuthority: false
      }
    } : {})
    ,...(evaluated && !originalFillArm && includeFillSpecificCost ? {
      fillSpecificCost: {
        contractVersion: 'entry-replay-fill-specific-cost-v1',
        costModelVersion: 'quote-spread-plus-max-quarter-spread-or-three-percent-risk-v1',
        status: 'priced',
        observedAt: fillAt,
        quoteEventAt: fillAt,
        quoteAvailableAt: fillAt,
        quoteProcessingAt: fillAt,
        symbol,
        brokerSymbol: symbol,
        spreadPrice: .02,
        unchangedOriginalRiskDistancePrice: 1,
        slippageEstimatePrice: .03,
        estimatedFrictionPrice: .05,
        transactionCostR: .05,
        pointInTimeSafe: true,
        materializedAtDecision: true,
        promotionEligible: true,
        onlinePrequential: true,
        eventTimeCausal: true,
        evidenceMode: 'materialized_at_synthetic_fill',
        usedAsDecisionTimeFeature: false,
        originalEntryCostReused: false
        ,sourceChecksum: 'd'.repeat(64),
        researchOnly: true,
        executionAuthority: false
      }
    } : {})
  };
}

function replay(
  row: Record<string, unknown>,
  options: {
    control?: number;
    wait?: number | null;
    pullback?: number | null;
    pullbackOffset?: number;
    costR?: number;
    fillSpecificCost?: boolean;
    extraVariants?: Record<string, unknown>[];
  } = {}
): Record<string, unknown> {
  const openedAt = String(row.decisionTimestamp);
  const control = options.control ?? .6;
  const transactionCostR = options.costR ?? .1;
  return {
    contractVersion: 'canary-entry-timing-replay-v1',
    experienceId: row.experienceId,
    signalId: row.signalId,
    symbol: row.symbol,
    trainingSymbol: row.symbol,
    direction: row.direction,
    decisionTimestamp: row.decisionTimestamp,
    stateTimestamp: row.stateTimestamp,
    openedAt,
    maturity: 'mature',
    exclusionReasons: [],
    costStatus: 'known_bounded_entry_factor',
    transactionCostR,
    riskDistance: 1,
    researchOnly: true,
    executionAuthority: false,
    promotionEligible: false,
    tickReplayEvidence: {
      contractVersion: 'bounded-indexed-replay-tick-ranges-v1',
      symbol: row.symbol,
      brokerSymbol: row.symbol,
      requiredIntervals: 4,
      suppliedTicks: 40,
      queryBlockers: [],
      scopeBlockers: [],
      retrospectiveSourceEventsAreDecisionFeatures: false,
      researchOnly: true,
      executionAuthority: false
    },
    marketStructureGeometryV2: {
      contractVersion: 'market-structure-geometry-v2',
      symbol: row.symbol,
      trainingSymbol: row.symbol,
      direction: row.direction,
      decisionAt: openedAt,
      snapshotStatus: 'evaluated',
      observationBoundary: {
        lastAvailableAt: openedAt,
        featureCandlesAfterDecision: 0
      },
      diagnostics: { spreadPrice: .1 },
      currentExecutableGeometry: {
        entryPrice: 100,
        stopLoss: row.direction === 'buy' ? 99 : 101,
        takeProfit: row.direction === 'buy' ? 102 : 98,
        preservedUnchanged: true
      },
      researchOnly: true,
      executionAuthority: false,
      automaticOrderMutation: false,
      transactionCostR
    },
    variants: [
      variant('immediate', control, openedAt, 0, true, String(row.symbol)),
      variant(
        'wait_one_closed_bar',
        options.wait ?? null,
        openedAt,
        1,
        options.fillSpecificCost ?? true,
        String(row.symbol)
      ),
      variant('directional_confirmation_then_next_open', null, openedAt, 0, true, String(row.symbol)),
      variant(
        'adverse_sweep_reclaim_then_next_open',
        options.pullback ?? null,
        openedAt,
        options.pullbackOffset ?? 1,
        options.fillSpecificCost ?? true,
        String(row.symbol)
      ),
      ...(options.extraVariants ?? [])
    ]
  };
}

function exactEvidence(
  row: Record<string, unknown>,
  kind: 'stageA' | 'vision',
  availableOffset = 0
): Record<string, unknown> {
  const decisionTimestamp = String(row.decisionTimestamp);
  const core = {
    contractVersion: kind === 'stageA'
      ? 'impulse-precursor-decision-evidence-v1'
      : 'candlestick-vision-decision-evidence-v1',
    decisionKey: row.decisionKey,
    symbol: row.symbol,
    direction: row.direction,
    decisionTimestamp,
    stateTimestamp: row.stateTimestamp,
    availableAt: new Date(Date.parse(decisionTimestamp) + availableOffset).toISOString(),
    stateVersion: 'unified-market-v7',
    featureVectorHash: row.featureVectorHash,
    sourceRole: kind === 'stageA'
      ? 'stage_a_prequential_shadow'
      : 'candlestick_vision_prequential_shadow',
    modelVersion: `${kind}-v1`,
    modelChecksum: 'e'.repeat(64),
    sourceEvidenceChecksum: 'f'.repeat(64),
    pointInTimeSafe: true,
    researchOnly: true,
    executionAuthority: false,
    ...(kind === 'stageA'
      ? { impulseProbability: .72 }
      : { sharpProbability: .61, trapProbability: .17 })
  };
  return {
    ...core,
    evidenceChecksum: createHash('sha256').update(JSON.stringify(core)).digest('hex')
  };
}

test('locked gates emit no research ranking below 300 paired trades', () => {
  const experiences = Array.from({ length: 299 }, (_, index) => experience(index));
  const replays = experiences.map((row, index) => replay(row, {
    control: index % 15 < 10 ? .6 : -.4,
    wait: index % 15 < 10 ? .8 : -.2
  }));
  const snapshot = buildEntryQualityShadowChallenger(experiences, replays, {
    generatedAt: '2026-08-21T00:00:00.000Z',
    replayFeedAvailable: true
  });
  assert.equal(snapshot.researchRanking.length, 0);
  assert.equal(snapshot.qualifiedScopes, 0);
  assert.equal(snapshot.scopes[0]?.arms.wait_one_closed_M1.lockedGate.passed, false);
  assert.ok(snapshot.scopes[0]?.arms.wait_one_closed_M1.lockedGate.blockers.includes(
    'LONGITUDINAL_SPLIT_MANIFEST_NOT_FROZEN'
  ));
  assert.deepEqual(snapshot.lockedPolicy, ENTRY_QUALITY_SHADOW_POLICY);
});

test('qualifies only statistically positive per-symbol/session paired arms at all locked thresholds', () => {
  const experiences = Array.from({ length: 300 }, (_, index) => experience(index, {
    dayCount: 20
  }));
  const replays = experiences.map((row, index) => replay(row, {
    control: Math.floor(index / 20) < 10 ? .6 : -.4,
    wait: Math.floor(index / 20) < 10 ? .8 : -.2
  }));
  const stageA = experiences.map((row) => exactEvidence(row, 'stageA'));
  const vision = experiences.map((row) => exactEvidence(row, 'vision'));
  const snapshot = buildEntryQualityShadowChallenger(experiences, replays, {
    generatedAt: '2026-08-21T00:00:00.000Z',
    replayFeedAvailable: true,
    stageAExactEvidence: stageA,
    stageAFeedAvailable: true,
    visionExactEvidence: vision,
    visionExactFeedAvailable: true
  });
  const scope = snapshot.scopes[0]!;
  assert.equal(scope.scopeKey, 'XAUUSD|london');
  assert.equal(scope.decisions, 300);
  assert.equal(scope.independentDays, 20);
  assert.equal(scope.directionCounts.buy, 150);
  assert.equal(scope.directionCounts.sell, 150);
  assert.equal(scope.temporalSplit.discovery.independentDays, 12);
  assert.equal(scope.temporalSplit.validation.independentDays, 4);
  assert.equal(scope.temporalSplit.lockedHoldout.independentDays, 4);
  assert.equal(scope.temporalSplit.lockedHoldout.decisions, 60);
  assert.equal(scope.temporalSplit.lockedHoldoutUsedForSelection, false);
  assert.equal(scope.selection.selectedArmId, 'wait_one_closed_M1');
  assert.equal(scope.directionImmutable, true);
  assert.equal(scope.exactEvidence.stageA.coverage, 1);
  assert.equal(scope.exactEvidence.vision.coverage, 1);
  assert.equal(scope.arms.wait_one_closed_M1.lockedGate.passed, true);
  assert.ok(scope.arms.wait_one_closed_M1.pairedDeltaConfidenceInterval95!.lower > 0);
  assert.ok(scope.researchRanking.some((item) => item.armId === 'wait_one_closed_M1'));
  assert.equal(scope.costGeometry.gatePassed, true);
  assert.equal(scope.costGeometry.medianTransactionCostR, .1);
  assert.equal(scope.costGeometry.medianStopToSpreadRatio, 10);
  assert.equal(snapshot.authority.executionAllowed, false);
  assert.equal(snapshot.authority.directionAuthority, false);
  assert.equal(snapshot.invariant.highFrequencyExperienceLaneUnchanged, true);

  const nextDay = Array.from({ length: 15 }, (_, minute) => experience(300 + minute, {
    dayCount: 20,
    dayOverride: 20,
    minuteOverride: minute
  }));
  const nextReplays = nextDay.map((row, minute) => replay(row, {
    control: minute < 10 ? .6 : -.4,
    wait: minute < 10 ? .8 : -.2
  }));
  const next = buildEntryQualityShadowChallenger(
    [...experiences, ...nextDay],
    [...replays, ...nextReplays],
    {
      generatedAt: '2026-08-22T00:00:00.000Z',
      replayFeedAvailable: true,
      splitManifest: snapshot.splitManifest
    }
  );
  assert.equal(next.scopes[0]!.temporalSplit.boundaryHash, scope.temporalSplit.boundaryHash);
  assert.equal(next.scopes[0]!.temporalSplit.discovery.decisions, 180);
  assert.equal(next.scopes[0]!.temporalSplit.validation.decisions, 60);
  assert.equal(next.scopes[0]!.temporalSplit.lockedHoldout.decisions, 75);
  assert.equal(next.scopes[0]!.selection.selectedArmId, 'wait_one_closed_M1');
  assert.equal(next.splitManifest.manifestId, snapshot.splitManifest.manifestId);
});

test('keeps symbol/session scopes separate and rejects after-decision sidecars as lookahead', () => {
  const goldLondon = experience(0, { symbol: 'XAUUSD', session: 'london' });
  const goldAsia = experience(1, { symbol: 'XAUUSD', session: 'asia' });
  const euroLondon = experience(2, { symbol: 'EURUSD', session: 'london' });
  const experiences = [goldLondon, goldAsia, euroLondon];
  const snapshot = buildEntryQualityShadowChallenger(
    experiences,
    experiences.map((row) => replay(row)),
    {
      generatedAt: '2026-08-21T00:00:00.000Z',
      replayFeedAvailable: true,
      stageAExactEvidence: [exactEvidence(goldLondon, 'stageA', 1)],
      stageAFeedAvailable: true,
      visionExactEvidence: [],
      visionExactFeedAvailable: false
    }
  );
  assert.deepEqual(snapshot.scopes.map((scope) => scope.scopeKey), [
    'EURUSD|london', 'XAUUSD|asia', 'XAUUSD|london'
  ]);
  assert.equal(snapshot.sources.stageAExact.joined, 0);
  assert.equal(snapshot.exclusionReasonCounts.STAGEA_EXACT_CAUSAL_CONTRACT_INVALID, 1);
  assert.ok(snapshot.missingEvidence.includes('EXACT_DECISION_KEY_VISION_EVIDENCE_NOT_AVAILABLE'));
  assert.ok(snapshot.scopes.every((scope) => scope.researchRanking.length === 0));
});

test('a frozen boundary can select once after late exact costs, then selection is immutable', () => {
  const experiences = Array.from({ length: 300 }, (_, index) => experience(index, {
    dayCount: 20
  }));
  const replayFor = (fillSpecificCost: boolean) => experiences.map((row, index) => replay(row, {
    control: Math.floor(index / 20) < 10 ? .6 : -.4,
    wait: Math.floor(index / 20) < 10 ? .8 : -.2,
    fillSpecificCost
  }));
  const awaiting = buildEntryQualityShadowChallenger(experiences, replayFor(false), {
    generatedAt: '2026-08-21T00:00:00.000Z',
    replayFeedAvailable: true,
    entryReplayFetchLimit: 300
  });
  const awaitingScope = awaiting.scopes[0]!;
  assert.equal(awaitingScope.temporalSplit.manifestStatus, 'frozen');
  assert.equal(awaitingScope.selection.selectedArmId, null);
  assert.equal(awaitingScope.selection.status, 'awaiting_one_time_eligible_selection');
  assert.equal(awaiting.researchRanking.length, 0);

  const selected = buildEntryQualityShadowChallenger(experiences, replayFor(true), {
    generatedAt: '2026-08-22T00:00:00.000Z',
    replayFeedAvailable: true,
    entryReplayFetchLimit: 300,
    splitManifest: awaiting.splitManifest
  });
  assert.equal(
    selected.scopes[0]!.temporalSplit.boundaryHash,
    awaitingScope.temporalSplit.boundaryHash
  );
  assert.equal(selected.scopes[0]!.selection.selectedArmId, 'wait_one_closed_M1');
  assert.equal(selected.scopes[0]!.selection.status, 'immutable_selection_frozen');
  assert.notEqual(selected.splitManifest.manifestId, awaiting.splitManifest.manifestId);
  assert.ok(selected.researchRanking.some((item) => item.armId === 'wait_one_closed_M1'));

  const degraded = buildEntryQualityShadowChallenger(experiences, replayFor(false), {
    generatedAt: '2026-08-23T00:00:00.000Z',
    replayFeedAvailable: true,
    entryReplayFetchLimit: 300,
    splitManifest: selected.splitManifest
  });
  assert.equal(degraded.scopes[0]!.selection.selectedArmId, 'wait_one_closed_M1');
  assert.equal(degraded.splitManifest.manifestId, selected.splitManifest.manifestId);
  // Monotone durable evidence keeps an exact late cost; a later sparse feed
  // cannot downgrade it back to copied/unpriced telemetry.
  assert.equal(degraded.researchRanking.length, 1);
});

test('fails closed on canonical/legacy aliases and bounds legacy pullback to three closed M1 bars', () => {
  const row = experience(0);
  const conflict = replay(row, {
    extraVariants: [variant('market_now', .6, String(row.decisionTimestamp))]
  });
  const conflicted = buildEntryQualityShadowChallenger([row], [conflict], {
    replayFeedAvailable: true
  });
  assert.equal(conflicted.sources.entryReplay.accepted, 0);
  assert.equal(conflicted.exclusionReasonCounts.REPLAY_ALIAS_CONFLICT_market_now, 1);

  const lateRows = Array.from({ length: 3 }, (_, index) => experience(index, { dayCount: 3 }));
  const late = buildEntryQualityShadowChallenger(lateRows, lateRows.map((item) => replay(item, {
    pullback: .8,
    pullbackOffset: 4
  })), { replayFeedAvailable: true });
  const pullback = late.scopes[0]!.arms.pullback_structure_within_3;
  assert.equal(pullback.netEvaluated, 0);
  assert.equal(pullback.coverage, 0);
  assert.equal(pullback.evidenceSemantics.status, 'sweep_reclaim_proxy_within_3');
  assert.equal(pullback.evidenceSemantics.structuralPullbackClaimed, false);

  const expensiveReplays = lateRows.map((item) => replay(item, { costR: .5 }));
  const expensive = buildEntryQualityShadowChallenger(lateRows, expensiveReplays, {
    replayFeedAvailable: true
  });
  assert.equal(expensive.scopes[0]!.costGeometry.medianTransactionCostR, .5);
  assert.ok(expensive.scopes[0]!.costGeometry.blockers.includes(
    'MAXIMUM_MEDIAN_TRANSACTION_COST_R_EXCEEDED_OR_UNAVAILABLE'
  ));
});

test('seconds-based market fills and copied delayed costs stay explicitly non-rankable', () => {
  const rows = Array.from({ length: 3 }, (_, index) => experience(index, { dayCount: 3 }));
  const minuteAlignedWithoutSidecar = rows.map((row) => {
    const raw = replay(row);
    raw.variants = (raw.variants as Record<string, unknown>[]).map((item) => {
      if (item.id !== 'immediate') return item;
      const { controlPathEvidence: _removed, ...withoutSidecar } = item;
      return withoutSidecar;
    });
    return raw;
  });
  const minuteSnapshot = buildEntryQualityShadowChallenger(
    rows,
    minuteAlignedWithoutSidecar,
    { replayFeedAvailable: true }
  );
  assert.equal(minuteSnapshot.scopes[0]!.arms.market_now.netEvaluated, 1);
  const unpriced = rows.map((row) => {
    const raw = replay(row, { wait: .8 });
    raw.variants = (raw.variants as Record<string, unknown>[]).map((item) => {
      if (item.id !== 'wait_one_closed_bar') return item;
      const { fillSpecificCost: _removed, ...withoutExactFillCost } = item;
      return withoutExactFillCost;
    });
    return raw;
  });
  const unpricedSnapshot = buildEntryQualityShadowChallenger(rows, unpriced, {
    replayFeedAvailable: true
  });
  const unpricedWait = unpricedSnapshot.scopes[0]!.arms.wait_one_closed_M1;
  assert.equal(unpricedWait.netEvaluated, 0);
  assert.equal(unpricedWait.pricingSemantics.researchUnpriced, 1);
  assert.ok(unpricedWait.lockedGate.blockers.includes(
    'FILL_SPECIFIC_DELAYED_ENTRY_COST_UNAVAILABLE_RESEARCH_UNPRICED'
  ));
  assert.equal(unpricedWait.pricingSemantics.copiedOriginalCostAcceptedForDelayedArm, false);

  for (const mutation of [
    { costModelVersion: 'arbitrary-cost-v0' },
    { estimatedFrictionPrice: .2 },
    { symbol: 'EURUSD' }
  ]) {
    const invalidCosts = rows.map((row) => {
      const raw = replay(row, { wait: .8 });
      raw.variants = (raw.variants as Record<string, unknown>[]).map((item) =>
        item.id === 'wait_one_closed_bar'
          ? { ...item, fillSpecificCost: {
              ...(item.fillSpecificCost as Record<string, unknown>),
              ...mutation
            } }
          : item);
      return raw;
    });
    const invalidSnapshot = buildEntryQualityShadowChallenger(rows, invalidCosts, {
      replayFeedAvailable: true
    });
    assert.equal(
      invalidSnapshot.scopes[0]!.arms.wait_one_closed_M1.netEvaluated,
      0
    );
  }
  const retrospectiveCosts = rows.map((row) => {
    const raw = replay(row, { wait: .8 });
    raw.variants = (raw.variants as Record<string, unknown>[]).map((item) => {
      if (item.id !== 'wait_one_closed_bar') return item;
      const fill = item.fillSpecificCost as Record<string, unknown>;
      return {
        ...item,
        costStatus: 'unavailable',
        rMultipleNet: null,
        fillSpecificCost: {
          ...fill,
          status: 'retrospective_diagnostic_only',
          pointInTimeSafe: false,
          materializedAtDecision: false,
          evidenceMode: 'retrospective_immutable_broker_event',
          promotionEligible: false,
          onlinePrequential: false,
          quoteProcessingAt: new Date(Date.parse(String(fill.observedAt)) + 60_000).toISOString()
        }
      };
    });
    return raw;
  });
  const retrospectiveSnapshot = buildEntryQualityShadowChallenger(
    rows,
    retrospectiveCosts,
    { replayFeedAvailable: true }
  );
  assert.equal(retrospectiveSnapshot.scopes[0]!.arms.wait_one_closed_M1.netEvaluated, 0);
  assert.equal(
    retrospectiveSnapshot.scopes[0]!.offlineDiagnosticAnalyses.wait_one_closed_M1.observations,
    1
  );
  assert.equal(
    retrospectiveSnapshot.scopes[0]!.offlineDiagnosticAnalyses.wait_one_closed_M1.usedInProspectiveGate,
    false
  );

  const secondsFill = rows.map((row) => {
    const raw = replay(row);
    const openedAt = new Date(Date.parse(String(row.decisionTimestamp)) + 30_000).toISOString();
    raw.openedAt = openedAt;
    raw.variants = (raw.variants as Record<string, unknown>[]).map((item) =>
      item.id === 'immediate' ? { ...item, triggerAt: openedAt, fillAt: openedAt } : item);
    const geometry = raw.marketStructureGeometryV2 as Record<string, unknown>;
    geometry.decisionAt = openedAt;
    geometry.observationBoundary = {
      lastAvailableAt: String(row.decisionTimestamp),
      featureCandlesAfterDecision: 0
    };
    return raw;
  });
  const secondsSnapshot = buildEntryQualityShadowChallenger(rows, secondsFill, {
    replayFeedAvailable: true
  });
  const market = secondsSnapshot.scopes[0]!.arms.market_now;
  assert.equal(market.netEvaluated, 0);
  assert.ok(market.lockedGate.blockers.includes(
    'MARKET_NOW_EXACT_ORIGINAL_ENTRY_PATH_UNAVAILABLE'
  ));

  const hybridExact = secondsFill.map((raw) => ({
    ...raw,
    variants: (raw.variants as Record<string, unknown>[]).map((item) => {
      if (item.id !== 'immediate') return item;
      const openedAt = String(raw.openedAt);
      return {
        ...item,
        controlPathEvidence: {
          ...(item.controlPathEvidence as Record<string, unknown>),
          openedAt,
          horizonAt: new Date(Date.parse(openedAt) + 30 * 60_000).toISOString(),
          horizonDurationMs: 30 * 60_000,
          lastAvailableAt: new Date(Date.parse(openedAt) + 29 * 60_000).toISOString(),
          lastProcessingAt: new Date(Date.parse(openedAt) + 29 * 60_000).toISOString()
        }
      };
    })
  }));
  const hybridSnapshot = buildEntryQualityShadowChallenger(rows, hybridExact, {
    replayFeedAvailable: true
  });
  assert.equal(hybridSnapshot.scopes[0]!.arms.market_now.netEvaluated, 1);
});

test('Vision sharp/trap snapshot is accepted only as non-ranking association telemetry', () => {
  const checksum = 'c'.repeat(64);
  const telemetry = extractVisionSharpTelemetry({
    schemaVersion: 'specialist-shadow-snapshot-v1',
    stage: 'research_shadow',
    executionAllowed: false,
    outputs: [{
      algorithm: 'candlestick_vision',
      researchOnly: true,
      shadowOnly: true,
      executionAllowed: false,
      effectiveDecisionWeight: 0,
      symbol: 'XAUUSD',
      inputContract: { pointInTimeSafe: true },
      trainingEvidence: {
        sharpMoveContext: {
          contractVersion: 'candlestick-vision-sharp-context-v1',
          definitionVersion: 'causal-atr20-sharp-sequence-outcome-5m-v1',
          contextChecksum: checksum,
          rows: 100,
          periodStart: '2026-08-01T00:00:00.000Z',
          periodEnd: '2026-08-20T00:00:00.000Z',
          outcomes: { continuation: 40, reversal: 30, trap: 20, stalled: 10 },
          researchAssociations: {
            contractVersion: 'candlestick-sharp-context-association-v1',
            observationalOnly: true,
            causalEffectClaimed: false,
            executionAuthority: false,
            distinctDays: 10
          }
        }
      }
    }]
  });
  assert.equal(telemetry.length, 1);
  assert.equal(telemetry[0]?.trapRate, .2);
  assert.equal(telemetry[0]?.usedInRanking, false);
  assert.equal(telemetry[0]?.status, 'association_only_not_decision_paired');
});

test('durable manifest survives replay-window age-out and bounds locked evidence deterministically', () => {
  const initial = Array.from({ length: 300 }, (_, index) => experience(index, { dayCount: 20 }));
  const initialReplays = initial.map((row, index) => replay(row, {
    control: index % 3 ? .6 : -.4,
    wait: index % 3 ? .8 : -.2
  }));
  const frozen = buildEntryQualityShadowChallenger(initial, initialReplays, {
    generatedAt: '2026-08-01T00:00:00.000Z', replayFeedAvailable: true
  });
  const manifestId = frozen.splitManifest.manifestId;
  const fresh = Array.from({ length: 2_100 }, (_, index) => experience(10_000 + index, {
    dayCount: 20,
    dayOverride: 20 + (index % 30),
    minuteOverride: Math.floor(index / 30)
  }));
  const freshReplays = fresh.map((row, index) => replay(row, {
    control: index % 3 ? .6 : -.4,
    wait: index % 3 ? .8 : -.2
  }));
  const aged = buildEntryQualityShadowChallenger(fresh, freshReplays, {
    generatedAt: '2026-09-15T00:00:00.000Z', replayFeedAvailable: true,
    splitManifest: frozen.splitManifest
  });
  const scope = aged.scopes[0]!;
  const manifestScope = aged.splitManifest.scopes[0]!;
  assert.equal(aged.splitManifest.manifestId, manifestId);
  assert.equal(scope.temporalSplit.discovery.decisions, 180);
  assert.equal(scope.temporalSplit.validation.decisions, 60);
  assert.ok(scope.temporalSplit.lockedHoldout.decisions <= 2_000);
  assert.ok(manifestScope.durableObservations.length <= 2_240);
  assert.equal(manifestScope.durableRetention.retainedFrozenSelection, 240);
  assert.equal(manifestScope.durableRetention.retainedLocked, 2_000);
  assert.ok(manifestScope.durableRetention.droppedLocked >= 100);
  assert.notEqual(aged.splitManifest.evidenceSnapshotHash, frozen.splitManifest.evidenceSnapshotHash);

  const repeated = buildEntryQualityShadowChallenger(fresh, freshReplays, {
    generatedAt: '2026-09-16T00:00:00.000Z', replayFeedAvailable: true,
    splitManifest: aged.splitManifest
  });
  assert.equal(
    repeated.splitManifest.evidenceSnapshotHash,
    aged.splitManifest.evidenceSnapshotHash
  );
});

test('experience/replay clocks bind issuance separately from state and reject inversion', () => {
  const row = experience(77);
  row.stateTimestamp = new Date(Date.parse(String(row.decisionTimestamp)) - 30_000).toISOString();
  const exactReplay = replay(row);
  const accepted = buildEntryQualityShadowChallenger([row], [exactReplay], {
    replayFeedAvailable: true
  });
  assert.equal(accepted.acceptedDecisions, 1);
  assert.equal(accepted.sources.entryReplay.matched, 1);

  const inverted = { ...exactReplay,
    openedAt: new Date(Date.parse(String(row.decisionTimestamp)) - 1).toISOString()
  };
  const rejected = buildEntryQualityShadowChallenger([row], [inverted], {
    replayFeedAvailable: true
  });
  assert.equal(rejected.sources.entryReplay.accepted, 0);
  assert.equal(rejected.exclusionReasonCounts.REPLAY_COST_GEOMETRY_CONTRACT_INVALID, 1);
});

test('tick replay evidence binds every cost and control path to one exact broker symbol', () => {
  const row = experience(78);
  const wrongCost = replay(row, { wait: .5 });
  wrongCost.variants = (wrongCost.variants as Record<string, unknown>[]).map((item) =>
    item.id === 'wait_one_closed_bar'
      ? {
          ...item,
          fillSpecificCost: {
            ...(item.fillSpecificCost as Record<string, unknown>),
            brokerSymbol: 'XAUUSD.other'
          }
        }
      : item);
  const rejectedCost = buildEntryQualityShadowChallenger([row], [wrongCost], {
    replayFeedAvailable: true
  });
  assert.equal(rejectedCost.sources.entryReplay.accepted, 0);
  assert.equal(
    rejectedCost.exclusionReasonCounts.REPLAY_FILL_COST_SCOPE_OR_RISK_INVALID,
    1
  );

  const wrongControl = replay(row);
  wrongControl.variants = (wrongControl.variants as Record<string, unknown>[]).map((item) =>
    item.id === 'immediate'
      ? {
          ...item,
          controlPathEvidence: {
            ...(item.controlPathEvidence as Record<string, unknown>),
            brokerSymbol: 'XAUUSD.other'
          }
        }
      : item);
  const rejectedControl = buildEntryQualityShadowChallenger([row], [wrongControl], {
    replayFeedAvailable: true
  });
  assert.equal(rejectedControl.sources.entryReplay.accepted, 0);
  assert.equal(
    rejectedControl.exclusionReasonCounts.REPLAY_CONTROL_PATH_BROKER_SCOPE_INVALID,
    1
  );

  const excludedGeometry = replay(row, { wait: .5 });
  (excludedGeometry.marketStructureGeometryV2 as Record<string, unknown>).snapshotStatus = 'excluded';
  const acceptedWithoutGeometryPromotion = buildEntryQualityShadowChallenger(
    [row],
    [excludedGeometry],
    { replayFeedAvailable: true }
  );
  assert.equal(acceptedWithoutGeometryPromotion.sources.entryReplay.accepted, 1);
  assert.equal(acceptedWithoutGeometryPromotion.sources.entryReplay.matched, 1);
  assert.equal(acceptedWithoutGeometryPromotion.scopes[0]!.costGeometry.gatePassed, false);

  const wrongRisk = replay(row, { wait: .5 });
  wrongRisk.variants = (wrongRisk.variants as Record<string, unknown>[]).map((item) =>
    item.id === 'wait_one_closed_bar'
      ? {
          ...item,
          fillSpecificCost: {
            ...(item.fillSpecificCost as Record<string, unknown>),
            unchangedOriginalRiskDistancePrice: 2,
            slippageEstimatePrice: .06,
            estimatedFrictionPrice: .08,
            transactionCostR: .04
          }
        }
      : item);
  const rejectedRisk = buildEntryQualityShadowChallenger([row], [wrongRisk], {
    replayFeedAvailable: true
  });
  assert.equal(rejectedRisk.sources.entryReplay.accepted, 0);
  assert.equal(
    rejectedRisk.exclusionReasonCounts.REPLAY_FILL_COST_SCOPE_OR_RISK_INVALID,
    1
  );
});

test('durable selection retention dynamically fills an uneven 170/72 chronological split', () => {
  const rows: Record<string, unknown>[] = [];
  let index = 30_000;
  const add = (day: number, count: number) => {
    for (let minute = 0; minute < count; minute += 1) {
      rows.push(experience(index++, { dayOverride: day, minuteOverride: minute }));
    }
  };
  for (let day = 0; day < 12; day += 1) add(day, day < 2 ? 15 : 14);
  for (let day = 12; day < 16; day += 1) add(day, 18);
  for (let day = 16; day < 20; day += 1) add(day, 15);
  assert.equal(rows.length, 302);
  const snapshot = buildEntryQualityShadowChallenger(
    rows,
    rows.map((row, rowIndex) => replay(row, {
      control: rowIndex % 3 ? .6 : -.4,
      wait: rowIndex % 3 ? .8 : -.2
    })),
    { generatedAt: '2026-08-21T00:00:00.000Z', replayFeedAvailable: true }
  );
  const scope = snapshot.splitManifest.scopes[0]!;
  assert.equal(snapshot.scopes[0]!.temporalSplit.manifestStatus, 'frozen');
  assert.equal(
    scope.discoveryDecisionKeys.length + scope.validationDecisionKeys.length,
    240
  );
  assert.ok(scope.validationDecisionKeys.length > 60);
  assert.equal(scope.durableRetention.retainedFrozenSelection, 240);
});

test('one-time selection is recomputed only on retained frozen keys', () => {
  const rows = Array.from({ length: 400 }, (_, index) => experience(40_000 + index, {
    dayCount: 20
  }));
  const seed = buildEntryQualityShadowChallenger(
    rows,
    rows.map((row) => replay(row, { control: 0, wait: .5 })),
    { generatedAt: '2026-08-21T00:00:00.000Z', replayFeedAvailable: true }
  );
  const retained = new Set([
    ...seed.splitManifest.scopes[0]!.discoveryDecisionKeys,
    ...seed.splitManifest.scopes[0]!.validationDecisionKeys
  ]);
  assert.equal(retained.size, 240);
  const snapshot = buildEntryQualityShadowChallenger(
    rows,
    rows.map((row) => replay(row, {
      control: 0,
      wait: retained.has(String(row.decisionKey)) ? -.2 : 2
    })),
    { generatedAt: '2026-08-21T00:00:00.000Z', replayFeedAvailable: true }
  );
  assert.equal(snapshot.splitManifest.scopes[0]!.selectedArmId, null);
  assert.equal(snapshot.scopes[0]!.selection.selectedArmId, null);
  assert.equal(
    snapshot.scopes[0]!.selection.blockersByArm.wait_one_closed_M1.includes(
      'MINIMUM_PROFIT_FACTOR_NOT_MET'
    ),
    true
  );
});
