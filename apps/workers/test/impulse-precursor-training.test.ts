import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertOpportunityDatasetContract,
  assertOpportunityMarketStructureRows,
  buildImpulseTrainingRows,
  buildOpportunityTrainingRequest,
  buildOpportunityTrainingRows,
  OPPORTUNITY_HYBRID_INPUT_VERSION,
  OPPORTUNITY_LABEL_CONTRACT_VERSION,
  OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES,
  OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION,
  OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION,
  opportunitySampleWeights,
  opportunitySpeedCounts,
  opportunityTierCounts,
  xauSixDollarDiagnostics,
  opportunityFeatureStability,
  opportunityProbabilityQuality,
  selectOpportunityTrainingSymbol
} from '../src/impulse-precursor-training';
import {
  IMPULSE_LABEL_CONTRACT_VERSION,
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION,
  type UnifiedTrainingRow
} from '../src/unified-market-training';

const row = (
  label: 0 | 1 | null,
  maturity: string | null,
  definition = IMPULSE_LABEL_CONTRACT_VERSION,
  direction: -1 | 0 | 1 = label === 1 ? 1 : 0,
  timestamp = '2026-07-28T10:00:00.000Z',
  symbol = 'EURUSD',
  marketStructureFeatures = OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.map(
    (_, index) => index / 100
  )
): UnifiedTrainingRow => ({
  timestamp,
  symbol,
  price: 1.1,
  features: [1, 2],
  label: direction,
  returnValue: 0,
  longReturn: 0,
  shortReturn: 0,
  transactionCost: 0,
  impulseLabel: label,
  impulseDirection: label === 1 ? direction : 0,
  impulseBarsToTarget: label === 1 ? 2 : null,
  impulseBarsTo1R: label === 1 ? 2 : null,
  impulseBarsTo1p5R: label === 1 ? 2 : null,
  impulseBarsTo2R: label === 1 ? 2 : null,
  impulseTargetRPerBar: label === 1 ? 1 : 0,
  impulseTargetRiskReward: label === 1 ? 2 : 0,
  impulseTier: label === 1 ? 'exceptional' : 'quiet',
  impulseStrength: label === 1 ? 3 : 0,
  fastProfitBucket: label === 1 ? 'immediate_1_2' : 'no_fast_profit',
  impulseMaxFavorableMove5mPrice: label === 1 ? 2 : .5,
  impulseMaxAdverseMove5mPrice: .25,
  impulseMaxFavorableMove5mR: label === 1 ? 2 : .5,
  impulseMaxAdverseMove5mR: .25,
  xauSixDollarLabel: symbol === 'XAUUSD' ? (label === 1 ? 1 : 0) : null,
  xauSixDollarDirection: symbol === 'XAUUSD'
    ? (label === 1 ? direction : 0)
    : null,
  xauSixDollarBarsToTarget: symbol === 'XAUUSD' && label === 1 ? 2 : null,
  xauSixDollarThresholdPrice: symbol === 'XAUUSD' ? 6 : null,
  impulseMaturityAt: maturity,
  impulseDefinitionVersion: definition,
  marketStructureFeatures
});

test('impulse sidecar admits only fully matured exact-contract labels', () => {
  const now = Date.parse('2026-07-28T10:10:00.000Z');
  const selected = buildImpulseTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z'),
    row(0, '2026-07-28T10:05:00.000Z'),
    row(1, '2026-07-28T10:15:00.000Z'),
    row(null, '2026-07-28T10:05:00.000Z'),
    row(1, '2026-07-28T10:05:00.000Z', 'legacy-impulse-label')
  ], now);
  assert.deepEqual(selected.map((item) => item.impulseLabel), [1, 0]);
});

test('Stage A derives the dedicated fast-impulse target without borrowing direction authority', () => {
  const now = Date.parse('2026-07-28T10:10:00.000Z');
  const selected = buildOpportunityTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z', undefined, 1),
    row(1, '2026-07-28T10:06:00.000Z', undefined, -1,
      '2026-07-28T10:01:00.000Z'),
    row(0, '2026-07-28T10:07:00.000Z', undefined, 0,
      '2026-07-28T10:02:00.000Z'),
    // A target can arrive early, but an immature full horizon is unavailable.
    row(1, '2026-07-28T10:15:00.000Z', undefined, 1,
      '2026-07-28T10:10:00.000Z')
  ], now);

  assert.deepEqual(
    selected.map((item) => ({
      label: item.opportunityLabel,
      directionAudit: item.opportunityDirection,
      maturity: item.labelMaturityAt
    })),
    [
      {
        label: 1,
        directionAudit: 1,
        maturity: '2026-07-28T10:05:00.000Z'
      },
      {
        label: 1,
        directionAudit: -1,
        maturity: '2026-07-28T10:06:00.000Z'
      },
      {
        label: 0,
        directionAudit: 0,
        maturity: '2026-07-28T10:07:00.000Z'
      }
    ]
  );
});

test('Stage A never falls back to the generic direction label', () => {
  const positiveImpulseWithFlatGenericLabel = {
    ...row(1, '2026-07-28T10:05:00.000Z', undefined, 1),
    label: 0 as const
  };
  const quietWithGenericBuyLabel = {
    ...row(0, '2026-07-28T10:06:00.000Z', undefined, 0,
      '2026-07-28T10:01:00.000Z'),
    label: 1 as const
  };
  const selected = buildOpportunityTrainingRows([
    positiveImpulseWithFlatGenericLabel,
    quietWithGenericBuyLabel
  ], Date.parse('2026-07-28T10:10:00.000Z'));
  assert.deepEqual(selected.map((item) => item.opportunityLabel), [1, 0]);
});

test('Stage A rejects malformed maturity clocks and duplicate evidence', () => {
  const now = Date.parse('2026-07-28T10:10:00.000Z');
  assert.throws(
    () => buildOpportunityTrainingRows([
      row(1, '2026-07-28T10:04:00.000Z', undefined, 1)
    ], now),
    /OPPORTUNITY_ROW_MATURITY_CLOCK_INVALID/
  );
  assert.throws(
    () => buildOpportunityTrainingRows([
      row(1, '2026-07-28T10:05:00.000Z', undefined, 1),
      row(1, '2026-07-28T10:05:00.000Z', undefined, 1)
    ], now),
    /OPPORTUNITY_DUPLICATE_OBSERVATION/
  );
});

const datasetContract = () => ({
  manifestId: 'manifest-1',
  featureSetVersion: UNIFIED_STATE_VERSION,
  costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
  labelContractVersion: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  marketStructureFeatureNames: [...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES],
  metadata: {
    pointInTime: true,
    marketStructureSidecarVersion:
      OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION,
    marketStructureFeatureCount:
      OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.length,
    impulseMaturityPolicy: 'full_directional_horizon_close',
    impulseDefinitionVersion: IMPULSE_LABEL_CONTRACT_VERSION,
    impulseWindowBars: 5,
    executionPlan: {
      minimumRiskReward: 2,
      maxHorizonMinutes: 5,
      costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1'
    }
  }
});

test('Stage A fails closed on point-in-time, cost, label and maturity contract drift', () => {
  assert.doesNotThrow(() =>
    assertOpportunityDatasetContract(datasetContract()));

  assert.throws(
    () => assertOpportunityDatasetContract({
      ...datasetContract(),
      metadata: { ...datasetContract().metadata, pointInTime: false }
    }),
    /OPPORTUNITY_POINT_IN_TIME_DATASET_REQUIRED/
  );
  assert.throws(
    () => assertOpportunityDatasetContract({
      ...datasetContract(),
      labelContractVersion: 'legacy-direction-label'
    }),
    /OPPORTUNITY_DIRECTION_LABEL_CONTRACT_MISMATCH/
  );
  assert.throws(
    () => assertOpportunityDatasetContract({
      ...datasetContract(),
      metadata: {
        ...datasetContract().metadata,
        executionPlan: {
          minimumRiskReward: 1,
          maxHorizonMinutes: 5,
          costModel: 'spread_plus_max_25pct_spread_3pct_risk_v1'
        }
      }
    }),
    /OPPORTUNITY_MINIMUM_2R_CONTRACT_REQUIRED/
  );
  assert.throws(
    () => assertOpportunityDatasetContract({
      ...datasetContract(),
      marketStructureFeatureNames: [
        ...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
      ].reverse()
    }),
    /OPPORTUNITY_MARKET_STRUCTURE_FEATURE_ORDER_MISMATCH/
  );
  assert.throws(
    () => assertOpportunityDatasetContract({
      ...datasetContract(),
      metadata: {
        ...datasetContract().metadata,
        marketStructureSidecarVersion: 'legacy-liquidity-sidecar'
      }
    }),
    /OPPORTUNITY_MARKET_STRUCTURE_VERSION_MISMATCH/
  );
});

test('Stage A fails closed on missing, narrow or non-finite sidecar rows', () => {
  assert.throws(
    () => assertOpportunityMarketStructureRows([
      { marketStructureFeatures: undefined }
    ]),
    /OPPORTUNITY_MARKET_STRUCTURE_ROW_REQUIRED/
  );
  assert.throws(
    () => assertOpportunityMarketStructureRows([
      { marketStructureFeatures: [1, 2] }
    ]),
    /OPPORTUNITY_MARKET_STRUCTURE_ROW_WIDTH_MISMATCH/
  );
  const nonFinite = OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES.map(() => 0);
  nonFinite[4] = Number.NaN;
  assert.throws(
    () => assertOpportunityMarketStructureRows([
      { marketStructureFeatures: nonFinite }
    ]),
    /OPPORTUNITY_MARKET_STRUCTURE_ROW_NON_FINITE/
  );
});

test('Stage A request is purged shadow research and never uses direction as target', () => {
  const rows = buildOpportunityTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z', undefined, 1),
    row(1, '2026-07-28T10:06:00.000Z', undefined, -1,
      '2026-07-28T10:01:00.000Z'),
    row(0, '2026-07-28T10:07:00.000Z', undefined, 0,
      '2026-07-28T10:02:00.000Z')
  ], Date.parse('2026-07-28T10:10:00.000Z'));
  const request = buildOpportunityTrainingRequest('stage-a-test', {
    datasetVersion: 'dataset-1',
    manifestId: 'manifest-1',
    featureSetVersion: UNIFIED_STATE_VERSION,
    costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
    featureNames: ['a', 'b'],
    marketStructureFeatureNames: [
      ...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
    ]
  }, rows, 'EURUSD');
  const contract = request.label_contract as Record<string, unknown>;
  const inputContract = contract.inputFeatureContract as Record<string, unknown>;
  const marketStructureContract = inputContract.marketStructureSidecar as Record<string, unknown>;
  const requestFeatures = request.features as number[][];
  const requestFeatureNames = request.feature_names as string[];

  assert.equal(request.model_type, 'unified_opportunity_5m');
  assert.equal(request.training_symbol, 'EURUSD');
  assert.deepEqual(request.labels, [1, 1, 0]);
  assert.equal(request.state_version, OPPORTUNITY_HYBRID_INPUT_VERSION);
  assert.equal(request.feature_set_version, OPPORTUNITY_HYBRID_INPUT_VERSION);
  assert.equal(requestFeatures[0]?.length, 32);
  assert.deepEqual(requestFeatures[0]?.slice(0, 2), [1, 2]);
  assert.deepEqual(rows[0]?.features, [1, 2]);
  assert.equal(requestFeatureNames.length, 32);
  assert.deepEqual(
    requestFeatureNames.slice(2),
    OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
  );
  assert.equal(request.validation_mode, 'purged_walk_forward');
  assert.deepEqual(request.walk_forward_seeds, [41, 43, 47, 53, 59]);
  assert.equal(request.purge_bars, 5);
  assert.equal(request.embargo_bars, 5);
  assert.equal(contract.directionAuthority, false);
  assert.equal(contract.executionAuthority, false);
  assert.equal(contract.researchOnly, true);
  assert.equal(contract.executionAllowed, false);
  assert.equal(contract.pointInTime, true);
  assert.equal(contract.costAware, true);
  assert.equal(contract.version, OPPORTUNITY_LABEL_CONTRACT_VERSION);
  assert.equal(
    contract.sourceImpulseLabelContractVersion,
    IMPULSE_LABEL_CONTRACT_VERSION
  );
  assert.equal(
    contract.sampleWeightContract,
    OPPORTUNITY_SAMPLE_WEIGHT_CONTRACT_VERSION
  );
  const weights = request.sample_weights as number[];
  assert.equal(weights.length, rows.length);
  assert.ok(weights.every((weight) => Number.isFinite(weight) && weight > 0));
  assert.ok(Math.abs(weights.reduce((sum, weight) => sum + weight, 0)
    / weights.length - 1) < 1e-12);
  assert.equal(inputContract.combinedFeatureCount, 32);
  assert.equal(
    marketStructureContract.version,
    OPPORTUNITY_MARKET_STRUCTURE_SIDECAR_VERSION
  );
  assert.equal(marketStructureContract.directionAuthority, false);
  assert.equal(marketStructureContract.executionAuthority, false);
  assert.equal(marketStructureContract.researchOnly, true);
});

test('Stage A weights overlapping evidence conservatively and magnitude tiers only gradually', () => {
  const inputs = [
    row(0, '2026-07-28T10:05:00.000Z', undefined, 0,
      '2026-07-28T10:00:00.000Z'),
    row(0, '2026-07-28T10:06:00.000Z', undefined, 0,
      '2026-07-28T10:01:00.000Z'),
    row(1, '2026-07-28T10:07:00.000Z', undefined, 1,
      '2026-07-28T10:02:00.000Z'),
    row(1, '2026-07-28T11:05:00.000Z', undefined, 1,
      '2026-07-28T11:00:00.000Z')
  ];
  const selected = buildOpportunityTrainingRows(
    inputs,
    Date.parse('2026-07-28T12:00:00.000Z')
  );
  const weights = opportunitySampleWeights(selected);
  assert.equal(weights.length, 4);
  assert.ok(Math.abs(weights.reduce((sum, value) => sum + value, 0) / 4 - 1) < 1e-12);
  assert.ok(weights[3]! > weights[2]!);
  assert.deepEqual(opportunityTierCounts(selected), {
    quiet: 2,
    medium: 0,
    strong: 0,
    exceptional: 2
  });
  assert.deepEqual(opportunitySpeedCounts(selected), {
    noFastProfit: 2,
    immediateOneToTwoBars: 2,
    fastThreeBars: 0,
    lateFourToFiveBars: 0
  });
});

test('Stage A gives bounded gradual weight to earlier first-profit evidence', () => {
  const early = {
    ...row(1, '2026-07-28T10:05:00.000Z', undefined, 1,
      '2026-07-28T10:00:00.000Z', 'TEST1'),
    impulseBarsToTarget: 1,
    impulseBarsTo1R: 1,
    impulseBarsTo1p5R: 1,
    impulseBarsTo2R: 1,
    impulseTargetRPerBar: 2,
    fastProfitBucket: 'immediate_1_2' as const
  };
  const late = {
    ...row(1, '2026-07-28T10:05:00.000Z', undefined, 1,
      '2026-07-28T10:00:00.000Z', 'TEST2'),
    impulseBarsToTarget: 5,
    impulseBarsTo1R: 5,
    impulseBarsTo1p5R: 5,
    impulseBarsTo2R: 5,
    impulseTargetRPerBar: .4,
    fastProfitBucket: 'late_4_5' as const
  };
  const selected = buildOpportunityTrainingRows(
    [early, late],
    Date.parse('2026-07-28T11:00:00.000Z')
  );
  const weights = opportunitySampleWeights(selected);
  assert.ok(weights[0]! > weights[1]!);
  assert.ok(Math.max(...weights) <= 2);
  assert.ok(Math.abs((weights[0]! + weights[1]!) / 2 - 1) < 1e-12);
});

test('Stage A reports XAUUSD six-dollar evidence without adding it to features', () => {
  const selected = buildOpportunityTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z', undefined, 1,
      '2026-07-28T10:00:00.000Z', 'XAUUSD'),
    row(0, '2026-07-28T10:06:00.000Z', undefined, 0,
      '2026-07-28T10:01:00.000Z', 'XAUUSD'),
    row(1, '2026-07-28T10:07:00.000Z', undefined, 1,
      '2026-07-28T10:02:00.000Z', 'EURUSD')
  ], Date.parse('2026-07-28T11:00:00.000Z'));
  assert.deepEqual(xauSixDollarDiagnostics(selected), {
    eligible: 2,
    positives: 1,
    positiveRate: .5,
    thresholdPrice: 6,
    unit: 'USD_per_troy_ounce_quote_price'
  });
  const xauRows = selected.filter((item) => item.symbol === 'XAUUSD');
  const request = buildOpportunityTrainingRequest('xau-audit', {
    datasetVersion: 'dataset-1',
    manifestId: 'manifest-1',
    featureSetVersion: UNIFIED_STATE_VERSION,
    costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
    featureNames: ['a', 'b'],
    marketStructureFeatureNames: [
      ...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
    ]
  }, xauRows, 'XAUUSD');
  assert.equal((request.feature_names as string[]).includes('xauSixDollarLabel'), false);
  assert.equal((request.features as number[][])[0]?.length, 32);
  assert.equal(request.training_symbol, 'XAUUSD');
});

test('Stage A request rejects feature-name drift before model training', () => {
  const rows = buildOpportunityTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z', undefined, 1)
  ], Date.parse('2026-07-28T10:10:00.000Z'));
  assert.throws(
    () => buildOpportunityTrainingRequest('stage-a-bad-contract', {
      datasetVersion: 'dataset-1',
      manifestId: 'manifest-1',
      featureSetVersion: UNIFIED_STATE_VERSION,
      costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
      featureNames: ['a', 'b'],
      marketStructureFeatureNames: [
        ...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
      ].reverse()
    }, rows, 'EURUSD'),
    /OPPORTUNITY_MARKET_STRUCTURE_FEATURE_ORDER_MISMATCH/
  );
});

test('Stage A forbids pooled rows and rotates symbols deterministically', () => {
  const selected = buildOpportunityTrainingRows([
    row(1, '2026-07-28T10:05:00.000Z', undefined, 1,
      '2026-07-28T10:00:00.000Z', 'EURUSD'),
    row(0, '2026-07-28T10:06:00.000Z', undefined, 0,
      '2026-07-28T10:01:00.000Z', 'XAUUSD')
  ], Date.parse('2026-07-28T11:00:00.000Z'));
  assert.throws(
    () => buildOpportunityTrainingRequest('stage-a-pooled', {
      datasetVersion: 'dataset-1',
      manifestId: 'manifest-1',
      featureSetVersion: UNIFIED_STATE_VERSION,
      costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
      featureNames: ['a', 'b'],
      marketStructureFeatureNames: [
        ...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES
      ]
    }, selected, 'EURUSD'),
    /OPPORTUNITY_POOLED_SYMBOL_TRAINING_FORBIDDEN/
  );
  const symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
  assert.equal(selectOpportunityTrainingSymbol(symbols, null), 'EURUSD');
  assert.equal(selectOpportunityTrainingSymbol(symbols, 'EURUSD'), 'GBPUSD');
  assert.equal(selectOpportunityTrainingSymbol(symbols, 'DJIUSD'), 'EURUSD');
});

test('Stage A exposes discrimination and calibration quality separately', () => {
  const quality = opportunityProbabilityQuality({
    validation_oos_roc_auc: .61,
    validation_oos_average_precision: .18,
    validation_oos_positive_rate: .10,
    validation_oos_positive_count: 25,
    validation_oos_brier_score: .12,
    validation_oos_expected_calibration_error: .03,
    validation_oos_log_loss: .41,
    test_roc_auc: .59,
    test_average_precision: .15,
    test_positive_rate: .11,
    test_positive_count: 21,
    test_brier_score: .14,
    test_expected_calibration_error: .04,
    test_log_loss: .45
  });

  assert.ok(
    quality.validationOos.averagePrecisionLift !== null
      && Math.abs(quality.validationOos.averagePrecisionLift - .08) < 1e-12
  );
  assert.ok(
    quality.lockedHoldout.averagePrecisionLift !== null
      && Math.abs(quality.lockedHoldout.averagePrecisionLift - .04) < 1e-12
  );
  assert.equal(quality.validationOos.expectedCalibrationError, .03);
  assert.equal(quality.lockedHoldout.brierScore, .14);
});

test('Stage A accepts the training service validation metric aliases', () => {
  const quality = opportunityProbabilityQuality({
    validation_roc_auc: .735,
    validation_average_precision: .029,
    validation_positive_rate: .015,
    validation_positive_count: 35,
    validation_brier_score: .038,
    validation_expected_calibration_error: .023,
    validation_log_loss: .118
  });

  assert.equal(quality.validationOos.rocAuc, .735);
  assert.ok(
    quality.validationOos.averagePrecisionLift !== null
      && Math.abs(quality.validationOos.averagePrecisionLift - .014) < 1e-12
  );
  assert.equal(quality.validationOos.brierScore, .038);
  assert.equal(quality.validationOos.expectedCalibrationError, .023);
  assert.equal(quality.validationOos.logLoss, .118);
});

test('Stage A exposes only bounded stable feature evidence and never calls it causal', () => {
  const stability = opportunityFeatureStability({
    evaluation: {
      feature_selection_stability: {
        available: true,
        record_count: 25,
        independent_fold_count: 5,
        seed_count: 5,
        features: [{
          name: 'm1_momentum_acceleration',
          robust_score: .03,
          selection_frequency: .92,
          median_rank_percentile: .88
        }]
      }
    }
  });

  assert.equal(stability?.available, true);
  assert.equal(stability?.independentFoldCount, 5);
  assert.equal(stability?.topFeatures[0]?.name, 'm1_momentum_acceleration');
  assert.equal(
    stability?.semantics,
    'training_fold_selection_stability_not_causal'
  );
});
