import assert from 'node:assert/strict';
import test from 'node:test';
import { specialistStatus, type SpecialistShadowStatus } from '../src/specialist-shadow-contract';
import {
  alignSpecialistHistoryToDecisionContract,
  buildVisionUnifiedSupervision,
  compactVisionUnifiedSupervision,
  buildSpecialistPredictionRecord,
  prepareSpecialistCandleHistory,
  estimateHistoryOffsetForEndTime,
  replaceSpecialistSnapshotFile,
  runSpecialistCurrentInference,
  runSpecialistShadow,
  SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT,
  specialistCurrentInferenceDeferredOutputs,
  specialistCurrentInferenceWasDeferred,
  specialistHistoryWindowOffsets,
  summarizeCandlestickSharpOperationalMetrics,
  summarizeSpecialistOutputs,
  visionUnifiedSupervisionChecksum,
  type SpecialistCandleHistory,
  type SpecialistDecisionContract,
  type SpecialistShadowSnapshot
} from '../src/specialist-shadow';
import {
  UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES,
  type UnifiedFetchedMarketDataset
} from '../src/unified-market-training';

test('Vision supervision checksum is portable across TypeScript and Python numeric JSON', () => {
  assert.equal(
    visionUnifiedSupervisionChecksum({ z: -0, a: [1, 0.0000001, true, 'x'] }),
    'c5a10251714b316093c5e790c5e97d06985e39957f4e3aec7a36c560200ce1d1'
  );
});

test('current specialist CPU deadline is a zero-authority deferral, not a failure', () => {
  const outputs = specialistCurrentInferenceDeferredOutputs({
    artifacts: [{
      algorithm: 'candlestick_vision',
      symbol: 'XAUUSD',
      modelVersion: 'vision-current-v1',
      modelType: 'candlestick_patch_attention_5m',
      architecture: 'causal_patch_attention'
    }]
  });
  assert.equal(outputs.length, 1);
  assert.equal(outputs[0]?.status, 'blocked');
  assert.equal(outputs[0]?.executionAllowed, false);
  assert.equal(outputs[0]?.effectiveDecisionWeight, 0);
  assert.deepEqual(outputs[0]?.readiness.blockers, [
    SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT
  ]);
  assert.equal(specialistCurrentInferenceWasDeferred({
    contractVersion: 'specialist-current-inference-v1',
    generatedAt: new Date(0).toISOString(),
    sourceSnapshotGeneratedAt: null,
    stage: 'research_shadow',
    executionAllowed: false,
    outputs,
    summary: {
      artifacts: 1,
      predicted: 0,
      blocked: 1,
      failed: 0,
      predictionsRecorded: 0,
      predictionsUnchanged: 0,
      reasons: [SPECIALIST_CURRENT_INFERENCE_DEFERRED_TIMEOUT]
    }
  }), true);
});

test('specialist operational summary keeps all symbols instead of the last output', () => {
  const summaries = summarizeSpecialistOutputs([
    { ...specialistStatus('cross_asset_gnn', 'blocked', ['GNN_A']), symbol: 'EURUSD' },
    { ...specialistStatus('cross_asset_gnn', 'predicted', []), symbol: 'XAUUSD' },
    { ...specialistStatus('cross_asset_gnn', 'blocked', ['GNN_A', 'GNN_B']), symbol: 'GBPUSD' }
  ]);
  assert.equal(summaries.length, 1);
  assert.deepEqual(summaries[0]?.symbols, ['EURUSD', 'GBPUSD', 'XAUUSD']);
  assert.deepEqual(summaries[0]?.blockers, ['GNN_A', 'GNN_B']);
  assert.equal(summaries[0]?.predicted, 1);
  assert.equal(summaries[0]?.blocked, 2);
});

test('candlestick sharp heartbeat aggregates only internally consistent research evidence', () => {
  const output = {
    ...specialistStatus('candlestick_vision', 'blocked', ['VISION_OOS_PENDING']),
    symbol: 'XAUUSD',
    trainingEvidence: {
      sharpEpisodeJoinedSamples: 9,
      sharpMoveContext: {
        contractVersion: 'candlestick-vision-sharp-context-v1',
        contextChecksum: 'a'.repeat(64),
        rows: 12,
        outcomes: { continuation: 4, reversal: 3, trap: 2, stalled: 3 },
        opinionCoverage: {
          requestedEvents: 12, availableEvents: 5, missingEvents: 7,
          opinions: 8, decisionAvailable: 0, joinedAfterDecisionWithin60s: 8
        },
        associationOnly: true,
        executionAuthority: false
      }
    },
    artifactLineage: { sharpContextChecksum: 'a'.repeat(64) }
  } as SpecialistShadowStatus;
  const metrics = summarizeCandlestickSharpOperationalMetrics([output]);
  assert.ok(metrics);
  assert.equal(metrics.sharpContextRows, 12);
  assert.equal(metrics.sharpJoinedSamples, 9);
  assert.equal(metrics.sharpTrap, 2);
  assert.equal(metrics.opinionCoverageRate, 5 / 12);
  assert.equal(metrics.opinionAssociationOnly, true);
  assert.equal(metrics.sharpExecutionAllowed, false);
  assert.equal(summarizeCandlestickSharpOperationalMetrics([{
    ...output,
    trainingEvidence: {
      ...output.trainingEvidence,
      sharpMoveContext: {
        ...(output.trainingEvidence as Record<string, Record<string, unknown>>).sharpMoveContext,
        rows: 13
      }
    }
  }]), null);
});

test('specialist candle adapter accepts the real Trading Engine Unix-seconds clock', () => {
  const startSeconds = Math.floor(Date.UTC(2026, 7, 7, 10) / 1_000);
  const rows = Array.from({ length: 100 }, (_, index) => ({
    timestamp: startSeconds + index * 60,
    sourceTimestamp: new Date((startSeconds + index * 60) * 1_000).toISOString(),
    open: 1.1 + index * 0.00001,
    high: 1.1002 + index * 0.00001,
    low: 1.0998 + index * 0.00001,
    close: 1.1001 + index * 0.00001,
    tickVolume: 100 + index,
    spread: 12
  }));
  const parsed = prepareSpecialistCandleHistory('EURUSD', rows);
  assert.ok(parsed);
  assert.equal(parsed.timestamps[0], new Date(startSeconds * 1_000).toISOString());
  assert.equal(parsed.timestamps.at(-1), new Date((startSeconds + 99 * 60) * 1_000).toISOString());
  assert.equal(parsed.tickVolumes.length, 100);
});

test('specialist historical replay offsets cover current and bounded deep history', () => {
  assert.deepEqual(specialistHistoryWindowOffsets(100_000, 1_800, 4), [
    0, 1_800, 3_600, 5_400, 32_733, 65_467, 98_200
  ]);
  assert.deepEqual(specialistHistoryWindowOffsets(1_000, 1_800, 4), [0]);
  assert.deepEqual(specialistHistoryWindowOffsets(100_000, 1_800, 1), [0]);
});

test('vision supervision joins only exact mature per-symbol Unified labels', () => {
  const start = Date.UTC(2026, 0, 5);
  const bars = 1_370;
  const timestamps = Array.from({ length: bars }, (_, index) =>
    new Date(start + index * 60_000).toISOString());
  const window: SpecialistCandleHistory = {
    symbol: 'EURUSD', sourceStartPosition: 0, timestamps,
    opens: Array(bars).fill(1.1), highs: Array(bars).fill(1.101),
    lows: Array(bars).fill(1.099), closes: Array(bars).fill(1.1002),
    tickVolumes: Array(bars).fill(100), spreads: Array(bars).fill(10)
  };
  const featureNames = [
    ...Array.from({ length: 232 }, (_, index) => `feature_${index}`),
    ...UNIFIED_INSTRUMENT_IDENTITY_FEATURE_NAMES
  ];
  const identity = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0];
  const now = new Date(start + (bars + 10) * 60_000);
  const dataset: UnifiedFetchedMarketDataset = {
    datasetVersion: 'dataset-v7', manifestId: 'manifest-v7',
    featureSetVersion: 'unified-market-v7',
    costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
    labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    featureNames, marketStructureFeatureNames: [], metadata: {},
    rows: Array.from({ length: 1_300 }, (_, index) => ({
      timestamp: new Date(start + (index + 1) * 60_000).toISOString(),
      symbol: 'EURUSD', sourceWindowId: 'unified-window',
      sourceWindowTemporalRole: 'recent_regime' as const,
      price: 1.1, riskDistance: .001, targetDistance: .0022,
      minimumRiskReward: 2,
      labelMaturityAt: new Date(start + (index + 6) * 60_000).toISOString(),
      features: [...Array(232).fill(0), ...identity], label: index % 3 === 0 ? 1 as const : index % 3 === 1 ? -1 as const : 0 as const,
      returnValue: .001, longReturn: .001, shortReturn: -.001,
      transactionCost: .0001, impulseLabel: null, impulseDirection: null,
      impulseBarsToTarget: null, impulseBarsTo0p5R: null,
      impulseBarsTo1R: null, impulseBarsTo1p5R: null,
      impulseBarsTo2R: null, impulseTargetRPerBar: null,
      impulseTargetRiskReward: null, impulseTier: null,
      impulseStrength: null, fastProfitBucket: null,
      impulseMaxFavorableMove5mPrice: null,
      impulseMaxAdverseMove5mPrice: null,
      impulseMaxFavorableMove5mR: null,
      impulseMaxAdverseMove5mR: null,
      xauSixDollarLabel: null, xauSixDollarDirection: null,
      xauSixDollarBarsToTarget: null, xauSixDollarThresholdPrice: null,
      impulseMaturityAt: null, impulseDefinitionVersion: null
    }))
  };
  const result = buildVisionUnifiedSupervision(dataset, [window], 'EURUSD', now);
  assert.equal(result.blockers.length, 0);
  assert.equal(result.supervision?.rows.length, 1_300);
  assert.match(result.supervision?.supervisionChecksum ?? '', /^[a-f0-9]{64}$/);
  assert.equal(result.supervision?.trainingSymbol, 'EURUSD');
  assert.equal(result.supervision?.maturedRowsOnly, true);
  const compact = compactVisionUnifiedSupervision(result.supervision!);
  const compactRows = compact.rows as Array<Record<string, unknown>>;
  assert.equal(compactRows[0]?.features, undefined);
  assert.equal(compactRows[0]?.price, undefined);
  assert.match(String(compact.supervisionChecksum), /^[a-f0-9]{64}$/);
  const overlap = buildVisionUnifiedSupervision(
    dataset,
    [window, { ...window, sourceStartPosition: 1_800 }],
    'EURUSD',
    now
  );
  assert.deepEqual(overlap.blockers, ['VISION_SUPERVISION_OHLCV_WINDOWS_OVERLAP']);
});

test('specialist atomic snapshot replacement retries transient Windows locks', async () => {
  const waits: number[] = [];
  let attempts = 0;
  await replaceSpecialistSnapshotFile(
    'specialist.tmp',
    'specialist.json',
    async () => {
      attempts += 1;
      if (attempts < 4) {
        const error = new Error('brief Windows lock') as NodeJS.ErrnoException;
        error.code = attempts === 1 ? 'EPERM' : attempts === 2 ? 'EACCES' : 'EBUSY';
        throw error;
      }
    },
    async (milliseconds) => { waits.push(milliseconds); }
  );
  assert.equal(attempts, 4);
  assert.deepEqual(waits, [25, 50, 100]);
});

const history = (symbol: string, scale: number): SpecialistCandleHistory => {
  const start = Date.UTC(2026, 0, 5);
  const timestamps: string[] = [];
  const opens: number[] = [];
  const highs: number[] = [];
  const lows: number[] = [];
  const closes: number[] = [];
  const tickVolumes: number[] = [];
  const spreads: number[] = [];
  let close = 100 * scale;
  for (let index = 0; index < 400; index += 1) {
    const open = close;
    close = open * Math.exp(Math.sin(index / 13) * 0.0002 * scale);
    timestamps.push(new Date(start + index * 60_000).toISOString());
    opens.push(open);
    highs.push(Math.max(open, close) + 0.001);
    lows.push(Math.min(open, close) - 0.001);
    closes.push(close);
    tickVolumes.push(100 + index);
    spreads.push(10);
  }
  return { symbol, timestamps, opens, highs, lows, closes, tickVolumes, spreads };
};

const exactDecisionContract = (
  symbol: string,
  timestamp: string,
  horizonMinutes: 5 | 15 | 30 = 5
): SpecialistDecisionContract => ({
  contractVersion: 'unified-exact-first-passage-decision-v1',
  symbol: symbol.toUpperCase(),
  timeframe: 'M1',
  timestamp: new Date(timestamp).toISOString(),
  horizonMinutes,
  labelContractVersion:
    'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
  fillPolicy: 'next_m1_open_after_decision_v1',
  costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
  feedbackContractVersion: 'cost_adjusted_first_passage_feedback_v1',
  feedbackMaturityAt: new Date(
    Date.parse(timestamp) + horizonMinutes * 60_000
  ).toISOString(),
  decisionPrice: 100,
  riskDistance: 1,
  targetDistance: 2.1,
  transactionCost: .0001,
  minimumRiskReward: 2,
  coordinatorStateVersion: 'unified-market-v6',
  coordinatorFeatureSetVersion: 'unified-market-v6',
  datasetVersion: 'unified-dataset-v1',
  manifestId: 'manifest-v1'
});

test('graph replay estimates symbol-specific positions from the actual window clock', () => {
  const base = history('XAUUSD', 1);
  const point = (offset: number, endAt: string): SpecialistCandleHistory => ({
    ...base,
    sourceStartPosition: offset,
    timestamps: [endAt]
  });
  const windows = [
    point(0, '2026-08-08T00:00:00Z'),
    point(1_000, '2026-08-01T00:00:00Z')
  ];
  assert.equal(
    estimateHistoryOffsetForEndTime(windows, Date.parse('2026-08-04T12:00:00Z')),
    500
  );
  assert.equal(
    estimateHistoryOffsetForEndTime(windows, Date.parse('2026-08-01T00:00:00Z')),
    1_000
  );
});

test('specialist cycle synchronizes diffusion feedback and reports unavailable models honestly', async () => {
  const histories = new Map([
    ['EURUSD', history('EURUSD', 1)],
    ['GBPUSD', history('GBPUSD', 1.1)],
    ['XAUUSD', history('XAUUSD', 1.3)]
  ]);
  let persisted: SpecialistShadowSnapshot | null = null;
  let records = 0;
  const diffusionPayloads: Record<string, unknown>[] = [];
  const gnnPayloads: Record<string, unknown>[] = [];
  const visionPayloads: Record<string, unknown>[] = [];
  const now = new Date(Date.UTC(2026, 0, 5) + 400 * 60_000);
  const result = await runSpecialistShadow({
    history: async (symbol, _limit, startPosition = 0) => {
      const value = histories.get(symbol);
      return value ? {
        ...value,
        sourceStartPosition: startPosition,
        timestamps: value.timestamps.map((clock) => new Date(
          Date.parse(clock) - startPosition * 60_000
        ).toISOString())
      } : null;
    },
    diffusion: async (payload): Promise<SpecialistShadowStatus> => {
      diffusionPayloads.push(payload);
      return ({
      ...specialistStatus('diffusion_scenarios', 'predicted', []),
      symbol: payload.symbol,
      modelVersion: `diffusion-test-${payload.symbol}`,
      modelType: 'diffusion_scenario_5m',
      timeframe: 'M1',
      timestamp: now.toISOString(),
      horizon: '5m',
      prediction: 1,
      confidence: 0.6,
      probabilities: { '-1': 0.2, '0': 0.2, '1': 0.6 },
      inputContract: {
        version: 'causal-return-ridge-ddpm-dual-timescale-v2',
        contextLength: 64,
        horizon: 5,
        pointInTimeSafe: true
      },
      scenarioDistribution: { transactionCostReturn: 0.0001 }
      });
    },
    gnn: async (payload): Promise<SpecialistShadowStatus> => {
      gnnPayloads.push(payload);
      return {
        ...specialistStatus('cross_asset_gnn', 'predicted', []),
        symbol: payload.symbol,
        modelVersion: `gnn-test-${payload.symbol}`,
        modelType: 'cross_asset_sgc_5m',
        timeframe: 'M1',
        timestamp: now.toISOString(),
        horizon: '5m',
        prediction: 1,
        confidence: 0.6,
        probabilities: { '-1': 0.2, '0': 0.2, '1': 0.6 },
        inputContract: {
          version: 'pit-cross-asset-signed-graph-ridge-v1',
          contextLength: 32,
          horizon: 5,
          pointInTimeSafe: true
        },
        transactionCostReturn: 0.0001
      };
    },
    vision: async (payload): Promise<SpecialistShadowStatus> => {
      visionPayloads.push(payload);
      return {
        ...specialistStatus(
          'candlestick_vision',
          'blocked',
          ['VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN']
        ),
        symbol: payload.symbol
      };
    },
    decisionContract: async (symbol, timestamp, horizonMinutes) =>
      exactDecisionContract(symbol, timestamp, horizonMinutes as 5),
    record: async () => { records += 1; return true; },
    l2: async () => [],
    persist: async (snapshot) => { persisted = snapshot; },
    now: () => now
  }, {
    SPECIALIST_SHADOW_SYMBOLS: 'EURUSD,GBPUSD,XAUUSD'
  });
  assert.equal(result.summary.predicted, 6);
  assert.equal(result.summary.predictionsRecorded, 6);
  assert.equal(records, 6);
  assert.equal(diffusionPayloads.length, 3);
  const replay = diffusionPayloads[0]?.historicalWindows as Array<Record<string, unknown>>;
  assert.equal(replay.length, 4);
  const replayOffsets = replay.map((window) => window.sourceStartPosition);
  assert.ok(replayOffsets.includes(0));
  assert.ok(replayOffsets.includes(98_200));
  assert.ok(persisted);
  assert.equal(gnnPayloads.length, 3);
  const graphWindows = gnnPayloads[0]?.historicalWindows as Array<Record<string, unknown>>;
  assert.equal(graphWindows.length, 4);
  assert.equal((graphWindows[0]?.assets as unknown[]).length, 3);
  assert.equal(
    graphWindows[0]?.alignmentContract,
    'interpolated_start_position_then_exact_timestamp_intersection_v1'
  );
  assert.equal(visionPayloads.length, 3);
  assert.equal((visionPayloads[0]?.historicalWindows as unknown[]).length, 4);
  const graph = result.outputs.filter((output) => output.algorithm === 'cross_asset_gnn');
  assert.ok(graph.every((output) => output.status === 'predicted'));
  const vision = result.outputs.filter((output) => output.algorithm === 'candlestick_vision');
  assert.ok(vision.every((output) => output.status === 'blocked'));
  assert.ok(vision.every((output) =>
    output.readiness.blockers.includes('VISION_OOS_INCREMENTAL_VALUE_NOT_PROVEN')));
  const lob = result.outputs.find((output) => output.algorithm === 'tlob_lit');
  assert.equal(lob?.status, 'blocked');
  assert.equal(result.executionAllowed, false);
  assert.ok(result.outputs.every((output) => output.executionAllowed === false && output.effectiveDecisionWeight === 0));
});

test('a prediction that cannot be persisted is failed closed and never counted as recorded', async () => {
  const histories = new Map([
    ['EURUSD', history('EURUSD', 1)],
    ['GBPUSD', history('GBPUSD', 1.1)],
    ['XAUUSD', history('XAUUSD', 1.3)]
  ]);
  const now = new Date(Date.UTC(2026, 0, 5) + 400 * 60_000);
  const predicted = (
    algorithm: 'diffusion_scenarios' | 'cross_asset_gnn' | 'candlestick_vision',
    payload: Record<string, unknown>
  ): SpecialistShadowStatus => ({
    ...specialistStatus(algorithm, 'predicted', []),
    symbol: payload.symbol,
    modelVersion: `${algorithm}-persist-test-${payload.symbol}`,
    modelType: `${algorithm}_5m`,
    timeframe: 'M1',
    timestamp: now.toISOString(),
    horizon: '5m',
    prediction: 1,
    confidence: 0.6,
    probabilities: { '-1': 0.2, '0': 0.2, '1': 0.6 },
    inputContract: {
      version: `${algorithm}-pit-input-v1`,
      contextLength: 64,
      horizon: 5,
      pointInTimeSafe: true
    },
    transactionCostReturn: 0.0001
  });
  const result = await runSpecialistShadow({
    history: async (symbol, _limit, startPosition = 0) => {
      const value = histories.get(symbol);
      return value ? { ...value, sourceStartPosition: startPosition } : null;
    },
    diffusion: async (payload) => predicted('diffusion_scenarios', payload),
    gnn: async (payload) => predicted('cross_asset_gnn', payload),
    vision: async (payload) => predicted('candlestick_vision', payload),
    decisionContract: async (symbol, timestamp, horizonMinutes) =>
      exactDecisionContract(symbol, timestamp, horizonMinutes as 5),
    record: async () => false,
    l2: async () => [],
    persist: async () => undefined,
    now: () => now
  }, {
    SPECIALIST_SHADOW_SYMBOLS: 'EURUSD,GBPUSD,XAUUSD'
  });
  assert.equal(result.summary.predicted, 0);
  assert.equal(result.summary.failed, 9);
  assert.equal(result.summary.predictionsRecorded, 0);
  assert.ok(result.outputs
    .filter((output) => output.algorithm !== 'tlob_lit')
    .every((output) => output.readiness.blockers.includes(
      'SPECIALIST_MODELPREDICTION_PERSIST_FAILED'
    )));
});

test('specialist prediction keeps heterogeneous feature lineage but exact first-passage decision contracts', () => {
  const timestamp = '2026-08-09T12:00:00.000Z';
  const output: SpecialistShadowStatus = {
    ...specialistStatus('candlestick_vision', 'predicted', []),
    symbol: 'XAUUSD',
    timeframe: 'M1',
    modelVersion: 'vision-v2',
    modelType: 'candlestick_tiny_vit_5m',
    architecture: 'causal_trainable_tiny_vit_raw_ohlcv_residual_v2',
    timestamp,
    horizon: '5m',
    prediction: 1,
    confidence: .7,
    probabilities: { '-1': .1, '0': .2, '1': .7 },
    artifactLineage: { modelChecksum: 'a'.repeat(64) },
    inputContract: {
      version: 'causal-candle-raster-tiny-vit-exact-first-passage-v2',
      contextLength: 64,
      horizon: 5,
      pointInTimeSafe: true
    },
    interpretability: {
      contractVersion: 'candlestick-vision-explanation-v1',
      causalExplanationOnly: true,
      promotionAuthority: false,
      namedPatterns: { hammer: 1, doji: 0 },
      sharpEpisodeResearch: {
        contractVersion: 'candlestick-vision-sharp-context-v1',
        status: 'active_episode',
        outcomeFieldsAreTargetOnly: true,
        historicalOutcomesUsedAtInference: false,
        executionAuthority: false,
        currentCausalDescriptor: { decisionTimestamp: timestamp, impulse: .8 },
        outcomeProbabilities: {
          continuation: .45, reversal: .2, trap: .15, stalled: .2
        }
      },
      timeBlockImportance: [.05, .05, .1, .1, .15, .15, .2, .2],
      mostAttendedTimeBlock: 7
    }
  };
  const body = buildSpecialistPredictionRecord(
    output,
    exactDecisionContract('XAUUSD', timestamp)
  ) as Record<string, any>;
  assert.equal(body.timestamp, timestamp);
  assert.equal(body.timeframe, 'M1');
  assert.equal(body.horizon, '5m');
  assert.equal(body.metadata.executionEligible, false);
  assert.equal(body.metadata.feedbackEligible, true);
  assert.equal(
    body.metadata.labelContractVersion,
    'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3'
  );
  assert.equal(body.metadata.fillPolicy, 'next_m1_open_after_decision_v1');
  assert.equal(
    body.metadata.costModelVersion,
    'spread_plus_max_25pct_spread_3pct_risk_v1'
  );
  assert.equal(body.metadata.feedbackMaturityAt, '2026-08-09T12:05:00.000Z');
  assert.equal(body.metadata.riskDistance, 1);
  assert.equal(
    body.metadata.estimator,
    'causal_trainable_tiny_vit_raw_ohlcv_residual_v2'
  );
  assert.equal(body.metadata.interpretability.namedPatterns.hammer, 1);
  assert.equal(body.metadata.interpretability.mostAttendedTimeBlock, 7);
  assert.equal(body.metadata.interpretability.promotionAuthority, false);
  assert.equal(
    body.metadata.visionSharpDecisionEvidence.contractVersion,
    'candlestick-vision-sharp-decision-probability-v1'
  );
  assert.equal(body.metadata.visionSharpDecisionEvidence.sharpProbability, .8);
  assert.notEqual(body.metadata.stateVersion, 'unified-market-v6');
  assert.notEqual(body.metadata.featureSetVersion, 'unified-market-v6');
  assert.equal(
    body.metadata.decisionContract.coordinatorFeatureStateClaimedByExpert,
    false
  );
  assert.throws(
    () => buildSpecialistPredictionRecord(
      output,
      exactDecisionContract('XAUUSD', '2026-08-09T12:01:00.000Z')
    ),
    /SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_INVALID/
  );
});

test('specialist history is truncated to the exact Unified event candle without future leakage', () => {
  const source = history('EURUSD', 1);
  const latestDecisionAt = Date.parse(source.timestamps.at(-1)!) + 60_000;
  const unifiedDecisionAt = new Date(latestDecisionAt - 2 * 60_000).toISOString();
  const contract = exactDecisionContract('EURUSD', unifiedDecisionAt);
  const aligned = alignSpecialistHistoryToDecisionContract(source, contract);
  assert.ok(aligned);
  assert.equal(
    aligned.timestamps.at(-1),
    new Date(Date.parse(unifiedDecisionAt) - 60_000).toISOString()
  );
  assert.equal(aligned.timestamps.length, source.timestamps.length - 2);
  assert.equal(aligned.closes.length, aligned.timestamps.length);
  assert.equal(aligned.sourceStartPosition, source.sourceStartPosition);
  assert.equal(
    alignSpecialistHistoryToDecisionContract(
      { ...source, symbol: 'GBPUSD' },
      contract
    ),
    null
  );
});

test('specialist cycle does not train or record when exact decision geometry is unavailable', async () => {
  const baseHistory = history('XAUUSD', 1.3);
  let modelCalls = 0;
  let recordCalls = 0;
  const result = await runSpecialistShadow({
    history: async (symbol, _limit, startPosition = 0) => ({
      ...baseHistory,
      symbol,
      sourceStartPosition: startPosition
    }),
    diffusion: async () => { modelCalls += 1; return specialistStatus('diffusion_scenarios', 'predicted', []); },
    gnn: async () => { modelCalls += 1; return specialistStatus('cross_asset_gnn', 'predicted', []); },
    vision: async () => { modelCalls += 1; return specialistStatus('candlestick_vision', 'predicted', []); },
    decisionContract: async () => null,
    record: async () => { recordCalls += 1; return true; },
    l2: async () => [],
    persist: async () => undefined,
    now: () => new Date('2026-01-05T06:40:00.000Z')
  }, { SPECIALIST_SHADOW_SYMBOLS: 'XAUUSD' });
  assert.equal(modelCalls, 0);
  assert.equal(recordCalls, 0);
  assert.equal(result.summary.predictionsRecorded, 0);
  assert.equal(result.summary.blocked, 4);
  assert.ok(result.outputs
    .filter((output) => output.algorithm !== 'tlob_lit')
    .every((output) => output.readiness.blockers.includes(
      'SPECIALIST_EXACT_FIRST_PASSAGE_DECISION_CONTRACT_UNAVAILABLE'
    )));
});

test('unchanged specialist inputs skip every repeated fit and locked-tail evaluation', async () => {
  const baseHistory = history('XAUUSD', 1.3);
  let previous: SpecialistShadowSnapshot | null = null;
  let modelCalls = 0;
  let recordCalls = 0;
  let now = new Date(Date.UTC(2026, 0, 5) + 400 * 60_000);
  const predicted = (
    algorithm: 'diffusion_scenarios' | 'cross_asset_gnn' | 'candlestick_vision',
    payload: Record<string, unknown>
  ): SpecialistShadowStatus => ({
    ...specialistStatus(algorithm, 'predicted', []),
    symbol: payload.symbol,
    modelVersion: `${algorithm}-unchanged-v1`,
    modelType: `${algorithm}_5m`,
    timeframe: 'M1',
    timestamp: now.toISOString(),
    horizon: '5m',
    prediction: 1,
    confidence: .6,
    probabilities: { '-1': .2, '0': .2, '1': .6 },
    inputContract: {
      version: `${algorithm}-pit-v1`,
      contextLength: 64,
      horizon: 5,
      pointInTimeSafe: true
    }
  });
  const dependencies = {
    history: async (symbol: string, _limit: number, startPosition = 0) => ({
      ...baseHistory,
      symbol,
      sourceStartPosition: startPosition
    }),
    diffusion: async (payload: Record<string, unknown>) => {
      modelCalls += 1;
      return predicted('diffusion_scenarios', payload);
    },
    gnn: async (payload: Record<string, unknown>) => {
      modelCalls += 1;
      return predicted('cross_asset_gnn', payload);
    },
    vision: async (payload: Record<string, unknown>) => {
      modelCalls += 1;
      return predicted('candlestick_vision', payload);
    },
    decisionContract: async (symbol: string, timestamp: string, horizonMinutes: number) =>
      exactDecisionContract(symbol, timestamp, horizonMinutes as 5),
    record: async () => { recordCalls += 1; return true; },
    l2: async () => [],
    previous: async () => previous,
    persist: async (snapshot: SpecialistShadowSnapshot) => { previous = snapshot; },
    now: () => now
  };
  const first = await runSpecialistShadow(dependencies, {
    SPECIALIST_SHADOW_SYMBOLS: 'XAUUSD',
    CODE_COMMIT: 'specialist-fingerprint-test-v1'
  });
  assert.equal(first.fit.action, 'fit');
  assert.equal(modelCalls, 3);
  assert.equal(recordCalls, 3);

  now = new Date(now.getTime() + 30_000);
  const second = await runSpecialistShadow(dependencies, {
    SPECIALIST_SHADOW_SYMBOLS: 'XAUUSD',
    CODE_COMMIT: 'specialist-fingerprint-test-v1'
  });
  assert.equal(second.fit.action, 'skipped_unchanged');
  assert.equal(second.fit.inputFingerprint, first.fit.inputFingerprint);
  assert.equal(second.summary.predictionsRecorded, 0);
  assert.equal(modelCalls, 3);
  assert.equal(recordCalls, 3);
});

test('current specialist duplicate remains unchanged and is not counted as newly recorded', async () => {
  const currentTimestamp = new Date(
    Date.UTC(2026, 0, 5) + 400 * 60_000
  ).toISOString();
  const modelVersion = 'diffusion-stable-current-v1';
  const source: SpecialistShadowStatus = {
    ...specialistStatus('diffusion_scenarios', 'predicted', []),
    symbol: 'EURUSD',
    modelVersion,
    modelType: 'diffusion_scenario_5m',
    architecture: 'conditional_ridge_denoiser_ddpm_cpu_dual_timescale_v2',
    timeframe: 'M1',
    timestamp: currentTimestamp,
    horizon: '5m',
    prediction: 1,
    confidence: .6,
    probabilities: { '-1': .2, '0': .2, '1': .6 },
    inputContract: {
      version: 'causal-return-ridge-ddpm-dual-timescale-v2',
      contextLength: 64,
      horizon: 5,
      pointInTimeSafe: true
    },
    portableArtifact: {
      contractVersion: 'diffusion-portable-ridge-ddpm-v1',
      contextLength: 64,
      artifactChecksum: 'a'.repeat(64)
    }
  };
  const previous: SpecialistShadowSnapshot = {
    schemaVersion: 'specialist-shadow-snapshot-v1',
    generatedAt: currentTimestamp,
    stage: 'research_shadow',
    executionAllowed: false,
    fit: {
      contractVersion: 'specialist-input-fingerprint-v1',
      inputFingerprint: 'b'.repeat(64),
      action: 'fit',
      reason: 'INPUT_CHANGED_OR_NO_CHECKPOINT',
      previousGeneratedAt: null
    },
    outputs: [source],
    summary: {
      predicted: 1,
      ready: 0,
      blocked: 0,
      failed: 0,
      predictionsRecorded: 1
    }
  };
  let inferenceCalls = 0;
  let recordCalls = 0;
  const result = await runSpecialistCurrentInference({
    history: async (symbol, _limit, startPosition = 0) => ({
      ...history(symbol, 1),
      sourceStartPosition: startPosition
    }),
    decisionContract: async (symbol, timestamp, horizonMinutes) =>
      exactDecisionContract(symbol, timestamp, horizonMinutes as 5),
    previous: async () => previous,
    infer: async (payload) => {
      inferenceCalls += 1;
      assert.equal(payload.operation, 'specialist_stable_inference_bundle');
      assert.equal(payload.now, currentTimestamp);
      assert.equal((payload.artifacts as unknown[]).length, 1);
      assert.equal((payload.assets as unknown[]).length, 3);
      const contracts = payload.decisionContracts as Record<string, SpecialistDecisionContract>;
      assert.equal(contracts.EURUSD?.timestamp, currentTimestamp);
      return [{
        ...specialistStatus('diffusion_scenarios', 'predicted', []),
        symbol: 'EURUSD',
        modelVersion,
        modelType: 'diffusion_scenario_5m',
        timeframe: 'M1',
        timestamp: currentTimestamp,
        horizon: '5m',
        prediction: 1,
        confidence: .65,
        probabilities: { '-1': .15, '0': .2, '1': .65 },
        inputContract: source.inputContract,
        stableInferenceContractVersion:
          'specialist-portable-artifact-current-m1-v1'
      }];
    },
    record: async (output, contract) => {
      recordCalls += 1;
      assert.equal(output.modelVersion, modelVersion);
      assert.equal(output.timestamp, contract.timestamp);
      return 'unchanged';
    },
    now: () => new Date(currentTimestamp)
  }, {
    SPECIALIST_SHADOW_SYMBOLS: 'EURUSD,GBPUSD,XAUUSD'
  });
  assert.equal(inferenceCalls, 1);
  assert.equal(recordCalls, 1);
  assert.equal(result.summary.artifacts, 1);
  assert.equal(result.summary.predicted, 1);
  assert.equal(result.summary.predictionsRecorded, 0);
  assert.equal(result.summary.predictionsUnchanged, 1);
  assert.equal(result.outputs[0]?.predictionPersistence, 'unchanged');
  assert.equal(result.outputs[0]?.modelVersion, modelVersion);
  assert.equal(result.executionAllowed, false);
});

test('current specialists use a slightly lagged real Unified row and remove newer MT5 bars', async () => {
  const sourceHistory = history('EURUSD', 1);
  const directClock = new Date(
    Date.parse(sourceHistory.timestamps.at(-1)!) + 60_000
  ).toISOString();
  const unifiedClock = new Date(
    Date.parse(directClock) - 2 * 60_000
  ).toISOString();
  const modelVersion = 'diffusion-stable-lagged-unified-v1';
  const source: SpecialistShadowStatus = {
    ...specialistStatus('diffusion_scenarios', 'predicted', []),
    symbol: 'EURUSD',
    modelVersion,
    modelType: 'diffusion_scenario_5m',
    architecture: 'conditional_ridge_denoiser_ddpm_cpu_dual_timescale_v2',
    timeframe: 'M1',
    timestamp: unifiedClock,
    horizon: '5m',
    prediction: 1,
    confidence: .6,
    probabilities: { '-1': .2, '0': .2, '1': .6 },
    inputContract: {
      version: 'causal-return-ridge-ddpm-dual-timescale-v2',
      contextLength: 64,
      horizon: 5,
      pointInTimeSafe: true
    },
    portableArtifact: {
      contractVersion: 'diffusion-portable-ridge-ddpm-v1',
      contextLength: 64,
      artifactChecksum: 'c'.repeat(64)
    }
  };
  const previous: SpecialistShadowSnapshot = {
    schemaVersion: 'specialist-shadow-snapshot-v1',
    generatedAt: unifiedClock,
    stage: 'research_shadow',
    executionAllowed: false,
    fit: {
      contractVersion: 'specialist-input-fingerprint-v1',
      inputFingerprint: 'd'.repeat(64),
      action: 'fit',
      reason: 'INPUT_CHANGED_OR_NO_CHECKPOINT',
      previousGeneratedAt: null
    },
    outputs: [source],
    summary: {
      predicted: 1,
      ready: 0,
      blocked: 0,
      failed: 0,
      predictionsRecorded: 1
    }
  };
  let contractCalls = 0;
  let recorded = 0;
  const result = await runSpecialistCurrentInference({
    history: async (_symbol, _limit, startPosition = 0) => ({
      ...sourceHistory,
      sourceStartPosition: startPosition
    }),
    decisionContract: async (symbol, requested, horizonMinutes) => {
      contractCalls += 1;
      assert.ok(Date.parse(requested) >= Date.parse(unifiedClock));
      return exactDecisionContract(symbol, unifiedClock, horizonMinutes as 5);
    },
    previous: async () => previous,
    infer: async (payload) => {
      const assets = payload.assets as SpecialistCandleHistory[];
      assert.equal(assets[0]?.timestamps.at(-1), new Date(
        Date.parse(unifiedClock) - 60_000
      ).toISOString());
      const contracts = payload.decisionContracts as Record<
        string,
        SpecialistDecisionContract
      >;
      assert.equal(contracts.EURUSD?.timestamp, unifiedClock);
      return [{
        ...source,
        timestamp: unifiedClock,
        confidence: .65,
        stableInferenceContractVersion:
          'specialist-portable-artifact-current-m1-v1'
      }];
    },
    record: async (output, contract) => {
      recorded += 1;
      assert.equal(output.timestamp, unifiedClock);
      assert.equal(contract.timestamp, unifiedClock);
      return true;
    },
    now: () => new Date(directClock)
  }, { SPECIALIST_SHADOW_SYMBOLS: 'EURUSD' });
  assert.equal(contractCalls, 1);
  assert.equal(recorded, 1);
  assert.equal(result.summary.predicted, 1);
  assert.equal(result.summary.predictionsRecorded, 1);
  assert.equal(result.summary.predictionsUnchanged, 0);
  assert.equal(result.executionAllowed, false);
});

test('current specialist inference stays idle when no quality-gated artifact exists', async () => {
  let inferenceCalls = 0;
  let recordCalls = 0;
  const result = await runSpecialistCurrentInference({
    history: async () => null,
    decisionContract: async () => null,
    previous: async () => null,
    infer: async () => { inferenceCalls += 1; return []; },
    record: async () => { recordCalls += 1; return true; },
    now: () => new Date('2026-08-09T12:00:00.000Z')
  });
  assert.equal(inferenceCalls, 0);
  assert.equal(recordCalls, 0);
  assert.equal(result.summary.artifacts, 0);
  assert.deepEqual(result.summary.reasons, [
    'SPECIALIST_PORTABLE_ARTIFACT_NOT_READY'
  ]);
  assert.equal(result.executionAllowed, false);
});
