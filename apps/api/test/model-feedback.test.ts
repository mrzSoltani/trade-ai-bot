import 'reflect-metadata';
import test from 'node:test';
import assert from 'node:assert/strict';
import { ModelRegistryService } from '../src/models/model-registry.module';
import { evaluateFirstPassageFeedback } from '../src/models/first-passage-feedback';

test('labels a mature prediction from exact entry and exit candles with transaction costs', async () => {
  const predictionAt = new Date(Date.now() - (2 * 60 * 60 * 1_000));
  predictionAt.setUTCSeconds(0, 0);
  const entryAt = new Date(predictionAt.getTime() - (15 * 60 * 1_000));
  const exitAt = new Date(predictionAt.getTime() + (45 * 60 * 1_000));
  const prediction = {
    _id: 'prediction-1',
    modelVersion: 'model-1',
    modelType: 'technical_direction_model',
    symbol: 'EURUSD',
    timeframe: 'M15',
    timestamp: predictionAt,
    horizon: '1h',
    prediction: 1,
    confidence: .7,
    metadata: { edgeReturn: .001 }
  };
  let realizedOutcome: Record<string, unknown> | undefined;
  const predictions = {
    find: () => ({
      sort: () => ({
        limit: () => ({
          lean: async () => [prediction]
        })
      })
    }),
    updateOne: async (_filter: unknown, update: { $set?: { realizedOutcome?: Record<string, unknown> } }) => {
      realizedOutcome = update.$set?.realizedOutcome;
      return { modifiedCount: 1 };
    },
    aggregate: () => ({ exec: async () => [] })
  };
  const candles = {
    findOne: (query: { timestamp: Date }) => ({
      lean: async () => query.timestamp.getTime() === entryAt.getTime()
        ? { close: 100 }
        : query.timestamp.getTime() === exitAt.getTime()
          ? { close: 100.2 }
          : null
    })
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    candles as never,
    {} as never,
    {} as never
  );

  const result = await service.labelMaturePredictions(10);

  assert.equal(result.labeled, 1);
  assert.equal(realizedOutcome?.status, 'labeled');
  assert.equal(realizedOutcome?.actualDirection, 1);
  assert.equal(realizedOutcome?.correct, true);
  assert.equal(
    realizedOutcome?.feedbackContractVersion,
    'close_to_close_directional_feedback_v1'
  );
  assert.ok(Math.abs(Number(realizedOutcome?.rawReturn) - .002) < 1e-12);
  assert.ok(Math.abs(Number(realizedOutcome?.directionalReturn) - .001) < 1e-12);
  assert.equal((realizedOutcome?.entryTimestamp as Date).getTime(), entryAt.getTime());
  assert.equal((realizedOutcome?.exitTimestamp as Date).getTime(), exitAt.getTime());
});

test('unified next-open feedback starts at the executable candle open', async () => {
  const predictionAt = new Date(Date.now() - (2 * 60 * 60 * 1_000));
  predictionAt.setUTCSeconds(0, 0);
  const entryAt = new Date(predictionAt);
  const horizonAt = new Date(predictionAt.getTime() + (5 * 60 * 1_000));
  const prediction = {
    _id: 'prediction-unified-next-open',
    modelVersion: 'unified-5m',
    modelType: 'unified_market_5m',
    symbol: 'EURUSD',
    timeframe: 'M1',
    timestamp: predictionAt,
    horizon: '5m',
    prediction: 1,
    confidence: .8,
    metadata: {
      fillPolicy: 'next_m1_open_after_decision_v1',
      labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      decisionPrice: 99,
      riskDistance: 1,
      minimumRiskReward: 2,
      transactionCost: .001
    }
  };
  let realizedOutcome: Record<string, unknown> | undefined;
  const predictions = {
    find: () => ({
      sort: () => ({
        limit: () => ({
          lean: async () => [prediction]
        })
      })
    }),
    updateOne: async (_filter: unknown, update: { $set?: { realizedOutcome?: Record<string, unknown> } }) => {
      realizedOutcome = update.$set?.realizedOutcome;
      return { modifiedCount: 1 };
    },
    aggregate: () => ({ exec: async () => [] })
  };
  const futureBars = [
    { timestamp: new Date(predictionAt.getTime()), open: 100, high: 100.2, low: 99.8, close: 100.1 },
    { timestamp: new Date(predictionAt.getTime() + 60_000), open: 100.1, high: 100.3, low: 99.9, close: 100.2 },
    { timestamp: new Date(predictionAt.getTime() + 120_000), open: 100.2, high: 100.4, low: 100, close: 100.3 },
    { timestamp: new Date(predictionAt.getTime() + 180_000), open: 100.3, high: 100.5, low: 100.1, close: 100.4 },
    { timestamp: new Date(predictionAt.getTime() + 240_000), open: 100.4, high: 100.6, low: 100.2, close: 100.5 }
  ];
  const candles = {
    find: () => ({
      sort: () => ({
        limit: () => ({
          lean: async () => futureBars
        })
      })
    }),
    findOne: (query: { timestamp: Date }) => ({
      lean: async () => futureBars.find(
        (bar) => bar.timestamp.getTime() === query.timestamp.getTime()
      ) ?? null
    })
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    candles as never,
    {} as never,
    {} as never
  );

  const result = await service.labelMaturePredictions(10);

  assert.equal(result.labeled, 1);
  assert.equal((realizedOutcome?.entryTimestamp as Date).getTime(), entryAt.getTime());
  assert.equal((realizedOutcome?.exitTimestamp as Date).getTime(), horizonAt.getTime());
  assert.equal(realizedOutcome?.feedbackContractVersion, 'cost_adjusted_first_passage_feedback_v1');
  assert.equal(realizedOutcome?.barrierOutcome, 'horizon');
  assert.equal(realizedOutcome?.actualDirection, 0);
  assert.equal(realizedOutcome?.correct, false);
  assert.ok(Math.abs(Number(realizedOutcome?.rawReturn) - .005) < 1e-12);
  assert.ok(Math.abs(Number(realizedOutcome?.directionalReturn) - .004) < 1e-12);
});

test('first-passage feedback uses the cost-aware target and does not subtract costs twice', () => {
  const predictionTimestampMs = Date.parse('2026-07-28T12:00:00.000Z');
  const evaluated = evaluateFirstPassageFeedback({
    predictionTimestampMs,
    timeframeMs: 60_000,
    horizonBars: 2,
    decisionPrice: 100,
    riskDistance: 1,
    transactionCostReturn: .001,
    minimumRiskReward: 2,
    predictedDirection: 1,
    futureBars: [
      {
        timestamp: new Date(predictionTimestampMs),
        open: 100,
        high: 102.4,
        low: 99.5,
        close: 102.3
      },
      {
        timestamp: new Date(predictionTimestampMs + 60_000),
        open: 102.3,
        high: 102.5,
        low: 102.1,
        close: 102.4
      }
    ]
  });

  assert.equal(evaluated.ok, true);
  if (!evaluated.ok) return;
  assert.equal(evaluated.value.actualDirection, 1);
  assert.equal(evaluated.value.barrierOutcome, 'long_target');
  assert.ok(Math.abs(evaluated.value.targetDistance - 2.3) < 1e-12);
  assert.ok(Math.abs(evaluated.value.directionalReturn - .022) < 1e-12);
});

test('first-passage feedback fails closed when future candles are not contiguous', () => {
  const predictionTimestampMs = Date.parse('2026-07-28T12:00:00.000Z');
  const evaluated = evaluateFirstPassageFeedback({
    predictionTimestampMs,
    timeframeMs: 60_000,
    horizonBars: 2,
    decisionPrice: 100,
    riskDistance: 1,
    transactionCostReturn: 0,
    minimumRiskReward: 2,
    predictedDirection: 1,
    futureBars: [
      { timestamp: new Date(predictionTimestampMs), open: 100, high: 101, low: 99.5, close: 100.5 },
      { timestamp: new Date(predictionTimestampMs + 120_000), open: 100.5, high: 101, low: 100, close: 100.6 }
    ]
  });

  assert.deepEqual(evaluated, {
    ok: false,
    reason: 'NON_CONTIGUOUS_FUTURE_PATH'
  });
});

test('recoverable missing-candle feedback rotates the queue instead of starving newer predictions', async () => {
  const predictionAt = new Date(Date.now() - (2 * 60 * 60 * 1_000));
  predictionAt.setUTCSeconds(0, 0);
  const prediction = {
    _id: 'prediction-retry',
    modelVersion: 'unified-5m',
    modelType: 'unified_market_5m',
    symbol: 'EURUSD',
    timeframe: 'M1',
    timestamp: predictionAt,
    horizon: '5m',
    prediction: 1,
    metadata: {
      fillPolicy: 'next_m1_open_after_decision_v1',
      labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      decisionPrice: 1,
      riskDistance: .001,
      minimumRiskReward: 2
    }
  };
  let sortContract: Record<string, number> | null = null;
  let retryUpdate: Record<string, any> | null = null;
  const predictions = {
    find: () => ({
      sort: (value: Record<string, number>) => {
        sortContract = value;
        return { limit: () => ({ lean: async () => [prediction] }) };
      }
    }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      retryUpdate = update;
      return { modifiedCount: 1 };
    },
    aggregate: () => ({ exec: async () => [] })
  };
  const candles = {
    find: () => ({ sort: () => ({ limit: () => ({ lean: async () => [] }) }) })
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    candles as never,
    {} as never,
    {} as never
  );

  const result = await service.labelMaturePredictions(10) as Record<string, number>;

  assert.deepEqual(sortContract, { feedbackAttemptedAt: 1, timestamp: 1, _id: 1 });
  assert.equal(result.labeled, 0);
  assert.equal(result.deferredForRetry, 1);
  assert.ok(retryUpdate?.$set?.feedbackAttemptedAt instanceof Date);
  assert.ok(retryUpdate?.$set?.feedbackNextAttemptAt instanceof Date);
  assert.ok(
    retryUpdate.$set.feedbackNextAttemptAt.getTime()
      > retryUpdate.$set.feedbackAttemptedAt.getTime()
  );
  assert.equal(retryUpdate?.$inc?.feedbackAttemptCount, 1);
});

test('permanent missing paths are terminally excluded after the bounded repair window', async () => {
  const predictionAt = new Date(Date.now() - (9 * 24 * 60 * 60 * 1_000));
  predictionAt.setUTCSeconds(0, 0);
  const prediction = {
    _id: 'prediction-terminal-gap',
    modelVersion: 'unified-5m',
    modelType: 'unified_market_5m',
    symbol: 'EURUSD',
    timeframe: 'M1',
    timestamp: predictionAt,
    horizon: '5m',
    prediction: 1,
    feedbackAttemptCount: 24,
    metadata: {
      fillPolicy: 'next_m1_open_after_decision_v1',
      labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
      decisionPrice: 1,
      riskDistance: .001,
      minimumRiskReward: 2
    }
  };
  let terminalUpdate: Record<string, any> | null = null;
  let aggregateCalls = 0;
  const predictions = {
    find: () => ({
      sort: () => ({ limit: () => ({ lean: async () => [prediction] }) })
    }),
    updateOne: async (_filter: unknown, update: Record<string, any>) => {
      terminalUpdate = update;
      return { modifiedCount: 1 };
    },
    aggregate: () => ({
      exec: async () => {
        aggregateCalls += 1;
        return [];
      }
    })
  };
  const candles = {
    find: () => ({ sort: () => ({ limit: () => ({ lean: async () => [] }) }) })
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    candles as never,
    {} as never,
    {} as never
  );

  const result = await service.labelMaturePredictions(10) as Record<string, any>;

  assert.equal(result.excluded, 1);
  assert.equal(result.terminalMissingCandle, 1);
  assert.equal(result.deferredForRetry, 0);
  assert.equal(result.summary, null);
  assert.equal(result.summaryDeferred, true);
  assert.equal(aggregateCalls, 0);
  assert.equal(
    terminalUpdate?.$set?.realizedOutcome?.reason,
    'UNRECOVERABLE_INCOMPLETE_FUTURE_PATH_AFTER_RETRY_WINDOW'
  );
  assert.equal(terminalUpdate?.$unset?.feedbackNextAttemptAt, 1);
});

test('unfiltered feedback summary is cached between unchanged polling cycles', async () => {
  let aggregateCalls = 0;
  const pipelines: Array<Array<Record<string, unknown>>> = [];
  const predictions = {
    aggregate: (pipeline: Array<Record<string, unknown>>) => ({
      exec: async () => {
        aggregateCalls += 1;
        pipelines.push(pipeline);
        return [];
      }
    })
  };
  const versions = {
    find: () => ({ lean: async () => [] })
  };
  const service = new ModelRegistryService(
    versions as never,
    {} as never,
    predictions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const first = await service.feedbackSummary();
  const second = await service.feedbackSummary();

  assert.equal(aggregateCalls, 2);
  assert.deepEqual(second, first);
  const group = pipelines[0].find((stage) => '$group' in stage)?.$group as
    | Record<string, unknown>
    | undefined;
  assert.ok(group);
  const causalFreshness = JSON.stringify(group.lastEvidenceAt);
  assert.match(causalFreshness, /labelEndTimestamp/);
  assert.match(causalFreshness, /exitTimestamp/);
  assert.match(causalFreshness, /timestamp/);
  assert.doesNotMatch(causalFreshness, /labeledAt/);
  assert.ok(group.weekIndependentDecisionKeys);
  assert.ok(group.weekIndependentDayKeys);
});

test('compact feedback summary uses one bounded facet and caches dashboard polling', async () => {
  let aggregateCalls = 0;
  let observedPipeline: Array<Record<string, unknown>> = [];
  const predictions = {
    aggregate: (pipeline: Array<Record<string, unknown>>) => ({
      exec: async () => {
        aggregateCalls += 1;
        observedPipeline = pipeline;
        return [{
          overall: [{
            models: 60,
            labeledPredictions: 1_000,
            activePredictions: 100,
            correctPredictions: 700,
            activeCorrectPredictions: 55,
            confidenceSum: 600,
            netDirectionalReturn: .1
          }],
          models: [{
            _id: { modelVersion: 'latest-v1', modelType: 'unified_market_5m' },
            labeledPredictions: 50,
            activePredictions: 10,
            correctPredictions: 35,
            activeCorrectPredictions: 6,
            confidenceSum: 30,
            netDirectionalReturn: .02,
            lastLabeledAt: new Date('2026-08-05T12:00:00.000Z')
          }]
        }];
      }
    })
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const first = await service.compactFeedbackSummary(undefined, undefined, 24);
  const cached = await service.compactFeedbackSummary(undefined, undefined, 24);

  assert.equal(aggregateCalls, 1);
  assert.equal(cached, first);
  assert.equal(first.compact, true);
  assert.equal(first.modelsTotal, 60);
  assert.equal(first.modelsReturned, 1);
  assert.equal((first.overall as Record<string, unknown>).activeHitRate, .55);
  const facet = observedPipeline.find((stage) => '$facet' in stage)?.$facet as
    | Record<string, Array<Record<string, unknown>>>
    | undefined;
  assert.ok(facet);
  assert.deepEqual(facet.models.at(-1), { $limit: 24 });
  assert.equal(JSON.stringify(observedPipeline).includes('IndependentDecisionKeys'), false);
});

test('routing feedback keeps exact per-version models and caches symbol-safe expert evidence', async () => {
  let aggregateCalls = 0;
  const predictions = {
    aggregate: () => ({
      exec: async () => {
        aggregateCalls += 1;
        return [];
      }
    })
  };
  const versions = { find: () => ({ lean: async () => [] }) };
  const service = new ModelRegistryService(
    versions as never,
    {} as never,
    predictions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );

  const first = await service.routingFeedbackSummary();
  const cached = await service.routingFeedbackSummary();

  assert.equal(aggregateCalls, 2);
  assert.equal(first, cached);
  assert.equal(first.routing, true);
  assert.deepEqual(first.experts, []);
  assert.deepEqual(first.models, []);
});

test('coordinator opinions query is exact-event, bounded and fail-closed', async () => {
  const timestamp = '2026-08-09T12:00:00.000Z';
  let observedQuery: Record<string, unknown> | null = null;
  const valid = {
    modelVersion: 'tabm-v1',
    modelType: 'unified_market_5m',
    symbol: 'XAUUSD',
    timeframe: 'M1',
    timestamp: new Date(timestamp),
    horizon: '5m',
    prediction: 1,
    probabilityUp: .70,
    probabilityDown: .10,
    probabilityNoTrade: .20,
    metadata: {
      algorithm: 'tabm',
      architecture: 'neural_tabm_v1',
      stateVersion: 'unified-market-v6',
      featureSetVersion: 'features-v1',
      labelContractVersion: 'label-v3',
      fillPolicy: 'next_m1_open_after_decision_v1',
      costModelVersion: 'cost-v1',
      bundleId: 'bundle-v1',
      source: 'unified_tabm_candidate_shadow',
      modelStatus: 'rejected',
      researchOnly: true,
      feedbackEligible: true,
      executionEligible: false
    }
  };
  const predictions = {
    find: (query: Record<string, unknown>) => {
      observedQuery = query;
      return {
        select: () => ({
          sort: () => ({
            limit: () => ({
              lean: async () => [
                valid,
                { ...valid, modelVersion: 'missing-state', metadata: {
                  ...valid.metadata, stateVersion: undefined
                } },
                { ...valid, modelVersion: 'missing-feature-lineage', metadata: {
                  ...valid.metadata, featureSetVersion: undefined
                } }
              ]
            })
          })
        })
      };
    }
  };
  const service = new ModelRegistryService(
    {} as never,
    {} as never,
    predictions as never,
    {} as never,
    {} as never,
    {} as never,
    {} as never
  );
  const result = await service.coordinatorExpertOpinions('xauusd', timestamp) as Record<string, any>;
  assert.equal(result.contractVersion, 'exact-current-shadow-expert-opinions-v1');
  assert.equal(result.opinions.length, 1);
  assert.equal(result.opinions[0].probabilityUp, .70);
  assert.deepEqual(result.opinions[0].probabilities, { '-1': .10, '0': .20, '1': .70 });
  assert.equal(result.opinions[0].metadata.executionEligible, false);
  assert.equal(observedQuery?.symbol, 'XAUUSD');
  assert.equal(observedQuery?.timeframe, 'M1');
  assert.deepEqual(observedQuery?.horizon, { $in: ['5m', '15m', '30m'] });
  assert.equal((observedQuery?.timestamp as Date).toISOString(), timestamp);
});

test('historical prequential opinions expose only exact immutable Shadow rows available in the decision window', async () => {
  const timestamp = '2026-08-09T12:00:00.000Z';
  const missingTimestamp = '2026-08-09T12:01:00.000Z';
  let observedQuery: Record<string, any> | null = null;
  const base = {
    modelVersion: 'tabm-shadow-v1', modelType: 'unified_market_5m', symbol: 'XAUUSD',
    timeframe: 'M1', timestamp: new Date(timestamp), horizon: '5m', prediction: 1,
    probabilityUp: .7, probabilityDown: .1, probabilityNoTrade: .2, confidence: .7,
    metadata: {
      algorithm: 'tabm', architecture: 'neural_tabm_v1', stateVersion: 'unified-market-v7',
      featureSetVersion: 'unified-market-v7', labelContractVersion: 'label-v3',
      fillPolicy: 'next_m1_open_after_decision_v1', costModelVersion: 'cost-v1',
      bundleId: 'bundle-v1', source: 'unified_tabm_candidate_shadow', modelStatus: 'rejected',
      researchOnly: true, feedbackEligible: true, executionEligible: false,
      visionSharpDecisionEvidence: {
        contractVersion: 'candlestick-vision-sharp-decision-probability-v1',
        decisionTimestamp: timestamp,
        modelVersion: 'tabm-shadow-v1',
        sharpProbability: .61,
        trapProbability: .17
      }
    }
  };
  const predictions = {
    find: (query: Record<string, any>) => {
      observedQuery = query;
      return { select: () => ({ sort: () => ({ limit: () => ({ lean: async () => [
        { ...base, createdAt: new Date('2026-08-09T12:00:20.000Z') },
        { ...base, modelVersion: 'coordinator-v1', createdAt: new Date('2026-08-09T12:00:30.000Z'), metadata: {
          ...base.metadata, researchOnly: false, executionEligible: true,
          source: 'unified_candidate_demo'
        } },
        // A late historical insert cannot masquerade as an opinion available at the event.
        { ...base, modelVersion: 'late-v1', createdAt: new Date('2026-08-09T12:01:10.000Z') }
      ] }) }) }) };
    }
  };
  const service = new ModelRegistryService(
    {} as never, {} as never, predictions as never, {} as never,
    {} as never, {} as never, {} as never
  );
  const result = await service.historicalPrequentialShadowOpinions(
    'xauusd', [missingTimestamp, timestamp, timestamp]
  ) as Record<string, any>;
  assert.equal(result.contractVersion, 'historical-prequential-shadow-opinions-v1');
  assert.equal(result.pointInTimeSafe, true);
  assert.equal(result.reconstructionAllowed, false);
  assert.equal(result.realizedOutcomeIncluded, false);
  assert.deepEqual(result.coverage, {
    requestedEvents: 2, availableEvents: 1, missingEvents: 1, opinions: 2,
    researchShadow: 1, coordinatorReference: 1,
    decisionAvailable: 0, joinedAfterDecisionWithin60s: 2
  });
  assert.equal(result.events[0].decisionTimestamp, timestamp);
  assert.equal(result.events[0].opinions[0].availableAt, '2026-08-09T12:00:20.000Z');
  assert.equal(result.events[0].opinions[0].processingDelayMs, 20_000);
  assert.equal(result.events[0].opinions[0].sourceRole, 'research_shadow');
  assert.equal(result.events[0].opinions[0].executionEligible, false);
  assert.equal(
    result.events[0].opinions[0].visionSharpDecisionEvidence.contractVersion,
    'candlestick-vision-sharp-decision-probability-v1'
  );
  assert.equal(result.events[0].opinions[1].sourceRole, 'coordinator_reference');
  assert.equal(result.events[0].opinions[1].executionEligible, true);
  assert.equal(result.events[1].decisionTimestamp, missingTimestamp);
  assert.equal(result.events[1].status, 'missing');
  assert.equal(observedQuery?.symbol, 'XAUUSD');
  assert.equal(observedQuery?.['metadata.feedbackEligible'], true);
  assert.equal(observedQuery?.timestamp.$in.length, 2);
});
