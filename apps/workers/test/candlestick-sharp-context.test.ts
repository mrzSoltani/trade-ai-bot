import assert from 'node:assert/strict';
import test from 'node:test';
import {
  attachHistoricalOpinions,
  analyzeCandlestickSharpContext,
  candlestickSharpChecksum,
  detectCandlestickSharpTail,
  mineCandlestickSharpContext,
  parseHistoricalOpinionEnvelope,
  type SharpCandleWindow,
  type SharpUnifiedSupervision
} from '../src/candlestick-sharp-context';

test('sharp checksum matches Python sort_keys even with numeric probability keys', () => {
  assert.equal(candlestickSharpChecksum({
    z: { '1': .7, '-1': .1, '0': .2 },
    a: [1, -0, true, 'x']
  }), 'b08950b1b514c16082532479fe7bde8de02d3d373c42f69c0ea7f807175c3cc3');
});

const fixture = (): {
  window: SharpCandleWindow;
  supervision: SharpUnifiedSupervision;
} => {
  const start = Date.UTC(2026, 0, 5);
  const count = 96;
  const timestamps = Array.from({ length: count }, (_, index) =>
    new Date(start + index * 60_000).toISOString());
  const opens = Array(count).fill(100);
  const closes = Array.from({ length: count }, (_, index) => index % 2 ? 100.05 : 99.95);
  const highs = Array(count).fill(100.5);
  const lows = Array(count).fill(99.5);
  const volumes = Array(count).fill(100);
  // The first threshold crossing is exactly the two-bar impulse ending at 70.
  opens[69] = 100;
  closes[69] = 100.8;
  highs[69] = 100.85;
  lows[69] = 99.95;
  opens[70] = 100.8;
  closes[70] = 101.6;
  highs[70] = 101.65;
  lows[70] = 100.75;
  volumes[69] = 180;
  volumes[70] = 220;
  // Five post-decision bars: continuation reaches +0.75 prior ATR first.
  opens[71] = 101.6;
  closes[71] = 102.2;
  highs[71] = 102.5;
  lows[71] = 101.5;
  for (let index = 72; index <= 75; index += 1) {
    opens[index] = closes[index - 1]!;
    closes[index] = 102.1 + (index % 2 ? .02 : -.02);
    highs[index] = Math.max(opens[index]!, closes[index]!) + .15;
    lows[index] = Math.min(opens[index]!, closes[index]!) - .15;
  }
  const featureNames = Array.from({ length: 242 }, (_, index) => `f_${index}`);
  const sourceWindowId = 'XAUUSD:m1:start_pos:0';
  const supervision: SharpUnifiedSupervision = {
    trainingSymbol: 'XAUUSD',
    stateVersion: 'unified-market-v7',
    featureSetVersion: 'unified-market-v7',
    featureCount: 242,
    featureNames,
    datasetVersion: 'dataset-xau-v7',
    manifestId: 'manifest-xau-v7',
    labelContractVersion: 'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
    fillPolicy: 'next_m1_open_after_decision_v1',
    costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
    horizonMinutes: 5,
    rows: Array.from({ length: count - 6 }, (_, index) => {
      const decisionIndex = index + 1;
      return {
        sourceWindowId,
        unifiedSourceWindowId: `unified-xau-${decisionIndex}`,
        sourceWindowTemporalRole: 'historical_replay' as const,
        decisionTimestamp: new Date(start + (decisionIndex + 1) * 60_000).toISOString(),
        labelMaturityAt: new Date(start + (decisionIndex + 6) * 60_000).toISOString(),
        labelDirection: 1 as const,
        longReturn: .001,
        shortReturn: -.001,
        transactionCost: .0001,
        riskDistance: 1,
        targetDistance: 2.1,
        minimumRiskReward: 2,
        price: 100,
        features: Array(242).fill(0)
      };
    })
  };
  return {
    window: {
      symbol: 'XAUUSD', sourceStartPosition: 0, timestamps,
      opens, highs, lows, closes, tickVolumes: volumes
    },
    supervision
  };
};

test('sharp detector uses only the prior reference and fires once on the first crossing', () => {
  const { window } = fixture();
  const descriptor = detectCandlestickSharpTail(
    window.opens.slice(7, 71), window.highs.slice(7, 71),
    window.lows.slice(7, 71), window.closes.slice(7, 71),
    window.tickVolumes.slice(7, 71)
  );
  assert.ok(descriptor);
  assert.equal(descriptor.direction, 'up');
  assert.equal(descriptor.consecutiveBars, 2);
  assert.equal(descriptor.breakoutPrior20, true);
  assert.equal(detectCandlestickSharpTail(
    window.opens.slice(8, 72), window.highs.slice(8, 72),
    window.lows.slice(8, 72), window.closes.slice(8, 72),
    window.tickVolumes.slice(8, 72)
  ), null);
});

test('sharp efficiency may exceed one when causal displacement includes an inter-candle gap', () => {
  const { window } = fixture();
  window.opens[70] = 101.1;
  window.closes[70] = 101.9;
  window.highs[70] = 101.95;
  window.lows[70] = 101.05;
  const descriptor = detectCandlestickSharpTail(
    window.opens.slice(7, 71), window.highs.slice(7, 71),
    window.lows.slice(7, 71), window.closes.slice(7, 71),
    window.tickVolumes.slice(7, 71)
  );
  assert.ok(descriptor);
  assert.ok(descriptor.efficiency > 1);
  assert.ok(Number.isFinite(descriptor.efficiency));
});

test('sharp context joins exact 242-feature Unified state and labels only matured future outcome', () => {
  const { window, supervision } = fixture();
  const context = mineCandlestickSharpContext('XAUUSD', [window], supervision);
  assert.equal(context.rows.length, 1);
  const row = context.rows[0]!;
  assert.equal(row.direction, 'up');
  assert.equal(row.outcome, 'continuation');
  assert.equal(row.firstPassage, 'continuation');
  assert.equal(row.unifiedContext.featureCount, 242);
  assert.equal(row.unifiedContext.features.length, 242);
  assert.equal(row.unifiedContext.datasetVersion, 'dataset-xau-v7');
  assert.equal(row.availableAt, row.decisionTimestamp);
  assert.equal(Date.parse(row.outcomeMaturityAt), Date.parse(row.decisionTimestamp) + 5 * 60_000);
  const { contextChecksum: _checksum, ...payload } = context;
  assert.equal(context.contextChecksum, candlestickSharpChecksum(payload));
});

test('future candles alter only the matured outcome, never the causal event descriptor', () => {
  const original = fixture();
  const reversed = fixture();
  const end = 70;
  for (let index = 71; index <= 75; index += 1) {
    reversed.window.highs[index] = 101.7;
    reversed.window.lows[index] = index === 71 ? 100.5 : 100.7;
    reversed.window.closes[index] = 100.8;
  }
  const first = mineCandlestickSharpContext('XAUUSD', [original.window], original.supervision).rows[0]!;
  const second = mineCandlestickSharpContext('XAUUSD', [reversed.window], reversed.supervision).rows[0]!;
  assert.equal(first.eventStartTimestamp, second.eventStartTimestamp);
  assert.equal(first.displacementAtr, second.displacementAtr);
  assert.equal(first.aggregateBodyAtr, second.aggregateBodyAtr);
  assert.equal(first.outcome, 'continuation');
  assert.equal(second.outcome, 'trap');
  assert.equal(end, 70);
});

test('a gap between decision and maturity is rejected instead of bridged', () => {
  const { window, supervision } = fixture();
  window.timestamps[73] = new Date(Date.parse(window.timestamps[73]!) + 60_000).toISOString();
  const context = mineCandlestickSharpContext('XAUUSD', [window], supervision);
  assert.equal(context.rows.length, 0);
});

test('historical opinions remain association-only when persisted after decision', () => {
  const { window, supervision } = fixture();
  const context = mineCandlestickSharpContext('XAUUSD', [window], supervision);
  const decisionTimestamp = context.rows[0]!.decisionTimestamp;
  const raw = {
    contractVersion: 'historical-prequential-shadow-opinions-v1',
    pointInTimeSafe: true,
    complete: true,
    executionAuthority: false,
    query: { symbol: 'XAUUSD', timeframe: 'M1', timestamps: [decisionTimestamp] },
    events: [{
      decisionTimestamp,
      status: 'available',
      opinions: [{
        availableAt: new Date(Date.parse(decisionTimestamp) + 2_000).toISOString(),
        processingDelayMs: 2_000,
        sourceRole: 'research_shadow',
        modelVersion: 'vision-xau-v1', modelType: 'unified_market_5m',
        algorithm: 'tabm', architecture: 'tabm', horizon: '5m',
        prediction: 1, confidence: .7,
        probabilities: { '-1': .1, '0': .2, '1': .7 },
        lineage: {
          stateVersion: 'unified-market-v7', featureSetVersion: 'unified-market-v7',
          labelContractVersion: 'label-v1', fillPolicy: 'next-open-v1',
          costModelVersion: 'cost-v1', bundleId: 'bundle-xau', source: 'shadow',
          modelStatus: 'rejected'
        },
        researchOnly: true, feedbackEligible: true, executionEligible: false
      }]
    }]
  };
  const parsed = parseHistoricalOpinionEnvelope(raw, 'XAUUSD', [decisionTimestamp]);
  assert.equal(parsed.events[0]!.opinions[0]!.associationOnly, true);
  assert.equal(parsed.events[0]!.opinions[0]!.decisionAvailable, false);
  const attached = attachHistoricalOpinions(context, [parsed], 1);
  assert.equal(attached.rows[0]!.sameTimeOpinions.length, 1);
  assert.equal(attached.opinionCoverage.joinedAfterDecisionWithin60s, 1);
  assert.equal(attached.executionAuthority, false);
});

test('context research reports only time-stable observational feature associations', () => {
  const { window, supervision } = fixture();
  const base = mineCandlestickSharpContext('XAUUSD', [window], supervision).rows[0]!;
  const rows = Array.from({ length: 40 }, (_, index) => {
    const continuation = index % 2 === 0;
    const at = new Date(Date.UTC(2026, 0, 1) + index * 6 * 60 * 60_000).toISOString();
    return {
      ...base,
      decisionTimestamp: at,
      availableAt: at,
      outcomeMaturityAt: new Date(Date.parse(at) + 5 * 60_000).toISOString(),
      outcome: continuation ? 'continuation' as const : 'trap' as const,
      unifiedContext: {
        ...base.unifiedContext,
        features: [continuation ? 2 : -2, ...Array(241).fill(0)]
      }
    };
  });
  const result = analyzeCandlestickSharpContext(rows, supervision.featureNames);
  assert.equal(result.status, 'evaluated');
  assert.equal(result.topStableFeatures[0]?.feature, 'f_0');
  assert.equal(result.topStableFeatures[0]?.association, 'higher_with_continuation');
  assert.equal(result.observationalOnly, true);
  assert.equal(result.causalEffectClaimed, false);
  assert.equal(result.automaticFeatureOrExecutionMutation, false);
});
