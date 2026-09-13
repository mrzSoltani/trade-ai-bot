import assert from 'node:assert/strict';
import test from 'node:test';
import { getUnifiedCurrentDecisionState } from '../src/unified-current-decision-state';

test('shared current-row cache reuses one exact dataset build across two 60-second cycles', async () => {
  const originalFetch = globalThis.fetch;
  const originalNow = Date.now;
  const originalTtl = process.env.UNIFIED_CURRENT_DECISION_CACHE_SECONDS;
  let nowMs = Date.parse('2026-08-10T12:02:00.000Z');
  let fetches = 0;
  Date.now = () => nowMs;
  process.env.UNIFIED_CURRENT_DECISION_CACHE_SECONDS = '120';
  globalThis.fetch = async () => {
    fetches += 1;
    await new Promise((resolve) => setTimeout(resolve, 5));
    // Model a slow cold build. Cache age must start here, not at request
    // creation, or the following 60-second cycle would rebuild it.
    nowMs += 80_000;
    return new Response(JSON.stringify({
      success: true,
      data: {
        datasetVersion: 'unified-market-v6-cache-test',
        featureNames: ['m1_return', 'm5_atr'],
        manifest: {
          manifestId: 'manifest-cache-test',
          stateVersion: 'unified-market-v6',
          featureSetVersion: 'unified-market-v6',
          labelContractVersion:
            'cost_adjusted_first_passage_next_open_min_2R_net_1R_net_v3',
          costModelVersion: 'spread_plus_max_25pct_spread_3pct_risk_v1',
          horizonMinutes: 5
        },
        rows: [{
          symbol: 'CACHE_TEST_X',
          timeframe: 'M1',
          timestamp: '2026-08-10T12:00:00.000Z',
          eventTime: '2026-08-10T11:59:00.000Z',
          availableTime: '2026-08-10T12:00:00.000Z',
          horizonMinutes: 5,
          stateVersion: 'unified-market-v6',
          features: [.001, .002],
          price: 100,
          riskDistance: 1,
          targetDistance: 2.1,
          transactionCost: .0001
        }]
      }
    }), {
      status: 200,
      headers: { 'content-type': 'application/json' }
    });
  };
  try {
    const [first, joined] = await Promise.all([
      getUnifiedCurrentDecisionState(
        'CACHE_TEST_X',
        5,
        '2026-08-10T12:02:00.000Z'
      ),
      getUnifiedCurrentDecisionState(
        'CACHE_TEST_X',
        5,
        '2026-08-10T12:02:00.000Z'
      )
    ]);
    assert.ok(first);
    assert.ok(joined);
    assert.equal(fetches, 1);
    assert.equal(first.timestamp, '2026-08-10T12:00:00.000Z');
    assert.deepEqual(first.features, [.001, .002]);
    assert.equal(first.datasetVersion, 'unified-market-v6-cache-test');
    assert.equal(first.manifestId, 'manifest-cache-test');
    assert.equal(first.fillPolicy, 'next_m1_open_after_decision_v1');
    assert.equal(first.feedbackMaturityAt, '2026-08-10T12:05:00.000Z');

    nowMs += 60_000;
    const secondCycle = await getUnifiedCurrentDecisionState(
      'CACHE_TEST_X',
      5,
      '2026-08-10T12:03:00.000Z'
    );
    assert.ok(secondCycle);
    assert.equal(fetches, 1);

    const beforeRealRow = await getUnifiedCurrentDecisionState(
      'CACHE_TEST_X',
      5,
      '2026-08-10T11:59:00.000Z'
    );
    assert.equal(beforeRealRow, null);
    assert.equal(fetches, 1);
  } finally {
    globalThis.fetch = originalFetch;
    Date.now = originalNow;
    if (originalTtl === undefined) {
      delete process.env.UNIFIED_CURRENT_DECISION_CACHE_SECONDS;
    } else {
      process.env.UNIFIED_CURRENT_DECISION_CACHE_SECONDS = originalTtl;
    }
  }
});
