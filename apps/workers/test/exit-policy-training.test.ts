import assert from 'node:assert/strict';
import test from 'node:test';
import {
  fetchExitPolicyDataset,
  selectExitPolicyTrainingSymbol
} from '../src/exit-policy-training';

test('exit policy rotates one exact symbol per training turn', () => {
  const symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'XAUUSD', 'DJIUSD'];
  assert.equal(selectExitPolicyTrainingSymbol(symbols), 'EURUSD');
  assert.equal(selectExitPolicyTrainingSymbol(symbols, 'EURUSD'), 'GBPUSD');
  assert.equal(selectExitPolicyTrainingSymbol(symbols, 'DJIUSD'), 'EURUSD');
});

test('exit policy refuses an empty estimator universe', () => {
  assert.throws(
    () => selectExitPolicyTrainingSymbol([], null),
    /EXIT_POLICY_TRAINING_SYMBOLS_EMPTY/
  );
});

test('exit policy fetch binds the requested symbol and rejects mixed lineage', async () => {
  const originalFetch = globalThis.fetch;
  let requestedUrl = '';
  try {
    globalThis.fetch = (async (input: string | URL | Request) => {
      requestedUrl = String(input);
      return new Response(JSON.stringify({
        success: true,
        data: {
          ready: true,
          trainingSymbol: 'EURUSD',
          trainingScopeContractVersion: 'single-symbol-exit-policy-v1',
          featureNames: ['current_r'],
          datasetVersion: 'exit-policy-v7-eurusd-test',
          stateVersion: 'exit-policy-state-v6',
          labelContractVersion: 'interval_extreme_first_passage_giveback_vs_recovery_5bar_v4',
          costModelVersion: 'source_specific_executable_quote_and_estimated_net_liquidation_v4',
          distinctPositions: 1,
          reasons: [],
          rows: [{
            observationId: 'o1',
            positionId: 'p1',
            symbol: 'EURUSD',
            timestamp: '2026-08-13T00:05:00.000Z',
            stateTimestamp: '2026-08-13T00:04:00.000Z',
            barIndex: 1,
            features: [.2],
            label: 1,
            returnValue: .1,
            transactionCost: 0
          }]
        }
      }), { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch;
    const dataset = await fetchExitPolicyDataset(5_000, 'eurusd');
    assert.equal(dataset.trainingSymbol, 'EURUSD');
    assert.match(requestedUrl, /symbol=EURUSD/);

    globalThis.fetch = (async () => new Response(JSON.stringify({
      success: true,
      data: {
        ready: true,
        trainingSymbol: 'EURUSD',
        trainingScopeContractVersion: 'single-symbol-exit-policy-v1',
        featureNames: ['current_r'],
        rows: [{
          observationId: 'o2', positionId: 'p2', symbol: 'XAUUSD',
          timestamp: '2026-08-13T00:05:00.000Z',
          stateTimestamp: '2026-08-13T00:04:00.000Z', barIndex: 1,
          features: [.2], label: -1, returnValue: -.1, transactionCost: 0
        }]
      }
    }), { status: 200 })) as typeof fetch;
    await assert.rejects(
      () => fetchExitPolicyDataset(5_000, 'EURUSD'),
      /EXIT_POLICY_SINGLE_SYMBOL_DATASET_CONTRACT_MISMATCH/
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
