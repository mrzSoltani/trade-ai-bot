import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isNeuralChallenger,
  neuralChallengerName,
  recordedEpochCurves
} from '../lib/neural-challenger';

test('recognizes TabM from either algorithm or canonical architecture metadata', () => {
  assert.equal(isNeuralChallenger({ algorithm: 'tabm' }), true);
  assert.equal(isNeuralChallenger({ architecture: 'neural_tabm_v1' }), true);
  assert.equal(isNeuralChallenger({ algorithm: 'lightgbm' }), false);
});

test('does not invent a neural challenger when identity metadata is absent', () => {
  assert.equal(isNeuralChallenger(null), false);
  assert.equal(isNeuralChallenger({}), false);
});

test('recognizes the temporal CNN integration contract as a causal TCN challenger', () => {
  const model = { algorithm: 'temporal_cnn', architecture: 'causal_tcn_v1' };

  assert.equal(isNeuralChallenger(model), true);
  assert.equal(neuralChallengerName(model), 'Causal TCN sequence classifier');
});

test('PatchTST-lite requires canonical architecture metadata', () => {
  assert.equal(isNeuralChallenger({ algorithm: 'patchtst_lite_v1' }), false);
  assert.equal(isNeuralChallenger({ architecture: 'patchtst_lite_v1' }), true);
  assert.equal(neuralChallengerName({ architecture: 'patchtst_lite_v1' }), 'PatchTST-lite sequence classifier');
});

test('dashboard charts only finite recorded epoch curves', () => {
  assert.deepEqual(recordedEpochCurves({
    train_loss: [1, .8, .6],
    invalid_loss: [1, Number.NaN],
    empty_loss: []
  }), [['train_loss', [1, .8, .6]]]);
});
