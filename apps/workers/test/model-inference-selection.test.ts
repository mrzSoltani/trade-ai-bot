import test from 'node:test';
import assert from 'node:assert/strict';
import { selectPeriodicInferenceModel, type ModelVersion } from '../src/model-inference';

const model = (modelVersion: string, status: string): ModelVersion => ({
  modelVersion,
  modelType: 'technical_direction_model',
  featureSet: ['rsi'],
  status
});

test('periodic inference keeps an approved model executable when a newer trained shadow exists', () => {
  const shadow = model('newer-trained', 'trained');
  const executable = model('older-approved', 'approved');

  assert.equal(selectPeriodicInferenceModel(shadow, executable), executable);
});

test('periodic inference falls back to shadow when no executable model exists', () => {
  const shadow = model('trained-only', 'trained');

  assert.equal(selectPeriodicInferenceModel(shadow, null), shadow);
  assert.equal(selectPeriodicInferenceModel(null, null), null);
});
