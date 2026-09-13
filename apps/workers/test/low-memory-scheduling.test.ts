import assert from 'node:assert/strict';
import test from 'node:test';
import {
  heavyResearchSerializationEnabled,
  isLowMemorySerializedTask,
  neuralResearchStartupDelayMilliseconds,
  neuralShadowInferenceIntervalMilliseconds,
  neuralResearchLanes,
  nextNeuralResearchLane
} from '../src/low-memory-scheduling';

test('neural research startup grace lets operational due-checks queue first', () => {
  assert.equal(neuralResearchStartupDelayMilliseconds({}), 300_000);
  assert.equal(neuralResearchStartupDelayMilliseconds({
    NEURAL_RESEARCH_STARTUP_DELAY_SECONDS: '420'
  }), 420_000);
  assert.equal(neuralResearchStartupDelayMilliseconds({
    NEURAL_RESEARCH_STARTUP_DELAY_SECONDS: '5'
  }), 240_000);
  assert.equal(neuralResearchStartupDelayMilliseconds({
    NEURAL_RESEARCH_STARTUP_DELAY_SECONDS: '5000'
  }), 900_000);
  assert.equal(neuralResearchStartupDelayMilliseconds({
    NEURAL_RESEARCH_STARTUP_DELAY_SECONDS: 'invalid'
  }), 300_000);
});

test('neural shadow inference honors the one-minute configured boundary', () => {
  assert.equal(neuralShadowInferenceIntervalMilliseconds({}), 60_000);
  assert.equal(neuralShadowInferenceIntervalMilliseconds({
    UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS: '60'
  }), 60_000);
  assert.equal(neuralShadowInferenceIntervalMilliseconds({
    UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS: '15'
  }), 60_000);
  assert.equal(neuralShadowInferenceIntervalMilliseconds({
    UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS: '120'
  }), 120_000);
  assert.equal(neuralShadowInferenceIntervalMilliseconds({
    UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS: 'invalid'
  }), 60_000);
});

test('balanced host runs live services concurrently but keeps heavy research serialized', () => {
  assert.equal(heavyResearchSerializationEnabled({
    LOW_MEMORY_MODE: 'false',
    SERIALIZE_HEAVY_RESEARCH: 'true'
  }), true);
  assert.equal(heavyResearchSerializationEnabled({
    LOW_MEMORY_MODE: 'false',
    SERIALIZE_HEAVY_RESEARCH: 'false'
  }), false);
  assert.equal(heavyResearchSerializationEnabled({ LOW_MEMORY_MODE: 'true' }), true);
});

test('low-memory mode serializes heavy research jobs', () => {
  for (const task of [
    'research_training',
    'neural_challenger_training',
    'sequence_challenger_training',
    'news_language_training',
    'exit_policy_training',
    'foundation_inference',
    'specialist_shadow',
    'market_data_gap_repair',
    'market_data_deep_backfill',
    'fast_scalp_training',
    'rl_training',
    'control:manual-training'
  ]) {
    assert.equal(isLowMemorySerializedTask(task), true, task);
  }
});

test('market and position lifecycle keep running during long neural training', () => {
  for (const task of [
    'market_sync',
    'unified_market_inference',
    'model_feedback',
    'news_collect',
    'economic_calendar_collect',
    'rl_demo_trader',
    'model_inference'
  ]) {
    assert.equal(isLowMemorySerializedTask(task), false, task);
  }
});

test('neural challengers have independent serialized keys and rotate fairly', () => {
  assert.equal(new Set(neuralResearchLanes.map((lane) => lane.taskName)).size, 4);
  for (const lane of neuralResearchLanes) {
    assert.equal(isLowMemorySerializedTask(lane.taskName), true, lane.taskName);
  }

  const visited: string[] = [];
  let index = 0;
  for (let attempt = 0; attempt < neuralResearchLanes.length + 1; attempt += 1) {
    const selected = nextNeuralResearchLane(index);
    visited.push(selected.lane.id);
    index = selected.nextIndex;
  }
  assert.deepEqual(visited, [
    'tabm',
    'temporal_cnn',
    'patchtst',
    'causal_ssm',
    'tabm'
  ]);
});
