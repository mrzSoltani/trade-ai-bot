import assert from 'node:assert/strict';
import test from 'node:test';
import {
  mergeAgentUpdate,
  type AgentUpdate
} from '../src/agent-heartbeat';

test('a new lifecycle clears terminal metrics from the previous run', () => {
  const previous: AgentUpdate = {
    agentId: 'foundation_model',
    status: 'healthy',
    phase: 'idle',
    detail: 'completed',
    error: '',
    pid: 10,
    metrics: { symbols: 4, predicted: 4, skipped: 0, failed: 0 }
  };

  const running = mergeAgentUpdate(previous, 'foundation_model', {
    status: 'running',
    phase: 'shadow_forecast'
  }, 11);

  assert.deepEqual(running.metrics, {});
  assert.equal(running.runId, '');
  assert.equal(running.error, '');
  assert.equal(running.pid, 10);
});

test('a current lifecycle can publish its new run id immediately', () => {
  const running = mergeAgentUpdate({
    agentId: 'unified_neural_challenger',
    status: 'healthy',
    runId: 'old-bundle'
  }, 'unified_neural_challenger', {
    status: 'running',
    phase: 'training_head_5m',
    runId: 'new-bundle-5m'
  });

  assert.equal(running.runId, 'new-bundle-5m');
});

test('an error without current metrics never retains successful counters', () => {
  const previous: AgentUpdate = {
    agentId: 'foundation_model',
    status: 'healthy',
    phase: 'idle',
    detail: 'completed',
    metrics: { symbols: 4, predicted: 4, skipped: 0, failed: 0 }
  };

  const failed = mergeAgentUpdate(previous, 'foundation_model', {
    status: 'error',
    phase: 'failed',
    error: 'FOUNDATION_MODEL_CLI_null'
  }, 11);

  assert.deepEqual(failed.metrics, {});
  assert.equal(failed.detail, 'FOUNDATION_MODEL_CLI_null');
  assert.equal(failed.error, 'FOUNDATION_MODEL_CLI_null');
});

test('explicit current-run failure metrics are preserved', () => {
  const failed = mergeAgentUpdate(undefined, 'foundation_model', {
    status: 'error',
    phase: 'failed',
    error: 'FOUNDATION_MODEL_CLI_null',
    metrics: { symbols: 4, predicted: 0, skipped: 0, failed: 4 }
  }, 11);

  assert.deepEqual(failed.metrics, {
    symbols: 4,
    predicted: 0,
    skipped: 0,
    failed: 4
  });
});
