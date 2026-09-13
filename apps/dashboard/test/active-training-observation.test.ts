import assert from 'node:assert/strict';
import test from 'node:test';
import { activeTrainingObservation } from '../lib/active-training-observation';

test('fresh running training is reported separately from completed history', () => {
  const observation = activeTrainingObservation({
    generatedAt: '2026-08-09T10:05:00.000Z',
    summary: {} as never,
    agents: [{
      id: 'unified_patchtst_challenger',
      label: 'PatchTST',
      role: 'research training',
      description: '',
      inputs: [],
      outputs: [],
      status: 'running',
      activityState: 'running',
      phase: 'head_5m_training',
      detail: 'Head 0/3 complete',
      progress: 0,
      startedAt: '2026-08-09T09:00:00.000Z',
      lastHeartbeatAt: '2026-08-09T10:04:59.000Z'
    }]
  });
  assert.equal(observation?.agentId, 'unified_patchtst_challenger');
  assert.equal(observation?.lastHeartbeatAt, '2026-08-09T10:04:59.000Z');
  assert.equal(observation?.progress, 0);
  assert.equal(
    observation?.progressSemantics,
    'worker_reported_task_progress_not_learning_percent'
  );
});

test('idle, completed or malformed heartbeats do not create active evidence', () => {
  const observation = activeTrainingObservation({
    generatedAt: '2026-08-09T10:05:00.000Z',
    summary: {} as never,
    agents: [{
      id: 'unified_neural_challenger',
      label: 'TabM',
      role: 'research training',
      description: '',
      inputs: [],
      outputs: [],
      status: 'healthy',
      activityState: 'idle',
      phase: 'quality_gate_rejected',
      detail: 'complete',
      lastHeartbeatAt: '2026-08-09T10:04:59.000Z',
      heartbeatState: 'stale',
      heartbeatAlive: false
    }]
  });
  assert.equal(observation, null);
});
