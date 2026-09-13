import assert from 'node:assert/strict';
import test from 'node:test';
import { AgentMonitorService } from '../src/agents/agents.module';

const delay = (milliseconds: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, milliseconds));

test('agent summary separates heartbeat health, activation, activity, and superseded lanes', () => {
  const monitor = new AgentMonitorService();
  monitor.heartbeat({
    agentId: 'orchestrator',
    status: 'running',
    phase: 'scheduling'
  });
  monitor.heartbeat({
    agentId: 'unified_market_inference',
    status: 'waiting',
    phase: 'waiting_for_approved_bundle'
  });
  monitor.heartbeat({
    agentId: 'fast_scalp_training',
    status: 'disabled',
    phase: 'legacy_lane_locked'
  });
  monitor.heartbeat({
    agentId: 'foundation_model',
    status: 'disabled',
    phase: 'disabled_by_config'
  });

  const snapshot = monitor.status();
  const legacy = snapshot.agents.find((agent) => agent.id === 'fast_scalp_training');
  const optional = snapshot.agents.find((agent) => agent.id === 'foundation_model');

  assert.equal(snapshot.summary.heartbeatAlive, 4);
  assert.equal(snapshot.summary.online, 4, 'legacy online alias must mean a fresh heartbeat, not activation');
  assert.equal(snapshot.summary.running, 1);
  assert.equal(snapshot.summary.waiting, 1);
  assert.equal(snapshot.summary.superseded, 1);
  assert.equal(snapshot.summary.disabledByConfig, 1);
  assert.equal(snapshot.summary.enabled, snapshot.summary.total - 2);
  assert.equal(legacy?.heartbeatState, 'alive');
  assert.equal(legacy?.activationState, 'superseded');
  assert.equal(legacy?.enabled, false);
  assert.equal(legacy?.supersededBy, 'unified_market_inference');
  assert.equal(optional?.heartbeatState, 'alive');
  assert.equal(optional?.activationState, 'disabled_by_config');
});

test('finishedAt changes only when a running task actually finishes', async () => {
  const monitor = new AgentMonitorService();
  const scheduled = monitor.heartbeat({
    agentId: 'unified_market_training',
    status: 'waiting',
    phase: 'scheduled'
  });
  assert.equal(scheduled.finishedAt, null, 'an idle heartbeat is not a completed run');

  const running = monitor.heartbeat({
    agentId: 'unified_market_training',
    status: 'running',
    phase: 'training',
    runId: 'run-1'
  });
  assert.ok(running.startedAt);
  assert.equal(running.finishedAt, null);

  await delay(5);
  const finished = monitor.heartbeat({
    agentId: 'unified_market_training',
    status: 'healthy',
    phase: 'completed',
    runId: 'run-1'
  });
  assert.ok(finished.finishedAt);

  await delay(5);
  const repeated = monitor.heartbeat({
    agentId: 'unified_market_training',
    status: 'healthy',
    phase: 'completed',
    runId: 'run-1'
  });
  assert.equal(repeated.finishedAt, finished.finishedAt, 'repeated snapshots must not rewrite task completion time');

  await delay(5);
  const nextRun = monitor.heartbeat({
    agentId: 'unified_market_training',
    status: 'running',
    phase: 'training',
    runId: 'run-2'
  });
  assert.equal(nextRun.finishedAt, null);
  assert.notEqual(nextRun.startedAt, running.startedAt);
});
