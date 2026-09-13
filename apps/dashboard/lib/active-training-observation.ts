import type { LiveAgent, LiveAgents } from './api';

export type ActiveTrainingObservation = {
  state: 'running';
  agentId: string;
  label: string;
  phase: string;
  detail: string;
  runId: string | null;
  startedAt: string | null;
  lastHeartbeatAt: string;
  progress: number | null;
  progressSemantics: 'worker_reported_task_progress_not_learning_percent';
};

const validIso = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? new Date(timestamp).toISOString() : null;
};

const isTrainingAgent = (agent: LiveAgent): boolean =>
  /training|challenger|exit_policy_learning|specialist_shadow/.test(agent.id);

/**
 * Select a real, currently running training heartbeat. Completed-run series
 * remain separate: a fresh heartbeat is activity evidence, not a completed
 * quality result and never an invented epoch percentage.
 */
export function activeTrainingObservation(
  liveAgents: LiveAgents | null | undefined
): ActiveTrainingObservation | null {
  const candidates = (liveAgents?.agents ?? []).flatMap((agent) => {
    if (
      !isTrainingAgent(agent)
      || (agent.status !== 'running' && agent.activityState !== 'running')
      || agent.heartbeatState === 'stale'
      || agent.heartbeatState === 'offline'
      || agent.heartbeatAlive === false
    ) return [];
    const heartbeat = validIso(agent.lastHeartbeatAt ?? agent.updatedAt);
    if (!heartbeat) return [];
    const progress = typeof agent.progress === 'number'
      && Number.isFinite(agent.progress)
      && agent.progress >= 0
      && agent.progress <= 100
      ? agent.progress
      : null;
    return [{
      state: 'running' as const,
      agentId: agent.id,
      label: agent.label,
      phase: agent.phase,
      detail: agent.detail,
      runId: typeof agent.runId === 'string' && agent.runId.length > 0
        ? agent.runId
        : null,
      startedAt: validIso(agent.startedAt),
      lastHeartbeatAt: heartbeat,
      progress,
      progressSemantics: 'worker_reported_task_progress_not_learning_percent' as const
    }];
  });
  return candidates.sort(
    (left, right) => Date.parse(right.lastHeartbeatAt) - Date.parse(left.lastHeartbeatAt)
  )[0] ?? null;
}
