export type AgentProgressInput = {
  metrics?: Record<string, string | number | boolean>;
  startedAt?: string | null;
};

export type HeadLevelProgress = {
  completedHeads: number;
  totalHeads: number;
  completionPercent: number;
};

const nonNegativeInteger = (value: unknown): number | null =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null;

/**
 * The outer bar remains head-level. New sequence fits additionally expose
 * exact fold/seed/epoch progress in metrics; old in-flight fits do not.
 */
export function headLevelProgress(agent: AgentProgressInput): HeadLevelProgress | null {
  const completedHeads = nonNegativeInteger(agent.metrics?.completedHeads);
  const totalHeads = nonNegativeInteger(agent.metrics?.totalHeads);
  if (completedHeads === null || totalHeads === null || totalHeads <= 0 || completedHeads > totalHeads) return null;
  return {
    completedHeads,
    totalHeads,
    completionPercent: completedHeads / totalHeads * 100
  };
}

export function recordedRuntimeSeconds(startedAt: unknown, nowMs: number): number | null {
  if (typeof startedAt !== 'string' || !Number.isFinite(nowMs)) return null;
  const startMs = new Date(startedAt).getTime();
  if (!Number.isFinite(startMs) || startMs > nowMs) return null;
  return Math.floor((nowMs - startMs) / 1_000);
}
