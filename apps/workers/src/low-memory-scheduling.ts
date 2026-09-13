export const neuralResearchLanes = [
  { id: 'tabm', taskName: 'neural_tabm_training' },
  { id: 'temporal_cnn', taskName: 'neural_tcn_training' },
  { id: 'patchtst', taskName: 'neural_patchtst_training' },
  { id: 'causal_ssm', taskName: 'neural_causal_ssm_training' }
] as const;

export type NeuralResearchLane = (typeof neuralResearchLanes)[number];
export type NeuralResearchLaneId = NeuralResearchLane['id'];

/**
 * Select one neural lane per scheduler tick. Each lane owns a distinct queue
 * key, so repeated timer ticks coalesce per model without collapsing the other
 * challengers into one multi-hour task.
 */
export function nextNeuralResearchLane(index: number): {
  lane: NeuralResearchLane;
  nextIndex: number;
} {
  const normalized = Number.isFinite(index)
    ? ((Math.trunc(index) % neuralResearchLanes.length) + neuralResearchLanes.length)
      % neuralResearchLanes.length
    : 0;
  return {
    lane: neuralResearchLanes[normalized],
    nextIndex: (normalized + 1) % neuralResearchLanes.length
  };
}

/**
 * Give operational due-checks time to enter the shared serialized queue after
 * a process restart. The heavy scheduler is priority-aware only while work is
 * pending; it cannot safely preempt a neural fit that has already started.
 */
export function neuralResearchStartupDelayMilliseconds(
  environment: NodeJS.ProcessEnv = process.env
): number {
  const parsed = Number.parseInt(
    environment.NEURAL_RESEARCH_STARTUP_DELAY_SECONDS ?? '300',
    10
  );
  const seconds = Number.isFinite(parsed) && parsed > 0 ? parsed : 300;
  return Math.max(240, Math.min(900, seconds)) * 1_000;
}

/** Current neural opinions must be available on the same one-minute clock. */
export function neuralShadowInferenceIntervalMilliseconds(
  environment: NodeJS.ProcessEnv = process.env
): number {
  const parsed = Number.parseInt(
    environment.UNIFIED_NEURAL_SHADOW_INFERENCE_INTERVAL_SECONDS ?? '60',
    10
  );
  const seconds = Number.isFinite(parsed) && parsed > 0 ? parsed : 60;
  return Math.max(60, seconds) * 1_000;
}

const serializedResearchTasks = new Set([
  'research_training',
  'impulse_precursor_training',
  'neural_challenger_training',
  'sequence_challenger_training',
  ...neuralResearchLanes.map((lane) => lane.taskName),
  'news_language_training',
  'exit_policy_training',
  'foundation_inference',
  'foundation_historical_evaluation',
  'specialist_shadow',
  'fast_scalp_training',
  'rl_training',
  // The census itself is page-bounded, but serializing each small slice with
  // dataset builders avoids competing Mongo scans while a neural dataset is
  // being materialized. It never shares the neural training mutex/checkpoint.
  'fast_opportunity_census',
  'market_data_gap_repair',
  'market_data_deep_backfill'
]);

/** Resolve the heavy-research queue independently from live-service startup. */
export function heavyResearchSerializationEnabled(
  environment: NodeJS.ProcessEnv = process.env
): boolean {
  const lowMemoryMode = String(environment.LOW_MEMORY_MODE ?? 'true').toLowerCase() === 'true';
  return String(
    environment.SERIALIZE_HEAVY_RESEARCH ?? lowMemoryMode
  ).toLowerCase() === 'true';
}

/**
 * Heavy research is serialized without pausing the live lifecycle. Market
 * sync, marking/inference, feedback, news and calendar polling remain timely
 * while a multi-hour neural fit runs.
 */
export function isLowMemorySerializedTask(name: string): boolean {
  return name.startsWith('control:') || serializedResearchTasks.has(name);
}
