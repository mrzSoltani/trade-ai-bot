import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fetchMatureDemoExperiences } from './demo-experience';
import {
  fetchUnifiedMarketDataset,
  isUnifiedDatasetBuildTimeout,
  isUnifiedDatasetTransportFailure,
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION
} from './unified-market-training';
import {
  UNIFIED_RL_ACTION_CONTRACT_VERSION,
  UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
  UNIFIED_RL_POLICY_CONTRACT_VERSION,
  UNIFIED_RL_REWARD_CONTRACT_VERSION,
  UNIFIED_RL_TEMPORAL_SPLIT_CONTRACT_VERSION,
  unifiedRlFeatureSetHash
} from './unified-rl-critic';
import {
  isTrainingDeferredError,
  postLongRunningTrainingJson,
  trainingDeferredDetail
} from './training-http';

type RlTrainingResponse = { run_id?: string; policy_version?: string; status?: 'evaluated' | 'rejected'; metrics?: Record<string, number>; artifact_path?: string | null };

export function rlDatasetFailureDisposition(error: unknown): {
  deferred: boolean;
  detail: string;
} {
  if (!isUnifiedDatasetTransportFailure(error)) {
    return {
      deferred: false,
      detail: error instanceof Error ? error.message : 'RL_TRAINING_ERROR'
    };
  }
  return {
    deferred: true,
    detail: `UNIFIED_RL_DATASET_BUILD_DEFERRED:${
      isUnifiedDatasetBuildTimeout(error) ? 'TIMEOUT' : 'TRANSPORT'
    }`
  };
}

type OfflineRlTrainingResponse = {
  run_id?: string;
  policy_version?: string;
  status?: 'evaluated' | 'rejected' | 'blocked';
  detail?: string;
  metrics?: Record<string, number>;
  readiness?: Record<string, unknown>;
  grpo_readiness?: Record<string, unknown>;
  artifact_path?: string | null;
};

type OfflineRlPrediction = {
  policy_version: string;
  algorithm: 'discrete-cql-terminal-v1';
  action: 0 | 1 | 2;
  action_name: 'hold' | 'target_long' | 'target_short';
  confidence: number;
  probabilities: Record<'hold' | 'target_long' | 'target_short', number>;
  q_values: Record<string, number>;
  status: 'evaluated' | 'rejected';
  research_only: true;
  shadow_only: true;
  execution_allowed: false;
};

export type RlTrainingResult = {
  component: 'rl_policy';
  status: 'evaluated' | 'rejected' | 'skipped' | 'failed';
  detail: string;
  samples?: number;
  version?: string;
  metrics?: Record<string, number>;
  offline?: {
    status: 'evaluated' | 'rejected' | 'blocked' | 'failed';
    detail: string;
    version?: string;
    readiness?: Record<string, unknown>;
    grpoReadiness?: Record<string, unknown>;
    predictionRecorded?: boolean;
  };
};

const UNIFIED_RL_FIT_FINGERPRINT_CONTRACT =
  'unified-rl-dataset-config-mature-replay-v2';

const truthy = (name: string, fallback = false): boolean =>
  (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const rlBase = (): string => (process.env.RL_LAB_URL ?? 'http://localhost:5005').replace(/\/$/, '');
const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const internalSecret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
export const OFFLINE_RL_TRANSITION_CONTRACT_VERSION =
  'pit-terminal-demo-trade-transition-v1';
export const OFFLINE_RL_ACTION_CONTRACT_VERSION =
  'directional-three-hold-zero-v1';
export const OFFLINE_RL_MODEL_TYPE = 'offline_cql_shadow';
export const UNIFIED_RL_TEMPORAL_EPISODE_CONTRACT_VERSION =
  'source-window-and-exact-m1-contiguity-v1';
const demoReplayLimit = (): number => Math.max(0, Math.min(5_000, Number.parseInt(process.env.RL_DEMO_REPLAY_LIMIT ?? '1000', 10) || 1000));
const trainingTimeoutMs = (): number => Math.max(
  300_000,
  Math.min(
    7_200_000,
    (Number.parseInt(process.env.RL_TRAINING_TIMEOUT_SECONDS ?? '3600', 10) || 3_600) * 1_000
  )
);

export type UnifiedRlTrainingDataset = Awaited<
  ReturnType<typeof fetchUnifiedMarketDataset>
>;
export type MatureUnifiedExperience = Awaited<
  ReturnType<typeof fetchMatureDemoExperiences>
>[number];

export type UnifiedRlExitAwareDemoReward = {
  baseReward: number;
  shapedReward: number;
  riskReturnPerR: number;
  givebackPenaltyReturn: number;
  adversePenaltyReturn: number;
  holdingTimePenaltyReturn: number;
  fastProfitBonusReturn: number;
  exitOutcomeAvailable: boolean;
};

export type UnifiedRlDemoOutcomeClass =
  | 'fast_profitable'
  | 'entry_correct_exit_failure'
  | 'slow_no_opportunity'
  | 'other_mature'
  | 'unknown_path';

export type UnifiedRlTemporalEpisodes = {
  contractVersion: typeof UNIFIED_RL_TEMPORAL_EPISODE_CONTRACT_VERSION;
  episodeIds: string[];
  nextIsContiguous: boolean[];
  episodes: number;
  continuousTransitions: number;
  brokenTransitions: number;
};

/**
 * Turn sampled historical windows into explicit RL episodes.
 *
 * A transition is tradable only when two adjacent rows belong to the same
 * immutable source window and their decision clocks are exactly one M1 step
 * apart. This prevents PPO from receiving a fictitious return across a
 * weekend, outage, or two distant replay windows.
 */
export function unifiedRlTemporalEpisodes(
  rows: readonly Pick<
    UnifiedRlTrainingDataset['rows'][number],
    'timestamp' | 'symbol' | 'sourceWindowId'
  >[]
): UnifiedRlTemporalEpisodes {
  const nextIsContiguous = rows.map((row, index) => {
    const next = rows[index + 1];
    if (!next || !row.sourceWindowId || !next.sourceWindowId) return false;
    const currentTime = Date.parse(row.timestamp);
    const nextTime = Date.parse(next.timestamp);
    return row.symbol === next.symbol
      && row.sourceWindowId === next.sourceWindowId
      && Number.isFinite(currentTime)
      && Number.isFinite(nextTime)
      && nextTime - currentTime === 60_000;
  });
  const episodeIds: string[] = [];
  let segment = 0;
  rows.forEach((row, index) => {
    if (index > 0 && !nextIsContiguous[index - 1]) segment += 1;
    episodeIds.push(`${row.sourceWindowId || 'missing-window'}:segment:${segment}`);
  });
  const continuousTransitions = nextIsContiguous.filter(Boolean).length;
  const episodes = rows.length
    ? 1 + nextIsContiguous.slice(0, -1).filter((value) => !value).length
    : 0;
  return {
    contractVersion: UNIFIED_RL_TEMPORAL_EPISODE_CONTRACT_VERSION,
    episodeIds,
    nextIsContiguous,
    episodes,
    continuousTransitions,
    brokenTransitions: Math.max(0, rows.length - 1 - continuousTransitions)
  };
}

const bounded = (value: number, minimum: number, maximum: number): number =>
  Number.isFinite(value) ? Math.max(minimum, Math.min(maximum, value)) : minimum;

/**
 * Add closed-position path quality to the mature Demo warm-start reward.
 *
 * The main PPO environment remains governed by net-return/dd/turnover-v1.
 * This detail contract only shapes already-mature Demo labels: excessive
 * peak-to-exit giveback and adverse excursion make an otherwise weak entry
 * less attractive. R-path values are converted back to return units so they
 * can never be mixed dimensionally with rewardReturn.
 */
export function unifiedRlExitAwareDemoReward(
  experience: Pick<
    MatureUnifiedExperience,
    | 'rewardReturn'
    | 'entryPrice'
    | 'stopLoss'
    | 'rMultiple'
    | 'maxAdverseR'
    | 'peakToExitGivebackR'
    | 'barsHeld'
  >
): UnifiedRlExitAwareDemoReward {
  const baseReward = Number.isFinite(experience.rewardReturn)
    ? experience.rewardReturn ?? 0
    : 0;
  const realizedR = Number.isFinite(experience.rMultiple)
    ? experience.rMultiple ?? 0
    : 0;
  const ratioRiskReturn = Math.abs(realizedR) >= .05
    ? Math.abs(baseReward / realizedR)
    : 0;
  const stopRiskReturn = Number.isFinite(experience.entryPrice)
    && experience.entryPrice > 0
    && Number.isFinite(experience.stopLoss)
    && (experience.stopLoss ?? 0) > 0
    ? Math.abs(experience.entryPrice - (experience.stopLoss ?? 0)) / experience.entryPrice
    : 0;
  // Prefer the realized R conversion: Trade.stopLoss may already contain a
  // trailed stop at close rather than the original risk stop.
  const riskReturnPerR = bounded(
    ratioRiskReturn > 0 ? ratioRiskReturn : stopRiskReturn,
    0,
    .05
  );
  const givebackR = bounded(experience.peakToExitGivebackR ?? 0, 0, 20);
  const adverseR = bounded(Math.max(0, -(experience.maxAdverseR ?? 0)), 0, 20);
  const exitOutcomeAvailable = riskReturnPerR > 0
    && (Number.isFinite(experience.peakToExitGivebackR)
      || Number.isFinite(experience.maxAdverseR));
  const givebackPenaltyReturn = exitOutcomeAvailable
    ? riskReturnPerR * givebackR * .25
    : 0;
  const adversePenaltyReturn = exitOutcomeAvailable
    ? riskReturnPerR * adverseR * .10
    : 0;
  const barsHeld = Number.isFinite(experience.barsHeld)
    ? Math.max(0, Math.trunc(experience.barsHeld ?? 0))
    : null;
  // A small holding-cost term favours setups that realize their edge quickly,
  // without erasing a valid direction merely because exit management failed.
  // The action target below remains responsible for entry-vs-exit attribution.
  const holdingTimePenaltyReturn = exitOutcomeAvailable && barsHeld !== null
    ? riskReturnPerR * Math.min(.25, Math.max(0, barsHeld - 5) * .01)
    : 0;
  const fastProfitBonusReturn = exitOutcomeAvailable
    && barsHeld !== null
    && barsHeld <= 3
    && realizedR > 0
    ? riskReturnPerR * Math.min(.10, realizedR * .05)
    : 0;
  return {
    baseReward,
    shapedReward: bounded(
      baseReward
        - givebackPenaltyReturn
        - adversePenaltyReturn
        - holdingTimePenaltyReturn
        + fastProfitBonusReturn,
      -1,
      1
    ),
    riskReturnPerR,
    givebackPenaltyReturn,
    adversePenaltyReturn,
    holdingTimePenaltyReturn,
    fastProfitBonusReturn,
    exitOutcomeAvailable
  };
}

export function unifiedRlDemoTargetAction(
  experience: Pick<
    MatureUnifiedExperience,
    | 'executedAction'
    | 'labelDirection'
    | 'maxFavorableR'
    | 'maxAdverseR'
    | 'peakToExitGivebackR'
    | 'barsHeld'
    | 'rMultiple'
  >,
  reward: UnifiedRlExitAwareDemoReward
): 1 | 2 | 3 {
  const outcome = unifiedRlDemoOutcomeClass(experience, reward);
  if (outcome === 'slow_no_opportunity') return 3;
  if (outcome === 'entry_correct_exit_failure') {
    return experience.executedAction > 0 ? 1 : 2;
  }
  if (
    outcome === 'fast_profitable'
    && experience.executedAction !== 0
  ) return experience.executedAction > 0 ? 1 : 2;
  return experience.labelDirection > 0 ? 1 : experience.labelDirection < 0 ? 2 : 3;
}

export function unifiedRlDemoOutcomeClass(
  experience: Pick<
    MatureUnifiedExperience,
    | 'executedAction'
    | 'maxFavorableR'
    | 'maxAdverseR'
    | 'peakToExitGivebackR'
    | 'barsHeld'
    | 'rMultiple'
  >,
  reward: UnifiedRlExitAwareDemoReward
): UnifiedRlDemoOutcomeClass {
  const barsHeld = Number.isFinite(experience.barsHeld)
    ? Math.max(0, Math.trunc(experience.barsHeld ?? 0))
    : null;
  const realizedR = Number.isFinite(experience.rMultiple)
    ? experience.rMultiple ?? 0
    : null;
  const favorableR = Number.isFinite(experience.maxFavorableR)
    ? Math.max(0, experience.maxFavorableR ?? 0)
    : null;
  const adverseBeforeOpportunity = Math.max(0, -(experience.maxAdverseR ?? 0));
  if (
    !reward.exitOutcomeAvailable
    || barsHeld === null
    || realizedR === null
    || favorableR === null
  ) return 'unknown_path';
  const reachedDirectionalOpportunity = (experience.maxFavorableR ?? 0) >= .50;
  const gaveBackMeaningfulProfit = (experience.peakToExitGivebackR ?? 0) >= .30;
  const entryCorrectExitFailure = experience.executedAction !== 0
    && reachedDirectionalOpportunity
    && gaveBackMeaningfulProfit
    && (experience.maxFavorableR ?? 0) > adverseBeforeOpportunity;
  if (entryCorrectExitFailure) return 'entry_correct_exit_failure';
  if (barsHeld <= 5 && realizedR > 0 && favorableR >= .50) {
    return 'fast_profitable';
  }
  // `barsHeld` includes the opening partial minute in legacy observations.
  // Requiring strictly more than five makes this conservative until the
  // dedicated completed-M1 clock is available.
  if (
    barsHeld > 5
    && favorableR < .50
    && realizedR <= .10
    && reward.shapedReward <= 0
  ) return 'slow_no_opportunity';
  return 'other_mature';
}

/**
 * Explicit non-negative warm-start supervision strength. Reward sign is not
 * converted with abs(): a slow bad trade is first relabeled to `target_flat`
 * and then receives a modest bounded weight. This prevents a negative reward
 * from reinforcing the same losing direction.
 */
export function unifiedRlDemoSampleWeights(
  rows: ReadonlyArray<{
    experience: Pick<
      MatureUnifiedExperience,
      | 'executedAction'
      | 'maxFavorableR'
      | 'maxAdverseR'
      | 'peakToExitGivebackR'
      | 'barsHeld'
      | 'rMultiple'
    >;
    reward: UnifiedRlExitAwareDemoReward;
  }>
): number[] {
  if (!rows.length) return [];
  const raw = rows.map(({ experience, reward }) => {
    const outcome = unifiedRlDemoOutcomeClass(experience, reward);
    if (outcome === 'fast_profitable') return 1.15;
    if (outcome === 'slow_no_opportunity') return 1.10;
    if (outcome === 'entry_correct_exit_failure') return 1.05;
    if (outcome === 'unknown_path') return .90;
    return 1;
  });
  const average = raw.reduce((sum, value) => sum + value, 0) / raw.length;
  return raw.map((value) => bounded(value / average, .5, 1.5));
}

function matureLabelAvailableAt(experience: MatureUnifiedExperience): string | null {
  const availableAt = experience.labelAvailableAt ?? experience.maturedAt;
  const availableMs = Date.parse(availableAt ?? '');
  const stateMs = Date.parse(
    experience.stateTimestamp
      ?? experience.decisionTimestamp
      ?? experience.timestamp
  );
  return Number.isFinite(availableMs)
    && Number.isFinite(stateMs)
    && availableMs >= stateMs
    ? new Date(availableMs).toISOString()
    : null;
}

export type OfflineRlTerminalTransition = {
  transition_id: string;
  source_signal_id: string;
  state_timestamp: string;
  closed_at: string;
  next_state_timestamp: string;
  label_available_at: string;
  state: number[];
  next_state: number[];
  action: 1 | 2;
  reward: number;
  behavior_probability: number;
  actual_cost_return: number;
  done: true;
};

export type OfflineRlTransitionDataset = {
  transitions: OfflineRlTerminalTransition[];
  datasetLineage: string;
  diagnostics: {
    suppliedExperiences: number;
    acceptedTransitions: number;
    missingClosedTimestamp: number;
    invalidPointInTimeOrder: number;
    missingLoggedBehaviorProbability: number;
    missingNextState: number;
    nextStateLagExceeded: number;
    duplicateSignals: number;
  };
};

/**
 * Build one-step terminal transitions from genuinely closed MT5 Demo trades.
 *
 * The entry state is the exact state journaled at decision time. `next_state`
 * is never guessed from the exit price: it is the first same-lineage Unified
 * M1 state at or after the broker close, within a strict bounded gap. Each
 * trade is terminal because the journal does not claim continuous actions
 * between independently opened positions. This makes the contract a valid
 * conservative contextual Offline-RL dataset without inventing trajectories.
 */
export function buildOfflineRlTerminalTransitions(
  dataset: UnifiedRlTrainingDataset,
  experiences: readonly MatureUnifiedExperience[],
  symbol: string,
  maximumNextStateLagMs = 5 * 60_000
): OfflineRlTransitionDataset {
  const normalizedSymbol = symbol.toUpperCase();
  const rows = dataset.rows
    .filter((row) => row.symbol === normalizedSymbol)
    .map((row) => ({ ...row, timestampMs: Date.parse(row.timestamp) }))
    .filter((row) => Number.isFinite(row.timestampMs))
    .sort((left, right) => left.timestampMs - right.timestampMs);
  const diagnostics: OfflineRlTransitionDataset['diagnostics'] = {
    suppliedExperiences: experiences.length,
    acceptedTransitions: 0,
    missingClosedTimestamp: 0,
    invalidPointInTimeOrder: 0,
    missingLoggedBehaviorProbability: 0,
    missingNextState: 0,
    nextStateLagExceeded: 0,
    duplicateSignals: 0
  };
  const seenSignals = new Set<string>();
  const transitions: OfflineRlTerminalTransition[] = [];
  const firstAtOrAfter = (timestampMs: number): typeof rows[number] | null => {
    let low = 0;
    let high = rows.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (rows[middle]!.timestampMs < timestampMs) low = middle + 1;
      else high = middle;
    }
    return rows[low] ?? null;
  };
  for (const experience of experiences) {
    if (
      experience.symbol !== normalizedSymbol
      || experience.executedAction === 0
      || experience.featureNames.join('\u001f') !== dataset.featureNames.join('\u001f')
      || experience.features.length !== dataset.featureNames.length
      || !experience.features.every(Number.isFinite)
    ) continue;
    if (seenSignals.has(experience.signalId)) {
      diagnostics.duplicateSignals += 1;
      continue;
    }
    const stateTimestamp = experience.stateTimestamp
      ?? experience.decisionTimestamp
      ?? experience.timestamp;
    const labelTimestamp = matureLabelAvailableAt(experience);
    const closedTimestamp = experience.closedAt;
    const stateMs = Date.parse(stateTimestamp);
    const closedMs = Date.parse(closedTimestamp ?? '');
    const sourceLabelMs = Date.parse(labelTimestamp ?? '');
    if (!closedTimestamp || !Number.isFinite(closedMs)) {
      diagnostics.missingClosedTimestamp += 1;
      continue;
    }
    if (
      !Number.isFinite(stateMs)
      || !Number.isFinite(sourceLabelMs)
      || !(stateMs < closedMs)
      || sourceLabelMs < closedMs
    ) {
      diagnostics.invalidPointInTimeOrder += 1;
      continue;
    }
    const next = firstAtOrAfter(closedMs);
    if (!next) {
      diagnostics.missingNextState += 1;
      continue;
    }
    if (next.timestampMs - closedMs > maximumNextStateLagMs) {
      diagnostics.nextStateLagExceeded += 1;
      continue;
    }
    const probabilityKey = experience.executedAction > 0 ? '1' : '-1';
    const behaviorProbability = experience.probabilities?.[probabilityKey];
    if (
      !Number.isFinite(behaviorProbability)
      || (behaviorProbability ?? 0) < .001
      || (behaviorProbability ?? 0) > 1
    ) {
      diagnostics.missingLoggedBehaviorProbability += 1;
      continue;
    }
    const reward = unifiedRlExitAwareDemoReward(experience).shapedReward;
    const action = experience.executedAction > 0 ? 1 as const : 2 as const;
    // The complete transition becomes available only when both the broker
    // outcome label and the post-close state are observable.
    const transitionAvailableMs = Math.max(sourceLabelMs, next.timestampMs);
    const transitionId = createHash('sha256').update(JSON.stringify({
      signalId: experience.signalId,
      stateTimestamp,
      closedTimestamp,
      nextStateTimestamp: next.timestamp,
      datasetVersion: dataset.datasetVersion,
      stateVersion: UNIFIED_STATE_VERSION,
      transitionContract: OFFLINE_RL_TRANSITION_CONTRACT_VERSION
    })).digest('hex');
    transitions.push({
      transition_id: transitionId,
      source_signal_id: experience.signalId,
      state_timestamp: new Date(stateMs).toISOString(),
      closed_at: new Date(closedMs).toISOString(),
      next_state_timestamp: new Date(next.timestampMs).toISOString(),
      label_available_at: new Date(transitionAvailableMs).toISOString(),
      state: [...experience.features],
      next_state: [...next.features],
      action,
      reward,
      behavior_probability: behaviorProbability!,
      actual_cost_return: Math.max(
        0,
        experience.actualCostReturn ?? experience.estimatedCostReturn ?? 0
      ),
      done: true
    });
    seenSignals.add(experience.signalId);
  }
  transitions.sort((left, right) =>
    Date.parse(left.state_timestamp) - Date.parse(right.state_timestamp)
  );
  diagnostics.acceptedTransitions = transitions.length;
  const baseLineage = unifiedRlDatasetLineage(dataset, normalizedSymbol);
  const datasetLineage = createHash('sha256').update(JSON.stringify({
    baseLineage,
    transitionContractVersion: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
    transitionIds: transitions.map((item) => item.transition_id)
  })).digest('hex');
  return { transitions, datasetLineage, diagnostics };
}

async function parsePlainJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | null;
  if (!response.ok || payload === null) {
    const detail = payload && typeof payload === 'object'
      ? String((payload as Record<string, unknown>).detail ?? `HTTP_${response.status}`)
      : `HTTP_${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

async function recordOfflineRlPrediction(
  response: OfflineRlTrainingResponse,
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  transitionDataset: OfflineRlTransitionDataset
): Promise<boolean> {
  if (
    !response.policy_version
    || (response.status !== 'evaluated' && response.status !== 'rejected')
  ) return false;
  const row = dataset.rows
    .filter((item) => item.symbol === symbol.toUpperCase())
    .at(-1);
  if (!row) return false;
  const predictionResponse = await fetch(`${rlBase()}/offline/predict`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      policy_version: response.policy_version,
      features: row.features,
      allow_rejected_shadow: response.status === 'rejected'
    }),
    signal: AbortSignal.timeout(30_000)
  });
  const prediction = await parsePlainJson<OfflineRlPrediction>(predictionResponse);
  const probabilityUp = bounded(prediction.probabilities.target_long, 0, 1);
  const probabilityDown = bounded(prediction.probabilities.target_short, 0, 1);
  const probabilityNoTrade = bounded(prediction.probabilities.hold, 0, 1);
  const direction = prediction.action === 1 ? 1 : prediction.action === 2 ? -1 : 0;
  const apiResponse = await fetch(`${apiBase()}/v1/models/predictions`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-internal-secret': internalSecret()
    },
    body: JSON.stringify({
      modelVersion: prediction.policy_version,
      modelType: OFFLINE_RL_MODEL_TYPE,
      symbol: symbol.toUpperCase(),
      timeframe: 'M1',
      timestamp: row.timestamp,
      horizon: '5m',
      prediction: direction,
      probabilityUp,
      probabilityDown,
      probabilityNoTrade,
      confidence: bounded(prediction.confidence, 0, 1),
      featuresUsed: row.features.length,
      metadata: {
        algorithm: prediction.algorithm,
        architecture: 'terminal_contextual_cql_mlp_hold_zero_v1',
        source: 'closed_mt5_demo_terminal_transitions',
        stateVersion: UNIFIED_STATE_VERSION,
        featureSetHash: unifiedRlFeatureSetHash(dataset.featureNames),
        datasetLineage: transitionDataset.datasetLineage,
        transitionContractVersion: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
        actionContractVersion: OFFLINE_RL_ACTION_CONTRACT_VERSION,
        rewardContractVersion: UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
        behaviorProbabilitySource: 'logged_model_probability_at_decision',
        transitionCount: transitionDataset.transitions.length,
        qualityGatePassed: response.status === 'evaluated',
        researchOnly: true,
        shadowOnly: true,
        executionAllowed: false,
        authorityWeight: 0,
        grpoAuthorityWeight: 0,
        // This smoke prediction is emitted only after fitting and uses the
        // terminal row of the fitting slice. It is useful for validating the
        // artifact, but it is not a prequential observation and must never
        // enter the adaptive Expert Router. The recurrent exact-current CQL
        // lane owns feedback-eligible predictions.
        allowedUse: 'post_fit_artifact_smoke_telemetry_only',
        feedbackEligible: false,
        prequential: false,
        executionEligible: false,
        labelContractVersion: 'close_to_close_m1_5m_net_cost_v1',
        compatibilityScope: 'symbol_horizon_regime_outcome_contract_only',
        transactionCostReturn: Math.max(0, row.transactionCost),
        timestampSemantics: 'unified_m1_state_timestamp',
        qValues: prediction.q_values
      }
    }),
    signal: AbortSignal.timeout(30_000)
  });
  const envelope = await parsePlainJson<{
    success?: boolean;
    data?: { recorded?: boolean };
  }>(apiResponse);
  return envelope.success === true && envelope.data?.recorded === true;
}

export async function runOfflineRlShadowTraining(
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  experiences: readonly MatureUnifiedExperience[]
): Promise<NonNullable<RlTrainingResult['offline']> & { metrics: Record<string, number> }> {
  const transitionDataset = buildOfflineRlTerminalTransitions(
    dataset,
    experiences,
    symbol
  );
  const runId = `offline-cql-${symbol}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
  try {
    const response = await postLongRunningTrainingJson<
      OfflineRlTrainingResponse | { detail?: unknown }
    >(
      `${rlBase()}/offline/train`,
      {
        run_id: runId,
        symbol: symbol.toUpperCase(),
        timeframe: 'M1',
        transitions: transitionDataset.transitions,
        feature_names: dataset.featureNames,
        state_version: UNIFIED_STATE_VERSION,
        feature_set_hash: unifiedRlFeatureSetHash(dataset.featureNames),
        dataset_lineage: transitionDataset.datasetLineage,
        transition_contract_version: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
        action_contract_version: OFFLINE_RL_ACTION_CONTRACT_VERSION,
        reward_contract_version: UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
        behavior_probability_source: 'logged_model_probability_at_decision',
        minimum_transitions: Math.max(30, Math.min(5_000, Number.parseInt(
          process.env.OFFLINE_RL_MIN_TRANSITIONS ?? '60', 10
        ) || 60)),
        minimum_action_samples: Math.max(3, Math.min(1_000, Number.parseInt(
          process.env.OFFLINE_RL_MIN_ACTION_SAMPLES ?? '10', 10
        ) || 10)),
        minimum_independent_days: Math.max(2, Math.min(90, Number.parseInt(
          process.env.OFFLINE_RL_MIN_INDEPENDENT_DAYS ?? '3', 10
        ) || 3)),
        epochs: Math.max(1, Math.min(1_000, Number.parseInt(
          process.env.OFFLINE_RL_EPOCHS ?? '120', 10
        ) || 120)),
        batch_size: Math.max(8, Math.min(1_024, Number.parseInt(
          process.env.OFFLINE_RL_BATCH_SIZE ?? '64', 10
        ) || 64)),
        learning_rate: Math.max(1e-6, Math.min(.1, Number.parseFloat(
          process.env.OFFLINE_RL_LEARNING_RATE ?? '.0003'
        ) || .0003)),
        conservative_alpha: Math.max(0, Math.min(20, Number.parseFloat(
          process.env.OFFLINE_RL_CQL_ALPHA ?? '.5'
        ) || .5)),
        reward_scale: Math.max(1, Math.min(10_000, Number.parseFloat(
          process.env.OFFLINE_RL_REWARD_SCALE ?? '100'
        ) || 100)),
        seed: Math.max(0, Math.min(2_147_483_647, Number.parseInt(
          process.env.RL_TRAINING_SEED ?? '42', 10
        ) || 42))
      },
      {
        timeoutMs: trainingTimeoutMs(),
        idempotent: false,
        transportRetries: 0
      }
    );
    const body = response.body;
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw new Error(`OFFLINE_RL_HTTP_${response.statusCode}:${String(
        body && 'detail' in body ? body.detail : 'UNKNOWN'
      )}`);
    }
    if (!body || !('status' in body) || !body.status) {
      throw new Error('OFFLINE_RL_RESPONSE_INVALID');
    }
    let predictionRecorded = false;
    if (body.status === 'evaluated' || body.status === 'rejected') {
      try {
        predictionRecorded = await recordOfflineRlPrediction(
          body,
          dataset,
          symbol,
          transitionDataset
        );
      } catch (error) {
        console.warn(JSON.stringify({
          service: 'workers',
          event: 'offline_rl_shadow_prediction_record_failed',
          symbol,
          detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR'
        }));
      }
    }
    const diagnosticMetrics = Object.fromEntries(
      Object.entries(transitionDataset.diagnostics).map(([key, value]) => [
        `collector_${key}`,
        value
      ])
    );
    return {
      status: body.status,
      detail: body.detail ?? `OFFLINE_RL_${body.status.toUpperCase()}`,
      version: body.policy_version || undefined,
      readiness: body.readiness,
      grpoReadiness: body.grpo_readiness,
      predictionRecorded,
      metrics: {
        ...diagnosticMetrics,
        ...(body.metrics ?? {}),
        common_model_prediction_recorded: predictionRecorded ? 1 : 0,
        execution_authority: 0,
        grpo_authority_weight: 0
      }
    };
  } catch (error) {
    return {
      status: 'failed',
      detail: error instanceof Error ? error.message : 'OFFLINE_RL_TRAINING_ERROR',
      predictionRecorded: false,
      metrics: {
        collector_accepted_transitions: transitionDataset.transitions.length,
        execution_authority: 0,
        grpo_authority_weight: 0
      }
    };
  }
}

export type UnifiedRlTrainingCycleResult = {
  component: 'unified_rl_policy_cycle';
  symbols: string[];
  selectedSymbol: string | null;
  nextSymbol: string | null;
  matureReplayBySymbol: Record<string, number>;
  results: Array<RlTrainingResult & { symbol: string }>;
  inspection: UnifiedRlFitInspection | null;
};

export type UnifiedRlSymbolFitCheckpoint = {
  attemptFingerprint: string;
  datasetFingerprint: string;
  configFingerprint: string;
  replayFingerprint: string;
  checkedAt: string;
  fittedAt: string;
  outcome: 'evaluated' | 'rejected';
  samples: number;
  eligibleReplaySamples: number;
  policyVersion?: string;
};

export type UnifiedRlCycleCheckpoint = {
  schemaVersion: 'unified-rl-cycle-checkpoint-v2';
  attemptedAtBySymbol: Record<string, string>;
  fitBySymbol: Record<string, UnifiedRlSymbolFitCheckpoint>;
  updatedAt: string;
};

type LegacyUnifiedRlCycleCheckpoint = {
  schemaVersion: 'unified-rl-cycle-checkpoint-v1';
  attemptedAtBySymbol: Record<string, string>;
  updatedAt: string;
};

export type UnifiedRlFitFingerprints = {
  attemptFingerprint: string;
  datasetFingerprint: string;
  configFingerprint: string;
  replayFingerprint: string;
};

export type UnifiedRlFitInspection = UnifiedRlFitFingerprints & {
  symbol: string;
  checkedAt: string;
  action: 'fit' | 'skip_unchanged';
  reason:
    | 'CHECKPOINT_MISSING_OR_INVALID'
    | 'SYMBOL_NEVER_FITTED'
    | 'DATASET_CHANGED'
    | 'TRAINING_CONFIG_CHANGED'
    | 'ELIGIBLE_MATURE_REPLAY_CHANGED'
    | 'RL_FIT_INPUTS_UNCHANGED';
  samples: number;
  eligibleReplaySamples: number;
  previousFitAt: string | null;
};

export function unifiedRlTrainingSymbols(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const configured = env.UNIFIED_RL_TRAINING_SYMBOLS
    ?? env.TRADE_SYMBOLS
    ?? env.RL_TRAINING_SYMBOL
    ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD';
  return [...new Set(configured.split(',')
    .map((value) => value.trim().toUpperCase())
    .filter((value) => /^[A-Z0-9._-]{3,20}$/.test(value)))];
}

export function prioritizeUnifiedRlSymbols(
  symbols: readonly string[],
  experiences: readonly Pick<MatureUnifiedExperience, 'symbol'>[]
): string[] {
  const counts = experiences.reduce<Record<string, number>>((output, item) => {
    const symbol = item.symbol.toUpperCase();
    output[symbol] = (output[symbol] ?? 0) + 1;
    return output;
  }, {});
  return symbols.map((symbol, index) => ({
    symbol: symbol.toUpperCase(),
    index,
    replay: counts[symbol.toUpperCase()] ?? 0
  })).sort((left, right) => right.replay - left.replay || left.index - right.index)
    .map((item) => item.symbol);
}

const stableFingerprintValue = (value: unknown): unknown => {
  if (Array.isArray(value)) return value.map(stableFingerprintValue);
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value as Record<string, unknown>)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, item]) => [key, stableFingerprintValue(item)]));
  }
  if (typeof value === 'number' && !Number.isFinite(value)) return String(value);
  return value;
};

const stableFingerprintHash = (value: unknown): string => createHash('sha256')
  .update(JSON.stringify(stableFingerprintValue(value)))
  .digest('hex');

const effectiveNumber = (
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number => {
  const parsed = Number.parseFloat(env[name] ?? '');
  const value = Number.isFinite(parsed) ? parsed : fallback;
  return Math.max(minimum, Math.min(maximum, value));
};

const effectiveInteger = (
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: number,
  minimum: number,
  maximum: number
): number => Math.trunc(effectiveNumber(env, name, fallback, minimum, maximum));

const effectiveBoolean = (
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: boolean
): boolean => {
  const value = env[name]?.trim().toLowerCase();
  return value === 'true' ? true : value === 'false' ? false : fallback;
};

/**
 * Hash every effective setting that can change fitting, model selection,
 * locked-holdout evaluation, Demo warm-start, or the terminal CQL challenger.
 * Cadence and execution switches are intentionally absent: changing when a
 * fit is checked must not manufacture a new statistical experiment.
 */
export function unifiedRlTrainingConfigFingerprint(
  env: NodeJS.ProcessEnv = process.env
): string {
  return stableFingerprintHash({
    contract: UNIFIED_RL_FIT_FINGERPRINT_CONTRACT,
    codeCommit: env.CODE_COMMIT ?? 'unknown',
    contracts: {
      state: UNIFIED_STATE_VERSION,
      directionLabel: UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
      policy: UNIFIED_RL_POLICY_CONTRACT_VERSION,
      action: UNIFIED_RL_ACTION_CONTRACT_VERSION,
      reward: UNIFIED_RL_REWARD_CONTRACT_VERSION,
      demoRewardDetail: UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
      temporalEpisode: UNIFIED_RL_TEMPORAL_EPISODE_CONTRACT_VERSION,
      temporalSplit: UNIFIED_RL_TEMPORAL_SPLIT_CONTRACT_VERSION,
      offlineTransition: OFFLINE_RL_TRANSITION_CONTRACT_VERSION,
      offlineAction: OFFLINE_RL_ACTION_CONTRACT_VERSION
    },
    request: {
      algorithm: env.RL_TRAINING_ALGORITHM ?? 'ppo',
      datasetLimit: effectiveInteger(
        env, 'RL_TRAINING_DATASET_LIMIT', 5_000, 500, 20_000
      ),
      matureReplayLimit: effectiveInteger(
        env, 'RL_DEMO_REPLAY_LIMIT', 1_000, 0, 5_000
      ),
      trainSteps: effectiveInteger(
        env, 'RL_TRAINING_STEPS', 10_000, 1_000, 100_000
      ),
      validationSplit: effectiveNumber(
        env, 'RL_VALIDATION_SPLIT', .2, .1, .4
      ),
      walkForwardFolds: effectiveInteger(
        env, 'RL_WALK_FORWARD_FOLDS', 3, 1, 10
      ),
      drawdownLimit: effectiveNumber(
        env, 'RL_DRAWDOWN_LIMIT', .15, .01, .2
      ),
      rewardScale: effectiveNumber(
        env, 'RL_REWARD_SCALE', 100, 1, 10_000
      ),
      downsidePenalty: effectiveNumber(
        env, 'RL_DOWNSIDE_PENALTY', .5, 0, 20
      ),
      drawdownPenalty: effectiveNumber(
        env, 'RL_DRAWDOWN_PENALTY', 1, 0, 20
      ),
      turnoverPenalty: effectiveNumber(
        env, 'RL_TURNOVER_PENALTY', .001, 0, 1
      ),
      seed: effectiveInteger(
        env, 'RL_TRAINING_SEED', 42, 0, 2_147_483_647
      )
    },
    trainer: {
      initialBalance: effectiveNumber(
        env, 'RL_INITIAL_BALANCE', 10_000, Number.MIN_VALUE, Number.MAX_VALUE
      ),
      maxEpisodeSteps: effectiveInteger(
        env, 'RL_MAX_EPISODE_STEPS', 5_000, 1, 100_000
      ),
      randomEpisodeStarts: effectiveBoolean(
        env, 'RL_RANDOM_EPISODE_STARTS', true
      ),
      minimumValidationReturn: effectiveNumber(
        env, 'RL_MIN_VALIDATION_RETURN', 0, 0, Number.MAX_VALUE
      ),
      minimumWalkForwardReturn: effectiveNumber(
        env, 'RL_MIN_WALK_FORWARD_RETURN', 0, 0, Number.MAX_VALUE
      ),
      minimumWalkForwardSharpe: effectiveNumber(
        env, 'RL_MIN_WALK_FORWARD_SHARPE', 0, 0, Number.MAX_VALUE
      ),
      maximumQualityDrawdown: effectiveNumber(
        env, 'RL_MAX_QUALITY_DRAWDOWN', .15, Number.MIN_VALUE, 1
      ),
      stressCostMultiplier: effectiveNumber(
        env, 'RL_STRESS_COST_MULTIPLIER', 1.5, 1, 5
      ),
      minimumStressCostReturn: effectiveNumber(
        env, 'RL_MIN_STRESS_COST_RETURN', 0, 0, Number.MAX_VALUE
      ),
      minimumValidationTrades: effectiveInteger(
        env, 'RL_MIN_VALIDATION_TRADES', 30, 1, Number.MAX_SAFE_INTEGER
      ),
      minimumWalkForwardTrades: effectiveInteger(
        env, 'RL_MIN_WALK_FORWARD_TRADES', 50, 1, Number.MAX_SAFE_INTEGER
      ),
      minimumWalkForwardTradesPerFold: effectiveInteger(
        env, 'RL_MIN_WALK_FORWARD_TRADES_PER_FOLD', 5, 1,
        Number.MAX_SAFE_INTEGER
      ),
      minimumQualityWalkForwardFolds: effectiveInteger(
        env, 'RL_MIN_QUALITY_WALK_FORWARD_FOLDS', 3, 2,
        Number.MAX_SAFE_INTEGER
      ),
      minimumWalkForwardMeanExposure: effectiveNumber(
        env, 'RL_MIN_WALK_FORWARD_MEAN_EXPOSURE', .02, 0, 1
      ),
      minimumWalkForwardMedianReturn: effectiveNumber(
        env, 'RL_MIN_WALK_FORWARD_MEDIAN_RETURN', 0, 0, Number.MAX_VALUE
      ),
      minimumWalkForwardWorstReturn: effectiveNumber(
        env, 'RL_MIN_WALK_FORWARD_WORST_RETURN', -.02, -1, 0
      )
    },
    offline: {
      enabled: effectiveBoolean(env, 'OFFLINE_RL_SHADOW_ENABLED', true),
      minimumTransitions: effectiveInteger(
        env, 'OFFLINE_RL_MIN_TRANSITIONS', 60, 30, 5_000
      ),
      minimumActionSamples: effectiveInteger(
        env, 'OFFLINE_RL_MIN_ACTION_SAMPLES', 10, 3, 1_000
      ),
      minimumIndependentDays: effectiveInteger(
        env, 'OFFLINE_RL_MIN_INDEPENDENT_DAYS', 3, 2, 90
      ),
      epochs: effectiveInteger(env, 'OFFLINE_RL_EPOCHS', 120, 1, 1_000),
      batchSize: effectiveInteger(env, 'OFFLINE_RL_BATCH_SIZE', 64, 8, 1_024),
      learningRate: effectiveNumber(
        env, 'OFFLINE_RL_LEARNING_RATE', .0003, 1e-6, .1
      ),
      conservativeAlpha: effectiveNumber(
        env, 'OFFLINE_RL_CQL_ALPHA', .5, 0, 20
      ),
      rewardScale: effectiveNumber(
        env, 'OFFLINE_RL_REWARD_SCALE', 100, 1, 10_000
      )
    }
  });
}

export function eligibleUnifiedRlReplay(
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  replay: readonly MatureUnifiedExperience[]
): MatureUnifiedExperience[] {
  const normalizedSymbol = symbol.toUpperCase();
  const featureContract = dataset.featureNames.join('\u001f');
  return replay.filter((experience) =>
    experience.symbol === normalizedSymbol
    && experience.featureNames.join('\u001f') === featureContract
    && experience.features.length === dataset.featureNames.length
    && experience.features.every(Number.isFinite)
    && matureLabelAvailableAt(experience) !== null
  );
}

/** Hash the exact ordered M1 state stream consumed by PPO and Offline RL. */
export function unifiedRlDatasetFingerprint(
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  limit = effectiveInteger(
    process.env, 'RL_TRAINING_DATASET_LIMIT', 5_000, 500, 20_000
  )
): string {
  const normalizedSymbol = symbol.toUpperCase();
  const rows = dataset.rows
    .filter((row) => row.symbol === normalizedSymbol)
    .slice(-limit);
  const hash = createHash('sha256');
  hash.update(JSON.stringify(stableFingerprintValue({
    contract: UNIFIED_RL_FIT_FINGERPRINT_CONTRACT,
    symbol: normalizedSymbol,
    datasetVersion: dataset.datasetVersion,
    manifestId: dataset.manifestId,
    featureSetVersion: dataset.featureSetVersion,
    costModelVersion: dataset.costModelVersion,
    labelContractVersion: dataset.labelContractVersion,
    featureNames: dataset.featureNames,
    rows: rows.length
  })));
  for (const row of rows) {
    hash.update('\n');
    hash.update(JSON.stringify([
      row.timestamp,
      row.symbol,
      row.sourceWindowId,
      row.price,
      row.transactionCost,
      row.features
    ]));
  }
  return hash.digest('hex');
}

/**
 * Hash only mature, contract-compatible Demo labels and their transformed
 * warm-start/terminal-transition inputs. Response ordering cannot create a
 * false retrain because records are sorted by their immutable journal key.
 */
export function unifiedRlReplayFingerprint(
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  replay: readonly MatureUnifiedExperience[]
): string {
  const eligible = eligibleUnifiedRlReplay(dataset, symbol, replay)
    .map((experience) => ({
      experience,
      reward: unifiedRlExitAwareDemoReward(experience)
    }))
    .sort((left, right) =>
      left.experience.signalId.localeCompare(right.experience.signalId)
      || left.experience.timestamp.localeCompare(right.experience.timestamp)
    );
  const weights = unifiedRlDemoSampleWeights(eligible);
  return stableFingerprintHash({
    contract: UNIFIED_RL_FIT_FINGERPRINT_CONTRACT,
    symbol: symbol.toUpperCase(),
    eligibleReplay: eligible.map(({ experience, reward }, index) => ({
      signalId: experience.signalId,
      decisionKey: experience.decisionKey ?? null,
      modelVersion: experience.modelVersion,
      stateTimestamp: experience.stateTimestamp
        ?? experience.decisionTimestamp
        ?? experience.timestamp,
      closedAt: experience.closedAt ?? null,
      labelAvailableAt: matureLabelAvailableAt(experience),
      features: experience.features,
      executedAction: experience.executedAction,
      targetAction: unifiedRlDemoTargetAction(experience, reward),
      shapedReward: reward.shapedReward,
      sampleWeight: weights[index] ?? 0,
      actualCostReturn: Math.max(
        0,
        experience.actualCostReturn ?? experience.estimatedCostReturn ?? 0
      ),
      probabilities: experience.probabilities ?? null
    }))
  });
}

export function unifiedRlFitFingerprints(
  dataset: UnifiedRlTrainingDataset,
  symbol: string,
  replay: readonly MatureUnifiedExperience[],
  env: NodeJS.ProcessEnv = process.env
): UnifiedRlFitFingerprints {
  const datasetFingerprint = unifiedRlDatasetFingerprint(
    dataset,
    symbol,
    effectiveInteger(env, 'RL_TRAINING_DATASET_LIMIT', 5_000, 500, 20_000)
  );
  const configFingerprint = unifiedRlTrainingConfigFingerprint(env);
  const replayFingerprint = unifiedRlReplayFingerprint(dataset, symbol, replay);
  return {
    datasetFingerprint,
    configFingerprint,
    replayFingerprint,
    attemptFingerprint: stableFingerprintHash({
      contract: UNIFIED_RL_FIT_FINGERPRINT_CONTRACT,
      symbol: symbol.toUpperCase(),
      datasetFingerprint,
      configFingerprint,
      replayFingerprint
    })
  };
}

export function inspectUnifiedRlFit(
  checkpoint: UnifiedRlCycleCheckpoint | null,
  symbol: string,
  fingerprints: UnifiedRlFitFingerprints,
  samples: number,
  eligibleReplaySamples: number,
  checkedAt = new Date().toISOString()
): UnifiedRlFitInspection {
  const normalizedSymbol = symbol.toUpperCase();
  const previous = checkpoint?.fitBySymbol[normalizedSymbol];
  let reason: UnifiedRlFitInspection['reason'];
  if (!checkpoint) reason = 'CHECKPOINT_MISSING_OR_INVALID';
  else if (!previous) reason = 'SYMBOL_NEVER_FITTED';
  else if (previous.datasetFingerprint !== fingerprints.datasetFingerprint) {
    reason = 'DATASET_CHANGED';
  } else if (previous.configFingerprint !== fingerprints.configFingerprint) {
    reason = 'TRAINING_CONFIG_CHANGED';
  } else if (previous.replayFingerprint !== fingerprints.replayFingerprint) {
    reason = 'ELIGIBLE_MATURE_REPLAY_CHANGED';
  } else reason = 'RL_FIT_INPUTS_UNCHANGED';
  return {
    ...fingerprints,
    symbol: normalizedSymbol,
    checkedAt,
    action: reason === 'RL_FIT_INPUTS_UNCHANGED' ? 'skip_unchanged' : 'fit',
    reason,
    samples,
    eligibleReplaySamples,
    previousFitAt: previous?.fittedAt ?? null
  };
}

export function selectUnifiedRlTrainingSymbol(
  symbols: readonly string[],
  experiences: readonly Pick<MatureUnifiedExperience, 'symbol'>[],
  checkpoint: UnifiedRlCycleCheckpoint | null
): string | null {
  const prioritized = prioritizeUnifiedRlSymbols(symbols, experiences);
  if (!prioritized.length) return null;
  const attempted = checkpoint?.attemptedAtBySymbol ?? {};
  const neverAttempted = prioritized.filter((symbol) => !attempted[symbol]);
  if (neverAttempted.length) return neverAttempted[0] ?? null;
  return [...prioritized].sort((left, right) => {
    const leftAt = new Date(attempted[left] ?? 0).getTime();
    const rightAt = new Date(attempted[right] ?? 0).getTime();
    return leftAt - rightAt || prioritized.indexOf(left) - prioritized.indexOf(right);
  })[0] ?? null;
}

const cycleCheckpointPath = (): string => resolve(
  process.env.UNIFIED_RL_CYCLE_CHECKPOINT_PATH
    ?? resolve(__dirname, '../../../storage/training-checkpoints/unified-rl-cycle.json')
);

const validCheckpointTimestamp = (value: unknown): value is string =>
  typeof value === 'string' && Number.isFinite(Date.parse(value));

const validFingerprint = (value: unknown): value is string =>
  typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);

function normalizeAttemptedAtBySymbol(value: unknown): Record<string, string> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const normalized: Record<string, string> = {};
  for (const [rawSymbol, attemptedAt] of Object.entries(value)) {
    const symbol = rawSymbol.trim().toUpperCase();
    if (!/^[A-Z0-9._-]{3,20}$/.test(symbol) || !validCheckpointTimestamp(attemptedAt)) {
      return null;
    }
    normalized[symbol] = new Date(attemptedAt).toISOString();
  }
  return normalized;
}

export function normalizeUnifiedRlCycleCheckpoint(
  value: unknown
): UnifiedRlCycleCheckpoint | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const parsed = value as Record<string, unknown>;
  const attemptedAtBySymbol = normalizeAttemptedAtBySymbol(
    parsed.attemptedAtBySymbol
  );
  if (!attemptedAtBySymbol || !validCheckpointTimestamp(parsed.updatedAt)) {
    return null;
  }
  // One-time fail-safe migration: preserve fairness timestamps from v1 but
  // deliberately retain no fit fingerprint. Every symbol therefore receives
  // one fresh v2 fit before an unchanged-input skip can ever occur.
  if (parsed.schemaVersion === 'unified-rl-cycle-checkpoint-v1') {
    return {
      schemaVersion: 'unified-rl-cycle-checkpoint-v2',
      attemptedAtBySymbol,
      fitBySymbol: {},
      updatedAt: new Date(parsed.updatedAt).toISOString()
    };
  }
  if (
    parsed.schemaVersion !== 'unified-rl-cycle-checkpoint-v2'
    || !parsed.fitBySymbol
    || typeof parsed.fitBySymbol !== 'object'
    || Array.isArray(parsed.fitBySymbol)
  ) return null;
  const fitBySymbol: Record<string, UnifiedRlSymbolFitCheckpoint> = {};
  for (const [rawSymbol, rawFit] of Object.entries(parsed.fitBySymbol)) {
    const symbol = rawSymbol.trim().toUpperCase();
    if (
      !/^[A-Z0-9._-]{3,20}$/.test(symbol)
      || !rawFit
      || typeof rawFit !== 'object'
      || Array.isArray(rawFit)
    ) return null;
    const fit = rawFit as Partial<UnifiedRlSymbolFitCheckpoint>;
    if (
      !validFingerprint(fit.attemptFingerprint)
      || !validFingerprint(fit.datasetFingerprint)
      || !validFingerprint(fit.configFingerprint)
      || !validFingerprint(fit.replayFingerprint)
      || !validCheckpointTimestamp(fit.checkedAt)
      || !validCheckpointTimestamp(fit.fittedAt)
      || (fit.outcome !== 'evaluated' && fit.outcome !== 'rejected')
      || !Number.isInteger(fit.samples)
      || (fit.samples ?? -1) < 0
      || !Number.isInteger(fit.eligibleReplaySamples)
      || (fit.eligibleReplaySamples ?? -1) < 0
      || (fit.policyVersion !== undefined && typeof fit.policyVersion !== 'string')
    ) return null;
    fitBySymbol[symbol] = {
      attemptFingerprint: fit.attemptFingerprint,
      datasetFingerprint: fit.datasetFingerprint,
      configFingerprint: fit.configFingerprint,
      replayFingerprint: fit.replayFingerprint,
      checkedAt: new Date(fit.checkedAt).toISOString(),
      fittedAt: new Date(fit.fittedAt).toISOString(),
      outcome: fit.outcome,
      samples: fit.samples!,
      eligibleReplaySamples: fit.eligibleReplaySamples!,
      ...(fit.policyVersion ? { policyVersion: fit.policyVersion } : {})
    };
  }
  return {
    schemaVersion: 'unified-rl-cycle-checkpoint-v2',
    attemptedAtBySymbol,
    fitBySymbol,
    updatedAt: new Date(parsed.updatedAt).toISOString()
  };
}

export async function readUnifiedRlCycleCheckpoint(
  path = cycleCheckpointPath()
): Promise<UnifiedRlCycleCheckpoint | null> {
  try {
    return normalizeUnifiedRlCycleCheckpoint(
      JSON.parse(await readFile(path, 'utf8'))
    );
  } catch {
    return null;
  }
}

export async function writeUnifiedRlCycleCheckpoint(
  checkpoint: UnifiedRlCycleCheckpoint,
  path = cycleCheckpointPath()
): Promise<void> {
  const target = resolve(path);
  const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
  await mkdir(dirname(target), { recursive: true });
  await writeFile(temporary, JSON.stringify(checkpoint, null, 2), 'utf8');
  await rename(temporary, target);
}

export function unifiedRlDatasetLineage(
  dataset: Pick<
    UnifiedRlTrainingDataset,
    'datasetVersion' | 'manifestId' | 'featureSetVersion' | 'costModelVersion' | 'labelContractVersion'
  >,
  symbol: string
): string {
  return createHash('sha256').update(JSON.stringify({
    datasetVersion: dataset.datasetVersion,
    manifestId: dataset.manifestId,
    featureSetVersion: dataset.featureSetVersion,
    costModelVersion: dataset.costModelVersion,
    labelContractVersion: dataset.labelContractVersion,
    symbol: symbol.toUpperCase(),
    horizonMinutes: 5
  })).digest('hex');
}

export function buildUnifiedRlTrainingContract(
  dataset: UnifiedRlTrainingDataset,
  symbol: string
): Record<string, string> {
  return {
    policy_contract_version: UNIFIED_RL_POLICY_CONTRACT_VERSION,
    state_version: UNIFIED_STATE_VERSION,
    label_contract_version: dataset.labelContractVersion
      || UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
    cost_model_version: dataset.costModelVersion,
    action_contract_version: UNIFIED_RL_ACTION_CONTRACT_VERSION,
    reward_contract_version: UNIFIED_RL_REWARD_CONTRACT_VERSION,
    temporal_episode_contract_version:
      UNIFIED_RL_TEMPORAL_EPISODE_CONTRACT_VERSION,
    feature_set_hash: unifiedRlFeatureSetHash(dataset.featureNames),
    dataset_lineage: unifiedRlDatasetLineage(dataset, symbol)
  };
}

export async function runRlTraining(
  existingDataset?: UnifiedRlTrainingDataset,
  requestedSymbol?: string,
  suppliedReplay?: readonly MatureUnifiedExperience[]
): Promise<RlTrainingResult> {
  if (!truthy('RL_ENABLED', true) || !truthy('RL_TRAINING_ENABLED', true)) {
    return { component: 'rl_policy', status: 'skipped', detail: 'RL_TRAINING_DISABLED' };
  }
  let dataset: UnifiedRlTrainingDataset;
  const rlSymbol = (requestedSymbol ?? process.env.RL_TRAINING_SYMBOL ?? 'EURUSD').trim().toUpperCase();
  const limit = Math.max(500, Math.min(20_000, Number.parseInt(process.env.RL_TRAINING_DATASET_LIMIT ?? '5000', 10) || 5_000));
  try {
    // A price-based RL environment cannot concatenate symbols: the boundary
    // jump would be treated as a tradable return. Fetch one exact Unified M1
    // state lineage per policy/symbol instead.
    dataset = existingDataset ?? await fetchUnifiedMarketDataset(5, limit, rlSymbol);
  } catch (error) {
    return { component: 'rl_policy', status: 'failed', detail: error instanceof Error ? error.message : 'RL_DATASET_ERROR' };
  }
  const rows = dataset.rows.filter((row) => row.symbol === rlSymbol).slice(-limit);
  if (rows.length < 500) return { component: 'rl_policy', status: 'skipped', detail: 'INSUFFICIENT_RL_SAMPLES', samples: rows.length };
  const temporalEpisodes = unifiedRlTemporalEpisodes(rows);
  if (temporalEpisodes.continuousTransitions < 400) {
    return {
      component: 'rl_policy',
      status: 'skipped',
      detail: 'INSUFFICIENT_CONTIGUOUS_RL_TRANSITIONS',
      samples: temporalEpisodes.continuousTransitions,
      metrics: {
        source_rows: rows.length,
        temporal_episodes: temporalEpisodes.episodes,
        broken_transitions: temporalEpisodes.brokenTransitions
      }
    };
  }
  try {
    let demoReplay: MatureUnifiedExperience[] = [];
    if (demoReplayLimit() > 0) {
      try {
        const replay = suppliedReplay
          ? [...suppliedReplay]
          : await fetchMatureDemoExperiences('unified_candidate', demoReplayLimit());
        demoReplay = eligibleUnifiedRlReplay(dataset, rlSymbol, replay);
      } catch (error) {
        console.warn(JSON.stringify({ service: 'workers', event: 'unified_rl_mature_replay_unavailable', detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
      }
    }
    const shapedDemoReplay = demoReplay.map((experience) => ({
      experience,
      reward: unifiedRlExitAwareDemoReward(experience)
    }));
    const demoSampleWeights = unifiedRlDemoSampleWeights(shapedDemoReplay);
    const trainingContract = buildUnifiedRlTrainingContract(dataset, rlSymbol);
    const runId = `unified-rl-${rlSymbol}-${new Date().toISOString().replace(/[-:.TZ]/g, '')}`;
    const response = await postLongRunningTrainingJson<
      RlTrainingResponse | { detail?: unknown }
    >(
      `${rlBase()}/train`,
      {
        run_id: runId,
        symbol: rlSymbol,
        timeframe: 'M1',
        features: rows.map((row) => row.features),
        feature_names: dataset.featureNames,
        prices: rows.map((row) => row.price),
        transaction_costs: rows.map((row) => row.transactionCost),
        timestamps: rows.map((row) => row.timestamp),
        episode_ids: temporalEpisodes.episodeIds,
        next_is_contiguous: temporalEpisodes.nextIsContiguous,
        ...trainingContract,
        demo_reward_detail_contract_version:
          UNIFIED_RL_DEMO_REWARD_DETAIL_CONTRACT_VERSION,
        // Mongo-backed mature Unified outcomes survive worker restarts and
        // provide PPO with a small supervised warm-start. A separate CQL
        // challenger below consumes only fully reconstructed terminal
        // (state, action, reward, nextState, done) transitions and remains
        // Shadow; neither path can bypass chronological/OOS quality gates.
        demo_features: shapedDemoReplay.map(({ experience }) => experience.features),
        demo_actions: shapedDemoReplay.map(({ experience, reward }) =>
          unifiedRlDemoTargetAction(experience, reward)
        ),
        // Reward sign remains outcome telemetry. Supervision strength is sent
        // separately below, so abs(negativeReward) can never reinforce the
        // same bad direction.
        demo_rewards: shapedDemoReplay.map(({ reward }) => reward.shapedReward),
        demo_sample_weights: demoSampleWeights,
        demo_transaction_costs: shapedDemoReplay.map(({ experience }) => Math.max(0, experience.actualCostReturn ?? experience.estimatedCostReturn ?? 0)),
        // A realized Demo label is not available at entry time.  Using the
        // decision timestamp here would leak a future close outcome across a
        // chronological split.  The warm-start may consume an experience only
        // after its maturity/close availability time.
        demo_timestamps: shapedDemoReplay.map(({ experience }) =>
          // The filter above proves this non-null and prevents decision-time
          // fallback from introducing a future label into an earlier split.
          matureLabelAvailableAt(experience)!
        ),
        algorithm: process.env.RL_TRAINING_ALGORITHM ?? 'ppo',
        train_steps: Math.max(1_000, Math.min(100_000, Number.parseInt(process.env.RL_TRAINING_STEPS ?? '10000', 10) || 10_000)),
        validation_split: Math.max(.1, Math.min(.4, Number.parseFloat(process.env.RL_VALIDATION_SPLIT ?? '.2') || .2)),
        walk_forward_folds: Math.max(1, Math.min(10, Number.parseInt(process.env.RL_WALK_FORWARD_FOLDS ?? '3', 10) || 3)),
        drawdown_limit: Math.max(.01, Math.min(.2, Number.parseFloat(process.env.RL_DRAWDOWN_LIMIT ?? '.15') || .15)),
        reward_scale: Math.max(1, Math.min(10_000, Number.parseFloat(process.env.RL_REWARD_SCALE ?? '100') || 100)),
        downside_penalty: Math.max(0, Math.min(20, Number.parseFloat(process.env.RL_DOWNSIDE_PENALTY ?? '.5') || .5)),
        drawdown_penalty: Math.max(0, Math.min(20, Number.parseFloat(process.env.RL_DRAWDOWN_PENALTY ?? '1') || 1)),
        turnover_penalty: Math.max(0, Math.min(1, Number.parseFloat(process.env.RL_TURNOVER_PENALTY ?? '.001') || .001)),
        seed: Math.max(0, Math.min(2_147_483_647, Number.parseInt(process.env.RL_TRAINING_SEED ?? '42', 10) || 42))
      },
      {
        timeoutMs: trainingTimeoutMs(),
        // RL Lab does not yet expose a completed-result cache. Never retry a
        // lost socket and accidentally launch a duplicate PPO fit.
        idempotent: false,
        transportRetries: 0
      }
    );
    const training = response.body;
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw new Error(
        `RL_TRAINING_HTTP_${response.statusCode}:${
          String(training && 'detail' in training ? training.detail : 'UNKNOWN')
        }`
      );
    }
    if (!training || !('status' in training)) return { component: 'rl_policy', status: 'failed', detail: 'RL_INVALID_RESPONSE', samples: rows.length };
    const exitOutcomeSamples = shapedDemoReplay.filter(({ reward }) =>
      reward.exitOutcomeAvailable
    ).length;
    const demoOutcomeCounts = shapedDemoReplay.reduce<Record<
      UnifiedRlDemoOutcomeClass,
      number
    >>((counts, item) => {
      counts[unifiedRlDemoOutcomeClass(item.experience, item.reward)] += 1;
      return counts;
    }, {
      fast_profitable: 0,
      entry_correct_exit_failure: 0,
      slow_no_opportunity: 0,
      other_mature: 0,
      unknown_path: 0
    });
    const exitFlatRelabels = shapedDemoReplay.filter(({ experience, reward }) =>
      unifiedRlDemoTargetAction(experience, reward) === 3
      && experience.labelDirection !== 0
    ).length;
    const exitFailureDirectionPreserved = shapedDemoReplay.filter(
      ({ experience, reward }) => {
        const target = unifiedRlDemoTargetAction(experience, reward);
        return experience.executedAction !== 0
          && target === (experience.executedAction > 0 ? 1 : 2)
          && (experience.maxFavorableR ?? 0) >= .50
          && (experience.peakToExitGivebackR ?? 0) >= .30;
      }
    ).length;
    const metrics = {
      ...(training.metrics ?? {}),
      temporal_episode_count: temporalEpisodes.episodes,
      temporal_contiguous_transitions: temporalEpisodes.continuousTransitions,
      temporal_broken_transitions: temporalEpisodes.brokenTransitions,
      demo_replay_samples: shapedDemoReplay.length,
      demo_replay_label_available_samples: shapedDemoReplay.length,
      demo_exit_outcome_samples: exitOutcomeSamples,
      demo_exit_outcome_coverage: shapedDemoReplay.length
        ? exitOutcomeSamples / shapedDemoReplay.length
        : 0,
      demo_exit_flat_relabels: exitFlatRelabels,
      demo_fast_profitable_samples: demoOutcomeCounts.fast_profitable,
      demo_slow_no_opportunity_samples:
        demoOutcomeCounts.slow_no_opportunity,
      demo_unknown_path_samples: demoOutcomeCounts.unknown_path,
      demo_sample_weight_minimum: demoSampleWeights.length
        ? Math.min(...demoSampleWeights)
        : 0,
      demo_sample_weight_maximum: demoSampleWeights.length
        ? Math.max(...demoSampleWeights)
        : 0,
      demo_entry_direction_preserved_after_exit_failure:
        exitFailureDirectionPreserved,
      demo_exit_giveback_penalty_return: shapedDemoReplay.reduce(
        (sum, { reward }) => sum + reward.givebackPenaltyReturn,
        0
      ),
      demo_exit_adverse_penalty_return: shapedDemoReplay.reduce(
        (sum, { reward }) => sum + reward.adversePenaltyReturn,
        0
      ),
      demo_holding_time_penalty_return: shapedDemoReplay.reduce(
        (sum, { reward }) => sum + reward.holdingTimePenaltyReturn,
        0
      ),
      demo_fast_profit_bonus_return: shapedDemoReplay.reduce(
        (sum, { reward }) => sum + reward.fastProfitBonusReturn,
        0
      ),
      demo_exit_shaped_reward_average: shapedDemoReplay.length
        ? shapedDemoReplay.reduce((sum, { reward }) => sum + reward.shapedReward, 0)
          / shapedDemoReplay.length
        : 0
    };
    const offline = truthy('OFFLINE_RL_SHADOW_ENABLED', true)
      ? await runOfflineRlShadowTraining(dataset, rlSymbol, demoReplay)
      : {
          status: 'blocked' as const,
          detail: 'OFFLINE_RL_SHADOW_DISABLED_BY_CONFIG',
          predictionRecorded: false,
          metrics: {
            execution_authority: 0,
            grpo_authority_weight: 0
          }
        };
    const offlineMetrics = Object.fromEntries(
      Object.entries(offline.metrics).map(([key, value]) => [
        `offline_${key}`,
        value
      ])
    );
    return {
      component: 'rl_policy',
      status: training.status === 'evaluated' ? 'evaluated' : 'rejected',
      detail: training.status === 'evaluated' ? 'UNIFIED_RL_CRITIC_COST_AWARE_WALK_FORWARD_EVALUATED' : 'UNIFIED_RL_CRITIC_REJECTED_BY_QUALITY_GATE',
      samples: rows.length,
      version: training.policy_version,
      metrics: { ...metrics, ...offlineMetrics },
      offline: {
        status: offline.status,
        detail: offline.detail,
        version: offline.version,
        readiness: offline.readiness,
        grpoReadiness: offline.grpoReadiness,
        predictionRecorded: offline.predictionRecorded
      }
    };
  } catch (error) {
    const datasetDisposition = rlDatasetFailureDisposition(error);
    if (isTrainingDeferredError(error) || datasetDisposition.deferred) {
      return {
        component: 'rl_policy',
        status: 'skipped',
        detail: datasetDisposition.deferred
          ? datasetDisposition.detail
          : trainingDeferredDetail(error),
        samples: rows.length
      };
    }
    return { component: 'rl_policy', status: 'failed', detail: error instanceof Error ? error.message : 'RL_TRAINING_ERROR', samples: rows.length };
  }
}

/**
 * Fit exactly one symbol per scheduler trigger. A durable fairness checkpoint
 * gives mature replay priority on first use (XAUUSD today), then covers every
 * active symbol before returning to the oldest attempt. This prevents one
 * trigger from monopolizing the RL Lab for four consecutive heavy fits.
 */
export async function runUnifiedRlTrainingCycle(
  requestedSymbols = unifiedRlTrainingSymbols()
): Promise<UnifiedRlTrainingCycleResult> {
  let matureReplay: MatureUnifiedExperience[] = [];
  if (demoReplayLimit() > 0) {
    try {
      matureReplay = await fetchMatureDemoExperiences(
        'unified_candidate',
        demoReplayLimit()
      );
    } catch (error) {
      console.warn(JSON.stringify({
        service: 'workers',
        event: 'unified_rl_mature_replay_cycle_unavailable',
        detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR'
      }));
    }
  }
  const symbols = prioritizeUnifiedRlSymbols(requestedSymbols, matureReplay);
  const matureReplayBySymbol = Object.fromEntries(symbols.map((symbol) => [
    symbol,
    matureReplay.filter((item) => item.symbol === symbol).length
  ]));
  const previous = await readUnifiedRlCycleCheckpoint();
  const selectedSymbol = selectUnifiedRlTrainingSymbol(
    symbols,
    matureReplay,
    previous
  );
  console.info(JSON.stringify({
    service: 'workers',
    event: 'unified_rl_training_symbol_selected',
    selectedSymbol,
    nextSelectionBasis: 'mature_replay_then_durable_fairness',
    matureReplayBySymbol,
    timeframe: 'M1',
    executionAllowed: false
  }));
  const results: UnifiedRlTrainingCycleResult['results'] = [];
  let inspection: UnifiedRlFitInspection | null = null;
  if (selectedSymbol) {
    const checkedAt = new Date().toISOString();
    let result: RlTrainingResult;
    try {
      const limit = effectiveInteger(
        process.env,
        'RL_TRAINING_DATASET_LIMIT',
        5_000,
        500,
        20_000
      );
      const dataset = await fetchUnifiedMarketDataset(5, limit, selectedSymbol);
      const rows = dataset.rows
        .filter((row) => row.symbol === selectedSymbol)
        .slice(-limit);
      const eligibleReplay = eligibleUnifiedRlReplay(
        dataset,
        selectedSymbol,
        matureReplay
      );
      inspection = inspectUnifiedRlFit(
        previous,
        selectedSymbol,
        unifiedRlFitFingerprints(
          dataset,
          selectedSymbol,
          matureReplay
        ),
        rows.length,
        eligibleReplay.length,
        checkedAt
      );
      if (inspection.action === 'skip_unchanged') {
        result = {
          component: 'rl_policy',
          status: 'skipped',
          detail: 'UNCHANGED_RL_DATASET_CONFIG_AND_MATURE_REPLAY',
          samples: rows.length,
          metrics: {
            eligible_mature_replay_samples: eligibleReplay.length,
            locked_holdout_reinspection_avoided: 1
          }
        };
      } else {
        result = await runRlTraining(dataset, selectedSymbol, matureReplay);
      }
    } catch (error) {
      result = {
        component: 'rl_policy',
        status: 'failed',
        detail: error instanceof Error ? error.message : 'RL_DATASET_ERROR'
      };
    }
    results.push({ ...result, symbol: selectedSymbol });
    const previousFits = previous?.fitBySymbol ?? {};
    const fitBySymbol: UnifiedRlCycleCheckpoint['fitBySymbol'] = {
      ...previousFits
    };
    const previousFit = fitBySymbol[selectedSymbol];
    if (inspection?.action === 'skip_unchanged' && previousFit) {
      fitBySymbol[selectedSymbol] = {
        ...previousFit,
        checkedAt
      };
    } else if (
      inspection?.action === 'fit'
      && (result.status === 'evaluated' || result.status === 'rejected')
    ) {
      fitBySymbol[selectedSymbol] = {
        attemptFingerprint: inspection.attemptFingerprint,
        datasetFingerprint: inspection.datasetFingerprint,
        configFingerprint: inspection.configFingerprint,
        replayFingerprint: inspection.replayFingerprint,
        checkedAt,
        fittedAt: checkedAt,
        outcome: result.status,
        samples: result.samples ?? inspection.samples,
        eligibleReplaySamples: inspection.eligibleReplaySamples,
        ...(result.version ? { policyVersion: result.version } : {})
      };
    }
    const checkpoint: UnifiedRlCycleCheckpoint = {
      schemaVersion: 'unified-rl-cycle-checkpoint-v2',
      attemptedAtBySymbol: {
        ...(previous?.attemptedAtBySymbol ?? {}),
        [selectedSymbol]: checkedAt
      },
      fitBySymbol,
      updatedAt: checkedAt
    };
    try {
      await writeUnifiedRlCycleCheckpoint(checkpoint);
    } catch (error) {
      console.warn(JSON.stringify({
        service: 'workers',
        event: 'unified_rl_cycle_checkpoint_failed',
        detail: error instanceof Error ? error.message : 'UNKNOWN_ERROR'
      }));
    }
  }
  const current = await readUnifiedRlCycleCheckpoint();
  const nextSymbol = selectUnifiedRlTrainingSymbol(symbols, matureReplay, current);
  return {
    component: 'unified_rl_policy_cycle',
    symbols,
    selectedSymbol,
    nextSymbol,
    matureReplayBySymbol,
    results,
    inspection
  };
}
