import { isForexWeekendSessionClosed } from './forex-market-session';
import { createHash } from 'node:crypto';
import {
  canonicalUnifiedSourceModelVersions,
  executeTradingSignal,
  preflightUnifiedCandidateSignal,
  unifiedSourceModelVersionsHash
} from './trading-execution';
import { recordDemoExperience } from './demo-experience';
import {
  UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION,
  UNIFIED_STATE_VERSION
} from './unified-market-training';
import {
  buildAdaptiveHorizonRouter,
  type HorizonFeedbackEvidence,
  type HorizonMinutes,
  type HorizonRouterResult
} from './adaptive-horizon-router';
import {
  buildNumericEventContext,
  type NumericEventContext
} from './numeric-event-context';
import {
  capUnifiedRlEvidenceToSharedAdvisoryBudget,
  evaluateUnifiedRlCritic,
  type UnifiedRlPolicyEvidence,
  type UnifiedSharedAdvisoryBudget
} from './unified-rl-critic';
import {
  applySessionFactorCalibration,
  type FactorCalibrationResult,
  type SessionFactorEvidence
} from './adaptive-factor-calibrator';
import {
  detectOnlineRegimeTransition,
  type OnlineRegimeTransition
} from './online-regime-transition';
import {
  evaluateLossReentryGuard,
  type LossReentryGuard,
  type RecentExecutionTrade
} from './loss-reentry-guard';
import {
  buildBoundedExpertBlend,
  rebaseBoundedExpertBlend,
  type BoundedExpertBlendAudit,
  type CoordinatorExpertOpinion,
  type CoordinatorExpertPortfolio
} from './bounded-expert-coordinator';
import { getUnifiedCurrentDecisionState } from './unified-current-decision-state';
import {
  computeStageAForwardShadow,
  materializeStageAForwardEvidence,
  OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES,
  type StageAForwardResult
} from './stage-a-exact-shadow';
import { scheduleTradePathClassifierDecisionShadow } from './trade-path-classifier-shadow';

type ModelVersion = {
  modelVersion?: string;
  modelType?: string;
  trainingSymbol?: string;
  algorithm?: string;
  architecture?: string;
  featureSet?: string[];
  bundleId?: string | null;
  stateVersion?: string;
  labelContract?: Record<string, unknown>;
  inputContract?: Record<string, unknown>;
  trainingPeriod?: { symbols?: unknown };
  status?: string;
};
type UnifiedBundle = {
  bundleId?: string;
  trainingSymbol?: string;
  heads?: ModelVersion[];
  candidateShadow?: boolean;
  executionEligible?: boolean;
  requestedAlgorithm?: string | null;
};
type DatasetRow = {
  timestamp?: unknown;
  symbol?: unknown;
  features?: unknown;
  marketStructureFeatures?: unknown;
  featureNames?: unknown;
  price?: unknown;
  atr?: unknown;
  riskDistance?: unknown;
  targetDistance?: unknown;
  transactionCost?: unknown;
  spreadPoints?: unknown;
  isNewsBlackout?: unknown;
  calendarQuality?: unknown;
  calendarEventTypeId?: unknown;
  newsQuality?: unknown;
  newsDirectionalScore?: unknown;
  newsConfidence?: unknown;
  newsHighImpact?: unknown;
  newsRecentHighImpact?: unknown;
  newsConflict?: unknown;
  newsObservedDirectionalScore?: unknown;
  newsObservedConfidence?: unknown;
  newsObservedRecentHighImpact?: unknown;
  newsObservedConflict?: unknown;
  newsConflictPolicy?: unknown;
  newsSourceCount?: unknown;
  newsAgeMinutes?: unknown;
  crossMarketContext?: unknown;
  marketStructureContext?: unknown;
  validTimeframes?: unknown;
  missingTimeframes?: unknown;
  horizonMinutes?: unknown;
  stateVersion?: unknown;
  candle?: { open?: unknown; high?: unknown; low?: unknown; close?: unknown; spreadPoints?: unknown }
};
type Prediction = { prediction?: -1 | 0 | 1; confidence?: number; probabilities?: Record<string, number>; decision_threshold?: number; abstained?: boolean };
type FeedbackModel = HorizonFeedbackEvidence & {
  modelVersion?: string;
  modelType?: string;
};
type FeedbackExpert = HorizonFeedbackEvidence & {
  expertKey?: string;
  modelType?: string;
  algorithm?: string;
  stateVersion?: string;
  labelContractVersion?: string;
  sourceVersionCount?: number;
};
type FeedbackSummary = {
  models?: FeedbackModel[];
  experts?: FeedbackExpert[];
};
type ApiEnvelope<T> = { success?: boolean; data?: T; error?: string | null };
type HeadResult = { horizonMinutes: number; modelVersion: string | null; prediction: -1 | 0 | 1 | null; confidence: number; pUp: number; pDown: number; pFlat: number; status: 'predicted' | 'waiting' | 'failed'; detail: string; feedbackRecorded?: boolean; feedbackError?: string };
export type UnifiedInferenceMode = 'approved_shadow' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'learning_canary' | 'waiting';
type ProposedDecision = 'buy' | 'sell' | 'abstain' | 'waiting';
export type UnifiedSideEffect = 'prediction_record' | 'decision_record' | 'paper_mark' | 'signal_generate' | 'paper_open' | 'risk_guard' | 'mt5_order';
export type UnifiedInferenceResult = {
  symbol: string;
  timestamp?: string;
  bundleId?: string;
  decisionKey?: string;
  decision: 'buy' | 'sell' | 'abstain' | 'waiting' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'learning_canary';
  action?: 'buy' | 'sell' | 'no_trade' | 'waiting';
  dominantDirection?: 'buy' | 'sell';
  executionStage: UnifiedInferenceMode;
  executionEligible: boolean;
  shadowDecision?: ProposedDecision;
  confidence: number;
  directionalMass?: number;
  conditionalConfidence?: number;
  confidenceBasis?: 'unconditional_direction_probability';
  edgeR: number;
  newsBlackout: boolean;
  newsQuality?: string;
  newsScore?: number;
  newsConflict?: boolean;
  calendarQuality: string;
  heads: HeadResult[];
  reasons: string[];
  paper?: string;
  demoExecution?: string;
  attribution?: Record<string, unknown>;
  gateChecks?: Record<string, unknown>[];
  marketSnapshot?: Record<string, unknown>;
  signalId?: string;
  executionSnapshot?: Record<string, unknown>;
  router?: HorizonRouterResult;
  numericEvent?: NumericEventContext;
  rlPolicyEvidence?: UnifiedRlPolicyEvidence;
  factorCalibration?: FactorCalibrationResult;
  regimeTransition?: OnlineRegimeTransition;
  reentryGuard?: LossReentryGuard;
  expertBlend?: BoundedExpertBlendAudit & Record<string, unknown>;
};

export type UnifiedDecisionJournalContext = {
  riskDecision: Record<string, unknown>;
  featureNames: string[];
  features: number[];
  featureVectorHash: string;
  stateVersion: string;
  labelContractVersion: string;
  trainingSymbol: string;
  coordinatorBundleId?: string;
  sourceModelVersions?: Record<string, string> | null;
  sourceModelVersionsHash?: string | null;
};

/**
 * Build both the immutable pre-execution journal write and its idempotent
 * post-execution update from one lineage contract. Learning-canary writes are
 * rejected by the API if even one of these fields disappears on a retry, so
 * callers must never reconstruct the second payload independently.
 */
export function buildUnifiedDecisionJournalPayload(
  decisionRecord: UnifiedInferenceResult,
  context: UnifiedDecisionJournalContext
): Record<string, unknown> {
  const learningCanary = decisionRecord.executionStage === 'learning_canary';
  return {
    ...decisionRecord,
    riskDecision: context.riskDecision,
    featureNames: context.featureNames,
    features: context.features,
    featureVectorHash: context.featureVectorHash,
    stateVersion: context.stateVersion,
    labelContractVersion: context.labelContractVersion,
    trainingSymbol: context.trainingSymbol,
    coordinatorBundleId: context.coordinatorBundleId,
    sourceModelVersions: context.sourceModelVersions ?? undefined,
    sourceModelVersionsHash: learningCanary
      ? context.sourceModelVersionsHash ?? undefined
      : undefined,
    featureCount: context.features.length,
    trainingScopeContract: learningCanary
      ? 'single-symbol-supervised-v1'
      : undefined,
    experienceUse: learningCanary
      ? 'explicit_tagged_experience_only'
      : undefined,
    explorationOnly: learningCanary,
    promotionEligible: !learningCanary,
    approvedPerformanceEligible: !learningCanary,
    automaticApprovalAllowed: !learningCanary
  };
}

export type UnifiedInferenceRuntimeSummary = {
  failed: number;
  ready: number;
  candidateShadow: number;
  candidatePaper: number;
  candidateDemo: number;
  learningCanary: number;
  marketSessionClosed: number;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const inferenceBase = (): string => (process.env.MODEL_INFERENCE_URL ?? 'http://localhost:5003').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
const symbols = (): string[] => (process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD').split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);
const finite = (value: unknown, fallback = 0): number => typeof value === 'number' && Number.isFinite(value) ? value : fallback;
const objectValue = (value: unknown): Record<string, unknown> => value && typeof value === 'object' && !Array.isArray(value)
  ? value as Record<string, unknown>
  : {};
const unique = (values: string[]): string[] => [...new Set(values.filter(Boolean))];
const headHorizons = [5, 15, 30] as const;
const unifiedStateVersion = UNIFIED_STATE_VERSION;
const unifiedLabelContractVersion = UNIFIED_DIRECTION_LABEL_CONTRACT_VERSION;
const unifiedCostModel = 'spread_plus_max_25pct_spread_3pct_risk_v1';
const paperEnabled = (): boolean => (process.env.UNIFIED_MARKET_PAPER_ENABLED ?? 'true').toLowerCase() === 'true'
  && (process.env.PAPER_TRADING_ENABLED ?? 'true').toLowerCase() !== 'false';
const lastPaperTimestamp = new Map<string, string>();
let lastSuccessfulNewsFeedAtMs: number | null = null;
let factorEvidenceCache: {
  fetchedAt: number;
  sessions: SessionFactorEvidence[];
} | null = null;
const coordinatorExpertRouterCache = new Map<string, {
  fetchedAt: number;
  value: CoordinatorExpertPortfolio;
}>();

export type UnifiedCandidateDemoTransientReset = {
  candidateDemoAttemptMarkersCleared: number;
  paperAndShadowMarkersPreserved: number;
  newsFreshnessEvidencePreserved: boolean;
};

/**
 * Permit one fresh risk re-check for the current Unified Demo candle without
 * touching paper/shadow state.  The decision key, Signal id and broker
 * execution id remain deterministic, so API uniqueness and the durable MT5
 * ledger still make a replay idempotent.  News freshness is evidence, not a
 * cooldown, and must never be reset into a falsely-fresh state.
 */
export function resetUnifiedCandidateDemoTransientState(): UnifiedCandidateDemoTransientReset {
  let candidateDemoAttemptMarkersCleared = 0;
  for (const key of lastPaperTimestamp.keys()) {
    if (!key.startsWith('candidate_demo:') && !key.startsWith('learning_canary:')) continue;
    lastPaperTimestamp.delete(key);
    candidateDemoAttemptMarkersCleared += 1;
  }
  return {
    candidateDemoAttemptMarkersCleared,
    paperAndShadowMarkersPreserved: lastPaperTimestamp.size,
    newsFreshnessEvidencePreserved: lastSuccessfulNewsFeedAtMs !== null
  };
}

/**
 * Collector health and relevant-news recency are deliberately different
 * signals.  A quiet, healthy feed must not be reported as stale merely
 * because no new EURUSD/XAUUSD headline arrived in the last 30 minutes.
 */
export function recordSuccessfulNewsFeedCollection(
  at: string | number | Date = Date.now()
): void {
  const value = at instanceof Date ? at.getTime() : typeof at === 'number'
    ? at
    : Date.parse(at);
  if (Number.isFinite(value)) lastSuccessfulNewsFeedAtMs = value;
}

export function successfulNewsFeedAgeSeconds(nowMs = Date.now()): number | undefined {
  if (lastSuccessfulNewsFeedAtMs === null) return undefined;
  return Math.max(0, (nowMs - lastSuccessfulNewsFeedAtMs) / 1_000);
}

/**
 * The dataset can only infer feed health from persisted clusters. A healthy
 * collection cycle with no symbol-relevant headline therefore arrives as
 * `missing`, even though its correct trading meaning is `empty`. Resolve that
 * ambiguity from the Worker's independent collector heartbeat without ever
 * turning a stale/unknown collector into healthy news evidence.
 */
export function effectiveUnifiedNewsQuality(
  reportedQuality: unknown,
  collectorAgeSeconds = successfulNewsFeedAgeSeconds(),
  maximumCollectorAgeSeconds = Math.max(
    60,
    Number.parseInt(process.env.STALE_NEWS_DATA_MAX_SECONDS ?? '1800', 10)
      || 1_800
  )
): 'observed' | 'empty' | 'missing' {
  const reported = String(reportedQuality ?? 'missing').toLowerCase();
  if (reported === 'observed' || reported === 'empty') return reported;
  return typeof collectorAgeSeconds === 'number'
    && Number.isFinite(collectorAgeSeconds)
    && collectorAgeSeconds >= 0
    && collectorAgeSeconds <= maximumCollectorAgeSeconds
    ? 'empty'
    : 'missing';
}

const explicitTrue = (value: unknown): boolean => String(value ?? '').trim().toLowerCase() === 'true';

export const UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER =
  'UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKED';

export type UnifiedLearningCanaryXauusdOffSessionExecutionGuard = {
  contractVersion: 'unified-learning-canary-xauusd-off-session-execution-guard-v1';
  configKey: 'UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED';
  enabled: boolean;
  mode: UnifiedInferenceMode;
  symbol: string;
  session: string;
  laneMatched: boolean;
  symbolMatched: boolean;
  sessionMatched: boolean;
  blocked: boolean;
  blocker: typeof UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER | null;
  decisionTelemetryPreserved: true;
  preflightAllowed: boolean;
  orderAllowed: boolean;
};

/**
 * Optional execution-only circuit breaker for the one empirically weak slice
 * of rejected-model Demo exploration. It deliberately does not change the
 * model's directional decision: the decision and its full journal evidence
 * are still persisted, while preflight, Signal creation and MT5 submission
 * are suppressed at the final Worker boundary.
 */
export function unifiedLearningCanaryXauusdOffSessionExecutionGuard(
  input: {
    mode: UnifiedInferenceMode;
    symbol: string;
    session: string;
  },
  env: NodeJS.ProcessEnv = process.env
): UnifiedLearningCanaryXauusdOffSessionExecutionGuard {
  const enabled = explicitTrue(
    env.UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED
  );
  const symbol = input.symbol.trim().toUpperCase();
  const session = input.session.trim().toLowerCase();
  const laneMatched = input.mode === 'learning_canary';
  const symbolMatched = symbol === 'XAUUSD';
  const sessionMatched = session === 'off_session';
  const blocked = enabled && laneMatched && symbolMatched && sessionMatched;
  return {
    contractVersion:
      'unified-learning-canary-xauusd-off-session-execution-guard-v1',
    configKey:
      'UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_GUARD_ENABLED',
    enabled,
    mode: input.mode,
    symbol,
    session,
    laneMatched,
    symbolMatched,
    sessionMatched,
    blocked,
    blocker: blocked
      ? UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER
      : null,
    decisionTelemetryPreserved: true,
    preflightAllowed: !blocked,
    orderAllowed: !blocked
  };
}

/**
 * Candidate paper exploration is an opt-in research lane. It is intentionally
 * independent from the direct Demo lane below, and enabling Live always closes
 * it even if a paper flag was accidentally left on.
 */
export function unifiedCandidatePaperEnvironmentReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons: string[] = [];
  if (!explicitTrue(env.UNIFIED_CANDIDATE_PAPER_ENABLED)) reasons.push('CANDIDATE_PAPER_DISABLED');
  if (String(env.TRADING_MODE ?? 'demo').trim().toLowerCase() !== 'demo') reasons.push('CANDIDATE_PAPER_REQUIRES_DEMO_MODE');
  if (explicitTrue(env.LIVE_TRADING_ENABLED)) reasons.push('CANDIDATE_PAPER_BLOCKED_WHEN_LIVE_ENABLED');
  return reasons;
}

const candidatePaperEnabled = (): boolean =>
  unifiedCandidatePaperEnvironmentReasons().length === 0;

export function unifiedCandidateDemoExecutionEnvironmentReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons: string[] = [];
  if (!explicitTrue(env.UNIFIED_CANDIDATE_DEMO_DIRECT_ENABLED)) reasons.push('UNIFIED_CANDIDATE_DEMO_DIRECT_DISABLED');
  if (!explicitTrue(env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED)) reasons.push('UNIFIED_CANDIDATE_DEMO_EXECUTION_DISABLED');
  if (String(env.TRADING_MODE ?? 'demo').trim().toLowerCase() !== 'demo') reasons.push('UNIFIED_CANDIDATE_DEMO_MODE_REQUIRED');
  if (explicitTrue(env.LIVE_TRADING_ENABLED)) reasons.push('UNIFIED_CANDIDATE_DEMO_BLOCKED_WHEN_LIVE_ENABLED');
  if (!explicitTrue(env.AUTO_TRADE_ENABLED)) reasons.push('AUTO_TRADE_DISABLED');
  if (explicitTrue(env.SIGNAL_ONLY_MODE ?? 'true')) reasons.push('SIGNAL_ONLY_MODE_ACTIVE');
  return unique(reasons);
}

const candidateDemoExecutionEnabled = (): boolean =>
  unifiedCandidateDemoExecutionEnvironmentReasons().length === 0;

export function unifiedLearningCanaryEnvironmentReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons: string[] = [];
  if (!explicitTrue(env.UNIFIED_LEARNING_CANARY_ENABLED)) reasons.push('UNIFIED_LEARNING_CANARY_DISABLED');
  if (String(env.TRADING_MODE ?? 'demo').trim().toLowerCase() !== 'demo') reasons.push('UNIFIED_LEARNING_CANARY_DEMO_MODE_REQUIRED');
  if (explicitTrue(env.LIVE_TRADING_ENABLED)) reasons.push('UNIFIED_LEARNING_CANARY_BLOCKED_WHEN_LIVE_ENABLED');
  if (!explicitTrue(env.AUTO_TRADE_ENABLED)) reasons.push('AUTO_TRADE_DISABLED');
  if (explicitTrue(env.SIGNAL_ONLY_MODE ?? 'true')) reasons.push('SIGNAL_ONLY_MODE_ACTIVE');
  return unique(reasons);
}

const learningCanaryEnabled = (): boolean =>
  unifiedLearningCanaryEnvironmentReasons().length === 0;

export function unifiedCandidateRejectedDemoExplorationEnvironmentReasons(
  env: NodeJS.ProcessEnv = process.env
): string[] {
  const reasons = unifiedCandidateDemoExecutionEnvironmentReasons(env);
  // This switch used to permit quality-gate-rejected models to place Demo
  // orders. Runtime settings and a stale .env must never be able to reopen
  // that loss-producing lane. Rejected artifacts remain useful for Shadow
  // inference/feedback only.
  reasons.push('UNIFIED_CANDIDATE_REJECTED_EXECUTION_FORBIDDEN');
  return unique(reasons);
}

const candidateRejectedDemoExplorationEnabled = (): boolean =>
  unifiedCandidateRejectedDemoExplorationEnvironmentReasons().length === 0;

/**
 * This is the hard side-effect boundary for the unified coordinator. Only a
 * coherent bundle may enter the explicit direct-Demo lane. Quality-passed
 * heads use the normal candidate lane. Rejected heads are Shadow/Paper only;
 * no environment or runtime setting can grant them broker authority. No mode
 * here can authorize Live execution.
 */
export function unifiedSideEffectAllowed(
  mode: UnifiedInferenceMode,
  effect: UnifiedSideEffect,
  _allowCandidateDemoExecution = false
): boolean {
  // Marking is lifecycle/risk management for positions that already exist;
  // it must continue even when the current model bundle becomes unavailable,
  // stale, rejected, or is being retrained. Treating it like a new-entry side
  // effect can freeze SL/TP/time exits for hours.
  if (effect === 'paper_mark') return true;
  if (effect === 'prediction_record' || effect === 'decision_record') return mode !== 'waiting';
  if (mode === 'candidate_demo' || mode === 'learning_canary') {
    return effect === 'signal_generate' || effect === 'risk_guard' || effect === 'mt5_order';
  }
  if (mode === 'approved_shadow' || mode === 'candidate_paper') {
    return effect === 'signal_generate' || effect === 'paper_open';
  }
  return false;
}

function bundleMatchesStatuses(bundle: UnifiedBundle | null, statuses: readonly string[], expectedSymbol?: string): boolean {
  if (!bundle?.bundleId || !Array.isArray(bundle.heads) || bundle.heads.length !== headHorizons.length) return false;
  const trainingSymbol = String(bundle.trainingSymbol ?? '').trim().toUpperCase();
  const normalizedExpected = expectedSymbol?.trim().toUpperCase();
  if (!trainingSymbol || (normalizedExpected && trainingSymbol !== normalizedExpected)) return false;
  const allowed = new Set(statuses);
  const expected = new Set(headHorizons.map((horizon) => `unified_market_${horizon}m`));
  return bundle.heads.every((head) => expected.has(String(head.modelType))
    && String(head.bundleId ?? '') === bundle.bundleId
    && String(head.trainingSymbol ?? '').trim().toUpperCase() === trainingSymbol
    && allowed.has(String(head.status ?? ''))
    // A coherent bundle is not enough by itself: all heads must carry the
    // exact state/label/cost contract used by the current coordinator.
    // Otherwise a stale candidate can be selected and only fail later, after
    // it has already influenced paper marks or feedback.
    && head.stateVersion === unifiedStateVersion
    && flatTechnicalInputCompatible(head)
    && (
      !bundle.requestedAlgorithm
      || String(head.algorithm ?? '').trim().toLowerCase() === bundle.requestedAlgorithm.trim().toLowerCase()
    )
    && labelContractMatches(head))
    && new Set(bundle.heads.map((head) => head.modelType)).size === headHorizons.length;
}

function flatTechnicalInputCompatible(model: ModelVersion): boolean {
  const architecture = String(model.architecture ?? '').trim().toLowerCase();
  const inputKind = String(model.inputContract?.kind ?? '').trim().toLowerCase();
  const sequenceContract = String(model.labelContract?.sequenceContractVersion ?? '').trim();
  // The coordinator below sends one flat feature vector to
  // /predict/technical. Sequence challengers require a B×T×F envelope and
  // have their own isolated research inference runners. Never let a newer
  // TCN/PatchTST artifact leak into the flat candidate-demo lane.
  return inputKind !== 'causal_sequence'
    && sequenceContract.length === 0
    && architecture !== 'causal_tcn_v1'
    && architecture !== 'patchtst_v1';
}

export function selectUnifiedInferenceBundle(
  approved: UnifiedBundle | null,
  candidate: UnifiedBundle | null,
  allowCandidatePaper = false,
  allowCandidateDemo = false,
  _allowRejectedCandidateDemoExploration = false,
  expectedSymbol?: string
): { bundle: UnifiedBundle | null; mode: UnifiedInferenceMode; executionEligible: boolean } {
  if (bundleMatchesStatuses(approved, ['approved', 'deployed'], expectedSymbol)) {
    return { bundle: approved, mode: 'approved_shadow', executionEligible: true };
  }
  if (candidate?.candidateShadow === true
    && candidate.executionEligible === false
    && bundleMatchesStatuses(candidate, ['trained', 'rejected'], expectedSymbol)) {
    const passedEveryHead = bundleMatchesStatuses(candidate, ['trained'], expectedSymbol);
    return {
      bundle: candidate,
      mode: allowCandidateDemo
        && passedEveryHead
        ? 'candidate_demo'
        : allowCandidatePaper
          ? 'candidate_paper'
          : 'candidate_shadow',
      executionEligible: false
    };
  }
  return { bundle: null, mode: 'waiting', executionEligible: false };
}

export function selectUnifiedLearningCanaryBundle(
  candidate: UnifiedBundle | null,
  enabled: boolean,
  expectedSymbol: string
): { bundle: UnifiedBundle | null; mode: UnifiedInferenceMode; executionEligible: boolean } | null {
  if (!enabled
    || candidate?.candidateShadow !== true
    || candidate.executionEligible !== false
    || !bundleMatchesStatuses(candidate, ['trained', 'rejected'], expectedSymbol)
    || bundleMatchesStatuses(candidate, ['trained'], expectedSymbol)) return null;
  return {
    bundle: candidate,
    mode: 'learning_canary',
    // This flag describes production eligibility. The canary remains false
    // even though its isolated Demo-only boundary may authorize an order.
    executionEligible: false
  };
}

export function unifiedPaperDecisionKey(
  bundleId: string | null | undefined,
  symbol: string,
  timestamp: string,
  lane: 'approved_shadow' | 'candidate_shadow' | 'candidate_paper' | 'candidate_demo' | 'learning_canary' | 'waiting' = 'approved_shadow'
): string {
  const laneSuffix = lane === 'approved_shadow' ? '' : `:${lane}`;
  return `unified:${unifiedStateVersion}:${bundleId ?? 'missing_bundle'}:${symbol}:${timestamp}${laneSuffix}`;
}

/**
 * Summarize a coordinator cycle for its heartbeat.
 *
 * `decision` describes what happened for a symbol, while `executionStage`
 * describes which bundle lane was selected. During a closed market a valid
 * candidate-shadow bundle deliberately returns `decision=waiting`, so using
 * the decision value to detect the bundle incorrectly reports "no bundle".
 */
export function summarizeUnifiedInferenceRuntime(
  results: UnifiedInferenceResult[]
): UnifiedInferenceRuntimeSummary {
  return {
    failed: results.filter((item) =>
      item.decision === 'waiting'
      && item.reasons.some((reason) =>
        reason.includes('FAILED')
        || reason.includes('HTTP')
        || reason.includes('INVALID')
      )
    ).length,
    ready: results.filter((item) =>
      item.heads.length === headHorizons.length
      && item.heads.every((head) => head.status === 'predicted')
    ).length,
    candidateShadow: results.filter((item) => item.executionStage === 'candidate_shadow').length,
    candidatePaper: results.filter((item) => item.executionStage === 'candidate_paper').length,
    candidateDemo: results.filter((item) => item.executionStage === 'candidate_demo').length,
    learningCanary: results.filter((item) => item.executionStage === 'learning_canary').length,
    marketSessionClosed: results.filter((item) => item.reasons.includes('MARKET_SESSION_CLOSED')).length
  };
}

function labelContractMatches(model: ModelVersion): boolean {
  const contract = model.labelContract ?? {};
  const stopAtrMultiplier = Math.max(.5, Number.parseFloat(process.env.UNIFIED_STOP_ATR_MULTIPLIER ?? '.75') || .75);
  const minimumRiskReward = Math.max(2, Number.parseFloat(process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2') || 2);
  return String(contract.version ?? '') === unifiedLabelContractVersion
    && String(contract.costModel ?? '') === unifiedCostModel
    && Math.abs(finite(contract.stopAtrMultiplier) - stopAtrMultiplier) <= 1e-9
    && Math.abs(finite(contract.minimumRiskReward) - minimumRiskReward) <= 1e-9
    && Math.abs(finite(contract.targetAtrMultiplier) - (stopAtrMultiplier * minimumRiskReward)) <= 1e-9;
}

async function json<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null) as T | { detail?: unknown; error?: unknown } | null;
  if (!response.ok || payload === null) {
    const item = payload && typeof payload === 'object' ? payload as Record<string, unknown> : {};
    throw new Error(String(item.detail ?? item.error ?? `HTTP_${response.status}`));
  }
  return payload as T;
}
async function getApi<T>(
  path: string,
  internal = false,
  timeoutMs = 90_000
): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { headers: internal ? { 'x-internal-secret': secret() } : undefined, signal: AbortSignal.timeout(timeoutMs) });
  const payload = await json<ApiEnvelope<T>>(response);
  if (payload.success !== true || payload.data === undefined) throw new Error(payload.error ?? 'API_RESPONSE_INVALID');
  return payload.data;
}

async function factorCalibrationSessions(
  requestedSymbol: string
): Promise<SessionFactorEvidence[]> {
  const normalizedSymbol = requestedSymbol.trim().toUpperCase();
  const cacheMs = Math.max(
    60_000,
    (Number.parseInt(
      process.env.UNIFIED_FACTOR_CALIBRATOR_CACHE_SECONDS ?? '300',
      10
    ) || 300) * 1_000
  );
  if (
    factorEvidenceCache
    && Date.now() - factorEvidenceCache.fetchedAt < cacheMs
  ) return factorEvidenceCache.sessions.filter((item) =>
    String(item.symbol ?? '').trim().toUpperCase() === normalizedSymbol);
  try {
    const report = await getApi<Record<string, unknown>>(
      '/reports/decision-learning',
      true
    );
    const scorecards = report.learningScorecards
      && typeof report.learningScorecards === 'object'
      ? report.learningScorecards as Record<string, unknown>
      : {};
    const sessions = Array.isArray(scorecards.monthlySymbolSessionFactors)
      ? scorecards.monthlySymbolSessionFactors as SessionFactorEvidence[]
      : [];
    factorEvidenceCache = { fetchedAt: Date.now(), sessions };
    return sessions.filter((item) =>
      String(item.symbol ?? '').trim().toUpperCase() === normalizedSymbol);
  } catch {
    return (factorEvidenceCache?.sessions ?? []).filter((item) =>
      String(item.symbol ?? '').trim().toUpperCase() === normalizedSymbol);
  }
}

function sessionFromState(featureNames: string[], features: number[]): string {
  const byName = new Map(featureNames.map((name, index) => [
    name,
    finite(features[index])
  ]));
  const values = [
    ['asia', finite(byName.get('session_asia'))],
    ['london', finite(byName.get('session_london'))],
    ['new_york', finite(byName.get('session_new_york'))],
    ['overlap', finite(byName.get('session_overlap'))]
  ] as const;
  return [...values].sort((left, right) => right[1] - left[1])[0]?.[1]
    ? [...values].sort((left, right) => right[1] - left[1])[0]![0]
    : 'off_session';
}
async function postApi<T>(path: string, body: unknown, internal = false): Promise<T> {
  const response = await fetch(`${apiBase()}/v1${path}`, { method: 'POST', headers: { 'content-type': 'application/json', ...(internal ? { 'x-internal-secret': secret() } : {}) }, body: JSON.stringify(body), signal: AbortSignal.timeout(30_000) });
  const payload = await json<ApiEnvelope<T>>(response);
  if (payload.success !== true || payload.data === undefined) throw new Error(payload.error ?? 'API_RESPONSE_INVALID');
  return payload.data;
}
async function getApprovedBundle(symbol: string): Promise<UnifiedBundle | null> {
  const query = new URLSearchParams({ allowTrained: 'false', symbol });
  return getApi<UnifiedBundle | null>(`/models/unified-market/latest-bundle?${query.toString()}`);
}
async function getCandidateShadowBundle(symbol: string): Promise<UnifiedBundle | null> {
  const algorithm = (
    process.env.UNIFIED_MARKET_TRAINING_ALGORITHM ?? 'lightgbm'
  ).trim().toLowerCase();
  const requested = await getApi<UnifiedBundle | null>(
    `/models/unified-market/latest-candidate-shadow-bundle?algorithm=${encodeURIComponent(algorithm)}&symbol=${encodeURIComponent(symbol)}`,
    true
  );
  if (requested || algorithm !== 'lightgbm_hurdle') return requested;
  // A first hurdle bundle takes several minutes to produce. Keep the existing
  // rejected-model Demo exploration lane observable during that one-time
  // migration; quality gates and every Live boundary remain unchanged. The
  // requested hurdle bundle wins automatically as soon as it exists.
  return getApi<UnifiedBundle | null>(
    `/models/unified-market/latest-candidate-shadow-bundle?algorithm=lightgbm&symbol=${encodeURIComponent(symbol)}`,
    true
  );
}

async function getCoordinatorExpertPortfolio(
  symbol: string
): Promise<CoordinatorExpertPortfolio | null> {
  const normalizedSymbol = symbol.trim().toUpperCase();
  const cached = coordinatorExpertRouterCache.get(normalizedSymbol);
  if (cached && Date.now() - cached.fetchedAt < 60_000) return cached.value;
  try {
    const query = new URLSearchParams({ symbol: normalizedSymbol });
    const value = await getApi<CoordinatorExpertPortfolio>(
      `/models/experts/coordinator-router?${query.toString()}`,
      true,
      1_500
    );
    if (
      value?.contractVersion !== 'algorithm-expert-portfolio-v2'
      || value === null
      || typeof value !== 'object'
    ) return null;
    coordinatorExpertRouterCache.set(normalizedSymbol, {
      fetchedAt: Date.now(),
      value
    });
    return value;
  } catch {
    return null;
  }
}

async function getExactCoordinatorExpertOpinions(
  symbol: string,
  timestamp: string
): Promise<CoordinatorExpertOpinion[]> {
  try {
    const query = new URLSearchParams({ symbol, timestamp });
    const response = await getApi<{
      contractVersion?: unknown;
      executionAuthority?: unknown;
      opinions?: CoordinatorExpertOpinion[];
    }>(
      `/models/predictions/coordinator-opinions?${query.toString()}`,
      true,
      2_000
    );
    if (
      response.contractVersion !== 'exact-current-shadow-expert-opinions-v1'
      || response.executionAuthority !== false
    ) return [];
    return Array.isArray(response.opinions) ? response.opinions.slice(0, 32) : [];
  } catch {
    return [];
  }
}
async function predict(model: ModelVersion, features: number[], featureNames: string[], symbol: string, timestamp: string): Promise<Prediction> {
  const response = await fetch(`${inferenceBase()}/predict/technical`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ model_version: model.modelVersion, model_type: model.modelType, features, feature_names: featureNames, timestamp, symbol, timeframe: 'M1' }), signal: AbortSignal.timeout(45_000) });
  return json<Prediction>(response);
}

async function feedbackByHorizon(
  models: Map<number, ModelVersion | null>,
  symbol: string
): Promise<Partial<Record<HorizonMinutes, HorizonFeedbackEvidence>>> {
  try {
    // Routing needs expert evidence only. The full feedback document includes
    // every model version and is intentionally avoided on the 60-second
    // inference path to keep API heap/aggregation pressure bounded.
    const summary = await getApi<FeedbackSummary>('/models/feedback?compact=router');
    const exactModels = summary.models ?? [];
    const output: Partial<Record<HorizonMinutes, HorizonFeedbackEvidence>> = {};
    for (const horizon of headHorizons) {
      const model = models.get(horizon);
      if (String(model?.trainingSymbol ?? '').trim().toUpperCase()
        !== symbol.trim().toUpperCase()) continue;
      const match = exactModels.find((item) =>
        String(item.modelVersion ?? '') === String(model?.modelVersion ?? '')
        && String(item.modelType ?? '') === String(model?.modelType ?? '')
      );
      if (!model?.modelVersion || !match) continue;
      output[horizon] = {
        labeledPredictions: finite(match.labeledPredictions),
        activePredictions: finite(match.activePredictions),
        activeHitRate: finite(match.activeHitRate),
        netDirectionalReturn: finite(match.netDirectionalReturn),
        averageDirectionalReturn: finite(match.averageDirectionalReturn),
        lastLabeledAt: match.lastLabeledAt,
        lastEvidenceAt: match.lastEvidenceAt,
        // Preserve the API's prequential day/week/month evidence. Dropping
        // these windows made the router fall back to lifetime/current-version
        // evidence and effectively disabled the intended rapid adaptation.
        windows: match.windows
      };
    }
    return output;
  } catch {
    return {};
  }
}

function directionProbability(
  heads: HeadResult[],
  direction: 'buy' | 'sell',
  horizonWeights: Partial<Record<HorizonMinutes, number>> = {
    5: .15,
    15: .25,
    30: .60
  }
): number {
  const usable = heads.filter((head) => head.status === 'predicted');
  if (!usable.length) return 0;
  const total = usable.reduce(
    (sum, head) => sum + finite(horizonWeights[head.horizonMinutes as HorizonMinutes]),
    0
  );
  const probability = usable.reduce(
    (sum, head) => sum + (
      (direction === 'buy' ? head.pUp : head.pDown)
      * finite(horizonWeights[head.horizonMinutes as HorizonMinutes])
    ),
    0
  ) / Math.max(total, Number.EPSILON);
  return Math.max(0, Math.min(1, probability));
}

const clip = (value: number, minimum = -1, maximum = 1): number =>
  Math.max(minimum, Math.min(maximum, Number.isFinite(value) ? value : 0));
const squash = (value: number): number => clip(Math.tanh(value));

export function buildUnifiedMarketLearningContext(
  featureNames: string[],
  features: number[],
  row: DatasetRow
): Record<string, unknown> {
  const byName = new Map<string, number>();
  featureNames.forEach((name, index) => {
    const value = features[index];
    if (typeof value === 'number' && Number.isFinite(value)) byName.set(name, value);
  });
  const valuesMatching = (pattern: RegExp): number[] => [...byName.entries()]
    .filter(([name]) => pattern.test(name))
    .map(([, value]) => value);
  const mean = (values: number[]): number =>
    values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
  const numericEvent = buildNumericEventContext({
    featureNames,
    features,
    calendarQuality: row.calendarQuality,
    calendarEventTypeId: row.calendarEventTypeId,
    isNewsBlackout: row.isNewsBlackout
  });
  return {
    schemaVersion: 'exit-market-context-v1',
    trendRaw: squash(mean(valuesMatching(/_(?:ema_spread_atr|trend_direction)$/))),
    momentumRaw: squash(mean(valuesMatching(/_(?:return_1|return_3|return_12|body_atr|close_location)$/))),
    volatilityLevel: squash(mean(valuesMatching(/_(?:atr_pct|realized_volatility|parkinson_volatility|garman_klass_volatility)$/).map(Math.abs))),
    newsDirectionalScore: clip(finite(row.newsDirectionalScore)),
    calendarRisk: row.isNewsBlackout === true
      ? 1
      : String(row.calendarQuality ?? 'missing') === 'missing' ? .5 : 0,
    newsBlackout: row.isNewsBlackout === true,
    newsQuality: String(row.newsQuality ?? 'missing'),
    calendarQuality: String(row.calendarQuality ?? 'missing'),
    numericEvent
  };
}

export type UnifiedFactorSnapshotInput = {
  featureNames: string[];
  features: number[];
  direction: 'buy' | 'sell';
  heads: HeadResult[];
  row: DatasetRow;
  confidence: number;
  edgeR: number;
  directionalMass?: number;
  conditionalConfidence?: number;
  bundleId?: string | null;
  minProbability: number;
  minEdgeR: number;
  router?: HorizonRouterResult;
  regimeTransition?: OnlineRegimeTransition;
};

/**
 * Compact, interpretable snapshot carried with the trade from decision to
 * outcome. It is intentionally not labelled as SHAP or causal attribution;
 * the later scorecard measures prequential association with realized R.
 */
export function buildUnifiedFactorSnapshot(
  input: UnifiedFactorSnapshotInput
): Record<string, unknown> {
  const byName = new Map<string, number>();
  input.featureNames.forEach((name, index) => {
    const value = input.features[index];
    if (typeof value === 'number' && Number.isFinite(value)) byName.set(name, value);
  });
  const valuesMatching = (pattern: RegExp): number[] => [...byName.entries()]
    .filter(([name]) => pattern.test(name))
    .map(([, value]) => value);
  const mean = (values: number[]): number =>
    values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
  const side = input.direction === 'buy' ? 1 : -1;
  const numericEvent = buildNumericEventContext({
    featureNames: input.featureNames,
    features: input.features,
    calendarQuality: input.row.calendarQuality,
    calendarEventTypeId: input.row.calendarEventTypeId,
    isNewsBlackout: input.row.isNewsBlackout
  });
  const trendRaw = mean(valuesMatching(/_(?:ema_spread_atr|trend_direction)$/));
  const momentumRaw = mean(valuesMatching(/_(?:return_1|return_3|return_12|body_atr|close_location)$/));
  const momentumAccelerationRaw = mean(valuesMatching(/_return_acceleration_3_6$/));
  const volumeAccelerationRaw = mean(valuesMatching(/_volume_acceleration_3_20$/));
  const rangeAccelerationRaw = mean(valuesMatching(/_range_acceleration_1_5$/));
  const spreadStressRaw = mean(valuesMatching(/_spread_acceleration_1_20$/));
  const volatilityRaw = mean(valuesMatching(/_(?:atr_pct|realized_volatility|parkinson_volatility|garman_klass_volatility)$/).map(Math.abs));
  const spreadRaw = Math.max(0, mean(valuesMatching(/_spread_pct$/)));
  const buyProbability = directionProbability(
    input.heads,
    'buy',
    input.router?.weights
  );
  const sellProbability = directionProbability(
    input.heads,
    'sell',
    input.router?.weights
  );
  const chosenProbability = input.direction === 'buy' ? buyProbability : sellProbability;
  const oppositeProbability = input.direction === 'buy' ? sellProbability : buyProbability;
  const riskFraction = finite(input.row.riskDistance) / Math.max(finite(input.row.price), Number.EPSILON);
  const liquidityCostR = riskFraction > Number.EPSILON
    ? Math.max(0, finite(input.row.transactionCost)) / riskFraction
    : spreadRaw;
  const crossMarket = input.row.crossMarketContext
    && typeof input.row.crossMarketContext === 'object'
    ? input.row.crossMarketContext as Record<string, unknown>
    : {};
  const structureRoot = input.row.marketStructureContext
    && typeof input.row.marketStructureContext === 'object'
    && !Array.isArray(input.row.marketStructureContext)
    ? input.row.marketStructureContext as Record<string, unknown>
    : {};
  const structureFrames = structureRoot.timeframes
    && typeof structureRoot.timeframes === 'object'
    && !Array.isArray(structureRoot.timeframes)
    ? structureRoot.timeframes as Record<string, unknown>
    : {};
  const structureFrame = (timeframe: 'M1' | 'M5'): Record<string, unknown> => {
    const value = structureFrames[timeframe];
    return value && typeof value === 'object' && !Array.isArray(value)
      ? value as Record<string, unknown>
      : {};
  };
  const m1Structure = structureFrame('M1');
  const m5Structure = structureFrame('M5');
  const structureMean = (name: string): number =>
    (.65 * finite(m1Structure[name])) + (.35 * finite(m5Structure[name]));
  const structureQuality = clip(structureMean('quality'), 0, 1);
  // A lower sweep/reclaim is support for a later buy and an upper sweep is
  // support for a later sell.  These are observable price events, never a
  // claim that a named institution deliberately hunted stops.
  const bullishSweep = structureMean('lowerSweepReclaimAtr');
  const bearishSweep = structureMean('upperSweepReclaimAtr');
  const bullishDisplacement = structureMean('bullishDisplacement');
  const bearishDisplacement = structureMean('bearishDisplacement');
  const bullishImbalance = structureMean('bullishImbalanceAtr');
  const bearishImbalance = structureMean('bearishImbalanceAtr');
  const favorablePoolStrength = input.direction === 'buy'
    ? structureMean('equalLowPoolStrength')
    : structureMean('equalHighPoolStrength');
  const favorablePoolDistance = input.direction === 'buy'
    ? structureMean('priorLowDistanceAtr')
    : structureMean('priorHighDistanceAtr');
  const liquiditySweepSupportRaw = side
    * ((bullishSweep + (.25 * bullishDisplacement))
      - (bearishSweep + (.25 * bearishDisplacement)));
  const liquiditySweepRiskRaw = input.direction === 'buy'
    ? bearishSweep
    : bullishSweep;
  const displacementSupportRaw = side
    * (bullishDisplacement - bearishDisplacement);
  const imbalanceSupportRaw = side
    * (bullishImbalance - bearishImbalance);
  const liquidityPoolSupportRaw = favorablePoolStrength
    / (1 + Math.max(0, favorablePoolDistance));
  const compression = Math.max(0, structureMean('compressionBeforeMove'));
  const tickExpansion = Math.max(0, structureMean('tickActivityExpansion') - 1);
  const fastMovePrecursorRaw = side * momentumAccelerationRaw
    * compression
    * Math.min(3, tickExpansion);
  const entryTimingQualityRaw = (
    liquiditySweepSupportRaw
    + displacementSupportRaw
    + (.50 * imbalanceSupportRaw)
    + liquidityPoolSupportRaw
    + fastMovePrecursorRaw
    - liquiditySweepRiskRaw
    - (.15 * Math.max(0, spreadStressRaw - 1))
  ) * structureQuality;
  const crossMarketDirectionalSupport = clip(
    finite(crossMarket.targetDirectionalSupport),
    -1,
    1
  );
  const volumeDivergenceRisk = squash(
    Math.max(0, -side * momentumRaw)
      * Math.max(0, volumeAccelerationRaw - 1)
  );
  const liquiditySweepSupport = squash(
    liquiditySweepSupportRaw * structureQuality
  );
  const liquiditySweepRisk = squash(
    liquiditySweepRiskRaw * structureQuality
  );
  const spreadStressRisk = clip(
    Math.max(0, spreadStressRaw - 1) / 2,
    0,
    1
  );
  const regimeTransitionObserved = input.regimeTransition?.status === 'observed';
  const regimeTransitionRisk = regimeTransitionObserved
    ? clip(input.regimeTransition?.riskScore ?? 0, 0, 1)
    : 0;

  // Treat every feed as evidence, not truth. Missing evidence shrinks the
  // reliability score and is named explicitly in context; it never becomes
  // artificial agreement. These values are sidecar telemetry and do not
  // change the active unified-market-v7 242-feature contract.
  const expectedTimeframes = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'];
  const validTimeframes = Array.isArray(input.row.validTimeframes)
    ? new Set(input.row.validTimeframes.map((value) => String(value).toUpperCase()))
    : null;
  const requiredTimeframes = expectedTimeframes.slice(0, 4);
  const requiredTimeframeCoverage = validTimeframes
    ? requiredTimeframes.filter((timeframe) => validTimeframes.has(timeframe)).length
      / requiredTimeframes.length
    : 0;
  const allTimeframeCoverage = validTimeframes
    ? expectedTimeframes.filter((timeframe) => validTimeframes.has(timeframe)).length
      / expectedTimeframes.length
    : 0;
  const marketDataQuality = (.8 * requiredTimeframeCoverage)
    + (.2 * allTimeframeCoverage);
  const expectedVolumeFeatures = [
    'm1_volume_acceleration_3_20',
    'm5_volume_acceleration_3_20',
    'm15_volume_acceleration_3_20',
    'h1_volume_acceleration_3_20',
    'h4_volume_acceleration_3_20',
    'd1_volume_acceleration_3_20'
  ];
  const volumeCoverage = expectedVolumeFeatures.filter((name) => byName.has(name)).length
    / expectedVolumeFeatures.length;
  const spreadObserved = valuesMatching(/_spread_acceleration_1_20$/).length > 0;
  const crossMarketObserved = Number.isFinite(crossMarket.coverage);
  const crossMarketCoverage = crossMarketObserved
    ? clip(finite(crossMarket.coverage), 0, 1)
    : 0;
  const crossMarketDispersion = crossMarketObserved
    ? clip(finite(crossMarket.dispersion), 0, 1)
    : 0;
  const marketStructureObserved = (
    Number.isFinite(m1Structure.quality)
    || Number.isFinite(m5Structure.quality)
  );
  const directionalEvidence = [
    squash(side * trendRaw),
    squash(side * momentumRaw),
    crossMarketObserved ? clip(side * crossMarketDirectionalSupport, -1, 1) : 0,
    marketStructureObserved ? liquiditySweepSupport : 0,
    marketStructureObserved ? squash(displacementSupportRaw * structureQuality) : 0,
    marketStructureObserved ? squash(imbalanceSupportRaw * structureQuality) : 0
  ];
  const positiveEvidence = directionalEvidence.reduce(
    (sum, value) => sum + Math.max(0, value),
    0
  );
  const negativeEvidence = directionalEvidence.reduce(
    (sum, value) => sum + Math.max(0, -value),
    0
  );
  const directionalConflict = positiveEvidence + negativeEvidence > Number.EPSILON
    ? (2 * Math.min(positiveEvidence, negativeEvidence))
      / (positiveEvidence + negativeEvidence)
    : 0;
  const favorableSweep = input.direction === 'buy' ? bullishSweep : bearishSweep;
  const sweepAmbiguity = marketStructureObserved
    ? Math.min(squash(Math.max(0, favorableSweep)), liquiditySweepRisk)
    : 0;
  const evidenceConflictRisk = clip(
    (.30 * directionalConflict)
      + (.20 * crossMarketDispersion)
      + (.18 * volumeDivergenceRisk)
      + (.12 * spreadStressRisk)
      + (.12 * regimeTransitionRisk)
      + (.08 * sweepAmbiguity),
    0,
    1
  );
  const evidenceDataQuality = clip(
    (.30 * marketDataQuality)
      + (.20 * (marketStructureObserved ? structureQuality : 0))
      + (.20 * crossMarketCoverage)
      + (.15 * volumeCoverage)
      + (.05 * (spreadObserved ? 1 : 0))
      + (.10 * (regimeTransitionObserved ? 1 : 0)),
    0,
    1
  );
  const evidenceReliability = clip(
    evidenceDataQuality * (1 - (.35 * evidenceConflictRisk)),
    0,
    1
  );
  const marketTrapRiskProxy = marketStructureObserved
    ? clip(
      (.32 * liquiditySweepRisk)
        + (.20 * evidenceConflictRisk)
        + (.16 * volumeDivergenceRisk)
        + (.12 * spreadStressRisk)
        + (.12 * regimeTransitionRisk)
        + (.08 * crossMarketDispersion),
      0,
      1
    )
    : 0;
  const evidenceMissingInputs = [
    ...(!validTimeframes ? ['valid_timeframes'] : []),
    ...(validTimeframes && allTimeframeCoverage < 1 ? ['partial_timeframe_coverage'] : []),
    ...(!marketStructureObserved ? ['market_structure'] : []),
    ...(!crossMarketObserved ? ['cross_market'] : []),
    ...(crossMarketObserved && crossMarketCoverage < 1 ? ['partial_cross_market_coverage'] : []),
    ...(volumeCoverage <= 0 ? ['volume_acceleration'] : []),
    ...(volumeCoverage > 0 && volumeCoverage < 1 ? ['partial_volume_acceleration'] : []),
    ...(!spreadObserved ? ['spread_acceleration'] : []),
    ...(!regimeTransitionObserved ? ['observed_regime_transition'] : [])
  ];
  const sessionEntries = [
    ['asia', finite(byName.get('session_asia'))],
    ['london', finite(byName.get('session_london'))],
    ['new_york', finite(byName.get('session_new_york'))],
    ['overlap', finite(byName.get('session_overlap'))]
  ] as const;
  const session = [...sessionEntries].sort((left, right) => right[1] - left[1])[0]?.[1]
    ? [...sessionEntries].sort((left, right) => right[1] - left[1])[0]![0]
    : 'off_session';
  return {
    schemaVersion: 'trade-factor-snapshot-v4',
    direction: input.direction,
    factors: {
      trendSupport: squash(side * trendRaw),
      momentumSupport: squash(side * momentumRaw),
      momentumAccelerationSupport: squash(side * momentumAccelerationRaw),
      volumeConfirmation: squash(
        side * momentumRaw * Math.max(0, volumeAccelerationRaw)
      ),
      volumeDivergenceRisk,
      m1VolumeIntensity: clip(finite(byName.get('m1_volume_acceleration_3_20')), 0, 10),
      m5VolumeIntensity: clip(finite(byName.get('m5_volume_acceleration_3_20')), 0, 10),
      m15VolumeIntensity: clip(finite(byName.get('m15_volume_acceleration_3_20')), 0, 10),
      h1VolumeIntensity: clip(finite(byName.get('h1_volume_acceleration_3_20')), 0, 10),
      h4VolumeIntensity: clip(finite(byName.get('h4_volume_acceleration_3_20')), 0, 10),
      d1VolumeIntensity: clip(finite(byName.get('d1_volume_acceleration_3_20')), 0, 10),
      rangeImpulseSupport: squash(
        side * momentumAccelerationRaw * Math.max(0, rangeAccelerationRaw)
      ),
      crossMarketConfirmation: clip(
        side * crossMarketDirectionalSupport,
        -1,
        1
      ),
      crossMarketCoverage,
      crossMarketDispersion,
      spreadStress: clip(spreadStressRaw, 0, 10),
      newsSupport: clip(side * finite(input.row.newsDirectionalScore)),
      numericEventSupport: clip(side * numericEvent.directionalSupport),
      horizonAgreement: clip(chosenProbability - oppositeProbability),
      volatilityLevel: squash(volatilityRaw),
      liquidityCostR: clip(liquidityCostR, 0, 1_000),
      calendarRisk: input.row.isNewsBlackout === true
        ? 1
        : String(input.row.calendarQuality ?? 'missing') === 'missing' ? .5 : 0,
      confidence: clip(input.confidence, 0, 1),
      edgeR: clip(input.edgeR, -10, 10),
      directionalMass: clip(input.directionalMass ?? 0, 0, 1),
      conditionalConfidence: clip(input.conditionalConfidence ?? 0, 0, 1),
      triggerWeight: input.router?.weights[5] ?? .50,
      setupWeight: input.router?.weights[15] ?? .35,
      regimeWeight: input.router?.weights[30] ?? .15,
      regimeTransitionRisk,
      regimeDirectionalShift: clip(
        side * (input.regimeTransition?.directionalShiftZ ?? 0) / 4,
        -1,
        1
      ),
      regimeVolatilityShift: clip(
        Math.log(Math.max(input.regimeTransition?.volatilityRatio ?? 1, 1e-6)) / Math.log(4),
        -1,
        1
      ),
      regimeLiquidityShift: clip(
        Math.log(Math.max(input.regimeTransition?.spreadRatio ?? 1, 1e-6)) / Math.log(4),
        -1,
        1
      ),
      liquiditySweepSupport,
      liquiditySweepRisk,
      liquidityPoolSupport: squash(liquidityPoolSupportRaw * structureQuality),
      displacementSupport: squash(displacementSupportRaw * structureQuality),
      imbalanceSupport: squash(imbalanceSupportRaw * structureQuality),
      fastMovePrecursorSupport: squash(fastMovePrecursorRaw * structureQuality),
      entryTimingQuality: squash(entryTimingQualityRaw),
      marketStructureQuality: structureQuality,
      evidenceReliability,
      evidenceConflictRisk,
      marketTrapRiskProxy
    },
    policy: {
      minProbability: input.minProbability,
      minEdgeR: input.minEdgeR,
      stopAtrMultiplier: Math.max(.5, Number.parseFloat(process.env.UNIFIED_STOP_ATR_MULTIPLIER ?? '.75') || .75),
      minimumRiskReward: Math.max(2, Number.parseFloat(process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2') || 2),
      candidateMassThreshold: Math.max(0, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS ?? '.35') || .35),
      candidateConditionalThreshold: Math.max(.5, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE ?? '.56') || .56),
      candidateMarginThreshold: Math.max(0, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN ?? '.03') || .03)
    },
    context: {
      session,
      newsQuality: String(input.row.newsQuality ?? 'missing'),
      calendarQuality: String(input.row.calendarQuality ?? 'missing'),
      newsBlackout: input.row.isNewsBlackout === true,
      routerRegime: input.router?.regime ?? 'unknown',
      routerAdaptive: input.router?.adaptive ?? false,
      economicEventPhase: numericEvent.phase,
      economicEventTypeId: numericEvent.eventTypeId,
      economicActualKnown: numericEvent.actualKnown,
      regimeTransitionLevel: input.regimeTransition?.level ?? 'unknown',
      regimeTransitionStatus: input.regimeTransition?.status ?? 'insufficient_history',
      marketStructureVersion: String(
        structureRoot.schemaVersion ?? 'missing'
      ),
      untrustedEvidenceVersion: 'observable-evidence-reliability-v1',
      evidenceStatus: evidenceMissingInputs.length === 0
        ? 'observed'
        : evidenceReliability > 0 ? 'partial' : 'insufficient',
      evidenceMissingInputs,
      evidenceInterpretation: 'observable_market_evidence_proxy_not_participant_intent'
    },
    contract: {
      stateVersion: unifiedStateVersion,
      labelContractVersion: unifiedLabelContractVersion,
      bundleId: input.bundleId ?? null
    }
  };
}

export type UnifiedCandidatePaperPolicy = {
  decision: 'buy' | 'sell' | 'abstain';
  buyProbability: number;
  sellProbability: number;
  /** Aggregate P(up)+P(down), before conditioning away the no-trade class. */
  directionalMass: number;
  /** P(chosen direction | up or down). Never substituted for raw confidence. */
  conditionalConfidence: number;
  unconditionalDirectionProbability: number;
  directionalMargin: number;
  reasons: string[];
};

/**
 * Expected R for the three-class barrier model.
 *
 * The previous binary approximation treated every `flat` outcome as a full
 * stop. That is inconsistent with the label contract: `flat` means neither
 * barrier was touched before the time exit. For a Demo entry we therefore
 * charge the estimated round-trip execution cost (plus an optional small
 * time-exit penalty) to the flat class instead of inventing a 1R loss.
 */
export function unifiedCandidateDemoExpectedEdge(input: {
  chosenProbability: number;
  oppositeProbability: number;
  flatProbability: number;
  netRewardR: number;
  netLossR: number;
  executionCostR: number;
  flatPenaltyR?: number;
}): number {
  const chosen = clip(input.chosenProbability, 0, 1);
  const opposite = clip(input.oppositeProbability, 0, 1);
  const flat = clip(input.flatProbability, 0, 1);
  const total = chosen + opposite + flat;
  if (total <= Number.EPSILON) return Number.NEGATIVE_INFINITY;
  const reward = Math.max(0, finite(input.netRewardR));
  const loss = Math.max(0, finite(input.netLossR));
  const flatCost = Math.max(
    0,
    finite(input.executionCostR),
    finite(input.flatPenaltyR)
  );
  return ((chosen / total) * reward)
    - ((opposite / total) * loss)
    - ((flat / total) * flatCost);
}

/**
 * Candidate paper exploration uses the model's complete three-class output.
 * It may explore when the heads abstain individually, but never when a head or
 * its feature/model contract failed.  The raw chosen probability remains the
 * public `confidence`; conditional confidence is separate, named evidence.
 */
export function unifiedCandidatePaperPolicy(
  heads: HeadResult[],
  minimumDirectionalMass = .35,
  minimumConditionalConfidence = .56,
  minimumDirectionalMargin = .03,
  horizonWeights?: Partial<Record<HorizonMinutes, number>>
): UnifiedCandidatePaperPolicy {
  const buyProbability = directionProbability(heads, 'buy', horizonWeights);
  const sellProbability = directionProbability(heads, 'sell', horizonWeights);
  const readinessReasons = heads.length !== headHorizons.length
    || heads.some((head) => head.status !== 'predicted')
    ? ['CANDIDATE_HEAD_NOT_READY']
    : [];
  return unifiedCandidatePolicyFromProbabilities(
    buyProbability,
    sellProbability,
    minimumDirectionalMass,
    minimumConditionalConfidence,
    minimumDirectionalMargin,
    undefined,
    readinessReasons
  );
}

export function unifiedCandidatePolicyFromProbabilities(
  buyProbability: number,
  sellProbability: number,
  minimumDirectionalMass = .35,
  minimumConditionalConfidence = .56,
  minimumDirectionalMargin = .03,
  lockedDirection?: 'buy' | 'sell',
  inheritedReasons: string[] = []
): UnifiedCandidatePaperPolicy {
  const directionalMass = Math.max(0, Math.min(1, buyProbability + sellProbability));
  const chosen: 'buy' | 'sell' = lockedDirection
    ?? (buyProbability >= sellProbability ? 'buy' : 'sell');
  const unconditionalDirectionProbability = chosen === 'buy' ? buyProbability : sellProbability;
  const conditionalConfidence = directionalMass > Number.EPSILON
    ? Math.max(0, Math.min(1, unconditionalDirectionProbability / directionalMass))
    : 0;
  const directionalMargin = Math.abs(buyProbability - sellProbability);
  const reasons: string[] = [...inheritedReasons];
  if (directionalMass < Math.max(0, Math.min(1, minimumDirectionalMass))) {
    reasons.push('CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD');
  }
  if (conditionalConfidence < Math.max(.5, Math.min(1, minimumConditionalConfidence))) {
    reasons.push('CANDIDATE_CONDITIONAL_CONFIDENCE_BELOW_THRESHOLD');
  }
  if (directionalMargin < Math.max(0, Math.min(1, minimumDirectionalMargin))) {
    reasons.push('CANDIDATE_DIRECTIONAL_MARGIN_BELOW_THRESHOLD');
  }
  if (
    lockedDirection
    && ((lockedDirection === 'buy' && sellProbability > buyProbability)
      || (lockedDirection === 'sell' && buyProbability > sellProbability))
  ) {
    // A low-weight critic can veto an uncertain entry, but it can never turn
    // a supervised buy directly into a sell (or vice versa).
    reasons.push('RL_BLEND_DIRECTION_FLIP_BLOCKED');
  }
  return {
    decision: reasons.length ? 'abstain' : chosen,
    buyProbability,
    sellProbability,
    directionalMass,
    conditionalConfidence,
    unconditionalDirectionProbability,
    directionalMargin,
    reasons
  };
}

const candidatePaperApprovedOnlyReasons = new Set([
  'HORIZON_HEAD_ABSTAINED',
  'HORIZON_DIRECTION_CONFLICT',
  'M5_M15_DIRECTION_CONFLICT',
  'DIRECTION_PROBABILITY_BELOW_THRESHOLD',
  'NET_EXPECTED_EDGE_BELOW_THRESHOLD'
]);

/**
 * Candidate paper can explore classifier abstention. News/calendar feed
 * failures, conflict, blackout, stale data, model/feature contract errors,
 * and every candidate-policy threshold remain blocking. A healthy calendar
 * with no relevant event is represented explicitly as `empty`.
 */
export function unifiedCandidatePaperBlockingReasons(reasons: string[]): string[] {
  return reasons.filter((reason) => !candidatePaperApprovedOnlyReasons.has(reason));
}

/**
 * Apply the non-text news policy after the model heads have voted. Inputs are
 * the API's bounded, execution-actionable sidecar; the raw v7 news features
 * remain observational. `empty` means the feed answered but had no
 * symbol-relevant cluster, while `missing` means the collector supplied no
 * observations at all.
 */
export const UNIFIED_NEWS_GATE_POLICY = {
  minimumDirectionalConfidence: .60,
  minimumDirectionalMagnitude: .35
} as const;

export function unifiedNewsGateReasons(input: {
  required: boolean;
  quality: string;
  actionableDirectionalScore: number;
  actionableConfidence: number;
  blockingConflict: boolean;
  blockingRecentHighImpact: boolean;
  calendarBlackout: boolean;
  chosen: 'buy' | 'sell';
}): string[] {
  const reasons: string[] = [];
  if (input.required && input.quality === 'missing') reasons.push('NEWS_FEED_STATE_MISSING');
  if (input.blockingConflict) reasons.push('NEWS_CLUSTER_DIRECTION_CONFLICT');
  if (input.blockingRecentHighImpact && !input.calendarBlackout) reasons.push('NEWS_RECENT_HIGH_IMPACT_REQUIRES_CONFIRMATION');
  if (
    input.quality === 'observed'
    && input.actionableConfidence >= UNIFIED_NEWS_GATE_POLICY.minimumDirectionalConfidence
    && Math.abs(input.actionableDirectionalScore) >= UNIFIED_NEWS_GATE_POLICY.minimumDirectionalMagnitude
    && Math.sign(input.actionableDirectionalScore) !== (input.chosen === 'buy' ? 1 : -1)
  ) reasons.push('NEWS_DIRECTION_CONFLICT_WITH_MODEL');
  return reasons;
}

/** Require all three horizon heads to be present, directional and coherent. */
export function unifiedHorizonGateReasons(heads: Array<Pick<HeadResult, 'horizonMinutes' | 'prediction' | 'status' | 'detail'>>): string[] {
  const reasons: string[] = [];
  if (heads.length !== headHorizons.length || heads.some((head) => head.status !== 'predicted')) reasons.push('HORIZON_HEAD_NOT_READY');
  if (heads.some((head) => head.status === 'predicted' && (head.prediction === 0 || head.detail === 'MODEL_ABSTAINED'))) reasons.push('HORIZON_HEAD_ABSTAINED');
  const directionalVotes = new Set(heads.filter((head) => head.status === 'predicted' && head.prediction !== 0).map((head) => head.prediction));
  if (directionalVotes.size > 1) reasons.push('HORIZON_DIRECTION_CONFLICT');
  const m15 = heads.find((head) => head.horizonMinutes === 15);
  const m5 = heads.find((head) => head.horizonMinutes === 5);
  if (m15 && m5 && m15.prediction !== 0 && m5.prediction !== 0 && m15.prediction !== m5.prediction) reasons.push('M5_M15_DIRECTION_CONFLICT');
  return reasons;
}

/** A coordinated decision may only combine heads produced by one run. */
export function unifiedBundleGateReasons(models: Array<{ bundleId?: string | null } | null>): string[] {
  if (models.length !== headHorizons.length || models.some((model) => model === null)) return ['HEAD_MODEL_MISSING'];
  const ids = models.map((model) => String(model?.bundleId ?? '').trim());
  if (ids.some((id) => !id)) return ['HEAD_BUNDLE_ID_MISSING'];
  return new Set(ids).size === 1 ? [] : ['HEAD_BUNDLE_MISMATCH'];
}

/**
 * Never apply a pooled model to an instrument absent from every head's
 * training universe. This matters most during staged rollout of a new index:
 * market data can be collected immediately, but Demo execution starts only
 * after a fresh coherent bundle has actually seen that instrument.
 */
export function unifiedBundleSymbolCoverageReasons(
  bundle: UnifiedBundle | null,
  symbolInput: string
): string[] {
  if (!bundle?.heads?.length) return [];
  const symbol = symbolInput.trim().toUpperCase();
  if (String(bundle.trainingSymbol ?? '').trim().toUpperCase() !== symbol) {
    return ['BUNDLE_TRAINING_SYMBOL_MISMATCH'];
  }
  if (bundle.heads.some((head) =>
    String(head.trainingSymbol ?? '').trim().toUpperCase() !== symbol
  )) return ['HEAD_TRAINING_SYMBOL_MISMATCH'];
  const universes = bundle.heads.map((head) => Array.isArray(head.trainingPeriod?.symbols)
    ? head.trainingPeriod.symbols
      .filter((value): value is string => typeof value === 'string')
      .map((value) => value.trim().toUpperCase())
      .filter(Boolean)
    : []);
  if (universes.some((universe) => universe.length === 0)) {
    return ['BUNDLE_TRAINING_UNIVERSE_UNDECLARED'];
  }
  return universes.every((universe) => universe.includes(symbol))
    ? []
    : ['SYMBOL_NOT_IN_BUNDLE_TRAINING_UNIVERSE'];
}

/** Backward-compatible public name for the shared New York session gate. */
export const isConservativeForexSessionClosed =
  isForexWeekendSessionClosed;

export function unifiedStateFreshnessReasons(timestamp: string, nowMs = Date.now(), maxAgeSeconds = 180): string[] {
  const stateMs = new Date(timestamp).getTime();
  if (!Number.isFinite(stateMs)) return ['UNIFIED_STATE_TIMESTAMP_INVALID'];
  const ageMs = nowMs - stateMs;
  if (ageMs < -5_000) return ['UNIFIED_STATE_FROM_FUTURE'];
  if (isConservativeForexSessionClosed(nowMs)) return ['MARKET_SESSION_CLOSED'];
  if (ageMs > Math.max(30, maxAgeSeconds) * 1_000) return ['UNIFIED_STATE_STALE'];
  return [];
}

/**
 * Coordinator: one shared feature vector and three horizon heads. Approved
 * heads retain the existing isolated research path. A rejected/trained
 * coherent bundle is research-only by default. Explicit direct-Demo mode may
 * submit a qualified decision only after the worker and the MT5 boundary both
 * independently verify Demo mode.
 */
export async function runUnifiedMarketInference(): Promise<UnifiedInferenceResult[]> {
  if ((process.env.UNIFIED_MARKET_INFERENCE_ENABLED ?? 'true').toLowerCase() !== 'true') return [];
  const allowCandidatePaper = candidatePaperEnabled();
  const allowCandidateDemoExecution = candidateDemoExecutionEnabled();
  const allowLearningCanary = learningCanaryEnabled();
  const allowRejectedCandidateDemoExploration =
    candidateRejectedDemoExplorationEnabled();
  const inferenceSymbols = symbols();
  const selections = new Map(await Promise.all(inferenceSymbols.map(async (symbol) => {
    const [approvedBundle, candidateBundle] = await Promise.all([
      getApprovedBundle(symbol).catch(() => null),
      getCandidateShadowBundle(symbol).catch(() => null)
    ]);
    const standardSelection = selectUnifiedInferenceBundle(
      approvedBundle,
      candidateBundle,
      allowCandidatePaper,
      allowCandidateDemoExecution,
      allowRejectedCandidateDemoExploration,
      symbol
    );
    const canarySelection = standardSelection.mode === 'approved_shadow'
      || standardSelection.mode === 'candidate_demo'
      ? null
      : selectUnifiedLearningCanaryBundle(candidateBundle, allowLearningCanary, symbol);
    const selection = canarySelection ?? standardSelection;
    return [symbol, selection] as const;
  })));
  let recentExecutionTrades: RecentExecutionTrade[] | null = null;
  if ([...selections.values()].some((selection) =>
    selection.mode === 'candidate_demo' || selection.mode === 'learning_canary')) {
    try {
      const execution = await getApi<{ recentTrades?: RecentExecutionTrade[] }>('/execution/status');
      recentExecutionTrades = Array.isArray(execution.recentTrades)
        ? execution.recentTrades
        : [];
    } catch {
      recentExecutionTrades = null;
    }
  }
  const results: UnifiedInferenceResult[] = [];
  const sharedDecisionUpperBound = new Date().toISOString();
  // Start all exact state slices together. One cold API build can be required
  // for baseline safety, but it must never turn into five sequential
  // 90-second waits before the coordinator evaluates the traded symbols.
  const currentStateBySymbol = new Map(inferenceSymbols.map((symbol) => [
    symbol,
    getUnifiedCurrentDecisionState(symbol, 5, sharedDecisionUpperBound)
      .catch(() => null)
  ] as const));
  for (const symbol of inferenceSymbols) {
    const selection = selections.get(symbol) ?? { bundle: null, mode: 'waiting' as const, executionEligible: false };
    const { bundle, mode, executionEligible } = selection;
    const candidatePaperMode = mode === 'candidate_paper';
    const candidateDemoMode = mode === 'candidate_demo';
    const learningCanaryMode = mode === 'learning_canary';
    const demoCoordinatorMode = candidateDemoMode || learningCanaryMode;
    const candidateResearchMode = mode === 'candidate_shadow' || candidatePaperMode || demoCoordinatorMode;
    const models = headHorizons.map((horizon) => [horizon, bundle?.heads?.find((head) => head.modelType === `unified_market_${horizon}m`) ?? null] as const);
    const modelMap = new Map(models);
    const horizonFeedback = await feedbackByHorizon(modelMap, symbol);
    const bundleReasons = unifiedBundleGateReasons(models.map(([, model]) => model));
    try {
      // Specialist/CQL Shadow opinions and the executable baseline must join
      // to one exact Unified row. This shared process-local single flight is
      // also bounded to 100 rows and preserves the API's strict manifest,
      // feature, label and cost checks.
      const currentState = await currentStateBySymbol.get(symbol)!;
      const payload: { rows?: DatasetRow[]; featureNames?: string[] } = {
        rows: currentState?.recentRows as DatasetRow[] | undefined,
        featureNames: currentState?.featureNames
      };
      const rows = (payload.rows ?? []).filter((row) => Array.isArray(row.features) && typeof row.timestamp === 'string').sort((left, right) => new Date(String(left.timestamp)).getTime() - new Date(String(right.timestamp)).getTime());
      const row = rows.at(-1);
      if (!row) { results.push({ symbol, decision: 'waiting', executionStage: mode, executionEligible: false, confidence: 0, edgeR: 0, newsBlackout: false, calendarQuality: 'missing', heads: [], reasons: ['UNIFIED_STATE_UNAVAILABLE'] }); continue; }
      const freshnessReasons = unifiedStateFreshnessReasons(String(row.timestamp), Date.now(), Number.parseInt(process.env.UNIFIED_MARKET_MAX_STATE_AGE_SECONDS ?? '180', 10) || 180);
      if (freshnessReasons.length) {
        results.push({ symbol, timestamp: String(row.timestamp), bundleId: bundle?.bundleId, decision: 'waiting', executionStage: mode, executionEligible: false, confidence: 0, edgeR: 0, newsBlackout: row.isNewsBlackout === true, calendarQuality: String(row.calendarQuality ?? 'missing'), heads: [], reasons: freshnessReasons });
        continue;
      }
      const features = (row.features as unknown[]).map((value) => finite(value));
      const featureNames = Array.isArray(payload.featureNames) ? payload.featureNames.filter((value): value is string => typeof value === 'string') : [];
      if (!featureNames.length || String(row.stateVersion ?? '') !== unifiedStateVersion) {
        results.push({ symbol, timestamp: String(row.timestamp), bundleId: bundle?.bundleId, decision: 'waiting', executionStage: mode, executionEligible: false, confidence: 0, edgeR: 0, newsBlackout: row.isNewsBlackout === true, calendarQuality: String(row.calendarQuality ?? 'missing'), heads: [], reasons: ['UNIFIED_FEATURE_CONTRACT_NOT_READY'] });
        continue;
      }
      if (learningCanaryMode && (features.length !== 242 || featureNames.length !== 242)) {
        results.push({ symbol, timestamp: String(row.timestamp), bundleId: bundle?.bundleId, decision: 'waiting', executionStage: mode, executionEligible: false, confidence: 0, edgeR: 0, newsBlackout: row.isNewsBlackout === true, calendarQuality: String(row.calendarQuality ?? 'missing'), heads: [], reasons: ['UNIFIED_LEARNING_CANARY_FEATURE_COUNT_MISMATCH'] });
        continue;
      }
      const featureVectorHash = createHash('sha256')
        .update(JSON.stringify([featureNames, features]))
        .digest('hex');
      const marketStructureFeatures = Array.isArray(row.marketStructureFeatures)
        ? row.marketStructureFeatures.map((value) => finite(value))
        : [];
      let stageAForwardResult: StageAForwardResult | null = null;
      void computeStageAForwardShadow({
        symbol,
        trainingSymbol: symbol,
        stateTimestamp: String(row.timestamp),
        featureNames,
        features,
        featureVectorHash,
        marketStructureFeatureNames: [...OPPORTUNITY_MARKET_STRUCTURE_FEATURE_NAMES],
        marketStructureFeatures
      }).then((result) => { stageAForwardResult = result; }).catch(() => undefined);
      if (paperEnabled() && unifiedSideEffectAllowed(mode, 'paper_mark') && row.candle && [row.candle.open, row.candle.high, row.candle.low, row.candle.close].every((value) => finite(value) > 0)) {
        await postApi('/paper/mark', {
          symbol,
          timestamp: String(row.timestamp),
          open: finite(row.candle.open),
          high: finite(row.candle.high),
          low: finite(row.candle.low),
          close: finite(row.candle.close),
          spreadPoints: Math.max(0, finite(row.candle.spreadPoints, finite(row.spreadPoints))),
          marketContext: buildUnifiedMarketLearningContext(featureNames, features, row)
        }, true).catch(() => undefined);
      }
      const symbolCoverageReasons = unifiedBundleSymbolCoverageReasons(bundle, symbol);
      if (symbolCoverageReasons.length) {
        results.push({
          symbol,
          timestamp: String(row.timestamp),
          bundleId: bundle?.bundleId,
          decision: 'waiting',
          executionStage: mode,
          executionEligible: false,
          confidence: 0,
          edgeR: 0,
          newsBlackout: row.isNewsBlackout === true,
          calendarQuality: String(row.calendarQuality ?? 'missing'),
          heads: [],
          reasons: symbolCoverageReasons
        });
        continue;
      }
      const featureFingerprint = featureNames.join('\u001f');
      const regimeTransition = detectOnlineRegimeTransition(rows, featureNames);
      const heads: HeadResult[] = [];
      for (const horizon of headHorizons) {
        const model = modelMap.get(horizon);
        if (!model?.modelVersion || !model.modelType) { heads.push({ horizonMinutes: horizon, modelVersion: null, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'waiting', detail: 'HEAD_NOT_APPROVED' }); continue; }
        if (String(model.trainingSymbol ?? '').trim().toUpperCase() !== symbol) { heads.push({ horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'failed', detail: 'HEAD_TRAINING_SYMBOL_MISMATCH' }); continue; }
        if (model.stateVersion !== unifiedStateVersion) { heads.push({ horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'failed', detail: 'HEAD_STATE_CONTRACT_MISMATCH' }); continue; }
        if (!labelContractMatches(model)) { heads.push({ horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'failed', detail: 'HEAD_LABEL_CONTRACT_MISMATCH' }); continue; }
        if (Array.isArray(model.featureSet) && model.featureSet.length > 0 && model.featureSet.join('\u001f') !== featureFingerprint) {
          heads.push({ horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'failed', detail: 'HEAD_FEATURE_CONTRACT_MISMATCH' });
          continue;
        }
        try {
          const prediction = await predict(model, features, featureNames.length ? featureNames : model.featureSet ?? [], symbol, String(row.timestamp));
          const probabilities = prediction.probabilities ?? {};
          const head: HeadResult = { horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: prediction.prediction ?? 0, confidence: finite(prediction.confidence), pUp: finite(probabilities['1']), pDown: finite(probabilities['-1']), pFlat: finite(probabilities['0']), status: 'predicted', detail: prediction.abstained ? 'MODEL_ABSTAINED' : 'HEAD_PREDICTED' };
          heads.push(head);
          if (unifiedSideEffectAllowed(mode, 'prediction_record')) {
            const candidateResearch = candidateResearchMode;
            try {
              await postApi('/models/predictions', {
                modelVersion: model.modelVersion,
                modelType: model.modelType,
                symbol,
                timeframe: 'M1',
                timestamp: row.timestamp,
                horizon: `${horizon}m`,
                prediction: head.prediction,
                probabilityUp: head.pUp,
                probabilityDown: head.pDown,
                probabilityNoTrade: head.pFlat,
                confidence: head.confidence,
                featuresUsed: features.length,
                metadata: {
                  stateVersion: row.stateVersion ?? unifiedStateVersion,
                  featureSetVersion: row.stateVersion ?? unifiedStateVersion,
                  labelContractVersion: unifiedLabelContractVersion,
                  algorithm: String(model.algorithm ?? '').trim().toLowerCase(),
                  fillPolicy: 'next_m1_open_after_decision_v1',
                  bundleId: bundle?.bundleId,
                modelStatus: model.status ?? 'unknown',
                inferenceMode: mode,
                candidateShadow: mode === 'candidate_shadow',
                candidatePaper: candidatePaperMode,
                candidateDemo: candidateDemoMode,
                learningCanary: learningCanaryMode,
                researchOnly: candidateResearch,
                executionEligible,
                feedbackEligible: true,
                allowedUse: learningCanaryMode
                  ? 'rejected_learning_canary_demo_exploration_only'
                  : candidateDemoMode
                  ? 'verified_demo_mt5_execution_with_internal_audit'
                  : candidatePaperMode
                  ? 'candidate_paper_exploration_only'
                  : mode === 'candidate_shadow'
                    ? 'research_inference_feedback_only'
                    : 'approved_isolated_paper',
                calendarQuality: row.calendarQuality ?? 'missing',
                newsQuality: effectiveUnifiedNewsQuality(row.newsQuality),
                newsDirectionalScore: finite(row.newsDirectionalScore),
                newsConfidence: finite(row.newsConfidence),
                newsConflict: row.newsConflict === true,
                newsRecentHighImpact: row.newsRecentHighImpact === true,
                newsBlackout: row.isNewsBlackout === true,
                spreadPoints: finite(row.spreadPoints),
                decisionPrice: finite(row.price),
                riskDistance: finite(row.riskDistance),
                targetDistance: finite(row.targetDistance),
                transactionCost: finite(row.transactionCost),
                stopAtrMultiplier: Math.max(
                  .5,
                  Number.parseFloat(
                    process.env.UNIFIED_STOP_ATR_MULTIPLIER ?? '.75'
                  ) || .75
                ),
                minimumRiskReward: Math.max(
                  2,
                  Number.parseFloat(
                    process.env.MINIMUM_EFFECTIVE_RISK_REWARD ?? '2'
                  ) || 2
                ),
                costModelVersion: unifiedCostModel,
                source: learningCanaryMode
                  ? 'unified_learning_canary'
                  : candidateDemoMode
                  ? 'unified_candidate_demo'
                  : candidatePaperMode
                  ? 'unified_candidate_paper'
                  : mode === 'candidate_shadow'
                    ? 'unified_candidate_shadow'
                    : 'unified_shadow_coordinator'
                }
              }, true);
              head.feedbackRecorded = true;
            } catch (error) {
              head.feedbackRecorded = false;
              head.feedbackError = String(
                error instanceof Error
                  ? error.message
                  : 'BASELINE_PREDICTION_FEEDBACK_RECORD_FAILED'
              ).replace(/[^A-Za-z0-9_.:-]/g, '_').slice(0, 120);
            }
          }
        } catch (error) {
          heads.push({ horizonMinutes: horizon, modelVersion: model.modelVersion, prediction: null, confidence: 0, pUp: 0, pDown: 0, pFlat: 1, status: 'failed', detail: error instanceof Error ? error.message : 'HEAD_INFERENCE_FAILED' });
        }
      }
      const newsBlackout = row.isNewsBlackout === true;
      const newsQuality = effectiveUnifiedNewsQuality(row.newsQuality);
      const newsScore = finite(row.newsDirectionalScore);
      const newsConfidence = finite(row.newsConfidence);
      const newsConflict = row.newsConflict === true;
      const newsRecentHighImpact = row.newsRecentHighImpact === true;
      const newsObservedScore = finite(row.newsObservedDirectionalScore, newsScore);
      const newsObservedConfidence = finite(row.newsObservedConfidence, newsConfidence);
      const newsObservedConflict = row.newsObservedConflict === undefined
        ? newsConflict
        : row.newsObservedConflict === true;
      const newsObservedRecentHighImpact = row.newsObservedRecentHighImpact === undefined
        ? newsRecentHighImpact
        : row.newsObservedRecentHighImpact === true;
      const newsConflictPolicy = objectValue(row.newsConflictPolicy);
      const newsConflictPolicyVersion = String(
        newsConflictPolicy.version ?? 'legacy-news-blocking-policy'
      ).slice(0, 80);
      const newsBlockingConflictCount = Math.max(
        0,
        finite(newsConflictPolicy.blockingConflictCount, newsConflict ? 1 : 0)
      );
      const newsObservedConflictCount = Math.max(
        0,
        finite(newsConflictPolicy.observedConflictCount, newsObservedConflict ? 1 : 0)
      );
      const calendarQuality = String(row.calendarQuality ?? 'missing');
      const numericEvent = buildNumericEventContext({
        featureNames,
        features,
        calendarQuality: row.calendarQuality,
        calendarEventTypeId: row.calendarEventTypeId,
        isNewsBlackout: row.isNewsBlackout
      });
      const router = buildAdaptiveHorizonRouter({
        featureNames,
        features,
        feedback: horizonFeedback,
        minimumActiveSamples: Number.parseInt(
          process.env.UNIFIED_ROUTER_MIN_ACTIVE_SAMPLES ?? '15',
          10
        ) || 15,
        fixedShare: Number.parseFloat(
          process.env.UNIFIED_ROUTER_FIXED_SHARE ?? '.20'
        ) || .20,
        minimumWeight: Number.parseFloat(
          process.env.UNIFIED_ROUTER_MIN_WEIGHT ?? '.08'
        ) || .08,
        minimumIndependentDecisions: {
          day: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_DAY_MIN_INDEPENDENT_DECISIONS ?? '10',
            10
          ) || 10),
          week: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_WEEK_MIN_INDEPENDENT_DECISIONS ?? '20',
            10
          ) || 20),
          month: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_MONTH_MIN_INDEPENDENT_DECISIONS ?? '30',
            10
          ) || 30)
        },
        minimumIndependentDays: {
          day: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_DAY_MIN_DISTINCT_DAYS ?? '2',
            10
          ) || 2),
          week: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_WEEK_MIN_DISTINCT_DAYS ?? '3',
            10
          ) || 3),
          month: Math.max(1, Number.parseInt(
            process.env.UNIFIED_ROUTER_MONTH_MIN_DISTINCT_DAYS ?? '5',
            10
          ) || 5)
        }
      });
      const coordinatorBaselineBuyProbability = directionProbability(heads, 'buy', router.weights);
      const coordinatorBaselineSellProbability = directionProbability(heads, 'sell', router.weights);
      // The order loop consumes only a small, symbol-scoped materialization.
      // Missing, stale or slow Router state fails closed to zero external
      // weight instead of waiting on the global analytics portfolio.
      // Learning-canary is a clean experiment for one exact rejected
      // per-symbol bundle. External experts, RL and adaptive factor
      // calibration must not confound its win/loss attribution.
      const expertPortfolio = candidateDemoMode
        ? await getCoordinatorExpertPortfolio(symbol)
        : null;
      const exactExpertOpinions = candidateDemoMode
        ? await getExactCoordinatorExpertOpinions(symbol, String(row.timestamp))
        : [];
      const expertBlend = buildBoundedExpertBlend({
        demoCandidate: candidateDemoMode,
        tradingMode: process.env.TRADING_MODE ?? 'demo',
        liveTradingEnabled: explicitTrue(process.env.LIVE_TRADING_ENABLED),
        symbol,
        timestamp: String(row.timestamp),
        stateVersion: unifiedStateVersion,
        labelContractVersion: unifiedLabelContractVersion,
        costModelVersion: unifiedCostModel,
        heads,
        horizonWeights: router.weights,
        opinions: exactExpertOpinions,
        portfolio: expertPortfolio,
        maximumExternalWeight: explicitTrue(
          process.env.UNIFIED_EXPERT_BLEND_ENABLED ?? 'true'
        )
          ? Number.parseFloat(
              process.env.UNIFIED_EXPERT_BLEND_MAX_WEIGHT ?? '.15'
            ) || .15
          : 0
      });
      const rawBaselineBuyProbability = expertBlend.after.buy;
      const rawBaselineSellProbability = expertBlend.after.sell;
      const calibrationEnabled = candidateDemoMode
        && explicitTrue(process.env.UNIFIED_FACTOR_CALIBRATOR_ENABLED ?? 'true');
      const calibrationSession = sessionFromState(featureNames, features);
      const calibrationEvidence = calibrationEnabled
        ? await factorCalibrationSessions(symbol)
        : [];
      const buyCalibrationSnapshot = buildUnifiedFactorSnapshot({
        featureNames,
        features,
        direction: 'buy',
        heads,
        row,
        confidence: coordinatorBaselineBuyProbability,
        edgeR: 0,
        bundleId: bundle?.bundleId,
        minProbability: .5,
        minEdgeR: 0,
        router,
        regimeTransition
      });
      const sellCalibrationSnapshot = buildUnifiedFactorSnapshot({
        featureNames,
        features,
        direction: 'sell',
        heads,
        row,
        confidence: coordinatorBaselineSellProbability,
        edgeR: 0,
        bundleId: bundle?.bundleId,
        minProbability: .5,
        minEdgeR: 0,
        router,
        regimeTransition
      });
      const factorCalibration = applySessionFactorCalibration({
        enabled: calibrationEnabled,
        symbol,
        session: calibrationSession,
        buyProbability: coordinatorBaselineBuyProbability,
        sellProbability: coordinatorBaselineSellProbability,
        buySnapshot: buyCalibrationSnapshot,
        sellSnapshot: sellCalibrationSnapshot,
        sessions: calibrationEvidence,
        minimumSamples: Number.parseInt(
          process.env.UNIFIED_FACTOR_CALIBRATOR_MIN_SAMPLES ?? '100',
          10
        ) || 100,
        minimumIndependentDays: Number.parseInt(
          process.env.UNIFIED_FACTOR_CALIBRATOR_MIN_DAYS ?? '5',
          10
        ) || 5,
        maximumConditionalShift: Number.parseFloat(
          process.env.UNIFIED_FACTOR_CALIBRATOR_MAX_SHIFT ?? '.04'
        ) || .04
      });
      const calibratedCoordinatorProbabilities = {
        buy: factorCalibration.buyProbability,
        sell: factorCalibration.sellProbability,
        flat: Math.max(
          0,
          1 - factorCalibration.buyProbability - factorCalibration.sellProbability
        )
      };
      const advisoryBaselineProbabilities = rebaseBoundedExpertBlend(
        calibratedCoordinatorProbabilities,
        expertBlend
      );
      const baselineBuyProbability = advisoryBaselineProbabilities.buy;
      const baselineSellProbability = advisoryBaselineProbabilities.sell;
      const configuredProbability = Number.parseFloat(process.env.UNIFIED_MARKET_MIN_DIRECTION_PROBABILITY ?? '.58') || .58;
      const signalConfidenceGate = Number.parseFloat(process.env.MIN_SIGNAL_CONFIDENCE ?? '.65') || .65;
      const tradeConfidenceGate = Number.parseFloat(process.env.MIN_TRADE_CONFIDENCE ?? '.72') || .72;
      const minProbability = Math.max(.5, Math.min(.95, Math.max(configuredProbability, signalConfidenceGate, tradeConfidenceGate)));
      const minEdge = Math.max(0, Number.parseFloat(process.env.UNIFIED_MARKET_MIN_EDGE_R ?? '.10') || .10);
      const candidateDemoMinProbability = Math.max(
        0,
        Math.min(
          .95,
          Math.max(
            Number.parseFloat(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_MIN_SIGNAL_CONFIDENCE ?? '.20'
                : process.env.UNIFIED_CANDIDATE_DEMO_MIN_SIGNAL_CONFIDENCE ?? '.20'
            ) || .20,
            Number.parseFloat(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_MIN_TRADE_CONFIDENCE ?? '.20'
                : process.env.UNIFIED_CANDIDATE_DEMO_MIN_TRADE_CONFIDENCE ?? '.20'
            ) || .20
          )
        )
      );
      const candidateDemoMinEdge = Math.max(
        0,
        Number.parseFloat(
          learningCanaryMode
            ? process.env.UNIFIED_LEARNING_CANARY_MIN_EDGE_R ?? '.05'
            : process.env.UNIFIED_CANDIDATE_DEMO_MIN_EDGE_R ?? '.05'
        ) || .05
      );
      const standardChosen = baselineBuyProbability >= baselineSellProbability ? 'buy' : 'sell';
      const standardProbability = standardChosen === 'buy' ? baselineBuyProbability : baselineSellProbability;
      const candidateMinDirectionalMass = Math.max(
        0,
        Math.min(1, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MASS ?? '.35') || .35)
      );
      const candidateMinConditionalConfidence = Math.max(
        .5,
        Math.min(1, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_CONDITIONAL_CONFIDENCE ?? '.56') || .56)
      );
      const candidateMinDirectionalMargin = Math.max(
        0,
        Math.min(1, Number.parseFloat(process.env.UNIFIED_CANDIDATE_PAPER_MIN_DIRECTIONAL_MARGIN ?? '.03') || .03)
      );
      const rawHeadCandidatePolicy = unifiedCandidatePaperPolicy(
        heads,
        candidateMinDirectionalMass,
        candidateMinConditionalConfidence,
        candidateMinDirectionalMargin,
        router.weights
      );
      const expertDirectionFlipReasons = expertBlend.reasons.filter((reason) =>
        reason === 'EXPERT_BLEND_DIRECTION_FLIP_BLOCKED'
      );
      const rawBaselineCandidatePolicy = expertBlend.applied
        ? unifiedCandidatePolicyFromProbabilities(
            rawBaselineBuyProbability,
            rawBaselineSellProbability,
            candidateMinDirectionalMass,
            candidateMinConditionalConfidence,
            candidateMinDirectionalMargin,
            coordinatorBaselineBuyProbability >= coordinatorBaselineSellProbability
              ? 'buy'
              : 'sell',
            [
              ...rawHeadCandidatePolicy.reasons.filter((reason) =>
                reason === 'CANDIDATE_HEAD_NOT_READY'
              ),
              ...expertDirectionFlipReasons
            ]
          )
        : rawHeadCandidatePolicy;
      const baselineCandidatePolicy = factorCalibration.applied
        ? unifiedCandidatePolicyFromProbabilities(
            baselineBuyProbability,
            baselineSellProbability,
            candidateMinDirectionalMass,
            candidateMinConditionalConfidence,
            candidateMinDirectionalMargin,
            rawBaselineBuyProbability >= rawBaselineSellProbability
              ? 'buy'
              : 'sell',
            rawBaselineCandidatePolicy.reasons.filter((reason) =>
              reason === 'CANDIDATE_HEAD_NOT_READY')
          )
        : rawBaselineCandidatePolicy;
      const candidateDirectionalMode = candidatePaperMode || demoCoordinatorMode;
      const baselineChosen = candidateDirectionalMode
        && baselineCandidatePolicy.decision !== 'abstain'
        ? baselineCandidatePolicy.decision
        : standardChosen;
      // RL is a shared feedback-gated meta-policy inside this one coordinator.
      // It has no signal/order/close dependency. Every eligible opinion is
      // journaled, but its weight remains zero until mature exact-policy Demo
      // outcomes earn a bounded stage. Rejected, incompatible, unavailable,
      // or degraded policies leave the baseline probabilities unchanged.
      const uncappedRlPolicyEvidence = await evaluateUnifiedRlCritic({
        symbol,
        stateVersion: unifiedStateVersion,
        featureNames,
        features,
        baseDirection: baselineChosen,
        baselineProbabilities: {
          buy: baselineBuyProbability,
          sell: baselineSellProbability,
          flat: Math.max(0, 1 - baselineBuyProbability - baselineSellProbability)
        },
        demoCandidate: candidateDemoMode,
        transactionCost: Math.max(0, finite(row.transactionCost)),
        labelContractVersion: unifiedLabelContractVersion,
        costModelVersion: unifiedCostModel
      });
      const cappedRlComposition = capUnifiedRlEvidenceToSharedAdvisoryBudget(
        uncappedRlPolicyEvidence,
        expertBlend.effectiveExternalWeight,
        .15
      );
      const rlPolicyEvidence = cappedRlComposition.evidence;
      const sharedAdvisoryBudget: UnifiedSharedAdvisoryBudget =
        cappedRlComposition.budget;
      const exactUnifiedSourceModelVersions = canonicalUnifiedSourceModelVersions(Object.fromEntries(
        heads
          .filter((head) => head.modelVersion)
          .map((head) => [`unified${head.horizonMinutes}m`, head.modelVersion as string])
      ));
      const exactUnifiedSourceModelVersionsHash = unifiedSourceModelVersionsHash(
        exactUnifiedSourceModelVersions ?? undefined
      );
      const decisionKey = unifiedPaperDecisionKey(
        bundle?.bundleId,
        symbol,
        String(row.timestamp),
        mode
      );
      const sourceModelVersions: Record<string, string> = {
        ...(exactUnifiedSourceModelVersions ?? {})
      };
      if (rlPolicyEvidence.policyVersion) {
        sourceModelVersions.unifiedRlCritic = rlPolicyEvidence.policyVersion;
      }
      for (const horizon of expertBlend.perHorizon) {
        for (const opinion of horizon.opinions) {
          sourceModelVersions[
            `expert_${opinion.expertId}_${horizon.horizonMinutes}m`
          ] = opinion.modelVersion;
        }
      }
      const rlBlendApplied = candidateDemoMode
        && rlPolicyEvidence.effectiveWeight > 0;
      const buyProbability = rlBlendApplied
        ? rlPolicyEvidence.blendedProbabilities.buy
        : baselineBuyProbability;
      const sellProbability = rlBlendApplied
        ? rlPolicyEvidence.blendedProbabilities.sell
        : baselineSellProbability;
      const candidatePolicy = rlBlendApplied
        ? unifiedCandidatePolicyFromProbabilities(
            buyProbability,
            sellProbability,
            candidateMinDirectionalMass,
            candidateMinConditionalConfidence,
            candidateMinDirectionalMargin,
            baselineChosen,
            baselineCandidatePolicy.reasons.filter((reason) =>
              reason === 'CANDIDATE_HEAD_NOT_READY')
          )
        : baselineCandidatePolicy;
      const chosen = candidateDirectionalMode && candidatePolicy.decision !== 'abstain'
        ? candidatePolicy.decision
        : standardChosen;
      const decisionEvidenceTimestamp = new Date().toISOString();
      if (chosen === 'buy' || chosen === 'sell') {
        if (learningCanaryMode) {
          // Detached Research Shadow only: disk or classifier failure must not
          // delay, reject, or mutate this Unified decision/risk/order path.
          scheduleTradePathClassifierDecisionShadow({
            symbol,
            direction: chosen,
            decisionKey,
            stateVersion: 'unified-market-v7',
            featureCount: 242,
            featureNames,
            features,
            stateTimestamp: String(row.timestamp),
            decisionTimestamp: decisionEvidenceTimestamp
          });
        }
        // Only an already-completed precompute can be materialized. No await,
        // timeout or error can alter the coordinator's decision or latency.
        if (stageAForwardResult) void materializeStageAForwardEvidence({
          result: stageAForwardResult,
          decisionKey,
          symbol,
          trainingSymbol: symbol,
          direction: chosen,
          decisionTimestamp: decisionEvidenceTimestamp
        }).catch(() => undefined);
      }
      const reentryGuard = demoCoordinatorMode
        ? evaluateLossReentryGuard({
            trades: recentExecutionTrades,
            symbol,
            direction: chosen,
            strategy: learningCanaryMode
              ? 'unified_learning_canary'
              : 'unified_candidate',
            baseCooldownMinutes: Number.parseFloat(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_REENTRY_COOLDOWN_MINUTES ?? '3'
                : process.env.UNIFIED_CANDIDATE_DEMO_REENTRY_COOLDOWN_MINUTES ?? '3'
            ) || 3,
            clusterCooldownMinutes: Number.parseFloat(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_LOSS_CLUSTER_COOLDOWN_MINUTES ?? '15'
                : process.env.UNIFIED_CANDIDATE_DEMO_LOSS_CLUSTER_COOLDOWN_MINUTES ?? '15'
            ) || 15,
            clusterLossCount: Number.parseInt(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_LOSS_CLUSTER_COUNT ?? '2'
                : process.env.UNIFIED_CANDIDATE_DEMO_LOSS_CLUSTER_COUNT ?? '2',
              10
            ) || 2,
            clusterLookbackMinutes: Number.parseFloat(
              learningCanaryMode
                ? process.env.UNIFIED_LEARNING_CANARY_LOSS_CLUSTER_LOOKBACK_MINUTES ?? '30'
                : process.env.UNIFIED_CANDIDATE_DEMO_LOSS_CLUSTER_LOOKBACK_MINUTES ?? '30'
            ) || 30
          })
        : undefined;
      // Keep this value unconditional. Candidate conditioning is exposed in
      // its own field and is never relabelled as model confidence.
      const probability = candidateDirectionalMode
        ? candidatePolicy.unconditionalDirectionProbability
        : standardProbability;
      const oppositeProbability = chosen === 'buy' ? sellProbability : buyProbability;
      const flatProbability = Math.max(0, 1 - probability - oppositeProbability);
      // Labels use a 1R stop and a 2R target.  Convert the estimated return
      // cost into R using the same risk distance instead of subtracting raw
      // spread points (which are not comparable across symbols).
      const riskFraction = finite(row.riskDistance) / Math.max(finite(row.price), Number.EPSILON);
      const costR = riskFraction > Number.EPSILON
        ? Math.max(0, finite(row.transactionCost)) / riskFraction
        : Math.max(0, finite(row.spreadPoints) / 100_000);
      const grossTargetR = Math.max(2, finite(row.targetDistance) / Math.max(finite(row.riskDistance), Number.EPSILON));
      const netRewardR = Math.max(0, grossTargetR - costR);
      const netLossR = 1 + costR;
      const binaryEdgeR = (probability * netRewardR) - ((1 - probability) * netLossR);
      const candidateDemoEdgeR = unifiedCandidateDemoExpectedEdge({
        chosenProbability: probability,
        oppositeProbability,
        flatProbability,
        netRewardR,
        netLossR,
        executionCostR: costR,
        flatPenaltyR: Math.max(
          0,
          Number.parseFloat(process.env.UNIFIED_CANDIDATE_DEMO_FLAT_EXIT_PENALTY_R ?? '.05') || .05
        )
      });
      const edgeR = demoCoordinatorMode ? candidateDemoEdgeR : binaryEdgeR;
      const expertBaselineDirection = expertBlend.before.buy >= expertBlend.before.sell
        ? 'buy'
        : 'sell';
      const expertBaselineChosenProbability = expertBaselineDirection === 'buy'
        ? expertBlend.before.buy
        : expertBlend.before.sell;
      const expertBaselineOppositeProbability = expertBaselineDirection === 'buy'
        ? expertBlend.before.sell
        : expertBlend.before.buy;
      const expertBaselineEdgeR = unifiedCandidateDemoExpectedEdge({
        chosenProbability: expertBaselineChosenProbability,
        oppositeProbability: expertBaselineOppositeProbability,
        flatProbability: expertBlend.before.flat,
        netRewardR,
        netLossR,
        executionCostR: costR,
        flatPenaltyR: Math.max(
          0,
          Number.parseFloat(
            process.env.UNIFIED_CANDIDATE_DEMO_FLAT_EXIT_PENALTY_R ?? '.05'
          ) || .05
        )
      });
      const reasons: string[] = [];
      if (newsBlackout) reasons.push('CALENDAR_HIGH_IMPACT_BLACKOUT');
      if (calendarQuality === 'missing') reasons.push('CALENDAR_STATE_MISSING');
      const newsGateReasons = unifiedNewsGateReasons({
        required: (process.env.NEWS_REQUIRED_FOR_TRADING ?? 'false').toLowerCase() === 'true',
        quality: newsQuality,
        actionableDirectionalScore: newsScore,
        actionableConfidence: newsConfidence,
        blockingConflict: newsConflict,
        blockingRecentHighImpact: newsRecentHighImpact,
        calendarBlackout: newsBlackout,
        chosen
      });
      const horizonGateReasons = unifiedHorizonGateReasons(heads);
      reasons.push(...newsGateReasons);
      reasons.push(...horizonGateReasons);
      reasons.push(...bundleReasons);
      reasons.push(...(reentryGuard?.reasons ?? []));
      if (probability < minProbability) reasons.push('DIRECTION_PROBABILITY_BELOW_THRESHOLD');
      if (edgeR < minEdge) reasons.push('NET_EXPECTED_EDGE_BELOW_THRESHOLD');
      if (candidateDirectionalMode) {
        // Candidate exploration keeps the calendar/news/bundle contracts but
        // replaces the approved lane's promotion threshold and unanimous-head
        // requirement with its explicit three-class exploration policy.
        reasons.splice(0, reasons.length, ...unifiedCandidatePaperBlockingReasons(reasons));
        reasons.push(...candidatePolicy.reasons);
        if (demoCoordinatorMode && probability < candidateDemoMinProbability) {
          reasons.push('CANDIDATE_DEMO_DIRECTION_PROBABILITY_BELOW_THRESHOLD');
        }
        if (demoCoordinatorMode && candidateDemoEdgeR < candidateDemoMinEdge) {
          reasons.push('CANDIDATE_DEMO_NET_EXPECTED_EDGE_BELOW_THRESHOLD');
        }
      }
      if (learningCanaryMode && (!exactUnifiedSourceModelVersions || !exactUnifiedSourceModelVersionsHash)) {
        reasons.push('UNIFIED_LEARNING_CANARY_SOURCE_MODELS_INVALID');
      }
      // Resolve the model/market decision before applying the optional
      // execution-only guard. This preserves the exact directional proposal
      // for learning telemetry while preventing the guarded slice from ever
      // reaching risk preflight, Signal creation or MT5 order submission.
      const decisionBlockingReasons = unique(reasons);
      const proposedDecision: ProposedDecision = decisionBlockingReasons.length
        ? 'abstain'
        : chosen;
      const xauusdOffSessionExecutionGuard =
        unifiedLearningCanaryXauusdOffSessionExecutionGuard({
          mode,
          symbol,
          session: calibrationSession
        });
      if (xauusdOffSessionExecutionGuard.blocked) {
        reasons.push(
          UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER
        );
      }
      const blockingReasons = unique(reasons);
      const expertDistanceNumerator = expertBlend.perHorizon.reduce(
        (total, horizon) => total + horizon.opinions.reduce(
          (sum, opinion) => sum + opinion.effectiveWeight * .5 * (
            Math.abs(opinion.probabilities.buy - horizon.before.buy)
            + Math.abs(opinion.probabilities.flat - horizon.before.flat)
            + Math.abs(opinion.probabilities.sell - horizon.before.sell)
          ),
          0
        ),
        0
      );
      const expertWeightTotal = expertBlend.perHorizon.reduce(
        (total, horizon) => total + horizon.opinions.reduce(
          (sum, opinion) => sum + opinion.effectiveWeight,
          0
        ),
        0
      );
      const expertBaselineAction = rawHeadCandidatePolicy.decision === 'abstain'
        ? 'no_trade'
        : rawHeadCandidatePolicy.decision;
      const externalOnlyAction = rawBaselineCandidatePolicy.decision === 'abstain'
        ? 'no_trade'
        : rawBaselineCandidatePolicy.decision;
      const preRlAction = baselineCandidatePolicy.decision === 'abstain'
        ? 'no_trade'
        : baselineCandidatePolicy.decision;
      const postRlProbabilityAction = candidatePolicy.decision === 'abstain'
        ? 'no_trade'
        : candidatePolicy.decision;
      const expertFinalAction = proposedDecision === 'abstain'
        ? 'no_trade'
        : proposedDecision;
      const feedbackRecordingFailures = heads.flatMap((head) =>
        head.feedbackRecorded === false
          ? [{
              horizonMinutes: head.horizonMinutes,
              modelVersion: head.modelVersion,
              reason: head.feedbackError
                ?? 'BASELINE_PREDICTION_FEEDBACK_RECORD_FAILED'
            }]
          : []
      );
      const auditHorizonWeightTotal = ([5, 15, 30] as const).reduce(
        (sum, horizon) => sum + Math.max(0, finite(router.weights[horizon])),
        0
      );
      const persistedExpertHorizons = expertBlend.perHorizon.map((horizon) => {
        const normalizedHorizonWeight = auditHorizonWeightTotal > Number.EPSILON
          ? Math.max(
              0,
              finite(router.weights[horizon.horizonMinutes as 5 | 15 | 30])
            ) / auditHorizonWeightTotal
          : 0;
        return {
          ...horizon,
          horizon: `${horizon.horizonMinutes}m`,
          totalWeight: horizon.externalWeight * normalizedHorizonWeight,
          experts: horizon.opinions.map((opinion) => ({
            expertId: opinion.expertId,
            modelVersion: opinion.modelVersion,
            algorithm: opinion.algorithm,
            rawProbabilities: opinion.probabilities,
            routerWeight: opinion.routerWeight,
            effectiveWeight: opinion.effectiveWeight * normalizedHorizonWeight,
            evidence: {
              ...opinion.evidence,
              status: opinion.modelStatus,
              reasons: opinion.evidenceReasons
            },
            reasons: opinion.statusReasons
          }))
        };
      });
      const expertBlendAudit: BoundedExpertBlendAudit & Record<string, unknown> = {
        ...expertBlend,
        perHorizon: persistedExpertHorizons,
        contractVersion: expertBlend.schemaVersion,
        totalWeight: expertBlend.effectiveExternalWeight,
        sharedAdvisoryBudget,
        composition: {
          contractVersion: sharedAdvisoryBudget.contractVersion,
          sequentialMixture:
            'final=(1-rl)*((1-external)*coordinator+external*experts)+rl*policy',
          coordinatorBaselineDefinition:
            'unified_heads_after_internal_factor_calibration',
          internalFactorCalibrationIsExternalAdvisor: false,
          maximumCombinedExternalExpertAndRlWeight:
            sharedAdvisoryBudget.maximumCombinedAdvisoryWeight,
          coordinatorBaselineResidual:
            sharedAdvisoryBudget.coordinatorBaselineResidual,
          externalExpertContribution:
            sharedAdvisoryBudget.externalEffectiveContribution,
          rlContribution: sharedAdvisoryBudget.rlEffectiveContribution,
          combinedAdvisoryWeight:
            sharedAdvisoryBudget.combinedAdvisoryWeight,
          rawCoordinatorProbabilities: expertBlend.before,
          internallyCalibratedCoordinatorProbabilities:
            calibratedCoordinatorProbabilities,
          preCalibrationExternalBlendProbabilities: expertBlend.after,
          externalBlendAfterInternalCalibrationProbabilities:
            advisoryBaselineProbabilities,
          finalProbabilities: {
            buy: buyProbability,
            flat: flatProbability,
            sell: sellProbability
          }
        },
        disagreement: expertWeightTotal > Number.EPSILON
          ? expertDistanceNumerator / expertWeightTotal
          : 0,
        baseline: {
          probabilities: expertBlend.before,
          action: expertBaselineAction,
          edgeR: expertBaselineEdgeR
        },
        final: {
          probabilities: {
            buy: buyProbability,
            flat: flatProbability,
            sell: sellProbability
          },
          action: expertFinalAction,
          edgeR
        },
        actionAttribution: {
          rawCoordinator: expertBaselineAction,
          afterExternalExpertsBeforeInternalCalibration: externalOnlyAction,
          beforeRl: preRlAction,
          afterRlProbabilities: postRlProbabilityAction,
          afterAllRiskAndQualityGates: expertFinalAction,
          externalExpertsChangedRawAction:
            expertBaselineAction !== externalOnlyAction,
          rlChangedProbabilityAction: preRlAction !== postRlProbabilityAction
        },
        changedAction: expertBaselineAction !== expertFinalAction,
        abstain: expertFinalAction === 'no_trade',
        feedbackRecordingFailures,
        sourceModelVersions: Object.values(sourceModelVersions),
        statusReasons: unique([
          ...expertBlend.reasons,
          ...(feedbackRecordingFailures.length
            ? ['BASELINE_PREDICTION_FEEDBACK_RECORD_FAILED']
            : [])
        ])
      };
      const factorSnapshot = buildUnifiedFactorSnapshot({
        featureNames,
        features,
        direction: chosen,
        heads,
        row,
        confidence: probability,
        edgeR,
        directionalMass: candidateDirectionalMode ? candidatePolicy.directionalMass : undefined,
        conditionalConfidence: candidateDirectionalMode ? candidatePolicy.conditionalConfidence : undefined,
        bundleId: bundle?.bundleId,
        minProbability: demoCoordinatorMode ? candidateDemoMinProbability : minProbability,
        minEdgeR: demoCoordinatorMode ? candidateDemoMinEdge : minEdge,
        router,
        regimeTransition
      });
      const probabilityThreshold = demoCoordinatorMode ? candidateDemoMinProbability : minProbability;
      const edgeThreshold = demoCoordinatorMode ? candidateDemoMinEdge : minEdge;
      const gateChecks: Record<string, unknown>[] = [
        {
          code: 'CALENDAR_BLACKOUT_CLEAR',
          passed: !newsBlackout,
          actual: newsBlackout,
          threshold: false
        },
        {
          code: 'CALENDAR_STATE_AVAILABLE',
          passed: calendarQuality !== 'missing',
          actual: calendarQuality,
          threshold: 'not_missing'
        },
        {
          code: 'NUMERIC_EVENT_CONTEXT_OBSERVED',
          passed: numericEvent.quality !== 'missing',
          actual: {
            phase: numericEvent.phase,
            eventTypeId: numericEvent.eventTypeId,
            actualKnown: numericEvent.actualKnown,
            surprise: numericEvent.surpriseDirectional,
            historicalSamplesReady:
              numericEvent.historical.sampleConfidence > 0
          },
          threshold: 'point_in_time_calendar_available'
        },
        {
          code: 'NEWS_CONTEXT_ACCEPTED',
          passed: newsGateReasons.length === 0,
          actual: newsGateReasons.length,
          threshold: 0,
          detail: newsGateReasons.join(',')
        },
        {
          code: 'NEWS_BLOCKING_CONFLICT_CLEAR',
          passed: !newsConflict,
          actual: newsBlockingConflictCount,
          threshold: 0,
          detail: `${newsConflictPolicyVersion};observed=${newsObservedConflictCount};impact>=${finite(newsConflictPolicy.minimumImpactScore, .6)};confidence>=${finite(newsConflictPolicy.minimumConfidence, .6)};age<=${finite(newsConflictPolicy.maximumAgeMinutes, 180)}m;weight>=${finite(newsConflictPolicy.minimumEffectiveWeight, .12)};sources>=${finite(newsConflictPolicy.minimumConflictSourceCount, 2)};opposingSymbolVotes=true`
        },
        {
          code: 'NEWS_ACTIONABLE_RECENT_HIGH_IMPACT_CLEAR',
          passed: !newsRecentHighImpact,
          actual: newsRecentHighImpact,
          threshold: false,
          detail: `rawObserved=${newsObservedRecentHighImpact};policy=${newsConflictPolicyVersion}`
        },
        {
          code: 'NEWS_ACTIONABLE_DIRECTION_ACCEPTED',
          passed: !newsGateReasons.includes('NEWS_DIRECTION_CONFLICT_WITH_MODEL'),
          actual: (chosen === 'buy' ? 1 : -1) * newsScore,
          threshold: `>=-${UNIFIED_NEWS_GATE_POLICY.minimumDirectionalMagnitude}_or_confidence<${UNIFIED_NEWS_GATE_POLICY.minimumDirectionalConfidence}`,
          detail: `actionableConfidence=${newsConfidence};rawScore=${newsObservedScore};rawConfidence=${newsObservedConfidence}`
        },
        {
          code: candidateDirectionalMode
            ? 'HORIZON_HEADS_AVAILABLE'
            : 'HORIZON_CONSENSUS_ACCEPTED',
          passed: candidateDirectionalMode
            ? !horizonGateReasons.includes('HORIZON_HEAD_NOT_READY')
            : horizonGateReasons.length === 0,
          actual: candidateDirectionalMode
            ? heads.filter((head) => head.status === 'predicted').length
            : horizonGateReasons.length,
          threshold: candidateDirectionalMode ? headHorizons.length : 0,
          detail: horizonGateReasons.join(',')
        },
        {
          code: 'BUNDLE_CONTRACT_ACCEPTED',
          passed: bundleReasons.length === 0,
          actual: bundleReasons.length,
          threshold: 0,
          detail: bundleReasons.join(',')
        },
        {
          code: 'DIRECTION_PROBABILITY_ACCEPTED',
          passed: probability >= probabilityThreshold,
          actual: probability,
          threshold: probabilityThreshold
        },
        {
          code: 'EXPECTED_EDGE_ACCEPTED',
          passed: edgeR >= edgeThreshold,
          actual: edgeR,
          threshold: edgeThreshold
        },
        ...(reentryGuard ? [{
          code: 'CORRELATED_REENTRY_CLEAR',
          passed: reentryGuard.status !== 'blocked',
          actual: {
            status: reentryGuard.status,
            consecutiveSameDirectionLosses: reentryGuard.consecutiveSameDirectionLosses,
            remainingSeconds: reentryGuard.remainingSeconds
          },
          threshold: 'no_active_same_direction_loss_cooldown',
          detail: reentryGuard.reasons.join(',')
        }] : []),
        ...(candidateDirectionalMode ? [
          {
            code: 'DIRECTIONAL_MASS_ACCEPTED',
            passed: candidatePolicy.directionalMass >= candidateMinDirectionalMass,
            actual: candidatePolicy.directionalMass,
            threshold: candidateMinDirectionalMass
          },
          {
            code: 'CONDITIONAL_CONFIDENCE_ACCEPTED',
            passed: candidatePolicy.conditionalConfidence >= candidateMinConditionalConfidence,
            actual: candidatePolicy.conditionalConfidence,
            threshold: candidateMinConditionalConfidence
          },
          {
            code: 'DIRECTIONAL_MARGIN_ACCEPTED',
            passed: candidatePolicy.directionalMargin >= candidateMinDirectionalMargin,
            actual: candidatePolicy.directionalMargin,
            threshold: candidateMinDirectionalMargin
          }
        ] : []),
        ...(xauusdOffSessionExecutionGuard.blocked ? [{
          code: 'UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_CLEAR',
          passed: false,
          actual: xauusdOffSessionExecutionGuard.session,
          threshold: 'not_learning_canary_xauusd_off_session',
          detail: [
            xauusdOffSessionExecutionGuard.contractVersion,
            `enabled=${xauusdOffSessionExecutionGuard.enabled}`,
            `lane=${mode}`,
            `symbol=${xauusdOffSessionExecutionGuard.symbol}`
          ].join(';')
        }] : [])
      ];
      const marketSnapshot = {
        price: finite(row.price),
        atr: finite(row.atr),
        riskDistance: finite(row.riskDistance),
        targetDistance: finite(row.targetDistance),
        spreadPoints: Math.max(0, finite(row.spreadPoints)),
        transactionCost: Math.max(0, finite(row.transactionCost)),
        costR,
        grossTargetR,
        netRewardR,
        netLossR,
        buyProbability,
        flatProbability,
        sellProbability,
        router,
        numericEvent,
        factorCalibration,
        regimeTransition,
        reentryGuard,
        marketStructureContext: row.marketStructureContext ?? null
      };
      const action: NonNullable<UnifiedInferenceResult['action']> = proposedDecision === 'abstain'
        ? 'no_trade'
        : proposedDecision;
      if (mode === 'candidate_shadow') reasons.push('CANDIDATE_SHADOW_EXECUTION_BLOCKED');
      if (mode === 'candidate_paper') reasons.push(
        'CANDIDATE_PAPER_RESEARCH_ONLY'
      );
      if (candidateDemoMode) reasons.push('CANDIDATE_TRAINED_MODEL_DEMO_EVALUATION');
      if (learningCanaryMode) reasons.push(
        'UNIFIED_REJECTED_MODEL_LEARNING_CANARY_EXPLORATION_ONLY'
      );
      const decision: UnifiedInferenceResult['decision'] = mode === 'candidate_shadow'
        ? 'candidate_shadow'
        : mode === 'candidate_paper'
          ? 'candidate_paper'
          : candidateDemoMode
            ? 'candidate_demo'
            : learningCanaryMode
              ? 'learning_canary'
            : proposedDecision;
      const riskDecision = {
        executionEligible,
        proposedDecision,
        action,
        blockingReasons,
        decisionGatePassed: blockingReasons.length === 0,
        ...(xauusdOffSessionExecutionGuard.blocked ? {
          modelDecisionGatePassed: decisionBlockingReasons.length === 0,
          executionGatePassed: false,
          executionGuards: {
            learningCanaryXauusdOffSession:
              xauusdOffSessionExecutionGuard
          }
        } : {}),
        predictionRecordingAllowed: unifiedSideEffectAllowed(mode, 'prediction_record'),
        feedbackEligible: mode !== 'waiting',
        paperMarkAllowed: unifiedSideEffectAllowed(mode, 'paper_mark'),
        signalGenerationAllowed: unifiedSideEffectAllowed(mode, 'signal_generate'),
        paperPositionAllowed: unifiedSideEffectAllowed(mode, 'paper_open'),
        riskGuardAllowed: unifiedSideEffectAllowed(mode, 'risk_guard', allowCandidateDemoExecution),
        mt5OrderAllowed: unifiedSideEffectAllowed(mode, 'mt5_order', allowCandidateDemoExecution),
        candidateDemoExecutionAllowed: candidateDemoMode && allowCandidateDemoExecution,
        learningCanaryExecutionAllowed: learningCanaryMode && allowLearningCanary,
        promotionEligible: !learningCanaryMode,
        approvedPerformanceEligible: !learningCanaryMode,
        automaticApprovalAllowed: !learningCanaryMode
      };
      const guardedDemoExecution = xauusdOffSessionExecutionGuard.blocked
        ? `blocked:${UNIFIED_LEARNING_CANARY_XAUUSD_OFF_SESSION_EXECUTION_BLOCKER}`
        : undefined;
      const initialExecutionSnapshot: Record<string, unknown> = {
        status: xauusdOffSessionExecutionGuard.blocked
          ? 'blocked'
          : 'not_attempted',
        accepted: false,
        blocked: blockingReasons.length > 0,
        source: demoCoordinatorMode ? 'demo' : paperEnabled() ? 'paper' : 'shadow'
      };
      const decisionJournalContext: UnifiedDecisionJournalContext = {
        riskDecision,
        featureNames,
        features,
        featureVectorHash,
        stateVersion: unifiedStateVersion,
        labelContractVersion: unifiedLabelContractVersion,
        trainingSymbol: symbol,
        coordinatorBundleId: bundle?.bundleId,
        sourceModelVersions: learningCanaryMode
          ? exactUnifiedSourceModelVersions
          : sourceModelVersions,
        sourceModelVersionsHash: learningCanaryMode
          ? exactUnifiedSourceModelVersionsHash
          : undefined
      };
      const baseDecisionRecord: UnifiedInferenceResult = {
        symbol,
        timestamp: String(row.timestamp),
        bundleId: bundle?.bundleId,
        decisionKey,
        decision,
        action,
        dominantDirection: chosen,
        executionStage: mode,
        executionEligible,
        shadowDecision: candidateResearchMode ? proposedDecision : undefined,
        confidence: probability,
        directionalMass: candidateDirectionalMode ? candidatePolicy.directionalMass : undefined,
        conditionalConfidence: candidateDirectionalMode ? candidatePolicy.conditionalConfidence : undefined,
        confidenceBasis: candidateDirectionalMode ? 'unconditional_direction_probability' : undefined,
        edgeR,
        newsBlackout,
        newsQuality,
        newsScore,
        newsConflict,
        calendarQuality,
        heads,
        reasons: unique(reasons),
        demoExecution: guardedDemoExecution,
        attribution: factorSnapshot,
        gateChecks,
        marketSnapshot,
        router,
        numericEvent,
        rlPolicyEvidence,
        factorCalibration,
        expertBlend: expertBlendAudit,
        executionSnapshot: initialExecutionSnapshot
      };
      // The immutable decision evidence is persisted before any order side
      // effect. A worker crash after an MT5 fill can therefore be reconciled
      // through the deterministic decision/signal key instead of losing the
      // reason why the order existed.
      if (unifiedSideEffectAllowed(mode, 'decision_record')) {
        await postApi(
          '/models/unified-market/decisions',
          buildUnifiedDecisionJournalPayload(
            baseDecisionRecord,
            decisionJournalContext
          ),
          true
        );
      }
      let paper: string | undefined;
      let demoExecution: string | undefined = guardedDemoExecution;
      let signalId: string | undefined;
      let executionSnapshot: Record<string, unknown> = { ...initialExecutionSnapshot };
      if (
        demoCoordinatorMode
        && xauusdOffSessionExecutionGuard.preflightAllowed
        && unifiedSideEffectAllowed(mode, 'signal_generate')
        && unifiedSideEffectAllowed(mode, 'risk_guard')
        && unifiedSideEffectAllowed(mode, 'mt5_order')
        && (proposedDecision === 'buy' || proposedDecision === 'sell')
        && lastPaperTimestamp.get(`unified_execution:${symbol}`) !== String(row.timestamp)
      ) {
        const executionStrategy = learningCanaryMode
          ? 'unified_learning_canary' as const
          : 'unified_candidate' as const;
        const executionModelStatus = learningCanaryMode
          ? 'rejected_learning_canary' as const
          : 'trained_demo_candidate' as const;
        const canaryLineage = learningCanaryMode
          ? {
              trainingSymbol: symbol,
              coordinatorBundleId: String(bundle?.bundleId ?? ''),
              sourceModelVersions: exactUnifiedSourceModelVersions ?? undefined,
              sourceModelVersionsHash: exactUnifiedSourceModelVersionsHash ?? undefined,
              decisionKey,
              featureVectorHash,
              stateVersion: unifiedStateVersion,
              featureCount: features.length,
              trainingScopeContract: 'single-symbol-supervised-v1' as const,
              experienceUse: 'explicit_tagged_experience_only' as const
            }
          : {};
        const preflight = await preflightUnifiedCandidateSignal({
          symbol,
          direction: proposedDecision,
          confidence: probability,
          prediction: proposedDecision === 'buy' ? 1 : -1,
          atr: finite(row.atr),
          riskDistance: finite(row.riskDistance),
          targetDistance: finite(row.targetDistance),
          executionPlanContractVersion: 'unified-cost-aware-order-plan-v1',
          signalTimestamp: String(row.timestamp),
          modelVersion: String(bundle?.bundleId ?? 'unified-candidate-bundle'),
          modelStatus: executionModelStatus,
          isNewsBlackout: newsBlackout,
          newsDataAgeSeconds: successfulNewsFeedAgeSeconds(),
          strategy: executionStrategy,
          ...canaryLineage
        });
        if (!preflight.allowed) {
          const preflightReasons = unique(preflight.reasons);
          reasons.push(...preflightReasons);
          demoExecution = `preflight_blocked:${preflightReasons.join(',')}`;
          executionSnapshot = {
            status: 'preflight_blocked',
            signalId: undefined,
            accepted: false,
            blocked: true,
            blockReasons: preflightReasons,
            source: 'demo',
            accountMode: 'demo',
            sideEffectsSuppressed: ['signal_generate', 'order_plan', 'execution_record']
          };
          // Deduplicate this closed-candle decision exactly as a normal
          // attempt. A new market state will be checked again on the next
          // closed candle, while an exhausted daily quota creates no Signal
          // or Execution-record flood for the same candidate.
          lastPaperTimestamp.set(`unified_execution:${symbol}`, String(row.timestamp));
        } else try {
          // The signal record is an internal idempotency/audit intent. It is
          // not a user-facing signal product and does not replace broker
          // execution on the MT5 Demo account.
          const signal = await postApi<{ signal_id?: string; direction?: string }>('/signals/generate', {
            symbol,
            timeframe: 'M1',
            strategy: executionStrategy,
            decisionKey,
            candleExecutionKey: `unified-candle:${unifiedStateVersion}:${symbol}:${String(row.timestamp)}`,
            technicalScore: 0,
            newsScore: Math.max(-1, Math.min(1, newsScore)),
            macroScore: 0,
            regimeScore: 0,
            riskScore: 0,
            modelPredictionScore: chosen === 'buy' ? probability : -probability,
            confidence: probability,
            demoExploration: true,
            directionalMass: candidatePolicy.directionalMass,
            conditionalConfidence: candidatePolicy.conditionalConfidence,
            unconditionalDirectionProbability: candidatePolicy.unconditionalDirectionProbability,
            confidenceBasis: 'unconditional_direction_probability',
            aiTradePermission: 'eligible_after_risk_check',
            reasons: [
              learningCanaryMode
                ? 'UNIFIED_LEARNING_CANARY_EXPLORATION_ONLY'
                : 'UNIFIED_CANDIDATE_DEMO_DIRECT',
              'THREE_CLASS_COST_AWARE_EDGE',
              'INTERNAL_EXECUTION_INTENT_NOT_SIGNAL_ONLY'
            ],
            factorSnapshot,
            sourceModelVersions: learningCanaryMode
              ? exactUnifiedSourceModelVersions
              : sourceModelVersions,
            ...canaryLineage
          }, true);
          signalId = signal.signal_id;
          if (signal.signal_id && signal.direction === proposedDecision && row.price && row.atr) {
            const execution = await executeTradingSignal({
              signalId: signal.signal_id,
              symbol,
              direction: proposedDecision,
              confidence: probability,
              prediction: proposedDecision === 'buy' ? 1 : -1,
              atr: finite(row.atr),
              riskDistance: finite(row.riskDistance),
              targetDistance: finite(row.targetDistance),
              executionPlanContractVersion:
                'unified-cost-aware-order-plan-v1',
              signalTimestamp: String(row.timestamp),
              modelVersion: String(bundle?.bundleId ?? 'unified-candidate-bundle'),
              modelStatus: executionModelStatus,
              isNewsBlackout: newsBlackout,
              newsDataAgeSeconds: successfulNewsFeedAgeSeconds(),
              strategy: executionStrategy,
              ...canaryLineage
            });
            demoExecution = execution.reasons.length
              ? `${execution.status}:${execution.reasons.join(',')}`
              : execution.status;
            executionSnapshot = {
              status: execution.status,
              signalId: signal.signal_id,
              accepted: execution.status === 'filled',
              blocked: execution.status !== 'filled',
              source: 'demo',
              accountMode: 'demo'
            };
            await recordDemoExperience({
              signalId: signal.signal_id,
              decisionKey,
              strategy: executionStrategy,
              modelVersion: String(bundle?.bundleId ?? 'unified-candidate-bundle'),
              symbol,
              timeframe: 'M1',
              timestamp: String(row.timestamp),
              decisionTimestamp: decisionEvidenceTimestamp,
              featureNames,
              features,
              rawPrediction: proposedDecision === 'buy' ? 1 : -1,
              executedAction: proposedDecision === 'buy' ? 1 : -1,
              probabilities: {
                '-1': sellProbability,
                '0': flatProbability,
                '1': buyProbability
              },
              confidence: probability,
              entryPrice: finite(row.price),
              spreadPoints: Math.max(0, finite(row.spreadPoints)),
              estimatedCostReturn: Math.max(0, finite(row.transactionCost)),
              executionStatus: execution.status,
              blockReasons: execution.reasons,
              sourceModelVersions: learningCanaryMode
                ? exactUnifiedSourceModelVersions ?? undefined
                : sourceModelVersions,
              ...canaryLineage,
              expertBlend: expertBlendAudit,
              source: 'demo'
            });
          } else {
            demoExecution = 'blocked:INTERNAL_EXECUTION_INTENT_NOT_DIRECTIONAL';
            executionSnapshot = {
              status: 'blocked',
              signalId: signal.signal_id,
              accepted: false,
              blocked: true,
              source: 'demo',
              accountMode: 'demo'
            };
          }
          lastPaperTimestamp.set(`unified_execution:${symbol}`, String(row.timestamp));
        } catch (error) {
          demoExecution = `failed:${error instanceof Error ? error.message : 'DEMO_DIRECT_COORDINATOR_ERROR'}`;
          executionSnapshot = {
            status: 'failed',
            signalId,
            accepted: false,
            blocked: true,
            source: 'demo',
            accountMode: 'demo'
          };
        }
      }
      if (paperEnabled()
        && unifiedSideEffectAllowed(mode, 'signal_generate')
        && unifiedSideEffectAllowed(mode, 'paper_open')
        && (proposedDecision === 'buy' || proposedDecision === 'sell')
        && lastPaperTimestamp.get(`${mode}:${symbol}`) !== String(row.timestamp)) {
        try {
          const candidatePaper = mode === 'candidate_paper';
          const signal = await postApi<{ signal_id?: string; direction?: string }>('/signals/generate', {
            symbol,
            timeframe: 'M1',
            strategy: candidatePaper ? 'unified_candidate' : 'standard',
            decisionKey,
            technicalScore: 0,
            newsScore: candidatePaper ? Math.max(-1, Math.min(1, newsScore)) : 0,
            macroScore: 0,
            regimeScore: 0,
            riskScore: 0,
            modelPredictionScore: chosen === 'buy' ? probability : -probability,
            confidence: probability,
            demoExploration: candidatePaper,
            directionalMass: candidatePaper ? candidatePolicy.directionalMass : undefined,
            conditionalConfidence: candidatePaper ? candidatePolicy.conditionalConfidence : undefined,
            unconditionalDirectionProbability: candidatePaper ? candidatePolicy.unconditionalDirectionProbability : undefined,
            confidenceBasis: candidatePaper ? 'unconditional_direction_probability' : undefined,
            aiTradePermission: 'eligible_after_risk_check',
            reasons: candidatePaper
              ? [
                  'UNIFIED_CANDIDATE_PAPER_EXPLORATION',
                  'DIRECTIONAL_MASS_CONDITIONAL_POLICY',
                  'PAPER_ONLY_RISK_GUARD_AND_MT5_BLOCKED'
                ]
              : ['UNIFIED_MARKET_SHADOW_COORDINATOR', 'M5_M15_M30_HEAD_CONSENSUS', 'PAPER_ONLY_NO_MT5_ORDER'],
            factorSnapshot,
            sourceModelVersions
          }, true);
          signalId = signal.signal_id;
          if (signal.signal_id && signal.direction === proposedDecision && row.price && row.atr) {
            const opened = await postApi<{ accepted?: boolean; blocked?: boolean; reasons?: string[] }>('/paper/open', {
              decisionKey,
              signalId: signal.signal_id,
              strategy: candidatePaper ? 'unified_candidate' : 'standard',
              bundleId: bundle?.bundleId,
              symbol,
              direction: proposedDecision,
              timestamp: String(row.timestamp),
              price: finite(row.price),
              atr: finite(row.atr),
              spreadPoints: Math.max(0, finite(row.spreadPoints)),
              confidence: probability,
              directionalMass: candidatePaper ? candidatePolicy.directionalMass : undefined,
              conditionalConfidence: candidatePaper ? candidatePolicy.conditionalConfidence : undefined,
              unconditionalDirectionProbability: candidatePaper ? candidatePolicy.unconditionalDirectionProbability : undefined,
              confidenceBasis: candidatePaper ? 'unconditional_direction_probability' : undefined,
              modelVersions: sourceModelVersions,
              factorSnapshot
            }, true);
            paper = opened.accepted === true ? 'opened' : `blocked:${(opened.reasons ?? []).join(',') || 'PAPER_GATE'}`;
            executionSnapshot = {
              status: opened.accepted === true ? 'opened' : 'blocked',
              signalId: signal.signal_id,
              accepted: opened.accepted === true,
              blocked: opened.accepted !== true,
              source: 'paper',
              accountMode: 'paper'
            };
          } else {
            paper = 'blocked:SIGNAL_NOT_DIRECTIONAL';
            executionSnapshot = {
              status: 'blocked',
              signalId: signal.signal_id,
              accepted: false,
              blocked: true,
              source: 'paper',
              accountMode: 'paper'
            };
          }
          // Mark the candle only after the API round-trip completed.  A
          // transient network failure can then retry the same closed candle
          // without creating duplicate positions (the API remains idempotent
          // on a signal id).
          lastPaperTimestamp.set(`${mode}:${symbol}`, String(row.timestamp));
        } catch (error) {
          paper = `failed:${error instanceof Error ? error.message : 'PAPER_COORDINATOR_ERROR'}`;
          executionSnapshot = {
            status: 'failed',
            signalId,
            accepted: false,
            blocked: true,
            source: 'paper',
            accountMode: 'paper'
          };
        }
      }
      const decisionRecord: UnifiedInferenceResult = {
        symbol,
        timestamp: String(row.timestamp),
        bundleId: bundle?.bundleId,
        decisionKey,
        decision,
        action,
        dominantDirection: chosen,
        executionStage: mode,
        executionEligible,
        shadowDecision: candidateResearchMode ? proposedDecision : undefined,
        confidence: probability,
        directionalMass: candidateDirectionalMode ? candidatePolicy.directionalMass : undefined,
        conditionalConfidence: candidateDirectionalMode ? candidatePolicy.conditionalConfidence : undefined,
        confidenceBasis: candidateDirectionalMode ? 'unconditional_direction_probability' : undefined,
        edgeR,
        newsBlackout,
        newsQuality,
        newsScore,
        newsConflict,
        calendarQuality,
        heads,
        reasons: unique(reasons),
        paper,
        demoExecution,
        attribution: factorSnapshot,
        gateChecks,
        marketSnapshot,
        router,
        numericEvent,
        rlPolicyEvidence,
        factorCalibration,
        expertBlend: expertBlendAudit,
        signalId,
        executionSnapshot
      };
      if (unifiedSideEffectAllowed(mode, 'decision_record')) {
        await postApi(
          '/models/unified-market/decisions',
          buildUnifiedDecisionJournalPayload(
            decisionRecord,
            decisionJournalContext
          ),
          true
        );
      }
      results.push(decisionRecord);
    } catch (error) {
      results.push({ symbol, decision: 'waiting', executionStage: mode, executionEligible: false, confidence: 0, edgeR: 0, newsBlackout: false, calendarQuality: 'missing', heads: [], reasons: [error instanceof Error ? error.message : 'UNIFIED_INFERENCE_FAILED'] });
    }
  }
  return results;
}
