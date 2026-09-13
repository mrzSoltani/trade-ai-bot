import { mkdir, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';

const CONTRACT = 'unified-learning-canary-analysis-v3';
const STATE_VERSION = 'unified-market-v7';
const FEATURE_COUNT = 242;
const ENTRY_REPLAY_CONTRACT = 'canary-entry-timing-replay-v1';
const PROJECT_ROOT = path.resolve(__dirname, '../../..');

export const learningCanaryAnalysisPath = (
  configured = process.env.UNIFIED_LEARNING_CANARY_ANALYSIS_PATH
    ?? './storage/runtime/unified-learning-canary-analysis.json'
): string => path.isAbsolute(configured)
  ? path.resolve(configured)
  : path.resolve(PROJECT_ROOT, configured);

type CanaryExperience = {
  experienceId: string;
  signalId: string | null;
  symbol: string;
  trainingSymbol: string;
  coordinatorBundleId: string;
  sourceModelVersionsHash: string;
  featureVectorHash: string;
  featureNames: string[];
  features: number[];
  rewardReturn: number;
  realizedPnl: number;
  closedAt: string;
  direction: 'buy' | 'sell' | null;
  barsHeld: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  peakToExitGivebackR: number | null;
  rMultiple: number | null;
  exitReason: string | null;
  exitOutcomeClass: ExitOutcomeClass;
  trailingCaptureClass: TrailingCaptureClass;
  profitCaptureRatio: number | null;
  givebackRatio: number | null;
  holdingTimeClass: 'fast' | 'normal' | 'slow' | 'unavailable';
};

type ReplayVariantId =
  | 'immediate'
  | 'wait_one_closed_bar'
  | 'adverse_sweep_reclaim_then_next_open'
  | 'directional_confirmation_then_next_open';

type ReplayVariantOutcome =
  | 'take_profit'
  | 'stop_loss'
  | 'timeout'
  | 'ambiguous'
  | 'no_trigger'
  | 'insufficient_data';

type ReplayPathOrder =
  | 'adverse_before_favorable'
  | 'favorable_before_adverse'
  | 'same_bar_ambiguous'
  | 'neither'
  | 'unavailable';

type EntryReplayVariant = {
  id: ReplayVariantId;
  triggered: boolean;
  filled: boolean;
  status: 'evaluated' | 'no_trigger' | 'ambiguous' | 'insufficient_path' | 'excluded';
  outcome: ReplayVariantOutcome;
  rMultipleNet: number | null;
  costStatus: 'known_bounded_entry_factor' | 'unavailable';
  pathEvaluated: boolean;
};

type EntryTimingReplay = {
  experienceId: string;
  signalId: string | null;
  symbol: string;
  trainingSymbol: string;
  direction: 'buy' | 'sell';
  openedAt: string;
  orderedPath: {
    status: 'evaluated' | 'ambiguous' | 'insufficient_data';
    order: ReplayPathOrder;
  };
  postStopContinuation: {
    eligible: boolean;
    status: 'evaluated' | 'ambiguous' | 'not_applicable' | 'insufficient_data';
    reclaimedEntry: boolean;
    reachedHalfR: boolean;
    reachedOneR: boolean;
    reachedOriginalTakeProfit: boolean;
  };
  variants: EntryReplayVariant[];
};

type ExitOutcomeClass =
  | 'full_take_profit'
  | 'initial_stop_loss'
  | 'trailing_stop_profit_strong'
  | 'trailing_stop_profit_small'
  | 'trailing_stop_breakeven'
  | 'trailing_stop_loss'
  | 'manual_profit'
  | 'manual_breakeven'
  | 'manual_loss'
  | 'strategy_profit'
  | 'strategy_breakeven'
  | 'strategy_loss'
  | 'other_profit'
  | 'other_breakeven'
  | 'other_loss';

type TrailingCaptureClass =
  | 'strong_profit'
  | 'small_profit'
  | 'breakeven'
  | 'loss'
  | 'not_trailing';

export type LearningCanaryAnalysis = {
  schemaVersion: typeof CONTRACT;
  generatedAt: string;
  sourceContract: 'canary-experience-feed-v2';
  replaySourceContract: typeof ENTRY_REPLAY_CONTRACT;
  replayFeedStatus: 'available' | 'unavailable';
  stateVersion: typeof STATE_VERSION;
  featureCount: typeof FEATURE_COUNT;
  explorationOnly: true;
  executionAllowed: false;
  promotionAuthority: false;
  automaticWeightMutation: false;
  allowedUse: 'research_diagnostics_and_versioned_hypotheses_only';
  overall: PerformanceSummary;
  bySymbol: Record<string, SymbolAnalysis>;
  excludedRows: number;
  excludedReplayRows: number;
};

type PerformanceSummary = {
  samples: number;
  wins: number;
  losses: number;
  breakeven: number;
  independentDays: number;
  periodStart: string | null;
  periodEnd: string | null;
  netRewardReturnAfterCost: number;
  netRealizedPnl: number;
  expectancyAfterCost: number | null;
  profitFactorAfterCost: number | null;
  winRate: number | null;
};

type FeatureFinding = {
  name: string;
  allPeriodRewardAssociation: number;
  earlierRewardAssociation: number;
  recentRewardAssociation: number;
  recentMinusEarlierAssociation: number;
  standardizedWinLossDifference: number;
  signStableAcrossTime: boolean;
  status: 'stable' | 'emerging' | 'fading' | 'unstable';
};

type SymbolAnalysis = {
  trainingSymbol: string;
  performance: PerformanceSummary;
  featureEvidenceAvailable: boolean;
  minimumEvidence: { samples: number; independentDays: number };
  topStableFeatures: FeatureFinding[];
  emergingFeatures: FeatureFinding[];
  fadingFeatures: FeatureFinding[];
  pathDiagnostics: PathDiagnostics;
  entryQualityResearch: EntryQualityResearch;
  hypotheses: Array<{
    feature: string;
    observation: string;
    status: 'unvalidated_research_hypothesis';
    requiredNextStep: 'versioned_feature_or_gate_then_purged_walk_forward_locked_holdout_and_demo_forward_test';
    executionAuthority: false;
  }>;
};

type EntryQualityCohort = {
  samples: number;
  directionOpportunityRate: number | null;
  directionFailureRate: number | null;
  poorTimingRate: number | null;
  stopTrapCandidateRate: number | null;
  meanRealizedR: number | null;
  medianMfeR: number | null;
  medianMaeR: number | null;
  medianGivebackR: number | null;
  meanProfitCaptureRatio: number | null;
};

type TemporalEntryQuality = {
  earlier: EntryQualityCohort;
  recent: EntryQualityCohort;
  recentMinusEarlier: {
    directionOpportunityRate: number | null;
    poorTimingRate: number | null;
    stopTrapCandidateRate: number | null;
    meanRealizedR: number | null;
  };
  split: {
    method: 'chronological_60_40';
    earlierSamples: number;
    recentSamples: number;
    earlierPeriodEnd: string | null;
    recentPeriodStart: string | null;
    minimumEarlierSamples: 12;
    minimumRecentSamples: 8;
  };
};

type EntryQualityResearch = {
  contractVersion: 'canary-entry-quality-shadow-v2';
  sourceContract: 'canary-experience-feed-v2';
  evidenceAvailable: boolean;
  minimumEvidence: {
    samples: 30;
    independentDays: 3;
    earlierSamples: 12;
    recentSamples: 8;
  };
  outcomeSemantics: {
    directionOpportunity: 'mfe_at_least_half_r_or_full_take_profit';
    directionFailure: 'mae_at_most_minus_eight_tenths_r_with_mfe_below_quarter_r';
    poorTiming: 'direction_opportunity_with_initial_stop_or_mae_at_most_minus_half_r';
    stopTrapCandidate: 'initial_stop_with_mfe_at_least_half_r_observed_over_recorded_trade_path';
    limitation: 'aggregate_mfe_mae_do_not_prove_adverse_before_favorable_order';
  };
  all: EntryQualityCohort;
  temporal: TemporalEntryQuality;
  byDirection: Record<'buy' | 'sell', EntryQualityCohort>;
  byHoldingTime: Record<string, EntryQualityCohort>;
  sweepTrapTimingCohorts: Array<{
    cohort: string;
    observableProxy: string;
    activeThreshold: string;
    active: EntryQualityCohort;
    inactive: EntryQualityCohort;
    recentActive: EntryQualityCohort;
    status: 'descriptive_proxy_only';
  }>;
  outcomeClassCounts: Record<string, number>;
  trailingCaptureCounts: Record<string, number>;
  outcomeComposition: {
    fullTakeProfit: number;
    initialStopLoss: number;
    trailingSmallProfit: number;
    trailingMeaningfulProfit: number;
    otherOutcomes: number;
  };
  targetSeparatedFeatureAssociations: Array<{
    feature: string;
    directionOpportunityAssociation: number;
    poorTimingAssociation: number;
    realizedCaptureAssociation: number;
    earlierPoorTimingAssociation: number;
    recentPoorTimingAssociation: number;
    status: 'descriptive_target_separated';
  }>;
  causalEntryReplay: CausalEntryReplayResearch;
  entryExperimentPlan: {
    schemaVersion: 'entry-timing-counterfactual-plan-v1';
    symbolIsolation: true;
    causalRequirements: [
      'entry_time_242_feature_vector',
      'subsequent_closed_m1_candles_only',
      'next_open_fill_for_delayed_variants',
      'same_cost_and_stop_target_contract',
      'purged_chronological_evaluation'
    ];
    variants: Array<{
      id:
        | 'immediate'
        | 'wait_one_closed_bar'
        | 'adverse_sweep_reclaim_then_next_open'
        | 'directional_confirmation_then_next_open';
      trigger: string;
      fill: 'recorded_entry' | 'next_open_after_trigger';
      status: 'evaluated_separately_by_causal_replay_feed';
      executionAllowed: false;
    }>;
    primaryTargets: [
      'direction_opportunity_without_exit_policy',
      'entry_adverse_excursion_before_favorable_move',
      'net_r_under_fixed_exit_contract'
    ];
    executionAllowed: false;
    liveAllowed: false;
    demoTradeReductionAllowed: false;
  };
  hypotheses: Array<{
    id: string;
    observation: string;
    status: 'unvalidated_research_hypothesis';
    allowedNextStep: 'versioned_shadow_evaluation_with_purged_walk_forward_and_demo_forward_test';
    executionAuthority: false;
  }>;
  executionAuthority: false;
  liveAuthority: false;
  demoTradeReductionAllowed: false;
  semantics: 'entry_time_features_plus_broker_path_and_ordered_m1_replay_research';
};

type ReplayVariantSummary = {
  samples: number;
  triggered: number;
  filled: number;
  pathEvaluated: number;
  netEvaluated: number;
  takeProfit: number;
  stopLoss: number;
  timeout: number;
  ambiguous: number;
  noTrigger: number;
  insufficientData: number;
  netR: number | null;
  meanR: number | null;
  profitFactor: number | null;
  successRate: number | null;
  poorTimingRescued: number;
  otherwiseSuccessfulWorsened: number;
};

type CausalEntryReplayResearch = {
  contractVersion: 'canary-entry-timing-replay-analysis-v1';
  sourceContract: typeof ENTRY_REPLAY_CONTRACT;
  symbolIsolation: true;
  matchedSamples: number;
  evidenceAvailable: boolean;
  minimumEvidence: { samples: 30; independentDays: 3 };
  orderedEvidence: {
    samples: number;
    adverseBeforeFavorable: number;
    favorableBeforeAdverse: number;
    sameBarAmbiguous: number;
    neither: number;
    unavailable: number;
  };
  postStopContinuation: {
    eligibleInitialStopSamples: number;
    evaluatedSamples: number;
    ambiguous: number;
    insufficientData: number;
    reclaimedEntry: number;
    reachedHalfR: number;
    reachedOneR: number;
    reachedOriginalTakeProfit: number;
    reachedHalfROrMoreRate: number | null;
    originalTakeProfitRate: number | null;
  };
  variants: Record<ReplayVariantId, ReplayVariantSummary>;
  interpretation: {
    timingEvidence: 'ordered_closed_m1_first_passage_and_post_stop_continuation';
    liquidityLanguage: 'observable_sweep_reclaim_proxy_without_participant_intent_claim';
    sameCandleRule: 'both_barriers_same_candle_is_ambiguous_and_excluded_from_r_metrics';
  };
  executionAuthority: false;
  liveAuthority: false;
  automaticWeightMutation: false;
  demoTradeReductionAllowed: false;
};

type PathDiagnostics = {
  contractVersion: 'canary-trade-path-diagnostics-v1';
  availableSamples: number;
  meanR: number | null;
  medianMfeR: number | null;
  medianMaeR: number | null;
  medianGivebackR: number | null;
  meanBarsHeld: number | null;
  reachedHalfR: number;
  reachedOneR: number;
  reachedTwoR: number;
  stopLikeLosses: number;
  givebackAtLeastPointThreeR: number;
  efficientCapture: number;
  byDirection: Record<'buy' | 'sell', PerformanceSummary>;
  exitReasonCounts: Record<string, number>;
  semantics: 'broker_recorded_path_diagnostics_not_entry_causality';
};

const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);

const nullableFinite = (value: unknown): number | null =>
  finite(value) ? value : null;

const EXIT_OUTCOME_CLASSES = new Set<ExitOutcomeClass>([
  'full_take_profit',
  'initial_stop_loss',
  'trailing_stop_profit_strong',
  'trailing_stop_profit_small',
  'trailing_stop_breakeven',
  'trailing_stop_loss',
  'manual_profit',
  'manual_breakeven',
  'manual_loss',
  'strategy_profit',
  'strategy_breakeven',
  'strategy_loss',
  'other_profit',
  'other_breakeven',
  'other_loss'
]);

const TRAILING_CAPTURE_CLASSES = new Set<TrailingCaptureClass>([
  'strong_profit', 'small_profit', 'breakeven', 'loss', 'not_trailing'
]);

const REPLAY_API_VARIANT_STATUSES = new Set([
  'evaluated', 'no_trigger', 'ambiguous', 'insufficient_path', 'excluded'
]);
const REPLAY_API_VARIANT_OUTCOMES = new Set([
  'take_profit', 'stop_loss', 'horizon', 'ambiguous', 'no_trigger', 'excluded'
]);

const apiBase = (): string =>
  (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');

const internalSecret = (): string =>
  process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';

const entryReplayFetchTimeoutMs = (): number => {
  const configured = Number.parseInt(
    process.env.ENTRY_QUALITY_SHADOW_REPLAY_TIMEOUT_MS ?? '180000',
    10
  );
  return Math.max(
    60_000,
    Math.min(300_000, Number.isFinite(configured) ? configured : 180_000)
  );
};

const normalizedExperience = (value: unknown): CanaryExperience | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const row = value as Record<string, unknown>;
  const featureNames = Array.isArray(row.featureNames)
    ? row.featureNames.filter((item): item is string => typeof item === 'string')
    : [];
  const features = Array.isArray(row.features)
    ? row.features.filter(finite)
    : [];
  const symbol = typeof row.symbol === 'string' ? row.symbol.toUpperCase() : '';
  const trainingSymbol = typeof row.trainingSymbol === 'string'
    ? row.trainingSymbol.toUpperCase()
    : '';
  const closedAt = typeof row.closedAt === 'string' ? row.closedAt : '';
  const outcomeContract = row.outcomeContract
    && typeof row.outcomeContract === 'object'
    && !Array.isArray(row.outcomeContract)
    ? row.outcomeContract as Record<string, unknown>
    : null;
  const exitOutcomeClass = String(
    row.exitOutcomeClass ?? outcomeContract?.exitOutcomeClass ?? ''
  ) as ExitOutcomeClass;
  const trailingCaptureClass = String(
    row.trailingCaptureClass ?? outcomeContract?.trailingCaptureClass ?? ''
  ) as TrailingCaptureClass;
  if (
    typeof row.experienceId !== 'string'
    || !symbol
    || trainingSymbol !== symbol
    || typeof row.coordinatorBundleId !== 'string'
    || !/^[a-f0-9]{64}$/.test(String(row.sourceModelVersionsHash ?? ''))
    || !/^[a-f0-9]{64}$/.test(String(row.featureVectorHash ?? ''))
    || row.stateVersion !== STATE_VERSION
    || row.featureCount !== FEATURE_COUNT
    || row.trainingScopeContract !== 'single-symbol-supervised-v1'
    || outcomeContract?.schemaVersion !== 'causal-trade-outcome-v1'
    || !EXIT_OUTCOME_CLASSES.has(exitOutcomeClass)
    || !TRAILING_CAPTURE_CLASSES.has(trailingCaptureClass)
    || featureNames.length !== FEATURE_COUNT
    || features.length !== FEATURE_COUNT
    || !finite(row.rewardReturn)
    || !finite(row.realizedPnl)
    || !Number.isFinite(Date.parse(closedAt))
  ) return null;
  return {
    experienceId: row.experienceId,
    signalId: typeof row.signalId === 'string' && row.signalId.trim()
      ? row.signalId.trim().slice(0, 200)
      : null,
    symbol,
    trainingSymbol,
    coordinatorBundleId: row.coordinatorBundleId,
    sourceModelVersionsHash: String(row.sourceModelVersionsHash),
    featureVectorHash: String(row.featureVectorHash),
    featureNames,
    features,
    rewardReturn: row.rewardReturn,
    realizedPnl: row.realizedPnl,
    closedAt: new Date(closedAt).toISOString(),
    direction: row.direction === 'buy' || row.direction === 'sell'
      ? row.direction
      : null,
    barsHeld: nullableFinite(row.barsHeld ?? outcomeContract.barsHeld),
    maxFavorableR: nullableFinite(row.maxFavorableR ?? outcomeContract.maxFavorableR),
    maxAdverseR: nullableFinite(row.maxAdverseR ?? outcomeContract.maxAdverseR),
    peakToExitGivebackR: nullableFinite(row.givebackR ?? row.peakToExitGivebackR ?? outcomeContract.givebackR),
    rMultiple: nullableFinite(row.realizedR ?? row.rMultiple ?? outcomeContract.realizedR),
    exitReason: typeof row.exitReason === 'string'
      ? row.exitReason.trim().slice(0, 160) || null
      : null,
    exitOutcomeClass,
    trailingCaptureClass,
    profitCaptureRatio: nullableFinite(
      row.profitCaptureRatio ?? outcomeContract.profitCaptureRatio
    ),
    givebackRatio: nullableFinite(row.givebackRatio ?? outcomeContract.givebackRatio),
    holdingTimeClass: row.holdingTimeClass === 'fast'
      || row.holdingTimeClass === 'normal'
      || row.holdingTimeClass === 'slow'
      ? row.holdingTimeClass
      : outcomeContract.holdingTimeClass === 'fast'
        || outcomeContract.holdingTimeClass === 'normal'
        || outcomeContract.holdingTimeClass === 'slow'
        ? outcomeContract.holdingTimeClass
        : 'unavailable'
  };
};

const normalizedReplay = (value: unknown): EntryTimingReplay | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const row = value as Record<string, unknown>;
  const symbol = typeof row.symbol === 'string' ? row.symbol.toUpperCase() : '';
  const trainingSymbol = typeof row.trainingSymbol === 'string'
    ? row.trainingSymbol.toUpperCase()
    : '';
  const direction = row.direction === 'buy' || row.direction === 'sell'
    ? row.direction
    : null;
  const openedAt = typeof row.openedAt === 'string' ? row.openedAt : '';
  const closedAt = typeof row.closedAt === 'string' ? row.closedAt : '';
  const entryPrice = nullableFinite(row.entryPrice);
  const initialStopLoss = nullableFinite(row.initialStopLoss);
  const takeProfit = nullableFinite(row.takeProfit);
  const riskDistance = nullableFinite(row.riskDistance);
  const plannedRewardR = nullableFinite(row.plannedRewardR);
  const orderedPath = row.orderedPath && typeof row.orderedPath === 'object'
    && !Array.isArray(row.orderedPath)
    ? row.orderedPath as Record<string, unknown>
    : null;
  const postStop = row.postStopContinuation
    && typeof row.postStopContinuation === 'object'
    && !Array.isArray(row.postStopContinuation)
    ? row.postStopContinuation as Record<string, unknown>
    : null;
  if (
    typeof row.experienceId !== 'string'
    || !row.experienceId.trim()
    || typeof row.signalId !== 'string'
    || !row.signalId.trim()
    || row.maturity !== 'mature'
    || !Array.isArray(row.exclusionReasons)
    || row.exclusionReasons.length > 0
    || !symbol
    || trainingSymbol !== symbol
    || !direction
    || !Number.isFinite(Date.parse(openedAt))
    || !Number.isFinite(Date.parse(closedAt))
    || Date.parse(closedAt) < Date.parse(openedAt)
    || entryPrice === null
    || initialStopLoss === null
    || takeProfit === null
    || riskDistance === null
    || riskDistance <= 0
    || plannedRewardR === null
    || plannedRewardR <= 0
    || (direction === 'buy'
      ? !(initialStopLoss < entryPrice && takeProfit > entryPrice)
      : !(initialStopLoss > entryPrice && takeProfit < entryPrice))
    || (row.costStatus !== 'known_bounded_entry_factor'
      && row.costStatus !== 'unavailable')
    || (row.costStatus === 'known_bounded_entry_factor'
      ? !finite(row.transactionCostR) || row.transactionCostR < 0
      : row.transactionCostR !== null)
    || !orderedPath
    || !postStop
    || typeof postStop.eligible !== 'boolean'
    || !Array.isArray(row.variants)
  ) return null;
  const orderedStatus = String(orderedPath.status ?? '');
  const order: ReplayPathOrder = orderedStatus === 'ambiguous'
    ? 'same_bar_ambiguous'
    : orderedStatus === 'not_reached'
      ? 'neither'
      : orderedStatus === 'evaluated'
        ? orderedPath.adverseBeforeFavorable === true
          ? 'adverse_before_favorable'
          : orderedPath.adverseBeforeFavorable === false
            ? 'favorable_before_adverse'
            : 'unavailable'
        : orderedStatus === 'excluded'
          ? 'unavailable'
          : 'unavailable';
  if (!['evaluated', 'ambiguous', 'not_reached', 'excluded'].includes(orderedStatus)) {
    return null;
  }
  if (
    ![
      'initial_stop', 'half_r', 'one_r', 'original_take_profit',
      'ambiguous', 'none'
    ].includes(String(orderedPath.firstEvent ?? ''))
    || (orderedStatus === 'evaluated'
      && typeof orderedPath.adverseBeforeFavorable !== 'boolean')
    || (orderedStatus === 'ambiguous' && orderedPath.firstEvent !== 'ambiguous')
  ) return null;
  const variants = row.variants.flatMap((item): EntryReplayVariant[] => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return [];
    const variant = item as Record<string, unknown>;
    if (
      !REPLAY_VARIANT_IDS.includes(variant.id as ReplayVariantId)
      || typeof variant.triggered !== 'boolean'
      || typeof variant.filled !== 'boolean'
      || !REPLAY_API_VARIANT_STATUSES.has(String(variant.status ?? ''))
      || !REPLAY_API_VARIANT_OUTCOMES.has(String(variant.outcome ?? ''))
      || (variant.costStatus !== 'known_bounded_entry_factor'
        && variant.costStatus !== 'unavailable')
      || (variant.rMultipleNet !== null && !finite(variant.rMultipleNet))
      || (variant.rMultipleGross !== null && !finite(variant.rMultipleGross))
      || (variant.filled && !variant.triggered)
      || (variant.status === 'evaluated'
        && (!variant.triggered || !variant.filled))
      || (variant.status === 'no_trigger'
        && (variant.triggered || variant.filled || variant.outcome !== 'no_trigger'))
      || (variant.status === 'ambiguous' && variant.outcome !== 'ambiguous')
      || (variant.costStatus === 'unavailable' && variant.rMultipleNet !== null)
      || (variant.status === 'evaluated'
        && variant.costStatus === 'known_bounded_entry_factor'
        && !finite(variant.rMultipleNet))
    ) return [];
    const rawOutcome = String(variant.outcome);
    const outcome: ReplayVariantOutcome = rawOutcome === 'horizon'
      ? 'timeout'
      : rawOutcome === 'excluded'
        ? 'insufficient_data'
        : rawOutcome as ReplayVariantOutcome;
    return [{
      id: variant.id as ReplayVariantId,
      triggered: variant.triggered,
      filled: variant.filled,
      status: variant.status as EntryReplayVariant['status'],
      outcome,
      rMultipleNet: nullableFinite(variant.rMultipleNet),
      costStatus: variant.costStatus,
      pathEvaluated: variant.status === 'evaluated'
        && (outcome === 'take_profit' || outcome === 'stop_loss' || outcome === 'timeout')
    }];
  });
  if (
    variants.length !== REPLAY_VARIANT_IDS.length
    || new Set(variants.map((variant) => variant.id)).size !== REPLAY_VARIANT_IDS.length
  ) return null;
  const postStatusRaw = String(postStop.status ?? '');
  if (![
    'evaluated', 'not_initial_stop', 'stop_not_observed',
    'insufficient_post_stop_window', 'excluded'
  ].includes(postStatusRaw)) return null;
  if (
    postStatusRaw === 'evaluated'
    && (
      postStop.eligible !== true
      || typeof postStop.reclaimedEntry !== 'boolean'
      || typeof postStop.reachedHalfR !== 'boolean'
      || typeof postStop.reachedOneR !== 'boolean'
      || typeof postStop.reachedOriginalTp !== 'boolean'
    )
  ) return null;
  const postStatus: EntryTimingReplay['postStopContinuation']['status'] =
    postStatusRaw === 'evaluated'
      ? 'evaluated'
      : postStatusRaw === 'not_initial_stop' || postStatusRaw === 'stop_not_observed'
        ? 'not_applicable'
        : 'insufficient_data';
  return {
    experienceId: row.experienceId.trim().slice(0, 200),
    signalId: row.signalId.trim().slice(0, 200),
    symbol,
    trainingSymbol,
    direction,
    openedAt: new Date(openedAt).toISOString(),
    orderedPath: {
      status: orderedStatus === 'evaluated'
        ? 'evaluated'
        : orderedStatus === 'ambiguous'
          ? 'ambiguous'
          : 'insufficient_data',
      order
    },
    postStopContinuation: {
      eligible: postStop.eligible,
      status: postStatus,
      reclaimedEntry: postStatus === 'evaluated' && postStop.reclaimedEntry === true,
      reachedHalfR: postStatus === 'evaluated' && postStop.reachedHalfR === true,
      reachedOneR: postStatus === 'evaluated' && postStop.reachedOneR === true,
      reachedOriginalTakeProfit: postStatus === 'evaluated'
        && postStop.reachedOriginalTp === true
    },
    variants
  };
};

const performance = (rows: CanaryExperience[]): PerformanceSummary => {
  const ordered = [...rows].sort((left, right) =>
    left.closedAt.localeCompare(right.closedAt)
  );
  const positive = ordered.filter((row) => row.rewardReturn > 0);
  const negative = ordered.filter((row) => row.rewardReturn < 0);
  const grossPositive = positive.reduce((sum, row) => sum + row.rewardReturn, 0);
  const grossNegative = Math.abs(
    negative.reduce((sum, row) => sum + row.rewardReturn, 0)
  );
  const samples = ordered.length;
  return {
    samples,
    wins: positive.length,
    losses: negative.length,
    breakeven: samples - positive.length - negative.length,
    independentDays: new Set(ordered.map((row) => row.closedAt.slice(0, 10))).size,
    periodStart: ordered[0]?.closedAt ?? null,
    periodEnd: ordered.at(-1)?.closedAt ?? null,
    netRewardReturnAfterCost: ordered.reduce((sum, row) => sum + row.rewardReturn, 0),
    netRealizedPnl: ordered.reduce((sum, row) => sum + row.realizedPnl, 0),
    expectancyAfterCost: samples
      ? ordered.reduce((sum, row) => sum + row.rewardReturn, 0) / samples
      : null,
    // No-loss samples are not assigned an infinite PF; the absence of a
    // denominator is insufficient evidence and must remain explicitly N/A.
    profitFactorAfterCost: grossNegative > 0
      ? grossPositive / grossNegative
      : null,
    winRate: samples ? positive.length / samples : null
  };
};

const correlation = (left: number[], right: number[]): number => {
  if (left.length !== right.length || left.length < 3) return 0;
  const leftMean = left.reduce((sum, value) => sum + value, 0) / left.length;
  const rightMean = right.reduce((sum, value) => sum + value, 0) / right.length;
  let numerator = 0;
  let leftVariance = 0;
  let rightVariance = 0;
  for (let index = 0; index < left.length; index += 1) {
    const leftDelta = left[index]! - leftMean;
    const rightDelta = right[index]! - rightMean;
    numerator += leftDelta * rightDelta;
    leftVariance += leftDelta ** 2;
    rightVariance += rightDelta ** 2;
  }
  const denominator = Math.sqrt(leftVariance * rightVariance);
  return denominator > 0 ? Math.max(-1, Math.min(1, numerator / denominator)) : 0;
};

const mean = (values: number[]): number =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;

const median = (values: number[]): number | null => {
  if (!values.length) return null;
  const ordered = [...values].sort((left, right) => left - right);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2
    ? ordered[middle]!
    : (ordered[middle - 1]! + ordered[middle]!) / 2;
};

const pathDiagnostics = (rows: CanaryExperience[]): PathDiagnostics => {
  const pathRows = rows.filter((row) => row.rMultiple !== null);
  const mfe = pathRows.flatMap((row) => row.maxFavorableR === null ? [] : [row.maxFavorableR]);
  const mae = pathRows.flatMap((row) => row.maxAdverseR === null ? [] : [row.maxAdverseR]);
  const giveback = pathRows.flatMap((row) =>
    row.peakToExitGivebackR === null ? [] : [row.peakToExitGivebackR]
  );
  const bars = pathRows.flatMap((row) => row.barsHeld === null ? [] : [row.barsHeld]);
  const exitReasonCounts: Record<string, number> = {};
  for (const row of pathRows) {
    if (!row.exitReason) continue;
    exitReasonCounts[row.exitReason] = (exitReasonCounts[row.exitReason] ?? 0) + 1;
  }
  return {
    contractVersion: 'canary-trade-path-diagnostics-v1',
    availableSamples: pathRows.length,
    meanR: pathRows.length
      ? mean(pathRows.map((row) => row.rMultiple!))
      : null,
    medianMfeR: median(mfe),
    medianMaeR: median(mae),
    medianGivebackR: median(giveback),
    meanBarsHeld: bars.length ? mean(bars) : null,
    reachedHalfR: pathRows.filter((row) => (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) >= .5).length,
    reachedOneR: pathRows.filter((row) => (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) >= 1).length,
    reachedTwoR: pathRows.filter((row) => (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) >= 2).length,
    stopLikeLosses: pathRows.filter((row) => row.rMultiple! <= -.8).length,
    givebackAtLeastPointThreeR: pathRows.filter((row) =>
      (row.peakToExitGivebackR ?? Number.NEGATIVE_INFINITY) >= .3
    ).length,
    efficientCapture: pathRows.filter((row) =>
      (row.maxFavorableR ?? 0) > 0
      && (row.peakToExitGivebackR ?? Number.POSITIVE_INFINITY) <= .25 * row.maxFavorableR!
    ).length,
    byDirection: {
      buy: performance(rows.filter((row) => row.direction === 'buy')),
      sell: performance(rows.filter((row) => row.direction === 'sell'))
    },
    exitReasonCounts,
    semantics: 'broker_recorded_path_diagnostics_not_entry_causality'
  };
};

const nullableRate = (numerator: number, denominator: number): number | null =>
  denominator > 0 ? numerator / denominator : null;

const nullableMean = (values: Array<number | null>): number | null => {
  const usable = values.filter((value): value is number => value !== null);
  return usable.length ? mean(usable) : null;
};

const cohortDelta = (recent: number | null, earlier: number | null): number | null =>
  recent === null || earlier === null ? null : recent - earlier;

const directionOpportunity = (row: CanaryExperience): boolean =>
  (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) >= .5
  || row.exitOutcomeClass === 'full_take_profit';

const directionFailure = (row: CanaryExperience): boolean =>
  (row.maxAdverseR ?? Number.POSITIVE_INFINITY) <= -.8
  && (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) < .25;

const poorTiming = (row: CanaryExperience): boolean =>
  directionOpportunity(row)
  && (
    row.exitOutcomeClass === 'initial_stop_loss'
    || (row.maxAdverseR ?? Number.POSITIVE_INFINITY) <= -.5
  );

const stopTrapCandidate = (row: CanaryExperience): boolean =>
  row.exitOutcomeClass === 'initial_stop_loss'
  && (row.maxFavorableR ?? Number.NEGATIVE_INFINITY) >= .5;

const entryQualityCohort = (rows: CanaryExperience[]): EntryQualityCohort => {
  const pathRows = rows.filter((row) =>
    row.rMultiple !== null
    && row.maxFavorableR !== null
    && row.maxAdverseR !== null
  );
  const samples = pathRows.length;
  return {
    samples,
    directionOpportunityRate: nullableRate(
      pathRows.filter(directionOpportunity).length,
      samples
    ),
    directionFailureRate: nullableRate(
      pathRows.filter(directionFailure).length,
      samples
    ),
    poorTimingRate: nullableRate(pathRows.filter(poorTiming).length, samples),
    stopTrapCandidateRate: nullableRate(
      pathRows.filter(stopTrapCandidate).length,
      samples
    ),
    meanRealizedR: nullableMean(pathRows.map((row) => row.rMultiple)),
    medianMfeR: median(pathRows.map((row) => row.maxFavorableR!)),
    medianMaeR: median(pathRows.map((row) => row.maxAdverseR!)),
    medianGivebackR: median(pathRows.flatMap((row) =>
      row.peakToExitGivebackR === null ? [] : [row.peakToExitGivebackR]
    )),
    meanProfitCaptureRatio: nullableMean(
      pathRows.map((row) => row.profitCaptureRatio)
    )
  };
};

type ProxyDefinition = {
  cohort: string;
  featureNames: string[];
  observableProxy: string;
  activeThreshold: string;
  active: (values: number[], direction: 'buy' | 'sell') => boolean;
};

const featureValue = (
  row: CanaryExperience,
  names: string[]
): number | null => {
  for (const name of names) {
    const index = row.featureNames.indexOf(name);
    if (index >= 0 && finite(row.features[index])) return row.features[index]!;
  }
  return null;
};

const proxyDefinitions: ProxyDefinition[] = [
  {
    cohort: 'm1_extreme_close_sweep_rejection_proxy',
    featureNames: ['m1_close_location', 'm1_body_atr', 'm1_range_atr'],
    observableProxy: 'directional extreme close with bounded body relative to range; no participant-intent claim',
    activeThreshold: 'side_close_location>=0.70_and_abs_body_atr<=0.55*range_atr',
    active: ([closeLocation, bodyAtr, rangeAtr], direction) => {
      const sideClose = direction === 'buy' ? closeLocation : 1 - closeLocation;
      return sideClose >= .70 && Math.abs(bodyAtr) <= .55 * Math.max(rangeAtr, 0);
    }
  },
  {
    cohort: 'm1_breakout_extension_proxy',
    featureNames: ['m1_breakout_position_20', 'm1_gap_atr'],
    observableProxy: 'directional extension near a twenty-bar boundary plus entry gap proxy',
    activeThreshold: 'side_breakout_position>=0.80_or_side_gap_atr>=0.50',
    active: ([breakout, gap], direction) => {
      const side = direction === 'buy' ? 1 : -1;
      return side * breakout >= .80 || side * gap >= .50;
    }
  },
  {
    cohort: 'm1_compression_release_timing_proxy',
    featureNames: [
      'm1_volatility_compression_5_20',
      'm1_range_acceleration_1_5',
      'm1_return_acceleration_3_6'
    ],
    observableProxy: 'compression followed by directional range/return acceleration',
    activeThreshold: 'compression>=0.20_and_range_acceleration>=1_and_side_return_acceleration>0',
    active: ([compression, rangeAcceleration, returnAcceleration], direction) =>
      compression >= .20
      && rangeAcceleration >= 1
      && (direction === 'buy' ? 1 : -1) * returnAcceleration > 0
  },
  {
    cohort: 'multi_timeframe_direction_conflict_proxy',
    featureNames: ['m1_trend_direction', 'm5_trend_direction', 'm15_trend_direction'],
    observableProxy: 'entry direction conflicts with at least two causal short/setup timeframe trends',
    activeThreshold: 'at_least_two_side_adjusted_trends_below_zero',
    active: (values, direction) => {
      const side = direction === 'buy' ? 1 : -1;
      return values.filter((value) => side * value < 0).length >= 2;
    }
  }
];

const REPLAY_VARIANT_IDS: ReplayVariantId[] = [
  'immediate',
  'wait_one_closed_bar',
  'adverse_sweep_reclaim_then_next_open',
  'directional_confirmation_then_next_open'
];

function replayVariantSummary(
  rows: Array<{ experience: CanaryExperience; replay: EntryTimingReplay }>,
  id: ReplayVariantId
): ReplayVariantSummary {
  const variants = rows.flatMap(({ experience, replay }) => {
    const variant = replay.variants.find((item) => item.id === id);
    return variant ? [{ experience, replay, variant }] : [];
  });
  const rValues = variants.flatMap(({ variant }) =>
    variant.outcome !== 'ambiguous'
      && variant.outcome !== 'no_trigger'
      && variant.outcome !== 'insufficient_data'
      && variant.costStatus === 'known_bounded_entry_factor'
      && variant.rMultipleNet !== null
      ? [variant.rMultipleNet]
      : []
  );
  const grossProfit = rValues
    .filter((value) => value > 0)
    .reduce((sum, value) => sum + value, 0);
  const grossLoss = Math.abs(rValues
    .filter((value) => value < 0)
    .reduce((sum, value) => sum + value, 0));
  const count = (outcome: ReplayVariantOutcome): number =>
    variants.filter(({ variant }) => variant.outcome === outcome).length;
  const pathEvaluated = variants.filter(({ variant }) => variant.pathEvaluated).length;
  const netEvaluated = rValues.length;
  return {
    samples: variants.length,
    triggered: variants.filter(({ variant }) => variant.triggered).length,
    filled: variants.filter(({ variant }) => variant.filled).length,
    pathEvaluated,
    netEvaluated,
    takeProfit: count('take_profit'),
    stopLoss: count('stop_loss'),
    timeout: count('timeout'),
    ambiguous: count('ambiguous'),
    noTrigger: count('no_trigger'),
    insufficientData: count('insufficient_data'),
    netR: netEvaluated ? rValues.reduce((sum, value) => sum + value, 0) : null,
    meanR: netEvaluated ? mean(rValues) : null,
    profitFactor: grossLoss > 0 ? grossProfit / grossLoss : null,
    successRate: pathEvaluated ? count('take_profit') / pathEvaluated : null,
    poorTimingRescued: id === 'immediate'
      ? 0
      : variants.filter(({ experience, variant }) =>
        experience.exitOutcomeClass === 'initial_stop_loss'
        && variant.outcome === 'take_profit'
      ).length,
    otherwiseSuccessfulWorsened: id === 'immediate'
      ? 0
      : variants.filter(({ experience, variant }) =>
        experience.exitOutcomeClass === 'full_take_profit'
        && variant.outcome === 'stop_loss'
      ).length
  };
}

function causalEntryReplayResearch(
  experiences: CanaryExperience[],
  replays: EntryTimingReplay[],
  independentDays: number
): CausalEntryReplayResearch {
  const experienceById = new Map(experiences.map((row) => [row.experienceId, row]));
  const seen = new Set<string>();
  const matched = replays.flatMap((replay) => {
    if (seen.has(replay.experienceId)) return [];
    const experience = experienceById.get(replay.experienceId);
    if (
      !experience
      || experience.symbol !== replay.symbol
      || experience.trainingSymbol !== replay.trainingSymbol
      || (experience.direction !== null && experience.direction !== replay.direction)
      || (experience.signalId !== null && replay.signalId !== null
        && experience.signalId !== replay.signalId)
    ) return [];
    seen.add(replay.experienceId);
    return [{ experience, replay }];
  });
  const orderCount = (order: ReplayPathOrder): number => matched.filter(
    ({ replay }) => replay.orderedPath.order === order
  ).length;
  const stopRows = matched.filter(({ experience, replay }) =>
    experience.exitOutcomeClass === 'initial_stop_loss'
    && replay.postStopContinuation.eligible
  );
  const evaluatedStopRows = stopRows.filter(({ replay }) =>
    replay.postStopContinuation.status === 'evaluated'
  );
  const variants = Object.fromEntries(REPLAY_VARIANT_IDS.map((id) => [
    id,
    replayVariantSummary(matched, id)
  ])) as Record<ReplayVariantId, ReplayVariantSummary>;
  return {
    contractVersion: 'canary-entry-timing-replay-analysis-v1',
    sourceContract: ENTRY_REPLAY_CONTRACT,
    symbolIsolation: true,
    matchedSamples: matched.length,
    evidenceAvailable: matched.length >= 30 && independentDays >= 3,
    minimumEvidence: { samples: 30, independentDays: 3 },
    orderedEvidence: {
      samples: matched.length,
      adverseBeforeFavorable: orderCount('adverse_before_favorable'),
      favorableBeforeAdverse: orderCount('favorable_before_adverse'),
      sameBarAmbiguous: orderCount('same_bar_ambiguous'),
      neither: orderCount('neither'),
      unavailable: orderCount('unavailable')
    },
    postStopContinuation: {
      eligibleInitialStopSamples: stopRows.length,
      evaluatedSamples: evaluatedStopRows.length,
      ambiguous: stopRows.filter(({ replay }) =>
        replay.postStopContinuation.status === 'ambiguous'
      ).length,
      insufficientData: stopRows.filter(({ replay }) =>
        replay.postStopContinuation.status === 'insufficient_data'
      ).length,
      reclaimedEntry: evaluatedStopRows.filter(({ replay }) =>
        replay.postStopContinuation.reclaimedEntry
      ).length,
      reachedHalfR: evaluatedStopRows.filter(({ replay }) =>
        replay.postStopContinuation.reachedHalfR
      ).length,
      reachedOneR: evaluatedStopRows.filter(({ replay }) =>
        replay.postStopContinuation.reachedOneR
      ).length,
      reachedOriginalTakeProfit: evaluatedStopRows.filter(({ replay }) =>
        replay.postStopContinuation.reachedOriginalTakeProfit
      ).length,
      reachedHalfROrMoreRate: nullableRate(
        evaluatedStopRows.filter(({ replay }) =>
          replay.postStopContinuation.reachedHalfR
        ).length,
        evaluatedStopRows.length
      ),
      originalTakeProfitRate: nullableRate(
        evaluatedStopRows.filter(({ replay }) =>
          replay.postStopContinuation.reachedOriginalTakeProfit
        ).length,
        evaluatedStopRows.length
      )
    },
    variants,
    interpretation: {
      timingEvidence: 'ordered_closed_m1_first_passage_and_post_stop_continuation',
      liquidityLanguage: 'observable_sweep_reclaim_proxy_without_participant_intent_claim',
      sameCandleRule: 'both_barriers_same_candle_is_ambiguous_and_excluded_from_r_metrics'
    },
    executionAuthority: false,
    liveAuthority: false,
    automaticWeightMutation: false,
    demoTradeReductionAllowed: false
  };
}

function buildEntryQualityResearch(
  rows: CanaryExperience[],
  independentDays: number,
  replays: EntryTimingReplay[]
): EntryQualityResearch {
  const ordered = [...rows].sort((left, right) =>
    left.closedAt.localeCompare(right.closedAt)
  );
  const splitIndex = Math.max(1, Math.floor(ordered.length * .6));
  const earlier = ordered.slice(0, splitIndex);
  const recent = ordered.slice(splitIndex);
  const evidenceAvailable = ordered.length >= 30
    && independentDays >= 3
    && earlier.length >= 12
    && recent.length >= 8;
  // The evidence gate controls hypotheses and automatic conclusions, not honest
  // descriptive telemetry.  Hiding real outcomes until the gate matured made a
  // low-sample cohort look like it contained no TP/SL/trailing observations.
  const descriptiveRows = ordered;
  const earlierCohort = entryQualityCohort(earlier);
  const recentCohort = entryQualityCohort(recent);
  const byHoldingTime: Record<string, EntryQualityCohort> = {};
  for (const holdingClass of ['fast', 'normal', 'slow', 'unavailable'] as const) {
    byHoldingTime[holdingClass] = entryQualityCohort(
      descriptiveRows.filter((row) => row.holdingTimeClass === holdingClass)
    );
  }
  const sweepTrapTimingCohorts = proxyDefinitions.map((definition) => {
    const classified = descriptiveRows.flatMap((row) => {
      if (!row.direction) return [];
      const values = definition.featureNames.map((name) => featureValue(row, [name]));
      if (values.some((value) => value === null)) return [];
      return [{ row, active: definition.active(values as number[], row.direction) }];
    });
    return {
      cohort: definition.cohort,
      observableProxy: definition.observableProxy,
      activeThreshold: definition.activeThreshold,
      active: entryQualityCohort(
        classified.filter((item) => item.active).map((item) => item.row)
      ),
      inactive: entryQualityCohort(
        classified.filter((item) => !item.active).map((item) => item.row)
      ),
      recentActive: entryQualityCohort(
        classified
          .filter((item) => item.active && recent.includes(item.row))
          .map((item) => item.row)
      ),
      status: 'descriptive_proxy_only' as const
    };
  });
  const outcomeClassCounts: Record<string, number> = {};
  const trailingCaptureCounts: Record<string, number> = {};
  for (const row of descriptiveRows) {
    outcomeClassCounts[row.exitOutcomeClass] =
      (outcomeClassCounts[row.exitOutcomeClass] ?? 0) + 1;
    trailingCaptureCounts[row.trailingCaptureClass] =
      (trailingCaptureCounts[row.trailingCaptureClass] ?? 0) + 1;
  }
  const targetSeparatedFeatureAssociations = evidenceAvailable
    ? ordered[0]!.featureNames.map((feature, featureIndex) => {
      const usable = ordered.filter((row) =>
          row.rMultiple !== null
          && row.maxFavorableR !== null
          && row.maxAdverseR !== null
        );
      const earlierUsable = usable.filter((row) => earlier.includes(row));
      const recentUsable = usable.filter((row) => recent.includes(row));
      const values = usable.map((row) => row.features[featureIndex]!);
      const captureUsable = usable.filter((row) => row.profitCaptureRatio !== null);
      return {
          feature,
          // Opportunity depends on excursion only and is independent of the
          // realized exit policy/capture label.
          directionOpportunityAssociation: correlation(
            values,
            usable.map((row) => directionOpportunity(row) ? 1 : 0)
          ),
          // Timing has its own target; realized R is deliberately absent.
          poorTimingAssociation: correlation(
            values,
            usable.map((row) => poorTiming(row) ? 1 : 0)
          ),
          // Exit capture remains a separate descriptive target.
          realizedCaptureAssociation: correlation(
            captureUsable.map((row) => row.features[featureIndex]!),
            captureUsable.map((row) => row.profitCaptureRatio!)
          ),
          earlierPoorTimingAssociation: correlation(
            earlierUsable.map((row) => row.features[featureIndex]!),
            earlierUsable.map((row) => poorTiming(row) ? 1 : 0)
          ),
          recentPoorTimingAssociation: correlation(
            recentUsable.map((row) => row.features[featureIndex]!),
            recentUsable.map((row) => poorTiming(row) ? 1 : 0)
          ),
          status: 'descriptive_target_separated' as const
        };
      }).filter((finding) =>
        Math.max(
          Math.abs(finding.directionOpportunityAssociation),
          Math.abs(finding.poorTimingAssociation),
          Math.abs(finding.realizedCaptureAssociation)
        ) >= .05
      ).sort((left, right) =>
        Math.max(
          Math.abs(right.directionOpportunityAssociation),
          Math.abs(right.poorTimingAssociation)
        ) - Math.max(
          Math.abs(left.directionOpportunityAssociation),
          Math.abs(left.poorTimingAssociation)
        )
      ).slice(0, 24)
    : [];
  const hypotheses = evidenceAvailable
    ? sweepTrapTimingCohorts.flatMap((cohort) => {
        const activeRate = cohort.active.poorTimingRate;
        const inactiveRate = cohort.inactive.poorTimingRate;
        if (
          cohort.active.samples < 5
          || cohort.inactive.samples < 5
          || activeRate === null
          || inactiveRate === null
          || Math.abs(activeRate - inactiveRate) < .10
        ) return [];
        return [{
          id: `${cohort.cohort}_poor_timing_difference`,
          observation: `descriptive_poor_timing_rate_active_${activeRate.toFixed(4)}_inactive_${inactiveRate.toFixed(4)}`,
          status: 'unvalidated_research_hypothesis' as const,
          allowedNextStep: 'versioned_shadow_evaluation_with_purged_walk_forward_and_demo_forward_test' as const,
          executionAuthority: false as const
        }];
      }).slice(0, 8)
    : [];
  return {
    contractVersion: 'canary-entry-quality-shadow-v2',
    sourceContract: 'canary-experience-feed-v2',
    evidenceAvailable,
    minimumEvidence: {
      samples: 30,
      independentDays: 3,
      earlierSamples: 12,
      recentSamples: 8
    },
    outcomeSemantics: {
      directionOpportunity: 'mfe_at_least_half_r_or_full_take_profit',
      directionFailure: 'mae_at_most_minus_eight_tenths_r_with_mfe_below_quarter_r',
      poorTiming: 'direction_opportunity_with_initial_stop_or_mae_at_most_minus_half_r',
      stopTrapCandidate: 'initial_stop_with_mfe_at_least_half_r_observed_over_recorded_trade_path',
      limitation: 'aggregate_mfe_mae_do_not_prove_adverse_before_favorable_order'
    },
    all: entryQualityCohort(descriptiveRows),
    temporal: {
      earlier: earlierCohort,
      recent: recentCohort,
      recentMinusEarlier: {
        directionOpportunityRate: cohortDelta(
          recentCohort.directionOpportunityRate,
          earlierCohort.directionOpportunityRate
        ),
        poorTimingRate: cohortDelta(
          recentCohort.poorTimingRate,
          earlierCohort.poorTimingRate
        ),
        stopTrapCandidateRate: cohortDelta(
          recentCohort.stopTrapCandidateRate,
          earlierCohort.stopTrapCandidateRate
        ),
        meanRealizedR: cohortDelta(
          recentCohort.meanRealizedR,
          earlierCohort.meanRealizedR
        )
      },
      split: {
        method: 'chronological_60_40',
        earlierSamples: earlier.length,
        recentSamples: recent.length,
        earlierPeriodEnd: earlier.at(-1)?.closedAt ?? null,
        recentPeriodStart: recent[0]?.closedAt ?? null,
        minimumEarlierSamples: 12,
        minimumRecentSamples: 8
      }
    },
    byDirection: {
      buy: entryQualityCohort(descriptiveRows.filter((row) => row.direction === 'buy')),
      sell: entryQualityCohort(descriptiveRows.filter((row) => row.direction === 'sell'))
    },
    byHoldingTime,
    sweepTrapTimingCohorts,
    outcomeClassCounts,
    trailingCaptureCounts,
    outcomeComposition: {
      fullTakeProfit: outcomeClassCounts.full_take_profit ?? 0,
      initialStopLoss: outcomeClassCounts.initial_stop_loss ?? 0,
      trailingSmallProfit: outcomeClassCounts.trailing_stop_profit_small ?? 0,
      trailingMeaningfulProfit: outcomeClassCounts.trailing_stop_profit_strong ?? 0,
      otherOutcomes: Math.max(
        0,
        descriptiveRows.length
          - (outcomeClassCounts.full_take_profit ?? 0)
          - (outcomeClassCounts.initial_stop_loss ?? 0)
          - (outcomeClassCounts.trailing_stop_profit_small ?? 0)
          - (outcomeClassCounts.trailing_stop_profit_strong ?? 0)
      )
    },
    targetSeparatedFeatureAssociations,
    causalEntryReplay: causalEntryReplayResearch(rows, replays, independentDays),
    entryExperimentPlan: {
      schemaVersion: 'entry-timing-counterfactual-plan-v1',
      symbolIsolation: true,
      causalRequirements: [
        'entry_time_242_feature_vector',
        'subsequent_closed_m1_candles_only',
        'next_open_fill_for_delayed_variants',
        'same_cost_and_stop_target_contract',
        'purged_chronological_evaluation'
      ],
      variants: [
        {
          id: 'immediate',
          trigger: 'use_the_recorded_entry_without_delay',
          fill: 'recorded_entry',
          status: 'evaluated_separately_by_causal_replay_feed',
          executionAllowed: false
        },
        {
          id: 'wait_one_closed_bar',
          trigger: 'wait_for_one_complete_m1_bar_after_the_original_decision',
          fill: 'next_open_after_trigger',
          status: 'evaluated_separately_by_causal_replay_feed',
          executionAllowed: false
        },
        {
          id: 'adverse_sweep_reclaim_then_next_open',
          trigger: 'observe_a_direction_adverse_closed_bar_sweep_and_reclaim_under_a_versioned_ohlc_rule',
          fill: 'next_open_after_trigger',
          status: 'evaluated_separately_by_causal_replay_feed',
          executionAllowed: false
        },
        {
          id: 'directional_confirmation_then_next_open',
          trigger: 'observe_a_closed_bar_directional_confirmation_under_a_versioned_body_and_close_location_rule',
          fill: 'next_open_after_trigger',
          status: 'evaluated_separately_by_causal_replay_feed',
          executionAllowed: false
        }
      ],
      primaryTargets: [
        'direction_opportunity_without_exit_policy',
        'entry_adverse_excursion_before_favorable_move',
        'net_r_under_fixed_exit_contract'
      ],
      executionAllowed: false,
      liveAllowed: false,
      demoTradeReductionAllowed: false
    },
    hypotheses,
    executionAuthority: false,
    liveAuthority: false,
    demoTradeReductionAllowed: false,
    semantics: 'entry_time_features_plus_broker_path_and_ordered_m1_replay_research'
  };
}

const featureFindings = (rows: CanaryExperience[]): FeatureFinding[] => {
  if (!rows.length) return [];
  const ordered = [...rows].sort((left, right) => left.closedAt.localeCompare(right.closedAt));
  const split = Math.max(1, Math.floor(ordered.length * .6));
  const earlier = ordered.slice(0, split);
  const recent = ordered.slice(split);
  const reward = ordered.map((row) => row.rewardReturn);
  const earlierReward = earlier.map((row) => row.rewardReturn);
  const recentReward = recent.map((row) => row.rewardReturn);
  return ordered[0]!.featureNames.map((name, featureIndex) => {
    const values = ordered.map((row) => row.features[featureIndex]!);
    const earlierAssociation = correlation(
      earlier.map((row) => row.features[featureIndex]!),
      earlierReward
    );
    const recentAssociation = correlation(
      recent.map((row) => row.features[featureIndex]!),
      recentReward
    );
    const winValues = ordered
      .filter((row) => row.rewardReturn > 0)
      .map((row) => row.features[featureIndex]!);
    const lossValues = ordered
      .filter((row) => row.rewardReturn < 0)
      .map((row) => row.features[featureIndex]!);
    const valueMean = mean(values);
    const scale = Math.sqrt(mean(values.map((value) => (value - valueMean) ** 2)));
    const delta = recentAssociation - earlierAssociation;
    const signStable = Math.abs(earlierAssociation) >= .03
      && Math.abs(recentAssociation) >= .03
      && Math.sign(earlierAssociation) === Math.sign(recentAssociation);
    const status: FeatureFinding['status'] = signStable
      ? 'stable'
      : Math.abs(recentAssociation) >= Math.max(.05, Math.abs(earlierAssociation) * 1.5)
        ? 'emerging'
        : Math.abs(earlierAssociation) >= Math.max(.05, Math.abs(recentAssociation) * 1.5)
          ? 'fading'
          : 'unstable';
    return {
      name,
      allPeriodRewardAssociation: correlation(values, reward),
      earlierRewardAssociation: earlierAssociation,
      recentRewardAssociation: recentAssociation,
      recentMinusEarlierAssociation: delta,
      standardizedWinLossDifference: scale > 0
        ? (mean(winValues) - mean(lossValues)) / scale
        : 0,
      signStableAcrossTime: signStable,
      status
    };
  });
};

export const analyzeLearningCanaryExperiences = (
  values: unknown[],
  generatedAt = new Date().toISOString(),
  replayValues: unknown[] = [],
  replayFeedAvailable = replayValues.length > 0
): LearningCanaryAnalysis => {
  const parsed = values.map(normalizedExperience);
  const rows = parsed.filter((row): row is CanaryExperience => row !== null);
  const parsedReplays = replayValues.map(normalizedReplay);
  const replayRows = parsedReplays.filter((row): row is EntryTimingReplay => row !== null);
  const bySymbol: Record<string, SymbolAnalysis> = {};
  for (const symbol of [...new Set(rows.map((row) => row.symbol))].sort()) {
    const cohort = rows.filter((row) => row.symbol === symbol);
    const summary = performance(cohort);
    const evidenceAvailable = summary.samples >= 30 && summary.independentDays >= 3;
    const findings = evidenceAvailable ? featureFindings(cohort) : [];
    const byMagnitude = (left: FeatureFinding, right: FeatureFinding): number =>
      Math.abs(right.recentRewardAssociation) - Math.abs(left.recentRewardAssociation);
    const stable = findings.filter((row) => row.status === 'stable').sort(byMagnitude).slice(0, 16);
    const emerging = findings.filter((row) => row.status === 'emerging').sort(byMagnitude).slice(0, 16);
    const fading = findings.filter((row) => row.status === 'fading')
      .sort((left, right) => Math.abs(right.earlierRewardAssociation) - Math.abs(left.earlierRewardAssociation))
      .slice(0, 16);
    bySymbol[symbol] = {
      trainingSymbol: symbol,
      performance: summary,
      featureEvidenceAvailable: evidenceAvailable,
      minimumEvidence: { samples: 30, independentDays: 3 },
      topStableFeatures: stable,
      emergingFeatures: emerging,
      fadingFeatures: fading,
      pathDiagnostics: pathDiagnostics(cohort),
      entryQualityResearch: buildEntryQualityResearch(
        cohort,
        summary.independentDays,
        replayRows.filter((replay) => replay.symbol === symbol)
      ),
      hypotheses: emerging.slice(0, 8).map((row) => ({
        feature: row.name,
        observation: `recent_reward_association_changed_from_${row.earlierRewardAssociation.toFixed(6)}_to_${row.recentRewardAssociation.toFixed(6)}`,
        status: 'unvalidated_research_hypothesis',
        requiredNextStep: 'versioned_feature_or_gate_then_purged_walk_forward_locked_holdout_and_demo_forward_test',
        executionAuthority: false
      }))
    };
  }
  return {
    schemaVersion: CONTRACT,
    generatedAt,
    sourceContract: 'canary-experience-feed-v2',
    replaySourceContract: ENTRY_REPLAY_CONTRACT,
    replayFeedStatus: replayFeedAvailable ? 'available' : 'unavailable',
    stateVersion: STATE_VERSION,
    featureCount: FEATURE_COUNT,
    explorationOnly: true,
    executionAllowed: false,
    promotionAuthority: false,
    automaticWeightMutation: false,
    allowedUse: 'research_diagnostics_and_versioned_hypotheses_only',
    overall: performance(rows),
    bySymbol,
    excludedRows: values.length - rows.length,
    excludedReplayRows: replayValues.length - replayRows.length
  };
};

export async function fetchLearningCanaryExperiences(limit = 2_000): Promise<unknown[]> {
  const boundedLimit = Math.max(1, Math.min(2_000, Math.trunc(limit)));
  const response = await fetch(
    `${apiBase()}/v1/experiences/demo/learning-canary?limit=${boundedLimit}`,
    {
      headers: { 'x-internal-secret': internalSecret() },
      signal: AbortSignal.timeout(60_000)
    }
  );
  const envelope = await response.json().catch(() => null) as Record<string, unknown> | null;
  const data = envelope?.data && typeof envelope.data === 'object'
    ? envelope.data as Record<string, unknown>
    : null;
  if (!response.ok || envelope?.success !== true || !data) {
    throw new Error(`LEARNING_CANARY_FEED_HTTP_${response.status}`);
  }
  if (
    data.contractVersion !== 'canary-experience-feed-v2'
    || data.explorationOnly !== true
    || data.promotionEligible !== false
    || data.automaticApprovalAllowed !== false
    || !Array.isArray(data.allowedUse)
    || !data.allowedUse.includes('research_diagnostics')
    || !Array.isArray(data.experiences)
  ) throw new Error('LEARNING_CANARY_FEED_CONTRACT_INVALID');
  return data.experiences;
}

export async function fetchLearningCanaryEntryReplays(limit = 2_000): Promise<unknown[]> {
  const boundedLimit = Math.max(1, Math.min(2_000, Math.trunc(limit)));
  const response = await fetch(
    `${apiBase()}/v1/experiences/demo/learning-canary/entry-replay?limit=${boundedLimit}`,
    {
      headers: { 'x-internal-secret': internalSecret() },
      // The endpoint performs bounded, indexed PIT tick joins for every
      // symbol scope. Keep this research-only request bounded, but allow a
      // full 2k replay census to complete under concurrent model training.
      signal: AbortSignal.timeout(entryReplayFetchTimeoutMs())
    }
  );
  const envelope = await response.json().catch(() => null) as Record<string, unknown> | null;
  const data = envelope?.data && typeof envelope.data === 'object'
    ? envelope.data as Record<string, unknown>
    : null;
  if (!response.ok || envelope?.success !== true || !data) {
    throw new Error(`LEARNING_CANARY_ENTRY_REPLAY_HTTP_${response.status}`);
  }
  if (
    data.contractVersion !== ENTRY_REPLAY_CONTRACT
    || data.sourceCandleContractVersion !== 'market-observation-v2'
    || data.outcomeContractVersion !== 'causal-trade-outcome-v1'
    || data.researchOnly !== true
    || data.executionAuthority !== false
    || data.promotionEligible !== false
    || !Array.isArray(data.replays)
    || !Number.isSafeInteger(data.count)
    || data.count !== data.replays.length
  ) throw new Error('LEARNING_CANARY_ENTRY_REPLAY_CONTRACT_INVALID');
  return data.replays;
}

export async function runLearningCanaryAnalysis(): Promise<LearningCanaryAnalysis> {
  const [experienceResult, replayResult] = await Promise.allSettled([
    fetchLearningCanaryExperiences(),
    fetchLearningCanaryEntryReplays()
  ]);
  if (experienceResult.status === 'rejected') throw experienceResult.reason;
  const replayAvailable = replayResult.status === 'fulfilled';
  const snapshot = analyzeLearningCanaryExperiences(
    experienceResult.value,
    new Date().toISOString(),
    replayAvailable ? replayResult.value : [],
    replayAvailable
  );
  await persistLearningCanaryAnalysis(snapshot);
  return snapshot;
}

export async function persistLearningCanaryAnalysis(
  snapshot: LearningCanaryAnalysis
): Promise<void> {
  const target = learningCanaryAnalysisPath();
  await mkdir(path.dirname(target), { recursive: true });
  const temporary = `${target}.${process.pid}.tmp`;
  await writeFile(temporary, JSON.stringify(snapshot, null, 2), 'utf8');
  await rename(temporary, target);
}

