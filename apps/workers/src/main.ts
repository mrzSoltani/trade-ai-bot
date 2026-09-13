import { loadProjectEnvironment } from '@forex-ai/utils';
import { createHash } from 'node:crypto';
import {
  syncDecisionMarketCandles,
  syncMarketResearch
} from './market-data-research';
import {
  marketGapRepairDue,
  readMarketGapRepairSnapshot,
  runMarketGapRepair
} from './market-data-gap-repair';
import {
  marketDataDeepBackfillMaxPagesPerCycle,
  marketDataDeepBackfillPollSeconds,
  runMarketDataDeepBackfillSlice
} from './market-data-deep-backfill';
import { runModelInference } from './model-inference';
import { labelMatureModelPredictions } from './model-feedback';
import { runFoundationInference } from './foundation-inference';
import { runFoundationHistoricalEvaluation } from './foundation-historical-evaluation';
import {
  runSpecialistCurrentInference,
  runSpecialistShadow,
  specialistCurrentInferenceWasDeferred,
  summarizeCandlestickSharpOperationalMetrics,
  summarizeSpecialistOutputs
} from './specialist-shadow';
import { collectNews } from './news-collector';
import { collectForexFactoryCalendar } from './forex-factory-calendar';
import { runResearchTraining } from './research-training';
import {
  isUnifiedDatasetTransportFailure,
  runUnifiedMarketTraining
} from './unified-market-training';
import { runUnifiedNeuralChallengerTrainingSlice } from './unified-neural-challenger-training';
import {
  runUnifiedNeuralChallengerInference,
  type UnifiedNeuralInferenceResult
} from './unified-neural-challenger-inference';
import {
  runUnifiedSequenceTrainingSlice,
  sequenceTrainingBudget,
  type SequenceChallengerAlgorithm
} from './unified-sequence-challenger-training';
import {
  recordSuccessfulNewsFeedCollection,
  runUnifiedMarketInference,
  summarizeUnifiedInferenceRuntime
} from './unified-market-inference';
import {
  runUnifiedCausalSsmChallengerInference,
  runUnifiedPatchTstChallengerInference,
  runUnifiedSequenceChallengerInference,
  type UnifiedSequenceInferenceResult
} from './unified-sequence-challenger-inference';
import { runFastScalpTraining } from './fast-scalp-training';
import { runFastScalpInference } from './fast-scalp';
import { runFastScalpExitManager } from './fast-scalp-exit';
import { runUnifiedRlTrainingCycle } from './rl-training';
import { runOfflineCqlCurrentInference } from './offline-cql-current-inference';
import { runRlDemoCycle } from './rl-demo';
import { runNewsLanguageTraining } from './news-language-training';
import { runExitPolicyTraining } from './exit-policy-training';
import { runImpulsePrecursorTraining } from './impulse-precursor-training';
import {
  fastOpportunityCensusMaxPagesPerScheduledCycle,
  fastOpportunityCensusSymbols,
  runFastOpportunityCensus
} from './fast-opportunity-census';
import { runSafeDemoTradingReset } from './safe-demo-reset';
import { runEntryQualityShadowAnalysisSuite } from './entry-quality-shadow-challenger';
import { fetchMomentumThesisExitShadowReport } from './momentum-thesis-exit-shadow';
import { createCoalescedAsyncTask } from './coalesced-task';
import {
  heavyResearchSerializationEnabled,
  isLowMemorySerializedTask,
  neuralResearchStartupDelayMilliseconds,
  neuralShadowInferenceIntervalMilliseconds,
  nextNeuralResearchLane,
  type NeuralResearchLaneId
} from './low-memory-scheduling';
import {
  SerialHeavyTaskScheduler,
  withoutSerialTaskContext,
  type SerialTaskSchedulerEvent
} from './serial-heavy-task-scheduler';
import {
  isForexWeekendSessionClosed,
  isMarketResearchSyncDue
} from './forex-market-session';
import { flushAgentHeartbeats, startAgentHeartbeat, stopAgentHeartbeat, updateAgent } from './agent-heartbeat';
import { claimControlAction, completeControlAction, getPendingControlActions, refreshRuntimeSettings } from './runtime-settings';
import { createTrainingLifecycle, publishTrainingNotification, safeTrainingDetail } from './training-notifications';
import {
  buildTrainingResultNotificationPayload,
  type TrainingBudgetInput
} from './training-result-report';

loadProjectEnvironment();
startAgentHeartbeat();
const inlineMode = (process.env.QUEUE_MODE ?? 'redis').toLowerCase() === 'inline';
const newsInterval = Math.max(60, Number.parseInt(process.env.GDELT_POLL_INTERVAL_SECONDS ?? process.env.RSS_POLL_INTERVAL_SECONDS ?? '300', 10) || 300) * 1_000;
const calendarInterval = Math.max(
  30,
  Number.parseInt(
    process.env.FOREX_FACTORY_POLL_INTERVAL_SECONDS ?? '60',
    10
  ) || 60
) * 1_000;
const marketInterval = Math.max(60, Number.parseInt(process.env.MARKET_DATA_SYNC_INTERVAL_SECONDS ?? '300', 10) || 300) * 1_000;
const closedMarketInterval = Math.max(
  marketInterval / 1_000,
  Number.parseInt(process.env.MARKET_DATA_CLOSED_SESSION_SYNC_INTERVAL_SECONDS ?? '900', 10) || 900
) * 1_000;
const seconds = (name: string, fallback: number, minimum: number): number => Math.max(minimum, Number.parseInt(process.env[name] ?? String(fallback), 10) || fallback) * 1_000;
const enabled = (name: string, fallback = false): boolean => (process.env[name] ?? String(fallback)).toLowerCase() === 'true';
const configuredNumber = (
  name: string,
  fallback: number,
  secondaryName?: string
): number => {
  const raw = process.env[name] ?? (secondaryName
    ? process.env[secondaryName]
    : undefined);
  const parsed = Number.parseInt(raw ?? String(fallback), 10);
  return Number.isFinite(parsed) ? parsed : fallback;
};
const sharedEvaluationBudget = (): Pick<
  TrainingBudgetInput,
  'walkForwardFolds' | 'walkForwardSeeds'
> => ({
  walkForwardFolds: configuredNumber('MODEL_WALK_FORWARD_FOLDS', 3),
  walkForwardSeeds: configuredNumber('MODEL_WALK_FORWARD_MIN_SEEDS', 3)
});
const trainingDurationSeconds = (startedAt: string): number => {
  const start = Date.parse(startedAt);
  return Number.isFinite(start)
    ? Math.max(0, (Date.now() - start) / 1_000)
    : 0;
};
const trainingInterval = (): number => enabled('LEGACY_EXECUTION_LOCK', true) && !enabled('LEGACY_RESEARCH_TRAINING_ENABLED')
  ? seconds('UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS', 3_600, 1_800)
  : seconds('MODEL_TRAINING_INTERVAL_SECONDS', 86_400, 3_600);
const trainingRetryInterval = Math.max(300, Number.parseInt(process.env.UNIFIED_MARKET_TRAINING_RETRY_SECONDS ?? process.env.MODEL_TRAINING_RETRY_SECONDS ?? '900', 10) || 900) * 1_000;
const trainingSchedulePollInterval = Math.min(trainingRetryInterval, 60_000);
const inferenceInterval = Math.max(60, Number.parseInt(process.env.MODEL_INFERENCE_INTERVAL_SECONDS ?? '300', 10) || 300) * 1_000;
const unifiedInferenceInterval = Math.max(60, Number.parseInt(process.env.UNIFIED_MARKET_INFERENCE_INTERVAL_SECONDS ?? '60', 10) || 60) * 1_000;
const neuralShadowInferenceInterval =
  neuralShadowInferenceIntervalMilliseconds();
const fastScalpInterval = Math.max(1, Number.parseInt(process.env.FAST_SCALP_INTERVAL_SECONDS ?? '2', 10) || 2) * 1_000;
const fastScalpExitInterval = Math.max(1, Number.parseInt(process.env.FAST_SCALP_EXIT_INTERVAL_SECONDS ?? '2', 10) || 2) * 1_000;
const fastScalpTrainingInterval = (): number => seconds('FAST_SCALP_TRAINING_INTERVAL_SECONDS', 21_600, 3_600);
const rlTrainingInterval = (): number => seconds('RL_TRAINING_INTERVAL_SECONDS', 21_600, 1_800);
const rlTrainingRetryInterval = Math.max(300, Number.parseInt(process.env.RL_TRAINING_RETRY_SECONDS ?? '900', 10) || 900) * 1_000;
const rlDemoInterval = Math.max(15, Number.parseInt(process.env.RL_DEMO_CYCLE_INTERVAL_SECONDS ?? '30', 10) || 30) * 1_000;
const newsLanguageTrainingInterval = (): number =>
  seconds('NEWS_LANGUAGE_TRAINING_INTERVAL_SECONDS', 3_600, 3_600);
const feedbackInterval = Math.max(60, Number.parseInt(process.env.MODEL_FEEDBACK_INTERVAL_SECONDS ?? '300', 10) || 300) * 1_000;
const learningCanaryAnalysisInterval = Math.max(
  300,
  Number.parseInt(
    process.env.UNIFIED_LEARNING_CANARY_ANALYSIS_INTERVAL_SECONDS ?? '900',
    10
  ) || 900
) * 1_000;
const momentumThesisExitShadowInterval = Math.max(
  60,
  Number.parseInt(
    process.env.MOMENTUM_THESIS_EXIT_SHADOW_INTERVAL_SECONDS ?? '300',
    10
  ) || 300
) * 1_000;
const exitPolicyTrainingInterval = Math.max(
  900,
  Number.parseInt(process.env.EXIT_POLICY_TRAINING_INTERVAL_SECONDS ?? '3600', 10) || 3_600
) * 1_000;
const foundationInterval = Math.max(900, Number.parseInt(process.env.FOUNDATION_MODEL_INTERVAL_SECONDS ?? '3600', 10) || 3600) * 1_000;
const foundationHistoricalEvaluationInterval = Math.max(
  21_600,
  Number.parseInt(
    process.env.FOUNDATION_HISTORICAL_EVAL_INTERVAL_SECONDS ?? '86400',
    10
  ) || 86_400
) * 1_000;
const specialistShadowInterval = Math.max(
  1_800,
  Number.parseInt(process.env.SPECIALIST_SHADOW_INTERVAL_SECONDS ?? '21600', 10) || 21_600
) * 1_000;
const unifiedTrainingAutoRun = (): boolean => enabled('UNIFIED_MARKET_TRAINING_AUTO_RUN', true);
const trainingAutoRun = (): boolean => unifiedTrainingAutoRun()
  || (legacyResearchTrainingEnabled() && enabled('MODEL_TRAINING_AUTO_RUN'));
const trainingRunOnStart = (): boolean => (unifiedTrainingAutoRun() && enabled('UNIFIED_MARKET_TRAINING_RUN_ON_START'))
  || (legacyResearchTrainingEnabled() && enabled('MODEL_TRAINING_RUN_ON_START'));
const foundationAutoRun = (process.env.FOUNDATION_MODEL_AUTO_RUN ?? 'false').toLowerCase() === 'true';
const foundationHistoricalEvaluationAutoRun = (): boolean =>
  enabled('FOUNDATION_HISTORICAL_EVAL_AUTO_RUN', true);
const specialistShadowAutoRun = (): boolean =>
  enabled('SPECIALIST_SHADOW_ENABLED', true)
  && enabled('SPECIALIST_SHADOW_AUTO_RUN', true);
const lowMemoryMode = (process.env.LOW_MEMORY_MODE ?? 'true').toLowerCase() === 'true';
// A larger host can run live collectors concurrently while still serializing
// expensive research preparation/fits. Keeping this separate from the legacy
// low-memory bootstrap flag avoids unbounded concurrent dataset construction.
const serializeHeavyResearch = heavyResearchSerializationEnabled();
const inferenceRunOnStart = (process.env.MODEL_INFERENCE_RUN_ON_START ?? 'true').toLowerCase() === 'true';
const fastScalpEnabled = (): boolean => enabled('FAST_SCALP_ENABLED', true);
const fastScalpTrainingAutoRun = (): boolean => enabled('FAST_SCALP_TRAINING_AUTO_RUN');
const fastScalpTrainingRunOnStart = (): boolean => fastScalpTrainingAutoRun() && enabled('FAST_SCALP_TRAINING_RUN_ON_START');
const rlTrainingAutoRun = (): boolean => enabled('RL_TRAINING_AUTO_RUN');
const rlTrainingRunOnStart = (): boolean => rlTrainingAutoRun() && enabled('RL_TRAINING_RUN_ON_START');
// Unified owns the only order path. The historical RL Demo trader can be
// re-enabled only when the operator explicitly unlocks legacy execution; in
// the normal Unified-only architecture RL is an advisory critic, not a second
// signal/order/close authority.
const rlDemoEnabled = (): boolean => !legacyExecutionLocked()
  && enabled('RL_DEMO_EXECUTION_ENABLED');
const newsLanguageTrainingAutoRun = (): boolean =>
  enabled('NEWS_LANGUAGE_TRAINING_AUTO_RUN', true);
const newsLanguageTrainingRunOnStart = (): boolean =>
  newsLanguageTrainingAutoRun()
  && enabled('NEWS_LANGUAGE_TRAINING_RUN_ON_START', true);
const exitPolicyTrainingAutoRun = (): boolean =>
  enabled('EXIT_POLICY_TRAINING_ENABLED', true)
  && enabled('EXIT_POLICY_TRAINING_AUTO_RUN', true);
const unifiedCandidateDemoExecutionEnabled = (): boolean =>
  enabled('UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED')
  && enabled('AUTO_TRADE_ENABLED')
  && !enabled('SIGNAL_ONLY_MODE', true)
  && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
  && !enabled('LIVE_TRADING_ENABLED');
const unifiedLearningCanaryExecutionEnabled = (): boolean =>
  enabled('UNIFIED_LEARNING_CANARY_ENABLED')
  && enabled('AUTO_TRADE_ENABLED')
  && !enabled('SIGNAL_ONLY_MODE', true)
  && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
  && !enabled('LIVE_TRADING_ENABLED');
const unifiedManagedDemoExecutionEnabled = (): boolean =>
  unifiedCandidateDemoExecutionEnabled()
  || unifiedLearningCanaryExecutionEnabled();
// During the redesign the unified coordinator is the only decision authority.
// Legacy lanes remain available for an explicit, read-only comparison run, but
// they must never start merely because a broad `*_AUTO_RUN` flag is true.
const legacyExecutionLocked = (): boolean => enabled('LEGACY_EXECUTION_LOCK', true);
const legacyResearchTrainingEnabled = (): boolean => !legacyExecutionLocked() || enabled('LEGACY_RESEARCH_TRAINING_ENABLED');
const legacyShadowInferenceEnabled = (): boolean => !legacyExecutionLocked() || enabled('LEGACY_SHADOW_INFERENCE_ENABLED');
const legacyFastScalpShadowEnabled = (): boolean => !legacyExecutionLocked() || enabled('FAST_SCALP_SHADOW_INFERENCE_ENABLED');
const legacyFastScalpTrainingEnabled = (): boolean => !legacyExecutionLocked() || enabled('FAST_SCALP_SHADOW_TRAINING_ENABLED');
// Research training is safe under the legacy execution lock and feeds the
// Unified shadow critic. It must not depend on enabling the old RL executor.
const rlResearchAutoRun = (): boolean => rlTrainingAutoRun();
const sequenceTrainingAutoRun = (): boolean =>
  (
    enabled('UNIFIED_NEURAL_CHALLENGER_ENABLED')
    && enabled('UNIFIED_NEURAL_CHALLENGER_AUTO_RUN')
  ) || (
    enabled('UNIFIED_TCN_CHALLENGER_ENABLED')
    && enabled('UNIFIED_TCN_CHALLENGER_AUTO_RUN')
  ) || (
    enabled('UNIFIED_PATCHTST_CHALLENGER_ENABLED')
    && enabled('UNIFIED_PATCHTST_CHALLENGER_AUTO_RUN')
  ) || (
    enabled('UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED')
    && enabled('UNIFIED_CAUSAL_SSM_CHALLENGER_AUTO_RUN')
  );
let newsScheduler: NodeJS.Timeout | undefined;
let calendarScheduler: NodeJS.Timeout | undefined;
let marketScheduler: NodeJS.Timeout | undefined;
let trainingScheduler: NodeJS.Timeout | undefined;
let inferenceScheduler: NodeJS.Timeout | undefined;
let unifiedInferenceScheduler: NodeJS.Timeout | undefined;
let feedbackScheduler: NodeJS.Timeout | undefined;
let exitPolicyTrainingScheduler: NodeJS.Timeout | undefined;
let foundationScheduler: NodeJS.Timeout | undefined;
let foundationHistoricalEvaluationScheduler: NodeJS.Timeout | undefined;
let specialistShadowScheduler: NodeJS.Timeout | undefined;
let fastScalpScheduler: NodeJS.Timeout | undefined;
let fastScalpExitScheduler: NodeJS.Timeout | undefined;
let fastScalpTrainingScheduler: NodeJS.Timeout | undefined;
let rlTrainingScheduler: NodeJS.Timeout | undefined;
let rlDemoScheduler: NodeJS.Timeout | undefined;
let newsLanguageTrainingScheduler: NodeJS.Timeout | undefined;
let runtimeSettingsScheduler: NodeJS.Timeout | undefined;
let controlActionScheduler: NodeJS.Timeout | undefined;
let sequenceTrainingScheduler: NodeJS.Timeout | undefined;
let fastOpportunityCensusScheduler: NodeJS.Timeout | undefined;
let marketGapRepairScheduler: NodeJS.Timeout | undefined;
let marketDeepBackfillScheduler: NodeJS.Timeout | undefined;
let learningCanaryAnalysisScheduler: NodeJS.Timeout | undefined;
let momentumThesisExitShadowScheduler: NodeJS.Timeout | undefined;
let closeWorkers: (() => Promise<void>) | undefined;
let marketSyncRunning = false;
let marketSyncPromise: Promise<void> | null = null;
let decisionMarketSyncPromise: Promise<void> | null = null;
let lastMarketSyncCompletedAt = 0;
let researchTrainingRunning = false;
let unifiedTrainingRunning = false;
let neuralTrainingRunning = false;
let neuralResearchLaneIndex = 0;
let sequenceInferenceRunning = false;
let nextNeuralShadowInferenceAt = 0;
let modelInferenceRunning = false;
let unifiedInferenceRunning = false;
let modelFeedbackRunning = false;
let exitPolicyTrainingRunning = false;
let foundationInferenceRunning = false;
let foundationHistoricalEvaluationRunning = false;
let specialistShadowRunning = false;
let fastScalpInferenceRunning = false;
let safeDemoResetRunning = false;
let rlDemoCycleRunning = false;
let fastScalpTrainingRunning = false;
let rlTrainingRunning = false;
let newsLanguageTrainingRunning = false;
let fastOpportunityCensusRunning = false;
let marketGapRepairRunning = false;
let marketDeepBackfillRunning = false;
let learningCanaryAnalysisRunning = false;
let momentumThesisExitShadowRunning = false;
let consecutiveNewsCollectorFailures = 0;
let lastSuccessfulNewsCollectionAt: string | null = null;
let nextTrainingAt = trainingRunOnStart()
  ? 0
  : Date.now() + trainingInterval();
let nextFastScalpTrainingAt = 0;
let nextRlTrainingAt = 0;
let appliedRuntimeRevision = -1;
// The exit watcher intentionally runs frequently so a live Demo position can
// be protected promptly.  When MT5 is disconnected, however, every probe can
// return the same IPC error; publishing that unchanged failure every two
// seconds only bloats the log and hammers the local API.  Keep the first
// failure and a bounded heartbeat of the same failure, while preserving the
// fail-closed error state and retry behaviour.
let lastFastScalpExitFailureAt = 0;
let lastFastScalpExitFailureDetail = '';
const fastScalpExitFailureReportIntervalMs = 60_000;

function reportHeavySchedulerEvent(event: SerialTaskSchedulerEvent): void {
  const snapshot = event.snapshot;
  const active = snapshot.active;
  console.info(JSON.stringify({
    service: 'workers',
    event: `heavy_research_${event.type}`,
    task: event.task,
    at: new Date(event.at).toISOString(),
    ...(event.error ? { error: event.error } : {}),
    queue: snapshot
  }));
  if (event.type === 'queued' || event.type === 'coalesced') return;
  const metrics = {
    heavyQueuePending: snapshot.totals.pending,
    heavyQueueOverdue: snapshot.totals.overdueQueue,
    heavyRuntimeOverdue: snapshot.totals.overdueRuntime,
    heavyQueueCoalesced: snapshot.totals.coalesced,
    activeTask: active?.name ?? 'none',
    activePriority: active?.priority ?? -1,
    activeEnqueuedAt: active?.enqueuedAt ?? 'none',
    activeStartedAt: active?.startedAt ?? 'none',
    activeLastHeartbeat: active?.lastHeartbeat ?? 'none',
    activeQueueAgeSeconds: Math.round((active?.queueAgeMs ?? 0) / 1_000),
    activeRuntimeSeconds: Math.round((active?.runtimeMs ?? 0) / 1_000),
    activeMaxRuntimeSeconds: Math.round((active?.maxRuntimeMs ?? 0) / 1_000),
    serialNoOverlap: true
  };
  if (event.type === 'failed') {
    updateAgent('orchestrator', {
      status: 'error',
      phase: `task_failed:${event.task}`,
      detail: event.error ?? 'SERIAL_HEAVY_TASK_FAILED',
      error: event.error ?? 'SERIAL_HEAVY_TASK_FAILED',
      metrics
    });
  } else if (event.type === 'runtime_overdue') {
    updateAgent('orchestrator', {
      status: 'running',
      phase: `task_overdue_alert:${event.task}`,
      detail: 'Heavy task exceeded its runtime alert threshold; no second heavy task will overlap it.',
      metrics
    });
  } else if (event.type === 'queue_overdue') {
    updateAgent('orchestrator', {
      status: active ? 'running' : 'waiting',
      phase: `queue_overdue_alert:${event.task}`,
      detail: 'A queued research task exceeded its queue-delay alert threshold.',
      metrics
    });
  } else if (event.type === 'started') {
    updateAgent('orchestrator', {
      status: 'running',
      phase: `task:${event.task}`,
      detail: `در حال اجرای سریالی ${event.task}`,
      metrics
    });
  } else if (event.type === 'completed' && snapshot.totals.pending === 0) {
    updateAgent('orchestrator', {
      status: 'healthy',
      phase: 'scheduled',
      detail: 'صف سریالی پژوهش سنگین آماده است',
      metrics: { ...metrics, activeTask: 'none', activePriority: -1 }
    });
  }
}

const heavyResearchScheduler = new SerialHeavyTaskScheduler({
  onEvent: reportHeavySchedulerEvent
});

async function scheduled(name: string, task: () => Promise<void>): Promise<void> {
  if (!serializeHeavyResearch || !isLowMemorySerializedTask(name)) {
    await task();
    return;
  }
  const submission = heavyResearchScheduler.submit(
    name,
    withoutSerialTaskContext(task)
  );
  // Preserve the old lifecycle contract: an immediately started call can be
  // awaited, while an automatic timer that was coalesced into the queue
  // returns promptly. The scheduler observes/logs eventual queued failures.
  if (submission.disposition === 'started') await submission.completion;
}

async function collect(): Promise<void> {
  updateAgent('news_collector', { status: 'running', phase: 'fetching', detail: 'در حال دریافت RSS/GDELT/تقویم' });
  try {
    console.info(JSON.stringify({ service: 'workers', event: 'news_collect_started', mode: inlineMode ? 'inline' : 'redis' }));
    const result = await collectNews();
    const errors = result.flatMap((item) => item.errors);
    const activeSources = result.filter((item) => !item.skipped);
    const skippedSources = result.length - activeSources.length;
    const successfulSources = activeSources.filter((item) => item.errors.length === 0).length;
    if (successfulSources > 0) {
      consecutiveNewsCollectorFailures = 0;
      lastSuccessfulNewsCollectionAt = new Date().toISOString();
      recordSuccessfulNewsFeedCollection(lastSuccessfulNewsCollectionAt);
    } else {
      consecutiveNewsCollectorFailures += 1;
    }
    const allSourcesFailed = activeSources.length === 0 || successfulSources === 0;
    updateAgent('news_collector', {
      status: allSourcesFailed ? 'error' : 'healthy',
      phase: allSourcesFailed ? 'failed' : errors.length > 0 ? 'degraded_source_warning' : 'scheduled',
      detail: allSourcesFailed
        ? 'همهٔ منابع خبری در این چرخه ناموفق بودند'
        : errors.length > 0
          ? `${successfulSources} منبع سالم بود؛ ${errors.length} هشدار منبع جداگانه ثبت شد`
          : 'جمع‌آوری خبر تکمیل شد',
      error: errors.length > 0 ? errors.slice(0, 4).join(',') : allSourcesFailed ? 'NO_ACTIVE_NEWS_SOURCES' : undefined,
      metrics: {
        sources: result.length,
        activeSources: activeSources.length,
        skippedSources,
        successfulSources,
        fetched: result.reduce((sum, item) => sum + item.fetched, 0),
        inserted: result.reduce((sum, item) => sum + item.inserted, 0),
        analyzed: result.reduce((sum, item) => sum + item.aiAnalyzed, 0),
        errors: errors.length,
        consecutiveFullFailures: consecutiveNewsCollectorFailures,
        lastSuccessfulAt: lastSuccessfulNewsCollectionAt ?? 'never'
      }
    });
    console.info(JSON.stringify({ service: 'workers', event: 'news_collect_completed', mode: inlineMode ? 'inline' : 'redis', result }));
  } catch (error) {
    updateAgent('news_collector', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'NEWS_COLLECT_ERROR' });
    console.error(JSON.stringify({ service: 'workers', event: 'news_collect_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  }
}

async function collectCalendar(): Promise<void> {
  updateAgent('economic_calendar', {
    status: 'running',
    phase: 'fetching_point_in_time_calendar',
    detail: 'در حال همگام‌سازی مستقل تقویم اقتصادی'
  });
  try {
    const result = await collectForexFactoryCalendar();
    const status = result.errors.length > 0 ? 'error' : 'healthy';
    updateAgent('economic_calendar', {
      status,
      phase: status === 'healthy' ? 'scheduled' : 'source_error',
      detail: status === 'healthy'
        ? 'تقویم اقتصادی همگام شد'
        : 'یکی از خطاهای تقویم اقتصادی ثبت شد',
      metrics: {
        fetched: result.fetched,
        inserted: result.inserted,
        duplicates: result.duplicates,
        errors: result.errors.length
      },
      error: result.errors.length ? result.errors.join(',') : undefined
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'economic_calendar_collect_completed',
      result
    }));
  } catch (error) {
    const detail = error instanceof Error
      ? error.message
      : 'ECONOMIC_CALENDAR_COLLECTION_ERROR';
    updateAgent('economic_calendar', {
      status: 'error',
      phase: 'failed',
      error: detail
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'economic_calendar_collect_failed',
      error: detail
    }));
  }
}

async function trainNewsLanguage(force: unknown = false): Promise<void> {
  const forceTraining = force === true;
  if (
    (!forceTraining && !newsLanguageTrainingAutoRun())
    || newsLanguageTrainingRunning
  ) return;
  newsLanguageTrainingRunning = true;
  updateAgent('news_language_training', {
    status: 'running',
    phase: 'minilm_independent_teacher_fit',
    progress: 5,
    detail: 'آموزش فهم ساختاری خبر با MiniLM چندزبانه و جداسازی زمانی آغاز شد'
  });
  try {
    console.info(JSON.stringify({
      service: 'workers',
      event: 'news_language_training_started',
      force: forceTraining
    }));
    const result = await runNewsLanguageTraining(forceTraining);
    const status = result.status === 'failed'
      ? 'error'
      : result.status === 'skipped'
        ? 'waiting'
        : 'healthy';
    updateAgent('news_language_training', {
      status,
      phase: result.status === 'trained'
        ? 'research_shadow_ready'
        : result.status === 'rejected'
          ? 'quality_gate_rejected'
          : result.status,
      progress: result.status === 'skipped' ? 0 : 100,
      runId: result.run_id,
      detail: result.detail,
      error: result.status === 'failed' ? result.detail : undefined,
      metrics: {
        samples: result.samples,
        trainSamples: result.train_samples,
        validationSamples: result.validation_samples,
        testSamples: result.test_samples,
        eventMacroF1: result.metrics.locked_test_trusted_teacher_raw_event_type_macro_f1
          ?? result.metrics.locked_test_weak_label_raw_event_type_macro_f1
          ?? 0,
        impactMacroF1: result.metrics.locked_test_trusted_teacher_raw_impact_level_macro_f1
          ?? result.metrics.locked_test_weak_label_raw_impact_level_macro_f1
          ?? 0,
        currencyMacroF1: result.metrics.locked_test_trusted_teacher_raw_currency_macro_f1
          ?? result.metrics.locked_test_weak_label_raw_currency_macro_f1
          ?? 0,
        trustedTeacherSamples: result.metrics.trusted_teacher_documents ?? 0,
        localSelfLabelsExcluded: result.metrics.local_language_self_labels_excluded ?? 0,
        multilingualEmbeddingDimensions: result.metrics.multilingual_embedding_dimensions ?? 0,
        researchOnly: true,
        executionAllowed: false
      }
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'news_language_training_completed',
      result
    }));
  } catch (error) {
    const detail = safeTrainingDetail(error);
    updateAgent('news_language_training', {
      status: 'error',
      phase: 'failed',
      progress: 100,
      error: detail
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'news_language_training_failed',
      error: detail
    }));
  } finally {
    newsLanguageTrainingRunning = false;
  }
}

async function syncMarket(): Promise<void> {
  // Market sync and unified inference share the same 60-second cadence. The
  // old boolean guard returned immediately when inference arrived while sync
  // was still running, so inference repeatedly consumed the previous M1 bar
  // and every otherwise-valid Demo order became SIGNAL_CANDLE_STALE. Expose
  // the in-flight promise so all callers await the same idempotent sync.
  if (marketSyncPromise) return marketSyncPromise;
  if (!isMarketResearchSyncDue({
    nowMs: Date.now(),
    lastCompletedAtMs: lastMarketSyncCompletedAt,
    openIntervalMs: marketInterval,
    closedIntervalMs: closedMarketInterval
  })) return;
  marketSyncPromise = (async () => {
    marketSyncRunning = true;
    updateAgent('market_sync', { status: 'running', phase: 'mt5_incremental_sync', detail: 'دریافت کندل و به‌روزرسانی tail feature' });
    try {
      console.info(JSON.stringify({ service: 'workers', event: 'market_research_sync_started' }));
      const result = await syncMarketResearch();
      updateAgent('market_sync', { status: 'healthy', phase: 'idle', detail: 'همگام‌سازی incremental تکمیل شد', metrics: { jobs: result.length, errors: result.reduce((sum, item) => sum + item.errors.length, 0), stored: result.reduce((sum, item) => sum + item.stored, 0) } });
      console.info(JSON.stringify({ service: 'workers', event: 'market_research_sync_completed', result }));
    } catch (error) {
      updateAgent('market_sync', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'MARKET_SYNC_ERROR' });
      console.error(JSON.stringify({ service: 'workers', event: 'market_research_sync_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
    } finally {
      marketSyncRunning = false;
      lastMarketSyncCompletedAt = Date.now();
    }
  })();
  try {
    await marketSyncPromise;
  } finally {
    marketSyncPromise = null;
  }
}

async function syncDecisionMarketState(): Promise<void> {
  if (decisionMarketSyncPromise) return decisionMarketSyncPromise;
  decisionMarketSyncPromise = (async () => {
    const result = await syncDecisionMarketCandles();
    const errors = result.flatMap((item) => item.errors);
    updateAgent('market_sync', {
      status: errors.length ? 'error' : 'healthy',
      phase: errors.length ? 'decision_m1_refresh_partial' : 'decision_m1_ready',
      detail: errors.length
        ? 'Decision-critical M1 refresh completed with errors; freshness gate remains fail-closed'
        : 'Decision-critical M1 candles and features are current',
      metrics: {
        decisionStreams: result.length,
        decisionErrors: errors.length,
        decisionFeatures: result.reduce((sum, item) => sum + item.features, 0)
      },
      ...(errors.length ? { error: errors.slice(0, 4).join(' | ') } : {})
    });
  })();
  try {
    await decisionMarketSyncPromise;
  } finally {
    decisionMarketSyncPromise = null;
  }
}

async function trainNeuralChallenger(force = false): Promise<void> {
  if (neuralTrainingRunning) return;
  neuralTrainingRunning = true;
  const lifecycle = createTrainingLifecycle('unified_training');
  updateAgent('unified_neural_challenger', {
    status: 'running',
    phase: 'tabm_multi_horizon_research',
    progress: 0,
    detail: 'Training TabM neural challenger against the same 5/15/30m point-in-time contract'
  });
  try {
    const trainingBudget: TrainingBudgetInput = {
      algorithm: 'tabm',
      epochs: configuredNumber('MODEL_TABM_EPOCHS', 24),
      datasetLimit: configuredNumber(
        'UNIFIED_NEURAL_CHALLENGER_DATASET_LIMIT',
        configuredNumber('UNIFIED_MARKET_DATASET_LIMIT', 30_000)
      ),
      ...sharedEvaluationBudget()
    };
    let startedNotification: Promise<boolean> | null = null;
    const neural = await runUnifiedNeuralChallengerTrainingSlice(force, (progress) => {
      if (startedNotification === null) {
        startedNotification = publishTrainingNotification(lifecycle, 'started', {
          lane: 'neural_tabm_challenger',
          architecture: 'neural_tabm_v1',
          stage: 'research_shadow',
          horizonsMinutes: [5, 15, 30],
          trainingBudget,
          executionAllowed: false
        });
      }
      updateAgent('unified_neural_challenger', {
        status: 'running',
        phase: `${progress.phase}_${progress.horizonMinutes}m`,
        progress: progress.progress,
        detail: progress.phase === 'training_head'
          ? `TabM در حال آموزش ${progress.trainingSymbol ?? 'unknown'}، head ${progress.horizonMinutes} دقیقه روی ${progress.samples ?? 0} نمونه است`
          : progress.phase === 'loading_dataset'
            ? `در حال ساخت دیتاست Point-in-Time نماد ${progress.trainingSymbol ?? 'unknown'} برای head ${progress.horizonMinutes} دقیقه`
            : `head ${progress.horizonMinutes} دقیقه نماد ${progress.trainingSymbol ?? 'unknown'} با وضعیت ${progress.status ?? 'unknown'} تمام شد`,
        runId: progress.version,
        metrics: {
          horizonMinutes: progress.horizonMinutes,
          trainingSymbol: progress.trainingSymbol ?? 'unknown',
          completedHeads: progress.completedHeads,
          totalHeads: progress.totalHeads,
          samples: progress.samples ?? 0,
          epochs: Number(trainingBudget.epochs ?? 0),
          targetFolds: Number(trainingBudget.walkForwardFolds ?? 0),
          targetSeeds: Number(trainingBudget.walkForwardSeeds ?? 0),
          targetEvaluationsPerHead: Number(trainingBudget.walkForwardFolds ?? 0)
            * Number(trainingBudget.walkForwardSeeds ?? 0),
          executionAllowed: false
        }
      });
    });
    if (startedNotification !== null) await startedNotification;
    const failedHeads = neural.horizons.filter((head) => head.status === 'failed').length;
    const trainedHeads = neural.horizons.filter((head) => head.status === 'trained').length;
    const rejectedHeads = neural.horizons.filter((head) => head.status === 'rejected').length;
    updateAgent('unified_neural_challenger', {
      status: failedHeads > 0 || neural.status === 'failed'
        ? 'error'
        : neural.status === 'skipped'
          ? 'waiting'
          : 'healthy',
      phase: neural.status === 'trained'
        ? 'research_shadow_ready'
        : neural.status === 'rejected'
          ? 'quality_gate_rejected'
          : neural.status,
      progress: 100,
      runId: neural.bundleId,
      detail: neural.detail,
      metrics: {
        heads: neural.horizons.length,
        trained: trainedHeads,
        rejected: rejectedHeads,
        failed: failedHeads,
        executionAllowed: false
      }
    });
    if (neural.status !== 'skipped') {
      await publishTrainingNotification(
        lifecycle,
        neural.status === 'failed' || failedHeads > 0
          ? 'failed'
          : neural.status === 'rejected'
            ? 'rejected'
            : 'completed',
        buildTrainingResultNotificationPayload({
          resultStatus: neural.status,
          bundleId: neural.bundleId,
          detail: neural.detail,
          horizons: neural.horizons,
          durationSeconds: trainingDurationSeconds(lifecycle.startedAt),
          trainingBudget,
          context: {
            lane: 'neural_tabm_challenger',
            architecture: neural.architecture,
            stage: neural.stage,
            samplesByHorizon: Object.fromEntries(
              neural.horizons.map((head) => [
                `${head.trainingSymbol ?? 'UNKNOWN'}:${head.horizonMinutes}m`,
                head.samples ?? 0
              ])
            )
          }
        })
      );
    }
    console.info(JSON.stringify({
      service: 'workers',
      event: 'unified_neural_challenger_training_completed',
      result: neural
    }));
  } catch (error) {
    const detail = safeTrainingDetail(
      error instanceof Error
        ? error
        : 'UNIFIED_NEURAL_CHALLENGER_TRAINING_ERROR'
    );
    updateAgent('unified_neural_challenger', {
      status: 'error',
      phase: 'failed',
      error: detail
    });
    await publishTrainingNotification(lifecycle, 'failed', {
      lane: 'neural_tabm_challenger',
      detail,
      executionAllowed: false
    });
  } finally {
    neuralTrainingRunning = false;
  }
}

async function trainSequenceChallenger(
  algorithm: SequenceChallengerAlgorithm,
  force = false
): Promise<void> {
  const algorithmConfig = algorithm === 'patchtst'
    ? {
        envPrefix: 'UNIFIED_PATCHTST',
        agentId: 'unified_patchtst_challenger',
        label: 'PatchTST',
        architecture: 'patchtst_lite_v1',
        lane: 'patchtst_sequence_challenger',
        epochKey: 'MODEL_PATCHTST_EPOCHS'
      }
    : algorithm === 'causal_ssm'
      ? {
          envPrefix: 'UNIFIED_CAUSAL_SSM',
          agentId: 'unified_causal_ssm_challenger',
          label: 'Causal SSM',
          architecture: 'causal_ssm_v1',
          lane: 'causal_ssm_sequence_challenger',
          epochKey: 'MODEL_SSM_EPOCHS'
        }
      : {
          envPrefix: 'UNIFIED_TCN',
          agentId: 'unified_sequence_challenger',
          label: 'TCN',
          architecture: 'causal_tcn_v1',
          lane: 'temporal_cnn_sequence_challenger',
          epochKey: 'MODEL_TCN_EPOCHS'
        };
  const {
    envPrefix,
    agentId,
    label,
    architecture,
    lane,
    epochKey
  } = algorithmConfig;
  const enabledByConfig = enabled(`${envPrefix}_CHALLENGER_ENABLED`);
  const autoRun = enabled(`${envPrefix}_CHALLENGER_AUTO_RUN`);
  if (!enabledByConfig || (!force && !autoRun)) {
    updateAgent(agentId, {
      status: 'disabled',
      phase: !enabledByConfig ? 'disabled_by_config' : 'auto_run_disabled',
      detail: !enabledByConfig
        ? `${label} challenger is disabled`
        : `${label} automatic training is disabled`,
      metrics: { executionAllowed: false }
    });
    return;
  }
  const lifecycle = createTrainingLifecycle('unified_training');
  const sequenceEvaluationBudget = sequenceTrainingBudget(algorithm);
  const trainingBudget: TrainingBudgetInput = {
    algorithm,
    epochs: configuredNumber(
      epochKey,
      20
    ),
    datasetLimit: configuredNumber(`${envPrefix}_DATASET_LIMIT`, 20_000),
    sequenceLength: 64,
    walkForwardFolds: sequenceEvaluationBudget.walkForwardFolds,
    walkForwardSeeds: configuredNumber('MODEL_WALK_FORWARD_MIN_SEEDS', 3)
  };
  updateAgent(agentId, {
    status: 'running',
    phase: 'loading_point_in_time_sequence_lane',
    progress: 0,
    detail: `Preparing exact 64-step causal M1 sequences for 5/15/30m ${label} heads`,
    metrics: { sequenceLength: 64, cadenceSeconds: 60, executionAllowed: false }
  });
  try {
    let startedNotification: Promise<boolean> | null = null;
    const sliced = await runUnifiedSequenceTrainingSlice(
      algorithm,
      force,
      (progress) => {
        if (progress.phase === 'training_head' && startedNotification === null) {
          startedNotification = publishTrainingNotification(lifecycle, 'started', {
            lane,
            algorithm,
            architecture,
            stage: 'candidate_shadow',
            sequenceLength: 64,
            cadenceSeconds: 60,
            horizonsMinutes: [progress.horizonMinutes],
            trainingBudget,
            executionAllowed: false
          });
        }
        updateAgent(agentId, {
          status: 'running',
          phase: `${progress.phase}_${progress.horizonMinutes}m`,
          progress: progress.progress,
          detail: progress.phase === 'training_head'
            ? progress.liveFit
              ? `Training ${label} ${progress.horizonMinutes}m · ${progress.liveFit.stage} · fold ${progress.liveFit.fold ?? '—'}/${progress.liveFit.totalFolds ?? '—'} · seed ${progress.liveFit.seedIndex ?? '—'}/${progress.liveFit.totalSeeds ?? '—'} · epoch ${progress.liveFit.epoch ?? '—'}/${progress.liveFit.totalEpochs ?? '—'}`
              : `Training ${label} ${progress.horizonMinutes}m head on ${progress.sequences ?? 0} exact sequences`
            : progress.phase === 'loading_dataset'
              ? `Loading point-in-time sequence lane for ${progress.horizonMinutes}m`
              : `${progress.phase}: ${progress.horizonMinutes}m`,
          runId: progress.version,
          metrics: {
            horizonMinutes: progress.horizonMinutes,
            completedHeads: progress.completedHeads,
            totalHeads: progress.totalHeads,
            rows: progress.rows ?? 0,
            sequences: progress.sequences ?? 0,
            epochs: Number(trainingBudget.epochs ?? 0),
            targetFolds: Number(trainingBudget.walkForwardFolds ?? 0),
            targetSeeds: Number(trainingBudget.walkForwardSeeds ?? 0),
            targetEvaluationsPerHead: Number(trainingBudget.walkForwardFolds ?? 0)
              * Number(trainingBudget.walkForwardSeeds ?? 0),
            fitStage: progress.liveFit?.stage ?? 'not_reported',
            fitPercent: progress.liveFit?.percent ?? 0,
            currentFold: progress.liveFit?.fold ?? 0,
            currentSeed: progress.liveFit?.seedIndex ?? 0,
            currentEpoch: progress.liveFit?.epoch ?? 0,
            fitEtaSeconds: progress.liveFit?.etaSeconds ?? 0,
            exactEpochProgressAvailable: Boolean(progress.liveFit),
            executionAllowed: false
          }
        });
      }
    );
    const sequence = sliced.result;
    if (startedNotification !== null) await startedNotification;
    const failed = sequence.horizons.filter(
      (head) => head.status === 'failed'
    ).length;
    const trained = sequence.horizons.filter(
      (head) => head.status === 'trained'
    ).length;
    const rejected = sequence.horizons.filter(
      (head) => head.status === 'rejected'
    ).length;
    const unchanged = sequence.detail === 'UNCHANGED_DATASET';
    const partial = sliced.attempt.continuationPending;
    updateAgent(agentId, {
      status: failed > 0 || sequence.status === 'failed'
        ? 'error'
        : sequence.status === 'skipped'
          ? 'waiting'
          : 'healthy',
      phase: unchanged
        ? 'dataset_unchanged'
        : partial && sliced.attempt.action === 'head_terminal'
          ? 'head_checkpointed_waiting_next_queue_turn'
          : partial
            ? sliced.attempt.action
        : sequence.status === 'trained'
          ? 'candidate_shadow_ready'
          : sequence.status,
      progress: Math.round(
        sliced.attempt.completedHeads / sliced.attempt.totalHeads * 100
      ),
      runId: sequence.bundleId,
      detail: sequence.detail,
      metrics: {
        heads: sliced.attempt.totalHeads,
        completedHeads: sliced.attempt.completedHeads,
        pendingHorizonMinutes: partial
          ? sliced.attempt.horizonMinutes ?? 'none'
          : 'none',
        attemptAsOf: sliced.attempt.asOf ?? 'none',
        trained,
        rejected,
        failed,
        unchanged,
        sequenceLength: 64,
        targetFolds: Number(trainingBudget.walkForwardFolds ?? 0),
        targetSeeds: Number(trainingBudget.walkForwardSeeds ?? 0),
        executionAllowed: false
      }
    });
    // An hourly unchanged-dataset check is telemetry, not a new training
    // event. Suppress duplicate Telegram messages and selection evidence.
    if (
      sliced.attempt.bundleComplete
      && !unchanged
      && sequence.status !== 'skipped'
    ) {
      await publishTrainingNotification(
        lifecycle,
        sequence.status === 'failed' || failed > 0
          ? 'failed'
          : sequence.status === 'rejected'
            ? 'rejected'
            : 'completed',
        buildTrainingResultNotificationPayload({
          resultStatus: sequence.status,
          bundleId: sequence.bundleId,
          detail: sequence.detail,
          horizons: sequence.horizons.map((head) => ({
            ...head,
            samples: head.sequences ?? head.rows
          })),
          durationSeconds: trainingDurationSeconds(lifecycle.startedAt),
          trainingBudget,
          context: {
            lane,
            algorithm,
            architecture: sequence.architecture,
            stage: sequence.stage,
            sequencesByHorizon: Object.fromEntries(
              sequence.horizons.map((head) => [
                `${head.horizonMinutes}m`,
                head.sequences ?? 0
              ])
            ),
            researchOnly: true
          }
        })
      );
    }
    console.info(JSON.stringify({
      service: 'workers',
      event: `${algorithm}_sequence_challenger_training_completed`,
      result: sequence
    }));
    if (sliced.attempt.scheduleContinuation) {
      const taskName = algorithm === 'patchtst'
        ? 'neural_patchtst_training'
        : algorithm === 'causal_ssm'
          ? 'neural_causal_ssm_training'
          : 'neural_tcn_training';
      setTimeout(
        () => void scheduled(
          taskName,
          () => trainSequenceChallenger(algorithm, false)
        ),
        0
      ).unref?.();
    }
  } catch (error) {
    const detail = safeTrainingDetail(
      error instanceof Error
        ? error
        : `${envPrefix}_CHALLENGER_TRAINING_ERROR`
    );
    updateAgent(agentId, {
      status: 'error',
      phase: 'failed',
      error: detail
    });
    await publishTrainingNotification(lifecycle, 'failed', {
      lane,
      algorithm,
      detail,
      researchOnly: true,
      executionAllowed: false
    });
  }
}

function neuralLaneTask(
  lane: NeuralResearchLaneId,
  force = false
): () => Promise<void> {
  if (lane === 'tabm') return () => trainNeuralChallenger(force);
  return () => trainSequenceChallenger(lane, force);
}

/**
 * Queue one neural family at a time. The common heavy-research coordinator
 * still guarantees no concurrent fits, while distinct task keys and strict
 * round-robin ordering let Unified, RL, language, exit, foundation and
 * specialist work run between long neural families.
 */
function scheduleNextNeuralResearchLane(force = false): void {
  const selected = nextNeuralResearchLane(neuralResearchLaneIndex);
  neuralResearchLaneIndex = selected.nextIndex;
  void scheduled(
    selected.lane.taskName,
    neuralLaneTask(selected.lane.id, force)
  );
}

async function trainResearch(force = false): Promise<void> {
  if ((!force && !trainingAutoRun()) || researchTrainingRunning || (!force && Date.now() < nextTrainingAt)) return;
  if (
    !force
    && enabled('UNIFIED_MARKET_TRAINING_SKIP_WHEN_MARKET_CLOSED', true)
    && isForexWeekendSessionClosed(Date.now())
  ) {
    nextTrainingAt = Date.now() + trainingInterval();
    updateAgent('unified_market_training', {
      status: 'waiting',
      phase: 'market_closed_no_new_training_data',
      progress: 0,
      detail: 'Forex session is closed; unchanged market data is not refit. The scheduler will retry after the configured interval.',
      metrics: { executionAllowed: false, nextAttemptAt: new Date(nextTrainingAt).toISOString() }
    });
    return;
  }
  researchTrainingRunning = true;
  const runLegacyTraining = legacyResearchTrainingEnabled();
  updateAgent('technical_inference', runLegacyTraining
    ? { status: 'running', phase: 'training_standard_models', detail: 'آموزش مدل استاندارد پژوهشی' }
    : { status: 'disabled', phase: 'legacy_lane_locked', detail: 'LEGACY_RESEARCH_TRAINING_DISABLED_UNIFIED_ONLY' });
  try {
    console.info(JSON.stringify({ service: 'workers', event: 'research_training_started' }));
    const result = runLegacyTraining
      ? await runResearchTraining(force)
      : [{ component: 'technical_model' as const, status: 'skipped' as const, detail: 'LEGACY_RESEARCH_TRAINING_DISABLED_UNIFIED_ONLY' }];
    let unifiedFailed = false;
    let unifiedDatasetDeferred = false;
    let impulseFailed = false;
    // The unified bundle is a separate, shared-state shadow lane. It is not a
    // fallback for the legacy M15/Fast models and cannot authorize orders.
    if (!unifiedTrainingRunning) {
      unifiedTrainingRunning = true;
      const lifecycle = createTrainingLifecycle('unified_training');
      const trainingBudget: TrainingBudgetInput = {
        algorithm: process.env.UNIFIED_MARKET_TRAINING_ALGORITHM ?? 'lightgbm',
        datasetLimit: configuredNumber('UNIFIED_MARKET_DATASET_LIMIT', 30_000),
        ...sharedEvaluationBudget()
      };
      updateAgent('unified_market_training', {
        status: 'running',
        phase: 'shared_state_multi_horizon',
        progress: 0,
        detail: 'Training coordinated 5/15/30 minute heads on shared M1/M5/M15/H1 state',
        metrics: {
          targetFolds: Number(trainingBudget.walkForwardFolds ?? 0),
          targetSeeds: Number(trainingBudget.walkForwardSeeds ?? 0),
          targetEvaluationsPerHead: Number(trainingBudget.walkForwardFolds ?? 0)
            * Number(trainingBudget.walkForwardSeeds ?? 0),
          datasetLimit: Number(trainingBudget.datasetLimit ?? 0),
          executionAllowed: false
        }
      });
      try {
        let trainingStartedNotified = false;
        const unified = await runUnifiedMarketTraining(force, async () => {
          trainingStartedNotified = true;
          await publishTrainingNotification(lifecycle, 'started', {
            mode: 'shadow_only',
            horizonsMinutes: [5, 15, 30],
            stateTimeframes: ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'],
            trainingBudget
          });
        });
        const failedHeads = unified.horizons.filter((head) => head.status === 'failed').length;
        const trainedHeads = unified.horizons.filter((head) => head.status === 'trained').length;
        const rejectedHeads = unified.horizons.filter((head) => head.status === 'rejected').length;
        const unchanged = unified.detail === 'UNCHANGED_DATASET_AND_TRAINING_CONFIG';
        unifiedDatasetDeferred = unified.detail === 'BUNDLE_TRAINING_DEFERRED'
          || unified.horizons.some((head) =>
            head.detail?.startsWith('UNIFIED_DATASET_BUILD_DEFERRED:')
          );
        unifiedFailed = unified.status === 'failed' || failedHeads > 0;
        const failedHeadDetails = unified.horizons
          .filter((head) => head.status === 'failed')
          .map((head) => ({
            trainingSymbol: head.trainingSymbol,
            horizonMinutes: head.horizonMinutes,
            samples: head.samples ?? 0,
            detail: head.detail ?? 'UNIFIED_TRAINING_HEAD_FAILED'
          }))
          .slice(0, 15);
        updateAgent('unified_market_training', { status: failedHeads > 0 || unified.status === 'failed' ? 'error' : unified.status === 'skipped' ? 'waiting' : 'healthy', phase: unchanged ? 'dataset_and_config_unchanged' : unified.status === 'trained' ? 'bundle_shadow_ready' : unified.status === 'rejected' ? 'bundle_not_promoted' : unified.status, progress: 100, runId: unified.bundleId, detail: unified.detail, metrics: { heads: unified.horizons.length, trained: trainedHeads, rejected: rejectedHeads, failed: failedHeads, failedHeadDetails: JSON.stringify(failedHeadDetails), unchanged } });
        if (unified.status !== 'skipped' || trainingStartedNotified || unchanged) {
          await publishTrainingNotification(
            lifecycle,
            unified.status === 'failed' || failedHeads > 0 ? 'failed' : unified.status === 'rejected' ? 'rejected' : 'completed',
            buildTrainingResultNotificationPayload({
              resultStatus: unified.status,
              bundleId: unified.bundleId,
              detail: unified.detail,
              horizons: unified.horizons,
              durationSeconds: trainingDurationSeconds(lifecycle.startedAt),
              trainingBudget,
              context: {
                lane: 'unified_market',
                algorithm: process.env.UNIFIED_MARKET_TRAINING_ALGORITHM
                  ?? 'lightgbm',
                stage: 'research_shadow',
                unchanged,
                attemptFingerprint: unified.attemptFingerprint ?? null,
                configFingerprint: unified.configFingerprint ?? null,
                samplesByHorizon: Object.fromEntries(
                  unified.horizons.map((head) => [
                    `${head.trainingSymbol}:${head.horizonMinutes}m`,
                    head.samples ?? 0
                  ])
                )
              }
            })
          );
        }
        console.info(JSON.stringify({ service: 'workers', event: 'unified_market_training_completed', result: unified }));
      } catch (error) {
        unifiedFailed = true;
        unifiedDatasetDeferred = isUnifiedDatasetTransportFailure(error);
        const detail = safeTrainingDetail(error instanceof Error ? error : 'UNIFIED_MARKET_TRAINING_ERROR');
        updateAgent('unified_market_training', { status: 'error', phase: 'failed', error: detail });
        await publishTrainingNotification(lifecycle, 'failed', { detail, executionAllowed: false });
      } finally { unifiedTrainingRunning = false; }
    }
    if (enabled('IMPULSE_PRECURSOR_TRAINING_ENABLED', true) && !unifiedDatasetDeferred) {
      const impulseLifecycle = createTrainingLifecycle('impulse_precursor_training');
      updateAgent('impulse_precursor_learning', {
        status: 'running',
        phase: 'learning_opportunity_stage_a',
        progress: 5,
        detail: 'Learning repeatable precursors of cost-aware 1R/1.5R/2R impulses across five future M1 bars; overlapping and one-off evidence is down-weighted'
      });
      await publishTrainingNotification(impulseLifecycle, 'started', {
        lane: 'opportunity_stage_a_shadow',
        target: 'binary_cost_aware_1R_1p5R_2R_impulse_full_5m',
        directionAuthority: false,
        researchOnly: true,
        executionAllowed: false
      });
      const impulse = await runImpulsePrecursorTraining();
      impulseFailed = impulse.status === 'failed';
      updateAgent('impulse_precursor_learning', {
        status: impulse.status === 'failed'
          ? 'error'
          : impulse.status === 'rejected'
            ? 'blocked'
            : impulse.status === 'skipped'
              ? 'waiting'
              : 'healthy',
        phase: impulse.status === 'trained'
          ? 'research_sidecar_ready'
          : impulse.status === 'rejected'
            ? 'oos_quality_gate_rejected'
            : impulse.status,
        progress: impulse.status === 'skipped' ? 0 : 100,
        runId: impulse.version,
        detail: impulse.detail,
        error: impulse.status === 'failed' ? impulse.detail : undefined,
        metrics: {
          samples: impulse.samples,
          positives: impulse.positives,
          positiveRate: impulse.positiveRate,
          quietSamples: impulse.tierCounts.quiet,
          mediumImpulseSamples: impulse.tierCounts.medium,
          strongImpulseSamples: impulse.tierCounts.strong,
          exceptionalImpulseSamples: impulse.tierCounts.exceptional,
          immediateFastProfitSamples:
            impulse.speedCounts.immediateOneToTwoBars,
          threeBarFastProfitSamples: impulse.speedCounts.fastThreeBars,
          lateFastProfitSamples: impulse.speedCounts.lateFourToFiveBars,
          noFastProfitSamples: impulse.speedCounts.noFastProfit,
          xauSixDollarEligible: impulse.xauSixDollar.eligible,
          xauSixDollarPositives: impulse.xauSixDollar.positives,
          xauSixDollarPositiveRate: impulse.xauSixDollar.positiveRate,
          effectiveWeightedSamples:
            impulse.weightDiagnostics?.effectiveSamples ?? 0,
          stableFeatureCount:
            impulse.featureStability?.topFeatures.length ?? 0,
          testRocAuc: impulse.metrics?.test_roc_auc ?? 0,
          testAveragePrecision: impulse.metrics?.test_average_precision ?? 0,
          validationRocAuc:
            impulse.probabilityQuality?.validationOos.rocAuc ?? 0,
          validationAveragePrecisionLift:
            impulse.probabilityQuality?.validationOos.averagePrecisionLift ?? 0,
          validationBrier:
            impulse.probabilityQuality?.validationOos.brierScore ?? 0,
          validationCalibrationError:
            impulse.probabilityQuality?.validationOos.expectedCalibrationError ?? 0,
          testAveragePrecisionLift:
            impulse.probabilityQuality?.lockedHoldout.averagePrecisionLift ?? 0,
          testBrier:
            impulse.probabilityQuality?.lockedHoldout.brierScore ?? 0,
          testCalibrationError:
            impulse.probabilityQuality?.lockedHoldout.expectedCalibrationError ?? 0,
          directionAuthority: false,
          executionAllowed: false
        }
      });
      if (impulse.status !== 'skipped') {
        await publishTrainingNotification(
          impulseLifecycle,
          impulse.status === 'failed'
            ? 'failed'
            : impulse.status === 'rejected'
              ? 'rejected'
              : 'completed',
          {
            lane: 'opportunity_stage_a_shadow',
            resultStatus: impulse.status,
            detail: impulse.detail,
            samples: impulse.samples,
            positives: impulse.positives,
            positiveRate: impulse.positiveRate,
            tierCounts: impulse.tierCounts,
            speedCounts: impulse.speedCounts,
            xauSixDollar: impulse.xauSixDollar,
            weightDiagnostics: impulse.weightDiagnostics ?? null,
            featureStability: impulse.featureStability ?? null,
            metrics: impulse.metrics ?? {},
            probabilityQuality: impulse.probabilityQuality ?? null,
            qualityGateReasons: impulse.qualityGateReasons ?? [],
            durationSeconds: trainingDurationSeconds(impulseLifecycle.startedAt),
            directionAuthority: false,
            researchOnly: true,
            executionAllowed: false
          }
        );
      }
      console.info(JSON.stringify({
        service: 'workers',
        event: 'impulse_precursor_training_completed',
        result: impulse
      }));
    } else if (enabled('IMPULSE_PRECURSOR_TRAINING_ENABLED', true)) {
      updateAgent('impulse_precursor_learning', {
        status: 'waiting',
        phase: 'dataset_build_deferred',
        progress: 0,
        detail: 'Stage-A was deferred because the shared Unified dataset build timed out; no duplicate API build was launched.',
        metrics: { executionAllowed: false, sharedDatasetDeferred: true }
      });
      console.warn(JSON.stringify({
        service: 'workers',
        event: 'impulse_precursor_training_deferred',
        reason: 'UNIFIED_DATASET_BUILD_DEFERRED'
      }));
    }
    // Queue the neural lane so LOW_MEMORY_MODE truly serializes every heavy
    // trainer. Do not await it here: the current research task must release the
    // coordinator first. A manual standard/unified action must also not bypass
    // the challengers' independent interval and dataset checkpoints.
    scheduleNextNeuralResearchLane(false);
    const failed = unifiedFailed
      || impulseFailed
      || result.some((item) => item.status === 'failed');
    nextTrainingAt = Date.now() + (failed ? trainingRetryInterval : trainingInterval());
    console.info(JSON.stringify({ service: 'workers', event: 'research_training_completed', nextAttemptAt: new Date(nextTrainingAt).toISOString(), result }));
     const trainedModel = result.find((item) => item.component === 'technical_model' && item.status === 'trained');
    updateAgent('technical_inference', { status: 'healthy', phase: 'idle', detail: 'آموزش استاندارد تکمیل شد', metrics: { components: result.length, trained: trainedModel ? 1 : 0 } });
     if (!runLegacyTraining) updateAgent('technical_inference', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'LEGACY_RESEARCH_TRAINING_DISABLED_UNIFIED_ONLY', metrics: { unifiedOnly: true } });
     if (runLegacyTraining) await inferModel(trainedModel?.version);
  } catch (error) {
    updateAgent('technical_inference', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'RESEARCH_TRAINING_ERROR' });
    nextTrainingAt = Date.now() + trainingRetryInterval;
    console.error(JSON.stringify({ service: 'workers', event: 'research_training_failed', nextAttemptAt: new Date(nextTrainingAt).toISOString(), error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  } finally {
    researchTrainingRunning = false;
  }
}

async function inferModel(modelVersion?: string): Promise<void> {
  if (!legacyShadowInferenceEnabled()) {
    updateAgent('technical_inference', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'LEGACY_STANDARD_INFERENCE_DISABLED_UNIFIED_ONLY' });
    return;
  }
  if (modelInferenceRunning) return;
  modelInferenceRunning = true;
  updateAgent('technical_inference', { status: 'running', phase: 'predicting', detail: 'در حال inference مدل تکنیکال' });
  try {
    console.info(JSON.stringify({ service: 'workers', event: 'model_inference_started', modelVersion: modelVersion ?? 'latest_shadow' }));
    const result = await runModelInference(modelVersion);
    updateAgent('technical_inference', { status: 'healthy', phase: 'idle', detail: 'inference استاندارد تکمیل شد', metrics: { symbols: result.length, predictions: result.filter((item) => item.status === 'predicted').length } });
    console.info(JSON.stringify({ service: 'workers', event: 'model_inference_completed', result }));
  } catch (error) {
    updateAgent('technical_inference', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'MODEL_INFERENCE_ERROR' });
    console.error(JSON.stringify({ service: 'workers', event: 'model_inference_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  } finally {
    modelInferenceRunning = false;
  }
}

async function inferUnifiedMarket(): Promise<void> {
  if (safeDemoResetRunning || unifiedInferenceRunning) return;
  unifiedInferenceRunning = true;
  updateAgent('unified_market_inference', { status: 'running', phase: 'coordinating_horizon_heads', detail: 'Evaluating shared M1/M5/M15/H1 state for approved shadow, candidate research, or direct MT5 Demo exploration' });
  try {
    // Await only the bounded M1 decision lane. Tick catch-up and reaction
    // labelers continue through the independent archival market sync and can
    // no longer make an otherwise-valid Demo decision consume a stale bar.
    if (unifiedManagedDemoExecutionEnabled()) {
      await syncDecisionMarketState();
    }
    // Record research opinions before the single Coordinator evaluates the
    // same closed-candle timestamp. Opinions produced afterwards can never be
    // joined safely to a newer state and therefore must not influence it.
    try {
      const specialist = await runSpecialistCurrentInference();
      const specialistDeferred = specialistCurrentInferenceWasDeferred(specialist);
      updateAgent('specialist_current_inference', {
        status: specialist.summary.failed > 0
          ? 'error'
          : specialist.summary.predicted > 0
            ? 'healthy'
            : 'waiting',
        phase: specialist.summary.predictionsRecorded > 0
          ? 'exact_current_opinions_recorded'
          : specialist.summary.predictionsUnchanged > 0
            ? 'exact_current_opinions_unchanged'
            : specialistDeferred
              ? 'deferred_resource_budget'
              : 'waiting_for_gated_artifact_or_exact_contract',
        detail: specialist.summary.predictionsRecorded > 0
          ? 'Checksum-protected Diffusion/GNN/Vision artifacts produced exact-current M1 research opinions; they have no execution authority.'
          : specialist.summary.predictionsUnchanged > 0
            ? 'The exact-current specialist opinions were already present and remained immutable; duplicate retries were not counted as new evidence.'
          : specialistDeferred
            ? 'The optional specialist subprocess exceeded its bounded CPU budget and was deferred; Unified baseline execution continued with specialist weight fixed at zero.'
          : 'Specialist inference remains fail-closed until a locked-OOS-gated artifact and exact current decision contract are both available.',
        symbols: specialist.outputs.flatMap((output) =>
          typeof output.symbol === 'string' ? [output.symbol] : []
        ),
        metrics: {
          artifacts: specialist.summary.artifacts,
          predicted: specialist.summary.predicted,
          blocked: specialist.summary.blocked,
          failed: specialist.summary.failed,
          predictionsRecorded: specialist.summary.predictionsRecorded,
          predictionsUnchanged: specialist.summary.predictionsUnchanged,
          deferred: specialistDeferred,
          reasons: specialist.summary.reasons.join(' | '),
          sourceSnapshotGeneratedAt: specialist.sourceSnapshotGeneratedAt ?? '',
          stableModelVersions: specialist.outputs.flatMap((output) =>
            typeof output.modelVersion === 'string' ? [output.modelVersion] : []
          ).join(','),
          executionAllowed: false
        }
      });
    } catch (error) {
      updateAgent('specialist_current_inference', {
        status: 'error',
        phase: 'failed_closed',
        detail: 'Current specialist opinions were skipped; Unified baseline inference continues without specialist weight.',
        error: error instanceof Error
          ? error.message
          : 'SPECIALIST_CURRENT_INFERENCE_FAILED',
        metrics: { executionAllowed: false }
      });
    }
    try {
      const offlineCql = await runOfflineCqlCurrentInference();
      const active = offlineCql.summary.predicted
        + offlineCql.summary.unchanged;
      const rejectedShadow = offlineCql.outputs.filter((output) =>
        output.policyStatus === 'rejected'
        && (output.status === 'predicted' || output.status === 'unchanged')
      ).length;
      updateAgent('offline_cql_current_inference', {
        status: offlineCql.summary.failed > 0
          ? 'error'
          : active > 0
            ? 'healthy'
            : 'waiting',
        phase: offlineCql.summary.predicted > 0
          ? 'exact_current_prequential_opinion_recorded'
          : offlineCql.summary.unchanged > 0
            ? 'exact_current_prediction_already_recorded'
            : offlineCql.summary.validPolicies > 0
              ? 'waiting_for_exact_current_unified_clock'
              : 'waiting_for_valid_policy_artifact',
        detail: active > 0
          ? 'Offline CQL produced an exact-current 5m Shadow opinion on the shared Unified state; direct authority remains zero and the Router requires mature positive evidence.'
          : 'Offline CQL remains fail-closed until a checksum-valid policy and the exact current Unified state/fill/cost contract are simultaneously available.',
        symbols: offlineCql.outputs
          .filter((output) => output.symbol !== '*')
          .map((output) => output.symbol),
        metrics: {
          artifactFilesScanned: offlineCql.summary.artifactFilesScanned,
          validPolicies: offlineCql.summary.validPolicies,
          invalidArtifacts: offlineCql.summary.invalidArtifacts,
          rejectedPoliciesDisabled:
            offlineCql.summary.rejectedPoliciesDisabled,
          predicted: offlineCql.summary.predicted,
          unchanged: offlineCql.summary.unchanged,
          blocked: offlineCql.summary.blocked,
          failed: offlineCql.summary.failed,
          predictionsRecorded: offlineCql.summary.predictionsRecorded,
          rejectedPolicyShadowOpinions: rejectedShadow,
          maximumSharedExpertAndRlWeight:
            offlineCql.maximumSharedExpertAndRlWeight,
          currentDirectAuthorityWeight: 0,
          executionAllowed: false,
          reasons: offlineCql.summary.reasons.join(' | ')
        }
      });
    } catch (error) {
      updateAgent('offline_cql_current_inference', {
        status: 'error',
        phase: 'failed_closed',
        detail: 'Offline CQL current opinion was skipped; Unified baseline inference continues without CQL weight.',
        error: error instanceof Error
          ? error.message
          : 'OFFLINE_CQL_CURRENT_INFERENCE_FAILED',
        metrics: {
          currentDirectAuthorityWeight: 0,
          executionAllowed: false
        }
      });
    }
    await inferSequenceChallenger();
    const result = await runUnifiedMarketInference();
    const { failed, ready, candidateShadow, candidatePaper, candidateDemo, learningCanary, marketSessionClosed } = summarizeUnifiedInferenceRuntime(result);
    const rlObserved = result.filter((item) => item.rlPolicyEvidence).length;
    const rlCompatible = result.filter((item) => item.rlPolicyEvidence?.contractMatched === true).length;
    const rlQualityPassed = result.filter((item) => item.rlPolicyEvidence?.qualityGatePassed === true).length;
    const rlWeighted = result.filter((item) => (item.rlPolicyEvidence?.effectiveWeight ?? 0) > 0).length;
    const rlBootstrap = result.filter((item) =>
      item.rlPolicyEvidence?.influenceStage === 'bootstrap_blend'
    ).length;
    const rlProgressive = result.filter((item) =>
      item.rlPolicyEvidence?.influenceStage === 'progressive_blend'
    ).length;
    const rlMatureFeedbackSamples = result.reduce(
      (total, item) => total + (item.rlPolicyEvidence?.shadowFeedback.samples ?? 0),
      0
    );
    const rlMaximumWeight = result.reduce(
      (maximum, item) => Math.max(maximum, item.rlPolicyEvidence?.effectiveWeight ?? 0),
      0
    );
    const expertBlendObserved = result.filter((item) => item.expertBlend).length;
    const expertBlendApplied = result.filter((item) => item.expertBlend?.applied === true).length;
    const expertBlendMaximumWeight = result.reduce(
      (maximum, item) => Math.max(
        maximum,
        typeof item.expertBlend?.effectiveExternalWeight === 'number'
          ? item.expertBlend.effectiveExternalWeight
          : 0
      ),
      0
    );
    const predictionFeedbackFailures = result.reduce(
      (total, item) => total + item.heads.filter((head) =>
        head.feedbackRecorded === false
      ).length,
      0
    );
    const candidateWaitingForMarket = (candidateShadow > 0 || candidatePaper > 0 || candidateDemo > 0 || learningCanary > 0)
      && marketSessionClosed === result.length
      && result.length > 0;
    const phase = candidateWaitingForMarket
      ? learningCanary > 0
        ? 'learning_canary_market_closed'
        : candidateDemo > 0
        ? 'candidate_demo_market_closed'
        : candidatePaper > 0
          ? 'candidate_paper_market_closed'
          : 'candidate_shadow_market_closed'
      : learningCanary > 0
        ? 'learning_canary_demo_exploration'
        : candidateDemo > 0
        ? 'candidate_demo_direct'
        : candidatePaper > 0
        ? 'candidate_paper_exploration'
      : candidateShadow > 0
        ? 'candidate_shadow'
        : ready
          ? 'shadow_decision_ready'
          : 'waiting_for_approved_bundle';
    const detail = candidateWaitingForMarket
      ? `Coherent ${learningCanary > 0 ? 'learning-canary' : candidateDemo > 0 ? 'candidate-demo' : candidatePaper > 0 ? 'candidate-paper' : 'candidate-shadow'} bundle is ready; the forex session is closed`
      : learningCanary > 0
        ? 'Rejected exact-symbol bundle is collecting isolated broker-verified Demo experience at minimum lot; promotion and approved-performance influence remain disabled'
      : candidateDemo > 0
        ? 'Rejected/trained coherent bundle is exploring through guarded orders on the verified MT5 Demo account; every Live path remains blocked'
      : candidatePaper > 0
        ? 'Rejected/trained coherent bundle is generating isolated paper trades for measured exploration; Risk Guard and every MT5 order path remain blocked'
      : candidateShadow > 0
        ? 'Rejected/trained coherent bundle is recording research predictions and feedback only; every execution side effect is blocked'
      : ready
        ? 'Coordinated approved shadow decisions updated; MT5 execution remains disabled'
        : 'Waiting for a coherent approved or candidate-shadow 5/15/30 minute bundle';
    updateAgent('unified_rl_critic', {
      status: failed ? 'error' : rlCompatible > 0 ? 'healthy' : 'waiting',
      phase: rlProgressive > 0
        ? 'demo_progressive_feedback_blend'
        : rlBootstrap > 0
          ? 'demo_bootstrap_feedback_blend'
        : rlObserved > 0
          ? 'shadow_or_contract_wait'
          : 'waiting_for_unified_state',
      detail: rlWeighted > 0
        ? 'Shared RL meta-policy earned a bounded Demo-only weight from mature closed-trade feedback inside the single Unified coordinator'
        : 'Every RL opinion is journaled in shadow; weight stays zero until exact-policy mature feedback passes reward, advantage, and drawdown gates',
      symbols: result.map((item) => item.symbol),
      metrics: {
        observed: rlObserved,
        compatible: rlCompatible,
        qualityPassed: rlQualityPassed,
        weighted: rlWeighted,
        bootstrap: rlBootstrap,
        progressive: rlProgressive,
        matureFeedbackSamples: rlMatureFeedbackSamples,
        maximumEffectiveWeight: rlMaximumWeight,
        executionAuthority: false
      }
    });
    updateAgent('unified_market_inference', {
      status: failed ? 'error' : ready ? 'healthy' : 'waiting',
      phase,
      detail,
      symbols: result.map((item) => item.symbol),
      metrics: {
        symbols: result.length,
        ready,
        candidateShadow,
        candidatePaper,
        candidateDemo,
        learningCanary,
        executionEligible: result.filter((item) => item.executionEligible).length,
        abstained: result.filter((item) => item.decision === 'abstain' || item.shadowDecision === 'abstain').length,
        directional: result.filter((item) => item.decision === 'buy'
          || item.decision === 'sell'
          || item.shadowDecision === 'buy'
          || item.shadowDecision === 'sell').length,
        paperOpened: result.filter((item) => item.paper === 'opened').length,
        paperBlocked: result.filter((item) => item.paper?.startsWith('blocked:')).length,
        newsBlocked: result.filter((item) => item.reasons.some((reason) => reason.startsWith('NEWS_'))).length,
        calendarBlocked: result.filter((item) => item.reasons.some((reason) => reason.startsWith('CALENDAR_'))).length,
        marketSessionClosed,
        rlCriticObserved: rlObserved,
        rlCriticCompatible: rlCompatible,
        rlCriticWeighted: rlWeighted,
        rlCriticMaximumWeight: rlMaximumWeight,
        expertBlendObserved,
        expertBlendApplied,
        expertBlendMaximumWeight,
        predictionFeedbackFailures,
        failed
      }
    });
    if (result.length) console.info(JSON.stringify({
      service: 'workers',
      event: 'unified_market_inference_completed',
      mode: learningCanary > 0 ? 'learning_canary' : candidateDemo > 0 ? 'candidate_demo' : candidatePaper > 0 ? 'candidate_paper' : 'shadow_only',
      result
    }));
  } catch (error) {
    updateAgent('unified_market_inference', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'UNIFIED_MARKET_INFERENCE_ERROR' });
    updateAgent('unified_rl_critic', { status: 'error', phase: 'unified_cycle_failed', error: error instanceof Error ? error.message : 'UNIFIED_MARKET_INFERENCE_ERROR', metrics: { executionAuthority: false } });
  } finally {
    unifiedInferenceRunning = false;
  }
}

async function inferSequenceChallenger(): Promise<void> {
  if (sequenceInferenceRunning || Date.now() < nextNeuralShadowInferenceAt) return;
  sequenceInferenceRunning = true;
  nextNeuralShadowInferenceAt = Date.now() + neuralShadowInferenceInterval;
  try {
    await inferTabmChallenger();
    await inferSequenceAlgorithm({
      algorithm: 'temporal_cnn',
      label: 'TCN',
      agentId: 'unified_sequence_inference',
      enableKey: 'UNIFIED_TCN_CHALLENGER_INFERENCE_ENABLED',
      runner: runUnifiedSequenceChallengerInference
    });
    await inferSequenceAlgorithm({
      algorithm: 'patchtst',
      label: 'PatchTST',
      agentId: 'unified_patchtst_inference',
      enableKey: 'UNIFIED_PATCHTST_CHALLENGER_INFERENCE_ENABLED',
      runner: runUnifiedPatchTstChallengerInference
    });
    await inferSequenceAlgorithm({
      algorithm: 'causal_ssm',
      label: 'Causal SSM',
      agentId: 'unified_causal_ssm_inference',
      enableKey: 'UNIFIED_CAUSAL_SSM_CHALLENGER_INFERENCE_ENABLED',
      runner: runUnifiedCausalSsmChallengerInference
    });
  } finally {
    sequenceInferenceRunning = false;
  }
}

async function inferTabmChallenger(): Promise<void> {
  const agentId = 'unified_neural_inference';
  if (!enabled('UNIFIED_NEURAL_CHALLENGER_INFERENCE_ENABLED')) {
    updateAgent(agentId, {
      status: 'disabled',
      phase: 'disabled_by_config',
      detail: 'TabM research inference is disabled',
      metrics: { effectiveDecisionWeight: 0, executionAllowed: false }
    });
    return;
  }
  updateAgent(agentId, {
    status: 'running',
    phase: 'validating_latest_point_in_time_state',
    detail: 'Running TabM candidate-shadow inference; every execution side effect is blocked',
    metrics: { effectiveDecisionWeight: 0, executionAllowed: false }
  });
  try {
    const result: UnifiedNeuralInferenceResult[] =
      await runUnifiedNeuralChallengerInference();
    const predicted = result.filter((item) => item.status === 'predicted').length;
    const failed = result.filter((item) => item.status === 'failed').length;
    const waiting = result.filter((item) => item.status === 'waiting').length;
    updateAgent(agentId, {
      status: failed > 0 ? 'error' : predicted > 0 ? 'healthy' : 'waiting',
      phase: failed > 0
        ? 'failed'
        : predicted > 0
          ? 'candidate_shadow_predictions_recorded'
          : 'waiting_for_state_or_complete_bundle',
      detail: predicted > 0
        ? 'TabM opinions were recorded for exact first-passage feedback; no execution path was called'
        : result[0]?.detail ?? 'TabM candidate bundle is not ready',
      symbols: result.map((item) => item.symbol),
      metrics: {
        symbols: result.length,
        predicted,
        waiting,
        failed,
        effectiveDecisionWeight: 0,
        executionAllowed: false
      }
    });
    if (result.length) {
      console.info(JSON.stringify({
        service: 'workers',
        event: 'tabm_neural_challenger_inference_completed',
        mode: 'candidate_shadow_research_only',
        result
      }));
    }
  } catch (error) {
    updateAgent(agentId, {
      status: 'error',
      phase: 'failed',
      error: error instanceof Error ? error.message : 'TABM_INFERENCE_ERROR',
      metrics: { effectiveDecisionWeight: 0, executionAllowed: false }
    });
  }
}

async function inferSequenceAlgorithm(config: {
  algorithm: SequenceChallengerAlgorithm;
  label: string;
  agentId: string;
  enableKey: string;
  runner: () => Promise<UnifiedSequenceInferenceResult[]>;
}): Promise<void> {
  if (!enabled(config.enableKey)) {
    updateAgent(config.agentId, {
      status: 'disabled',
      phase: 'disabled_by_config',
      detail: `${config.label} research inference is disabled`,
      metrics: { executionAllowed: false }
    });
    return;
  }
  updateAgent(config.agentId, {
    status: 'running',
    phase: 'validating_latest_64_step_sequence',
    detail: `Running candidate-shadow ${config.label} inference with every execution side effect blocked`,
    metrics: { sequenceLength: 64, executionAllowed: false }
  });
  try {
    const result = await config.runner();
    const predicted = result.filter((item) => item.status === 'predicted').length;
    const failed = result.filter((item) => item.status === 'failed').length;
    const waiting = result.filter((item) => item.status === 'waiting').length;
    updateAgent(config.agentId, {
      status: failed > 0 ? 'error' : predicted > 0 ? 'healthy' : 'waiting',
      phase: failed > 0
        ? 'failed'
        : predicted > 0
          ? 'candidate_shadow_predictions_recorded'
          : 'waiting_for_sequence_or_bundle',
      detail: predicted > 0
        ? `${config.label} research predictions recorded; signal, paper, Risk Guard, and MT5 paths were not called`
        : result[0]?.detail ?? `${config.label} candidate bundle is not ready`,
      symbols: result.map((item) => item.symbol),
      metrics: {
        symbols: result.length,
        predicted,
        waiting,
        failed,
        executionAllowed: false
      }
    });
    if (result.length) {
      console.info(JSON.stringify({
        service: 'workers',
        event: `${config.algorithm}_sequence_challenger_inference_completed`,
        mode: 'candidate_shadow_research_only',
        result
      }));
    }
  } catch (error) {
    updateAgent(config.agentId, {
      status: 'error',
      phase: 'failed',
      error: error instanceof Error
        ? error.message
        : `${config.algorithm.toUpperCase()}_INFERENCE_ERROR`
    });
  }
}

async function inferFoundation(): Promise<void> {
  if (foundationInferenceRunning || researchTrainingRunning) return;
  foundationInferenceRunning = true;
  const lifecycle = createTrainingLifecycle('foundation_shadow');
  const configuredSymbols = (
    process.env.FOUNDATION_MODEL_SYMBOLS
    ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD'
  ).split(',').map((value) => value.trim().toUpperCase()).filter(Boolean);
  updateAgent('foundation_model', {
    status: 'running',
    phase: 'shadow_forecast',
    detail: 'پیش‌بینی shadow؛ بدون مجوز سفارش',
    symbols: configuredSymbols,
    metrics: {
      symbols: configuredSymbols.length,
      predicted: 0,
      skipped: 0,
      failed: 0
    }
  });
  try {
    await publishTrainingNotification(lifecycle, 'started', {
      mode: 'shadow_only',
      symbols: configuredSymbols,
      timeframe: 'M1',
      executionAllowed: false
    });
    console.info(JSON.stringify({ service: 'workers', event: 'foundation_inference_started', mode: 'shadow_only' }));
    const result = await runFoundationInference();
    const predicted = result.filter((item) => item.status === 'predicted').length;
    const skipped = result.filter((item) => item.status === 'skipped').length;
    const failed = result.filter((item) => item.status === 'failed').length;
    const deferred = result.length > 0
      && predicted === 0
      && failed === 0
      && result.every((item) =>
        item.status === 'skipped'
        && item.detail.startsWith('FOUNDATION_INFERENCE_DEFERRED_'));
    const terminalStage = failed > 0 && predicted === 0 ? 'failed' : 'completed';
    updateAgent('foundation_model', {
      status: terminalStage === 'failed'
        ? 'error'
        : deferred
          ? 'waiting'
          : 'healthy',
      phase: terminalStage === 'failed'
        ? 'failed'
        : deferred
          ? 'deferred_resource_budget'
          : 'idle',
      detail: deferred
        ? result[0]?.detail ?? 'FOUNDATION_INFERENCE_DEFERRED_RESOURCE_BUDGET'
        : terminalStage === 'failed'
        ? 'پیش‌بینی Foundation برای همه نمادهای آماده ناموفق بود'
        : 'پیش‌بینی shadow تکمیل شد',
      symbols: result.map((item) => item.symbol),
      metrics: { symbols: result.length, predicted, skipped, failed, deferred }
    });
    await publishTrainingNotification(lifecycle, terminalStage, {
      mode: 'shadow_only',
      symbols: result.map((item) => item.symbol),
      total: result.length,
      predicted,
      skipped,
      failed,
      resultStatus: predicted === 0 && failed === 0 ? 'skipped' : terminalStage,
      detail: predicted === 0 && failed === 0 ? (result[0]?.detail ?? 'NO_FOUNDATION_FORECAST_RECORDED') : undefined,
      executionAllowed: false
    });
    console.info(JSON.stringify({ service: 'workers', event: 'foundation_inference_completed', result }));
  } catch (error) {
    const detail = safeTrainingDetail(error instanceof Error ? error : 'FOUNDATION_INFERENCE_ERROR');
    updateAgent('foundation_model', {
      status: 'error',
      phase: 'failed',
      detail: `چرخه Foundation پیش از تولید نتیجه متوقف شد: ${detail}`,
      error: detail,
      symbols: configuredSymbols,
      metrics: {
        symbols: configuredSymbols.length,
        predicted: 0,
        skipped: 0,
        failed: configuredSymbols.length
      }
    });
    await publishTrainingNotification(lifecycle, 'failed', { detail, mode: 'shadow_only', executionAllowed: false });
    console.error(JSON.stringify({ service: 'workers', event: 'foundation_inference_failed', error: detail }));
  } finally {
    foundationInferenceRunning = false;
  }
}

async function evaluateFoundationHistory(): Promise<void> {
  if (
    foundationHistoricalEvaluationRunning
    || !foundationHistoricalEvaluationAutoRun()
  ) return;
  foundationHistoricalEvaluationRunning = true;
  const lifecycle = createTrainingLifecycle('foundation_historical_evaluation');
  updateAgent('foundation_historical_evaluation', {
    status: 'running',
    phase: 'causal_rolling_origin_evaluation',
    detail: 'Evaluating pretrained Foundation forecasts on old and recent closed M15 origins; research only',
    metrics: {
      executionAllowed: false,
      promotionEvidence: false
    }
  });
  try {
    await publishTrainingNotification(lifecycle, 'started', {
      symbols: (
        process.env.FOUNDATION_MODEL_SYMBOLS
        ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD'
      ).split(',').map((value) => value.trim().toUpperCase()).filter(Boolean),
      timeframe: 'M15',
      contextLength: Number.parseInt(
        process.env.FOUNDATION_HISTORICAL_EVAL_CONTEXT_LENGTH ?? '256',
        10
      ) || 256,
      predictionLength: Number.parseInt(
        process.env.FOUNDATION_HISTORICAL_EVAL_PREDICTION_LENGTH ?? '4',
        10
      ) || 4,
      maximumOrigins: 20,
      executionAllowed: false,
      promotionEvidence: false
    });
    const snapshot = await runFoundationHistoricalEvaluation();
    const evaluatedProviders = snapshot.providers.filter(
      (provider) => provider.status === 'evaluated'
    ).length;
    const blockedProviders = snapshot.providers.filter(
      (provider) => provider.status === 'blocked'
    ).length;
    const failedProviders = snapshot.providers.filter(
      (provider) => provider.status === 'failed'
    ).length;
    updateAgent('foundation_historical_evaluation', {
      status: snapshot.status === 'blocked'
        ? 'waiting'
        : failedProviders > 0 && evaluatedProviders === 0
          ? 'error'
          : 'healthy',
      phase: snapshot.status,
      detail: snapshot.status === 'skipped'
        ? 'No unevaluated rolling origins were available; the durable diagnostic snapshot is unchanged.'
        : 'Historical rolling-origin diagnostics were persisted; live prequential evidence is still required for router weight.',
      symbols: snapshot.config.symbols,
      metrics: {
        casesSubmitted: snapshot.coverage.casesSubmitted,
        accumulatedPoints: snapshot.coverage.accumulatedPoints,
        evaluatedProviders,
        blockedProviders,
        failedProviders,
        executionAllowed: false,
        promotionEvidence: false
      }
    });
    await publishTrainingNotification(lifecycle, 'completed', {
      resultStatus: snapshot.status === 'skipped' || evaluatedProviders === 0
        ? 'skipped'
        : snapshot.status,
      casesSubmitted: snapshot.coverage.casesSubmitted,
      accumulatedPoints: snapshot.coverage.accumulatedPoints,
      periodStart: snapshot.coverage.periodStart,
      periodEnd: snapshot.coverage.periodEnd,
      evaluatedProviders,
      blockedProviders,
      failedProviders,
      providers: snapshot.providers.map((provider) => ({
        providerKey: provider.providerKey,
        status: provider.status,
        detail: provider.detail,
        samples: provider.metrics?.samples ?? null,
        activeHitRate: provider.metrics?.activeHitRate ?? null,
        netDirectionalReturnAfterCost:
          provider.metrics?.netDirectionalReturnAfterCost ?? null,
        maeImprovementVsZeroReturn:
          provider.metrics?.maeImprovementVsZeroReturn ?? null,
        intervalCoverage: provider.metrics?.intervalCoverage ?? null
      })),
      detail: 'Historical diagnostics do not grant Router weight; mature live prequential evidence is still required.',
      executionAllowed: false,
      promotionEvidence: false
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'foundation_historical_evaluation_completed',
      status: snapshot.status,
      coverage: snapshot.coverage,
      providers: snapshot.providers.map((provider) => ({
        providerKey: provider.providerKey,
        status: provider.status,
        detail: provider.detail,
        metrics: provider.metrics
      })),
      executionAllowed: false,
      promotionEvidence: false
    }));
  } catch (error) {
    const detail = error instanceof Error
      ? error.message
      : 'FOUNDATION_HISTORICAL_EVALUATION_FAILED';
    updateAgent('foundation_historical_evaluation', {
      status: 'error',
      phase: 'failed',
      detail,
      error: detail,
      metrics: { executionAllowed: false, promotionEvidence: false }
    });
    await publishTrainingNotification(lifecycle, 'failed', {
      detail,
      executionAllowed: false,
      promotionEvidence: false
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'foundation_historical_evaluation_failed',
      error: detail
    }));
  } finally {
    foundationHistoricalEvaluationRunning = false;
  }
}

async function inferSpecialists(): Promise<void> {
  if (specialistShadowRunning || !specialistShadowAutoRun()) return;
  specialistShadowRunning = true;
  updateAgent('specialist_shadow', {
    status: 'running',
    phase: 'causal_oos_shadow_cycle',
    detail: 'Running bounded specialist research on closed M1 data; every output has zero execution authority',
    metrics: { executionAllowed: false, effectiveDecisionWeight: 0 }
  });
  try {
    const snapshot = await runSpecialistShadow();
    const unchanged = snapshot.fit.action === 'skipped_unchanged';
    const sharpMetrics = summarizeCandlestickSharpOperationalMetrics(snapshot.outputs);
    updateAgent('specialist_shadow', {
      status: snapshot.summary.failed > 0 && snapshot.summary.predicted === 0
        ? 'error'
        : snapshot.summary.predicted > 0
          ? 'healthy'
          : 'waiting',
      phase: unchanged
        ? 'unchanged_inputs_skipped'
        : snapshot.summary.predicted > 0
        ? 'shadow_predictions_recorded'
        : snapshot.summary.ready > 0
          ? 'data_ready_model_evidence_pending'
          : 'waiting_for_data_or_dependency',
      detail: unchanged
        ? 'Exact data, configuration, and decision-contract fingerprint is unchanged; repeated fit and locked-tail evaluation were skipped'
        : snapshot.summary.predicted > 0
        ? `${snapshot.summary.predictionsRecorded} new specialist predictions entered the shared maturity-feedback ledger; ${snapshot.summary.predictionsUnchanged} duplicate predictions remained unchanged`
        : 'Specialist readiness was measured honestly; unavailable inputs remain N/A',
      metrics: {
        ...snapshot.summary,
        fitAction: snapshot.fit.action,
        fitReason: snapshot.fit.reason,
        inputFingerprint: snapshot.fit.inputFingerprint,
        executionAllowed: false,
        effectiveDecisionWeight: 0
      }
    });
    for (const summary of summarizeSpecialistOutputs(snapshot.outputs)) {
      const isVision = summary.algorithm === 'candlestick_vision';
      const status = summary.failed > 0
        ? 'error'
        : summary.predicted > 0
          ? 'healthy'
          : summary.blocked > 0 && summary.ready === 0
            ? 'blocked'
            : 'waiting';
      updateAgent(`specialist_${summary.algorithm}`, {
        status,
        phase: summary.predicted > 0
          ? 'shadow_predictions_recorded'
          : summary.failed > 0
            ? 'failed'
            : summary.blocked > 0
              ? 'blocked'
              : 'research_ready',
        detail: isVision && sharpMetrics
          ? `${sharpMetrics.sharpContextRows} matured sharp episodes were mined causally; ${sharpMetrics.opinionAvailableEvents}/${sharpMetrics.opinionRequestedEvents} had bounded historical model associations (research-only)`
          : summary.blockers.length
          ? summary.blockers.slice(0, 3).join(', ')
          : `${summary.predicted + summary.ready} research-only specialist outputs are available`,
        symbols: summary.symbols.length ? summary.symbols : undefined,
        metrics: {
          outputs: summary.predicted + summary.ready + summary.blocked + summary.failed,
          predicted: summary.predicted,
          ready: summary.ready,
          blocked: summary.blocked,
          failed: summary.failed,
          executionAllowed: false,
          effectiveDecisionWeight: 0,
          predictionsRecorded: summary.predicted,
          ...(isVision
            ? sharpMetrics ?? { sharpContextAvailable: false }
            : {})
        }
      });
    }
    console.info(JSON.stringify({
      service: 'workers',
      event: 'specialist_shadow_completed',
      summary: snapshot.summary,
      fit: snapshot.fit,
      generatedAt: snapshot.generatedAt
    }));
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'SPECIALIST_SHADOW_FAILED';
    updateAgent('specialist_shadow', {
      status: 'error',
      phase: 'failed',
      detail,
      error: detail,
      metrics: { executionAllowed: false, effectiveDecisionWeight: 0 }
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'specialist_shadow_failed',
      error: detail
    }));
  } finally {
    specialistShadowRunning = false;
  }
}

function startSpecialistShadowScheduler(): void {
  if (specialistShadowScheduler || !specialistShadowAutoRun()) return;
  specialistShadowScheduler = setInterval(
    () => void scheduled('specialist_shadow', inferSpecialists),
    specialistShadowInterval
  );
  specialistShadowScheduler.unref?.();
  // Live market synchronization and the fast coordinator receive startup
  // priority. The CPU research cycle then enters the same serialized lane as
  // neural training, foundation models and the historical census.
  setTimeout(
    () => void scheduled('specialist_shadow', inferSpecialists),
    180_000
  ).unref?.();
}

async function labelModelFeedback(): Promise<void> {
  if (modelFeedbackRunning) return;
  modelFeedbackRunning = true;
  updateAgent('model_feedback', { status: 'running', phase: 'labeling', detail: 'برچسب‌گذاری predictionهای بالغ' });
  try {
    const result = await labelMatureModelPredictions();
    updateAgent('model_feedback', { status: 'healthy', phase: 'idle', detail: 'feedback به‌روزرسانی شد', metrics: result ? { scanned: result.scanned, labeled: result.labeled, mature: result.mature } : {} });
    if (result) {
      // `summary.models` can contain tens of thousands of per-model/per-window
      // rows. Logging that payload every minute made a single Worker log grow
      // by hundreds of MB per day. MongoDB remains the source of the complete
      // audit report; stdout only needs bounded operational counters.
      console.info(JSON.stringify({
        service: 'workers',
        event: 'model_feedback_completed',
        result: {
          scanned: result.scanned,
          mature: result.mature,
          labeled: result.labeled,
          excluded: result.excluded,
          notMature: result.notMature,
          missingEntryCandle: result.missingEntryCandle,
          missingExitCandle: result.missingExitCandle,
          concurrentOrAlreadyLabeled: result.concurrentOrAlreadyLabeled,
          generatedAt: result.generatedAt,
          summary: result.summary
            ? {
                generatedAt: result.summary.generatedAt,
                overall: result.summary.overall,
                modelCount: result.summary.models.length,
                use: result.summary.use,
                autoApprovalAllowed: result.summary.autoApprovalAllowed
              }
            : {
                deferred: true,
                reason: 'GLOBAL_FEEDBACK_AGGREGATION_READ_PATH_ONLY'
              }
        }
      }));
    }
  } catch (error) {
    updateAgent('model_feedback', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'MODEL_FEEDBACK_ERROR' });
    console.error(JSON.stringify({ service: 'workers', event: 'model_feedback_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
  } finally {
    modelFeedbackRunning = false;
  }
}

async function analyzeLearningCanary(): Promise<void> {
  if (learningCanaryAnalysisRunning || !enabled('UNIFIED_LEARNING_CANARY_ENABLED')) return;
  learningCanaryAnalysisRunning = true;
  updateAgent('unified_learning_canary_analysis', {
    status: 'running',
    phase: 'per_symbol_causal_entry_quality_shadow_analysis',
    detail: 'Separating direction opportunity, entry timing and realized capture across earlier/recent Demo canary periods for each symbol; no gate or execution authority.'
  });
  updateAgent('entry_quality_shadow_challenger', {
    status: 'running',
    phase: 'paired_per_symbol_session_replay',
    detail: 'Comparing immutable-direction entry timing arms by exact decision key in Research Shadow; order behavior and Demo frequency are unchanged.',
    metrics: { executionAllowed: false, directionAuthority: false, automaticWeightMutation: false }
  });
  updateAgent('trade_path_quality_shadow', {
    status: 'running',
    phase: 'classifying_paths_and_updating_frozen_research_candidate',
    detail: 'Labeling mature paths, reusing the frozen per-symbol/session classifier, and joining only predictions issued before labels became available.',
    metrics: { executionAllowed: false, directionAuthority: false, automaticActivationAllowed: false }
  });
  updateAgent('past_trade_memory_shadow', {
    status: 'running',
    phase: 'building_bounded_causal_trade_memory',
    detail: 'Summarizing mature prior outcomes and usable path evidence by symbol/session without retaining raw trades or changing any decision.',
    metrics: { executionAllowed: false, directionAuthority: false, automaticWeightMutation: false }
  });
  try {
    const suite = await runEntryQualityShadowAnalysisSuite();
    const result = suite.learningCanary;
    const entryQualityShadow = suite.entryQualityShadow;
    const tradePathQuality = suite.tradePathQuality;
    const pastTradeMemory = suite.pastTradeMemory;
    const tradePathClassifier = suite.tradePathClassifier;
    const symbols = Object.keys(result.bySymbol);
    const evidenceSymbols = symbols.filter(
      (symbol) => result.bySymbol[symbol]?.featureEvidenceAvailable
    );
    const pathDiagnostics = Object.values(result.bySymbol).map((item) => item.pathDiagnostics);
    const entryQuality = Object.values(result.bySymbol).map(
      (item) => item.entryQualityResearch
    );
    const replayAnalyses = entryQuality.map((item) => item.causalEntryReplay);
    const hasResearchEvidence = evidenceSymbols.length > 0
      || replayAnalyses.some((item) => item.evidenceAvailable);
    const replayVariantMetrics = Object.fromEntries([
      'immediate',
      'wait_one_closed_bar',
      'adverse_sweep_reclaim_then_next_open',
      'directional_confirmation_then_next_open'
    ].flatMap((variantId) => {
      const variants = replayAnalyses.map((item) =>
        item.variants[variantId as keyof typeof item.variants]
      );
      return [
        [`replay_${variantId}_triggered`, variants.reduce((sum, item) => sum + item.triggered, 0)],
        [`replay_${variantId}_takeProfit`, variants.reduce((sum, item) => sum + item.takeProfit, 0)],
        [`replay_${variantId}_stopLoss`, variants.reduce((sum, item) => sum + item.stopLoss, 0)],
        [`replay_${variantId}_ambiguous`, variants.reduce((sum, item) => sum + item.ambiguous, 0)],
        [`replay_${variantId}_netEvidenceSamples`, variants.reduce((sum, item) => sum + item.netEvaluated, 0)]
      ];
    }));
    const bestResearchVariants = Object.entries(result.bySymbol).flatMap(([symbol, item]) => {
      const replay = item.entryQualityResearch.causalEntryReplay;
      if (!replay.evidenceAvailable) return [];
      const candidates = Object.entries(replay.variants)
        .filter(([, variant]) =>
          variant.netEvaluated >= replay.minimumEvidence.samples
          && variant.meanR !== null
        )
        .sort((left, right) => right[1].meanR! - left[1].meanR!);
      return candidates[0] ? [`${symbol}:${candidates[0][0]}`] : [];
    });
    const topStableFeatures = evidenceSymbols.flatMap((symbol) =>
      (result.bySymbol[symbol]?.topStableFeatures ?? [])
        .slice(0, 3)
        .map((feature) => `${symbol}:${feature.name}`)
    ).slice(0, 15);
    const topEmergingFeatures = evidenceSymbols.flatMap((symbol) =>
      (result.bySymbol[symbol]?.emergingFeatures ?? [])
        .slice(0, 3)
        .map((feature) => `${symbol}:${feature.name}`)
    ).slice(0, 15);
    updateAgent('unified_learning_canary_analysis', {
      status: result.overall.samples > 0 && hasResearchEvidence ? 'healthy' : 'waiting',
      phase: result.overall.samples <= 0
        ? 'waiting_for_closed_canary_experiences'
        : hasResearchEvidence
          ? 'diagnostic_snapshot_ready'
          : 'research_accumulating_independent_evidence',
      detail: result.overall.samples <= 0
        ? 'The isolated high-throughput Demo lane is ready; analysis starts after its first broker-closed experiences.'
        : hasResearchEvidence
          ? 'Per-symbol causal entry replay and net-of-known-cost variant diagnostics were persisted; research has no execution, weighting or promotion authority.'
          : 'Per-symbol causal entry replay is accumulating the required independent samples/days; Demo learning frequency and every execution threshold remain unchanged.',
      symbols,
      metrics: {
        samples: result.overall.samples,
        wins: result.overall.wins,
        losses: result.overall.losses,
        independentDays: result.overall.independentDays,
        netRewardReturnAfterCost: result.overall.netRewardReturnAfterCost,
        profitFactorAfterCost: result.overall.profitFactorAfterCost ?? -1,
        symbolsWithFeatureEvidence: evidenceSymbols.length,
        tradePathSamples: pathDiagnostics.reduce((sum, item) => sum + item.availableSamples, 0),
        reachedHalfR: pathDiagnostics.reduce((sum, item) => sum + item.reachedHalfR, 0),
        reachedOneR: pathDiagnostics.reduce((sum, item) => sum + item.reachedOneR, 0),
        reachedTwoR: pathDiagnostics.reduce((sum, item) => sum + item.reachedTwoR, 0),
        stopLikeLosses: pathDiagnostics.reduce((sum, item) => sum + item.stopLikeLosses, 0),
        symbolsWithEntryQualityEvidence: entryQuality.filter(
          (item) => item.evidenceAvailable
        ).length,
        directionOpportunitySamples: entryQuality.reduce(
          (sum, item) => sum + item.all.samples,
          0
        ),
        fullTakeProfit: entryQuality.reduce(
          (sum, item) => sum + item.outcomeComposition.fullTakeProfit,
          0
        ),
        initialStopLoss: entryQuality.reduce(
          (sum, item) => sum + item.outcomeComposition.initialStopLoss,
          0
        ),
        trailingSmallProfit: entryQuality.reduce(
          (sum, item) => sum + item.outcomeComposition.trailingSmallProfit,
          0
        ),
        trailingMeaningfulProfit: entryQuality.reduce(
          (sum, item) => sum + item.outcomeComposition.trailingMeaningfulProfit,
          0
        ),
        replayFeedAvailable: result.replayFeedStatus === 'available',
        orderedReplaySamples: replayAnalyses.reduce(
          (sum, item) => sum + item.orderedEvidence.samples,
          0
        ),
        postStopContinuationAfterInitialSL: replayAnalyses.reduce(
          (sum, item) => sum + item.postStopContinuation.eligibleInitialStopSamples,
          0
        ),
        postStopContinuationEvaluated: replayAnalyses.reduce(
          (sum, item) => sum + item.postStopContinuation.evaluatedSamples,
          0
        ),
        ...replayVariantMetrics,
        ...(bestResearchVariants.length > 0
          ? { bestResearchVariant: bestResearchVariants.join(' | ') }
          : {}),
        givebackAtLeastPointThreeR: pathDiagnostics.reduce(
          (sum, item) => sum + item.givebackAtLeastPointThreeR,
          0
        ),
        topStableFeatures: topStableFeatures.join(' | ') || 'N/A',
        topEmergingFeatures: topEmergingFeatures.join(' | ') || 'N/A',
        excludedRows: result.excludedRows,
        executionAllowed: false,
        liveAuthority: false,
        automaticWeightMutation: false,
        demoTradeReductionAllowed: false
      }
    });
    const boundedScopeMetric = (values: string[]): string => {
      const joined = values.join(' | ') || 'none';
      if (joined.length <= 2_000) return joined;
      return `${joined.slice(0, 1_920)} | sha256:${createHash('sha256')
        .update(joined).digest('hex')}`;
    };
    const qualifiedScopeKeys = entryQualityShadow.scopes
      .filter((scope) => scope.researchRanking.length > 0)
      .map((scope) => scope.scopeKey);
    const selectedArmsByScope = entryQualityShadow.scopes.map((scope) =>
      `${scope.scopeKey}:${scope.selection.selectedArmId ?? 'none'}`);
    const blockedReasonsSummary = entryQualityShadow.scopes.flatMap((scope) => [
      ...Object.entries(scope.selection.blockersByArm).flatMap(([armId, blockers]) =>
        blockers.map((blocker) => `${scope.scopeKey}:${armId}:${blocker}`)),
      ...scope.costGeometry.blockers.map((blocker) => `${scope.scopeKey}:cost:${blocker}`)
    ]);
    updateAgent('entry_quality_shadow_challenger', {
      status: entryQualityShadow.qualifiedScopes > 0 ? 'healthy' : 'waiting',
      phase: entryQualityShadow.qualifiedScopes > 0
        ? 'locked_research_ranking_ready'
        : 'accumulating_exact_paired_evidence',
      detail: `${entryQualityShadow.qualifiedScopes} of ${entryQualityShadow.scopes.length} symbol/session scopes passed every locked research gate; research-only, operational=false, zero execution authority.`,
      symbols: [...new Set(entryQualityShadow.scopes.map((scope) => scope.symbol))],
      metrics: {
        acceptedDecisions: entryQualityShadow.acceptedDecisions,
        replayMatchedDecisions: entryQualityShadow.sources.entryReplay.matched,
        replayCoverage: entryQualityShadow.sources.entryReplay.coverage,
        scopes: entryQualityShadow.scopes.length,
        longitudinalFrozenScopes: entryQualityShadow.scopes.filter(
          (scope) => scope.temporalSplit.manifestStatus === 'frozen'
        ).length,
        frozenSelectedScopes: entryQualityShadow.scopes.filter(
          (scope) => scope.selection.status === 'immutable_selection_frozen'
        ).length,
        qualifiedScopes: entryQualityShadow.qualifiedScopes,
        blockedScopes: entryQualityShadow.scopes.length - entryQualityShadow.qualifiedScopes,
        qualifiedScopeKeys: boundedScopeMetric(qualifiedScopeKeys),
        selectedArmsByScope: boundedScopeMetric(selectedArmsByScope),
        blockedReasonsSummary: boundedScopeMetric([...new Set(blockedReasonsSummary)].sort()),
        operational: false,
        rankedArms: entryQualityShadow.researchRanking.length,
        stageAExactCoverage: entryQualityShadow.sources.stageAExact.coverage,
        visionExactCoverage: entryQualityShadow.sources.visionExact.coverage,
        prospectivePricedObservations: entryQualityShadow.scopes.reduce(
          (total, scope) => total + Object.values(scope.arms).reduce(
            (scopeTotal, arm) => scopeTotal
              + arm.pricingSemantics.originalFillPriced
              + arm.pricingSemantics.fillSpecificPriced,
            0
          ),
          0
        ),
        retrospectiveDiagnosticObservations: entryQualityShadow.scopes.reduce(
          (total, scope) => total + Object.values(scope.offlineDiagnosticAnalyses).reduce(
            (scopeTotal, analysis) => scopeTotal + analysis.observations,
            0
          ),
          0
        ),
        visionAggregateAssociationOnly:
          entryQualityShadow.sources.visionAggregate.status === 'available_association_only',
        costGeometryQualifiedScopes: entryQualityShadow.scopes.filter(
          (scope) => scope.costGeometry.gatePassed
        ).length,
        perScopeMedianCostR: entryQualityShadow.scopes.map((scope) =>
          `${scope.scopeKey}:${scope.costGeometry.medianTransactionCostR ?? 'N/A'}`
        ).join(' | ') || 'N/A',
        perScopeMedianStopToSpread: entryQualityShadow.scopes.map((scope) =>
          `${scope.scopeKey}:${scope.costGeometry.medianStopToSpreadRatio ?? 'N/A'}`
        ).join(' | ') || 'N/A',
        minimumPairedTrades: entryQualityShadow.lockedPolicy.minimumPairedTrades,
        minimumIndependentDays: entryQualityShadow.lockedPolicy.minimumIndependentDays,
        minimumSelectionPairedTrades:
          entryQualityShadow.lockedPolicy.minimumSelectionPairedTrades,
        minimumSelectionIndependentDays:
          entryQualityShadow.lockedPolicy.minimumSelectionIndependentDays,
        minimumLockedPairedTrades:
          entryQualityShadow.lockedPolicy.minimumLockedPairedTrades,
        minimumLockedIndependentDays:
          entryQualityShadow.lockedPolicy.minimumLockedIndependentDays,
        confidenceLevel: entryQualityShadow.lockedPolicy.confidenceLevel,
        minimumProfitFactor: entryQualityShadow.lockedPolicy.minimumProfitFactor,
        minimumCoverage: entryQualityShadow.lockedPolicy.minimumCoverage,
        maximumMedianTransactionCostR:
          entryQualityShadow.lockedPolicy.maximumMedianTransactionCostR,
        minimumMedianStopToSpreadRatio:
          entryQualityShadow.lockedPolicy.minimumMedianStopToSpreadRatio,
        missingEvidence: entryQualityShadow.missingEvidence.join(' | ') || 'none',
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        automaticWeightMutation: false,
        demoTradeReductionAllowed: false,
        highFrequencyExperienceLaneUnchanged: true
      }
    });
    const perScopeGrindRates = tradePathQuality.scopes.map((scope) =>
      `${scope.scopeKey}:${scope.labels.directionallyValidGrindRate ?? 'N/A'}`);
    const classifierReadyScopes = tradePathQuality.scopes.filter((scope) =>
      scope.classifierResearch.holdingFriction.offlineExperimentReady
    ).length;
    const classifierArtifact = tradePathClassifier?.artifact ?? null;
    const fittedClassifierHeads = classifierArtifact?.summary.fittedHeads ?? 0;
    const lockedPassedClassifierHeads = classifierArtifact?.summary.lockedPassedHeads ?? 0;
    const prospectivePassedClassifierHeads =
      classifierArtifact?.summary.prospectivePassedHeads ?? 0;
    updateAgent('trade_path_quality_shadow', {
      status: tradePathQuality.summary.acceptedRows > 0 ? 'healthy' : 'waiting',
      phase: fittedClassifierHeads > 0
        ? 'frozen_classifier_shadow_collecting_prequential_evidence'
        : tradePathQuality.summary.acceptedRows > 0
          ? 'mature_path_labels_ready_classifier_fit_gated'
        : 'waiting_for_usable_mature_paths',
      detail: fittedClassifierHeads > 0
        ? `${fittedClassifierHeads} per-symbol/session/direction path-quality classifier heads are fitted and frozen in Research Shadow; ${lockedPassedClassifierHeads} passed locked OOS and ${prospectivePassedClassifierHeads} passed later prequential evidence. Execution authority remains zero.`
        : tradePathQuality.summary.acceptedRows > 0
          ? `${tradePathQuality.summary.acceptedRows} mature paths were labeled across ${tradePathQuality.summary.scopes} scopes; classifier fitting remains gated by causal sample/class/day requirements with zero execution authority.`
        : 'No causally valid path with sufficient persisted-observation coverage is available yet.',
      symbols: [...new Set(tradePathQuality.scopes.map((scope) => scope.symbol))],
      metrics: {
        suppliedRows: tradePathQuality.summary.suppliedRows,
        acceptedRows: tradePathQuality.summary.acceptedRows,
        excludedRows: tradePathQuality.summary.excludedRows,
        scopes: tradePathQuality.summary.scopes,
        highestFavorableR: tradePathQuality.summary.highestFavorableR ?? -1,
        worstAdverseR: tradePathQuality.summary.worstAdverseR ?? 1,
        directionOpportunities: tradePathQuality.summary.directionOpportunities,
        directionFailures: tradePathQuality.summary.directionFailures,
        adverseEntryPaths: tradePathQuality.summary.adverseEntryPaths,
        directionallyValidGrinds: tradePathQuality.summary.directionallyValidGrinds,
        classifierOfflineExperimentReadyScopes: classifierReadyScopes,
        perScopeGrindRates: boundedScopeMetric(perScopeGrindRates),
        classifierRunStatus: tradePathClassifier ? 'completed' : 'failed_closed',
        classifierError: suite.tradePathClassifierError ?? 'none',
        classifierArtifactLifecycle:
          tradePathClassifier?.artifactLifecycle ?? 'unavailable',
        classifierCandidateId:
          classifierArtifact?.lifecycle.candidateId ?? 'unavailable',
        fittedClassifierHeads,
        validationPassedClassifierHeads:
          classifierArtifact?.summary.validationPassedHeads ?? 0,
        lockedPassedClassifierHeads,
        prospectivePassedClassifierHeads,
        predictionLedgerEntries: tradePathClassifier?.ledgerEntries ?? 0,
        pendingProspectivePredictions:
          tradePathClassifier?.pendingPredictions ?? 0,
        newlyJoinedProspectivePredictions:
          tradePathClassifier?.joinedPredictions ?? 0,
        maturePrequentialEvidenceRows:
          tradePathClassifier?.matureEvidenceRows ?? 0,
        fittedModel: fittedClassifierHeads > 0,
        lockedHoldoutEvaluated: classifierArtifact
          ? classifierArtifact.scopes.some((scope) => Object.values(scope.heads)
              .some((head) => head.evaluation.lockedHoldout !== null))
          : false,
        frozenCandidateLifecycle: classifierArtifact
          ? classifierArtifact.lifecycle.implicitRefitAllowed === false
          : false,
        prospectivePrequentialRequired: true,
        promotionEligibleScopes:
          classifierArtifact?.summary.promotionEligibleScopes ?? 0,
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        exitAuthority: false,
        automaticActivationAllowed: false,
        demoTradeReductionAllowed: false
      }
    });
    const memoryScopeReadiness = pastTradeMemory.scopes.map((scope) =>
      `${scope.scopeKey}:outcome=${scope.outcomeStatus},path=${scope.pathStatus}`);
    updateAgent('past_trade_memory_shadow', {
      status: pastTradeMemory.acceptedRows > 0 ? 'healthy' : 'waiting',
      phase: pastTradeMemory.researchReadyPathScopes > 0
        ? 'bounded_memory_ready_for_offline_hypotheses'
        : pastTradeMemory.acceptedRows > 0
          ? 'accumulating_usable_path_memory'
          : 'waiting_for_mature_causal_outcomes',
      detail: pastTradeMemory.acceptedRows > 0
        ? `${pastTradeMemory.acceptedRows} mature prior trades were summarized across ${pastTradeMemory.scopes.length} symbol/session memories; raw trades are not retained and authority remains zero.`
        : 'No mature prior trade passed the exact clock, v7/242 lineage and outcome checks yet.',
      symbols: [...new Set(pastTradeMemory.scopes.map((scope) => scope.symbol))],
      metrics: {
        suppliedRows: pastTradeMemory.suppliedRows,
        acceptedRows: pastTradeMemory.acceptedRows,
        excludedRows: pastTradeMemory.excludedRows,
        scopes: pastTradeMemory.scopes.length,
        researchReadyOutcomeScopes: pastTradeMemory.researchReadyOutcomeScopes,
        researchReadyPathScopes: pastTradeMemory.researchReadyPathScopes,
        perScopeReadiness: boundedScopeMetric(memoryScopeReadiness),
        rawExperienceRetention: false,
        fittedModel: false,
        lockedForwardGatePassed: false,
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        automaticWeightMutation: false,
        promotionAuthority: false
      }
    });
  } catch (error) {
    const detail = error instanceof Error
      ? error.message
      : 'LEARNING_CANARY_ANALYSIS_FAILED';
    updateAgent('unified_learning_canary_analysis', {
      status: 'error',
      phase: 'analysis_failed',
      detail,
      error: detail,
      metrics: { executionAllowed: false, automaticWeightMutation: false }
    });
    updateAgent('entry_quality_shadow_challenger', {
      status: 'error',
      phase: 'shadow_analysis_failed',
      detail,
      error: detail,
      metrics: {
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        automaticWeightMutation: false
      }
    });
    updateAgent('trade_path_quality_shadow', {
      status: 'error',
      phase: 'path_quality_analysis_failed',
      detail,
      error: detail,
      metrics: {
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        automaticActivationAllowed: false
      }
    });
    updateAgent('past_trade_memory_shadow', {
      status: 'error',
      phase: 'past_trade_memory_failed',
      detail,
      error: detail,
      metrics: {
        executionAllowed: false,
        orderAuthority: false,
        riskAuthority: false,
        directionAuthority: false,
        automaticWeightMutation: false
      }
    });
  } finally {
    learningCanaryAnalysisRunning = false;
  }
}

function startLearningCanaryAnalysisScheduler(): void {
  if (learningCanaryAnalysisScheduler) return;
  if (!enabled('UNIFIED_LEARNING_CANARY_ENABLED')) {
    updateAgent('unified_learning_canary_analysis', {
      status: 'disabled',
      phase: 'canary_disabled',
      detail: 'The isolated learning-canary lane is disabled.',
      metrics: { executionAllowed: false, automaticWeightMutation: false }
    });
    return;
  }
  updateAgent('unified_learning_canary_analysis', {
    status: 'waiting',
    phase: 'waiting_for_closed_canary_experiences',
    detail: 'Scheduled per-symbol analysis will use only exact v7/242 broker-closed canary experiences.',
    metrics: { executionAllowed: false, automaticWeightMutation: false }
  });
  learningCanaryAnalysisScheduler = setInterval(
    () => void analyzeLearningCanary(),
    learningCanaryAnalysisInterval
  );
  learningCanaryAnalysisScheduler.unref?.();
  setTimeout(() => void analyzeLearningCanary(), 120_000).unref?.();
}

async function pollMomentumThesisExitShadow(): Promise<void> {
  if (momentumThesisExitShadowRunning) return;
  momentumThesisExitShadowRunning = true;
  updateAgent('momentum_thesis_exit_shadow', {
    status: 'running',
    phase: 'reading_counterfactual_exit_evidence',
    detail: 'Reading thesis-decay close/tighten/hold outcomes for Shadow evaluation only; no position action can be sent.',
    metrics: { executionAllowed: false, automaticActivationAllowed: false }
  });
  try {
    const result = await fetchMomentumThesisExitShadowReport();
    const overall = result.overall;
    const qualifiedSymbols = Object.entries(result.bySymbol)
      .filter(([, summary]) => summary.researchGatePassed)
      .map(([symbol]) => symbol)
      .sort();
    const anyPerSymbolQualified = qualifiedSymbols.length > 0;
    updateAgent('momentum_thesis_exit_shadow', {
      status: anyPerSymbolQualified ? 'healthy' : 'waiting',
      phase: anyPerSymbolQualified
        ? 'per_symbol_prospective_research_gate_passed'
        : result.ready ? 'accumulating_locked_exit_evidence' : 'waiting_for_exit_observations',
      detail: anyPerSymbolQualified
        ? `Prospective research gates passed independently for ${qualifiedSymbols.join(', ')}; execution and automatic activation remain disabled.`
        : 'Prospective per-symbol momentum/thesis evidence is accumulating; pooled and retrospective diagnostics cannot qualify a symbol or change a position.',
      symbols: Object.keys(result.bySymbol),
      metrics: {
        rowsEvaluated: overall.rowsEvaluated,
        distinctPositions: overall.distinctPositions,
        independentDays: overall.independentDays,
        evidenceAvailableRows: overall.evidenceAvailableRows,
        holdRecommendations: overall.actionCounts.hold,
        tightenRecommendations: overall.actionCounts.tighten,
        closeRecommendations: overall.actionCounts.close,
        firstCloseRecommendations: overall.firstCloseRecommendations,
        firstCloseIndependentDays: overall.firstCloseIndependentDays,
        beneficialCloseRecommendations: overall.beneficialCloseRecommendations,
        harmfulCloseRecommendations: overall.harmfulCloseRecommendations,
        neutralCloseRecommendations: overall.neutralCloseRecommendations,
        recommendationPrecision: overall.recommendationPrecision ?? -1,
        harmfulRecommendationRate: overall.harmfulRecommendationRate ?? -1,
        meanExitAdvantageR: overall.meanExitAdvantageR ?? -1,
        meanExitAdvantageRLower95: overall.meanExitAdvantageRLower95 ?? -1,
        pooledDiagnosticGatePassed: overall.researchGatePassed,
        perSymbolQualified: anyPerSymbolQualified,
        qualifiedSymbols: qualifiedSymbols.join(' | ') || 'none',
        qualifiedSymbolCount: qualifiedSymbols.length,
        perSymbolGateStatus: Object.entries(result.bySymbol).map(([symbol, summary]) =>
          `${symbol}:${summary.researchGatePassed ? 'passed' : summary.researchGateReasons.join(',') || 'waiting'}`
        ).join(' | ') || 'none',
        researchGateReasons: overall.researchGateReasons.join(' | ') || 'none',
        livePositionsObserved: result.live.length,
        executionAllowed: false,
        automaticActivationAllowed: false
      }
    });
  } catch (error) {
    const detail = error instanceof Error
      ? error.message
      : 'MOMENTUM_THESIS_EXIT_SHADOW_POLL_FAILED';
    updateAgent('momentum_thesis_exit_shadow', {
      status: 'error',
      phase: 'shadow_report_failed',
      detail,
      error: detail,
      metrics: { executionAllowed: false, automaticActivationAllowed: false }
    });
  } finally {
    momentumThesisExitShadowRunning = false;
  }
}

function startMomentumThesisExitShadowScheduler(): void {
  if (momentumThesisExitShadowScheduler) return;
  updateAgent('momentum_thesis_exit_shadow', {
    status: 'waiting',
    phase: 'scheduled_read_only_poll',
    detail: 'Counterfactual momentum/thesis exit evidence polling is scheduled in Research Shadow.',
    metrics: { executionAllowed: false, automaticActivationAllowed: false }
  });
  momentumThesisExitShadowScheduler = setInterval(
    () => void pollMomentumThesisExitShadow(),
    momentumThesisExitShadowInterval
  );
  momentumThesisExitShadowScheduler.unref?.();
  setTimeout(() => void pollMomentumThesisExitShadow(), 90_000).unref?.();
}

async function trainExitPolicy(force = false): Promise<void> {
  if (
    (!force && !exitPolicyTrainingAutoRun())
    || exitPolicyTrainingRunning
  ) return;
  exitPolicyTrainingRunning = true;
  updateAgent('exit_policy_learning', {
    status: 'running',
    phase: 'grouped_purged_walk_forward',
    progress: 0,
    detail: 'در حال ارزیابی ضعف مومنتوم، MFE/MAE و سود پس‌داده‌شده با جداسازی کامل هر معامله'
  });
  try {
    const result = await runExitPolicyTraining(force);
    const collecting = result.status === 'skipped'
      && (
        result.detail.includes('MINIMUM_OOS_EVIDENCE')
        || result.detail.includes('DATASET_NOT_READY')
      );
    updateAgent('exit_policy_learning', {
      status: result.status === 'failed'
        ? 'error'
        : collecting
          ? 'waiting'
          : result.status === 'rejected'
            ? 'blocked'
            : result.status === 'skipped'
              ? 'waiting'
              : 'healthy',
      phase: result.status === 'trained'
        ? 'trained_shadow_only'
        : result.status === 'rejected'
          ? 'oos_quality_gate_rejected'
          : collecting
            ? 'collecting_exit_outcomes'
            : result.status,
      progress: result.status === 'trained' || result.status === 'rejected' ? 100 : 0,
      runId: result.modelVersion,
      detail: collecting
        ? `در حال جمع‌آوری دیتاست خروج: ${result.samples} مشاهده از ${result.distinctPositions} معامله مستقل`
        : result.detail,
      error: result.status === 'failed' ? result.detail : undefined,
      metrics: {
        samples: result.samples,
        distinctPositions: result.distinctPositions,
        researchOnly: true,
        executionAllowed: false,
        ...(result.metrics ?? {})
      }
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'exit_policy_training_cycle',
      result
    }));
  } catch (error) {
    const detail = safeTrainingDetail(error);
    updateAgent('exit_policy_learning', {
      status: 'error',
      phase: 'failed',
      error: detail
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'exit_policy_training_failed',
      error: detail
    }));
  } finally {
    exitPolicyTrainingRunning = false;
  }
}

async function inferFastScalp(): Promise<void> {
  if (safeDemoResetRunning || !fastScalpEnabled() || !legacyFastScalpShadowEnabled() || fastScalpInferenceRunning) return;
  fastScalpInferenceRunning = true;
  updateAgent('fast_scalp_inference', { status: 'running', phase: 'opening_tick_poll', detail: 'در حال بررسی ابتدای کندل‌های M1', symbols: (process.env.TRADE_SYMBOLS ?? '').split(',').map((value) => value.trim()).filter(Boolean) });
  try {
    const result = await runFastScalpInference();
    const failed = result.some((item) => item.status === 'failed');
    // The inference module intentionally returns an empty array while its
    // no-model notification is throttled.  Empty therefore means "still
    // waiting", not a successful zero-symbol cycle.
    const noModel = !failed && (result.length === 0 || result.some((item) => item.detail === 'NO_FAST_SCALP_MODEL_AVAILABLE'));
    updateAgent('fast_scalp_inference', {
      status: failed ? 'error' : noModel ? 'waiting' : 'healthy',
      phase: failed ? 'failed' : noModel ? 'waiting_for_model' : 'idle',
      detail: failed
        ? (result.find((item) => item.status === 'failed')?.detail ?? 'FAST_SCALP_INFERENCE_ERROR')
        : noModel
          ? 'مدل Fast Scalp هنوز از گیت کیفیت عبور نکرده است'
          : (result[0]?.detail ?? 'چرخه تکمیل شد'),
      error: failed ? (result.find((item) => item.status === 'failed')?.detail ?? 'FAST_SCALP_INFERENCE_ERROR') : undefined,
      metrics: {
        symbols: result.length,
        predicted: result.filter((item) => item.status === 'predicted').length,
        failed: result.filter((item) => item.status === 'failed').length
      }
    });
    if (result.length) console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_inference_completed', result }));
  } catch (error) {
    updateAgent('fast_scalp_inference', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'FAST_SCALP_INFERENCE_ERROR' });
    console.error(JSON.stringify({ service: 'workers', event: 'fast_scalp_inference_failed', error: error instanceof Error ? error.message : 'FAST_SCALP_INFERENCE_ERROR' }));
  } finally {
    fastScalpInferenceRunning = false;
  }
}

async function trainFastScalp(force = false): Promise<void> {
  if (!fastScalpEnabled() || (!force && !fastScalpTrainingAutoRun()) || fastScalpTrainingRunning || (!force && Date.now() < nextFastScalpTrainingAt)) return;
  fastScalpTrainingRunning = true;
  updateAgent('fast_scalp_training', { status: 'running', phase: 'collecting_m1_ticks', progress: 0, detail: 'دریافت تاریخچه M1 و تیک‌های opening' });
  try {
    console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_training_started', timeframe: 'M1', openingSeconds: process.env.FAST_SCALP_OPENING_SECONDS ?? '5' }));
    const result = await runFastScalpTraining();
    const failed = result.status === 'failed';
    nextFastScalpTrainingAt = Date.now() + (failed ? 900_000 : fastScalpTrainingInterval());
    updateAgent('fast_scalp_training', { status: result.status === 'trained' || result.status === 'rejected' ? 'healthy' : result.status === 'failed' ? 'error' : 'waiting', phase: result.status === 'trained' ? 'model_ready' : result.status === 'rejected' ? 'evaluated_rejected' : result.status, progress: 100, runId: result.version, detail: result.status === 'rejected' ? 'آموزش کامل شد؛ مدل جدید ارتقا نگرفت و کاندید Demo قبلی به جمع‌آوری تجربه ادامه می‌دهد' : result.detail, error: result.status === 'failed' ? result.detail : undefined, metrics: { samples: result.samples ?? 0, ...(result.metrics ?? {}) } });
    console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_training_completed', nextAttemptAt: new Date(nextFastScalpTrainingAt).toISOString(), result }));
  } catch (error) {
    nextFastScalpTrainingAt = Date.now() + 900_000;
    console.error(JSON.stringify({ service: 'workers', event: 'fast_scalp_training_failed', error: error instanceof Error ? error.message : 'FAST_SCALP_TRAINING_ERROR' }));
    updateAgent('fast_scalp_training', { status: 'error', phase: 'failed', error: error instanceof Error ? error.message : 'FAST_SCALP_TRAINING_ERROR' });
  } finally {
    fastScalpTrainingRunning = false;
  }
}

async function trainRl(force = false): Promise<void> {
  if ((!force && !rlTrainingAutoRun()) || rlTrainingRunning || (!force && Date.now() < nextRlTrainingAt)) return;
  rlTrainingRunning = true;
  const lifecycle = createTrainingLifecycle('rl_training');
  updateAgent('unified_rl_critic', { status: 'running', phase: 'unified_shared_meta_policy_training', progress: 0, detail: 'Training exactly one resource-safe per-symbol PPO critic on the Unified M1 state' });
  updateAgent('rl_training', { status: 'running', phase: 'unified_m1_exit_aware_ppo_training', progress: 0, detail: 'آموزش PPO مشترک با state یک‌دقیقه‌ای Unified و Replay خروج‌محور آغاز شد' });
  try {
    await publishTrainingNotification(lifecycle, 'started', {
      algorithm: process.env.RL_TRAINING_ALGORITHM ?? 'ppo',
      symbols: process.env.UNIFIED_RL_TRAINING_SYMBOLS ?? process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD',
      timeframe: 'M1',
      trainSteps: Math.max(1_000, Math.min(100_000, Number.parseInt(process.env.RL_TRAINING_STEPS ?? '10000', 10) || 10_000)),
      executionAllowed: false
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'rl_training_cycle_started',
      configuredSymbols: process.env.UNIFIED_RL_TRAINING_SYMBOLS ?? process.env.TRADE_SYMBOLS ?? 'EURUSD,GBPUSD,USDJPY,XAUUSD,DJIUSD',
      timeframe: 'M1',
      policyRole: 'unified_shadow_critic',
      executionAllowed: false
    }));
    const cycle = await runUnifiedRlTrainingCycle();
    const result = cycle.results[0] ?? {
      component: 'rl_policy' as const,
      status: 'skipped' as const,
      detail: 'UNIFIED_RL_NO_ACTIVE_SYMBOLS',
      symbol: cycle.selectedSymbol ?? 'none'
    };
    const failed = result.status === 'failed';
    nextRlTrainingAt = Date.now() + (failed ? rlTrainingRetryInterval : rlTrainingInterval());
    const nextDueAt = new Date(nextRlTrainingAt).toISOString();
    const unchangedInputs = cycle.inspection?.action === 'skip_unchanged';
    updateAgent('rl_training', {
      status: result.status === 'evaluated' || result.status === 'rejected' ? 'healthy' : result.status === 'failed' ? 'error' : 'waiting',
      phase: unchangedInputs
        ? 'inputs_unchanged_next_symbol_due'
        : result.status === 'rejected' ? 'evaluated_rejected' : result.status,
      progress: unchangedInputs ? 100 : result.status === 'skipped' ? 0 : 100,
      runId: result.version,
      detail: result.status === 'rejected' ? 'آموزش PPO کامل شد؛ سیاست جدید گیت کیفیت را رد کرد و فقط exploration دمو ادامه دارد' : result.detail,
      error: result.status === 'failed' ? result.detail : undefined,
      symbols: cycle.symbols,
      metrics: {
        samples: result.samples ?? 0,
        selectedSymbol: result.symbol,
        nextSymbol: cycle.nextSymbol ?? 'none',
        nextDueAt,
        fitAction: cycle.inspection?.action ?? 'none',
        fitReason: cycle.inspection?.reason ?? 'none',
        previousFitAt: cycle.inspection?.previousFitAt ?? 'never',
        matureReplay: cycle.matureReplayBySymbol[result.symbol] ?? 0,
        eligibleMatureReplay: cycle.inspection?.eligibleReplaySamples ?? 0,
        ...(result.metrics ?? {})
      }
    });
    updateAgent('unified_rl_critic', {
      status: result.status === 'failed' ? 'error' : result.status === 'skipped' ? 'waiting' : 'healthy',
      phase: result.status === 'evaluated'
        ? 'quality_passed_shadow_feedback_pending'
        : unchangedInputs ? 'fit_inputs_unchanged' : result.status,
      detail: result.status === 'evaluated'
        ? `${result.detail}; policy opinions remain weight-zero shadow until exact-policy mature closed-trade feedback earns a bounded blend`
        : `${result.detail}; one Unified coordinator remains the only execution authority`,
      runId: result.version,
      symbols: cycle.symbols,
      metrics: {
        selectedSymbol: result.symbol,
        nextSymbol: cycle.nextSymbol ?? 'none',
        nextDueAt,
        fitAction: cycle.inspection?.action ?? 'none',
        fitReason: cycle.inspection?.reason ?? 'none',
        previousFitAt: cycle.inspection?.previousFitAt ?? 'never',
        matureReplay: cycle.matureReplayBySymbol[result.symbol] ?? 0,
        eligibleMatureReplay: cycle.inspection?.eligibleReplaySamples ?? 0,
        samples: result.samples ?? 0,
        executionAuthority: false
      }
    });
    if (result.status !== 'skipped') {
      await publishTrainingNotification(
        lifecycle,
        result.status === 'rejected' ? 'rejected' : result.status === 'failed' ? 'failed' : 'completed',
        {
          resultStatus: result.status,
          policyVersion: result.version ?? null,
          samples: result.samples ?? 0,
          metrics: result.metrics ?? {},
          detail: result.detail,
          symbol: result.symbol,
          nextSymbol: cycle.nextSymbol,
          matureReplayBySymbol: cycle.matureReplayBySymbol,
          executionAllowed: false
        }
      );
    }
    console.info(JSON.stringify({ service: 'workers', event: 'unified_rl_training_completed', nextAttemptAt: new Date(nextRlTrainingAt).toISOString(), cycle }));
  } catch (error) {
    nextRlTrainingAt = Date.now() + rlTrainingRetryInterval;
    const detail = safeTrainingDetail(error instanceof Error ? error : 'RL_TRAINING_ERROR');
    const nextDueAt = new Date(nextRlTrainingAt).toISOString();
    updateAgent('rl_training', { status: 'error', phase: 'failed', error: detail, metrics: { nextDueAt } });
    updateAgent('unified_rl_critic', { status: 'error', phase: 'training_failed', error: detail, metrics: { executionAuthority: false, nextDueAt } });
    await publishTrainingNotification(lifecycle, 'failed', { detail, executionAllowed: false });
    console.error(JSON.stringify({ service: 'workers', event: 'rl_training_failed', error: detail }));
  } finally {
    rlTrainingRunning = false;
  }
}

async function tradeRlDemo(): Promise<void> {
  if (safeDemoResetRunning || rlDemoCycleRunning || !rlDemoEnabled()) return;
  rlDemoCycleRunning = true;
  updateAgent('rl_demo_trader', { status: 'running', phase: 'm15_policy_cycle', detail: 'بررسی سیاست PPO، وضعیت پوزیشن و آخرین ویژگی‌های Forex Factory' });
  try {
    const result = await runRlDemoCycle();
    updateAgent('rl_demo_trader', {
      status: result.status === 'failed' ? 'error' : result.status === 'blocked' ? 'blocked' : result.status === 'waiting' ? 'waiting' : 'healthy',
      phase: result.status,
      detail: result.detail,
      error: result.status === 'failed' ? result.detail : undefined,
      runId: result.policyVersion,
      symbols: [process.env.RL_TRAINING_SYMBOL ?? 'EURUSD'],
      metrics: { action: result.action ?? 'none', confidence: result.confidence ?? 0, ticket: result.ticket ?? 0 }
    });
    if (result.status !== 'waiting') console.info(JSON.stringify({ service: 'workers', event: 'rl_demo_cycle', result }));
  } finally {
    rlDemoCycleRunning = false;
  }
}

async function exitFastScalp(): Promise<void> {
  if ((!fastScalpEnabled() || !legacyFastScalpShadowEnabled()) && !unifiedManagedDemoExecutionEnabled()) return;
  updateAgent('fast_scalp_exit', { status: 'running', phase: 'watching_positions', detail: 'بررسی عمر و مسیر سود پوزیشن‌های Demo مدیریت‌شده' });
  try {
    const result = await runFastScalpExitManager();
    // A successful probe clears the rate-limit state so a later outage is
    // visible immediately rather than being treated as a continuation of an
    // old failure.
    lastFastScalpExitFailureAt = 0;
    lastFastScalpExitFailureDetail = '';
    updateAgent('fast_scalp_exit', { status: 'healthy', phase: 'watching_positions', detail: result.protected ? `استاپ ${result.protected} پوزیشن روی MT5 به سمت سود تریل شد` : result.closed ? `${result.closed} پوزیشن بسته شد` : result.reconciled ? `${result.reconciled} خروج کارگزار همگام شد` : 'پوزیشن Demo آمادهٔ خروج نیست', metrics: { inspected: result.inspected, marked: result.marked, protected: result.protected, profitProtectedExits: result.profitProtectedExits, closed: result.closed, reconciled: result.reconciled, errors: result.errors } });
    if (result.protected || result.closed || result.reconciled || result.errors) console.info(JSON.stringify({ service: 'workers', event: 'fast_scalp_exit_cycle', result }));
  } catch (error) {
    const detail = error instanceof Error ? error.message : 'FAST_SCALP_EXIT_ERROR';
    const now = Date.now();
    const shouldReport = detail !== lastFastScalpExitFailureDetail
      || now - lastFastScalpExitFailureAt >= fastScalpExitFailureReportIntervalMs;
    if (shouldReport) {
      lastFastScalpExitFailureAt = now;
      lastFastScalpExitFailureDetail = detail;
      console.error(JSON.stringify({ service: 'workers', event: 'fast_scalp_exit_failed', error: detail }));
      updateAgent('fast_scalp_exit', { status: 'error', phase: 'failed', error: detail, metrics: { retryAfterSeconds: Math.ceil(fastScalpExitFailureReportIntervalMs / 1_000) } });
    }
  }
}

async function performRefreshSettingsCycle(): Promise<void> {
  try {
    const result = await refreshRuntimeSettings();
    if (appliedRuntimeRevision >= 0 && result.revision !== appliedRuntimeRevision) {
      const now = Date.now();
      // A risk/UI revision must not keep postponing learning. Shorter runtime
      // intervals may pull the next run forward; unrelated or longer changes
      // leave the already scheduled cycle intact.
      nextTrainingAt = Math.min(nextTrainingAt, now + trainingInterval());
      nextFastScalpTrainingAt = Math.min(nextFastScalpTrainingAt, now + fastScalpTrainingInterval());
      nextRlTrainingAt = Math.min(nextRlTrainingAt, now + rlTrainingInterval());
    }
    appliedRuntimeRevision = result.revision;
    const demoUnrestricted = (process.env.DEMO_UNRESTRICTED_EXECUTION_ENABLED ?? 'false').toLowerCase() === 'true'
      && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
      && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
    updateAgent('risk_guard', { status: 'healthy', phase: demoUnrestricted ? 'demo_lab_unrestricted' : 'armed', detail: demoUnrestricted ? 'Demo Lab فعال است؛ محدودیت‌های نرم فقط ثبت می‌شوند' : 'گیت ریسک آمادهٔ بررسی سیگنال بعدی است' });
    const heavyQueue = heavyResearchScheduler.checkDeadlines();
    const activeHeavyTask = heavyQueue.active;
    const queueMetrics = {
      settingsRevision: result.revision,
      runtimeSettings: result.applied,
      heavyQueuePending: heavyQueue.totals.pending,
      heavyQueueOverdue: heavyQueue.totals.overdueQueue,
      heavyRuntimeOverdue: heavyQueue.totals.overdueRuntime,
      heavyQueueCoalesced: heavyQueue.totals.coalesced,
      activeTask: activeHeavyTask?.name ?? 'none',
      activePriority: activeHeavyTask?.priority ?? -1,
      activeEnqueuedAt: activeHeavyTask?.enqueuedAt ?? 'none',
      activeStartedAt: activeHeavyTask?.startedAt ?? 'none',
      activeLastHeartbeat: activeHeavyTask?.lastHeartbeat ?? 'none',
      activeQueueAgeSeconds: Math.round((activeHeavyTask?.queueAgeMs ?? 0) / 1_000),
      activeRuntimeSeconds: Math.round((activeHeavyTask?.runtimeMs ?? 0) / 1_000),
      activeMaxRuntimeSeconds: Math.round((activeHeavyTask?.maxRuntimeMs ?? 0) / 1_000),
      oldestPendingAgeSeconds: Math.round(
        Math.max(0, ...heavyQueue.pending.map((entry) => entry.queueAgeMs)) / 1_000
      ),
      serialNoOverlap: true
    };
    updateAgent('orchestrator', activeHeavyTask
      ? {
          status: 'running',
          phase: activeHeavyTask.overdueRuntime
            ? `task_overdue_alert:${activeHeavyTask.name}`
            : `task:${activeHeavyTask.name}`,
          detail: activeHeavyTask.overdueRuntime
            ? 'Heavy task exceeded its alert threshold; the serial lane remains locked until it settles.'
            : `در حال اجرای سریالی ${activeHeavyTask.name}`,
          metrics: queueMetrics
        }
      : {
          status: heavyQueue.totals.overdueQueue > 0 ? 'waiting' : 'healthy',
          phase: heavyQueue.totals.overdueQueue > 0 ? 'queue_overdue_alert' : 'scheduled',
          detail: heavyQueue.totals.overdueQueue > 0
            ? 'یک کار پژوهشی بیش از سقف انتظار در صف مانده است'
            : 'تنظیمات Runtime همگام و صف پژوهش سنگین آماده است',
          metrics: queueMetrics
        });
  } catch (error) {
    console.error(JSON.stringify({ service: 'workers', event: 'runtime_settings_refresh_failed', error: error instanceof Error ? error.message : 'RUNTIME_SETTINGS_REFRESH_FAILED' }));
  }
}

const refreshSettingsCycle = createCoalescedAsyncTask(
  performRefreshSettingsCycle
);

async function scheduledControl(name: string, task: () => Promise<void>): Promise<void> {
  if (!serializeHeavyResearch || !isLowMemorySerializedTask(name)) {
    await scheduled(name, task);
    return;
  }
  // `control:*` has priority 0 but still cannot interrupt or overlap a live
  // heavy callback. Claiming remains inside `task`, so the DB says "running"
  // only when the action truly owns the serial lane.
  const submission = heavyResearchScheduler.submit(
    name,
    withoutSerialTaskContext(task),
    {
      priority: 0
    }
  );
  await submission.completion;
}

async function waitForSafeDemoInferenceIdle(timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (unifiedInferenceRunning || fastScalpInferenceRunning || rlDemoCycleRunning) {
    if (Date.now() >= deadline) throw new Error('SAFE_DEMO_RESET_INFERENCE_BUSY');
    await new Promise<void>((resolve) => setTimeout(resolve, 100));
  }
}

async function performPollControlActions(): Promise<void> {
  try {
    for (const action of await getPendingControlActions()) {
      await scheduledControl(`control:${action.id}`, async () => {
        // Claim only when the serialized task actually starts. Previously the
        // database switched to "running" while the task was still waiting
        // behind neural/research jobs, which produced hour-long false-running
        // actions and made crash recovery ambiguous.
        const claimed = await claimControlAction(action.id);
        if (!claimed.claimed) return;
        try {
          let actionResult: Record<string, unknown> | undefined;
          if (action.action === 'standard_training') {
            if (researchTrainingRunning) throw new Error('STANDARD_TRAINING_ALREADY_RUNNING');
            await trainResearch(true);
          } else if (action.action === 'news_language_training') {
            if (newsLanguageTrainingRunning) throw new Error('NEWS_LANGUAGE_TRAINING_ALREADY_RUNNING');
            await trainNewsLanguage(true);
          } else if (action.action === 'fast_scalp_training') {
            if (fastScalpTrainingRunning) throw new Error('FAST_SCALP_TRAINING_ALREADY_RUNNING');
            await trainFastScalp(true);
          } else if (action.action === 'rl_training') {
            if (rlTrainingRunning) throw new Error('RL_TRAINING_ALREADY_RUNNING');
            await trainRl(true);
          } else if (action.action === 'feedback_label') {
            if (modelFeedbackRunning) throw new Error('MODEL_FEEDBACK_ALREADY_RUNNING');
            await labelModelFeedback();
          } else if (action.action === 'demo_session_reset') {
            safeDemoResetRunning = true;
            try {
              await waitForSafeDemoInferenceIdle();
              actionResult = await runSafeDemoTradingReset();
            } finally {
              safeDemoResetRunning = false;
            }
            // Re-evaluate immediately, but through the ordinary market sync,
            // freshness, session, model-quality and risk gates. Existing open
            // Demo positions also receive an immediate protection/reconcile
            // pass; neither call can enable a disabled execution lane.
            await inferUnifiedMarket();
            await exitFastScalp();
            await tradeRlDemo();
            actionResult = {
              ...actionResult,
              followUp: {
                unifiedEvaluationRequested: true,
                demoExitProtectionRequested: true,
                rlDemoEvaluationRequested: rlDemoEnabled(),
                normalAdmissionGatesRetained: true
              }
            };
          } else {
            throw new Error('CONTROL_ACTION_UNSUPPORTED');
          }
          await completeControlAction(
            action.id,
            'completed',
            action.action === 'demo_session_reset'
              ? 'DEMO_SESSION_RESET_COMPLETED_GUARDS_PRESERVED'
              : 'چرخه در صف کم‌حافظه اجرا شد؛ نتیجه گیت کیفیت در وضعیت ایجنت و Training Run ثبت شده است.',
            actionResult
          );
        } catch (error) {
          await completeControlAction(action.id, 'failed', error instanceof Error ? error.message : 'CONTROL_ACTION_FAILED');
        }
      });
    }
  } catch (error) {
    console.error(JSON.stringify({ service: 'workers', event: 'control_action_poll_failed', error: error instanceof Error ? error.message : 'CONTROL_ACTION_POLL_FAILED' }));
  }
}

const pollControlActions = createCoalescedAsyncTask(
  performPollControlActions
);

function startControlPlane(): void {
  runtimeSettingsScheduler = setInterval(() => void refreshSettingsCycle(), 15_000);
  controlActionScheduler = setInterval(() => void pollControlActions(), 10_000);
  runtimeSettingsScheduler.unref?.();
  controlActionScheduler.unref?.();
  setTimeout(() => void pollControlActions(), 5_000).unref?.();
}

const fastOpportunityCensusEnabled = (): boolean =>
  enabled('FAST_OPPORTUNITY_CENSUS_ENABLED', true);

const marketGapRepairEnabled = (): boolean =>
  enabled('MARKET_DATA_GAP_REPAIR_ENABLED', true);

async function repairRecentMarketDataGaps(): Promise<void> {
  if (marketGapRepairRunning || !marketGapRepairEnabled()) return;
  const intervalSeconds = Math.max(
    21_600,
    Number.parseInt(
      process.env.MARKET_DATA_GAP_REPAIR_INTERVAL_SECONDS ?? '86400',
      10
    ) || 86_400
  );
  const previous = await readMarketGapRepairSnapshot();
  if (!marketGapRepairDue(previous, Date.now(), intervalSeconds)) return;
  marketGapRepairRunning = true;
  updateAgent('market_data_gap_repair', {
    status: 'running',
    phase: 'broker_closed_candle_coverage',
    detail: 'Auditing and idempotently repairing the bounded recent broker candle window',
    metrics: { executionAllowed: false }
  });
  try {
    const snapshot = await runMarketGapRepair();
    updateAgent('market_data_gap_repair', {
      status: snapshot.status === 'completed' ? 'healthy' : 'error',
      phase: snapshot.status,
      detail: snapshot.status === 'completed'
        ? 'Recent broker candle coverage is persisted and current'
        : snapshot.error ?? 'MARKET_DATA_GAP_REPAIR_NOT_COMPLETE',
      metrics: {
        ...snapshot.summary,
        barsPerStream: snapshot.barsPerStream,
        executionAllowed: false
      },
      ...(snapshot.error ? { error: snapshot.error } : {})
    });
  } catch (error) {
    updateAgent('market_data_gap_repair', {
      status: 'error',
      phase: 'failed',
      error: error instanceof Error ? error.message : 'MARKET_DATA_GAP_REPAIR_FAILED',
      metrics: { executionAllowed: false }
    });
  } finally {
    marketGapRepairRunning = false;
  }
}

function startMarketGapRepairScheduler(): void {
  if (marketGapRepairScheduler || !marketGapRepairEnabled()) {
    if (!marketGapRepairEnabled()) {
      updateAgent('market_data_gap_repair', {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Recent market-data gap repair is disabled',
        metrics: { executionAllowed: false }
      });
    }
    return;
  }
  updateAgent('market_data_gap_repair', {
    status: 'waiting',
    phase: 'scheduled',
    detail: 'Waiting for the next bounded broker candle coverage audit',
    metrics: { executionAllowed: false }
  });
  const pollMs = Math.max(
    3_600,
    Number.parseInt(
      process.env.MARKET_DATA_GAP_REPAIR_POLL_SECONDS ?? '3600',
      10
    ) || 3_600
  ) * 1_000;
  marketGapRepairScheduler = setInterval(
    () => void scheduled('market_data_gap_repair', repairRecentMarketDataGaps),
    pollMs
  );
  marketGapRepairScheduler.unref?.();
  setTimeout(
    () => void scheduled('market_data_gap_repair', repairRecentMarketDataGaps),
    600_000
  ).unref?.();
}

const marketDeepBackfillEnabled = (): boolean =>
  enabled('MARKET_DATA_BACKFILL_AUTO_RUN', true);

async function crawlMarketDeepBackfillSlice(): Promise<void> {
  if (marketDeepBackfillRunning || !marketDeepBackfillEnabled()) return;
  marketDeepBackfillRunning = true;
  updateAgent('market_data_deep_backfill', {
    status: 'running',
    phase: 'resuming_bounded_broker_history_slice',
    detail: 'Persisting a small backward MT5 history slice with a durable cursor and disk guard.',
    metrics: {
      maxPagesThisSlice: marketDataDeepBackfillMaxPagesPerCycle(),
      boundedMemory: true,
      idempotentUpsert: true,
      executionAllowed: false
    }
  });
  try {
    const result = await runMarketDataDeepBackfillSlice({
      maxPages: marketDataDeepBackfillMaxPagesPerCycle(),
      onCheckpoint: (snapshot) => {
        updateAgent('market_data_deep_backfill', {
          status: snapshot.status === 'blocked' ? 'waiting' : 'running',
          phase: snapshot.status === 'complete'
            ? 'complete'
            : snapshot.status === 'blocked'
              ? 'disk_guard_blocked'
              : 'checkpointed_partial',
          progress: snapshot.summary.streams > 0
            ? Number((100 * snapshot.summary.completedStreams / snapshot.summary.streams).toFixed(2))
            : 100,
          runId: snapshot.runId,
          symbols: snapshot.config.symbols,
          detail: snapshot.status === 'complete'
            ? 'Configured deep broker history is durable; daily recent-gap repair now maintains the tail.'
            : 'The exact page/timestamp cursor is durable; a later bounded data-foundation slice resumes it.',
          metrics: {
            ...snapshot.summary,
            executionAllowed: false,
            boundedMemory: true,
            idempotentUpsert: true
          }
        });
      }
    });
    const snapshot = result.snapshot;
    updateAgent('market_data_deep_backfill', {
      status: result.outcome === 'blocked'
        ? 'waiting'
        : snapshot?.status === 'failed'
          ? 'error'
          : 'healthy',
      phase: result.outcome === 'locked'
        ? 'another_backfill_holds_lock'
        : result.outcome === 'not_due'
          ? 'complete_not_due'
          : result.outcome === 'blocked'
            ? 'disk_guard_blocked'
            : snapshot?.status === 'complete'
              ? 'complete'
              : 'checkpointed_partial',
      progress: snapshot && snapshot.summary.streams > 0
        ? Number((100 * snapshot.summary.completedStreams / snapshot.summary.streams).toFixed(2))
        : 0,
      runId: snapshot?.runId ?? '',
      symbols: snapshot?.config.symbols ?? [],
      detail: result.outcome === 'locked'
        ? 'A manual or scheduled deep backfill already owns the durable lock.'
        : result.outcome === 'not_due'
          ? 'Deep history already reached every configured symbol/timeframe target.'
          : result.outcome === 'blocked'
            ? 'Disk guard stopped writes; the same cursor will resume after free space recovers.'
            : 'This low-pressure slice finished without order authority.',
      metrics: {
        ...(snapshot?.summary ?? {}),
        pagesProcessedThisSlice: result.pagesProcessed,
        featureRebuildsThisSlice: result.featureRebuilds,
        executionAllowed: false,
        boundedMemory: true,
        idempotentUpsert: true
      },
      ...(snapshot?.lastError?.message
        ? { error: snapshot.lastError.message }
        : {})
    });
  } catch (error) {
    updateAgent('market_data_deep_backfill', {
      status: 'error',
      phase: 'failed_checkpoint_preserved',
      detail: 'The last atomic page cursor remains durable and will be retried.',
      error: error instanceof Error
        ? error.message
        : 'MARKET_DATA_DEEP_BACKFILL_FAILED',
      metrics: {
        partialSnapshotPreserved: true,
        executionAllowed: false,
        boundedMemory: true,
        idempotentUpsert: true
      }
    });
  } finally {
    marketDeepBackfillRunning = false;
  }
}

function startMarketDeepBackfillScheduler(): void {
  if (marketDeepBackfillScheduler || !marketDeepBackfillEnabled()) {
    if (!marketDeepBackfillEnabled()) {
      updateAgent('market_data_deep_backfill', {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Automatic deep market-data backfill is disabled.',
        metrics: { executionAllowed: false }
      });
    }
    return;
  }
  if (!serializeHeavyResearch) {
    updateAgent('market_data_deep_backfill', {
      status: 'disabled',
      phase: 'requires_serial_heavy_lane',
      detail: 'Automatic deep backfill requires SERIALIZE_HEAVY_RESEARCH=true.',
      metrics: { executionAllowed: false }
    });
    return;
  }
  const pollMs = marketDataDeepBackfillPollSeconds() * 1_000;
  updateAgent('market_data_deep_backfill', {
    status: 'waiting',
    phase: 'scheduled_bounded_data_foundation_slice',
    detail: 'Waiting for a bounded, resumable deep-history slice in the single heavy lane.',
    metrics: {
      maxPagesPerSlice: marketDataDeepBackfillMaxPagesPerCycle(),
      pollSeconds: pollMs / 1_000,
      executionAllowed: false
    }
  });
  marketDeepBackfillScheduler = setInterval(
    () => void scheduled('market_data_deep_backfill', crawlMarketDeepBackfillSlice),
    pollMs
  );
  marketDeepBackfillScheduler.unref?.();
  // Collectors and live inference get their startup windows first. The slice
  // is bounded, but its history foundation must not starve behind repeated
  // model fits because every per-symbol learner depends on this coverage.
  setTimeout(
    () => void scheduled('market_data_deep_backfill', crawlMarketDeepBackfillSlice),
    1_200_000
  ).unref?.();
}

async function crawlFastOpportunityCensusSlice(): Promise<void> {
  if (fastOpportunityCensusRunning || !fastOpportunityCensusEnabled()) return;
  fastOpportunityCensusRunning = true;
  const symbols = fastOpportunityCensusSymbols();
  let lastHeartbeatPage = -1;
  updateAgent('historical_fast_opportunity_census', {
    status: 'running',
    phase: 'resuming_point_in_time_crawl',
    progress: 0,
    symbols,
    detail: 'Crawling a bounded historical page slice with one fixed asOf watermark; research only.',
    metrics: {
      maxPagesThisSlice: fastOpportunityCensusMaxPagesPerScheduledCycle(),
      boundedMemory: true,
      rawRowsPersisted: false,
      executionAllowed: false
    }
  });
  try {
    const result = await runFastOpportunityCensus({
      maxPages: fastOpportunityCensusMaxPagesPerScheduledCycle(),
      onCheckpoint: (snapshot) => {
        if (snapshot.coverage.pages === lastHeartbeatPage) return;
        lastHeartbeatPage = snapshot.coverage.pages;
        updateAgent('historical_fast_opportunity_census', {
          status: 'running',
          phase: snapshot.status === 'complete'
            ? 'final_checkpoint'
            : 'checkpointed_partial_crawl',
          progress: snapshot.progress.exactCompletedSymbolPercent,
          runId: snapshot.asOf,
          symbols: snapshot.config.symbols,
          detail: snapshot.status === 'complete'
            ? 'Historical fast-opportunity census completed at the immutable asOf watermark.'
            : 'Partial snapshot is durable; the next bounded slice will resume from the exact exclusive cursor.',
          metrics: {
            pages: snapshot.coverage.pages,
            scannedCandidates: snapshot.coverage.scannedCandidates,
            acceptedRows: snapshot.coverage.acceptedRows,
            completedSymbols: snapshot.progress.completedSymbols,
            totalSymbols: snapshot.progress.totalSymbols,
            coverageComplete: snapshot.coverage.complete,
            pointInTime: true,
            rawRowsPersisted: false,
            executionAllowed: false
          }
        });
        console.info(JSON.stringify({
          service: 'workers',
          event: 'fast_opportunity_census_checkpoint',
          status: snapshot.status,
          asOf: snapshot.asOf,
          pages: snapshot.coverage.pages,
          scannedCandidates: snapshot.coverage.scannedCandidates,
          acceptedRows: snapshot.coverage.acceptedRows,
          completedSymbols: snapshot.progress.completedSymbols,
          totalSymbols: snapshot.progress.totalSymbols
        }));
      }
    });
    const snapshot = result.snapshot;
    updateAgent('historical_fast_opportunity_census', {
      status: result.outcome === 'locked' ? 'waiting' : 'healthy',
      phase: result.outcome === 'locked'
        ? 'another_crawler_holds_lock'
        : result.outcome === 'not_due'
          ? 'complete_not_due'
          : snapshot?.status === 'complete'
            ? 'complete'
            : 'checkpointed_partial',
      progress: snapshot?.progress.exactCompletedSymbolPercent ?? 0,
      runId: snapshot?.asOf ?? '',
      symbols: snapshot?.config.symbols ?? symbols,
      detail: result.outcome === 'locked'
        ? 'A manual/full or scheduled census already owns the durable lock.'
        : snapshot?.status === 'complete'
          ? 'The current immutable census is complete; the next refresh is due after its daily interval.'
          : 'This low-pressure slice finished; exact cursors and aggregates are durable for resume.',
      metrics: {
        pagesProcessedThisSlice: result.pagesProcessed,
        pages: snapshot?.coverage.pages ?? 0,
        scannedCandidates: snapshot?.coverage.scannedCandidates ?? 0,
        acceptedRows: snapshot?.coverage.acceptedRows ?? 0,
        completedSymbols: snapshot?.progress.completedSymbols ?? 0,
        totalSymbols: snapshot?.progress.totalSymbols ?? symbols.length,
        coverageComplete: snapshot?.coverage.complete ?? false,
        boundedMemory: true,
        rawRowsPersisted: false,
        executionAllowed: false
      }
    });
    console.info(JSON.stringify({
      service: 'workers',
      event: 'fast_opportunity_census_slice_finished',
      outcome: result.outcome,
      pagesProcessed: result.pagesProcessed,
      snapshotPath: result.snapshotPath,
      status: snapshot?.status ?? null,
      asOf: snapshot?.asOf ?? null
    }));
  } catch (error) {
    const message = error instanceof Error
      ? error.message
      : 'FAST_OPPORTUNITY_CENSUS_FAILED';
    updateAgent('historical_fast_opportunity_census', {
      status: 'error',
      phase: 'partial_checkpoint_preserved',
      detail: 'The page failed; the last atomic partial checkpoint remains resumable.',
      error: message,
      symbols,
      metrics: {
        boundedMemory: true,
        partialSnapshotPreserved: true,
        rawRowsPersisted: false,
        executionAllowed: false
      }
    });
    console.error(JSON.stringify({
      service: 'workers',
      event: 'fast_opportunity_census_slice_failed',
      error: message
    }));
  } finally {
    fastOpportunityCensusRunning = false;
  }
}

function startFastOpportunityCensusScheduler(): void {
  if (fastOpportunityCensusScheduler || !fastOpportunityCensusEnabled()) {
    if (!fastOpportunityCensusEnabled()) {
      updateAgent('historical_fast_opportunity_census', {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Historical fast-opportunity census is disabled by configuration.',
        metrics: { executionAllowed: false }
      });
    }
    return;
  }
  const pollMs = Math.max(
    300,
    Number.parseInt(
      process.env.FAST_OPPORTUNITY_CENSUS_SCHEDULER_POLL_SECONDS ?? '300',
      10
    ) || 300
  ) * 1_000;
  updateAgent('historical_fast_opportunity_census', {
    status: 'waiting',
    phase: 'scheduled',
    detail: 'A low-pressure, bounded census slice is scheduled; raw historical rows are never retained.',
    symbols: fastOpportunityCensusSymbols(),
    metrics: {
      maxPagesPerSlice: fastOpportunityCensusMaxPagesPerScheduledCycle(),
      pollSeconds: pollMs / 1_000,
      executionAllowed: false
    }
  });
  fastOpportunityCensusScheduler = setInterval(
    () => void scheduled('fast_opportunity_census', crawlFastOpportunityCensusSlice),
    pollMs
  );
  fastOpportunityCensusScheduler.unref?.();
  // Let collectors and live inference become healthy first. The slice enters
  // the shared heavy-research queue and cannot overlap a dataset build.
  setTimeout(
    () => void scheduled('fast_opportunity_census', crawlFastOpportunityCensusSlice),
    180_000
  ).unref?.();
}

function startSequenceTrainingScheduler(): void {
  if (sequenceTrainingScheduler || !sequenceTrainingAutoRun()) return;
  // Polling is deliberately lightweight: one family enters the serialized
  // research queue per tick. Independent checkpoints/interval gates make a
  // due lane train and an unchanged lane return quickly, without a monolithic
  // TabM -> TCN -> PatchTST -> SSM task starving all other learners.
  sequenceTrainingScheduler = setInterval(
    () => scheduleNextNeuralResearchLane(false),
    300_000
  );
  sequenceTrainingScheduler.unref?.();
  setTimeout(
    () => scheduleNextNeuralResearchLane(false),
    neuralResearchStartupDelayMilliseconds()
  ).unref?.();
}

function startFoundationHistoricalEvaluationScheduler(): void {
  if (
    foundationHistoricalEvaluationScheduler
    || !foundationHistoricalEvaluationAutoRun()
  ) return;
  updateAgent('foundation_historical_evaluation', {
    status: 'waiting',
    phase: 'scheduled',
    detail: 'Waiting for a serialized historical rolling-origin Foundation evaluation',
    metrics: { executionAllowed: false, promotionEvidence: false }
  });
  foundationHistoricalEvaluationScheduler = setInterval(
    () => void scheduled(
      'foundation_historical_evaluation',
      evaluateFoundationHistory
    ),
    foundationHistoricalEvaluationInterval
  );
  foundationHistoricalEvaluationScheduler.unref?.();
  // Live collectors and current-model inference receive startup priority.
  setTimeout(
    () => void scheduled(
      'foundation_historical_evaluation',
      evaluateFoundationHistory
    ),
    900_000
  ).unref?.();
}

async function bootstrapWorkers(): Promise<void> {
  await refreshSettingsCycle();
  startControlPlane();
  startMarketGapRepairScheduler();
  startMarketDeepBackfillScheduler();
  startFastOpportunityCensusScheduler();
  startSpecialistShadowScheduler();
  startFoundationHistoricalEvaluationScheduler();
  startLearningCanaryAnalysisScheduler();
  startMomentumThesisExitShadowScheduler();
  if (trainingAutoRun() && !trainingRunOnStart()) nextTrainingAt = Date.now() + trainingInterval();
  if (legacyFastScalpTrainingEnabled() && fastScalpTrainingAutoRun() && !fastScalpTrainingRunOnStart()) nextFastScalpTrainingAt = Date.now() + fastScalpTrainingInterval();
  if (rlResearchAutoRun()) {
    const startupDueAt = Date.now() + (rlTrainingRunOnStart()
      ? 240_000
      : rlTrainingInterval());
    if (!rlTrainingRunOnStart()) nextRlTrainingAt = startupDueAt;
    updateAgent('rl_training', {
      status: 'waiting',
      phase: rlTrainingRunOnStart()
        ? 'startup_input_check_queued'
        : 'scheduled_input_check',
      detail: 'RL will fit only when the exact M1 dataset, eligible mature Demo replay, or training configuration changed.',
      metrics: {
        nextDueAt: new Date(startupDueAt).toISOString(),
        unchangedLockedHoldoutRefitBlocked: true
      }
    });
  }
  if (inlineMode) {
    console.info(JSON.stringify({ service: 'workers', event: 'started_inline_mode', reason: 'QUEUE_MODE=inline', marketDataEnabled: process.env.MARKET_DATA_SYNC_ENABLED !== 'false', trainingAutoRun: trainingAutoRun(), trainingRunOnStart: trainingRunOnStart(), foundationAutoRun, lowMemoryMode, serializeHeavyResearch, inferenceRunOnStart }));
    if (lowMemoryMode) {
      await scheduled('news_collect', collect);
      await scheduled('economic_calendar_collect', collectCalendar);
      // Historical tick catch-up can take several minutes after an outage.
      // Do not hold back the Unified/exit/control schedulers while that
      // durable backlog drains; inference remains fail-closed on freshness and
      // can use the already persisted current candle state when available.
      void scheduled('market_sync', syncMarket);
    } else {
      void collect();
      void collectCalendar();
      void syncMarket();
    }
    if (trainingRunOnStart()) void scheduled('research_training', trainResearch);
    newsScheduler = setInterval(() => void scheduled('news_collect', collect), newsInterval);
    calendarScheduler = setInterval(
      () => void scheduled('economic_calendar_collect', collectCalendar),
      calendarInterval
    );
    if (newsLanguageTrainingAutoRun()) {
      newsLanguageTrainingScheduler = setInterval(
        () => void scheduled('news_language_training', trainNewsLanguage),
        newsLanguageTrainingInterval()
      );
      if (newsLanguageTrainingRunOnStart()) {
        setTimeout(
          () => void scheduled('news_language_training', trainNewsLanguage),
          15_000
        );
      }
    }
    marketScheduler = setInterval(() => void scheduled('market_sync', syncMarket), marketInterval);
    if (trainingAutoRun()) trainingScheduler = setInterval(
      () => void scheduled('research_training', trainResearch),
      trainingSchedulePollInterval
    );
    startSequenceTrainingScheduler();
    if (legacyShadowInferenceEnabled()) inferenceScheduler = setInterval(() => void scheduled('model_inference', inferModel), inferenceInterval);
    unifiedInferenceScheduler = setInterval(() => void scheduled('unified_market_inference', inferUnifiedMarket), unifiedInferenceInterval);
    feedbackScheduler = setInterval(() => void scheduled('model_feedback', labelModelFeedback), feedbackInterval);
    if (exitPolicyTrainingAutoRun()) {
      exitPolicyTrainingScheduler = setInterval(
        () => void scheduled('exit_policy_training', trainExitPolicy),
        Math.min(exitPolicyTrainingInterval, 300_000)
      );
      setTimeout(
        () => void scheduled('exit_policy_training', trainExitPolicy),
        45_000
      ).unref?.();
    }
    if (foundationAutoRun) {
      foundationScheduler = setInterval(() => void scheduled('foundation_inference', inferFoundation), foundationInterval);
      setTimeout(() => void scheduled('foundation_inference', inferFoundation), 120_000);
    }
    setTimeout(() => void scheduled('model_feedback', labelModelFeedback), 30_000);
    if (legacyShadowInferenceEnabled() && inferenceRunOnStart) setTimeout(() => void scheduled('model_inference', inferModel), 90_000);
    setTimeout(() => void scheduled('unified_market_inference', inferUnifiedMarket), 60_000);
    if (fastScalpEnabled() && legacyFastScalpShadowEnabled()) {
      fastScalpScheduler = setInterval(() => void inferFastScalp(), fastScalpInterval);
      if (legacyFastScalpTrainingEnabled() && fastScalpTrainingAutoRun()) fastScalpTrainingScheduler = setInterval(() => void scheduled('fast_scalp_training', trainFastScalp), 300_000);
      if (legacyFastScalpTrainingEnabled() && fastScalpTrainingRunOnStart()) setTimeout(() => void scheduled('fast_scalp_training', trainFastScalp), 120_000);
      setTimeout(() => void inferFastScalp(), 15_000);
    }
    if ((fastScalpEnabled() && legacyFastScalpShadowEnabled()) || unifiedManagedDemoExecutionEnabled()) {
      fastScalpExitScheduler = setInterval(() => void exitFastScalp(), fastScalpExitInterval);
      setTimeout(() => void exitFastScalp(), 5_000);
    }
    if (rlResearchAutoRun()) rlTrainingScheduler = setInterval(() => void scheduled('rl_training', trainRl), Math.min(rlTrainingRetryInterval, 300_000));
    if (rlResearchAutoRun() && rlTrainingRunOnStart()) setTimeout(() => void scheduled('rl_training', trainRl), 240_000);
    if (rlDemoEnabled()) {
      rlDemoScheduler = setInterval(() => void scheduled('rl_demo_trader', tradeRlDemo), rlDemoInterval);
      setTimeout(() => void scheduled('rl_demo_trader', tradeRlDemo), 45_000);
    }
    return;
  }

  const { queueNames, queues, startWorker } = await import('./queues');
  const workers = queueNames.map(startWorker);
  console.info(JSON.stringify({ service: 'workers', event: 'started', queues: queueNames }));
  const enqueue = async (): Promise<void> => {
    try {
      const bucket = Math.floor(Date.now() / newsInterval);
      await queues['news-collect'].add('collect-news', {}, { jobId: `news-collect-${bucket}` });
    } catch (error) {
      console.error(JSON.stringify({ service: 'workers', event: 'news_collect_enqueue_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' }));
    }
  };
  await enqueue();
  void scheduled('economic_calendar_collect', collectCalendar);
  void scheduled('market_sync', syncMarket);
  if (trainingRunOnStart()) void scheduled('research_training', trainResearch);
  newsScheduler = setInterval(() => void enqueue(), newsInterval);
  calendarScheduler = setInterval(
    () => void scheduled('economic_calendar_collect', collectCalendar),
    calendarInterval
  );
  if (newsLanguageTrainingAutoRun()) {
    newsLanguageTrainingScheduler = setInterval(
      () => void scheduled('news_language_training', trainNewsLanguage),
      newsLanguageTrainingInterval()
    );
    if (newsLanguageTrainingRunOnStart()) {
      setTimeout(
        () => void scheduled('news_language_training', trainNewsLanguage),
        15_000
      );
    }
  }
  marketScheduler = setInterval(() => void scheduled('market_sync', syncMarket), marketInterval);
  if (trainingAutoRun()) trainingScheduler = setInterval(
    () => void scheduled('research_training', trainResearch),
    trainingSchedulePollInterval
  );
  startSequenceTrainingScheduler();
  if (legacyShadowInferenceEnabled()) inferenceScheduler = setInterval(() => void scheduled('model_inference', inferModel), inferenceInterval);
  unifiedInferenceScheduler = setInterval(() => void scheduled('unified_market_inference', inferUnifiedMarket), unifiedInferenceInterval);
  feedbackScheduler = setInterval(() => void scheduled('model_feedback', labelModelFeedback), feedbackInterval);
  if (exitPolicyTrainingAutoRun()) {
    exitPolicyTrainingScheduler = setInterval(
      () => void scheduled('exit_policy_training', trainExitPolicy),
      Math.min(exitPolicyTrainingInterval, 300_000)
    );
    setTimeout(
      () => void scheduled('exit_policy_training', trainExitPolicy),
      45_000
    ).unref?.();
  }
  if (foundationAutoRun) {
    foundationScheduler = setInterval(() => void scheduled('foundation_inference', inferFoundation), foundationInterval);
    setTimeout(() => void scheduled('foundation_inference', inferFoundation), 120_000);
  }
  setTimeout(() => void scheduled('model_feedback', labelModelFeedback), 30_000);
  if (legacyShadowInferenceEnabled() && inferenceRunOnStart) setTimeout(() => void scheduled('model_inference', inferModel), 90_000);
  setTimeout(() => void scheduled('unified_market_inference', inferUnifiedMarket), 60_000);
  if (fastScalpEnabled() && legacyFastScalpShadowEnabled()) {
    fastScalpScheduler = setInterval(() => void inferFastScalp(), fastScalpInterval);
    if (legacyFastScalpTrainingEnabled() && fastScalpTrainingAutoRun()) fastScalpTrainingScheduler = setInterval(() => void scheduled('fast_scalp_training', trainFastScalp), 300_000);
    if (legacyFastScalpTrainingEnabled() && fastScalpTrainingRunOnStart()) setTimeout(() => void scheduled('fast_scalp_training', trainFastScalp), 120_000);
    setTimeout(() => void inferFastScalp(), 15_000);
  }
  if ((fastScalpEnabled() && legacyFastScalpShadowEnabled()) || unifiedManagedDemoExecutionEnabled()) {
    fastScalpExitScheduler = setInterval(() => void exitFastScalp(), fastScalpExitInterval);
    setTimeout(() => void exitFastScalp(), 5_000);
  }
  if (rlResearchAutoRun()) rlTrainingScheduler = setInterval(() => void scheduled('rl_training', trainRl), Math.min(rlTrainingRetryInterval, 300_000));
  if (rlResearchAutoRun() && rlTrainingRunOnStart()) setTimeout(() => void scheduled('rl_training', trainRl), 240_000);
  if (rlDemoEnabled()) {
    rlDemoScheduler = setInterval(() => void scheduled('rl_demo_trader', tradeRlDemo), rlDemoInterval);
    setTimeout(() => void scheduled('rl_demo_trader', tradeRlDemo), 45_000);
  }
  closeWorkers = async () => { await Promise.all(workers.map((worker) => worker.close())); };
}

async function shutdown(): Promise<void> {
  if (newsScheduler) clearInterval(newsScheduler);
  if (calendarScheduler) clearInterval(calendarScheduler);
  if (newsLanguageTrainingScheduler) clearInterval(newsLanguageTrainingScheduler);
  if (marketScheduler) clearInterval(marketScheduler);
  if (trainingScheduler) clearInterval(trainingScheduler);
  if (sequenceTrainingScheduler) clearInterval(sequenceTrainingScheduler);
  if (marketGapRepairScheduler) clearInterval(marketGapRepairScheduler);
  if (marketDeepBackfillScheduler) clearInterval(marketDeepBackfillScheduler);
  if (fastOpportunityCensusScheduler) clearInterval(fastOpportunityCensusScheduler);
  if (inferenceScheduler) clearInterval(inferenceScheduler);
  if (unifiedInferenceScheduler) clearInterval(unifiedInferenceScheduler);
  if (feedbackScheduler) clearInterval(feedbackScheduler);
  if (learningCanaryAnalysisScheduler) clearInterval(learningCanaryAnalysisScheduler);
  if (momentumThesisExitShadowScheduler) clearInterval(momentumThesisExitShadowScheduler);
  if (exitPolicyTrainingScheduler) clearInterval(exitPolicyTrainingScheduler);
  if (foundationScheduler) clearInterval(foundationScheduler);
  if (foundationHistoricalEvaluationScheduler) clearInterval(foundationHistoricalEvaluationScheduler);
  if (specialistShadowScheduler) clearInterval(specialistShadowScheduler);
  if (fastScalpScheduler) clearInterval(fastScalpScheduler);
  if (fastScalpExitScheduler) clearInterval(fastScalpExitScheduler);
  if (fastScalpTrainingScheduler) clearInterval(fastScalpTrainingScheduler);
  if (rlTrainingScheduler) clearInterval(rlTrainingScheduler);
  if (rlDemoScheduler) clearInterval(rlDemoScheduler);
  if (runtimeSettingsScheduler) clearInterval(runtimeSettingsScheduler);
  if (controlActionScheduler) clearInterval(controlActionScheduler);
  await closeWorkers?.();
  updateAgent('orchestrator', { status: 'offline', phase: 'shutdown', detail: 'Worker در حال خاموش‌شدن است' });
  await flushAgentHeartbeats();
  await stopAgentHeartbeat();
  process.exit(0);
}

process.on('SIGINT', () => void shutdown());
process.on('SIGTERM', () => void shutdown());
void bootstrapWorkers().catch((error: unknown) => { console.error(JSON.stringify({ service: 'workers', event: 'startup_failed', error: error instanceof Error ? error.message : 'UNKNOWN_ERROR' })); process.exit(1); });
