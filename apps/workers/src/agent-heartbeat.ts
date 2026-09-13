export type AgentUpdate = {
  agentId: string;
  status?: 'offline' | 'idle' | 'running' | 'waiting' | 'healthy' | 'blocked' | 'error' | 'disabled';
  phase?: string;
  detail?: string;
  error?: string;
  progress?: number;
  runId?: string;
  pid?: number;
  symbols?: string[];
  metrics?: Record<string, string | number | boolean>;
};

const apiBase = (): string => (process.env.API_URL ?? 'http://localhost:4000').replace(/\/$/, '');
const secret = (): string => process.env.API_INTERNAL_SECRET ?? 'change_me_internal_secret_please_change';
// Keep the latest snapshot for each agent.  We resend snapshots instead of
// deleting them after a flush so an idle agent remains visibly alive in the
// control room (the API marks it stale only after a real worker outage).
const latest = new Map<string, AgentUpdate>();
let timer: NodeJS.Timeout | undefined;
let flushing = false;

export function mergeAgentUpdate(
  previous: AgentUpdate | undefined,
  agentId: string,
  update: Omit<AgentUpdate, 'agentId'> = {},
  pid = process.pid
): AgentUpdate {
  const prior = previous ?? { agentId };
  const next = {
    ...prior,
    ...update,
    agentId,
    pid: update.pid ?? prior.pid ?? pid
  };
  const enteringNewRun = update.status === 'running'
    && prior.status !== 'running';
  // Terminal metrics describe one lifecycle run, not the lifetime of the
  // agent. Without an explicit reset a later process-level failure can be
  // displayed beside the previous run's successful counters (for example
  // status=error with predicted=4 and failed=0).
  if (
    update.metrics === undefined
    && (enteringNewRun || update.status === 'error')
  ) next.metrics = {};
  if (enteringNewRun && update.runId === undefined) next.runId = '';
  // Send an explicit empty value after recovery. Leaving `error` undefined
  // causes JSON serialization to omit the field and the API keeps showing a
  // stale historical failure even though the agent is healthy again.
  if (update.status && update.status !== 'error' && update.error === undefined) {
    next.error = '';
  }
  if (update.status === 'error' && update.detail === undefined && update.error) {
    next.detail = update.error;
  }
  return next;
}

export function updateAgent(agentId: string, update: Omit<AgentUpdate, 'agentId'> = {}): void {
  latest.set(agentId, mergeAgentUpdate(latest.get(agentId), agentId, update));
}

async function send(update: AgentUpdate): Promise<void> {
  try {
    await fetch(`${apiBase()}/v1/agents/heartbeat`, {
      method: 'POST', headers: { 'content-type': 'application/json', 'x-internal-secret': secret() },
      body: JSON.stringify(update), signal: AbortSignal.timeout(4_000)
    });
  } catch {
    // Telemetry must never stop trading/inference when the API is restarting.
  }
}

export async function flushAgentHeartbeats(): Promise<void> {
  if (flushing || latest.size === 0) return;
  flushing = true;
  const batch = [...latest.values()];
  try { await Promise.all(batch.map(send)); } finally { flushing = false; }
}

export function startAgentHeartbeat(): void {
  if (timer) return;
  const newsLanguageEnabled = (
    process.env.NEWS_LANGUAGE_TRAINING_AUTO_RUN ?? 'true'
  ).toLowerCase() === 'true';
  updateAgent('news_language_training', newsLanguageEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled',
        detail: 'آموزش MiniLM چندزبانه با معلم مستقل و آزمون زمانی زمان‌بندی شده است'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'آموزش مدل زبان اخبار در تنظیمات غیرفعال است'
      });
  updateAgent('orchestrator', { status: 'running', phase: 'bootstrap', detail: 'Worker در حال راه‌اندازی است' });
  updateAgent('fast_scalp_inference', { status: 'waiting', phase: 'waiting_for_model', detail: 'در انتظار مدل تأییدشده یا کاندید محدود Demo' });
  updateAgent('fast_scalp_training', { status: 'waiting', phase: 'scheduled', detail: 'آموزش cost-aware در صف کم‌حافظه است' });
  updateAgent('unified_market_training', { status: 'waiting', phase: 'scheduled', detail: 'آموزش shadow چندافقی با state مشترک M1/M5/M15/H1 در صف است' });
  const impulsePrecursorEnabled = (
    process.env.IMPULSE_PRECURSOR_TRAINING_ENABLED ?? 'true'
  ).toLowerCase() === 'true';
  updateAgent('impulse_precursor_learning', impulsePrecursorEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled',
        detail: 'Stage A فرصت هزینه‌آگاه پنج‌دقیقه‌ای، فقط در حالت Research Shadow زمان‌بندی شده است'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'یادگیری Stage A فرصت در تنظیمات غیرفعال است'
      });
  const neuralChallengerEnabled = (process.env.UNIFIED_NEURAL_CHALLENGER_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_neural_challenger', neuralChallengerEnabled
    ? { status: 'waiting', phase: 'scheduled', detail: 'Challenger عصبی TabM در حالت Research Shadow زمان‌بندی شده است' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'Challenger عصبی TabM در تنظیمات غیرفعال است' });
  const neuralInferenceEnabled = (process.env.UNIFIED_NEURAL_CHALLENGER_INFERENCE_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_neural_inference', neuralInferenceEnabled
    ? {
        status: 'waiting',
        phase: 'waiting_for_candidate_bundle',
        detail: 'TabM shadow inference is ready to record exact first-passage feedback; execution weight is zero',
        metrics: { effectiveDecisionWeight: 0, executionAllowed: false }
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'TabM research inference is disabled',
        metrics: { effectiveDecisionWeight: 0, executionAllowed: false }
      });
  const sequenceChallengerEnabled = (process.env.UNIFIED_TCN_CHALLENGER_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_sequence_challenger', sequenceChallengerEnabled
    ? { status: 'waiting', phase: 'scheduled', detail: 'Temporal CNN با توالی‌های دقیق ۶۴ مرحله‌ای در صف Research Shadow است' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'Temporal CNN challenger در تنظیمات غیرفعال است' });
  const sequenceInferenceEnabled = (process.env.UNIFIED_TCN_CHALLENGER_INFERENCE_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_sequence_inference', sequenceInferenceEnabled
    ? { status: 'waiting', phase: 'waiting_for_candidate_bundle', detail: 'Inference توالی TCN فقط برای ثبت بازخورد پژوهشی آماده است' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'Inference توالی TCN در تنظیمات غیرفعال است' });
  updateAgent('unified_market_inference', { status: 'waiting', phase: 'waiting_for_approved_bundle', detail: 'هماهنگ‌کننده shadow منتظر headهای تأییدشده ۵/۱۵/۳۰ دقیقه است' });
  updateAgent('fast_scalp_exit', { status: 'healthy', phase: 'watching_positions', detail: 'مدیر خروج آماده است' });
  updateAgent('market_sync', { status: 'waiting', phase: 'scheduled', detail: 'همگام‌سازی بعدی بازار زمان‌بندی شده است' });
  updateAgent('news_collector', { status: 'waiting', phase: 'scheduled', detail: 'چرخهٔ بعدی منابع خبری زمان‌بندی شده است' });
  updateAgent('economic_calendar', { status: 'waiting', phase: 'scheduled', detail: 'چرخهٔ مستقل بعدی تقویم اقتصادی زمان‌بندی شده است' });
  updateAgent('technical_inference', { status: 'waiting', phase: 'scheduled', detail: 'مدل تکنیکال در انتظار چرخهٔ بعدی inference است' });
  updateAgent('model_feedback', { status: 'waiting', phase: 'scheduled', detail: 'برچسب‌گذاری پیش‌بینی‌های بالغ‌شده زمان‌بندی شده است' });
  updateAgent('unified_rl_critic', { status: 'waiting', phase: 'waiting_for_compatible_policy', detail: 'Shared RL meta-policy is part of the Unified coordinator; it has no independent execution authority', metrics: { executionAuthority: false } });
  updateAgent('entry_quality_shadow_challenger', {
    status: 'waiting',
    phase: 'scheduled_paired_research',
    detail: 'Per-symbol/session entry timing arms await exact decision-key replay under locked research gates.',
    metrics: {
      executionAllowed: false,
      orderAuthority: false,
      riskAuthority: false,
      directionAuthority: false,
      automaticWeightMutation: false,
      demoTradeReductionAllowed: false,
      highFrequencyExperienceLaneUnchanged: true
    }
  });
  updateAgent('momentum_thesis_exit_shadow', {
    status: 'waiting',
    phase: 'scheduled_read_only_poll',
    detail: 'Counterfactual hold/tighten/close evidence polling is scheduled with no position authority.',
    metrics: { executionAllowed: false, automaticActivationAllowed: false }
  });
  updateAgent('trade_path_quality_shadow', {
    status: 'waiting',
    phase: 'waiting_for_mature_path_evidence',
    detail: 'Mature MFE/MAE and ordered path observations are scheduled for research-only grind classification.',
    metrics: {
      executionAllowed: false,
      orderAuthority: false,
      directionAuthority: false,
      automaticActivationAllowed: false
    }
  });
  updateAgent('past_trade_memory_shadow', {
    status: 'waiting',
    phase: 'waiting_for_mature_trade_memory',
    detail: 'Bounded per-symbol/session memory awaits causally mature closed-trade outcomes.',
    metrics: {
      executionAllowed: false,
      orderAuthority: false,
      directionAuthority: false,
      automaticWeightMutation: false
    }
  });
  const exitPolicyLearningEnabled = (
    process.env.EXIT_POLICY_TRAINING_ENABLED ?? 'true'
  ).toLowerCase() === 'true'
    && (
      process.env.EXIT_POLICY_TRAINING_AUTO_RUN ?? 'true'
    ).toLowerCase() === 'true';
  updateAgent('exit_policy_learning', exitPolicyLearningEnabled
    ? {
        status: 'waiting',
        phase: 'collecting_exit_outcomes',
        detail: 'MFE/MAE، افت سود از قله و ضعف چندکندلی برای آموزش خروج Shadow جمع‌آوری می‌شود'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'آموزش سیاست خروج در تنظیمات غیرفعال است'
      });
  const rlTrainingEnabled = (process.env.RL_TRAINING_AUTO_RUN ?? 'false').toLowerCase() === 'true';
  updateAgent('rl_training', rlTrainingEnabled
    ? { status: 'waiting', phase: 'scheduled_unified_m1_training', detail: 'چرخه بعدی PPO روی state یک‌دقیقه‌ای Unified و episodeهای پیوستهٔ تاریخی/تازه زمان‌بندی شده است' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'آموزش خودکار RL غیرفعال است' });
  const rlDemoEnabled = (process.env.RL_DEMO_EXECUTION_ENABLED ?? 'false').toLowerCase() === 'true';
  if (rlTrainingEnabled) {
    updateAgent('rl_training', {
      status: 'waiting',
      phase: 'scheduled_unified_m1_exit_aware_training',
      detail: 'چرخه بعدی PPO مشترک روی state یک‌دقیقه‌ای Unified و نتایج بسته‌شده Demo زمان‌بندی شده است'
    });
  }
  updateAgent('rl_demo_trader', rlDemoEnabled
    ? { status: 'waiting', phase: 'waiting_for_evaluated_policy', detail: 'در انتظار سیاست RL عبوری از گیت کیفیت' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'اجرای RL روی حساب دمو غیرفعال است' });
  const foundationEnabled = (process.env.FOUNDATION_MODEL_AUTO_RUN ?? 'false').toLowerCase() === 'true';
  updateAgent('foundation_model', foundationEnabled
    ? { status: 'waiting', phase: 'scheduled', detail: 'آزمایش shadow مدل foundation زمان‌بندی شده است' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'اجرای خودکار foundation در تنظیمات غیرفعال است' });
  const specialistEnabled = (process.env.SPECIALIST_SHADOW_ENABLED ?? 'true').toLowerCase() === 'true'
    && (process.env.SPECIALIST_SHADOW_AUTO_RUN ?? 'true').toLowerCase() === 'true';
  updateAgent('specialist_shadow', specialistEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled_serial_research',
        detail: 'Diffusion, Cross-Asset GNN and trainable Candlestick Tiny-ViT are scheduled per symbol in serial Research Shadow; TLOB remains a real-Level-2 readiness gate'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Specialist Shadow research is disabled by configuration'
      });
  updateAgent('specialist_diffusion_scenarios', specialistEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled_serial_research',
        detail: 'Diffusion scenario OOS evaluation is scheduled with zero execution authority'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Specialist Shadow research is disabled by configuration'
      });
  const specialistGnnEnabled = specialistEnabled
    && (process.env.SPECIALIST_GNN_ENABLED ?? 'true').toLowerCase() === 'true';
  updateAgent('specialist_cross_asset_gnn', specialistGnnEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled_serial_research',
        detail: 'Cross-Asset GNN train-only adjacency and paired Locked-OOS evaluation are scheduled'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Cross-Asset GNN is disabled by configuration'
      });
  const specialistVisionEnabled = specialistEnabled
    && (process.env.SPECIALIST_VISION_ENABLED ?? 'true').toLowerCase() === 'true';
  updateAgent('specialist_candlestick_vision', specialistVisionEnabled
    ? {
        status: 'waiting',
        phase: 'scheduled_serial_research',
        detail: 'Per-symbol trainable Candlestick Tiny-ViT with exact Unified supervision and raw-OHLCV baseline evaluation is scheduled'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Candlestick Vision is disabled by configuration'
      });
  updateAgent('specialist_tlob_lit', specialistEnabled
    ? {
        status: 'waiting',
        phase: 'waiting_for_true_level2_evidence',
        detail: 'TLOB/LiT readiness requires true sequenced multi-level order-book snapshots'
      }
    : {
        status: 'disabled',
        phase: 'disabled_by_config',
        detail: 'Specialist Shadow research is disabled by configuration'
      });
  const demoUnrestricted = (process.env.DEMO_UNRESTRICTED_EXECUTION_ENABLED ?? 'false').toLowerCase() === 'true'
    && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
    && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
  updateAgent('risk_guard', { status: 'healthy', phase: demoUnrestricted ? 'demo_lab_unrestricted' : 'armed', detail: demoUnrestricted ? 'Demo Lab فعال است؛ محدودیت‌های نرم فقط ثبت می‌شوند' : 'گیت ریسک آمادهٔ بررسی سیگنال بعدی است' });
  const patchTstChallengerEnabled = (process.env.UNIFIED_PATCHTST_CHALLENGER_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_patchtst_challenger', patchTstChallengerEnabled
    ? { status: 'waiting', phase: 'scheduled', detail: 'PatchTST-lite exact 64-step sequence challenger is scheduled in Research Shadow' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'PatchTST-lite challenger is disabled by configuration' });
  const patchTstInferenceEnabled = (process.env.UNIFIED_PATCHTST_CHALLENGER_INFERENCE_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_patchtst_inference', patchTstInferenceEnabled
    ? { status: 'waiting', phase: 'waiting_for_candidate_bundle', detail: 'PatchTST sequence inference is ready for research feedback only' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'PatchTST sequence inference is disabled by configuration' });
  const causalSsmChallengerEnabled = (process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_causal_ssm_challenger', causalSsmChallengerEnabled
    ? { status: 'waiting', phase: 'scheduled', detail: 'Causal SSM exact 64-step challenger is scheduled in Research Shadow; it is not official Mamba' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'Causal SSM challenger is disabled by configuration' });
  const causalSsmInferenceEnabled = (process.env.UNIFIED_CAUSAL_SSM_CHALLENGER_INFERENCE_ENABLED ?? 'false').toLowerCase() === 'true';
  updateAgent('unified_causal_ssm_inference', causalSsmInferenceEnabled
    ? { status: 'waiting', phase: 'waiting_for_candidate_bundle', detail: 'Causal SSM inference is ready for research feedback only' }
    : { status: 'disabled', phase: 'disabled_by_config', detail: 'Causal SSM inference is disabled by configuration' });
  const legacyLocked = (process.env.LEGACY_EXECUTION_LOCK ?? 'true').toLowerCase() === 'true';
  const fastShadow = (process.env.FAST_SCALP_SHADOW_INFERENCE_ENABLED ?? 'false').toLowerCase() === 'true';
  const unifiedDemoExitActive = (
    process.env.UNIFIED_CANDIDATE_DEMO_EXECUTION_ENABLED ?? 'false'
  ).toLowerCase() === 'true'
    && (process.env.AUTO_TRADE_ENABLED ?? 'false').toLowerCase() === 'true'
    && (process.env.SIGNAL_ONLY_MODE ?? 'true').toLowerCase() === 'false'
    && (process.env.TRADING_MODE ?? 'demo').toLowerCase() === 'demo'
    && (process.env.LIVE_TRADING_ENABLED ?? 'false').toLowerCase() !== 'true';
  if (legacyLocked && !fastShadow) {
    updateAgent('fast_scalp_inference', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'Fast legacy shadow is disabled; unified coordinator owns decisions' });
    updateAgent('fast_scalp_training', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'Independent Fast training is disabled; unified shared labels are used' });
    updateAgent('fast_scalp_exit', unifiedDemoExitActive
      ? { status: 'healthy', phase: 'watching_unified_demo_positions', detail: 'مدیر خروج و ثبت MFE/MAE برای پوزیشن‌های Unified Demo فعال است' }
      : { status: 'disabled', phase: 'legacy_lane_locked', detail: 'Legacy Fast exit manager is disabled by architecture lock' });
    updateAgent('technical_inference', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'Legacy standard inference is disabled; unified coordinator owns decisions' });
    updateAgent('rl_demo_trader', { status: 'disabled', phase: 'legacy_lane_locked', detail: 'Independent RL execution is locked; RL runs only as a shared Unified meta-policy' });
  }
  timer = setInterval(() => void flushAgentHeartbeats(), 5_000);
  timer.unref?.();
  void flushAgentHeartbeats();
}

export async function stopAgentHeartbeat(): Promise<void> {
  if (timer) clearInterval(timer);
  timer = undefined;
  await flushAgentHeartbeats();
}
