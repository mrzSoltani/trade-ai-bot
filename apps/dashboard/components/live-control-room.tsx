'use client';

import React, { useEffect, useMemo, useState } from 'react';
import {
  getExecutionStatus,
  getLiveAgents,
  getUnifiedMarketStatus,
  type ExecutionStatus,
  type LiveAgent,
  type LiveAgents,
  type UnifiedMarketStatus
} from '../lib/api';
import { headLevelProgress, recordedRuntimeSeconds } from '../lib/agent-progress';
import { UnifiedDecisionChart } from './trading-charts';

type Props = {
  initialAgents?: LiveAgents | null;
  initialUnified?: UnifiedMarketStatus | null;
};

const num = (value: unknown, digits = 2): string =>
  typeof value === 'number' && Number.isFinite(value)
    ? new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value)
    : '—';
const pct = (value: unknown): string =>
  typeof value === 'number' && Number.isFinite(value) ? `${num(value * 100)}٪` : '—';
const metricValue = (value: unknown): string =>
  typeof value === 'number' ? num(value, 3) : String(value ?? '—');
const statusClass = (status: string): string => `live-status live-${status}`;
const time = (value: unknown, mounted: boolean): string => {
  if (!mounted || typeof value !== 'string') return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? date.toLocaleTimeString('fa-IR', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    : '—';
};
const duration = (seconds: number | null): string => {
  if (seconds === null) return 'N/A';
  const hours = Math.floor(seconds / 3_600);
  const minutes = Math.floor(seconds % 3_600 / 60);
  if (hours > 0) return `${num(hours, 0)} ساعت و ${num(minutes, 0)} دقیقه`;
  return `${num(minutes, 0)} دقیقه`;
};

const statusLabel: Record<string, string> = {
  running: 'در حال اجرا',
  healthy: 'سالم',
  idle: 'آماده',
  waiting: 'در انتظار',
  blocked: 'متوقف توسط گیت',
  error: 'خطا',
  stale: 'heartbeat قدیمی',
  offline: 'آفلاین',
  disabled: 'غیرفعال',
  rejected: 'ردشده / کاندید دمو',
  trained: 'آموزش‌دیده',
  approved: 'تأییدشده',
  deployed: 'فعال'
};
const phaseLabel: Record<string, string> = {
  legacy_lane_locked: 'جایگزین‌شده توسط Unified',
  disabled_by_config: 'در تنظیمات غیرفعال',
  waiting_for_approved_bundle: 'فعال؛ منتظر bundle مدل‌ها',
  candidate_demo_direct: 'مسیر کنترل‌شدهٔ MT5 Demo',
  watching_unified_demo_positions: 'مدیریت پوزیشن‌های Unified Demo'
};

const legacyFastAgentIds = new Set([
  'fast_scalp_training',
  'fast_scalp_inference',
  'fast_scalp_exit'
]);
const requiredOperationalAgentIds = new Set([
  'orchestrator',
  'unified_market_training',
  'unified_market_inference',
  'rl_training',
  'market_sync',
  'news_collector',
  'economic_calendar',
  'model_feedback',
  'exit_policy_learning',
  'risk_guard'
]);
const visibleResearchShadowAgentIds = new Set([
  'entry_quality_shadow_challenger',
  'momentum_thesis_exit_shadow',
  'trade_path_quality_shadow',
  'past_trade_memory_shadow'
]);
const unifiedDynamicAgent = /^(?:unified_(?:rl|exit|risk|execution)|mt5_execution)(?:_|$)/;

export function presentAgentState(agent: Pick<LiveAgent, 'status' | 'phase' | 'activationState' | 'heartbeatState' | 'lastHeartbeatAt'>): {
  activation: 'enabled' | 'disabled_by_config' | 'superseded';
  heartbeat: 'offline' | 'alive' | 'stale';
  label: string;
  phase: string;
  visualStatus: string;
  heartbeatLabel: string;
} {
  const activation = agent.activationState
    ?? (agent.phase === 'legacy_lane_locked'
      ? 'superseded'
      : agent.phase === 'disabled_by_config' || agent.status === 'disabled'
        ? 'disabled_by_config'
        : 'enabled');
  const heartbeat = agent.heartbeatState
    ?? (agent.status === 'stale'
      ? 'stale'
      : agent.status === 'offline' || !agent.lastHeartbeatAt
        ? 'offline'
        : 'alive');
  const label = activation === 'superseded'
    ? 'جایگزین‌شده توسط Unified'
    : activation === 'disabled_by_config'
      ? 'در تنظیمات غیرفعال'
      : statusLabel[agent.status] ?? agent.status;
  return {
    activation,
    heartbeat,
    label,
    phase: phaseLabel[agent.phase] ?? agent.phase,
    visualStatus: activation === 'enabled' ? agent.status : 'disabled',
    heartbeatLabel: heartbeat === 'alive'
      ? 'heartbeat زنده'
      : heartbeat === 'stale'
        ? 'heartbeat قدیمی'
        : 'بدون heartbeat'
  };
}

export function isLegacyFastLaneSuperseded(agents: LiveAgent[]): boolean {
  return agents.some(
    (agent) => legacyFastAgentIds.has(agent.id) && presentAgentState(agent).activation === 'superseded'
  );
}

/**
 * The operational room is deliberately allowlist-based. Optional research
 * challengers and arbitrary dynamic heartbeats must not become production
 * looking cards merely because they exist in the API registry.
 */
export function isOperationalAgentVisible(agent: LiveAgent): boolean {
  const presentation = presentAgentState(agent);
  if (agent.id === 'fast_scalp_exit') {
    return presentation.activation === 'enabled' && agent.status !== 'disabled';
  }
  if (legacyFastAgentIds.has(agent.id)) return false;
  if (requiredOperationalAgentIds.has(agent.id)) return true;
  if (unifiedDynamicAgent.test(agent.id)) {
    return presentation.activation === 'enabled' && agent.status !== 'disabled';
  }
  return false;
}

/**
 * Explicit, narrow allowlist for research observers shown outside the
 * production-component grid. Presence here never makes an agent operational
 * or required for Unified execution.
 */
export function isResearchShadowAgentVisible(agent: LiveAgent): boolean {
  return visibleResearchShadowAgentIds.has(agent.id);
}

const displayIdentity = (agent: LiveAgent): { label: string; role: string; description: string } => {
  if (isResearchShadowAgentVisible(agent)) {
    return {
      label: `${agent.label} · پژوهشی`,
      role: `Shadow پژوهشی · بدون اختیار اجرا · ${agent.role}`,
      description: `این heartbeat فقط مشاهده، بازپخش و ارزیابی می‌کند و سفارش، جهت، حجم، استاپ یا تی‌پی را تغییر نمی‌دهد. ${agent.description}`
    };
  }
  if (agent.id === 'fast_scalp_exit') {
    return {
      label: 'مدیر خروج و حفظ سود Unified',
      role: 'مدیریت پوزیشن و ثبت MFE/MAE',
      description: 'پوزیشن‌های Unified Demo را پایش می‌کند، حفاظت سود و خروج را اعمال می‌کند و مسیر معامله را برای یادگیری خروج ثبت می‌کند.'
    };
  }
  if (agent.id === 'rl_training') {
    return {
      label: 'آموزش منتقد RL مشترک Unified',
      role: 'PPO/DQN advisory critic · بدون مسیر سفارش مستقل',
      description: 'روی همان state و قرارداد هزینهٔ Unified آموزش می‌بیند؛ ابتدا Shadow است و فقط پس از شواهد معتبر با وزن محدود در تصمیم واحد blend می‌شود.'
    };
  }
  if (agent.id === 'orchestrator') {
    return { ...agent, label: 'ارکستریتور Unified' };
  }
  return agent;
};

function AgentCard({ agent, mounted }: { agent: LiveAgent; mounted: boolean }): React.ReactElement {
  const metricEntries = Object.entries(agent.metrics ?? {}).slice(0, 5);
  const presentation = presentAgentState(agent);
  const identity = displayIdentity(agent);
  const headProgress = headLevelProgress(agent);
  const fitPercent = agent.metrics?.exactEpochProgressAvailable === true
    && typeof agent.metrics.fitPercent === 'number'
    ? Math.max(0, Math.min(100, agent.metrics.fitPercent))
    : null;
  const runtime = mounted && agent.status === 'running'
    ? recordedRuntimeSeconds(agent.startedAt, Date.now())
    : null;
  return <article className="agent-card">
    <div className="agent-card-head">
      <div className="agent-name"><span className={`agent-dot dot-${presentation.visualStatus}`} /><strong>{identity.label}</strong></div>
      <span className={statusClass(presentation.visualStatus)}>{presentation.label}</span>
    </div>
    <p className="agent-role">{identity.role}</p>
    <p className="agent-description">{identity.description}</p>
    <div className="agent-live-line"><span>{presentation.phase}</span><span>{presentation.heartbeatLabel} · {time(agent.lastHeartbeatAt, mounted)}</span></div>
    <p className="agent-detail">{agent.detail}</p>
    {agent.error ? <p className="agent-error">{agent.error}</p> : null}
    {headProgress
      ? <div className="agent-head-progress" data-progress-level="completed-heads">
        <div><b>Headهای کامل‌شده {num(headProgress.completedHeads, 0)}/{num(headProgress.totalHeads, 0)}</b><span>مدت اجرای ثبت‌شده: {duration(runtime)}</span></div>
        <div className="progress" role="progressbar" aria-label="نسبت Headهای کاملاً پایان‌یافته" aria-valuemin={0} aria-valuemax={headProgress.totalHeads} aria-valuenow={headProgress.completedHeads}>
          <span style={{ width: `${headProgress.completionPercent}%` }} />
        </div>
        {fitPercent !== null ? <>
          <div className="progress" role="progressbar" aria-label="پیشرفت واقعی Fold Seed Epoch در Head فعلی" aria-valuemin={0} aria-valuemax={100} aria-valuenow={fitPercent}>
            <span style={{ width: `${fitPercent}%` }} />
          </div>
          <small>پیشرفت واقعی Head فعلی: {num(fitPercent, 1)}٪ · Fold {metricValue(agent.metrics?.currentFold ?? 0)} · Seed {metricValue(agent.metrics?.currentSeed ?? 0)} · Epoch {metricValue(agent.metrics?.currentEpoch ?? 0)} · ETA {duration(typeof agent.metrics?.fitEtaSeconds === 'number' ? agent.metrics.fitEtaSeconds : null)}</small>
        </> : <small>برای Fit درحال‌اجرای قدیمی درصد داخلی قابل بازیابی نیست؛ فقط مدت اجرا و Headهای کامل‌شده نمایش داده می‌شود. از چرخه بعد Fold/Seed/Epoch زنده خواهد بود.</small>}
      </div>
      : agent.progress !== null && agent.progress !== undefined
        ? <div className="progress" role="progressbar" aria-label="پیشرفت گزارش‌شده توسط Worker" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.max(0, Math.min(100, agent.progress))}><span style={{ width: `${Math.max(0, Math.min(100, agent.progress))}%` }} /></div>
      : null}
    {metricEntries.length
      ? <div className="agent-metrics">{metricEntries.map(([key, value]) => <span key={key}><b>{key}</b> {metricValue(value)}</span>)}</div>
      : null}
    <div className="agent-io"><span>ورودی: {agent.inputs.slice(0, 2).join('، ') || '—'}</span><span>خروجی: {agent.outputs.slice(0, 2).join('، ') || '—'}</span></div>
  </article>;
}

export function ResearchShadowAgentsSection({ agents, mounted = false }: { agents: LiveAgent[]; mounted?: boolean }): React.ReactElement | null {
  if (!agents.length) return null;
  return <>
    <div className="live-room-head">
      <div><p className="eyebrow">RESEARCH SHADOW HEARTBEATS</p><h3>ناظرهای پژوهشی سوددهی</h3><p className="muted">این کارت‌ها فقط شواهد Entry/Exit را پایش می‌کنند و جزو اجزای الزامی تولید یا زنجیرهٔ اجرای سفارش نیستند.</p></div>
    </div>
    <div className="agent-grid" data-agent-scope="research-shadow">{agents.map((agent) => <AgentCard agent={agent} mounted={mounted} key={agent.id} />)}</div>
  </>;
}

type HybridRlVisualState = {
  label: string;
  runtimeFailure: boolean;
  visual: 'healthy' | 'waiting' | 'error';
};

export function presentHybridRlState(
  compatible: boolean,
  hasPolicy: boolean,
  training?: LiveAgent
): HybridRlVisualState {
  const trainingPresentation = training ? presentAgentState(training) : null;
  const runtimeFailure = Boolean(training
    && trainingPresentation?.activation === 'enabled'
    && (
      ['error', 'stale', 'offline'].includes(training.status)
      || trainingPresentation.heartbeat !== 'alive'
    ));

  if (runtimeFailure) {
    const label = trainingPresentation?.heartbeat === 'stale' || training?.status === 'stale'
      ? 'heartbeat آموزش RL قدیمی'
      : training?.status === 'offline' || trainingPresentation?.heartbeat === 'offline'
        ? 'آموزش RL آفلاین'
        : 'خطای اجرای آموزش RL';
    return { label, runtimeFailure: true, visual: 'error' };
  }
  if (compatible) return { label: 'سازگار با قرارداد', runtimeFailure: false, visual: 'healthy' };
  return {
    label: hasPolicy ? 'Shadow / ارزیابی پژوهشی' : 'در انتظار سیاست پژوهشی',
    runtimeFailure: false,
    visual: 'waiting'
  };
}

export function HybridRlCard({ status, training }: { status: UnifiedMarketStatus | null; training?: LiveAgent }): React.ReactElement {
  const hybrid = status?.hybridPolicy;
  const policy = hybrid?.compatiblePolicy ?? hybrid?.latestPolicy ?? null;
  const latestEvidence = status?.recentDecisions?.find((decision) => decision.rlPolicyEvidence)?.rlPolicyEvidence;
  const compatible = policy?.compatible === true;
  const effectiveWeight = latestEvidence?.effectiveWeight;
  const stage = latestEvidence?.influenceStage ?? hybrid?.influenceStage ?? 'shadow';
  const presentation = presentHybridRlState(compatible, Boolean(policy), training);
  return <article className="agent-card">
    <div className="agent-card-head">
      <div className="agent-name"><span className={`agent-dot dot-${presentation.visual}`} /><strong>منتقد RL مشترک Unified</strong></div>
      <span className={statusClass(presentation.visual)}>{presentation.label}</span>
    </div>
    <p className="agent-role">Supervised Alpha + RL Advisory Critic</p>
    <p className="agent-description">RL یک معامله‌گر مستقل نیست؛ پیشنهاد آن داخل همان تصمیم Unified ثبت می‌شود و اختیار مستقیم ارسال سفارش ندارد.</p>
    <div className="agent-metrics">
      <span><b>training</b> {training ? statusLabel[training.status] ?? training.status : 'heartbeat موجود نیست'}</span>
      <span><b>policy</b> {policy?.policyVersion ?? '—'}</span>
      <span><b>algorithm</b> {policy?.algorithm?.toUpperCase() ?? '—'}</span>
      <span><b>stage</b> {stage}</span>
      <span><b>blend</b> {pct(effectiveWeight)}</span>
      <span><b>max</b> {pct(hybrid?.progressiveDemoInfluence?.maximumEffectiveWeight)}</span>
    </div>
    <p className="agent-detail">کیفیت: {policy?.qualityGatePassed ? 'قبول' : 'قبول نشده'} · قرارداد state/features: {policy?.contractMatched ? 'منطبق' : 'نامنطبق/ناموجود'} · action اخیر: {latestEvidence?.action ?? 'N/A'}</p>
    {presentation.runtimeFailure ? <p className="agent-error" role="alert">این یک مشکل اجرایی/heartbeat است؛ وضعیت quality gate پژوهشی علت این هشدار قرمز نیست.</p> : null}
    {policy?.compatibilityReasons?.length ? <p className="agent-warning">{policy.compatibilityReasons.join('، ')}</p> : null}
  </article>;
}

export function HeavyResearchQueueCard({ orchestrator }: { orchestrator?: LiveAgent }): React.ReactElement | null {
  const metrics = orchestrator?.metrics;
  if (!metrics || !('heavyQueuePending' in metrics) || !('activeTask' in metrics)) return null;
  const numeric = (key: string): number | null => {
    const value = metrics[key];
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  };
  const activeTask = typeof metrics.activeTask === 'string' ? metrics.activeTask : null;
  const pending = numeric('heavyQueuePending');
  const queueOverdue = numeric('heavyQueueOverdue');
  const runtimeOverdue = numeric('heavyRuntimeOverdue');
  const waitingAge = numeric('oldestPendingAgeSeconds');
  const runtime = numeric('activeRuntimeSeconds');
  const maximumRuntime = numeric('activeMaxRuntimeSeconds');
  const orchestratorState = presentAgentState(orchestrator);
  const frozen = ['stale', 'offline'].includes(orchestrator.status) || orchestratorState.heartbeat !== 'alive';
  const runtimeError = orchestrator.status === 'error';
  const visual = frozen || runtimeError
    ? 'error'
    : (queueOverdue ?? 0) > 0 || (runtimeOverdue ?? 0) > 0
      ? 'waiting'
      : activeTask && activeTask !== 'none'
        ? 'running'
        : 'healthy';
  const frozenAt = (() => {
    const value = orchestrator.lastHeartbeatAt ?? orchestrator.updatedAt;
    if (typeof value !== 'string') return 'ناموجود';
    const parsed = new Date(value);
    return Number.isFinite(parsed.getTime()) ? parsed.toISOString() : 'نامعتبر';
  })();
  const stateLabel = frozen
    ? orchestratorState.heartbeat === 'stale' || orchestrator.status === 'stale'
      ? 'snapshot منجمد · heartbeat قدیمی'
      : 'snapshot منجمد · Orchestrator آفلاین'
    : runtimeError
      ? 'خطای اجرایی Orchestrator'
      : (queueOverdue ?? 0) > 0 || (runtimeOverdue ?? 0) > 0
        ? 'نیازمند بررسی تأخیر'
        : activeTask && activeTask !== 'none'
          ? 'یک کار در حال اجرا'
          : 'صف آزاد';
  return <article className="agent-card" data-heavy-queue={frozen ? 'frozen-heartbeat-snapshot' : 'real-heartbeat-metrics'}>
    <div className="agent-card-head">
      <div className="agent-name"><span className={`agent-dot dot-${visual}`} /><strong>صف سری آموزش‌های سنگین</strong></div>
      <span className={statusClass(visual)}>{stateLabel}</span>
    </div>
    <p className="agent-role">SERIAL HEAVY RESEARCH QUEUE · NO OVERLAP</p>
    <p className="agent-description">این کارت فقط از heartbeat واقعی Orchestrator ساخته می‌شود و اجرای هم‌زمان آموزش‌های سنگین را نشان نمی‌دهد.</p>
    {frozen ? <>
      <p className="agent-error" role="alert">آخرین snapshot در {frozenAt} ثبت شده و منجمد است؛ سن انتظار، overdue و runtime فعلی تا بازگشت heartbeat زنده نمایش داده نمی‌شوند.</p>
      <div className="agent-metrics" data-snapshot-state="frozen">
        <span><b>snapshot active</b> {activeTask ?? '—'}</span>
        <span><b>snapshot depth</b> {num(pending, 0)}</span>
      </div>
    </> : <div className="agent-metrics" data-snapshot-state="live">
        <span><b>active</b> {activeTask ?? '—'}</span>
        <span><b>depth</b> {num(pending, 0)}</span>
        <span><b>oldest wait</b> {waitingAge === null ? '—' : `${num(waitingAge, 0)}s`}</span>
        <span><b>queue overdue</b> {num(queueOverdue, 0)}</span>
        <span><b>runtime overdue</b> {num(runtimeOverdue, 0)}</span>
        <span><b>runtime</b> {runtime === null ? '—' : `${num(runtime, 0)}s / ${num(maximumRuntime, 0)}s`}</span>
      </div>}
  </article>;
}

function Mt5ExecutionCard({ status, execution }: { status: UnifiedMarketStatus | null; execution: ExecutionStatus | null }): React.ReactElement {
  const configured = status?.candidateDemoExecutionConfigured === true && status?.inferenceMode === 'candidate_demo';
  const latestOrder = execution?.recentOrders?.[0];
  const visual = status === null || execution === null ? 'offline' : configured ? 'healthy' : 'blocked';
  return <article className="agent-card">
    <div className="agent-card-head">
      <div className="agent-name"><span className={`agent-dot dot-${visual}`} /><strong>اجرای MT5 Demo</strong></div>
      <span className={statusClass(visual)}>{configured ? 'مسیر Unified مسلح است' : status ? 'توسط پیکربندی/گیت بسته' : 'وضعیت ناموجود'}</span>
    </div>
    <p className="agent-role">تنها مرز ارسال سفارش · تأیید Demo پیش از هر سفارش</p>
    <p className="agent-description">فقط تصمیم واحد Unified پس از کنترل تازگی داده، edge، spread، خبر، تقویم و Risk Guard می‌تواند به MT5 برسد.</p>
    <div className="agent-metrics">
      <span><b>پوزیشن باز</b> {num(execution?.openPositions?.length, 0)}</span>
      <span><b>سفارش اخیر</b> {num(execution?.recentOrders?.length, 0)}</span>
      <span><b>آخرین وضعیت</b> {latestOrder?.status ?? '—'}</span>
      <span><b>استراتژی مستقل RL</b> خاموش</span>
    </div>
    {latestOrder?.blockReasons?.length ? <p className="agent-error">{latestOrder.blockReasons.join('، ')}</p> : null}
  </article>;
}

function UnifiedMarketPanel({ status }: { status: UnifiedMarketStatus | null }): React.ReactElement {
  const heads = status?.heads ?? [];
  const horizons = status?.horizons?.length
    ? status.horizons
    : heads.flatMap((head) => typeof head.horizonMinutes === 'number' ? [head.horizonMinutes] : []);
  const ready = status?.bundleReady === true;
  const candidatePaper = status?.candidatePaperEnabled === true && status?.inferenceMode === 'candidate_paper';
  const candidateDemo = status?.inferenceMode === 'candidate_demo';
  const active = ready || candidatePaper || candidateDemo;
  const visibleBundle = status?.bundleId ?? status?.candidateShadowBundle?.bundleId ?? null;
  const blocked = !status
    ? 'status unavailable'
    : status.bundleBlockReasons?.length
      ? status.bundleBlockReasons.join(', ')
      : 'none';
  const decisions = status?.recentDecisions?.slice(0, 4) ?? [];
  return <section className="card unified-panel">
    <div className="fast-heading">
      <div>
        <p className="eyebrow">UNIFIED MARKET / {candidateDemo ? 'DIRECT MT5 DEMO' : candidatePaper ? 'CANDIDATE PAPER' : 'SHADOW'}</p>
        <h2>مدل واحد چندتایم‌فریم</h2>
        <p className="muted">یک state علّی، سه Head پنج/پانزده/سی دقیقه، منتقد RL مشترک، خبر عددی، تقویم و Risk Guard؛ فقط همین coordinator حق تولید تصمیم نهایی دارد.</p>
      </div>
      <span className={statusClass(active ? 'healthy' : 'waiting')}>{ready ? 'bundle تأییدشده آماده' : candidateDemo ? 'Candidate MT5 Demo فعال' : candidatePaper ? 'Candidate Paper فعال' : 'Shadow / در انتظار'}</span>
    </div>
    <div className="fast-facts">
      <div><small>state contract</small><b className="mono">{status?.stateVersion ?? '—'}</b></div>
      <div><small>bundle</small><b className="mono">{visibleBundle ?? '—'}</b></div>
      <div><small>minimum R:R</small><b>{num(status?.minimumRiskReward, 1)}</b></div>
      <div><small>execution</small><b>{candidateDemo ? 'MT5 Demo direct · account rechecked' : status?.executionEnabled ? 'enabled' : 'disabled'}</b></div>
      <div><small>RL role</small><b>{status?.hybridPolicy?.rlRole ?? 'advisory critic'}</b></div>
      <div><small>horizon heads</small><b>{heads.length ? `${heads.filter((head) => head?.approved).length} / ${heads.length} approved` : '—'}</b></div>
    </div>
    <div className="agent-metrics unified-heads">{horizons.map((horizon) => {
      const head = heads.find((item) => item.horizonMinutes === horizon);
      const model = head?.latest;
      return <span key={horizon}><b>{horizon}m</b> {model?.status ?? 'not trained'} {model?.algorithm ? `· ${model.algorithm}` : ''}</span>;
    })}</div>
    <UnifiedDecisionChart status={status} />
    {decisions.length ? <div className="agent-grid unified-decisions">{decisions.map((item, index) => {
      const displayedDecision = item.shadowDecision === 'buy' || item.shadowDecision === 'sell'
        ? item.shadowDecision
        : item.action ?? item.decision ?? 'waiting';
      const rlWeight = item.rlPolicyEvidence?.effectiveWeight;
      return <article className="agent-card" key={`${item.symbol}-${item.timestamp}-${index}`}>
        <div className="agent-card-head"><strong>{item.symbol ?? '—'}</strong><span className={statusClass(displayedDecision === 'buy' || displayedDecision === 'sell' ? 'healthy' : 'waiting')}>{displayedDecision}</span></div>
        <p className="agent-detail">confidence {pct(item.confidence)} · edge {num(item.edgeR, 3)}R · RL {pct(rlWeight)} · news {item.newsQuality ?? 'missing'} · calendar {item.calendarQuality ?? 'missing'}</p>
        <p className="agent-role">{item.reasons?.length ? item.reasons.join(', ') : 'all gates passed'}</p>
      </article>;
    })}</div> : <p className="agent-detail">هنوز ردپای تصمیم هماهنگ‌شده‌ای ثبت نشده است.</p>}
    <p className="agent-detail">Bundle blockers: {blocked}. {candidateDemo ? 'فقط Unified Candidate می‌تواند پس از همه گیت‌ها به حساب تأییدشدهٔ Demo برسد.' : 'اجرای MT5 تا آماده‌شدن مسیر معتبر بسته است.'}</p>
  </section>;
}

export function LiveControlRoom({ initialAgents = null, initialUnified = null }: Props): React.ReactElement {
  const [agents, setAgents] = useState<LiveAgents | null>(initialAgents);
  const [unified, setUnified] = useState<UnifiedMarketStatus | null>(initialUnified);
  const [execution, setExecution] = useState<ExecutionStatus | null>(null);
  const [lastRefresh, setLastRefresh] = useState<string | null>(null);
  const [connected, setConnected] = useState(true);
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    let active = true;
    const refresh = async (): Promise<void> => {
      const [agentResult, executionResult, unifiedResult] = await Promise.all([
        getLiveAgents(),
        getExecutionStatus(),
        getUnifiedMarketStatus()
      ]);
      if (!active) return;
      if (agentResult) setAgents(agentResult);
      if (executionResult) setExecution(executionResult);
      if (unifiedResult) setUnified(unifiedResult);
      setConnected(Boolean(agentResult && executionResult && unifiedResult));
      setLastRefresh(new Date().toISOString());
    };
    void refresh();
    const timer = setInterval(() => void refresh(), 15_000);
    return () => { active = false; clearInterval(timer); };
  }, []);

  const operationalAgents = useMemo(() => {
    const current = agents?.agents ?? [];
    return current
      .filter(isOperationalAgentVisible)
      .sort((left, right) => {
        const priority = (agent: LiveAgent): number => {
          if (agent.status === 'error' || agent.status === 'stale' || agent.status === 'offline') return 0;
          if (agent.status === 'running') return 1;
          if (agent.status === 'waiting' || agent.status === 'blocked') return 2;
          return 3;
        };
        return priority(left) - priority(right) || displayIdentity(left).label.localeCompare(displayIdentity(right).label, 'fa');
      });
  }, [agents]);
  const researchShadowAgents = useMemo(() => {
    const current = agents?.agents ?? [];
    return current
      .filter(isResearchShadowAgentVisible)
      .sort((left, right) => displayIdentity(left).label.localeCompare(displayIdentity(right).label, 'fa'));
  }, [agents]);

  const alive = operationalAgents.filter((agent) => presentAgentState(agent).heartbeat === 'alive').length;
  const working = operationalAgents.filter((agent) => agent.status === 'running').length;
  const waiting = operationalAgents.filter((agent) => agent.status === 'waiting' || agent.status === 'blocked').length;
  const errors = operationalAgents.filter((agent) => ['error', 'stale', 'offline'].includes(agent.status) || presentAgentState(agent).heartbeat !== 'alive').length;
  const rlTraining = operationalAgents.find((agent) => agent.id === 'rl_training');
  const orchestrator = operationalAgents.find((agent) => agent.id === 'orchestrator');
  const openCount = execution?.openPositions?.length ?? 0;

  return <section className="live-room">
    <div className="live-room-head">
      <div><p className="eyebrow">UNIFIED LIVE OPERATIONS</p><h2>اتاق کنترل سیستم معاملاتی واحد</h2><p className="muted">اجزای مسیر واقعی Unified در بخش عملیاتی‌اند؛ دو ناظر Shadow منتخب نیز پایین‌تر، جدا و با برچسب صریح «بدون اختیار اجرا» نمایش داده می‌شوند.</p></div>
      <div className="live-connection"><span className={`agent-dot ${connected ? 'dot-healthy' : 'dot-error'}`} />{connected ? 'اتصال زنده' : 'اتصال ناپایدار'}<small>{time(lastRefresh, mounted)}</small></div>
    </div>
    <div className="live-kpis">
      <div><small>اجزای عملیاتی</small><b>{num(operationalAgents.length, 0)}</b></div>
      <div><small>heartbeat زنده</small><b>{num(alive, 0)} / {num(operationalAgents.length, 0)}</b></div>
      <div><small>همین لحظه مشغول</small><b>{num(working, 0)}</b></div>
      <div><small>منتظر چرخه / گیت</small><b>{num(waiting, 0)}</b></div>
      <div><small>خطا / stale ضروری</small><b>{num(errors, 0)}</b></div>
      <div><small>پوزیشن MT5</small><b>{num(openCount, 0)}</b></div>
    </div>
    <UnifiedMarketPanel status={unified} />
    <div className="agent-grid">
      <HybridRlCard status={unified} training={rlTraining} />
      <Mt5ExecutionCard status={unified} execution={execution} />
      <HeavyResearchQueueCard orchestrator={orchestrator} />
    </div>
    <div className="agent-grid">{operationalAgents.map((agent) => <AgentCard agent={agent} mounted={mounted} key={agent.id} />)}</div>
    <ResearchShadowAgentsSection agents={researchShadowAgents} mounted={mounted} />
  </section>;
}
