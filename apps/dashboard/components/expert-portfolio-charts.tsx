'use client';

import React, { useMemo, useState } from 'react';
import type {
  ExpertCapability,
  ExpertConformalSummary,
  ExpertPortfolio,
  ExpertWindowEvidence,
  UnifiedMarketAnalytics
} from '../lib/api';
import type { ActiveTrainingObservation } from '../lib/active-training-observation';
import {
  expertBlendDecisionPoints,
  expertBlendZeroWeightReasons,
  parseExpertPnlAssociation
} from '../lib/expert-blend-observability';
import {
  expertConformalRows,
  expertDisplayWeight,
  expertEvidenceWindows,
  expertPortfolioWatermark,
  expertReasonLabel,
  expertRoutingHistorySeries,
  expertRoutingRows,
  expertStatusCounts,
  parseExpertPortfolio
} from '../lib/expert-portfolio';

type Props = {
  portfolio: ExpertPortfolio | null;
  analytics?: UnifiedMarketAnalytics | null;
  initialExpertId?: string;
  activeTraining?: ActiveTrainingObservation | null;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

const number = (value: unknown, digits = 2): string => {
  const parsed = finite(value);
  return parsed === null
    ? 'N/A'
    : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(parsed);
};

const percent = (value: unknown, digits = 1): string => {
  const parsed = finite(value);
  return parsed === null ? 'N/A' : `${number(parsed * 100, digits)}٪`;
};

const signedPercent = (value: unknown, digits = 2): string => {
  const parsed = finite(value);
  if (parsed === null) return 'N/A';
  return `${parsed > 0 ? '+' : ''}${number(parsed * 100, digits)}٪`;
};

const date = (value: unknown): string => {
  if (typeof value !== 'string') return 'N/A';
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime())
    ? new Intl.DateTimeFormat('fa-IR', { dateStyle: 'short', timeStyle: 'short' }).format(parsed)
    : 'N/A';
};

const statusLabels: Record<string, string> = {
  ready: 'آماده',
  research: 'پژوهشی',
  blocked_by_data: 'مسدود: داده',
  blocked_by_dependency: 'مسدود: وابستگی',
  observed: 'مشاهده‌شده',
  missing: 'ناموجود',
  insufficient: 'ناکافی',
  integrated: 'یکپارچه',
  observed_runtime_evidence: 'اجرای ثبت‌شده',
  unverified: 'تأییدنشده',
  weighted_shadow: 'وزن‌دهی Shadow',
  bounded_demo_cold_start: 'وزن محدود Demo',
  insufficient_competition: 'رقابت ناکافی',
  available: 'در دسترس',
  insufficient_evidence: 'شاهد ناکافی',
  evaluated: 'ارزیابی‌شده',
  blocked: 'مسدود',
  failed: 'خطا',
  skipped: 'بدون مورد تازه'
};

const familyLabels: Record<string, string> = {
  gradient_boosted_trees: 'درخت‌های تقویتی',
  tabular_neural_network: 'شبکه عصبی جدولی',
  sequence_neural_network: 'شبکه عصبی ترتیبی',
  time_series_transformer: 'ترنسفورمر سری زمانی',
  time_series_foundation_model: 'مدل پایه سری زمانی',
  reinforcement_learning: 'یادگیری تقویتی',
  multimodal_context: 'زمینهٔ چندوجهی',
  mixture_of_experts: 'ترکیب متخصص‌ها',
  uncertainty_quantification: 'سنجش عدم‌قطعیت',
  sparse_time_series_mixture_of_experts: 'MoE کم‌تراکم سری زمانی',
  financial_time_series_foundation_model: 'مدل پایه مالی',
  state_space_sequence_model: 'مدل فضای حالت',
  limit_order_book_transformer: 'ترنسفورمر دفتر سفارش',
  diffusion_model: 'مدل انتشار سناریو',
  offline_reinforcement_learning: 'RL آفلاین',
  group_relative_policy_optimization: 'بهینه‌سازی سیاست گروهی',
  graph_neural_network: 'شبکه عصبی گراف',
  computer_vision: 'بینایی ماشین'
};

const roleLabels: Record<string, string> = {
  current_multi_horizon_execution_coordinator: 'هماهنگ‌کنندهٔ فعلی تصمیم چندافقی',
  tabular_shadow_challenger: 'رقیب Shadow برای داده‌های جدولی',
  causal_sequence_shadow_challenger: 'رقیب Shadow برای توالی علّی',
  causal_state_space_shadow_challenger: 'رقیب Shadow فضای حالت علّی (SSM سبک؛ نه Mamba رسمی)',
  patched_sequence_shadow_challenger: 'رقیب Shadow ترنسفورمر زمانی',
  probabilistic_forecast_shadow_expert: 'متخصص Shadow پیش‌بینی احتمالاتی',
  ohlcv_forecast_shadow_expert: 'متخصص Shadow پیش‌بینی OHLCV',
  probabilistic_scenario_shadow_expert: 'متخصص Shadow سناریوهای احتمالاتی مسیر قیمت',
  pit_cross_asset_relation_shadow_expert: 'متخصص Shadow رابطهٔ علّی بین دارایی‌ها با گراف هم‌زمان',
  causal_candlestick_image_shadow_expert: 'متخصص Shadow تصویر علّی کندل با Tiny-ViT آموزش‌پذیر',
  terminal_contextual_offline_cql_shadow_critic: 'منتقد Shadow آفلاین CQL روی معاملات بسته‌شده Demo',
  bounded_shadow_critic_and_feedback: 'منتقد و بازخورددهندهٔ محدود RL',
  causal_context_feature_provider: 'تأمین‌کنندهٔ ویژگی خبر، قیمت و ماکرو',
  per_horizon_regime_algorithm_router: 'مسیریاب متخصص بر اساس افق و رژیم',
  shadow_coverage_and_abstention_monitor: 'ناظر پوشش و عدم‌معاملهٔ Conformal',
  ohlcv_forecast_research_candidate: 'نامزد پژوهشی پیش‌بینی OHLCV',
  long_context_realtime_research_candidate: 'نامزد پژوهشی توالی بلند و لحظه‌ای',
  level2_microstructure_research_candidate: 'نامزد پژوهشی میکروساختار Level 2',
  probabilistic_scenario_research_candidate: 'نامزد پژوهشی سناریوهای احتمالاتی',
  policy_research_candidate: 'نامزد پژوهشی سیاست معاملاتی',
  cross_asset_relation_research_candidate: 'نامزد پژوهشی ارتباط بین دارایی‌ها',
  chart_image_research_candidate: 'نامزد پژوهشی تصویر کندل'
};

const regimeLabels: Record<string, string> = {
  asia: 'آسیا',
  london: 'لندن',
  new_york: 'نیویورک',
  london_new_york_overlap: 'هم‌پوشانی لندن/نیویورک',
  off_session: 'خارج از سشن اصلی'
};

const taskLabels: Record<string, string> = {
  directional_entry: 'جهت ورود'
};

const visionPatternLabels: Record<string, string> = {
  doji: 'دوجی', hammer: 'چکش', shootingStar: 'ستاره دنباله‌دار',
  bullishEngulfing: 'پوشای صعودی', bearishEngulfing: 'پوشای نزولی',
  insideBar: 'اینساید بار', outsideBar: 'اوت‌ساید بار', compression: 'فشردگی',
  bullishBreakout: 'شکست صعودی', bearishBreakout: 'شکست نزولی'
};

const statusLabel = (value: string | null | undefined): string =>
  value ? statusLabels[value] ?? value : 'N/A';

/**
 * `researchOnly` is an authority boundary, not an operational health state.
 * Keep the compact selector honest about models that are actively producing
 * Shadow evidence, queued for their first artifact, or genuinely unavailable.
 */
const trainingAgentExpertIds: Record<string, string> = {
  unified_neural_challenger: 'tabm',
  unified_sequence_challenger: 'causal_tcn',
  unified_patchtst_challenger: 'patchtst',
  unified_causal_ssm_challenger: 'causal_ssm',
  specialist_diffusion_scenarios: 'diffusion_scenarios',
  specialist_cross_asset_gnn: 'cross_asset_gnn',
  specialist_candlestick_vision: 'candlestick_vision_transformer',
  rl_training: 'ppo_rl',
  unified_rl_critic: 'ppo_rl'
};

const isCapabilityTraining = (
  capability: ExpertCapability,
  activeTraining?: ActiveTrainingObservation | null
): boolean => Boolean(
  activeTraining
  && capability.id
  && trainingAgentExpertIds[activeTraining.agentId] === capability.id
);

const capabilityStatusLabel = (
  capability: ExpertCapability,
  activeTraining?: ActiveTrainingObservation | null
): string => {
  const reason = capability.statusReason ?? '';
  if (isCapabilityTraining(capability, activeTraining)) {
    const progress = finite(activeTraining?.progress);
    return progress === null
      ? 'در حال آموزش · پیشرفت N/A'
      : `در حال آموزش · ${number(progress, 1)}٪`;
  }
  if (capability.id === 'lightgbm_coordinator') {
    if (capability.operationalState === 'execution_active') return 'Bundle مصوب · اجرا فعال';
    if (capability.operationalState === 'approved_not_armed') return 'Bundle مصوب · اجرا خاموش';
    if (capability.operationalState === 'no_approved_bundle') return 'بدون Bundle مصوب';
    return 'وضعیت Bundle نامعلوم · بسته';
  }
  if (capability.operationalState === 'technical_error') return 'خطای فنی';
  if (capability.operationalState === 'collecting_feedback') return 'فعال؛ در حال یادگیری';
  if (capability.operationalState === 'queued_training') return 'در صف آموزش';
  if (capability.operationalState === 'quality_rejected') return 'فعال در سایه؛ گیت رد';
  if (capability.operationalState === 'waiting_feedback') return 'فعال؛ منتظر شاهد بالغ';
  if (capability.operationalState === 'blocked_transport') return 'مسدود: اتصال داده';
  if (capability.operationalState === 'blocked_dependency') return 'مسدود: وابستگی';
  if (capability.operationalState === 'blocked_data') return 'مسدود: دادهٔ واقعی';
  if (capability.operationalState === 'not_integrated') return 'هنوز یکپارچه نشده';
  if (capability.authorityState === 'feature_provider') return 'فعال؛ تأمین‌کنندهٔ ویژگی';
  if (capability.authorityState === 'monitor') return 'پایش فعال؛ بدون رأی';
  if (capability.authorityState === 'bounded_demo_advisory') return 'فعال؛ رأی محدود Demo';
  if (
    capability.id === 'causal_ssm'
    || capability.id === 'patchtst'
  ) {
    if (reason === 'NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED') {
      return 'در صف آموزش';
    }
  }
  if (capability.id === 'timesfm_foundation') return 'نیازمند نصب و تنظیم';
  if (
    reason === 'SHADOW_EXPERT_PRESENT_EXECUTION_AUTHORITY_DISABLED'
    || reason === 'POLICY_PRESENT_BUT_NO_INDEPENDENT_ORDER_AUTHORITY'
  ) return 'فعال در سایه';
  if (
    reason === 'HISTORICAL_ROLLING_ORIGIN_EVIDENCE_PRESENT_WAITING_FOR_LIVE_PREQUENTIAL_CONFIRMATION'
  ) return 'ارزیابی تاریخی فعال';
  if (reason === 'IMPLEMENTED_SHADOW_PATH_WAITING_FOR_MATURE_PREQUENTIAL_EVIDENCE') {
    return 'فعال؛ منتظر شاهد بالغ';
  }
  if (reason === 'IMPLEMENTED_BUT_WAITING_FOR_TWO_ELIGIBLE_COMPATIBLE_EXPERTS') {
    return 'فعال؛ منتظر متخصص واجد شرایط';
  }
  return statusLabel(capability.status);
};

const familyLabel = (value: string | null | undefined): string =>
  value ? familyLabels[value] ?? value : 'N/A';

const roleLabel = (value: string | null | undefined): string =>
  value ? roleLabels[value] ?? value : 'N/A';

const statusClass = (status: string | null | undefined): string => {
  if (status === 'ready' || status === 'available' || status === 'weighted_shadow' || status === 'bounded_demo_cold_start') return 'is-ready';
  if (status === 'research') return 'is-research';
  return 'is-blocked';
};

const capabilityStatusClass = (
  capability: ExpertCapability,
  activeTraining?: ActiveTrainingObservation | null
): string => {
  if (isCapabilityTraining(capability, activeTraining)) return 'is-research';
  if (capability.operationalState === 'execution_active') return 'is-ready';
  if (
    capability.operationalState === 'status_unavailable'
    || capability.operationalState === 'no_approved_bundle'
    || capability.operationalState === 'technical_error'
  ) return 'is-blocked';
  if (capability.operationalState === 'approved_not_armed') return 'is-research';
  if (
    capability.operationalState === 'active'
    || capability.operationalState === 'collecting_feedback'
  ) return capability.authorityState === 'coordinator' ? 'is-ready' : 'is-research';
  if (
    capability.operationalState === 'queued_training'
    || capability.operationalState === 'waiting_feedback'
    || capability.operationalState === 'quality_rejected'
  ) return 'is-research';
  if (
    (capability.id === 'causal_ssm' || capability.id === 'patchtst')
    && capability.statusReason === 'NO_ARTIFACT_OR_MATURE_PREQUENTIAL_PREDICTION_OBSERVED'
  ) return 'is-research';
  return statusClass(capability.status);
};

function EmptyEvidence({ reason, compact = false }: { reason: string; compact?: boolean }): React.ReactElement {
  return <div className={`expert-na ${compact ? 'is-compact' : ''}`} role="status" data-watermark="N/A">
    <b>N/A</b>
    <span>{expertReasonLabel(reason)}</span>
  </div>;
}

function EvidenceWindowCard({ label, evidence }: {
  label: string;
  evidence: ExpertWindowEvidence;
}): React.ReactElement {
  return <article className="expert-window-card">
    <header>
      <strong>{label}</strong>
      <span className={evidence.eligible ? 'is-ready' : 'is-blocked'}>
        {evidence.eligible === true ? 'واجد گیت' : evidence.eligible === false ? 'رد گیت' : 'N/A'}
      </span>
    </header>
    <dl>
      <div><dt>نمونهٔ بالغ</dt><dd>{number(evidence.maturePredictions, 0)}</dd></div>
      <div><dt>پیش‌بینی فعال</dt><dd>{number(evidence.activePredictions, 0)}</dd></div>
      <div><dt>تصمیم مستقل</dt><dd>{number(evidence.independentDecisions, 0)}</dd></div>
      <div><dt>روز مستقل</dt><dd>{number(evidence.independentDays, 0)}</dd></div>
      <div><dt>Hit جهت فعال</dt><dd>{percent(evidence.activeHitRate)}</dd></div>
      <div><dt>بازده جهت‌دار خالص</dt><dd className={(evidence.netDirectionalReturn ?? 0) < 0 ? 'is-negative' : 'is-positive'}>{signedPercent(evidence.netDirectionalReturn)}</dd></div>
      <div><dt>میانگین بازده</dt><dd>{signedPercent(evidence.averageDirectionalReturn, 3)}</dd></div>
      <div><dt>امتیاز Router</dt><dd>{number(evidence.score, 4)}</dd></div>
    </dl>
    <small>آخرین شاهد: {date(evidence.lastEvidenceAt)}</small>
    {evidence.reasons?.length ? <p>{evidence.reasons.map(expertReasonLabel).join(' · ')}</p> : null}
  </article>;
}

function ConformalCard({ summary }: { summary: ExpertConformalSummary }): React.ReactElement {
  const available = summary.status === 'available'
    && finite(summary.targetCoverage) !== null
    && finite(summary.empiricalCoverage) !== null;
  return <article className="expert-conformal-card" data-scope={summary.scopeKey}>
    <header>
      <div><strong>{summary.symbol}</strong><span>{summary.horizon} · {regimeLabels[summary.regime ?? ''] ?? summary.regime}</span></div>
      <span className={available ? 'is-ready' : 'is-blocked'}>{statusLabel(summary.status)}</span>
    </header>
    {!available ? <EmptyEvidence compact reason={summary.statusReason ?? 'CONFORMAL_STATUS_REASON_NOT_RECORDED'} /> : <>
      <div className="expert-coverage-bars" role="img" aria-label={`پوشش هدف و تجربی Conformal برای ${summary.symbol} ${summary.horizon}`}>
        <div>
          <span>هدف</span>
          <i><b style={{ width: `${Math.max(0, Math.min(100, (summary.targetCoverage ?? 0) * 100))}%` }} /></i>
          <strong>{percent(summary.targetCoverage)}</strong>
        </div>
        <div>
          <span>تجربی</span>
          <i><b className={summary.driftAlert ? 'is-alert' : ''} style={{ width: `${Math.max(0, Math.min(100, (summary.empiricalCoverage ?? 0) * 100))}%` }} /></i>
          <strong>{percent(summary.empiricalCoverage)}</strong>
        </div>
      </div>
      <dl>
        <div><dt>اندازهٔ میانگین Set</dt><dd>{number(summary.meanSetSize, 2)}</dd></div>
        <div><dt>نرخ Abstain</dt><dd>{percent(summary.abstainRate)}</dd></div>
        <div><dt>Drift پوشش</dt><dd className={summary.driftAlert ? 'is-negative' : ''}>{signedPercent(summary.coverageDrift)}</dd></div>
        <div><dt>نمونه ارزیابی</dt><dd>{number(summary.evaluationSamples, 0)}</dd></div>
      </dl>
      <small>آخرین شاهد: {date(summary.lastEvidenceAt)} · هشدار Drift: {summary.driftAlert ? 'بله' : 'خیر'}</small>
    </>}
  </article>;
}

function MatrixWeight({ capability }: { capability: ExpertCapability }): React.ReactElement {
  if (capability.id === 'lightgbm_coordinator') {
    return <span title="این عدد باقی‌ماندهٔ تصمیم Coordinator است، نه وزن Router خارجی.">باقی‌ماندهٔ تصمیم ۸۵–۱۰۰٪</span>;
  }
  const shadowWeight = expertDisplayWeight(capability);
  const demoWeight = finite(capability.currentDemoAdvisoryWeight);
  return shadowWeight === null && demoWeight === null
    ? <span className="expert-value-na" title={capability.currentWeightBasis}>N/A</span>
    : <span title="D = وزن مؤثر بالقوه در Demo؛ S = وزن Shadow">D {percent(demoWeight)} · S {percent(shadowWeight)}</span>;
}

const executionAuthorityLabel = (capability: ExpertCapability): string => {
  if (capability.id === 'lightgbm_coordinator') {
    if (capability.operationalState === 'execution_active') return 'Unified · واجد اجرا';
    if (capability.operationalState === 'approved_not_armed') return 'Bundle مصوب · اجرا خاموش';
    if (capability.operationalState === 'no_approved_bundle') return 'فاقد Bundle مصوب';
    return 'نامعلوم · Fail-closed';
  }
  if (capability.authorityState === 'feature_provider') return 'ویژگی؛ بدون سفارش';
  if (capability.authorityState === 'monitor') return 'پایش؛ بدون سفارش';
  if (capability.authorityState === 'bounded_demo_advisory') return 'رأی محدود؛ بدون سفارش';
  if (capability.authorityState === 'shadow_only') return 'Shadow؛ بدون سفارش';
  return capability.executionAllowed ? 'فقط مسیر Unified' : 'ندارد';
};

function RouterWeightHistory({
  series
}: {
  series: ReturnType<typeof expertRoutingHistorySeries>;
}): React.ReactElement {
  if (!series.length) return <EmptyEvidence reason="NO_CAUSAL_ROUTER_WEIGHT_HISTORY_FOR_SELECTED_EXPERT" />;
  return <div className="expert-history-series-list">{series.map((item) => {
    const usable = item.points.filter((point) =>
      finite(point.demoAdvisoryWeight) !== null || finite(point.qualifiedShadowWeight) !== null
    );
    if (!usable.length) return <article className="expert-history-series" key={item.continuityKey}>
      <header><strong>{item.symbol} · {item.horizon}</strong><span>{regimeLabels[item.regime] ?? item.regime}</span></header>
      <EmptyEvidence compact reason="ROUTER_HISTORY_POINTS_HAVE_NO_MEASURED_WEIGHT" />
    </article>;
    const x = (index: number): number => usable.length <= 1 ? 180 : 12 + index * 336 / (usable.length - 1);
    const y = (value: number): number => 64 - Math.max(0, Math.min(.15, value)) / .15 * 52;
    const path = (key: 'demoAdvisoryWeight' | 'qualifiedShadowWeight'): string => usable.flatMap((point, index) => {
      const value = finite(point[key]);
      return value === null ? [] : [`${index === 0 ? 'M' : 'L'}${x(index).toFixed(2)},${y(value).toFixed(2)}`];
    }).join(' ');
    const demoPath = path('demoAdvisoryWeight');
    const shadowPath = path('qualifiedShadowWeight');
    const latest = usable.at(-1);
    return <article className="expert-history-series" key={item.continuityKey} data-scope={item.scopeKey}>
      <header>
        <div><strong>{item.symbol} · {item.horizon}</strong><span>{regimeLabels[item.regime] ?? item.regime}</span></div>
        <small>Demo {percent(latest?.demoAdvisoryWeight)} · Shadow {percent(latest?.qualifiedShadowWeight)}</small>
      </header>
      <svg viewBox="0 0 360 78" role="img" aria-label={`تاریخچه وزن ${item.symbol} ${item.horizon} ${item.regime}`}>
        {[0, .05, .10, .15].map((value) => <g key={value}>
          <line x1="12" x2="348" y1={y(value)} y2={y(value)} />
          <text x="8" y={y(value) - 2}>{Math.round(value * 100)}%</text>
        </g>)}
        {shadowPath ? <path className="is-shadow" d={shadowPath} /> : null}
        {demoPath ? <path className="is-demo" d={demoPath} /> : null}
        {usable.map((point, index) => {
          const value = finite(point.demoAdvisoryWeight);
          return value === null ? null : <circle key={`${point.asOf}-${index}`} cx={x(index)} cy={y(value)} r="2.4"><title>{`${date(point.asOf)} · Demo ${percent(value)}`}</title></circle>;
        })}
      </svg>
      <small>نسل: {item.expertLineageKey ?? 'N/A'} · {usable.length} snapshot علّی · آخرین شاهد {date(latest?.lastEvidenceAt)}</small>
    </article>;
  })}</div>;
}

function ProbabilityComparison({
  label,
  before,
  after
}: {
  label: string;
  before: number | null;
  after: number | null;
}): React.ReactElement {
  return <div className="expert-probability-comparison">
    <span>{label}</span>
    <div><i className="is-before" style={{ width: `${Math.max(0, Math.min(100, (before ?? 0) * 100))}%` }} /></div>
    <b>{percent(before)}</b>
    <div><i className="is-after" style={{ width: `${Math.max(0, Math.min(100, (after ?? 0) * 100))}%` }} /></div>
    <b>{percent(after)}</b>
  </div>;
}

function ExpertDecisionImpact({
  analytics,
  selectedExpertId
}: {
  analytics: UnifiedMarketAnalytics | null | undefined;
  selectedExpertId: string | null;
}): React.ReactElement {
  const points = expertBlendDecisionPoints(analytics);
  const latest = points.at(-1);
  const audit = latest?.audit;
  const baseline = audit?.baseline?.probabilities;
  const final = audit?.final?.probabilities;
  const applied = points.filter((point) => point.audit.applied === true).length;
  const changed = points.filter((point) => point.audit.changedAction === true).length;
  const abstained = points.filter((point) => point.audit.abstain === true).length;
  const zeroReasons = expertBlendZeroWeightReasons(points).slice(0, 5);
  const selectedInfluence = selectedExpertId
    ? (audit?.perHorizon ?? []).flatMap((horizon) =>
        (horizon.experts ?? []).filter((expert) => expert.expertId === selectedExpertId)
      )
    : [];
  const association = parseExpertPnlAssociation(analytics?.expertPnlAssociation);
  const pnl = association?.experts.find((item) => item.expertId === selectedExpertId) ?? null;

  return <div className="expert-impact-grid">
    <article className="chart-panel expert-decision-impact">
      <div className="chart-panel-title"><div><strong>اثر واقعی متخصص‌ها در تصمیم Unified</strong></div><small>BEFORE / AFTER · BOUNDED DEMO</small></div>
      {!latest || !audit || !baseline || !final ? <EmptyEvidence reason="NO_VALID_EXPERT_BLEND_AUDIT_IN_DECISION_WINDOW" /> : <>
        <div className="expert-impact-kpis">
          <span><small>Audit معتبر</small><b>{number(points.length, 0)}</b></span>
          <span><small>اعمال‌شده</small><b>{number(applied, 0)}</b></span>
          <span><small>تغییر Action</small><b>{number(changed, 0)}</b></span>
          <span><small>Abstain</small><b>{number(abstained, 0)}</b></span>
          <span><small>وزن خارجی آخر</small><b>{percent(audit.effectiveExternalWeight)}</b></span>
          <span><small>اختلاف‌نظر</small><b>{percent(audit.disagreement)}</b></span>
        </div>
        <div className="expert-probability-head"><span>کلاس</span><span>قبل از متخصص‌ها</span><span>بعد از متخصص‌ها</span></div>
        <ProbabilityComparison label="Buy" before={finite(baseline.buy)} after={finite(final.buy)} />
        <ProbabilityComparison label="No-trade" before={finite(baseline.flat)} after={finite(final.flat)} />
        <ProbabilityComparison label="Sell" before={finite(baseline.sell)} after={finite(final.sell)} />
        <p className="expert-policy-note">آخرین تصمیم: {latest.symbol} · {date(latest.timestamp)} · {audit.baseline?.action ?? 'N/A'} → {audit.final?.action ?? 'N/A'} · Edge {number(audit.baseline?.edgeR, 3)}R → {number(audit.final?.edgeR, 3)}R</p>
        {selectedExpertId ? <div className="expert-selected-influence">
          <b>سهم {selectedExpertId} در آخرین تصمیم</b>
          {selectedInfluence.length ? selectedInfluence.map((expert) => <span key={`${expert.horizon}-${expert.modelVersion}`}>
            {expert.horizon}: وزن مؤثر {percent(expert.effectiveWeight)} · Router {percent(expert.routerWeight)} · شاهد بالغ {number(expert.evidence?.maturePredictions, 0)}
          </span>) : <span>N/A؛ این متخصص در آخرین Audit هم‌زمان/هم‌قرارداد سهمی نداشته است.</span>}
        </div> : null}
      </>}
    </article>

    <article className="chart-panel expert-pnl-association">
      <div className="chart-panel-title"><div><strong>ارتباط وزن با نتیجهٔ بسته‌شده Demo</strong></div><small>NOT CAUSAL ATTRIBUTION</small></div>
      {!association || association.availability !== 'available' || !pnl ? <EmptyEvidence reason={association?.statusReason ?? 'EXPERT_PNL_ASSOCIATION_CONTRACT_NOT_AVAILABLE'} /> : <>
        <dl className="expert-facts">
          <div><dt>معاملهٔ متأثر</dt><dd>{number(pnl.influencedTrades, 0)}</dd></div>
          <div><dt>نمونه PnL واقعی</dt><dd>{number(pnl.realizedPnlSamples, 0)}</dd></div>
          <div><dt>برد / باخت</dt><dd>{number(pnl.wins, 0)} / {number(pnl.losses, 0)}</dd></div>
          <div><dt>میانگین وزن مؤثر</dt><dd>{percent(pnl.averageEffectiveWeight)}</dd></div>
          <div><dt>PnL ضرب‌در وزن</dt><dd>{number(pnl.weightedRealizedPnl, 4)}</dd></div>
          <div><dt>Reward ضرب‌در وزن</dt><dd>{number(pnl.weightedRewardReturn, 6)}</dd></div>
        </dl>
        <small>آخرین معامله بسته‌شده: {date(pnl.lastClosedAt)}</small>
      </>}
      <p className="expert-policy-note">این عدد فقط همبستگیِ PnL با میزان مشارکت ثبت‌شده در DemoExperience است؛ چون معاملهٔ counterfactual بدون متخصص اجرا نشده، سود افزایشی یا رابطهٔ علّی ادعا نمی‌شود.</p>
      {zeroReasons.length ? <div className="expert-zero-reasons"><b>علت‌های رایج وزن صفر</b>{zeroReasons.map((item) => <span key={item.reason}>{expertReasonLabel(item.reason)} · {number(item.count, 0)}</span>)}</div> : null}
    </article>
  </div>;
}

export function ExpertPortfolioCharts({
  portfolio: rawPortfolio,
  analytics,
  initialExpertId,
  activeTraining
}: Props): React.ReactElement {
  const portfolio = useMemo(() => parseExpertPortfolio(rawPortfolio), [rawPortfolio]);
  const capabilities = portfolio?.capabilities ?? [];
  const materialization = portfolio?.materialization ?? null;
  const materializationState = !materialization || materialization.complete !== true
    ? 'incomplete'
    : (materialization.stale !== true && materialization.stale !== false)
      || finite(materialization.ageSeconds) === null
      ? 'unknown'
    : materialization.stale === true
      ? 'stale'
      : materialization.refreshInProgress === true
        ? 'refreshing'
        : 'fresh';
  const defaultExpertId = capabilities.find((item) =>
    item.id === initialExpertId
  )?.id ?? capabilities.find((item) =>
    !item.status?.startsWith('blocked_') && item.evidence?.lastEvidenceAt
  )?.id ?? capabilities[0]?.id ?? '';
  const [requestedExpertId, setRequestedExpertId] = useState(defaultExpertId);
  const selected = capabilities.find((item) => item.id === requestedExpertId)
    ?? capabilities.find((item) => item.id === defaultExpertId)
    ?? null;
  const counts = expertStatusCounts(capabilities);
  const watermark = expertPortfolioWatermark(portfolio);
  const windows = expertEvidenceWindows(selected);
  const routingRows = selected?.id ? expertRoutingRows(portfolio, selected.id) : [];
  const conformalRows = selected?.id ? expertConformalRows(portfolio, selected.id) : [];
  const routerHistory = portfolio?.routing?.history;
  const demoAdvisoryConfigured = (portfolio?.routing?.scopes ?? []).some((scope) =>
    scope.demoAdvisory?.configured === true
  );
  const routingHistory = selected?.id ? expertRoutingHistorySeries(portfolio, selected.id) : [];
  const researchRows = selected?.researchEvidence?.rows ?? [];
  const historicalEvaluation = selected?.historicalEvaluation ?? null;
  const historicalMetrics = historicalEvaluation?.metrics ?? null;
  const historicalMaeBaseline = finite(historicalMetrics?.zeroReturnBaselineMae);
  const historicalMaeImprovement = finite(historicalMetrics?.maeImprovementVsZeroReturn);
  const historicalMaeImprovementRatio = historicalMaeBaseline !== null
    && historicalMaeBaseline > 0
    && historicalMaeImprovement !== null
      ? Math.max(-1, Math.min(1, historicalMaeImprovement / historicalMaeBaseline))
      : null;
  const researchMaximumDelta = Math.max(
    0,
    ...researchRows.flatMap((row) => {
      const value = finite(row.lockedOosNetReturnDifference);
      return value === null ? [] : [Math.abs(value)];
    })
  );

  if (!portfolio) return <section className="card expert-portfolio" aria-labelledby="expert-portfolio-title">
    <div className="chart-section-head">
      <div><span className="eyebrow">EXPERT PORTFOLIO</span><h2 id="expert-portfolio-title">سبد متخصص‌های الگوریتمی</h2></div>
    </div>
    <div className="chart-empty chart-error" role="alert"><span>!</span><p>قرارداد تله‌متری سبد متخصص‌ها در دسترس نیست یا معتبر نیست؛ هیچ نمودار جایگزین ساخته نشد.</p></div>
  </section>;

  return <section className="card expert-portfolio" aria-labelledby="expert-portfolio-title">
    <div className="chart-section-head expert-portfolio-head">
      <div>
        <span className="eyebrow">ALGORITHM EXPERT PORTFOLIO · SHADOW EVIDENCE + BOUNDED DEMO ADVISORY</span>
        <h2 id="expert-portfolio-title">سبد متخصص‌ها، Router و سنجش عدم‌قطعیت</h2>
        <p className="muted">این بخش شاهد واقعی prequential، وزن Shadow و سهم محدود Demo را جدا نمایش می‌دهد. Router، Conformal و Challengerها مجوز مستقل ارسال سفارش یا ارتقای خودکار ندارند.</p>
      </div>
      <div className="expert-source-watermark" data-source="lastEvidenceAt">
        <small>Source watermark · lastEvidenceAt</small>
        <b>{date(watermark)}</b>
        <span className={watermark ? 'is-ready' : 'is-blocked'}>{watermark ? 'شاهد ثبت‌شده' : 'N/A · بدون شاهد'}</span>
      </div>
    </div>

    <div
      className={`expert-authority-banner ${materializationState === 'fresh' ? 'is-ready' : 'is-warning'}`}
      data-materialization-state={materializationState}
      data-materialization-complete={String(materialization?.complete === true)}
      data-materialization-refresh={String(materialization?.refreshInProgress === true)}
      role={materializationState === 'fresh' ? 'status' : 'alert'}
    >
      <strong>وضعیت Snapshot واقعی Expert Router</strong>
      <span>
        {materializationState === 'incomplete'
          ? 'Materialization هنوز کامل نیست؛ Scopeهای ناقص حق وزن‌دهی ندارند و مسیر Fail-closed می‌ماند.'
          : materializationState === 'unknown'
            ? 'قرارداد تازگی Snapshot کامل نیست؛ تا ثبت صریح stale و ageSeconds وضعیت تازه فرض نمی‌شود.'
          : materializationState === 'stale'
            ? `Snapshot قدیمی است (${number(materialization?.ageSeconds, 0)} ثانیه)؛ ${materialization?.refreshInProgress ? 'بازسازی در حال اجراست.' : 'بازسازی هنوز شروع نشده است.'}`
            : materializationState === 'refreshing'
              ? `Snapshot کامل است و بازسازی تازه در پس‌زمینه اجرا می‌شود؛ سن فعلی ${number(materialization?.ageSeconds, 0)} ثانیه است.`
              : `Snapshot کامل و تازه است؛ سن فعلی ${number(materialization?.ageSeconds, 0)} ثانیه است.`}
      </span>
      <small>
        قرارداد نمونه‌برداری: {materialization?.samplingContract ?? 'N/A'} · ردیف مصرف‌شده: {number(materialization?.rowsLoaded, 0)} · وضعیت: {materialization?.statusReason ?? 'N/A'}
      </small>
    </div>

    <div className="chart-kpis expert-portfolio-kpis">
      <span><small>کل قابلیت‌ها</small><b>{number(counts.total, 0)}</b></span>
      <span className="is-positive"><small>آماده</small><b>{number(counts.ready, 0)}</b></span>
      <span className="is-warning"><small>پژوهشی Shadow</small><b>{number(counts.research, 0)}</b></span>
      <span className="is-negative"><small>مسدود</small><b>{number(counts.blocked, 0)}</b></span>
      <span><small>مدل واجد اجرای فعلی</small><b>{number(counts.executionAllowed, 0)}</b></span>
      <span><small>حالت Runtime</small><b>{portfolio.runtime?.configuredMode ?? 'N/A'}</b></span>
    </div>

    <div className="expert-authority-banner" data-execution-authority={portfolio.executionAuthority}>
      <strong>مرز اجرای سفارش · وضعیت واقعی Bundle فعلی</strong>
      <span>
        Bundle مصوب هم‌قرارداد: {portfolio.runtime?.currentBundleStatusObserved !== true
          ? 'نامعلوم (Fail-closed)'
          : portfolio.runtime.currentApprovedBundleAvailable === true ? 'آماده' : 'ندارد'}
        {' · '}واجد اجرای مدل: {portfolio.runtime?.currentExecutionEligible === true ? 'بله' : 'خیر'}
        {' · '}تنظیم مسیر Demo: {portfolio.runtime?.coordinatorExecutionConfigured === true ? 'روشن' : 'خاموش'}
        {' · '}Live: {portfolio.runtime?.liveTradingEnabled === true ? 'روشن' : portfolio.runtime?.liveTradingEnabled === false ? 'خاموش' : 'N/A'}
      </span>
      <small>
        حالت inference: {portfolio.runtime?.currentInferenceMode ?? 'N/A'} · اختیار مستقیم Router: {portfolio.shadowOnly ? 'ندارد' : 'N/A'} · سهم محدود Demo: {demoAdvisoryConfigured ? 'پیکربندی‌شده' : 'غیرفعال/بدون Scope'}
        {(portfolio.runtime?.currentBundleBlockReasons ?? []).length
          ? ` · مانع: ${(portfolio.runtime?.currentBundleBlockReasons ?? []).map(expertReasonLabel).join('، ')}`
          : ''}
      </small>
    </div>

    <div className="expert-selector" role="group" aria-label="انتخاب متخصص برای مشاهده جزئیات">
      {capabilities.map((capability) => <button
        key={capability.id}
        type="button"
        className={`${capability.id === selected?.id ? 'is-selected' : ''} ${capabilityStatusClass(capability, activeTraining)}`}
        aria-pressed={capability.id === selected?.id}
        onClick={() => setRequestedExpertId(capability.id ?? '')}
      >
        <span>{capability.displayName}</span>
        <small>{capabilityStatusLabel(capability, activeTraining)}</small>
      </button>)}
    </div>

    {!capabilities.length ? <EmptyEvidence reason="NO_EXPERT_CAPABILITIES_RECORDED" /> : <>
      <div className="chart-panel expert-status-panel">
        <div className="chart-panel-title"><div><strong>ماتریس وضعیت کل سبد</strong></div><small>«شاهد بالغ» خروجی برچسب‌خوردهٔ واقعی است؛ تعداد ردیف‌های آموزش نیست. N/A یعنی اندازه‌گیری نشده.</small></div>
        <div className="expert-status-matrix" role="table" aria-label="وضعیت همه قابلیت‌های سبد متخصص‌ها">
          <div className="expert-status-row is-header" role="row">
            <span>متخصص</span><span>خانواده</span><span>وضعیت عملیاتی</span><span title="پیش‌بینی بالغ و برچسب‌خورده؛ نه ردیف آموزش">شاهد بالغ</span><span>وزن Router / باقی‌مانده</span><span>اختیار فعلی</span><span>آخرین شاهد</span>
          </div>
          {capabilities.map((capability) => <div className="expert-status-row" role="row" data-expert-id={capability.id} key={capability.id}>
            <span><b>{capability.displayName}</b><small>{roleLabel(capability.role)}</small></span>
            <span>{familyLabel(capability.family)}</span>
            <span className={capabilityStatusClass(capability, activeTraining)}>{capabilityStatusLabel(capability, activeTraining)}</span>
            <span>{number(capability.dataReadiness?.observations, 0)}</span>
            <span><MatrixWeight capability={capability} /></span>
            <span>{executionAuthorityLabel(capability)}</span>
            <span>{date(capability.evidence?.lastEvidenceAt)}</span>
          </div>)}
        </div>
      </div>

      {selected ? <>
        <ExpertDecisionImpact analytics={analytics} selectedExpertId={selected.id ?? null} />
        <div className="expert-selected-head">
          <div><span>متخصص انتخاب‌شده</span><h3>{selected.displayName}</h3><p>{roleLabel(selected.role)}</p></div>
          <span className={capabilityStatusClass(selected, activeTraining)}>{capabilityStatusLabel(selected, activeTraining)}</span>
        </div>

        <div className="expert-readiness-grid">
          <article className="chart-panel">
            <div className="chart-panel-title"><div><strong>آمادگی داده و وابستگی</strong></div><small>{selected.id}</small></div>
            <dl className="expert-facts">
              <div><dt>وضعیت عملیاتی</dt><dd>{capabilityStatusLabel(selected, activeTraining)}</dd></div>
              <div><dt>آمادگی داده</dt><dd>{statusLabel(selected.dataReadiness?.status)}</dd></div>
              <div><dt>شاهد بالغ</dt><dd>{number(selected.dataReadiness?.observations, 0)} (نه ردیف آموزش)</dd></div>
              <div><dt>وابستگی</dt><dd>{statusLabel(selected.dependencyReadiness?.status)}</dd></div>
              <div><dt>آرتیفکت مشاهده‌شده</dt><dd>{number(selected.artifactsObserved, 0)}</dd></div>
              <div><dt>خانواده</dt><dd>{familyLabel(selected.family)}</dd></div>
            </dl>
            <p className="expert-reason"><b>علت وضعیت:</b> {expertReasonLabel(selected.statusReason)}</p>
            <p className="expert-reason"><b>داده:</b> {expertReasonLabel(selected.dataReadiness?.reason)}</p>
            <p className="expert-reason"><b>وابستگی:</b> {expertReasonLabel(selected.dependencyReadiness?.reason)}</p>
          </article>
          <article className="chart-panel expert-execution-card">
            <div className="chart-panel-title"><div><strong>اختیار و دامنهٔ اجرا</strong></div><small>EXECUTION AUTHORITY</small></div>
            <strong className={selected.executionAllowed ? 'is-ready' : 'is-blocked'}>{executionAuthorityLabel(selected)}</strong>
            <p>{selected.executionAllowed
              ? 'این قابلیت فقط تحت هماهنگ‌کنندهٔ فعلی، تأیید runtime، بروکر و گاردهای ریسک می‌تواند در تصمیم موجود مشارکت کند.'
              : 'این قابلیت پژوهشی/خدماتی است و نمی‌تواند مستقیم سفارش ایجاد، مدل را promote یا گارد ریسک را دور بزند.'}</p>
            <dl className="expert-facts">
              <div><dt>دامنه</dt><dd>{selected.executionScope ?? 'N/A'}</dd></div>
              {selected.id === 'lightgbm_coordinator' ? <>
                <div><dt>باقی‌ماندهٔ Coordinator</dt><dd>۸۵–۱۰۰٪ از تصمیم</dd></div>
                <div><dt>وزن خارجی Router</dt><dd>جدا از باقی‌مانده؛ سقف کل ۱۵٪</dd></div>
              </> : <>
                <div><dt>وزن Shadow Router</dt><dd>{expertDisplayWeight(selected) === null ? 'N/A' : percent(expertDisplayWeight(selected))}</dd></div>
                <div><dt>وزن Demo Advisory</dt><dd>{finite(selected.currentDemoAdvisoryWeight) === null ? 'N/A' : percent(selected.currentDemoAdvisoryWeight)}</dd></div>
              </>}
            </dl>
          </article>
        </div>

        <div className="chart-panel expert-window-panel">
          <div className="chart-panel-title"><div><strong>شاهد روز / هفته / ماه</strong></div><small>نمونه، Hit و بازده جهت‌دار واقعی</small></div>
          {windows.length ? <div className="expert-window-grid">{windows.map((window) =>
            <EvidenceWindowCard key={window.key} label={window.label} evidence={window.evidence} />
          )}</div> : <EmptyEvidence reason={selected.statusReason ?? 'WINDOW_EVIDENCE_NOT_RECORDED'} />}
        </div>

        {selected.researchEvidence ? <div className="chart-panel expert-research-panel">
          <div className="chart-panel-title">
            <div><strong>آزمون افزایشی Specialist در گذشتهٔ بازار</strong></div>
            <small>Validation + Locked OOS · منبع {selected.researchEvidence.source ?? 'N/A'} · {date(selected.researchEvidence.generatedAt)}</small>
          </div>
          {researchRows.length ? <div className="expert-research-grid">{researchRows.map((row, index) => {
            const delta = finite(row.lockedOosNetReturnDifference);
            const diffusionCoverage = finite(row.lockedOos80IntervalCoverage);
            const width = delta !== null && researchMaximumDelta > 0
              ? Math.min(50, Math.abs(delta) / researchMaximumDelta * 50)
              : 0;
            return <article className="expert-research-card" key={`${row.symbol ?? 'portfolio'}-${index}`}>
              <header>
                <strong>{row.symbol ?? 'Portfolio'}</strong>
                <span className={row.incrementalValueProven ? 'is-ready' : 'is-blocked'}>
                  {row.incrementalValueProven ? 'عبور OOS' : row.status ?? 'N/A'}
                </span>
              </header>
              {delta !== null ? <div
                className="expert-research-delta"
                role="img"
                aria-label={`اختلاف بازده Locked OOS ${row.symbol ?? 'Portfolio'}: ${signedPercent(delta, 3)}`}
              >
                <i
                  className={delta >= 0 ? 'is-positive' : 'is-negative'}
                  style={{
                    left: `${delta >= 0 ? 50 : 50 - width}%`,
                    width: `${width}%`
                  }}
                />
              </div> : diffusionCoverage !== null ? <div
                className="expert-weight-bar"
                role="img"
                aria-label={`پوشش بازه هشتاد درصدی Locked OOS ${row.symbol ?? 'Portfolio'}: ${percent(diffusionCoverage)}`}
              ><i style={{ width: `${Math.max(0, Math.min(100, diffusionCoverage * 100))}%` }} /></div> : <EmptyEvidence compact reason={row.blockers?.[0] ?? 'SPECIALIST_OOS_EVIDENCE_NOT_RECORDED'} />}
              <dl>
                <div><dt>نمونه</dt><dd>{number(row.samples, 0)}</dd></div>
                <div><dt>پنجرهٔ مستقل</dt><dd>{number(row.sourceWindowCount, 0)}</dd></div>
                <div><dt>Δ Validation</dt><dd>{signedPercent(row.validationNetReturnDifference, 3)}</dd></div>
                <div><dt>Δ Locked OOS</dt><dd>{signedPercent(row.lockedOosNetReturnDifference, 3)}</dd></div>
                <div><dt>کران پایین Bootstrap</dt><dd>{signedPercent(row.pairedBlockBootstrap90CiLower, 3)}</dd></div>
                <div><dt>Hit فعال OOS</dt><dd>{percent(row.lockedOosCandidateDirectionalHitRate)}</dd></div>
                <div><dt>بازده Candidate</dt><dd>{signedPercent(row.lockedOosCandidateNetReturn, 3)}</dd></div>
                <div><dt>بازده Baseline</dt><dd>{signedPercent(row.lockedOosBaselineNetReturn, 3)}</dd></div>
                <div><dt>Action فعال</dt><dd>{number(row.lockedOosCandidateActivePredictions, 0)}</dd></div>
                <div><dt>آخرین state</dt><dd>{date(row.latestStateAt)}</dd></div>
                {finite(row.lockedOosSamples) !== null ? <div><dt>نمونهٔ OOS سناریو</dt><dd>{number(row.lockedOosSamples, 0)}</dd></div> : null}
                {finite(row.lockedOosMedianPathMae) !== null ? <div><dt>MAE مسیر مدل</dt><dd>{percent(row.lockedOosMedianPathMae, 4)}</dd></div> : null}
                {finite(row.bootstrapMedianPathMae) !== null ? <div><dt>MAE Bootstrap</dt><dd>{percent(row.bootstrapMedianPathMae, 4)}</dd></div> : null}
                {finite(row.incrementalMedianMaeVsBootstrap) !== null ? <div><dt>بهبود MAE</dt><dd>{signedPercent(row.incrementalMedianMaeVsBootstrap, 4)}</dd></div> : null}
                {finite(row.lockedOosCrps) !== null ? <div><dt>CRPS مدل</dt><dd>{percent(row.lockedOosCrps, 4)}</dd></div> : null}
                {finite(row.bootstrapCrps) !== null ? <div><dt>CRPS Bootstrap</dt><dd>{percent(row.bootstrapCrps, 4)}</dd></div> : null}
                {finite(row.incrementalCrpsVsBootstrap) !== null ? <div><dt>بهبود CRPS</dt><dd>{signedPercent(row.incrementalCrpsVsBootstrap, 4)}</dd></div> : null}
                {diffusionCoverage !== null ? <div><dt>پوشش ۸۰٪</dt><dd>{percent(diffusionCoverage)}</dd></div> : null}
              </dl>
              {row.interpretability?.causalExplanationOnly ? <div className="vision-explanation">
                <strong>توضیح بینایی کندلی</strong>
                <p>این موارد توضیح خروجی مدل‌اند، نه اثبات علت سود و نه مجوز معامله.</p>
                <div className="vision-pattern-grid">
                  {Object.entries(row.interpretability.namedPatterns ?? {})
                    .filter(([, value]) => finite(value) !== null && Number(value) >= .5)
                    .map(([key]) => <span key={key}>{visionPatternLabels[key] ?? key}</span>)}
                  {!Object.values(row.interpretability.namedPatterns ?? {}).some((value) =>
                    finite(value) !== null && Number(value) >= .5)
                    ? <span>الگوی کلاسیک برجسته‌ای ثبت نشد</span>
                    : null}
                </div>
                <div className="vision-attention-strip" role="img" aria-label="توجه مدل به هشت بخش زمانی پنجره کندلی">
                  {(row.interpretability.timeBlockImportance ?? []).map((value, block) => <i
                    key={block}
                    title={`بخش زمانی ${block + 1}: ${percent(value, 1)}`}
                    style={{ height: `${Math.max(4, Math.min(100, (finite(value) ?? 0) * 100))}%` }}
                  />)}
                </div>
                <small>بیشترین توجه: بخش زمانی {finite(row.interpretability.mostAttendedTimeBlock) === null
                  ? 'N/A'
                  : number((finite(row.interpretability.mostAttendedTimeBlock) ?? 0) + 1, 0)} از ۸</small>
              </div> : null}
              {row.blockers?.length ? <p>{row.blockers.map(expertReasonLabel).join(' · ')}</p> : null}
            </article>;
          })}</div> : <EmptyEvidence reason="SPECIALIST_OOS_EVIDENCE_NOT_RECORDED" />}
          <p className="expert-policy-note">این نمودار فقط برتری متخصص نسبت به baseline همان ساعت و نماد را نشان می‌دهد؛ نتیجهٔ Locked OOS یا عبور گیت، مجوز سفارش نیست.</p>
        </div> : null}

        {historicalEvaluation ? <div className="chart-panel expert-research-panel foundation-history-panel">
          <div className="chart-panel-title">
            <div><strong>ارزیابی تاریخی Rolling-Origin مدل Foundation</strong></div>
            <small>{historicalEvaluation.provider ?? 'N/A'} · {historicalEvaluation.modelId ?? 'N/A'} · {date(historicalEvaluation.updatedAt)}</small>
          </div>
          <div className="expert-research-grid">
            <article className="expert-research-card">
              <header>
                <strong>جهت و بازده پس از هزینه</strong>
                <span className={historicalEvaluation.status === 'evaluated' ? 'is-ready' : 'is-blocked'}>{statusLabel(historicalEvaluation.status)}</span>
              </header>
              {finite(historicalMetrics?.activeHitRate) !== null ? <div
                className="expert-weight-bar"
                role="progressbar"
                aria-label={`Hit فعال تاریخی ${selected.displayName}: ${percent(historicalMetrics?.activeHitRate)}`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={(historicalMetrics?.activeHitRate ?? 0) * 100}
              ><i style={{ width: `${(historicalMetrics?.activeHitRate ?? 0) * 100}%` }} /></div> : <EmptyEvidence compact reason={historicalEvaluation.detail ?? 'FOUNDATION_HISTORICAL_METRICS_NOT_RECORDED'} />}
              <dl>
                <div><dt>نمونهٔ تاریخی</dt><dd>{number(historicalMetrics?.samples, 0)}</dd></div>
                <div><dt>پیش‌بینی فعال</dt><dd>{number(historicalMetrics?.activePredictions, 0)}</dd></div>
                <div><dt>روز مستقل</dt><dd>{number(historicalMetrics?.independentDays, 0)}</dd></div>
                <div><dt>Hit فعال</dt><dd>{percent(historicalMetrics?.activeHitRate)}</dd></div>
                <div><dt>بازده خالص جهت‌دار</dt><dd>{signedPercent(historicalMetrics?.netDirectionalReturnAfterCost, 3)}</dd></div>
                <div><dt>میانگین بازده فعال</dt><dd>{signedPercent(historicalMetrics?.averageDirectionalReturnAfterCost, 4)}</dd></div>
              </dl>
            </article>
            <article className="expert-research-card">
              <header><strong>خطای Forecast نسبت به خط مبنا</strong><span>MAE</span></header>
              {historicalMaeImprovementRatio !== null ? <div
                className="expert-research-delta"
                role="img"
                aria-label={`بهبود MAE تاریخی ${selected.displayName}: ${signedPercent(historicalMaeImprovementRatio)}`}
              ><i
                className={historicalMaeImprovementRatio >= 0 ? 'is-positive' : 'is-negative'}
                style={{
                  left: `${historicalMaeImprovementRatio >= 0 ? 50 : 50 - Math.abs(historicalMaeImprovementRatio) * 50}%`,
                  width: `${Math.abs(historicalMaeImprovementRatio) * 50}%`
                }}
              /></div> : <EmptyEvidence compact reason="FOUNDATION_HISTORICAL_MAE_COMPARISON_NOT_RECORDED" />}
              <dl>
                <div><dt>MAE مدل</dt><dd>{number(historicalMetrics?.medianForecastMae, 6)}</dd></div>
                <div><dt>MAE پیش‌بینی صفر</dt><dd>{number(historicalMetrics?.zeroReturnBaselineMae, 6)}</dd></div>
                <div><dt>بهبود مطلق MAE</dt><dd>{number(historicalMetrics?.maeImprovementVsZeroReturn, 6)}</dd></div>
                <div><dt>Brier سه‌کلاسه</dt><dd>{number(historicalMetrics?.brierScore, 4)}</dd></div>
              </dl>
            </article>
            <article className="expert-research-card">
              <header><strong>پوشش بازهٔ احتمالاتی</strong><span>Calibration audit</span></header>
              {finite(historicalMetrics?.intervalCoverage) !== null ? <div
                className="expert-weight-bar"
                role="progressbar"
                aria-label={`پوشش بازه تاریخی ${selected.displayName}: ${percent(historicalMetrics?.intervalCoverage)}`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={(historicalMetrics?.intervalCoverage ?? 0) * 100}
              ><i style={{ width: `${(historicalMetrics?.intervalCoverage ?? 0) * 100}%` }} /></div> : <EmptyEvidence compact reason="FOUNDATION_HISTORICAL_INTERVAL_COVERAGE_NOT_RECORDED" />}
              <dl>
                <div><dt>پوشش بازه</dt><dd>{percent(historicalMetrics?.intervalCoverage)}</dd></div>
                <div><dt>شروع دوره</dt><dd>{date(historicalMetrics?.periodStart)}</dd></div>
                <div><dt>پایان دوره</dt><dd>{date(historicalMetrics?.periodEnd)}</dd></div>
                <div><dt>نسخه مدل</dt><dd>{historicalEvaluation.modelVersion ?? 'N/A'}</dd></div>
              </dl>
            </article>
          </div>
          <p className="expert-policy-note">این نمودار از مبدأهای تاریخیِ جدا و آیندهٔ نگه‌داشته‌شده ساخته شده است، اما عمداً Promotion Evidence نیست؛ وزن Router فقط پس از بازخورد زندهٔ بالغ و هم‌قرارداد ساخته می‌شود.</p>
        </div> : null}

        <div className="expert-portfolio-grid">
          <article className="chart-panel expert-routing-panel">
            <div className="chart-panel-title"><div><strong>وزن‌های فعلی Router</strong></div><small>snapshot مستقل برای symbol / horizon / regime / task</small></div>
            {routingRows.length ? <div className="expert-routing-list">{routingRows.map(({ scope, weight }) => {
              const routeWeight = finite(weight.weight);
              const demoWeight = finite(weight.demoAdvisoryWeight);
              return <article key={scope.scopeKey} className="expert-routing-row" data-scope={scope.scopeKey}>
                <header>
                  <div><strong>{scope.symbol}</strong><span>{scope.horizon} · {regimeLabels[scope.regime ?? ''] ?? scope.regime} · {taskLabels[scope.task ?? ''] ?? scope.task}</span></div>
                  <span className={statusClass(scope.status)}>{statusLabel(scope.status)}</span>
                </header>
                {routeWeight === null ? <EmptyEvidence compact reason="ROUTING_WEIGHT_NOT_RECORDED" /> : <>
                  <div className="expert-weight-bar" role="progressbar" aria-label={`وزن فعلی ${selected.displayName} در ${scope.symbol} ${scope.horizon}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={routeWeight * 100}>
                    <i style={{ width: `${Math.max(0, Math.min(100, routeWeight * 100))}%` }} />
                  </div>
                  <dl>
                    <div><dt>وزن</dt><dd>{percent(routeWeight)}</dd></div>
                    <div><dt>وزن Demo Advisory</dt><dd>{percent(demoWeight)}</dd></div>
                    <div><dt>امتیاز</dt><dd>{number(weight.score, 4)}</dd></div>
                    <div><dt>نمونه Scope</dt><dd>{number(scope.sampleCount, 0)}</dd></div>
                    <div><dt>Drift Hit</dt><dd>{signedPercent(weight.drift?.activeHitRateDelta)}</dd></div>
                    <div><dt>Drift بازده</dt><dd>{signedPercent(weight.drift?.averageDirectionalReturnDelta, 3)}</dd></div>
                    <div><dt>ضریب Drift</dt><dd>{number(weight.drift?.scoreMultiplier, 3)}</dd></div>
                  </dl>
                  <small>آخرین شاهد Scope: {date(scope.lastEvidenceAt)}</small>
                  {(weight.reasons?.length || scope.statusReason) ? <p>{[
                    ...(weight.reasons ?? []),
                    ...(weight.demoColdStartReasons ?? []),
                    ...(scope.statusReason ? [scope.statusReason] : [])
                  ].map(expertReasonLabel).join(' · ')}</p> : null}
                </>}
              </article>;
            })}</div> : <EmptyEvidence reason={selected.statusReason ?? 'NO_ROUTING_SCOPE_FOR_SELECTED_EXPERT'} />}
            <div className="expert-router-history" data-router-history={routerHistory?.availability ?? 'unavailable'}>
              <b>تاریخچهٔ علّی وزن Router</b>
              <span>{expertReasonLabel(routerHistory?.statusReason ?? 'ROUTER_WEIGHT_HISTORY_IS_NOT_YET_PERSISTED')}</span>
              <small>هر خط فقط یک Scope و یک lineage ثابت دارد؛ نماد، افق، سشن یا نسل مدل متفاوت هرگز به هم وصل نمی‌شوند.</small>
            </div>
            <RouterWeightHistory series={routingHistory} />
          </article>

          <article className="chart-panel expert-conformal-panel">
            <div className="chart-panel-title"><div><strong>Adaptive Conformal</strong></div><small>پوشش، اندازه Set، Abstain و Drift</small></div>
            {conformalRows.length ? <div className="expert-conformal-list">{conformalRows.map((summary) =>
              <ConformalCard key={summary.scopeKey} summary={summary} />
            )}</div> : <EmptyEvidence reason={selected.statusReason ?? 'NO_CONFORMAL_SCOPE_FOR_SELECTED_EXPERT'} />}
            <p className="expert-policy-note">Conformal فعلاً تشخیصی و Shadow است؛ پوشش تجربی تضمین IID یا اجازهٔ veto/سفارش نیست.</p>
          </article>
        </div>
      </> : null}
    </>}
  </section>;
}
