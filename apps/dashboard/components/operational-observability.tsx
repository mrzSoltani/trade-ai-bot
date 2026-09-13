'use client';

import { useEffect, useMemo, useState } from 'react';
import {
  getLiveAgents,
  getModelFeedback,
  getResearchStatus,
  getRisk,
  getSystemStatus,
  getUnifiedMarketStatus,
  type LiveAgents,
  type ModelFeedback,
  type ResearchStatus,
  type RiskStatus,
  type SystemStatus,
  type UnifiedMarketStatus
} from '../lib/api';
import {
  buildReadinessGates,
  classifyFreshness,
  deriveDecisionTelemetry,
  type FreshnessResult,
  type OperationalSnapshot
} from '../lib/operational-observability';

type Props = {
  initialSystem?: SystemStatus | null;
  initialResearch?: ResearchStatus | null;
  initialUnified?: UnifiedMarketStatus | null;
  initialRisk?: RiskStatus | null;
  initialFeedback?: ModelFeedback | null;
  initialAgents?: LiveAgents | null;
};

const number = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value)
  ? new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value)
  : 'داده موجود نیست';
const percent = (value: unknown): string => typeof value === 'number' && Number.isFinite(value)
  ? `${number(value * 100)}٪`
  : 'داده موجود نیست';
const timestamp = (value: string | null): string => {
  if (!value) return 'ثبت نشده';
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime())
    ? parsed.toISOString().replace('T', ' ').replace('.000Z', 'Z')
    : 'نامعتبر';
};
const age = (freshness: FreshnessResult): string => {
  if (freshness.state === 'missing') return 'زمان گزارش نشده';
  if (freshness.state === 'future') return 'زمان منبع در آینده است';
  const minutes = (freshness.ageMs ?? 0) / 60_000;
  return minutes < 1 ? 'کمتر از یک دقیقه' : `${number(minutes, minutes < 10 ? 1 : 0)} دقیقه قبل`;
};
const freshnessLabel: Record<FreshnessResult['state'], string> = {
  fresh: 'تازه',
  delayed: 'با تأخیر',
  stale: 'قدیمی',
  missing: 'فاقد داده',
  future: 'ناهماهنگی ساعت'
};
const gateLabel = { ready: 'آماده', blocked: 'مسدود', unknown: 'نامشخص' } as const;

export function OperationalObservability({
  initialSystem = null,
  initialResearch = null,
  initialUnified = null,
  initialRisk = null,
  initialFeedback = null,
  initialAgents = null
}: Props): React.ReactElement {
  const [snapshot, setSnapshot] = useState<OperationalSnapshot>({
    system: initialSystem,
    research: initialResearch,
    unified: initialUnified,
    risk: initialRisk,
    feedback: initialFeedback,
    agents: initialAgents
  });
  const [refreshState, setRefreshState] = useState<'complete' | 'partial'>('complete');
  const [nowMs, setNowMs] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    setNowMs(Date.now());
    const refresh = async (): Promise<void> => {
      const [system, research, unified, risk, feedback, agents] = await Promise.all([
        getSystemStatus(),
        getResearchStatus(),
        getUnifiedMarketStatus(),
        getRisk(),
        getModelFeedback(),
        getLiveAgents()
      ]);
      if (!active) return;
      const values = [system, research, unified, risk, feedback, agents];
      setRefreshState(values.every((value) => value !== null) ? 'complete' : 'partial');
      setSnapshot((current) => ({
        system: system ?? current.system,
        research: research ?? current.research,
        unified: unified ?? current.unified,
        risk: risk ?? current.risk,
        feedback: feedback ?? current.feedback,
        agents: agents ?? current.agents
      }));
      setNowMs(Date.now());
    };
    void refresh();
    // Status projections are compact, but Mongo-backed quality counters do not
    // need second-level polling. Thirty seconds keeps the panel fresh without
    // competing with the trading workers for API/database capacity.
    const timer = setInterval(() => void refresh(), 30_000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const pendingFreshness: FreshnessResult = { state: 'missing', ageMs: null, observedAt: null };
  const candle = nowMs === null ? pendingFreshness : classifyFreshness(snapshot.research?.latestCandleAt, nowMs, 3 * 60_000, 15 * 60_000);
  const tick = nowMs === null ? pendingFreshness : classifyFreshness(snapshot.research?.latestTickAt, nowMs, 2 * 60_000, 10 * 60_000);
  const reaction = nowMs === null ? pendingFreshness : classifyFreshness(snapshot.research?.latestReactionAt, nowMs, 48 * 60 * 60_000, 7 * 24 * 60 * 60_000);
  const freshness = [
    { id: 'candle', label: 'آخرین کندل', value: candle },
    { id: 'tick', label: 'آخرین تیک', value: tick },
    { id: 'reaction', label: 'آخرین برچسب واکنش خبر', value: reaction }
  ];
  const gates = useMemo(() => {
    const derived = buildReadinessGates(snapshot, nowMs ?? 0);
    return nowMs === null
      ? derived.map((gate) => gate.id === 'live_feed'
        ? { ...gate, state: 'unknown' as const, detail: 'در حال همگام‌سازی ساعت مرورگر.' }
        : gate)
      : derived;
  }, [snapshot, nowMs]);
  const telemetry = useMemo(() => deriveDecisionTelemetry(snapshot.unified), [snapshot.unified]);
  const riskEvents = snapshot.risk?.recentEvents ?? [];
  const criticalRisk = riskEvents.filter((event) => event.severity === 'critical').length;
  const warningRisk = riskEvents.filter((event) => event.severity === 'warning').length;
  const feedbackSamples = snapshot.feedback?.overall.labeledPredictions;
  const agentErrors = snapshot.agents?.summary.errors;
  const isLiveReady = gates.find((gate) => gate.id === 'live_execution')?.state === 'ready';
  const isCandidateDemoConfigured = gates.find((gate) => gate.id === 'candidate_demo')?.state === 'ready';

  return <section className="card observability-card">
    <div className="observability-head">
      <div>
        <p className="eyebrow">OBSERVABILITY / NO SYNTHETIC DATA</p>
        <h2>آمادگی عملیاتی، تازگی داده و عدم‌قطعیت</h2>
        <p className="muted">این نما فقط از مقادیر API استفاده می‌کند. «فاقد داده» با صفر واقعی یکی نیست و Live مستقل از آماده‌بودن Paper ارزیابی می‌شود.</p>
      </div>
      <span className={`telemetry-transport transport-${refreshState}`}>{refreshState === 'complete' ? 'همه منابع متصل' : 'پاسخ ناقص؛ آخرین داده معتبر حفظ شد'}</span>
    </div>

    <div className="freshness-grid">
      {freshness.map((item) => <article className={`freshness-card freshness-${item.value.state}`} key={item.id}>
        <div><span className="freshness-dot" /><strong>{item.label}</strong></div>
        <b>{nowMs === null ? 'در حال همگام‌سازی' : freshnessLabel[item.value.state]}</b>
        <span>{nowMs === null ? '—' : age(item.value)}</span>
        <small>{timestamp(item.value.observedAt)}</small>
      </article>)}
    </div>
    <p className="telemetry-note">گیت تازگی فعلاً session-aware نیست؛ در تعطیلی بازار، stale بودن تیک/کندل به‌تنهایی اثبات خرابی نیست.</p>

    <div className="observability-layout">
      <section className="readiness-panel">
        <div className="panel-caption"><strong>گیت‌های آمادگی</strong><span>{gates.filter((gate) => gate.state === 'ready').length} / {gates.length} آماده</span></div>
        <div className="gate-list">
          {gates.map((gate) => <article className={`gate-row gate-${gate.state}`} key={gate.id}>
            <span className="gate-icon">{gate.state === 'ready' ? '✓' : gate.state === 'blocked' ? '×' : '?'}</span>
            <div><strong>{gate.label}</strong><small>{gate.detail}</small></div>
            <b>{gateLabel[gate.state]}</b>
          </article>)}
        </div>
        <div className={`readiness-verdict ${isLiveReady ? 'verdict-ready' : 'verdict-blocked'}`}>
          <strong>Live readiness: {isLiveReady ? 'READY' : 'NOT READY'}</strong>
          <span>MT5 Demo Direct: {isCandidateDemoConfigured ? 'CONFIGURED — account recheck per order' : 'NOT CONFIGURED'}</span>
          <span>{snapshot.system?.liveTradingSupported === false ? 'اجرای حساب واقعی همچنان پشتیبانی/فعال نشده است.' : 'نتیجه Live از ترکیب support، execution flag و legacy lock ساخته شده است.'}</span>
        </div>
      </section>

      <section className="telemetry-panel">
        <div className="panel-caption"><strong>آخرین تصمیم هماهنگ</strong><span>{telemetry.symbol ?? 'فاقد تصمیم'}</span></div>
        {telemetry.timestamp ? <>
          <div className="decision-telemetry-title">
            <span className={`decision-chip decision-${telemetry.decision ?? 'unknown'}`}>{telemetry.decision ?? 'نامشخص'}</span>
            <small>{timestamp(telemetry.timestamp)}</small>
          </div>
          <div className="telemetry-metrics">
            <article><small>Confidence خام</small><b>{percent(telemetry.confidence)}</b></article>
            <article><small>Confidence کالیبره</small><b>{percent(telemetry.calibratedConfidence)}</b></article>
            <article><small>Entropy احتمال headها</small><b>{percent(telemetry.probabilityEntropy)}</b><em>{telemetry.uncertaintySource === 'reported_uncertainty' ? 'مقدار uncertainty گزارش‌شده' : telemetry.uncertaintySource === 'head_probability_entropy' ? 'مشتق از pUp / pFlat / pDown' : 'telemetry ثبت نشده'}</em></article>
            <article><small>اختلاف ensemble</small><b>{percent(telemetry.ensembleDisagreement)}</b></article>
            <article><small>رژیم بازار</small><b>{telemetry.regime ?? 'داده موجود نیست'}</b><em>{telemetry.regimeConfidence === null ? 'regimeProbabilities در API نیست' : percent(telemetry.regimeConfidence)}</em></article>
            <article><small>تصمیم Risk Engine</small><b>{telemetry.riskDecision ?? 'داده موجود نیست'}</b><em>{telemetry.riskPolicyVersion ?? 'نسخه سیاست ثبت نشده'}</em></article>
          </div>
          <div className="quality-strip">
            <span>خبر: <b>{telemetry.newsQuality ?? 'missing'}</b></span>
            <span>کلندر: <b>{telemetry.calendarQuality ?? 'missing'}</b></span>
          </div>
        </> : <div className="telemetry-empty">هنوز تصمیم هماهنگ‌شده‌ای ثبت نشده؛ uncertainty و regime نمونه‌سازی نمی‌شوند.</div>}
      </section>
    </div>

    <div className="evidence-grid">
      <article><small>Feedback بالغ</small><b>{typeof feedbackSamples === 'number' ? number(feedbackSamples, 0) : 'داده موجود نیست'}</b><span>{feedbackSamples ? `Hit-rate فعال ${percent(snapshot.feedback?.overall.activeHitRate)}` : 'برای سنجش عملکرد هنوز نمونه بالغ وجود ندارد.'}</span></article>
      <article><small>Risk events نمایش‌داده‌شده</small><b>{criticalRisk} بحرانی · {warningRisk} هشدار</b><span>Signal مسدود ۲۴h: {typeof snapshot.risk?.blockedSignalsLast24h === 'number' ? number(snapshot.risk.blockedSignalsLast24h, 0) : 'داده موجود نیست'}</span></article>
      <article><small>Agent errors / stale</small><b>{typeof agentErrors === 'number' ? number(agentErrors, 0) : 'داده موجود نیست'}</b><span>{snapshot.agents ? `${number(snapshot.agents.summary.online, 0)} از ${number(snapshot.agents.summary.total, 0)} آنلاین` : 'Agent API پاسخ نداده است.'}</span></article>
      <article><small>نسخه قرارداد داده</small><b className="mono">{snapshot.research?.marketObservationSchemaVersion ?? 'داده موجود نیست'}</b><span className="mono">{snapshot.research?.unifiedStateVersion ?? 'state version missing'}</span></article>
    </div>
  </section>;
}
