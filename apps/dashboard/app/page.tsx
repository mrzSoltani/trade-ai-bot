import { Navigation } from '../components/navigation';
import { LiveControlRoom } from '../components/live-control-room';
import { OperationalObservability } from '../components/operational-observability';
import { LiveChartSuite } from '../components/live-chart-suite';
import { getExecutionStatus, getHealth, getLiveAgents, getModelFeedback, getOverview, getResearchStatus, getRisk, getSystemStatus, getUnifiedMarketStatus } from '../lib/api';

const num = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value)
  ? new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value)
  : '—';
const record = (value: unknown): Record<string, any> => value && typeof value === 'object' ? value as Record<string, any> : {};

export default async function Overview(): Promise<React.ReactElement> {
  const [system, feedback, overview, health, liveAgents, unifiedMarket, research, risk, execution] = await Promise.all([
    getSystemStatus(),
    getModelFeedback(),
    getOverview(),
    getHealth(),
    getLiveAgents(),
    getUnifiedMarketStatus(),
    getResearchStatus(),
    getRisk(),
    getExecutionStatus()
  ]);
  const feedbackOverall = feedback?.overall;
  const demoPerformance = record(overview?.demoPerformance);
  const demoMetrics = record(demoPerformance.metrics);
  const healthServices = record(health?.services);
  const availableServices = Object.values(healthServices).filter((item) => record(item).available === true).length;
  const candidateDemoDirectConfigured = system?.candidateDemoOrderExecutionConfigured === true
    && unifiedMarket?.candidateDemoExecutionConfigured === true
    && unifiedMarket?.inferenceMode === 'candidate_demo';
  const anyBrokerExecutionConfigured = candidateDemoDirectConfigured || system?.brokerOrderExecutionEnabled === true;
  const apiConnected = system !== null || health !== null;

  return (
    <main className="shell">
      <Navigation />
      <section className="hero">
        <div>
          <p className="eyebrow">مرکز کنترل خودکار</p>
          <h1>وضعیت زنده سیستم و مدل‌ها</h1>
          <p className="muted">هر ۳۰ ثانیه تازه می‌شود؛ همه اعداد مستقیماً از API و MongoDB هستند.</p>
        </div>
        <span className={`pill ${apiConnected ? 'good' : 'bad'}`}>{apiConnected ? (system ? 'API متصل' : 'API متصل؛ وضعیت کامل در حال بازیابی') : 'API قطع'}</span>
      </section>

      <section className={`notice ${anyBrokerExecutionConfigured ? 'notice-warn' : 'notice-safe'}`}>
        <strong>اجرای سفارش MT5:</strong> {candidateDemoDirectConfigured
          ? 'فقط برای Unified Candidate و فقط روی حساب Demo تأییدشده فعال است؛ نوع واقعی حساب پیش از هر سفارش دوباره کنترل می‌شود.'
          : system?.brokerOrderExecutionEnabled
            ? `یک مسیر سفارش در حالت ${system.tradingMode} پیکربندی شده است.`
            : `قفل است؛ مدل یکپارچه فقط ${system?.unifiedPaperEnabled ? 'paper/shadow' : 'shadow'} اجرا می‌شود.`}
      </section>

      <OperationalObservability
        initialSystem={system}
        initialResearch={research}
        initialUnified={unifiedMarket}
        initialRisk={risk}
        initialFeedback={feedback}
        initialAgents={liveAgents}
      />

      <div className="metrics">
        <article className="metric"><span>مسیر تصمیم‌گیری</span><strong>Unified</strong><small>{unifiedMarket?.inferenceMode ?? 'status unavailable'}</small></article>
        <article className="metric"><span>Headهای چندافقی</span><strong>{num(unifiedMarket?.heads?.length, 0)}</strong><small>۵ / ۱۵ / ۳۰ دقیقه</small></article>
        <article className="metric"><span>پیش‌بینی برچسب‌خورده</span><strong>{num(feedbackOverall?.labeledPredictions, 0)}</strong><small>فعال: {num(feedbackOverall?.activePredictions, 0)}</small></article>
        <article className="metric"><span>معاملات واقعی MT5 Demo</span><strong>{num(demoMetrics.closedTrades, 0)} معامله</strong><small>PnL ثبت‌شده: {num(demoMetrics.totalPnl)}</small></article>
        <article className="metric"><span>پوزیشن MT5 Demo</span><strong>{num(execution?.openPositions?.length, 0)}</strong><small>فقط مسیر Unified</small></article>
        <article className="metric"><span>سرویس‌های در دسترس</span><strong>{num(availableServices, 0)}</strong><small>حالت کم‌حافظه</small></article>
      </div>

      <LiveChartSuite
        initialOverview={overview}
        initialExecution={execution}
        initialModelAnalytics={null}
        initialTrainingProgress={null}
        initialModelRecent={null}
        initialLanguageProgress={null}
        initialRlShadow={null}
        initialDecisionLearning={null}
      />

      <LiveControlRoom initialAgents={liveAgents} initialUnified={unifiedMarket} />
    </main>
  );
}
