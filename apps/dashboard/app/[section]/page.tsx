import { Navigation, sectionLabels } from '../../components/navigation';
import {
  getLiveAgents,
  getEconomicEvents,
  getExecutionStatus,
  getModelFeedback,
  getModelRecent,
  getModelStatus,
  getNews,
  getNewsClusters,
  getPaper,
  getResearchStatus,
  getRisk,
  getSignals,
  getSystemStatus,
  getUnifiedMarketStatus,
  getUnifiedTrainingProgress
} from '../../lib/api';
import { LiveControlRoom } from '../../components/live-control-room';
import { OperationalObservability } from '../../components/operational-observability';
import { TrainingProgress } from '../../components/training-progress';
import { NeuralChallengerBadge, NeuralChallengerDetails } from '../../components/neural-challenger';
import { isNeuralChallenger } from '../../lib/neural-challenger';

const record = (value: unknown): Record<string, any> => value && typeof value === 'object' ? value as Record<string, any> : {};
const list = (value: unknown): any[] => Array.isArray(value) ? value : [];
const num = (value: unknown, digits = 2): string => typeof value === 'number' && Number.isFinite(value)
  ? new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value)
  : '—';
const pct = (value: unknown): string => typeof value === 'number' && Number.isFinite(value) ? `${num(value * 100)}٪` : '—';
const time = (value: unknown): string => typeof value === 'string' ? new Date(value).toLocaleString('fa-IR') : '—';
const metric = (metrics: Record<string, number>, key: string): number | undefined => metrics[key];
const newsLabels: Record<string, string> = {
  low: 'کم', medium: 'متوسط', high: 'زیاد',
  central_bank: 'بانک مرکزی', inflation: 'تورم', labor_market: 'بازار کار', growth: 'رشد',
  activity: 'فعالیت اقتصادی', consumption: 'مصرف', trade: 'تجارت خارجی', housing: 'مسکن',
  fiscal: 'سیاست مالی', geopolitical: 'ژئوپلیتیک', commodity: 'کالا', corporate_market: 'سهام و شرکت‌ها',
  market_news: 'تحولات بازار', other: 'سایر', scheduled: 'زمان‌بندی‌شده', pre_release: 'پیش از انتشار',
  released: 'منتشرشده', revised: 'بازبینی‌شده', commentary: 'اظهارنظر', immediate: 'فوری',
  intraday: 'درون‌روز', multiday: 'چندروزه', structural: 'بلندمدت', hawkish: 'انقباضی',
  dovish: 'انبساطی', mixed: 'ترکیبی', neutral: 'خنثی', unknown: 'نامشخص',
  risk_on: 'ریسک‌پذیر', risk_off: 'ریسک‌گریز', actual: 'واقعی', forecast: 'پیش‌بینی',
  previous: 'قبلی', change: 'تغییر', target: 'هدف'
};
const newsLabel = (value: unknown): string => newsLabels[String(value)] ?? String(value ?? '—');

function Empty({ text = 'هنوز داده‌ای ثبت نشده است.' }: { text?: string }): React.ReactElement {
  return <p className="empty">{text}</p>;
}

async function Models(): Promise<React.ReactElement> {
  const [status, recent, feedback] = await Promise.all([getModelStatus(), getModelRecent(), getModelFeedback()]);
  const model = status?.latestModel;
  const neural = status?.latestNeuralChallenger;
  const metrics = model?.validationMetrics ?? {};
  return (
    <>
      <div className="metrics">
        <article className="metric"><span>نسخه‌ها</span><strong>{num(status?.versions, 0)}</strong></article>
        <article className="metric"><span>Predictionها</span><strong>{num(status?.predictions, 0)}</strong></article>
        <article className="metric"><span>Feedback بالغ</span><strong>{num(feedback?.overall.labeledPredictions, 0)}</strong></article>
        <article className="metric"><span>پوشش معامله</span><strong>{pct(feedback?.overall.coverage)}</strong></article>
      </div>
      <section className="card">
        <div className="card-title"><h2>مدل فعال پژوهشی</h2><span className={`status status-${model?.status ?? 'unknown'}`}>{model?.status ?? 'نامشخص'}</span></div>
        {model ? <dl className="facts">
          <div><dt>نسخه</dt><dd className="ltr">{model.modelVersion}</dd></div>
          <div><dt>الگوریتم</dt><dd>{model.algorithm}</dd></div>
          <div><dt>بازده validation</dt><dd>{pct(metric(metrics, 'validation_net_return_proxy'))}</dd></div>
          <div><dt>بازده test</dt><dd>{pct(metric(metrics, 'test_net_return_proxy'))}</dd></div>
          <div><dt>Sharpe test</dt><dd>{num(metric(metrics, 'test_sharpe_proxy'))}</dd></div>
          <div><dt>AUC test</dt><dd>{num(metric(metrics, 'test_roc_auc_ovr_macro'), 3)}</dd></div>
          <div><dt>Hit rate test</dt><dd>{pct(metric(metrics, 'test_directional_hit_rate'))}</dd></div>
          <div><dt>Max drawdown test</dt><dd>{pct(metric(metrics, 'test_max_drawdown_proxy'))}</dd></div>
          <div><dt>معاملات test</dt><dd>{num(metric(metrics, 'test_active_trade_count'), 0)}</dd></div>
          <div><dt>زمان ساخت</dt><dd>{time(model.createdAt)}</dd></div>
        </dl> : <Empty />}
      </section>
      {neural ? <section className="card">
        <div className="card-title"><h2>Neural Challenger telemetry</h2><span className="status status-shadow_testing">research shadow</span></div>
        <NeuralChallengerDetails model={neural} />
      </section> : null}
      <section className="card">
        <h2>بازخورد واقعی پیش‌بینی‌ها</h2>
        {feedback?.models.length ? <div className="table-wrap"><table><thead><tr><th>مدل</th><th>بالغ</th><th>فعال</th><th>دقت فعال</th><th>بازده خالص</th></tr></thead><tbody>
          {feedback.models.map((item) => <tr key={item.modelVersion}><td className="ltr clip">{item.modelVersion}</td><td>{num(item.labeledPredictions, 0)}</td><td>{num(item.activePredictions, 0)}</td><td>{pct(item.activeHitRate)}</td><td>{pct(item.netDirectionalReturn)}</td></tr>)}
        </tbody></table></div> : <Empty text="Predictionهای مدل جدید هنوز به انتهای افق زمانی نرسیده‌اند." />}
      </section>
      <section className="card">
        <h2>نسخه‌های اخیر</h2>
        {recent?.models.length ? recent.models.map((item) => <div className="row" key={item.modelVersion}><span className="ltr clip">{item.modelVersion}</span><span>{item.algorithm}</span><NeuralChallengerBadge model={item} compact /><span className={`status status-${item.status}`}>{item.status}</span></div>) : <Empty />}
      </section>
    </>
  );
}

async function Agents(): Promise<React.ReactElement> {
  const [agents, system, research, unified, risk, feedback] = await Promise.all([
    getLiveAgents(),
    getSystemStatus(),
    getResearchStatus(),
    getUnifiedMarketStatus(),
    getRisk(),
    getModelFeedback()
  ]);
  return <>
    <OperationalObservability
      initialSystem={system}
      initialResearch={research}
      initialUnified={unified}
      initialRisk={risk}
      initialFeedback={feedback}
      initialAgents={agents}
    />
    <LiveControlRoom initialAgents={agents} initialUnified={unified} />
  </>;
}

async function TrainingRuns(): Promise<React.ReactElement> {
  const recent = await getModelRecent();
  const neuralRuns = recent?.trainingRuns.filter((run) => isNeuralChallenger(run)) ?? [];
  return <><section className="card"><h2>اجرای آموزش‌های اخیر</h2>{recent?.trainingRuns.length ? <div className="table-wrap"><table><thead><tr><th>Run</th><th>معماری</th><th>وضعیت</th><th>نمونه</th><th>بازده تست</th><th>Sharpe</th><th>زمان</th></tr></thead><tbody>
    {recent.trainingRuns.map((run) => <tr key={run.runId}><td className="ltr clip">{run.runId}</td><td>{run.architecture ?? run.algorithm ?? '—'} <NeuralChallengerBadge model={run} compact /></td><td className={`status status-${run.status}`}>{run.status}</td><td>{num(run.metrics.samples, 0)}</td><td>{pct(run.metrics.test_net_return_proxy)}</td><td>{num(run.metrics.test_sharpe_proxy)}</td><td>{time(run.finishedAt)}</td></tr>)}
  </tbody></table></div> : <Empty />}</section>
  {neuralRuns.length ? <section className="card"><div className="card-title"><h2>آموزش Neural Challenger</h2><span className="status status-shadow_testing">NO EXECUTION</span></div>
    {neuralRuns.map((run) => <NeuralChallengerDetails key={run.runId} model={run} />)}
  </section> : null}</>;
}

async function TrainingProgressPage(): Promise<React.ReactElement> {
  const [progress, runs] = await Promise.all([
    getUnifiedTrainingProgress(24),
    TrainingRuns()
  ]);
  return <><TrainingProgress initialProgress={progress} />{runs}</>;
}

async function RlLab(): Promise<React.ReactElement> {
  const recent = await getModelRecent();
  return <section className="card"><div className="card-title"><div><h2>منتقدهای RL پژوهشی برای Unified</h2><p className="muted">این سیاست‌ها مسیر معامله‌گر مستقل ندارند؛ فقط پس از انطباق قرارداد و آزمون معتبر می‌توانند با وزن محدود داخل تصمیم واحد Unified اثر بگذارند.</p></div><span className="status status-shadow_testing">RESEARCH / NO DIRECT EXECUTION</span></div>{recent?.rlPolicies.length ? recent.rlPolicies.map((policy) => {
    const metrics = policy.evaluationMetrics;
    const locked = metrics.locked_holdout_evaluated === 1
      && typeof metrics.locked_holdout_total_return === 'number';
    return <div className="policy" key={policy.policyVersion}>
      <div className="card-title"><strong>{policy.algorithm.toUpperCase()}</strong><span className={`status status-${policy.status}`}>{policy.status}</span></div>
      <p className="ltr clip">{policy.policyVersion}</p>
      {locked ? <>
        <dl className="facts">
          <div><dt>Selection validation return</dt><dd>{pct(metrics.selection_validation_total_return)}</dd></div>
          <div><dt>Selection Sharpe</dt><dd>{num(metrics.selection_validation_mean_sharpe)}</dd></div>
          <div><dt>Locked holdout return</dt><dd>{pct(metrics.locked_holdout_total_return)}</dd></div>
          <div><dt>Locked Sharpe</dt><dd>{num(metrics.locked_holdout_mean_sharpe)}</dd></div>
          <div><dt>Locked stress return</dt><dd>{pct(metrics.locked_holdout_stress_total_return)}</dd></div>
          <div><dt>Locked stress Sharpe</dt><dd>{num(metrics.locked_holdout_stress_mean_sharpe)}</dd></div>
        </dl>
        <p className="muted">انتخاب فقط با Selection validation انجام شده؛ Locked holdout و Stress آزمون مستقل بعد از انتخاب‌اند.</p>
      </> : <>
        <dl className="facts">
          <div><dt>Locked holdout مستقل</dt><dd>—</dd></div>
          <div><dt>Legacy validation</dt><dd>{pct(metrics.validation_total_return)}</dd></div>
          <div><dt>Legacy stress</dt><dd>{pct(metrics.stress_cost_total_return)}</dd></div>
        </dl>
        <p className="muted">Legacy فقط برای تاریخ قدیمی است و با آزمون Locked holdout جدید قابل‌قیاس نیست.</p>
      </>}
    </div>;
  }) : <Empty />}</section>;
}

async function Signals(): Promise<React.ReactElement> {
  const data = await getSignals();
  const signals = list(data?.signals);
  return <section className="card"><h2>آخرین سیگنال‌ها</h2>{signals.length ? signals.map((signal) => <div className="row" key={signal.signalId}><strong>{signal.symbol}</strong><span>{signal.direction}</span><span>{pct(signal.confidence)}</span><span>score {num(signal.finalScore, 3)}</span><span>{time(signal.timestamp)}</span></div>) : <Empty />}</section>;
}

async function Risk(): Promise<React.ReactElement> {
  const data = await getRisk();
  const limits = record(data?.limits);
  const events = list(data?.recentEvents);
  return <><div className="metrics"><article className="metric"><span>Demo Lab</span><strong>{limits.demoUnrestrictedExecutionEnabled === true ? 'نامحدود' : 'کنترل‌شده'}</strong></article><article className="metric"><span>ریسک هر معامله</span><strong>{pct(limits.riskPerTrade)}</strong></article><article className="metric"><span>DD روزانه</span><strong>{limits.demoUnrestrictedExecutionEnabled === true ? 'فقط پایش' : pct(limits.maxDailyDrawdown)}</strong></article><article className="metric"><span>حداقل اطمینان</span><strong>{limits.demoUnrestrictedExecutionEnabled === true ? 'بدون کف' : pct(limits.minTradeConfidence)}</strong></article></div><section className="card"><h2>رخدادهای ریسک</h2>{events.length ? events.map((event) => <div className="row" key={event.eventId}><span className={`status status-${event.severity}`}>{event.severity}</span><strong>{event.symbol}</strong><span className="clip">{event.reason}</span><span>{time(event.timestamp)}</span></div>) : <Empty />}</section></>;
}

async function Positions(): Promise<React.ReactElement> {
  const [paperData, executionData] = await Promise.all([getPaper(), getExecutionStatus()]);
  const paperPositions = list(paperData?.openPositions);
  const paperTrades = list(paperData?.recentTrades);
  const brokerPositions = list(executionData?.openPositions);
  const brokerOrders = list(executionData?.recentOrders);
  return <>
    <section className="card">
      <h2>پوزیشن‌های باز MT5</h2>
      {brokerPositions.length ? brokerPositions.map((position) => <div className="row" key={position.positionId}>
        <strong>{position.symbol}</strong><span>{position.direction}</span><span>lot {num(position.lot)}</span>
        <span>PnL {num(position.pnl)}</span><span>{position.source}</span><span>{time(position.openedAt)}</span>
      </div>) : <Empty text="پوزیشن بازی توسط موتور معامله ثبت نشده است." />}
    </section>
    <section className="card">
      <h2>آخرین تلاش‌های اجرای سفارش</h2>
      {brokerOrders.length ? brokerOrders.map((order) => <div className="row" key={order.orderId}>
        <strong>{order.symbol}</strong><span>{order.direction}</span>
        <span className={`status status-${order.status}`}>{order.status}</span>
        <span>lot {num(order.lot)}</span>
        <span className="clip">{list(order.blockReasons).join('، ') || 'بدون مانع'}</span>
        <span>{time(order.createdAt)}</span>
      </div>) : <Empty text="هنوز تلاشی برای اجرای سفارش ثبت نشده است." />}
    </section>
    <section className="card">
      <h2>پوزیشن‌های باز پیپر</h2>
      {paperPositions.length ? paperPositions.map((position) => <div className="row" key={position.positionId}>
        <strong>{position.symbol}</strong><span>{position.direction}</span><span>{position.lane ?? position.strategy ?? 'paper'}</span>
        <span>lot {num(position.lot)}</span><span>PnL {num(position.pnl)}</span>
        <span>SL {num(position.stopLoss)}</span><span>TP {num(position.takeProfit)}</span>
        <span>{position.mt5OrderAllowed === true ? 'MT5 مجاز' : 'MT5 قفل'}</span>
      </div>) : <Empty />}
    </section>
    <section className="card">
      <h2>معاملات بسته اخیر پیپر</h2>
      {paperTrades.length ? paperTrades.map((trade) => <div className="row" key={trade.tradeId}>
        <strong>{trade.symbol}</strong><span>{trade.lane ?? trade.strategy ?? 'paper'}</span><span>{trade.result}</span>
        <span>PnL {num(trade.pnl)}</span><span>R {num(trade.rMultiple)}</span><span>{time(trade.closedAt)}</span>
      </div>) : <Empty />}
    </section>
  </>;
}

async function News(): Promise<React.ReactElement> {
  const [newsData, clusterData] = await Promise.all([getNews(), getNewsClusters()]);
  const news = list(newsData?.news);
  const clusters = list(clusterData?.clusters);
  const structured = news.filter((item) => record(item.analysis?.structuredSignals).schema_version);
  const numericClaims = structured.reduce((total, item) => total + list(record(item.analysis?.structuredSignals).numeric_claims).length, 0);
  const released = structured.filter((item) => record(item.analysis?.structuredSignals).event_phase === 'released').length;
  const abstained = structured.filter((item) => record(item.analysis?.structuredSignals).abstained === true).length;
  return <>
    <div className="metrics">
      <article className="metric"><span>خبر ساختاریافته</span><strong>{num(structured.length, 0)}</strong><small>از {num(news.length, 0)} خبر اخیر</small></article>
      <article className="metric"><span>اعداد فهمیده‌شده</span><strong>{num(numericClaims, 0)}</strong><small>واقعی / پیش‌بینی / قبلی / بازبینی</small></article>
      <article className="metric"><span>انتشار واقعی</span><strong>{num(released, 0)}</strong><small>جدا از پیش‌نمایش و تقویم</small></article>
      <article className="metric"><span>صرف‌نظر مدل</span><strong>{num(abstained, 0)}</strong><small>ابهام یا اطمینان ناکافی</small></article>
    </div>
    <section className="card"><h2>خوشه‌های خبری و اثر بازار</h2>{clusters.length ? clusters.map((cluster) => {
      const signals = record(cluster.structuredSignals);
      return <article className="news" key={cluster.id}>
        <div className="card-title"><strong>{cluster.titleFa ?? cluster.title}</strong><span>{newsLabel(cluster.impactLevel)}</span></div>
        <p>{cluster.summaryFa ?? 'تحلیل فارسی هنوز آماده نیست.'}</p>
        {signals.schema_version ? <dl className="facts">
          <div><dt>خانواده رویداد</dt><dd>{newsLabel(signals.event_family)}</dd></div>
          <div><dt>مرحله</dt><dd>{newsLabel(signals.event_phase)}</dd></div>
          <div><dt>موضع سیاستی</dt><dd>{newsLabel(signals.stance)}</dd></div>
          <div><dt>فضای ریسک</dt><dd>{newsLabel(signals.risk_sentiment)}</dd></div>
        </dl> : null}
        <small>{list(cluster.affectedSymbols).join('، ')} | اطمینان {pct(cluster.confidence)} | منابع {num(cluster.sourceCount, 0)}</small>
      </article>;
    }) : <Empty />}</section>
    <section className="card"><h2>خبرهای اخیر و فهم زبان</h2>{news.length ? news.map((item) => {
      const analysis = record(item.analysis);
      const signals = record(analysis.structuredSignals);
      const claims = list(signals.numeric_claims).map(record);
      const flags = [...list(signals.uncertainty_flags), ...list(signals.quality_flags)]
        .map(String)
        .filter((flag) => flag !== 'SOURCE_METADATA_EXCLUDED_FROM_MODEL_FEATURES');
      return <article className="news" key={item.id}>
        <div className="card-title"><strong>{analysis.titleFa ?? item.title}</strong><span>{newsLabel(analysis.impactLevel)}</span></div>
        <p>{analysis.summaryFa ?? 'در انتظار تحلیل معتبر'}</p>
        {signals.schema_version ? <>
          <dl className="facts">
            <div><dt>رویداد</dt><dd>{newsLabel(signals.event_family)}</dd></div>
            <div><dt>مرحله / افق</dt><dd>{newsLabel(signals.event_phase)} / {newsLabel(signals.time_horizon)}</dd></div>
            <div><dt>ارزها / بانک‌ها</dt><dd>{[...list(signals.currencies), ...list(signals.central_banks)].join('، ') || '—'}</dd></div>
            <div><dt>اطمینان ساختاری</dt><dd>{pct(signals.structured_confidence)}</dd></div>
          </dl>
          {claims.length ? <p><strong>اعداد:</strong> {claims.slice(0, 6).map((claim) => `${newsLabel(claim.role)} ${String(claim.raw_value)}${claim.comparison && claim.comparison !== 'unknown' && claim.comparison !== 'not_applicable' ? ` (${newsLabel(claim.comparison)})` : ''}`).join('؛ ')}</p> : null}
          {flags.length ? <small>پرچم‌های احتیاط: {[...new Set(flags)].slice(0, 6).join('، ')}</small> : null}
        </> : null}
        <small>{item.source} | {time(item.publishedAt)} | {analysis.modelProvider ?? 'بدون تحلیل'}</small>
      </article>;
    }) : <Empty />}</section>
  </>;
}

async function Events(): Promise<React.ReactElement> {
  const data = await getEconomicEvents();
  const events = list(data?.events);
  return <section className="card"><h2>رویدادهای اقتصادی پیش رو</h2>{events.length ? <div className="table-wrap"><table><thead><tr><th>زمان</th><th>ارز</th><th>رویداد</th><th>اهمیت</th><th>پیش‌بینی</th><th>قبلی</th></tr></thead><tbody>{events.map((event, index) => <tr key={`${event.scheduledAt}-${index}`}><td>{time(event.scheduledAt)}</td><td>{event.currency}</td><td>{event.eventName}</td><td>{event.impactLevel}</td><td>{String(event.forecast ?? '—')}</td><td>{String(event.previous ?? '—')}</td></tr>)}</tbody></table></div> : <Empty />}</section>;
}

async function Market(): Promise<React.ReactElement> {
  const data = await getResearchStatus();
  return <section className="card"><h2>داده پژوهشی بازار</h2>{data ? <dl className="facts">{Object.entries(data).filter(([, value]) => ['string', 'number', 'boolean'].includes(typeof value)).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{String(value)}</dd></div>)}</dl> : <Empty text="وضعیت پژوهش در دسترس نیست." />}</section>;
}

async function content(section: string): Promise<React.ReactElement> {
  if (section === 'agents') return Agents();
  if (section === 'models') return Models();
  if (section === 'training-runs') return TrainingProgressPage();
  if (section === 'rl-lab') return RlLab();
  if (section === 'signals') return Signals();
  if (section === 'risk-monitor') return Risk();
  if (['positions', 'orders', 'trades'].includes(section)) return Positions();
  if (['news-feed', 'ai-news-analysis'].includes(section)) return News();
  if (section === 'economic-events') return Events();
  if (section === 'market-data') return Market();
  return <section className="card"><Empty text="این بخش هنوز داده عملیاتی مستقلی ندارد." /></section>;
}

export default async function Section({ params }: { params: Promise<{ section: string }> }): Promise<React.ReactElement> {
  const { section } = await params;
  return <main className="shell"><Navigation /><section className="page-head"><p className="eyebrow">مانیتورینگ زنده</p><h1>{sectionLabels[section] ?? section}</h1></section>{await content(section)}</main>;
}
