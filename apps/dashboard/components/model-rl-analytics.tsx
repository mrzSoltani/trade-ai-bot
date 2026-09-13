'use client';

import React, { useMemo, useState } from 'react';
import type { ModelRecent, UnifiedMarketAnalytics, UnifiedRlShadowOverview, UnifiedTrainingProgress } from '../lib/api';
import {
  analyticsSeriesSegments,
  analyticsSymbols,
  buildDecisionEconomicsPoints,
  buildHeadProbabilityPoints,
  buildHeadQualityPoints,
  buildOpportunityFunnel,
  buildRlActionDistribution,
  buildRlDecisionPoints,
  buildRlPolicyPoints,
  buildRlRewardTrajectory,
  buildRlSessionScores,
  buildTopBlockers,
  scopeAnalyticsToSymbol,
  type AnalyticsChartPoint
} from '../lib/model-analytics-data';

type SeriesSpec = { key: string; label: string; color: string };

const width = 720;
const height = 238;
const left = 62;
const right = 700;
const top = 22;
const bottom = 188;

const finite = (value: unknown): number | null => typeof value === 'number' && Number.isFinite(value) ? value : null;
const fa = (value: number | null, digits = 2): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const pct = (value: number | null, digits = 2): string => value === null ? '—' : `${fa(value * 100, digits)}٪`;
const xAt = (index: number, count: number): number => count <= 1
  ? (left + right) / 2
  : left + ((right - left) * index / (count - 1));

function chartDomain(points: AnalyticsChartPoint[], series: SeriesSpec[], fixed?: [number, number]): [number, number] | null {
  if (fixed) return fixed;
  const values = points.flatMap((point) => series.flatMap((item) => {
    const value = finite(point.values[item.key]);
    return value === null ? [] : [value];
  }));
  if (!values.length) return null;
  let minimum = Math.min(0, ...values);
  let maximum = Math.max(0, ...values);
  if (minimum === maximum) {
    const pad = Math.max(Math.abs(minimum) * .1, .01);
    minimum -= pad;
    maximum += pad;
  } else {
    const pad = (maximum - minimum) * .08;
    minimum -= pad;
    maximum += pad;
  }
  return [minimum, maximum];
}

function LineChart({
  points,
  series,
  fixedDomain,
  percent = false,
  ariaLabel
}: {
  points: AnalyticsChartPoint[];
  series: SeriesSpec[];
  fixedDomain?: [number, number];
  percent?: boolean;
  ariaLabel: string;
}): React.ReactElement {
  const range = chartDomain(points, series, fixedDomain);
  if (!points.length || !range) return <div className="analytics-empty">هنوز دادهٔ معتبر کافی برای رسم این روند ثبت نشده است.</div>;
  const [minimum, maximum] = range;
  const yAt = (value: number): number => bottom - ((value - minimum) / Math.max(maximum - minimum, Number.EPSILON)) * (bottom - top);
  const format = (value: number): string => percent ? pct(value) : fa(value, 3);
  const guides = [0, .25, .5, .75, 1];
  return <div className="analytics-canvas">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={ariaLabel}>
      {guides.map((guide) => {
        const y = top + ((bottom - top) * guide);
        const value = maximum - ((maximum - minimum) * guide);
        return <g key={guide}>
          <line className="analytics-grid-line" x1={left} x2={right} y1={y} y2={y} />
          <text className="analytics-axis-label" x={left - 9} y={y + 4}>{format(value)}</text>
        </g>;
      })}
      {minimum < 0 && maximum > 0 ? <line className="analytics-zero-line" x1={left} x2={right} y1={yAt(0)} y2={yAt(0)} /> : null}
      {series.map((item) => analyticsSeriesSegments(points, item.key).map((segment, segmentIndex) => {
        const coordinates = segment.map((node) => `${xAt(node.index, points.length)},${yAt(node.value)}`).join(' ');
        return <g key={`${item.key}-${segmentIndex}`}>
          {segment.length > 1 ? <polyline fill="none" points={coordinates} stroke={item.color} strokeLinecap="round" strokeLinejoin="round" strokeWidth="3" /> : null}
          {segment.map((node) => <circle
            cx={xAt(node.index, points.length)}
            cy={yAt(node.value)}
            fill={item.color}
            key={`${item.key}-${points[node.index]?.key}`}
            r="4"
            stroke="#07131f"
            strokeWidth="2"
          >
            <title>{`${points[node.index]?.title} | ${item.label}: ${format(node.value)}`}</title>
          </circle>)}
        </g>;
      }))}
      <text className="analytics-x-label" x={left} y="224">{points[0]?.label}</text>
      <text className="analytics-x-label analytics-x-label-end" x={right} y="224">{points.at(-1)?.label}</text>
    </svg>
  </div>;
}

function Legend({ series }: { series: SeriesSpec[] }): React.ReactElement {
  return <div className="analytics-legend">{series.map((item) => <span key={item.key}>
    <i style={{ background: item.color }} />{item.label}
  </span>)}</div>;
}

const probabilitySeries: SeriesSpec[] = [
  { key: 'up', label: 'Buy probability', color: '#35d39a' },
  { key: 'flat', label: 'Flat probability', color: '#8ca6bd' },
  { key: 'down', label: 'Sell probability', color: '#ff6b7c' }
];
const returnSeries: SeriesSpec[] = [
  { key: 'testReturn', label: 'Locked test', color: '#55b7ff' },
  { key: 'stressReturn', label: 'Stress 1.5×', color: '#ffad4d' }
];

function HeadProbabilityPanel({ analytics, horizon }: { analytics: UnifiedMarketAnalytics | null; horizon: number }): React.ReactElement {
  const points = buildHeadProbabilityPoints(analytics, horizon);
  const latest = points.at(-1);
  const directionalMass = latest ? (finite(latest.values.up) ?? 0) + (finite(latest.values.down) ?? 0) : null;
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>LIVE PROBABILITIES</small><h3>Head {horizon} دقیقه</h3></div><b>{pct(directionalMass)}</b></div>
    <Legend series={probabilitySeries} />
    <LineChart points={points} series={probabilitySeries} fixedDomain={[0, 1]} percent ariaLabel={`روند احتمال‌های مدل افق ${horizon} دقیقه`} />
  </article>;
}

function HeadQualityPanel({ progress, horizon }: { progress: UnifiedTrainingProgress | null; horizon: number }): React.ReactElement {
  const points = buildHeadQualityPoints(progress, horizon);
  const latest = points.at(-1);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>OUT-OF-SAMPLE QUALITY</small><h3>کیفیت تاریخی Head {horizon}m</h3></div><b>{pct(finite(latest?.values.testReturn))}</b></div>
    <Legend series={returnSeries} />
    <LineChart points={points} series={returnSeries} percent ariaLabel={`روند بازده آزمون و استرس مدل ${horizon} دقیقه`} />
    <p className="analytics-footnote">Sharpe آخرین آزمون: {fa(finite(latest?.values.sharpe), 3)}؛ فقط دادهٔ OOS و Locked test نمایش داده می‌شود.</p>
  </article>;
}

function RlPolicyPanel({ recent }: { recent: ModelRecent | null }): React.ReactElement {
  const allPoints = buildRlPolicyPoints(recent);
  const points = allPoints.filter((point) => point.metadata?.independentLockedHoldout === true);
  const legacyPoints = allPoints.filter((point) => point.metadata?.legacyEvidence === true);
  const series: SeriesSpec[] = [
    { key: 'selectionValidationReturn', label: 'Selection validation', color: '#a77bff' },
    { key: 'lockedHoldoutReturn', label: 'Locked holdout', color: '#35d39a' },
    { key: 'lockedHoldoutStressReturn', label: 'Locked holdout stress', color: '#ffad4d' }
  ];
  const latest = points.at(-1);
  const latestLegacy = legacyPoints.at(-1);
  return <article className="analytics-panel analytics-panel-wide">
    <div className="analytics-panel-head"><div><small>RL POLICY HISTORY · INDEPENDENT LOCKED HOLDOUT</small><h3>کیفیت انتخاب و آزمون قفل‌شدهٔ RL</h3></div><b>{pct(finite(latest?.values.lockedHoldoutReturn))}</b></div>
    <Legend series={series} />
    <LineChart points={points} series={series} percent ariaLabel="روند Selection validation، Locked holdout و Stress مستقل سیاست‌های RL یک‌دقیقه‌ای" />
    <div className="analytics-mini-kpis">
      <span><small>Selection Sharpe</small><b>{fa(finite(latest?.values.selectionValidationSharpe), 3)}</b></span>
      <span><small>Locked Sharpe</small><b>{fa(finite(latest?.values.lockedHoldoutSharpe), 3)}</b></span>
      <span><small>Selection Trades</small><b>{fa(finite(latest?.values.selectionValidationTrades), 0)}</b></span>
      <span><small>Locked Trades</small><b>{fa(finite(latest?.values.lockedHoldoutTrades), 0)}</b></span>
      <span><small>Selection DD</small><b>{pct(finite(latest?.values.selectionValidationDrawdown))}</b></span>
      <span><small>Locked DD</small><b>{pct(finite(latest?.values.lockedHoldoutDrawdown))}</b></span>
    </div>
    {legacyPoints.length ? <p className="analytics-footnote is-warning">{legacyPoints.length} سیاست قدیمی فقط Validation/Stress قدیمی دارد و داخل خطوط آزمون مستقل رسم نشده است. آخرین legacy validation: {pct(finite(latestLegacy?.values.selectionValidationReturn))}.</p> : null}
    <p className="analytics-footnote">انتخاب policy فقط با Train + Selection validation انجام می‌شود؛ Locked holdout و Stress آن پس از انتخاب برای گزارش نهاییِ دست‌نخورده‌اند.</p>
  </article>;
}

function RlInfluencePanel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const points = buildRlDecisionPoints(analytics);
  const series: SeriesSpec[] = [
    { key: 'requestedWeight', label: 'وزن درخواستی', color: '#a77bff' },
    { key: 'effectiveWeight', label: 'وزن مؤثر', color: '#35d39a' }
  ];
  const maxWeight = Math.max(.15, ...points.map((point) => finite(point.values.requestedWeight) ?? 0));
  const latest = points.at(-1);
  const hasInfluence = points.some((point) => (
    (finite(point.values.requestedWeight) ?? 0) !== 0
    || (finite(point.values.effectiveWeight) ?? 0) !== 0
  ));
  const reasons = [...new Set((analytics?.decisions ?? []).flatMap((decision) => decision.rl?.reasons ?? []))].slice(0, 4);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>RL INFLUENCE</small><h3>وزن RL در تصمیم واحد</h3></div><b>{pct(finite(latest?.values.effectiveWeight))}</b></div>
    {hasInfluence ? <><Legend series={series} />
      <LineChart points={points} series={series} fixedDomain={[0, maxWeight]} percent ariaLabel="روند وزن درخواستی و وزن مؤثر RL" /></>
      : <div className="analytics-empty">وزن مؤثر RL در تصمیم‌های این پنجره صفر بوده است؛ خط ثابت به‌عنوان «روند یادگیری» رسم نمی‌شود.{reasons.length ? ` دلیل‌های ثبت‌شده: ${reasons.join('، ')}` : ''}</div>}
    <p className="analytics-footnote">وزن صفر یعنی نظر RL ثبت شده اما به‌دلیل قرارداد، کیفیت یا کمبود بازخورد وارد سفارش نشده است.</p>
  </article>;
}

function RlFeedbackPanel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const points = buildRlDecisionPoints(analytics);
  const series: SeriesSpec[] = [
    { key: 'meanAdvantage', label: 'Mean advantage', color: '#55b7ff' },
    { key: 'cumulativeReward', label: 'Cumulative reward', color: '#ffad4d' }
  ];
  const latest = points.at(-1);
  const hasMaturedFeedback = points.some((point) => (finite(point.values.feedbackSamples) ?? 0) > 0);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>SHADOW FEEDBACK</small><h3>پاداش و برتری نظر RL</h3></div><b>{fa(finite(latest?.values.feedbackSamples), 0)} نمونه</b></div>
    {hasMaturedFeedback ? <><Legend series={series} />
      <LineChart points={points} series={series} ariaLabel="روند پاداش تجمعی و مزیت میانگین RL در Shadow" /></>
      : <div className="analytics-empty">در snapshot تصمیم‌های Unified این پنجره بازخورد بالغی ثبت نشده است؛ صفرها خط عملکرد ساخته نمی‌شوند. نمودار «شواهد مستقل RL» بالاتر منبع اصلی بازخورد بالغ است.</div>}
    <p className="analytics-footnote">نرخ Advantage مثبت: {pct(finite(latest?.values.positiveAdvantageRate))}</p>
  </article>;
}

const sessionLabels: Record<string, string> = {
  asia: 'آسیا',
  london: 'لندن',
  new_york: 'نیویورک',
  london_new_york_overlap: 'هم‌پوشانی لندن/نیویورک',
  off_hours: 'خارج از سشن اصلی',
  unknown: 'نامشخص'
};

function RlLearningEvidencePanel({ overview }: { overview: UnifiedRlShadowOverview | null }): React.ReactElement {
  const points = buildRlRewardTrajectory(overview);
  const actions = buildRlActionDistribution(overview);
  const sessions = buildRlSessionScores(overview);
  const series: SeriesSpec[] = [
    { key: 'cumulativeReward', label: 'پاداش تجمعی نظر RL', color: '#35d39a' },
    { key: 'cumulativeAdvantage', label: 'برتری تجمعی نسبت به Unified', color: '#a77bff' }
  ];
  const actionMaximum = Math.max(1, ...actions.map((item) => item.count));
  const sessionMaximum = Math.max(Number.EPSILON, ...sessions.flatMap((item) => [
    Math.abs(item.meanReward),
    ...(item.meanAdvantage === null ? [] : [Math.abs(item.meanAdvantage)])
  ]));
  const actualSamples = overview === null ? null : (overview.feedback ?? []).reduce(
    (sum, item) => sum + (finite(item.actualTradeSamples) ?? 0),
    0
  );
  const counterfactualSamples = overview === null ? null : (overview.feedback ?? []).reduce(
    (sum, item) => sum + (finite(item.counterfactualSamples) ?? 0),
    0
  );
  const latest = points.at(-1);
  return <article className="analytics-panel analytics-panel-wide rl-learning-evidence">
    <div className="analytics-panel-head">
      <div><small>RL MATURED LEARNING EVIDENCE</small><h3>نظر، پاداش و عملکرد سشن‌های RL</h3></div>
      <b>{fa(points.length, 0)} نمونه بالغ</b>
    </div>
    <p className="analytics-footnote">این نمودار مستقیماً از نتیجهٔ بالغ هر نظر RL ساخته می‌شود؛ حتی وقتی سفارشی باز نشده، نتیجهٔ Counterfactual همان تصمیم برای یادگیری ثبت می‌شود.</p>
    <Legend series={series} />
    <LineChart points={points} series={series} ariaLabel="روند مستقل پاداش و برتری تجمعی نظرهای RL" />
    <div className="analytics-mini-kpis rl-evidence-kpis">
      <span><small>نتیجهٔ معاملهٔ واقعی Demo</small><b>{fa(actualSamples, 0)}</b></span>
      <span><small>نتیجهٔ Counterfactual</small><b>{fa(counterfactualSamples, 0)}</b></span>
      <span><small>سیاست‌های دارای داده</small><b>{overview === null ? '—' : `${fa(overview.availablePolicies, 0)} / ${fa(overview.requestedPolicies, 0)}`}</b></span>
      <span><small>آخرین پاداش تجمعی</small><b>{fa(finite(latest?.values.cumulativeReward), 4)}</b></span>
    </div>
    {overview === null ? <div className="analytics-empty analytics-error">بازخورد مستقل RL در دسترس نیست؛ سایر نمودارهای داشبورد همچنان قابل استفاده‌اند.</div> : <div className="rl-evidence-breakdown">
      <div>
        <h4>توزیع نظرهای RL</h4>
        {!actions.length ? <div className="analytics-empty compact">هنوز نظر بالغی برای شمارش وجود ندارد.</div> : <div className="rl-category-bars">{actions.map((item) => <div key={item.key}>
          <span>{item.label}</span><div><i style={{ width: `${item.count / actionMaximum * 100}%` }} /></div><b>{fa(item.count, 0)}</b>
        </div>)}</div>}
      </div>
      <div>
        <h4>اعتبار RL در هر سشن بازار</h4>
        {!sessions.length ? <div className="analytics-empty compact">برای مقایسهٔ سشن‌ها هنوز دادهٔ بالغ کافی نیست.</div> : <div className="rl-session-bars">{sessions.map((item) => <div key={item.session}>
          <div><span>{sessionLabels[item.session] ?? item.session}</span><small>{fa(item.samples, 0)} نمونه · Advantage+ {pct(item.positiveAdvantageRate, 1)}</small></div>
          <div className="rl-session-metric"><i className={item.meanReward >= 0 ? 'positive' : 'negative'} style={{ width: `${Math.abs(item.meanReward) / sessionMaximum * 100}%` }} /></div>
          <b className={item.meanReward >= 0 ? 'positive' : 'negative'}>{fa(item.meanReward, 4)}</b>
        </div>)}</div>}
      </div>
    </div>}
  </article>;
}

function SignalReadinessPanel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const points = buildDecisionEconomicsPoints(analytics);
  const series: SeriesSpec[] = [
    { key: 'confidence', label: 'احتمال جهت', color: '#55b7ff' },
    { key: 'directionalMass', label: 'جرم جهت‌دار', color: '#a77bff' },
    { key: 'conditionalConfidence', label: 'اطمینان شرطی', color: '#35d39a' }
  ];
  const latest = points.at(-1);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>SIGNAL READINESS</small><h3>آمادگی واقعی سیگنال مدل</h3></div><b>{pct(finite(latest?.values.directionalMass))}</b></div>
    <Legend series={series} />
    <LineChart points={points} series={series} fixedDomain={[0, 1]} percent ariaLabel="روند احتمال جهت، جرم جهت‌دار و اطمینان شرطی مدل یکپارچه" />
    <p className="analytics-footnote">اطمینان شرطی به‌تنهایی کافی نیست؛ جرم احتمال جهت‌دار و edge خالص نیز باید از گیت عبور کنند.</p>
  </article>;
}

function ExecutionEconomicsPanel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const points = buildDecisionEconomicsPoints(analytics);
  const series: SeriesSpec[] = [
    { key: 'edgeR', label: 'Net edge (R)', color: '#35d39a' },
    { key: 'executionCostR', label: 'Execution cost (R)', color: '#ffad4d' }
  ];
  const latest = points.at(-1);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>EXECUTION ECONOMICS</small><h3>Edge خالص و هزینهٔ اجرا</h3></div><b>{fa(finite(latest?.values.edgeR), 3)}R</b></div>
    <Legend series={series} />
    <LineChart points={points} series={series} ariaLabel="روند edge خالص و هزینه اجرای نرمال‌شده بر حسب R" />
    <p className="analytics-footnote">وقتی edge زیر صفر است، زیادکردن معامله با پایین‌آوردن آستانه فقط زیان موردانتظار را بیشتر می‌کند.</p>
  </article>;
}

const blockerLabels: Record<string, string> = {
  CANDIDATE_DIRECTIONAL_MASS_BELOW_THRESHOLD: 'جرم احتمال جهت‌دار کم',
  CANDIDATE_CONDITIONAL_CONFIDENCE_BELOW_THRESHOLD: 'اطمینان شرطی کم',
  CANDIDATE_DIRECTIONAL_MARGIN_BELOW_THRESHOLD: 'اختلاف Buy/Sell کم',
  CANDIDATE_DEMO_DIRECTION_PROBABILITY_BELOW_THRESHOLD: 'احتمال جهت کمتر از حد',
  CANDIDATE_DEMO_NET_EXPECTED_EDGE_BELOW_THRESHOLD: 'Edge خالص ناکافی',
  NEWS_RECENT_HIGH_IMPACT_REQUIRES_CONFIRMATION: 'خبر مهم بدون تأیید',
  CALENDAR_BLACKOUT_ACTIVE: 'Blackout تقویم اقتصادی',
  SIGNAL_CANDLE_STALE: 'کندل سیگنال قدیمی',
  UNIFIED_CANDIDATE_SYMBOL_POSITION_ALREADY_OPEN: 'پوزیشن همان نماد باز است',
  MAX_TRADES_PER_DAY_REACHED: 'سقف معامله روزانه'
};

function OpportunityFunnel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const steps = buildOpportunityFunnel(analytics);
  const maximum = Math.max(1, steps[0]?.count ?? 0);
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>OPPORTUNITY FUNNEL</small><h3>از بررسی بازار تا مجوز معامله</h3></div><b>{fa(steps.at(-1)?.count ?? 0, 0)}</b></div>
    <div className="analytics-funnel">{steps.map((step, index) => <div key={step.key}>
      <span>{step.label}</span><div><i style={{ width: `${Math.max(step.count > 0 ? 4 : 0, step.count / maximum * 100)}%` }} /></div><b>{fa(step.count, 0)}</b>
      {index < steps.length - 1 ? <small>{step.count > 0 ? pct((steps[index + 1]?.count ?? 0) / step.count, 1) : '—'}</small> : null}
    </div>)}</div>
  </article>;
}

function BlockerPanel({ analytics }: { analytics: UnifiedMarketAnalytics | null }): React.ReactElement {
  const blockers = buildTopBlockers(analytics);
  const maximum = Math.max(1, ...blockers.map((item) => item.count));
  return <article className="analytics-panel">
    <div className="analytics-panel-head"><div><small>NO-TRADE DIAGNOSTICS</small><h3>دلایل اصلی رد فرصت</h3></div><b>{fa(analytics?.sampleCount ?? null, 0)} تصمیم</b></div>
    {!blockers.length ? <div className="analytics-empty">هنوز دلیل رد معتبری ثبت نشده است.</div> : <div className="analytics-blockers">{blockers.map((item) => <div key={item.reason}>
      <span title={item.reason}>{blockerLabels[item.reason] ?? item.reason}</span>
      <div><i style={{ width: `${item.count / maximum * 100}%` }} /></div>
      <b>{fa(item.count, 0)}</b>
    </div>)}</div>}
  </article>;
}

export function ModelRlAnalytics({
  analytics,
  progress,
  recent,
  rlShadow = null
}: {
  analytics: UnifiedMarketAnalytics | null;
  progress: UnifiedTrainingProgress | null;
  recent: ModelRecent | null;
  rlShadow?: UnifiedRlShadowOverview | null;
}): React.ReactElement {
  const symbols = useMemo(() => analyticsSymbols(analytics), [analytics]);
  const [selectedSymbol, setSelectedSymbol] = useState('');
  const activeSymbol = symbols.includes(selectedSymbol) ? selectedSymbol : (symbols[0] ?? '');
  const scopedAnalytics = useMemo(
    () => scopeAnalyticsToSymbol(analytics, activeSymbol || null),
    [analytics, activeSymbol]
  );
  const scopedRecent = useMemo(() => {
    if (!recent || !activeSymbol) return recent;
    return {
      ...recent,
      rlPolicies: recent.rlPolicies.filter((policy) => {
        const configured = typeof policy.trainingConfig?.symbol === 'string'
          ? policy.trainingConfig.symbol.trim().toUpperCase()
          : '';
        const inferred = /^(?:rl-(?:ppo|dqn)-)?([A-Z0-9._-]+)-M1-/i.exec(policy.policyVersion)?.[1]?.toUpperCase() ?? '';
        return (configured || inferred) === activeSymbol;
      })
    };
  }, [recent, activeSymbol]);
  const scopedRlShadow = useMemo(() => {
    if (!rlShadow || !activeSymbol) return rlShadow;
    const feedback = rlShadow.feedback.filter(
      (item) => typeof item.symbol === 'string' && item.symbol.trim().toUpperCase() === activeSymbol
    );
    return {
      ...rlShadow,
      requestedPolicies: feedback.length,
      availablePolicies: feedback.length,
      feedback
    };
  }, [rlShadow, activeSymbol]);
  const sampleCount = finite(scopedAnalytics?.sampleCount);
  const tradeActions = finite(scopedAnalytics?.tradeActions);
  const executable = finite(scopedAnalytics?.executableDecisions);
  const latestRl = buildRlPolicyPoints(scopedRecent)
    .filter((point) => point.metadata?.independentLockedHoldout === true)
    .at(-1);
  return <section className="card model-rl-analytics">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">MODEL & RL ANALYTICS</p>
        <h2>روند زندهٔ مدل‌ها، RL و قیف فرصت‌های معاملاتی</h2>
        <p className="muted">احتمال‌های واقعی سه Head، کیفیت OOS هر نسخه، وزن و پاداش RL و دلیل هر عدم‌معامله؛ هیچ مقدار غایبی صفر فرض نشده است.</p>
      </div>
      <div className="analytics-summary">
        <span><small>تصمیم بررسی‌شده</small><b>{fa(sampleCount, 0)}</b></span>
        <span><small>Buy / Sell</small><b>{fa(tradeActions, 0)}</b></span>
        <span><small>مجاز برای اجرا</small><b>{fa(executable, 0)}</b></span>
        <span><small>آخرین RL Locked holdout</small><b>{pct(finite(latestRl?.values.lockedHoldoutReturn))}</b></span>
      </div>
    </div>
    {symbols.length > 1 ? <div className="analytics-toolbar">
      <label htmlFor="analytics-symbol">نماد نمودارهای لحظه‌ای</label>
      <select id="analytics-symbol" value={activeSymbol} onChange={(event) => setSelectedSymbol(event.target.value)}>
        {symbols.map((symbol) => <option value={symbol} key={symbol}>{symbol}</option>)}
      </select>
      <small>هر نمودار فقط یک نماد را رسم می‌کند؛ جفت‌ارزها، طلا و داوجونز روی هم نمی‌افتند.</small>
    </div> : null}
    <div className="analytics-grid"><RlLearningEvidencePanel overview={scopedRlShadow} /></div>
    {scopedAnalytics === null ? <div className="analytics-empty analytics-error">endpoint تحلیلی Unified در دسترس نیست؛ دادهٔ ساختگی نمایش داده نمی‌شود.</div> : <>
      <div className="analytics-subsection-head"><h3>پیش‌بینی زندهٔ سه افق · {activeSymbol || 'بازار'}</h3><small>سه پنل زیر افق‌های ۵، ۱۵ و ۳۰ دقیقه‌اند؛ نسخهٔ تکراری یک نمودار نیستند.</small></div>
      <div className="analytics-grid analytics-head-grid">{[5, 15, 30].map((horizon) => <HeadProbabilityPanel analytics={scopedAnalytics} horizon={horizon} key={`probability-${horizon}`} />)}</div>
      <div className="analytics-subsection-head"><h3>آزمون خارج از نمونهٔ Headها</h3><small>این ردیف کیفیت تاریخی هر افق را نشان می‌دهد و با پیش‌بینی لحظه‌ای بالا متفاوت است.</small></div>
      <div className="analytics-grid analytics-head-grid">{[5, 15, 30].map((horizon) => <HeadQualityPanel progress={progress} horizon={horizon} key={`quality-${horizon}`} />)}</div>
      <div className="analytics-grid">
        <RlPolicyPanel recent={scopedRecent} />
        <RlInfluencePanel analytics={scopedAnalytics} />
        <RlFeedbackPanel analytics={scopedAnalytics} />
        <SignalReadinessPanel analytics={scopedAnalytics} />
        <ExecutionEconomicsPanel analytics={scopedAnalytics} />
        <OpportunityFunnel analytics={scopedAnalytics} />
        <BlockerPanel analytics={scopedAnalytics} />
      </div>
    </>}
  </section>;
}
