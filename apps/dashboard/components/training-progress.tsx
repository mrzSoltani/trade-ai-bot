'use client';

import * as React from 'react';
import { useEffect, useMemo, useState } from 'react';
import {
  getUnifiedTrainingProgress,
  type UnifiedTrainingProgress
} from '../lib/api';
import {
  buildTrainingProgressView,
  trainingHeadHorizons,
  trainingHeadQualitySegments,
  trainingSeriesMaximum,
  trainingSeriesSegments,
  type TrainingCumulativeMetric,
  type TrainingEvidenceState,
  type TrainingHeadQualityMetric,
  type TrainingProgressOutcome,
  type TrainingProgressPointView
} from '../lib/training-progress';

type Props = {
  initialProgress?: UnifiedTrainingProgress | null;
};

const chartWidth = 960;
const chartHeight = 304;
const plotLeft = 76;
const plotRight = 882;
const plotTop = 28;
const plotBottom = 216;
const markerY = 255;

const number = (value: number | null, digits = 0): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);

const percent = (value: number | null, digits = 2): string => value === null
  ? '—'
  : `${number(value * 100, digits)}٪`;

const timestamp = (value: string | null): string => {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? `${date.toISOString().slice(0, 16).replace('T', ' ')} UTC`
    : '—';
};

const duration = (value: number | null): string => {
  if (value === null) return '—';
  const seconds = Math.max(0, Math.round(value / 1_000));
  if (seconds < 60) return `${number(seconds)} ثانیه`;
  return `${number(Math.floor(seconds / 60))} دقیقه و ${number(seconds % 60)} ثانیه`;
};

const outcomeLabel: Record<TrainingProgressOutcome, string> = {
  passed: 'قبول',
  rejected: 'رد',
  partial: 'ناقص'
};

const evidenceLabel: Record<TrainingEvidenceState, string> = {
  advanced: 'پنجرهٔ بازار جلو رفته',
  overlap: 'پنجرهٔ تازه‌ای اضافه نشده',
  unknown: 'وضعیت شواهد نامشخص'
};

const xAt = (index: number, count: number): number => count <= 1
  ? (plotLeft + plotRight) / 2
  : plotLeft + ((plotRight - plotLeft) * index / (count - 1));

const yAt = (value: number, maximum: number): number =>
  plotBottom - ((value / Math.max(maximum, 1)) * (plotBottom - plotTop));

function ChartEmpty({ children }: { children: React.ReactNode }): React.ReactElement {
  return <div className="chart-empty">
    <span aria-hidden="true">⌁</span>
    <p>{children}</p>
  </div>;
}

function statusTitle(point: TrainingProgressPointView): string {
  const run = point.thisRun;
  return [
    point.bundleId ?? 'شناسه باندل موجود نیست',
    `نتیجه: ${outcomeLabel[point.outcome]}`,
    `WF: ${number(run.walkForwardEvaluations)}`,
    `validation: ${number(run.validationHeadSamples)}`,
    `holdout: ${number(run.holdoutHeadSamples)}`,
    evidenceLabel[point.evidence.state],
    point.finishedAt ?? point.startedAt ?? 'زمان موجود نیست'
  ].join(' | ');
}

function CumulativeProgressChart({ points }: { points: TrainingProgressPointView[] }): React.ReactElement {
  const sampleMetrics: TrainingCumulativeMetric[] = ['validationHeadSamples', 'holdoutHeadSamples'];
  const sampleMaximum = Math.max(trainingSeriesMaximum(points, sampleMetrics) ?? 0, 1);
  const evaluationMaximum = Math.max(trainingSeriesMaximum(points, ['walkForwardEvaluations']) ?? 0, 1);
  const hasSeries = points.some((point) =>
    point.cumulative.validationHeadSamples !== null
    || point.cumulative.holdoutHeadSamples !== null
    || point.cumulative.walkForwardEvaluations !== null
  );

  if (!hasSeries) {
    return <ChartEmpty>endpoint هنوز شمارش تجمعی validation، holdout یا Walk-forward را برنگردانده است.</ChartEmpty>;
  }

  const renderSeries = (
    metric: TrainingCumulativeMetric,
    className: string,
    maximum: number
  ): React.ReactNode => trainingSeriesSegments(points, metric).map((segment, segmentIndex) => {
    const polyline = segment
      .map((node) => `${xAt(node.index, points.length)},${yAt(node.value, maximum)}`)
      .join(' ');
    return <g key={`${metric}-${segmentIndex}`}>
      {segment.length > 1 ? <polyline className={className} points={polyline} /> : null}
      {segment.map((node) => <circle
        className={`${className}-point`}
        cx={xAt(node.index, points.length)}
        cy={yAt(node.value, maximum)}
        key={`${metric}-${node.index}`}
        r="3.5"
      >
        <title>{`${points[node.index]?.bundleId ?? `#${node.index + 1}`} | ${metric}: ${number(node.value)}`}</title>
      </circle>)}
    </g>;
  });

  const guides = [0, .25, .5, .75, 1];
  const first = points[0] ?? null;
  const last = points.at(-1) ?? null;
  return <div className="training-chart-canvas">
    <svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} role="img" aria-label="نمودار تجمعی نمونه‌های validation و holdout، ارزیابی‌های Walk-forward و نتیجه هر باندل">
      <text className="chart-band-label" x={plotLeft} y="15">HEAD SAMPLES</text>
      <text className="chart-band-label training-axis-right-title" x={plotRight} y="15">WF EVALUATIONS</text>
      {guides.map((guide) => {
        const y = plotBottom - (guide * (plotBottom - plotTop));
        return <g key={guide}>
          <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={y} y2={y} />
          <text className="chart-axis-label" x={plotLeft - 9} y={y + 4}>{number(sampleMaximum * guide)}</text>
          <text className="chart-axis-label training-axis-right" x={plotRight + 9} y={y + 4}>{number(evaluationMaximum * guide)}</text>
        </g>;
      })}
      {renderSeries('validationHeadSamples', 'training-series-validation', sampleMaximum)}
      {renderSeries('holdoutHeadSamples', 'training-series-holdout', sampleMaximum)}
      {renderSeries('walkForwardEvaluations', 'training-series-wf', evaluationMaximum)}
      <line className="training-marker-line" x1={plotLeft} x2={plotRight} y1={markerY} y2={markerY} />
      <text className="chart-band-label" x={plotLeft} y={markerY - 13}>BUNDLE GATE</text>
      {points.map((point, index) => <g key={point.key}>
        <circle
          className={`training-marker training-marker-${point.outcome}${point.evidence.state === 'advanced' ? ' evidence-advanced' : ''}`}
          cx={xAt(index, points.length)}
          cy={markerY}
          r="6"
        >
          <title>{statusTitle(point)}</title>
        </circle>
        {point.evidence.state === 'advanced' ? <circle
          className="training-evidence-ring"
          cx={xAt(index, points.length)}
          cy={markerY}
          r="10"
        /> : null}
      </g>)}
      <text className="chart-x-label" x={plotLeft} y="291">{timestamp(first?.finishedAt ?? first?.startedAt ?? null)}</text>
      <text className="chart-x-label chart-x-label-end" x={plotRight} y="291">{timestamp(last?.finishedAt ?? last?.startedAt ?? null)}</text>
    </svg>
  </div>;
}

const qualityMetricLabel = (metric: TrainingHeadQualityMetric, value: number): string =>
  metric === 'testNetReturn'
    || metric === 'testHitRate'
    || metric === 'testBalancedAccuracy'
    || metric === 'testRocAuc'
    || metric === 'testMaxDrawdown'
    || metric === 'stressNetReturn'
    ? percent(value)
    : number(value, 3);

function HeadQualityTrend({
  points,
  metric,
  title,
  caption
}: {
  points: TrainingProgressPointView[];
  metric: TrainingHeadQualityMetric;
  title: string;
  caption: string;
}): React.ReactElement {
  const horizons = trainingHeadHorizons(points);
  const series = horizons.map((horizon) => ({
    horizon,
    segments: trainingHeadQualitySegments(points, horizon, metric)
  }));
  const values = series.flatMap((item) =>
    item.segments.flatMap((segment) => segment.map((node) => node.value))
  );
  const families = [...new Set(series.flatMap((item) => item.segments.flatMap((segment) => (
    segment[0]?.family ? [segment[0].family] : []
  ))))];
  const familyDash: Record<string, string | undefined> = {
    lightgbm: undefined,
    tabm: '10 5',
    tcn: '3 5',
    patchtst: '14 4 3 4',
    unknown: '2 4'
  };
  if (!values.length) {
    return <article className="chart-panel head-quality-chart">
      <div className="chart-panel-title"><strong>{title}</strong><small>{caption}</small></div>
      <ChartEmpty>این معیار برای هیچ‌یک از headهای تاریخچه در endpoint موجود نیست.</ChartEmpty>
    </article>;
  }
  let minimum = Math.min(0, ...values);
  let maximum = Math.max(0, ...values);
  if (minimum === maximum) {
    const padding = Math.max(Math.abs(minimum) * .1, metric === 'testNetReturn' ? .001 : .1);
    minimum -= padding;
    maximum += padding;
  } else {
    const padding = (maximum - minimum) * .08;
    minimum -= padding;
    maximum += padding;
  }
  const top = 24;
  const bottom = 172;
  const height = 218;
  const qualityY = (value: number): number =>
    bottom - ((value - minimum) / Math.max(maximum - minimum, Number.EPSILON)) * (bottom - top);
  const guides = [0, .25, .5, .75, 1];
  return <article className="chart-panel head-quality-chart">
    <div className="chart-panel-title"><strong>{title}</strong><small>{caption}</small></div>
    <div className="head-quality-legend">
      {horizons.map((horizon) => <span key={horizon}><i className={`head-series-${horizon}`} />{number(horizon)}m</span>)}
      {families.map((family) => <span key={family}><svg aria-hidden="true" height="8" viewBox="0 0 30 8" width="30"><line stroke="currentColor" strokeDasharray={familyDash[family]} strokeWidth="3" x1="0" x2="30" y1="4" y2="4" /></svg>{family}</span>)}
      <span><i className="head-gate-reject" />نقطهٔ ردشده</span>
    </div>
    <div className="head-quality-canvas">
      <svg viewBox={`0 0 ${chartWidth} ${height}`} role="img" aria-label={`${title} برای headهای افق زمانی در باندل‌های آموزش`}>
        {guides.map((guide) => {
          const y = top + ((bottom - top) * guide);
          const value = maximum - ((maximum - minimum) * guide);
          return <g key={guide}>
            <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={y} y2={y} />
            <text className="chart-axis-label" x={plotLeft - 9} y={y + 4}>{qualityMetricLabel(metric, value)}</text>
          </g>;
        })}
        {minimum <= 0 && maximum >= 0
          ? <line className="chart-zero-line" x1={plotLeft} x2={plotRight} y1={qualityY(0)} y2={qualityY(0)} />
          : null}
        {series.map(({ horizon, segments }) => segments.map((segment, segmentIndex) => {
          const family = segment[0]?.family ?? 'unknown';
          const line = segment
            .map((node) => `${xAt(node.index, points.length)},${qualityY(node.value)}`)
            .join(' ');
          return <g key={`${horizon}-${family}-${segmentIndex}`}>
            {segment.length > 1
              ? <polyline className={`head-quality-series head-series-${horizon}`} points={line} strokeDasharray={familyDash[family]} />
              : null}
            {segment.map((node) => <circle
              className={`head-quality-point head-series-${horizon} ${node.gatePassed === false ? 'head-gate-reject' : node.gatePassed === true ? 'head-gate-pass' : 'head-gate-unknown'}`}
              cx={xAt(node.index, points.length)}
              cy={qualityY(node.value)}
              key={`${horizon}-${node.index}`}
              r={node.gatePassed === false ? 5 : 3.5}
            >
              <title>{`${points[node.index]?.bundleId ?? `#${node.index + 1}`} | ${node.family} | ${horizon}m | ${title}: ${qualityMetricLabel(metric, node.value)} | gate ${node.gatePassed === true ? 'passed' : node.gatePassed === false ? 'rejected' : 'unknown'}`}</title>
            </circle>)}
          </g>;
        }))}
        <text className="chart-x-label" x={plotLeft} y="207">{timestamp(points[0]?.finishedAt ?? points[0]?.startedAt ?? null)}</text>
        <text className="chart-x-label chart-x-label-end" x={plotRight} y="207">{timestamp(points.at(-1)?.finishedAt ?? points.at(-1)?.startedAt ?? null)}</text>
      </svg>
    </div>
  </article>;
}

function GateHistoryMatrix({ points }: { points: TrainingProgressPointView[] }): React.ReactElement {
  const horizons = trainingHeadHorizons(points);
  if (!horizons.length) {
    return <article className="chart-panel gate-history-panel">
      <div className="chart-panel-title"><strong>تاریخچهٔ گیت هر Head</strong><small>۵ / ۱۵ / ۳۰ دقیقه</small></div>
      <ChartEmpty>جزئیات headها برای ساخت تاریخچهٔ گیت موجود نیست.</ChartEmpty>
    </article>;
  }
  return <article className="chart-panel gate-history-panel">
    <div className="chart-panel-title">
      <strong>تاریخچهٔ گیت هر Head</strong>
      <small>هر ستون یک باندل · قدیمی ← جدید</small>
    </div>
    <div className="gate-history-scroll">
      <div className="gate-history-matrix" style={{ '--gate-columns': points.length } as React.CSSProperties}>
        <span className="gate-history-corner">HEAD</span>
        {points.map((point, index) => <span
          className="gate-history-head"
          key={`gate-head-${point.key}`}
          title={point.bundleId ?? undefined}
        >#{number(point.ordinal ?? index + 1)}</span>)}
        {horizons.map((horizon) => <div className="gate-history-row" key={horizon}>
          <strong>{number(horizon)}m</strong>
          {points.map((point) => {
            const head = point.heads.find((candidate) => candidate.horizonMinutes === horizon);
            const state = !head
              ? 'missing'
              : head.gatePassed === true
                ? 'pass'
                : head.gatePassed === false
                  ? 'reject'
                  : 'unknown';
            return <span
              className={`gate-history-cell gate-${state}`}
              key={`${horizon}-${point.key}`}
              title={`${point.bundleId ?? point.key} | ${horizon}m | gate ${state}${head?.quality.failureCount === null || head?.quality.failureCount === undefined ? '' : ` | failures ${head.quality.failureCount}`}`}
            >{state === 'pass' ? '✓' : state === 'reject' ? '×' : state === 'missing' ? '–' : '?'}</span>;
          })}
        </div>)}
      </div>
    </div>
    <div className="gate-history-legend">
      <span><i className="gate-pass" />قبول</span>
      <span><i className="gate-reject" />رد</span>
      <span><i className="gate-unknown" />نامشخص</span>
      <span><i className="gate-missing" />Head غایب</span>
    </div>
  </article>;
}

function LatestQuality({ point }: { point: TrainingProgressPointView | null }): React.ReactElement {
  if (!point) {
    return <article className="chart-panel"><ChartEmpty>هنوز باندلی برای نمایش کیفیت ثبت نشده است.</ChartEmpty></article>;
  }
  const quality = point.quality;
  const sortedHeads = [...point.heads].sort((left, right) =>
    (left.horizonMinutes ?? Number.MAX_SAFE_INTEGER) - (right.horizonMinutes ?? Number.MAX_SAFE_INTEGER)
  );
  return <article className="chart-panel training-quality-panel">
    <div className="chart-panel-title">
      <div><span className={`training-outcome-dot training-marker-${point.outcome}`} /><strong>کیفیت بدترین Head در آخرین باندل</strong></div>
      <span className={`training-result-label result-${point.outcome}`}>{outcomeLabel[point.outcome]}</span>
    </div>
    <div className="training-quality-facts">
      <span><small>بازده Test</small><b>{percent(quality.worstTestNetReturn)}</b></span>
      <span><small>Sharpe Test</small><b>{number(quality.worstTestSharpe, 3)}</b></span>
      <span><small>Hit rate</small><b>{percent(quality.worstTestHitRate)}</b></span>
      <span><small>ROC-AUC</small><b>{number(quality.worstTestRocAuc, 3)}</b></span>
      <span><small>Max drawdown</small><b>{percent(quality.worstTestMaxDrawdown)}</b></span>
      <span><small>گیت‌های ردشده</small><b>{number(quality.failureCount)}</b></span>
    </div>
    {sortedHeads.length ? <>
      <div className="training-heads" aria-label="نتیجه headهای آخرین باندل">
        {sortedHeads.map((head, index) => <span
          className={head.gatePassed === true ? 'head-pass' : head.gatePassed === false ? 'head-reject' : 'head-unknown'}
          key={`${head.modelType ?? 'head'}-${head.horizonMinutes ?? index}`}
          title={`${head.modelType ?? 'head'} | dataset ${head.datasetVersion ?? 'ناموجود'} | پایان داده ${head.periodEnd ?? 'ناموجود'}`}
        >
          <b>{head.horizonMinutes === null ? '?' : `${number(head.horizonMinutes)}m`}</b>
          {head.gatePassed === true ? 'قبول' : head.gatePassed === false ? 'رد' : head.status ?? 'نامشخص'}
        </span>)}
      </div>
      <div className="head-quality-table-wrap">
        <table className="head-quality-table">
          <thead><tr>
            <th>Head</th>
            <th>Test return</th>
            <th>Sharpe</th>
            <th>Hit rate</th>
            <th>ROC-AUC</th>
            <th>Max DD</th>
            <th>Stress return</th>
          </tr></thead>
          <tbody>{sortedHeads.map((head, index) => <tr key={`quality-${head.modelType ?? index}`}>
            <td className="ltr">{head.horizonMinutes === null ? '?' : `${number(head.horizonMinutes)}m`}</td>
            <td>{percent(head.quality.testNetReturn)}</td>
            <td>{number(head.quality.testSharpe, 3)}</td>
            <td>{percent(head.quality.testHitRate)}</td>
            <td>{number(head.quality.testRocAuc, 3)}</td>
            <td>{percent(head.quality.testMaxDrawdown)}</td>
            <td>{percent(head.quality.stressNetReturn)}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </> : <p className="training-data-note">جزئیات headها در پاسخ فعلی موجود نیست.</p>}
  </article>;
}

function PrequentialShadow({ point }: { point: TrainingProgressPointView | null }): React.ReactElement {
  const shadow = point?.prequential;
  if (!point || !shadow) {
    return <article className="chart-panel training-shadow-panel">
      <div className="chart-panel-title"><strong>شواهد Prequential Shadow</strong><small>فقط نتیجهٔ بالغ‌شده</small></div>
      <ChartEmpty>هنوز وضعیت پیش‌بینی‌های Shadow از endpoint دریافت نشده است.</ChartEmpty>
    </article>;
  }
  return <article className="chart-panel training-shadow-panel">
    <div className="chart-panel-title">
      <strong>شواهد Prequential Shadow</strong>
      <small>{shadow.available === true ? `آخرین برچسب ${timestamp(shadow.lastLabeledAt)}` : 'هنوز نتیجهٔ بالغ‌شدهٔ قابل ارزیابی ندارد'}</small>
    </div>
    <div className="training-shadow-grid">
      <span><small>بالغ‌شده</small><b>{number(shadow.maturedPredictions)}</b></span>
      <span><small>در انتظار</small><b>{number(shadow.pendingPredictions)}</b></span>
      <span><small>پیش‌بینی فعال</small><b>{number(shadow.activePredictions)}</b></span>
      <span><small>پوشش</small><b>{percent(shadow.coverage)}</b></span>
      <span><small>دقت فعال</small><b>{percent(shadow.activeHitRate)}</b></span>
      <span><small>بازده جهت‌دار خالص</small><b>{percent(shadow.netDirectionalReturn)}</b></span>
    </div>
    <p className="training-data-note">{shadow.available === true
      ? 'این اعداد از پیش‌بینی‌هایی می‌آیند که ابتدا ثبت شده‌اند و بعد از پایان افق با بازار واقعی سنجیده شده‌اند؛ بازاجرای همان holdout نیستند.'
      : 'صفر یا خط تیره در این بخش به معنی موفقیت مدل نیست؛ تا وقتی پیش‌بینی بالغ‌شده نداریم، hit-rate و بازده Shadow قابل ارزیابی نیست.'}</p>
  </article>;
}

function EvidenceNotice({ point }: { point: TrainingProgressPointView }): React.ReactElement {
  const evidence = point.evidence;
  const newDatasets = point.thisRun.newDatasetVersions;
  if (evidence.state === 'advanced') {
    return <div className="training-evidence-notice evidence-is-new">
      <strong>شواهد تازه وارد شده است.</strong>
      <span>
        پایان پنجرهٔ بازار جلو رفته؛ {number(evidence.advancedHeadCount)} از {number(evidence.comparableHeadCount)} head قابل مقایسه پیشروی داشته‌اند
        و {number(newDatasets)} snapshot دیتاست تازه ثبت شده است.
      </span>
      <small className="ltr">latest period end: {timestamp(evidence.latestPeriodEnd)}</small>
    </div>;
  }
  if (evidence.state === 'overlap') {
    return <div className="training-evidence-notice evidence-is-overlap">
      <strong>این اجرا شواهد زمانی تازه‌ای اضافه نکرده است.</strong>
      <span>تعداد اجرای تست بیشتر شده، اما پنجرهٔ بازار جلو نرفته؛ بنابراین بخش‌هایی از validation و holdout با اجراهای قبل هم‌پوشانی دارند.</span>
      <small className="ltr">latest period end: {timestamp(evidence.latestPeriodEnd)}</small>
    </div>;
  }
  return <div className="training-evidence-notice evidence-is-unknown">
    <strong>تازگی شواهد قابل تشخیص نیست.</strong>
    <span>endpoint هنوز مقایسهٔ periodEnd این باندل با باندل قبلی را اعلام نکرده است؛ از روی رشد شمارنده‌ها استقلال داده را فرض نمی‌کنیم.</span>
  </div>;
}

export function TrainingProgress({ initialProgress = null }: Props): React.ReactElement {
  const [progress, setProgress] = useState<UnifiedTrainingProgress | null>(initialProgress);
  const [connected, setConnected] = useState(initialProgress !== null);
  const [lastSuccessfulRefresh, setLastSuccessfulRefresh] = useState<string | null>(
    initialProgress?.generatedAt ?? null
  );
  const view = useMemo(() => buildTrainingProgressView(progress), [progress]);

  useEffect(() => {
    let active = true;
    const refresh = async (): Promise<void> => {
      const result = await getUnifiedTrainingProgress(24);
      if (!active) return;
      setConnected(result !== null);
      if (result) {
        setProgress(result);
        setLastSuccessfulRefresh(result.generatedAt ?? new Date().toISOString());
      }
    };
    void refresh();
    const timer = setInterval(() => void refresh(), 30_000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const latest = view.latest;
  return <section className="card training-progress-card">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">UNIFIED TRAINING EVIDENCE</p>
        <h2>پیشرفت واقعی آموزش و عمق آزمون‌ها</h2>
        <p className="muted">هر نقطه یک باندل هماهنگ ۵، ۱۵ و ۳۰ دقیقه‌ای است. نمودار فقط داده‌ای را رسم می‌کند که API ثبت کرده و هر ۳۰ ثانیه تازه می‌شود.</p>
      </div>
      <div className={`training-live-state ${connected ? 'is-connected' : 'is-disconnected'}`} aria-live="polite">
        <span className={`agent-dot ${connected ? 'dot-healthy' : 'dot-error'}`} />
        <b>{connected ? 'متصل به تاریخچهٔ آموزش' : 'endpoint در دسترس نیست'}</b>
        <small>آخرین داده: <span className="ltr">{timestamp(lastSuccessfulRefresh ?? view.generatedAt)}</span></small>
      </div>
    </div>

    <div className="training-progress-kpis">
      <span><small>کل باندل‌های ثبت‌شده</small><b>{number(view.summary.totalBundles)}</b><em>{number(view.summary.returnedBundles)} در نمودار · {number(view.summary.completeBundles)} کامل · {number(view.summary.partialBundles)} ناقص</em></span>
      <span><small>ارزیابی تجمعی Walk-forward</small><b>{number(view.summary.cumulativeWalkForwardEvaluations)}</b><em>fold × seed × head</em></span>
      <span><small>نمونهٔ تجمعی Validation</small><b>{number(view.summary.cumulativeValidationHeadSamples)}</b><em>شمارش head-sample</em></span>
      <span><small>نمونهٔ تجمعی Holdout</small><b>{number(view.summary.cumulativeHoldoutHeadSamples)}</b><em>شمارش head-sample</em></span>
      <span><small>snapshot متمایز دیتاست</small><b>{number(view.summary.distinctDatasetVersions)}</b><em>معادل نمونهٔ مستقل نیست</em></span>
      <span className={`evidence-kpi evidence-${latest?.evidence.state ?? 'unknown'}`}><small>شواهد آخرین اجرا</small><b>{latest ? evidenceLabel[latest.evidence.state] : '—'}</b><em>{number(latest?.thisRun.newDatasetVersions ?? null)} دیتاست تازه</em></span>
    </div>

    {!view.points.length ? <ChartEmpty>
      هنوز تاریخچهٔ گروه‌بندی‌شدهٔ باندل‌ها از API دریافت نشده است. تا زمان آماده‌شدن endpoint هیچ مقدار نمونه‌ای یا ساختگی نمایش داده نمی‌شود.
    </ChartEmpty> : <>
      <div className="training-chart-panel">
        <div className="chart-panel-title">
          <div><strong>رشد تجمعی آزمون‌ها</strong></div>
          <small>قدیمی → جدید؛ نشانگر سبز قبول، قرمز رد و زرد باندل ناقص است</small>
        </div>
        <div className="training-chart-legend">
          <span><i className="legend-validation" />Validation head-samples</span>
          <span><i className="legend-holdout" />Holdout head-samples</span>
          <span><i className="legend-wf" />Walk-forward evaluations</span>
          <span><i className="legend-evidence" />پنجرهٔ بازار تازه</span>
        </div>
        <CumulativeProgressChart points={view.points} />
      </div>

      <div className="training-head-dashboard">
        <HeadQualityTrend
          caption="بازده خالص holdout هر head"
          metric="testNetReturn"
          points={view.points}
          title="روند Test return"
        />
        <HeadQualityTrend
          caption="Sharpe holdout هر head"
          metric="testSharpe"
          points={view.points}
          title="روند Test Sharpe"
        />
        <HeadQualityTrend
          caption="دقت جهت روی locked holdout هر head"
          metric="testHitRate"
          points={view.points}
          title="روند Hit rate OOS"
        />
        <HeadQualityTrend
          caption="بازده با هزینهٔ اجرای افزایش‌یافته"
          metric="stressNetReturn"
          points={view.points}
          title="روند Stress return"
        />
        <GateHistoryMatrix points={view.points} />
      </div>

      {latest ? <>
        <div className="training-run-strip">
          <span><small>آخرین باندل</small><b className="ltr" title={latest.bundleId ?? undefined}>{latest.bundleId ?? '—'}</b></span>
          <span><small>WF همین اجرا</small><b>{number(latest.thisRun.walkForwardEvaluations)}</b></span>
          <span><small>Validation همین اجرا</small><b>{number(latest.thisRun.validationHeadSamples)}</b></span>
          <span><small>Holdout همین اجرا</small><b>{number(latest.thisRun.holdoutHeadSamples)}</b></span>
          <span><small>سناریوی Stress</small><b>{number(latest.thisRun.stressScenarios)}</b></span>
          <span><small>مدت اجرا</small><b>{duration(latest.durationMs)}</b></span>
        </div>
        <EvidenceNotice point={latest} />
      </> : null}

      <div className="training-detail-grid">
        <LatestQuality point={latest} />
        <PrequentialShadow point={latest} />
      </div>
    </>}

    <div className="training-policy-note">
      <strong>فرق «تست بیشتر» با «شواهد تازه»</strong>
      <p>
        خطوط تجمعی تعداد ارزیابی‌ها و head-sampleهای اجراشده را نشان می‌دهند. پنجره‌های زمانی چند اجرای پیاپی می‌توانند هم‌پوشان باشند؛ پس جمع validation یا holdout به‌تنهایی تعداد نمونهٔ مستقل جدید نیست.
        شواهد تازه زمانی جدا علامت می‌خورد که backend پیشروی واقعی پایان پنجرهٔ بازار را تأیید کند. snapshot متمایز دیتاست نیز ممکن است فقط نسخهٔ تازه‌ای از پنجره‌ای هم‌پوشان باشد.
      </p>
      {view.policy.prequentialShadowMatchesTrainingFirstPassageContract === false ? <p>
        قرارداد Shadow با برچسب first-passage آموزشی یکی نیست
        {view.policy.prequentialShadowLabelContract ? <> و با شناسهٔ <span className="ltr">{view.policy.prequentialShadowLabelContract}</span> گزارش می‌شود</> : null}.
        این بازخورد برای پایش بیرون‌نمونه مفید است، اما معیار همان آزمون آموزشی محسوب نمی‌شود
        {view.policy.prequentialShadowCanApprove === false ? ' و به‌تنهایی اجازهٔ تأیید مدل نمی‌دهد.' : '.'}
      </p> : null}
      <div className="training-result-summary">
        <span>نتیجه در بازهٔ نمودار</span>
        <span className="result-passed">قبول: {number(view.summary.passedReturned)}</span>
        <span className="result-rejected">رد: {number(view.summary.rejectedReturned)}</span>
        <span className="result-partial">ناقص: {number(view.summary.partialReturned)}</span>
        {view.hasCumulativeRegression ? <span className="result-warning">هشدار: شمارندهٔ تجمعی کاهش داشته است</span> : null}
      </div>
    </div>
  </section>;
}
