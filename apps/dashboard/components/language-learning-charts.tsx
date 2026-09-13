import React from 'react';

type LanguagePoint = {
  runId: string;
  occurredAt: string | null;
  resultStatus: string;
  samples: number | null;
  testSamples: number | null;
  trustedTeacherSamples: number | null;
  eventMacroF1: number | null;
  impactMacroF1: number | null;
  currencyMacroF1: number | null;
  toneMacroF1: number | null;
};

type LanguageView = {
  available: boolean;
  attempts: LanguagePoint[];
  points: LanguagePoint[];
  schedule: Record<string, unknown>;
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const text = (value: unknown, maximum = 180): string =>
  typeof value === 'string' ? value.slice(0, maximum) : '';
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};

export function buildLanguageLearningView(value: unknown): LanguageView {
  if (!value || typeof value !== 'object') {
    return { available: false, attempts: [], points: [], schedule: {} };
  }
  const payload = value as Record<string, unknown>;
  const rawPoints = Array.isArray(payload.points) ? payload.points : [];
  const parsed = rawPoints.flatMap((item): LanguagePoint[] => {
    const row = record(item);
    const occurredAt = text(row.occurredAt);
    if (!occurredAt || !Number.isFinite(Date.parse(occurredAt))) return [];
    return [{
      runId: text(row.runId, 160),
      occurredAt,
      resultStatus: text(row.resultStatus, 32) || 'unknown',
      samples: finite(row.samples),
      testSamples: finite(row.testSamples),
      trustedTeacherSamples: finite(row.trustedTeacherSamples),
      eventMacroF1: finite(row.eventMacroF1),
      impactMacroF1: finite(row.impactMacroF1),
      currencyMacroF1: finite(row.currencyMacroF1),
      toneMacroF1: finite(row.toneMacroF1)
    }];
  });
  const attempts = parsed.slice(-12);
  const points = parsed.filter((point) => {
    const hasQuality = metricSeries.some((series) => point[series.key] !== null);
    return point.resultStatus === 'trained' || hasQuality;
  }).slice(-12);
  return {
    available: true,
    attempts,
    points,
    schedule: record(payload.schedule)
  };
}

const fa = (value: number | null, digits = 0): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const pct = (value: number | null): string => value === null
  ? '—'
  : `${fa(value * 100, 1)}٪`;
const when = (value: string | null): string => value
  ? new Date(value).toLocaleString('fa-IR')
  : '—';

const metricSeries = [
  { key: 'eventMacroF1', label: 'نوع رویداد', color: '#5eead4' },
  { key: 'impactMacroF1', label: 'شدت اثر', color: '#60a5fa' },
  { key: 'currencyMacroF1', label: 'ارز', color: '#c084fc' },
  { key: 'toneMacroF1', label: 'لحن', color: '#f59e0b' }
] as const;

function F1Chart({ points }: { points: LanguagePoint[] }): React.ReactElement {
  const width = 760;
  const height = 230;
  const left = 52;
  const right = 744;
  const top = 18;
  const bottom = 196;
  const x = (index: number): number => points.length <= 1
    ? (left + right) / 2
    : left + ((right - left) * index / (points.length - 1));
  const y = (value: number): number => bottom - ((bottom - top) * Math.max(0, Math.min(1, value)));
  const anyMetric = points.some((point) => metricSeries.some((series) => point[series.key] !== null));
  if (!anyMetric) return <div className="chart-empty">هنوز آزمون قفل‌شدهٔ معلم مستقل برای رسم Macro-F1 ثبت نشده است.</div>;
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="روند Macro-F1 مدل چندزبانه اخبار روی آزمون زمانی قفل‌شده">
      {[0, .25, .5, .75, 1].map((guide) => <g key={guide}>
        <line className="chart-grid-line" x1={left} x2={right} y1={y(guide)} y2={y(guide)} />
        <text className="chart-axis-label" x={left - 8} y={y(guide) + 4}>{fa(guide * 100, 0)}٪</text>
      </g>)}
      {metricSeries.map((series) => {
        const segments: string[] = [];
        let current: string[] = [];
        points.forEach((point, index) => {
          const value = point[series.key];
          if (value === null) {
            if (current.length) segments.push(current.join(' '));
            current = [];
          } else current.push(`${x(index)},${y(value)}`);
        });
        if (current.length) segments.push(current.join(' '));
        return <g key={series.key}>
          {segments.map((segment, index) => <polyline key={index} points={segment} fill="none" stroke={series.color} strokeWidth="3" strokeLinejoin="round" />)}
        </g>;
      })}
      <text className="chart-x-label" x={left} y="222">{when(points[0]?.occurredAt ?? null)}</text>
      <text className="chart-x-label chart-x-label-end" x={right} y="222">{when(points.at(-1)?.occurredAt ?? null)}</text>
    </svg>
    <div className="training-chart-legend">
      {metricSeries.map((series) => <span key={series.key}><i style={{ background: series.color }} />{series.label}</span>)}
    </div>
  </div>;
}

function CorpusChart({ points }: { points: LanguagePoint[] }): React.ReactElement {
  const usable = points.filter((point) => point.samples !== null || point.trustedTeacherSamples !== null || point.testSamples !== null);
  if (!usable.length) return <div className="chart-empty">اندازهٔ corpus و معلم مستقل هنوز در چرخه‌های ثبت‌شده موجود نیست.</div>;
  const width = 760;
  const height = 230;
  const left = 52;
  const right = 744;
  const top = 18;
  const bottom = 196;
  const maximum = Math.max(1, ...usable.flatMap((point) => [point.samples, point.trustedTeacherSamples, point.testSamples].filter((item): item is number => item !== null)));
  const band = (right - left) / usable.length;
  const y = (value: number): number => bottom - ((bottom - top) * value / maximum);
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="رشد corpus، معلم مستقل و آزمون قفل‌شده مدل زبان اخبار">
      {[0, .5, 1].map((guide) => <g key={guide}>
        <line className="chart-grid-line" x1={left} x2={right} y1={y(maximum * guide)} y2={y(maximum * guide)} />
        <text className="chart-axis-label" x={left - 8} y={y(maximum * guide) + 4}>{fa(maximum * guide, 0)}</text>
      </g>)}
      {usable.map((point, index) => {
        const center = left + band * (index + .5);
        const values = [point.samples, point.trustedTeacherSamples, point.testSamples];
        const colors = ['#60a5fa', '#5eead4', '#f59e0b'];
        return <g key={`${point.runId}:${point.occurredAt}`}>
          {values.map((value, offset) => value === null ? null : <rect
            key={offset}
            x={center + ((offset - 1) * Math.min(10, band / 5)) - 4}
            y={y(value)}
            width="8"
            height={Math.max(1, bottom - y(value))}
            rx="2"
            fill={colors[offset]}
          />)}
        </g>;
      })}
      <text className="chart-x-label" x={left} y="222">قدیمی‌تر</text>
      <text className="chart-x-label chart-x-label-end" x={right} y="222">جدیدتر</text>
    </svg>
    <div className="training-chart-legend">
      <span><i style={{ background: '#60a5fa' }} />کل خبر</span>
      <span><i style={{ background: '#5eead4' }} />معلم مستقل</span>
      <span><i style={{ background: '#f59e0b' }} />آزمون قفل‌شده</span>
    </div>
  </div>;
}

export function LanguageLearningCharts({ progress }: { progress: unknown }): React.ReactElement {
  const view = buildLanguageLearningView(progress);
  const latest = view.points.at(-1);
  const latestAttempt = view.attempts.at(-1);
  const interval = finite(view.schedule.intervalSeconds);
  return <section className="card chart-section">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">MULTILINGUAL NEWS UNDERSTANDING</p>
        <h2>رشد واقعی مدل زبان و فهم اخبار</h2>
        <p className="muted">سنجش فقط روی برچسب معلم مستقل و جداسازی زمانی است؛ این نمودار دقت جهت بازار یا سوددهی را نشان نمی‌دهد.</p>
      </div>
      <div className="chart-kpis">
        <span>چرخه <b>{interval === null ? '—' : `${fa(interval / 3600, 1)} ساعت`}</b></span>
        <span>کل خبر <b>{fa(latest?.samples ?? null, 0)}</b></span>
        <span>معلم مستقل <b>{fa(latest?.trustedTeacherSamples ?? null, 0)}</b></span>
        <span>F1 رویداد <b>{pct(latest?.eventMacroF1 ?? null)}</b></span>
        <span>آخرین تلاش <b>{latestAttempt?.resultStatus ?? '—'}</b></span>
      </div>
    </div>
    {!view.available
      ? <div className="chart-empty chart-error">endpoint پیشرفت مدل زبان در دسترس نیست.</div>
      : !view.points.length
        ? <div className="chart-empty">تلاش‌های زمان‌بندی‌شده ثبت شده‌اند، اما هنوز مدل آموزش‌دیده یا آزمون کیفیت معتبری برای رسم وجود ندارد. آخرین تلاش: {latestAttempt?.resultStatus ?? '—'} · {when(latestAttempt?.occurredAt ?? null)}</div>
        : <div className="analytics-grid">
          <article className="chart-panel">
            <div className="chart-panel-title"><strong>Macro-F1 آزمون قفل‌شده</strong><small>{latest?.resultStatus ?? 'unknown'} · {when(latest?.occurredAt ?? null)}</small></div>
            <F1Chart points={view.points} />
          </article>
          <article className="chart-panel">
            <div className="chart-panel-title"><strong>رشد داده و شواهد مستقل</strong><small>حداکثر ۱۲ آموزش واقعی؛ تلاش skipped وارد خط نمی‌شود</small></div>
            <CorpusChart points={view.points} />
          </article>
        </div>}
  </section>;
}
