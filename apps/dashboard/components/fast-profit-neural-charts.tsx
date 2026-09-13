import React from 'react';
import type { DecisionLearningReport, FastProfitTelemetry, UnifiedMarketAnalytics } from '../lib/api';
import type { HistoricalFastOpportunityTelemetry } from '../lib/historical-fast-opportunity';
import {
  calibrationPoints,
  cumulativeIncidencePoints,
  excursionPoints,
  fastProfitCdfPoints,
  fastProfitSeriesSegments,
  heatmapCells,
  historicalCdfPoints,
  historicalCohortPoints,
  historicalHistogramPoints,
  historicalTargetRiskPoints,
  modelAgreementPoints,
  predictedTimePoints,
  stabilityPoints,
  thresholdPoints,
  unavailableReason,
  type FastProfitPoint
} from '../lib/fast-profit-analytics';

type Series = { key: string; label: string; color: string };

const width = 680;
const height = 232;
const left = 58;
const right = 658;
const top = 18;
const bottom = 184;
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const fa = (value: number | null, digits = 2): string => value === null
  ? 'N/A'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const pct = (value: number | null, digits = 1): string => value === null ? 'N/A' : `${fa(value * 100, digits)}٪`;

const reasonLabels: Record<string, string> = {
  FAST_PROFIT_TELEMETRY_UNAVAILABLE: 'اتصال تله‌متری fast-profit برقرار نیست.',
  NO_RECORDED_EVIDENCE: 'شاهد ثبت‌شده‌ای برای این نمودار وجود ندارد.',
  FAST_PROFIT_FEEDBACK_NOT_RECORDED: 'برچسب بالغ پنج‌کندلی fast-profit هنوز در feedback ثبت نشده است.',
  NO_MATURED_5M_FIRST_PASSAGE_FEEDBACK: 'بازخورد بالغ first-passage افق ۵ دقیقه موجود نیست.',
  PREDICTED_TIME_TO_PROFIT_NOT_RECORDED: 'مدل هنوز زمان پیش‌بینی‌شده تا 1R را در metadata ثبت نکرده است.',
  NO_ACTIVE_PREDICTIONS_WITH_DIRECTIONAL_PROBABILITY: 'احتمال معتبر و برچسب بالغ کافی برای محاسبه ثبت نشده است.',
  FAST_PROFIT_EXCURSION_NOT_RECORDED: 'MFE/MAE واقعی fast-profit هنوز ثبت نشده است.',
  NO_FOLD_OR_SEED_AGGREGATES_RECORDED: 'خلاصهٔ واقعی fold/seed در اجرای آموزش ثبت نشده است.'
};

function Watermark({ reason }: { reason: string | null }): React.ReactElement {
  const code = reason ?? 'NO_RECORDED_EVIDENCE';
  return <div className="fp-na" role="status" data-watermark="N/A">
    <b>N/A</b>
    <span>{reasonLabels[code] ?? code}</span>
  </div>;
}

function Legend({ series }: { series: Series[] }): React.ReactElement {
  return <div className="fp-legend">{series.map((item) => <span key={item.key}>
    <i style={{ background: item.color }} />{item.label}
  </span>)}</div>;
}

function LineChart({
  points,
  series,
  fixedDomain,
  percent = false,
  ariaLabel
}: {
  points: FastProfitPoint[];
  series: Series[];
  fixedDomain?: [number, number];
  percent?: boolean;
  ariaLabel: string;
}): React.ReactElement {
  const values = points.flatMap((point) => series.flatMap((item) => {
    const value = finite(point.values[item.key]);
    return value === null ? [] : [value];
  }));
  if (!points.length || !values.length) return <Watermark reason="NO_RECORDED_EVIDENCE" />;
  let minimum = fixedDomain?.[0] ?? Math.min(0, ...values);
  let maximum = fixedDomain?.[1] ?? Math.max(0, ...values);
  if (minimum === maximum) {
    const padding = Math.max(.01, Math.abs(minimum) * .1);
    minimum -= padding;
    maximum += padding;
  }
  const xAt = (index: number): number => points.length <= 1
    ? (left + right) / 2
    : left + ((right - left) * index / (points.length - 1));
  const yAt = (value: number): number => bottom
    - ((value - minimum) / Math.max(Number.EPSILON, maximum - minimum)) * (bottom - top);
  const format = (value: number): string => percent ? pct(value) : fa(value, 3);
  return <div className="fp-canvas"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={ariaLabel}>
    {[0, .25, .5, .75, 1].map((ratio) => {
      const y = top + (bottom - top) * ratio;
      const value = maximum - (maximum - minimum) * ratio;
      return <g key={ratio}><line className="fp-grid-line" x1={left} x2={right} y1={y} y2={y} />
        <text className="fp-axis" x={left - 8} y={y + 4}>{format(value)}</text></g>;
    })}
    {minimum < 0 && maximum > 0 ? <line className="fp-zero-line" x1={left} x2={right} y1={yAt(0)} y2={yAt(0)} /> : null}
    {series.map((item) => {
      const segments = fastProfitSeriesSegments(points, item.key);
      const nodes = segments.flat();
      return <g key={item.key}>
        {segments.map((segment, segmentIndex) => segment.length > 1
          ? <polyline key={`${item.key}-segment-${segmentIndex}`} data-continuity={segment[0]?.point.continuityKey ?? 'single'} fill="none" points={segment.map((node) => `${xAt(node.index)},${yAt(node.value)}`).join(' ')} stroke={item.color} strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
          : null)}
        {nodes.map((node) => <circle key={`${item.key}-${node.point.key}`} cx={xAt(node.index)} cy={yAt(node.value)} r="3.8" fill={item.color} stroke="#07131f" strokeWidth="1.5">
          <title>{`${node.point.title} | ${item.label}: ${format(node.value)}`}</title>
        </circle>)}
      </g>;
    })}
    <text className="fp-x-axis" x={left} y="218">{points[0]?.label}</text>
    <text className="fp-x-axis fp-x-axis-end" x={right} y="218">{points.at(-1)?.label}</text>
  </svg></div>;
}

function ScatterChart({
  points,
  xKey,
  yKey,
  xLabel,
  yLabel,
  fixedDomain,
  ariaLabel,
  color = '#55b7ff'
}: {
  points: FastProfitPoint[];
  xKey: string;
  yKey: string;
  xLabel: string;
  yLabel: string;
  fixedDomain?: [number, number];
  ariaLabel: string;
  color?: string;
}): React.ReactElement {
  const nodes = points.flatMap((point) => {
    const x = finite(point.values[xKey]);
    const y = finite(point.values[yKey]);
    return x === null || y === null ? [] : [{ point, x, y }];
  });
  if (!nodes.length) return <Watermark reason="NO_RECORDED_EVIDENCE" />;
  const all = nodes.flatMap((node) => [node.x, node.y]);
  let minimum = fixedDomain?.[0] ?? Math.min(0, ...all);
  let maximum = fixedDomain?.[1] ?? Math.max(...all, .01);
  if (minimum === maximum) maximum = minimum + 1;
  const xAt = (value: number): number => left + ((value - minimum) / (maximum - minimum)) * (right - left);
  const yAt = (value: number): number => bottom - ((value - minimum) / (maximum - minimum)) * (bottom - top);
  return <div className="fp-canvas"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={ariaLabel}>
    {[0, .25, .5, .75, 1].map((ratio) => {
      const x = left + (right - left) * ratio;
      const y = bottom - (bottom - top) * ratio;
      const value = minimum + (maximum - minimum) * ratio;
      return <g key={ratio}><line className="fp-grid-line" x1={x} x2={x} y1={top} y2={bottom} />
        <line className="fp-grid-line" x1={left} x2={right} y1={y} y2={y} />
        <text className="fp-axis" x={left - 8} y={y + 4}>{fa(value, 2)}</text>
        <text className="fp-x-tick" x={x} y={bottom + 16}>{fa(value, 2)}</text></g>;
    })}
    <line className="fp-reference-line" x1={left} y1={bottom} x2={right} y2={top} />
    {nodes.map((node) => <circle key={node.point.key} cx={xAt(node.x)} cy={yAt(node.y)} r="4.4" fill={color} fillOpacity=".78" stroke="#07131f" strokeWidth="1.4">
      <title>{`${node.point.title} | ${xLabel}: ${fa(node.x, 3)} | ${yLabel}: ${fa(node.y, 3)}`}</title>
    </circle>)}
    <text className="fp-axis-title" x={right} y="229">{xLabel}</text>
    <text className="fp-axis-title fp-axis-title-y" transform={`translate(14 ${(top + bottom) / 2}) rotate(-90)`}>{yLabel}</text>
  </svg></div>;
}

function HistogramBars({
  points,
  series
}: {
  points: FastProfitPoint[];
  series: Series[];
}): React.ReactElement {
  const maximum = Math.max(0, ...points.flatMap((point) => series.flatMap((item) => {
    const value = finite(point.values[item.key]);
    return value === null ? [] : [value];
  })));
  if (!points.length || !(maximum > 0)) return <Watermark reason="NO_RECORDED_EVIDENCE" />;
  return <div className="fp-histogram" role="img" aria-label="Recorded historical distribution">
    {points.map((point) => <div className="fp-histogram-group" key={point.key}>
      <div className="fp-histogram-bars">{series.map((item) => {
        const value = finite(point.values[item.key]);
        return value === null ? null : <i key={item.key} style={{ height: `${Math.max(2, value / maximum * 100)}%`, background: item.color }} title={`${point.title} | ${item.label}: ${fa(value, 0)}`} />;
      })}</div>
      <small>{point.label}</small>
    </div>)}
  </div>;
}

function Panel({
  eyebrow,
  title,
  badge,
  children,
  wide = false,
  note
}: {
  eyebrow: string;
  title: string;
  badge: string;
  children: React.ReactNode;
  wide?: boolean;
  note?: string;
}): React.ReactElement {
  return <article className={`fp-panel${wide ? ' fp-panel-wide' : ''}`}>
    <div className="fp-panel-head"><div><small>{eyebrow}</small><h3>{title}</h3></div><b>{badge}</b></div>
    {children}
    {note ? <p className="fp-note">{note}</p> : null}
  </article>;
}

const sessionLabels: Record<string, string> = {
  asia: 'آسیا',
  london: 'لندن',
  new_york: 'نیویورک',
  london_new_york_overlap: 'هم‌پوشانی',
  off_hours: 'خارج سشن'
};

function Heatmap({ telemetry }: { telemetry: FastProfitTelemetry | null | undefined }): React.ReactElement {
  const cells = heatmapCells(telemetry);
  if (!cells.length) return <Watermark reason={unavailableReason(telemetry, 'sessionMonthHeatmap')} />;
  const months = [...new Set(cells.map((cell) => cell.month))];
  const sessions = ['asia', 'london', 'london_new_york_overlap', 'new_york', 'off_hours'];
  const byKey = new Map(cells.map((cell) => [`${cell.month}:${cell.session}`, cell]));
  return <div className="fp-heatmap-scroll"><div className="fp-heatmap" style={{ '--fp-months': months.length } as React.CSSProperties}>
    <span className="fp-heatmap-corner">سشن / ماه</span>
    {months.map((month) => <strong key={month}>{month}</strong>)}
    {sessions.map((session) => <React.Fragment key={session}>
      <span className="fp-heatmap-label">{sessionLabels[session] ?? session}</span>
      {months.map((month) => {
        const cell = byKey.get(`${month}:${session}`);
        return cell ? <i key={`${month}:${session}`} style={{ '--fp-rate': cell.targetRate } as React.CSSProperties} title={`${month} | ${sessionLabels[session]} | ${cell.samples} نمونه | ${pct(cell.targetRate)}`}>
          <b>{pct(cell.targetRate, 0)}</b><small>{fa(cell.samples, 0)}</small>
        </i> : <i className="is-na" key={`${month}:${session}`} data-watermark="N/A"><b>N/A</b></i>;
      })}
    </React.Fragment>)}
  </div></div>;
}

function ExcursionScatter({ telemetry }: { telemetry: FastProfitTelemetry | null | undefined }): React.ReactElement {
  const points = excursionPoints(telemetry);
  if (!points.length) return <Watermark reason={unavailableReason(telemetry, 'excursionVelocity')} />;
  return <ScatterChart points={points} xKey="mfe" yKey="mae" xLabel="MFE (R)" yLabel="MAE (R)" ariaLabel="پراکندگی MFE و MAE واقعی فرصت‌های پنج‌کندلی؛ سرعت سود در tooltip" color="#35d39a" />;
}

function Stability({ telemetry, axis }: { telemetry: FastProfitTelemetry | null | undefined; axis: 'seed' | 'fold' }): React.ReactElement {
  const points = stabilityPoints(telemetry, axis);
  if (!points.length) return <Watermark reason={unavailableReason(telemetry, 'stability')} />;
  return <><Legend series={[
    { key: 'netReturn', label: 'بازده OOS', color: '#55b7ff' },
    { key: 'balancedAccuracy', label: 'Balanced accuracy', color: '#a77bff' }
  ]} />
    <LineChart points={points} series={[
      { key: 'netReturn', label: 'بازده OOS', color: '#55b7ff' },
      { key: 'balancedAccuracy', label: 'Balanced accuracy', color: '#a77bff' }
    ]} ariaLabel={`پایداری واقعی مدل در ${axis}های ثبت‌شده`} />
  </>;
}

export function FastProfitNeuralCharts({
  analytics,
  learning: _learning,
  historical
}: {
  analytics: UnifiedMarketAnalytics | null;
  learning?: DecisionLearningReport | null;
  historical?: HistoricalFastOpportunityTelemetry | null;
}): React.ReactElement {
  const telemetry = analytics?.fastProfit;
  const cdf = fastProfitCdfPoints(telemetry);
  const incidence = cumulativeIncidencePoints(telemetry);
  const predictedTime = predictedTimePoints(telemetry);
  const thresholds = thresholdPoints(telemetry);
  const calibration = calibrationPoints(telemetry);
  const agreement = modelAgreementPoints(analytics);
  const maxLift = thresholds.reduce<number | null>((best, point) => {
    const lift = finite(point.values.lift);
    return lift === null ? best : best === null ? lift : Math.max(best, lift);
  }, null);
  const source = telemetry?.source;
  const historicalOneR = historicalCdfPoints(historical, 'oneR');
  const historicalOnePointFiveR = historicalCdfPoints(historical, 'onePointFiveR');
  const historicalTwoR = historicalCdfPoints(historical, 'twoR');
  const historicalCdf = [1, 2, 3, 4, 5].map((bar) => ({
    key: `historical-cdf-${bar}`,
    label: String(bar),
    title: `bar ${bar}`,
    values: {
      oneR: historicalOneR.find((point) => point.label === String(bar))?.values.rate ?? null,
      onePointFiveR: historicalOnePointFiveR.find((point) => point.label === String(bar))?.values.rate ?? null,
      twoR: historicalTwoR.find((point) => point.label === String(bar))?.values.rate ?? null
    }
  })).filter((point) => Object.values(point.values).some((value) => value !== null));
  const historicalRisk = historicalTargetRiskPoints(historical);
  const historicalMfe = historicalHistogramPoints(historical?.histograms.mfeR, 'mfe');
  const historicalMaeByLabel = new Map(historicalHistogramPoints(historical?.histograms.maeR, 'mae').map((point) => [point.label, point]));
  const historicalExcursion = historicalMfe.map((point) => ({
    ...point,
    values: { ...point.values, mae: historicalMaeByLabel.get(point.label)?.values.mae ?? null }
  }));
  const historicalVelocity = historicalHistogramPoints(historical?.histograms.fiveBarVelocityRPerBar, 'fiveBar');
  const historicalArrivalByLabel = new Map(historicalHistogramPoints(historical?.histograms.oneRArrivalVelocityRPerBar, 'arrival').map((point) => [point.label, point]));
  const historicalVelocityCombined = historicalVelocity.map((point) => ({
    ...point,
    values: { ...point.values, arrival: historicalArrivalByLabel.get(point.label)?.values.arrival ?? null }
  }));
  const historicalSessions = historicalCohortPoints(historical, 'bySession');
  return <section className="card fast-profit-neural">
    <div className="chart-section-head">
      <div><p className="eyebrow">FAST-PROFIT & NEURAL EVIDENCE</p><h2>آزمایشگاه واقعی سرعت سود و پایداری شبکه عصبی</h2>
        <p className="muted">تمام نقاط از feedback بالغ، خروجی inference ثبت‌شده یا آزمون OOS ساخته می‌شوند. دادهٔ غایب با N/A مشخص است و صفر فرض نمی‌شود.</p></div>
      <div className="fp-source">
        <span><small>مدل feedback</small><b>{source?.modelVersion ?? 'N/A'}</b></span>
        <span><small>نمونهٔ fast-profit</small><b>{fa(finite(source?.samples), 0)}</b></span>
        <span><small>منبع score</small><b>{source?.scoreSource ?? 'N/A'}</b></span>
        <span><small>آخرین شاهد</small><b>{source?.lastObservedAt?.slice(0, 16).replace('T', ' ') ?? 'N/A'}</b></span>
      </div>
    </div>
    <div className={`fp-census-status ${historical?.coverage.complete ? 'is-complete' : 'is-partial'}`} data-coverage={historical?.coverage.complete ? 'complete' : historical ? 'partial' : 'unavailable'}>
      <b>Historical PIT census: {historical?.source ?? 'N/A'}</b>
      <span>asOf {historical?.asOf ?? 'N/A'} · pages {fa(finite(historical?.coverage.pages), 0)} · scanned {fa(finite(historical?.coverage.scanned), 0)} · accepted {fa(finite(historical?.coverage.accepted), 0)}</span>
      <span>data watermark {historical?.dataWatermark ?? 'N/A'} · coverage {historical?.coverage.complete ? 'COMPLETE' : historical ? 'PARTIAL — unseen history is not estimated' : 'N/A'}</span>
    </div>
    <div className="fp-grid">
      <Panel eyebrow="HISTORICAL PIT CDF" title="زمان رسیدن واقعی به اهداف در گذشتهٔ بازار" badge={`${fa(finite(historical?.coverage.accepted), 0)} نمونه`} wide note="این نمودار از snapshot نقطه‌درزمان Worker می‌آید؛ پوشش ناقص با PARTIAL مشخص است و تاریخ دیده‌نشده برآورد نمی‌شود.">
        {historicalCdf.length ? <><Legend series={[
          { key: 'oneR', label: '1R', color: '#35d39a' },
          { key: 'onePointFiveR', label: '1.5R', color: '#55b7ff' },
          { key: 'twoR', label: '2R', color: '#a77bff' }
        ]} /><LineChart points={historicalCdf} series={[
          { key: 'oneR', label: '1R', color: '#35d39a' },
          { key: 'onePointFiveR', label: '1.5R', color: '#55b7ff' },
          { key: 'twoR', label: '2R', color: '#a77bff' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="Historical point-in-time fast-profit cumulative arrival rates" /></> : <Watermark reason={historical?.reason ?? 'HISTORICAL_CENSUS_UNAVAILABLE'} />}
      </Panel>
      <Panel eyebrow="HISTORICAL BARRIERS" title="هدف قبل از استاپ در هر سطح R" badge={`${fa(finite(historical?.overall.rows), 0)} مسیر`} note="Stop/no-target یک گروه صادقانه است؛ timeout به‌زور استاپ نامیده نمی‌شود.">
        {historicalRisk.length ? <><Legend series={[
          { key: 'target', label: 'Target before stop', color: '#35d39a' },
          { key: 'stopOrNoTarget', label: 'Stop or no target', color: '#ff6b7c' }
        ]} /><LineChart points={historicalRisk} series={[
          { key: 'target', label: 'Target before stop', color: '#35d39a' },
          { key: 'stopOrNoTarget', label: 'Stop or no target', color: '#ff6b7c' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="Historical target-before-stop evidence by R barrier" /></> : <Watermark reason="HISTORICAL_BARRIER_EVIDENCE_UNAVAILABLE" />}
      </Panel>
      <Panel eyebrow="HISTORICAL EXCURSIONS" title="توزیع واقعی MFE و MAE" badge={`mean MFE ${fa(finite(historical?.histograms.mfeR.mean), 2)}R`}>
        <Legend series={[
          { key: 'mfe', label: 'MFE', color: '#35d39a' },
          { key: 'mae', label: 'MAE', color: '#ff6b7c' }
        ]} />
        <HistogramBars points={historicalExcursion} series={[
          { key: 'mfe', label: 'MFE', color: '#35d39a' },
          { key: 'mae', label: 'MAE', color: '#ff6b7c' }
        ]} />
      </Panel>
      <Panel eyebrow="HISTORICAL VELOCITY" title="توزیع سرعت رسیدن به سود" badge={`mean ${fa(finite(historical?.histograms.fiveBarVelocityRPerBar.mean), 3)} R/bar`}>
        <Legend series={[
          { key: 'fiveBar', label: '5-bar MFE velocity', color: '#55b7ff' },
          { key: 'arrival', label: '1R arrival velocity', color: '#ffad4d' }
        ]} />
        <HistogramBars points={historicalVelocityCombined} series={[
          { key: 'fiveBar', label: '5-bar MFE velocity', color: '#55b7ff' },
          { key: 'arrival', label: '1R arrival velocity', color: '#ffad4d' }
        ]} />
      </Panel>
      <Panel eyebrow="HISTORICAL SESSIONS" title="نرخ فرصت سریع در سشن‌های بازار" badge={`${fa(historicalSessions.length, 0)} سشن`}>
        {historicalSessions.length ? <LineChart points={historicalSessions} series={[
          { key: 'positiveRate', label: 'Fast-profit rate', color: '#a77bff' },
          { key: 'targetBeforeStop2RRate', label: '2R before stop', color: '#35d39a' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="Historical fast-profit evidence by market session" /> : <Watermark reason="HISTORICAL_SESSION_EVIDENCE_UNAVAILABLE" />}
      </Panel>
      <Panel eyebrow="FAST 1R CDF" title="احتمال تجمعی رسیدن به 1R در کندل‌های ۱ تا ۵" badge={`${fa(finite(source?.samples), 0)} نمونه`} note="خط واقعی از برچسب v4 پنج‌کندلی؛ خط پیش‌بینی فقط وقتی metadata مدل آن را ثبت کرده باشد رسم می‌شود.">
        {cdf.length ? <><Legend series={[
          { key: 'actual', label: 'واقعی', color: '#35d39a' },
          { key: 'predicted', label: 'پیش‌بینی مدل', color: '#a77bff' }
        ]} /><LineChart points={cdf} series={[
          { key: 'actual', label: 'واقعی', color: '#35d39a' },
          { key: 'predicted', label: 'پیش‌بینی مدل', color: '#a77bff' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="CDF واقعی و پیش‌بینی‌شده زمان رسیدن به یک R" /></> : <Watermark reason={unavailableReason(telemetry, 'fastProfitCdf')} />}
      </Panel>
      <Panel eyebrow="COMPETING RISKS" title="وقوع تجمعی هدف در برابر استاپ" badge={`${fa(finite(telemetry?.availability?.cumulativeIncidence?.samples), 0)} نمونه`} note="هدف و استاپ از مسیر first-passage هزینه‌محور استخراج شده‌اند؛ timeout یا ambiguous به‌زور در یکی از دو کلاس قرار نمی‌گیرند.">
        {incidence.length ? <><Legend series={[
          { key: 'target', label: 'Target', color: '#35d39a' },
          { key: 'stop', label: 'Stop', color: '#ff6b7c' }
        ]} /><LineChart points={incidence} series={[
          { key: 'target', label: 'Target', color: '#35d39a' },
          { key: 'stop', label: 'Stop', color: '#ff6b7c' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="نرخ تجمعی target و stop در پنج کندل" /></> : <Watermark reason={unavailableReason(telemetry, 'cumulativeIncidence')} />}
      </Panel>
      <Panel eyebrow="TIME-TO-PROFIT" title="زمان پیش‌بینی‌شده در برابر زمان واقعی" badge={`${fa(predictedTime.length, 0)} جفت`} note="خط مورب یعنی پیش‌بینی دقیق؛ نبود auxiliary inference به‌صورت N/A نمایش داده می‌شود.">
        {predictedTime.length ? <ScatterChart points={predictedTime} xKey="predicted" yKey="realized" xLabel="کندل پیش‌بینی‌شده" yLabel="کندل واقعی" fixedDomain={[1, 5]} ariaLabel="زمان پیش‌بینی‌شده در مقابل زمان واقعی رسیدن به سود" color="#a77bff" /> : <Watermark reason={unavailableReason(telemetry, 'predictedVsRealizedTime')} />}
      </Panel>
      <Panel eyebrow="THRESHOLD ECONOMICS" title="Precision، Coverage و Lift آستانه‌ها" badge={`best lift ${fa(maxLift, 2)}×`} note="Lift نسبت به نرخ پایهٔ همان cohort بالغ محاسبه می‌شود؛ تغییر خودکار آستانه از روی این نمودار انجام نمی‌شود.">
        {thresholds.length ? <><Legend series={[
          { key: 'precision', label: 'Precision', color: '#35d39a' },
          { key: 'coverage', label: 'Coverage', color: '#55b7ff' }
        ]} /><LineChart points={thresholds} series={[
          { key: 'precision', label: 'Precision', color: '#35d39a' },
          { key: 'coverage', label: 'Coverage', color: '#55b7ff' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="Precision و coverage مدل در آستانه‌های مختلف" /></> : <Watermark reason={unavailableReason(telemetry, 'thresholdCurve')} />}
      </Panel>
      <Panel eyebrow="RELIABILITY" title="کالیبراسیون احتمال fast-profit" badge={`${fa(calibration.reduce((sum, point) => sum + (finite(point.values.samples) ?? 0), 0), 0)} نمونه`} note="فاصله از خط مورب یعنی احتمال گزارش‌شده با فراوانی واقعی هدف هم‌خوان نیست.">
        {calibration.length ? <ScatterChart points={calibration} xKey="predicted" yKey="observed" xLabel="احتمال پیش‌بینی‌شده" yLabel="نرخ واقعی" fixedDomain={[0, 1]} ariaLabel="نمودار reliability احتمال fast-profit" color="#ffad4d" /> : <Watermark reason={unavailableReason(telemetry, 'calibration')} />}
      </Panel>
      <Panel eyebrow="MODEL CONSENSUS" title="توافق Headها و عدم‌قطعیت" badge={`${fa(agreement.length, 0)} تصمیم`} note="Agreement از رأی واقعی Headها و uncertainty از entropy احتمال‌های همان تصمیم محاسبه می‌شود.">
        {agreement.length ? <><Legend series={[
          { key: 'agreement', label: 'Agreement', color: '#35d39a' },
          { key: 'uncertainty', label: 'Uncertainty', color: '#ffad4d' }
        ]} /><LineChart points={agreement} series={[
          { key: 'agreement', label: 'Agreement', color: '#35d39a' },
          { key: 'uncertainty', label: 'Uncertainty', color: '#ffad4d' }
        ]} fixedDomain={[0, 1]} percent ariaLabel="توافق و عدم قطعیت Headهای مدل یکپارچه" /></> : <Watermark reason="NO_RECORDED_EVIDENCE" />}
      </Panel>
      <Panel eyebrow="SESSION × MONTH" title="نقشهٔ حرارتی فرصت سریع" badge={`${fa(heatmapCells(telemetry).length, 0)} cohort`} wide note="هر سلول نرخ واقعی fast-profit و تعداد نمونهٔ همان ماه/سشن را نشان می‌دهد؛ خانهٔ بدون داده N/A است.">
        <Heatmap telemetry={telemetry} />
      </Panel>
      <Panel eyebrow="EXCURSION & VELOCITY" title="MFE، MAE و سرعت رسیدن به سود" badge={`${fa(excursionPoints(telemetry).length, 0)} مسیر`} wide note="هر نقطه یک مسیر بالغ پنج‌کندلی است؛ MFE/MAE و سرعت R بر کندل از همان مسیر واقعی آمده‌اند.">
        <ExcursionScatter telemetry={telemetry} />
      </Panel>
      <Panel eyebrow="SEED ROBUSTNESS" title="پایداری شبکه بین Seedها" badge={`${fa(stabilityPoints(telemetry, 'seed').length, 0)} ارزیابی`}>
        <Stability telemetry={telemetry} axis="seed" />
      </Panel>
      <Panel eyebrow="FOLD ROBUSTNESS" title="پایداری شبکه بین Foldها" badge={`${fa(stabilityPoints(telemetry, 'fold').length, 0)} ارزیابی`}>
        <Stability telemetry={telemetry} axis="fold" />
      </Panel>
    </div>
  </section>;
}
