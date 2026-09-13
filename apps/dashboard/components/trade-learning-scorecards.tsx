import * as React from 'react';
import { buildExitLearningChartData, type ExitReadinessMetric } from '../lib/chart-data';
import { RawFeatureLearningCharts } from './raw-feature-learning-charts';
import { TradeOutcomeCharts } from './trade-outcome-charts';

type AnyRecord = Record<string, any>;

const record = (value: unknown): AnyRecord =>
  value && typeof value === 'object' ? value as AnyRecord : {};
const list = (value: unknown): AnyRecord[] =>
  Array.isArray(value) ? value.filter((item) => item && typeof item === 'object') : [];
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const num = (value: unknown, digits = 2): string => {
  const parsed = finite(value);
  return parsed === null
    ? '—'
    : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(parsed);
};
const pct = (value: unknown): string => {
  const parsed = finite(value);
  return parsed === null ? '—' : `${num(parsed * 100)}٪`;
};

const factorLabels: Record<string, string> = {
  trendSupport: 'هم‌جهتی روند',
  momentumSupport: 'هم‌جهتی مومنتوم',
  newsSupport: 'هم‌جهتی خبر',
  horizonAgreement: 'توافق افق‌ها',
  volatilityLevel: 'نوسان',
  liquidityCostR: 'هزینه نقدشوندگی',
  calendarRisk: 'ریسک تقویم',
  confidence: 'اطمینان مدل',
  edgeR: 'لبه موردانتظار',
  directionalMass: 'جرم جهت‌دار',
  conditionalConfidence: 'اطمینان شرطی',
  momentumAccelerationSupport: 'شتاب مومنتوم',
  volumeConfirmation: 'تأیید حجم',
  volumeDivergenceRisk: 'ریسک واگرایی حجم',
  m1VolumeIntensity: 'شدت حجم M1',
  m5VolumeIntensity: 'شدت حجم M5',
  m15VolumeIntensity: 'شدت حجم M15',
  h1VolumeIntensity: 'شدت حجم H1',
  h4VolumeIntensity: 'شدت حجم H4',
  d1VolumeIntensity: 'شدت حجم D1',
  rangeImpulseSupport: 'حرکت ضربه‌ای',
  crossMarketConfirmation: 'تأیید بین‌بازاری',
  crossMarketCoverage: 'پوشش بین‌بازاری',
  crossMarketDispersion: 'پراکندگی بین‌بازاری',
  spreadStress: 'فشار اسپرد',
  numericEventSupport: 'عدد اقتصادی',
  triggerWeight: 'وزن تریگر',
  setupWeight: 'وزن ستاپ',
  regimeWeight: 'وزن رژیم بازار',
  regimeTransitionRisk: 'ریسک تغییر رژیم',
  regimeDirectionalShift: 'تغییر جهت رژیم',
  regimeVolatilityShift: 'تغییر نوسان رژیم',
  regimeLiquidityShift: 'تغییر نقدشوندگی رژیم',
  liquiditySweepSupport: 'Sweep هم‌جهت',
  liquiditySweepRisk: 'ریسک Sweep خلاف‌جهت',
  liquidityPoolSupport: 'خوشه نقدینگی',
  displacementSupport: 'جابجایی سریع',
  imbalanceSupport: 'عدم‌تعادل سه‌کندلی',
  fastMovePrecursorSupport: 'پیش‌نشانگر حرکت سریع',
  entryTimingQuality: 'کیفیت زمان ورود',
  marketStructureQuality: 'کیفیت ساختار بازار',
  evidenceReliability: 'قابلیت اعتماد شواهد',
  evidenceConflictRisk: 'تعارض شواهد',
  marketTrapRiskProxy: 'پراکسی ریسک تله بازار'
};

function statusLabel(value: unknown): string {
  return value === 'reviewable'
    ? 'قابل بررسی'
    : value === 'preliminary'
      ? 'اولیه'
      : 'نمونه ناکافی';
}

function FactorBars({ factors }: { factors: AnyRecord[] }): React.ReactElement {
  const visible = factors
    .filter((factor) => finite(factor.score) !== null)
    .slice(0, 7);
  if (!visible.length) {
    return <p className="trade-learning-empty">هنوز امتیاز واقعی برای رسم نمودار وجود ندارد.</p>;
  }
  const max = Math.max(...visible.map((factor) => Math.abs(finite(factor.score) ?? 0)), .000001);
  const rowHeight = 34;
  const width = 760;
  const plotStart = 210;
  const center = 475;
  const half = 250;
  return (
    <svg
      className="trade-factor-chart"
      role="img"
      aria-label="نمودار امتیاز عوامل معاملات"
      viewBox={`0 0 ${width} ${visible.length * rowHeight + 26}`}
    >
      <line x1={center} x2={center} y1="8" y2={visible.length * rowHeight + 5} className="trade-chart-zero" />
      {visible.map((factor, index) => {
        const score = finite(factor.score) ?? 0;
        const barWidth = Math.abs(score) / max * half;
        const x = score >= 0 ? center : center - barWidth;
        const y = index * rowHeight + 13;
        return (
          <g key={`${factor.factor}-${index}`}>
            <text x={plotStart - 10} y={y + 10} textAnchor="end" className="trade-chart-label">
              {factorLabels[String(factor.factor)] ?? String(factor.factor ?? '—')}
            </text>
            <rect
              x={x}
              y={y}
              width={Math.max(1, barWidth)}
              height="15"
              rx="4"
              className={score >= 0 ? 'trade-chart-positive' : 'trade-chart-negative'}
            />
            <text
              x={score >= 0 ? x + barWidth + 8 : x - 8}
              y={y + 11}
              textAnchor={score >= 0 ? 'start' : 'end'}
              className="trade-chart-value"
            >
              {num(score, 4)} · n={num(factor.samples, 0)}
            </text>
          </g>
        );
      })}
      <text x={center - 8} y={visible.length * rowHeight + 20} textAnchor="end" className="trade-chart-axis">اثر منفی</text>
      <text x={center + 8} y={visible.length * rowHeight + 20} className="trade-chart-axis">اثر مثبت</text>
    </svg>
  );
}

const readinessLabels: Record<ExitReadinessMetric['key'], string> = {
  observations: 'مشاهدهٔ واجدشرایط',
  positions: 'پوزیشن واجدشرایط مستقل',
  availability: 'گروه زمانی مستقل',
  exit_now: 'برچسب خروج بحرانی',
  defer: 'برچسب ادامه‌دادن'
};

function ExitLabelDistribution({ learning }: { learning: unknown }): React.ReactElement {
  const view = buildExitLearningChartData(learning);
  const entries = [
    { key: 'exit-now', label: 'خروج بحرانی', value: view.labels.exitNow, className: 'label-exit-now' },
    { key: 'hold', label: 'ادامه‌دادن', value: view.labels.hold, className: 'label-hold' },
    { key: 'indifferent', label: 'تفاوت ناچیز', value: view.labels.indifferent, className: 'label-indifferent' }
  ];
  const total = entries.reduce((sum, item) => sum + (item.value ?? 0), 0);
  if (!total) return <p className="trade-learning-empty">هنوز برچسب علّی بالغ برای رسم توزیع Exit وجود ندارد.</p>;
  return <div className="exit-label-chart">
    <div className="exit-label-stack" role="img" aria-label={`توزیع ${total} برچسب بالغ سیاست خروج`}>
      {entries.map((item) => item.value === null || item.value <= 0 ? null : <span
        className={item.className}
        key={item.key}
        style={{ width: `${item.value / total * 100}%` }}
        title={`${item.label}: ${item.value}`}
      />)}
    </div>
    <div className="exit-label-legend">
      {entries.map((item) => <span className={item.className} key={item.key}>
        <i /><small>{item.label}</small><b>{num(item.value, 0)}</b>
      </span>)}
    </div>
  </div>;
}

function ExitReadiness({ learning }: { learning: unknown }): React.ReactElement {
  const view = buildExitLearningChartData(learning);
  return <div className="exit-readiness-chart">
    {view.readiness.map((metric) => <div key={metric.key}>
      <span><strong>{readinessLabels[metric.key]}</strong><small>{num(metric.current, 0)} / {num(metric.required, 0)}</small></span>
      <div className="exit-readiness-track" role="progressbar" aria-label={readinessLabels[metric.key]} aria-valuemin={0} aria-valuemax={100} aria-valuenow={metric.progress === null ? undefined : Math.round(metric.progress * 100)}>
        {metric.progress !== null ? <i className={metric.progress >= 1 ? 'is-complete' : ''} style={{ width: `${metric.progress * 100}%` }} /> : null}
      </div>
      <em>{metric.progress === null ? 'داده ناموجود' : `${num(metric.progress * 100, 0)}٪`}</em>
    </div>)}
    <p className={view.trainingReady === true ? 'exit-ready' : 'exit-collecting'}>
      {view.trainingReady === true
        ? 'هر چهار شرط حجم داده عبور کرده‌اند؛ این فقط اجازهٔ شروع آزمون OOS است، نه مجوز اجرای مدل.'
        : 'هر چهار نوار باید کامل شوند؛ Epoch بیشتر جای تعداد پوزیشن مستقل را نمی‌گیرد.'}
    </p>
    <small className="exit-contract ltr" title={view.labelContractVersion ?? undefined}>
      label: {view.labelContractVersion ?? 'unavailable'} · legacy excluded: {num(view.legacyExcluded, 0)}
    </small>
  </div>;
}

export function TradeLearningScorecards({ learning }: { learning: unknown }): React.ReactElement {
  const data = record(learning);
  const scorecards = record(data.learningScorecards);
  const tradeCounts = record(data.tradeCounts);
  const windows = record(scorecards.windows);
  const exit = record(data.exitLearning);
  const protection = record(data.profitProtection);
  const windowEntries = [
    ['daily', '۲۴ ساعت'],
    ['weekly', '۷ روز'],
    ['monthly', '۳۰ روز']
  ] as const;
  const monthlyFactors = list(record(windows.monthly).factors);
  const hasNewLedger = Number(scorecards.eligibleTrades ?? 0) > 0;
  return (
    <section className="card trade-learning-panel" id="trade-learning">
      <div className="trade-learning-head">
        <div>
          <p className="eyebrow">PREQUENTIAL TRADE LEARNING</p>
          <h2>امتیاز عوامل ورود و یادگیری خروج</h2>
          <p className="muted">
            هر معامله با snapshot همان لحظه ورود سنجیده می‌شود؛ این امتیازها رابطه آماری خارج‌از‌نمونه‌اند و ادعای اثر علّی یا سود تضمینی ندارند.
          </p>
        </div>
        <span className={`pill ${hasNewLedger ? 'good' : 'warn'}`}>
          {hasNewLedger ? `${num(scorecards.eligibleTrades, 0)} معامله قابل ارزیابی` : 'در حال جمع‌آوری ledger جدید'}
        </span>
      </div>

      <div className="trade-window-grid">
        {windowEntries.map(([key, label]) => {
          const window = record(windows[key]);
          return (
            <article key={key}>
              <small>{label}</small>
              <strong>{num(window.meanR)}R</strong>
              <span>برد {pct(window.winRate)} · نمونه {num(window.eligibleTrades, 0)}</span>
              <em className={`learning-status learning-${String(window.status ?? 'insufficient')}`}>
                {statusLabel(window.status)}
              </em>
            </article>
          );
        })}
      </div>

      <div className="trade-learning-layout">
        <div>
          <div className="trade-subhead">
            <h3>رتبه عوامل در ۳۰ روز</h3>
            <span>score با ضریب اطمینان نمونه کوچک shrink شده است</span>
          </div>
          <FactorBars factors={monthlyFactors} />
        </div>
        <aside className="exit-learning-card">
          <div className="trade-subhead">
            <h3>محافظت سود</h3>
             <span>{protection.enabled === true ? 'محافظ قطعی Demo + ML Shadow' : 'محافظ خاموش · ML Shadow'}</span>
          </div>
          <dl>
            <div><dt>مشاهده بالغ</dt><dd>{num(exit.maturedObservations, 0)}</dd></div>
            <div><dt>در انتظار نتیجه</dt><dd>{num(exit.pendingObservations, 0)}</dd></div>
            <div><dt>پوزیشن مستقل</dt><dd>{num(exit.distinctMaturedPositions, 0)}</dd></div>
            <div><dt>پیشنهاد خروج</dt><dd>{num(exit.shadowRecommendations, 0)}</dd></div>
            <div><dt>دقت خروج بهتر</dt><dd>{pct(exit.recommendationPrecision)}</dd></div>
            <div><dt>مزیت میانگین</dt><dd>{num(exit.meanExitAdvantageR)}R</dd></div>
            <div><dt>شروع تریل</dt><dd>{num(protection.activationR)}R</dd></div>
            <div><dt>تریل کامل</dt><dd>{num(protection.fullActivationR)}R</dd></div>
          </dl>
          <p className={exit.trainingReady === true ? 'exit-ready' : 'exit-collecting'}>
            {exit.trainingReady === true
              ? 'دیتاست اولیه آماده است؛ مدل فقط پس از purged walk-forward و شکست baseline هزینه‌محور بررسی می‌شود.'
               : 'مدل ML هنوز در حال جمع‌آوری MFE/MAE، افت سود از قله و ضعف چندکندلی مومنتوم است؛ محافظ قطعی Demo مستقل از آن کار می‌کند.'}
          </p>
        </aside>
      </div>
      <div className="exit-learning-visuals">
        <article>
          <div className="trade-subhead">
            <h3>توزیع برچسب مسیر خروج</h3>
            <span>first-passage؛ سه کلاس جدا</span>
          </div>
          <ExitLabelDistribution learning={learning} />
        </article>
        <article>
          <div className="trade-subhead">
            <h3>آمادگی دیتاست آموزش تریل/خروج</h3>
            <span>پیشرفت واقعی تا حداقل‌های مستقل</span>
          </div>
          <ExitReadiness learning={learning} />
        </article>
      </div>
      <TradeOutcomeCharts scorecards={scorecards} />
      <RawFeatureLearningCharts learning={data.rawFeatureLearning} />
      <footer className="trade-learning-foot">
        <span>منبع معامله: Demo {num(tradeCounts.demo, 0)} · Paper {num(tradeCounts.paper, 0)}</span>
        <span>بدون snapshot قدیمی: {num(scorecards.excludedWithoutSnapshot, 0)}</span>
        <span>تغییر آستانه‌ها: خاموش · کالیبراسیون احتمال: حداکثر ۴٪ پس از ۱۰۰ معامله و ۵ روز مستقل</span>
        <span>فعال‌سازی خروج: نیازمند تست OOS مستقل</span>
      </footer>
    </section>
  );
}
