import * as React from 'react';

type AnyRecord = Record<string, any>;

const record = (value: unknown): AnyRecord =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as AnyRecord
    : {};
const list = (value: unknown): AnyRecord[] =>
  Array.isArray(value)
    ? value.filter((item): item is AnyRecord => item !== null && typeof item === 'object' && !Array.isArray(item))
    : [];
const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const num = (value: unknown, digits = 3): string => {
  const parsed = finite(value);
  return parsed === null
    ? 'N/A'
    : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(parsed);
};
const pct = (value: unknown, digits = 1): string => {
  const parsed = finite(value);
  return parsed === null ? 'N/A' : `${num(parsed * 100, digits)}٪`;
};

const statusLabels: Record<string, string> = {
  evaluated: 'ارزیابی زمانی انجام شد',
  insufficient_prequential_evidence: 'شواهد زمانی ناکافی',
  reviewable: 'قابل بررسی',
  weak: 'ضعیف',
  unstable: 'ناپایدار',
  undefined_association: 'ارتباط تعریف‌نشده',
  constant: 'ثابت',
  unstable_or_no_later_gain: 'ناپایدار یا بدون بهبود بعدی',
  insufficient_evidence: 'شواهد ناکافی',
  associated_with_better_later_outcomes: 'همراه با نتیجهٔ بهتر در معاملات بعدی',
  associated_with_worse_later_outcomes: 'همراه با نتیجهٔ ضعیف‌تر در معاملات بعدی',
  inconclusive: 'نامشخص',
  associated_with_improvement: 'همراه با بهبود',
  associated_with_deterioration: 'همراه با افت',
  inconclusive_or_mixed: 'مختلط یا نامشخص'
};

const statusLabel = (value: unknown): string =>
  statusLabels[String(value ?? '')] ?? (typeof value === 'string' && value ? value : 'N/A');

function StatusPill({ status }: { status: unknown }): React.ReactElement {
  const value = String(status ?? 'unknown');
  const tone = value === 'evaluated'
    || value === 'reviewable'
    || value === 'associated_with_better_later_outcomes'
    || value === 'associated_with_improvement'
    ? 'good'
    : value.includes('insufficient') || value === 'weak' || value.includes('inconclusive')
      ? 'warn'
      : 'bad';
  return <span className={`pill ${tone}`}>{statusLabel(status)}</span>;
}

function evidenceTotal(value: unknown): number | null {
  const values = Object.values(record(value))
    .map(finite)
    .filter((item): item is number => item !== null);
  return values.length ? values.reduce((sum, item) => sum + item, 0) : null;
}

function EvidenceCoverage({ source }: { source: AnyRecord }): React.ReactElement {
  const coverage = record(source.coverage);
  const excludedRecords = record(coverage.excludedRecords);
  const split = record(source.timeSplit);
  const contract = record(source.selectedContract);
  const excluded = evidenceTotal(coverage.excludedRecords);
  const items = [
    ['بردار معتبر قرارداد', coverage.validExpectedContractRecords],
    ['ویژگی در هر بردار', contract.featureCount],
    ['نمونهٔ کشف اولیه', split.discoverySamples],
    ['نمونهٔ ارزیابی بعدی', split.laterEvaluationSamples],
    ['روز مستقل کشف', split.discoveryIndependentDays],
    ['روز مستقل بعدی', split.laterIndependentDays],
    ['هم‌پوشانی کنارگذاشته‌شده', split.embargoedOverlappingTrades],
    ['رکورد کنارگذاشته‌شده', excluded]
  ] as const;
  const causalTimestampInvalid = finite(excludedRecords.causal_timestamps_invalid);
  return <><div className="raw-feature-coverage">
    {items.map(([label, value]) => <article key={label}>
      <small>{label}</small>
      <b>{num(value, 0)}</b>
    </article>)}
  </div>{causalTimestampInvalid !== null && causalTimestampInvalid > 0 ? <p className="trade-learning-empty">
    هشدار پوشش: {num(causalTimestampInvalid, 0)} معامله به‌دلیل timestamp علّی نامعتبر از نمودار حذف شده است؛ این رکوردها صفر یا دادهٔ ساختگی نشده‌اند و تا اصلاح lineage در نتیجهٔ یادگیری دخالت ندارند.
  </p> : null}</>;
}

type AssociationRow = {
  key: string;
  label: string;
  earlier: number | null;
  later: number | null;
  reliability: number | null;
  stable: boolean | null;
  status: unknown;
  detail: string;
};

function AssociationChart({
  rows,
  ariaLabel
}: {
  rows: AssociationRow[];
  ariaLabel: string;
}): React.ReactElement {
  const visible = rows.filter((row) => row.earlier !== null || row.later !== null).slice(0, 12);
  if (!visible.length) {
    return <p className="trade-learning-empty">هنوز ارتباط زمانی قابل رسم ثبت نشده است؛ مقدار گمشده با صفر جایگزین نمی‌شود.</p>;
  }
  const values = visible.flatMap((row) => [row.earlier, row.later]
    .filter((value): value is number => value !== null));
  const scale = Math.max(.02, ...values.map((value) => Math.abs(value)));
  const width = 980;
  const labelEnd = 285;
  const center = 615;
  const half = 275;
  const rowHeight = 42;
  const top = 31;
  const height = top + visible.length * rowHeight + 27;
  const x = (value: number): number => center + (value / scale) * half;
  return <div className="raw-association-wrap">
    <div className="raw-association-legend">
      <span className="is-earlier"><i />بازهٔ کشف اولیه</span>
      <span className="is-later"><i />معاملات بعدیِ دست‌نخورده</span>
    </div>
    <svg className="raw-association-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={ariaLabel}>
      <line x1={center - half} x2={center + half} y1={top - 10} y2={top - 10} className="raw-association-axis" />
      <line x1={center} x2={center} y1={top - 15} y2={height - 22} className="raw-association-zero" />
      <text x={center - half} y="12" textAnchor="middle" className="raw-association-tick">-{num(scale)}</text>
      <text x={center} y="12" textAnchor="middle" className="raw-association-tick">0</text>
      <text x={center + half} y="12" textAnchor="middle" className="raw-association-tick">+{num(scale)}</text>
      {visible.map((row, index) => {
        const y = top + index * rowHeight + 13;
        return <g key={row.key}>
          <title>{`${row.label} | earlier ${num(row.earlier)} | later ${num(row.later)} | reliability ${pct(row.reliability)} | ${statusLabel(row.status)}`}</title>
          <text x={labelEnd} y={y + 2} textAnchor="end" className="raw-association-label">{row.label.slice(0, 42)}</text>
          <text x={labelEnd} y={y + 14} textAnchor="end" className="raw-association-detail">{row.detail}</text>
          <line x1={center - half} x2={center + half} y1={y} y2={y} className="raw-association-rowline" />
          {row.earlier !== null && row.later !== null
            ? <line x1={x(row.earlier)} x2={x(row.later)} y1={y} y2={y} className={row.stable === true ? 'raw-association-link stable' : 'raw-association-link'} />
            : null}
          {row.earlier !== null ? <circle cx={x(row.earlier)} cy={y} r="5" className="raw-association-earlier" /> : null}
          {row.later !== null ? <circle cx={x(row.later)} cy={y} r="5" className="raw-association-later" /> : null}
          <text x="955" y={y + 3} textAnchor="end" className="raw-association-reliability">
            اعتماد {pct(row.reliability)}
          </text>
        </g>;
      })}
      <text x={center - 8} y={height - 7} textAnchor="end" className="raw-association-tick">ارتباط منفی</text>
      <text x={center + 8} y={height - 7} className="raw-association-tick">ارتباط مثبت</text>
    </svg>
  </div>;
}

function FeatureAssociations({ source }: { source: AnyRecord }): React.ReactElement {
  const features = list(record(source.individualFeatures).topFeatures);
  const rows: AssociationRow[] = features.map((feature, index) => ({
    key: `${String(feature.feature ?? 'feature')}-${String(feature.featureIndex ?? index)}`,
    label: `#${num(feature.featureIndex, 0)} ${String(feature.feature ?? 'N/A')}`,
    earlier: finite(feature.discoveryAssociation),
    later: finite(feature.laterAssociation),
    reliability: finite(feature.reliability),
    stable: typeof feature.signStable === 'boolean' ? feature.signStable : null,
    status: feature.status,
    detail: `${statusLabel(feature.status)} · امتیاز پایدار ${num(feature.shrunkenStableAssociation)}`
  }));
  return <AssociationChart rows={rows} ariaLabel="مقایسهٔ ارتباط هر ویژگی در بازهٔ کشف اولیه و معاملات بعدی" />;
}

function PairAssociations({ source }: { source: AnyRecord }): React.ReactElement {
  const interactions = list(record(source.pairInteractions).topInteractions);
  const rows: AssociationRow[] = interactions.map((item, index) => ({
    key: `${String(item.featureA ?? 'A')}-${String(item.featureB ?? 'B')}-${index}`,
    label: `${String(item.featureA ?? 'N/A')} × ${String(item.featureB ?? 'N/A')}`,
    earlier: finite(item.discoveryResidualAssociation),
    later: finite(item.laterResidualAssociation),
    reliability: finite(item.reliability),
    stable: typeof item.signStable === 'boolean' ? item.signStable : null,
    status: item.status,
    detail: `بهبود MSE بعدی ${pct(item.laterRelativeMseImprovement)} · امتیاز shrink ${num(item.shrunkenInteractionScore)}`
  }));
  return <AssociationChart rows={rows} ariaLabel="مقایسهٔ ارتباط باقیماندهٔ جفت ویژگی‌ها در گذشته و معاملات بعدی" />;
}

function BasketBuckets({ basket }: { basket: AnyRecord }): React.ReactElement {
  const buckets = record(basket.scoreBuckets);
  const entries = [
    { key: 'low', label: 'امتیاز پایین', value: record(buckets.low) },
    { key: 'middle', label: 'امتیاز میانی', value: record(buckets.middle) },
    { key: 'high', label: 'امتیاز بالا', value: record(buckets.high) }
  ];
  const available = entries.filter((item) => finite(item.value.meanRobustR) !== null);
  const scale = available.length
    ? Math.max(.05, ...available.map((item) => Math.abs(finite(item.value.meanRobustR) as number)))
    : null;
  return <div className="raw-basket-buckets">
    {entries.map((item) => {
      const meanR = finite(item.value.meanRobustR);
      const width = meanR !== null && scale !== null ? Math.min(50, Math.abs(meanR) / scale * 50) : null;
      return <article key={item.key}>
        <header><strong>{item.label}</strong><b className={meanR === null ? 'is-na' : meanR >= 0 ? 'is-positive' : 'is-negative'}>{num(meanR)}{meanR === null ? '' : 'R'}</b></header>
        <div className="raw-bucket-track" role="img" aria-label={`${item.label}: میانگین ${num(meanR)}R`}>
          {width !== null ? <i
            className={meanR !== null && meanR >= 0 ? 'is-positive' : 'is-negative'}
            style={meanR !== null && meanR >= 0
              ? { width: `${width}%`, left: '50%' }
              : { width: `${width}%`, right: '50%' }}
          /> : null}
        </div>
        <p>
          <span>نمونه {num(item.value.samples, 0)}</span>
          <span>میانهٔ خام {num(item.value.medianRawR)}R</span>
          <span>برد {pct(item.value.winRate)}</span>
        </p>
      </article>;
    })}
  </div>;
}

function PrequentialBasket({ source }: { source: AnyRecord }): React.ReactElement {
  const basket = record(source.prequentialFeatureBasket);
  const selected = list(basket.selectedFeatures);
  return <div className="raw-basket-panel">
    <div className="raw-basket-summary">
      <StatusPill status={basket.status} />
      <dl>
        <div><dt>نمونهٔ بعدی</dt><dd>{num(basket.laterSamples, 0)}</dd></div>
        <div><dt>روز مستقل بعدی</dt><dd>{num(basket.laterIndependentDays, 0)}</dd></div>
        <div><dt>ارتباط امتیاز با R</dt><dd>{num(basket.scoreOutcomeAssociation)}</dd></div>
        <div><dt>فاصلهٔ سبد بالا−پایین</dt><dd>{num(basket.highMinusLowMeanRobustR)}R</dd></div>
      </dl>
      <div className="raw-selected-features">
        {selected.length
          ? selected.slice(0, 12).map((item, index) => <span key={`${String(item.feature)}-${index}`} title={String(item.feature ?? 'N/A')}>
            <b className="ltr">{String(item.feature ?? 'N/A')}</b>
            <small>{num(item.discoveryWeight)}</small>
          </span>)
          : <em>ویژگی منتخب قابل اتکا هنوز وجود ندارد.</em>}
      </div>
      <p className="raw-feature-warning">
        این سبد فقط یک بازپخش پژوهشی روی معاملات بعدی است؛ روی همان معاملات اجرا نشده و اختیار معامله یا تغییر خودکار وزن ندارد.
      </p>
    </div>
    <BasketBuckets basket={basket} />
  </div>;
}

function CalibrationEvidence({ source }: { source: AnyRecord }): React.ReactElement {
  const calibration = record(source.priorCalibrationEvaluation);
  const items = [
    ['نمونهٔ کالیبراسیون اعمال‌شده', num(calibration.laterAppliedSamples, 0)],
    ['روز مستقل', num(calibration.laterIndependentDays, 0)],
    ['بهبود Brier', num(calibration.brierImprovement, 5)],
    ['بهبود Log loss', num(calibration.logLossImprovement, 5)],
    ['هم‌راستایی تغییر با نتیجه', num(calibration.meanShiftOutcomeAlignment, 5)],
    ['تغییر جهت احتمالی', num(calibration.directionChangedCount, 0)]
  ];
  return <div className="raw-calibration-panel">
    <div>
      <StatusPill status={calibration.status} />
      <p>اثر کالیبراسیونِ ثبت‌شده در لحظهٔ تصمیم، فقط روی معاملات بعدی سنجیده شده است.</p>
    </div>
    <dl>
      {items.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
  </div>;
}

export function RawFeatureLearningCharts({ learning }: { learning: unknown }): React.ReactElement {
  const source = record(learning);
  const individual = record(source.individualFeatures);
  const pairs = record(source.pairInteractions);
  const hasPayload = Object.keys(source).length > 0;
  const featureCount = finite(source.expectedFeatureCount)
    ?? finite(record(source.selectedContract).featureCount);
  const featureAuditLabel = featureCount === null
    ? 'FEATURE PREQUENTIAL AUDIT'
    : `${Math.trunc(featureCount)}-FEATURE PREQUENTIAL AUDIT`;
  return <section className="raw-feature-learning" aria-label="گزارش یادگیری واقعی ویژگی‌های خام">
    <header className="raw-feature-head">
      <div>
        <p className="eyebrow">{featureAuditLabel}</p>
        <h3>ویژگی‌هایی که در گذشته مهم بودند، در معاملات بعدی چه کردند؟</h3>
        <p>
          نقطهٔ آبی ارتباط در بازهٔ کشف اولیه و نقطهٔ زرد ارتباط در معاملات بعدی است. این اعداد فقط
          <strong> ارتباط آماری </strong>
          هستند؛ نه رابطهٔ علت‌ومعلولی، نه SHAP و نه تضمین سود.
        </p>
      </div>
      <StatusPill status={hasPayload ? source.status : null} />
    </header>

    {hasPayload ? <>
      <EvidenceCoverage source={source} />
      <div className="raw-feature-meta">
        <span>ویژگی بررسی‌شده: <b>{num(individual.featureCountEvaluated, 0)}</b></span>
        <span>قابل بررسی: <b>{num(individual.reviewableCount, 0)}</b></span>
        <span>ناپایدار: <b>{num(individual.unstableCount, 0)}</b></span>
        <span>ارتباط تعریف‌نشده: <b>{num(individual.undefinedAssociationCount, 0)}</b></span>
        <span>جفت تست‌شده: <b>{num(pairs.testedPairCount, 0)}</b></span>
        <span>جفت قابل بررسی: <b>{num(pairs.reviewablePairCount, 0)}</b></span>
      </div>
      <div className="raw-feature-grid">
        <article>
          <div className="trade-subhead">
            <h3>پایداری تک‌ویژگی‌ها: قبل در برابر بعد</h3>
            <span>همان بردار واقعیِ ثبت‌شده در لحظهٔ تصمیم؛ بدون صفرسازی دادهٔ گمشده</span>
          </div>
          <FeatureAssociations source={source} />
        </article>
        <article>
          <div className="trade-subhead">
            <h3>تعامل جفت ویژگی‌ها: شواهد باقی‌مانده</h3>
            <span>Residual association و بهبود MSE؛ اکتشافی، غیرعلّی و غیر-SHAP</span>
          </div>
          <PairAssociations source={source} />
        </article>
      </div>
      <div className="raw-feature-bottom-grid">
        <article>
          <div className="trade-subhead">
            <h3>اثر سبد کشف‌شده روی معاملات بعدی</h3>
            <span>وزن‌ها فقط از بازهٔ قبلی آمده‌اند؛ نتیجه از بازهٔ بعدی</span>
          </div>
          <PrequentialBasket source={source} />
        </article>
        <article>
          <div className="trade-subhead">
            <h3>ارزیابی کالیبراسیون قبلی</h3>
            <span>Brier و Log loss کمتر بهتر است؛ این گزارش علیت را اثبات نمی‌کند</span>
          </div>
          <CalibrationEvidence source={source} />
        </article>
      </div>
      <footer className="raw-feature-caveat">
        <span>برش زمانی: کشف اولیه ← embargo هم‌پوشانی ← معاملات بعدی</span>
        <span>دادهٔ مفقود: حذف از ارزیابی و نمایش N/A؛ هرگز تبدیل به صفر نمی‌شود</span>
        <span>اختیار اجرای سفارش: ندارد</span>
      </footer>
    </> : <p className="trade-learning-empty">
      گزارش rawFeatureLearning از API دریافت نشده است؛ تا زمان وجود دادهٔ واقعی هیچ نموداری ساخته نمی‌شود.
    </p>}
  </section>;
}
