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
const count = (value: unknown): number | null => {
  const parsed = finite(value);
  return parsed !== null && parsed >= 0 ? parsed : null;
};
const num = (value: unknown, digits = 2): string => {
  const parsed = finite(value);
  return parsed === null
    ? 'N/A'
    : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(parsed);
};
const duration = (value: unknown): string => {
  const seconds = finite(value);
  if (seconds === null) return 'N/A';
  if (seconds < 60) return `${num(seconds, 0)} ثانیه`;
  if (seconds < 3_600) return `${num(seconds / 60, 1)} دقیقه`;
  return `${num(seconds / 3_600, 1)} ساعت`;
};

const outcomeLabels: Record<string, string> = {
  direction_opportunity_confirmed: 'جهت فرصت درست',
  direction_failed: 'جهت ناموفق',
  direction_inconclusive: 'جهت نامشخص',
  entry_timing_efficient: 'ورود به‌موقع',
  entry_timing_adverse: 'ورود زود/بدزمان',
  entry_timing_mixed: 'زمان ورود نامشخص',
  entry_timing_unavailable: 'زمان ورود N/A',
  profit_capture_effective: 'خروج مؤثر',
  exit_giveback_failure: 'پس‌دادن سود',
  no_conclusive_exit_label: 'خروج نامشخص',
  fast: 'سریع',
  normal: 'معمولی',
  slow: 'کند',
  target_not_reached: 'به 0.5R نرسید',
  unavailable: 'N/A'
};

const factorLabels: Record<string, string> = {
  trendSupport: 'روند',
  momentumSupport: 'مومنتوم',
  momentumAccelerationSupport: 'شتاب مومنتوم',
  volumeConfirmation: 'تأیید حجم',
  volumeDivergenceRisk: 'واگرایی حجم',
  rangeImpulseSupport: 'حرکت ضربه‌ای',
  crossMarketConfirmation: 'تأیید بین‌بازاری',
  newsSupport: 'خبر',
  numericEventSupport: 'عدد اقتصادی',
  horizonAgreement: 'توافق افق‌ها',
  liquiditySweepSupport: 'Sweep هم‌جهت',
  liquiditySweepRisk: 'ریسک Sweep',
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

type Segment = {
  key: string;
  label: string;
  value: number | null;
  tone: 'positive' | 'negative' | 'neutral';
};

function OutcomeRow({ label, segments }: { label: string; segments: Segment[] }): React.ReactElement {
  const known = segments.filter((segment) => segment.value !== null);
  const total = known.reduce((sum, segment) => sum + (segment.value ?? 0), 0);
  return <div className="trade-attribution-row">
    <strong>{label}</strong>
    {total > 0 ? <>
      <div className="trade-attribution-stack" role="img" aria-label={`${label}: ${total} معامله`}>
        {known.map((segment) => segment.value === null || segment.value <= 0 ? null : <i
          className={`is-${segment.tone}`}
          key={segment.key}
          style={{ width: `${segment.value / total * 100}%` }}
          title={`${segment.label}: ${segment.value}`}
        />)}
      </div>
      <span>{known.map((segment) => `${segment.label} ${num(segment.value, 0)}`).join(' · ')}</span>
    </> : <em>دادهٔ کافی وجود ندارد</em>}
  </div>;
}

function OutcomeAttribution({ summary }: { summary: AnyRecord }): React.ReactElement {
  const direction = record(summary.directionOutcomes);
  const timing = record(summary.timingOutcomes);
  const exit = record(summary.exitOutcomes);
  const rows: Array<{ label: string; segments: Segment[] }> = [
    {
      label: 'درستی جهت',
      segments: [
        { key: 'direction-ok', label: 'درست', value: count(direction.direction_opportunity_confirmed), tone: 'positive' },
        { key: 'direction-bad', label: 'ناموفق', value: count(direction.direction_failed), tone: 'negative' },
        { key: 'direction-na', label: 'نامشخص', value: count(direction.direction_inconclusive), tone: 'neutral' }
      ]
    },
    {
      label: 'زمان ورود',
      segments: [
        { key: 'timing-ok', label: 'به‌موقع', value: count(timing.entry_timing_efficient), tone: 'positive' },
        { key: 'timing-bad', label: 'بدزمان', value: count(timing.entry_timing_adverse), tone: 'negative' },
        { key: 'timing-na', label: 'نامشخص', value: count(timing.entry_timing_mixed), tone: 'neutral' },
        { key: 'timing-missing', label: 'N/A', value: count(timing.entry_timing_unavailable), tone: 'neutral' }
      ]
    },
    {
      label: 'کیفیت خروج',
      segments: [
        { key: 'exit-ok', label: 'ثبت سود مؤثر', value: count(exit.profit_capture_effective), tone: 'positive' },
        { key: 'exit-bad', label: 'پس‌دادن سود', value: count(exit.exit_giveback_failure), tone: 'negative' },
        { key: 'exit-na', label: 'نامشخص', value: count(exit.no_conclusive_exit_label), tone: 'neutral' }
      ]
    }
  ];
  return <div className="trade-attribution-chart">
    {rows.map((row) => <OutcomeRow key={row.label} {...row} />)}
  </div>;
}

function TradePathChart({ reviews }: { reviews: AnyRecord[] }): React.ReactElement {
  const points = [...reviews].reverse().filter((review) =>
    finite(review.realizedR) !== null
    || finite(review.maxFavorableR) !== null
    || finite(review.maxAdverseR) !== null);
  if (!points.length) {
    return <p className="trade-learning-empty">هنوز MFE/MAE واقعی برای معاملهٔ بسته‌شده ثبت نشده است.</p>;
  }
  const values = points.flatMap((review) => [
    finite(review.realizedR),
    finite(review.maxFavorableR),
    finite(review.maxAdverseR)
  ].filter((value): value is number => value !== null));
  const scale = Math.max(1, ...values.map((value) => Math.abs(value)));
  const width = 760;
  const height = 250;
  const left = 62;
  const right = 26;
  const top = 22;
  const plotHeight = 176;
  const zeroY = top + plotHeight / 2;
  const y = (value: number): number => zeroY - (value / scale) * (plotHeight / 2);
  const x = (index: number): number => points.length === 1
    ? (left + width - right) / 2
    : left + index * ((width - left - right) / (points.length - 1));
  return <svg className="trade-path-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="دامنه واقعی MFE و MAE و نتیجه نهایی معاملات اخیر">
    <line x1={left} x2={width - right} y1={zeroY} y2={zeroY} className="trade-path-zero" />
    <text x={left - 8} y={y(scale) + 4} textAnchor="end" className="trade-path-axis">+{num(scale)}R</text>
    <text x={left - 8} y={zeroY + 4} textAnchor="end" className="trade-path-axis">0R</text>
    <text x={left - 8} y={y(-scale) + 4} textAnchor="end" className="trade-path-axis">-{num(scale)}R</text>
    {points.map((review, index) => {
      const realized = finite(review.realizedR);
      const mfe = finite(review.maxFavorableR);
      const mae = finite(review.maxAdverseR);
      const px = x(index);
      return <g key={String(review.tradeId ?? review.positionId ?? index)}>
        <title>{`${String(review.symbol ?? 'N/A')} | final ${num(realized)}R | MFE ${num(mfe)}R | MAE ${num(mae)}R | giveback ${num(review.givebackR)}R`}</title>
        {mfe !== null && mae !== null ? <line x1={px} x2={px} y1={y(mfe)} y2={y(mae)} className="trade-path-range" /> : null}
        {mfe !== null ? <circle cx={px} cy={y(mfe)} r="4" className="trade-path-mfe" /> : null}
        {mae !== null ? <circle cx={px} cy={y(mae)} r="4" className="trade-path-mae" /> : null}
        {realized !== null ? <circle cx={px} cy={y(realized)} r="5" className={realized >= 0 ? 'trade-path-result-positive' : 'trade-path-result-negative'} /> : null}
        <text x={px} y={height - 20} textAnchor="middle" className="trade-path-symbol">{String(review.symbol ?? '—').slice(0, 8)}</text>
      </g>;
    })}
  </svg>;
}

function TradeSpeedLedger({ reviews }: { reviews: AnyRecord[] }): React.ReactElement {
  const rows = reviews.slice(0, 8);
  if (!rows.length) return <p className="trade-learning-empty">هنوز معاملهٔ دارای snapshot برای گزارش سرعت وجود ندارد.</p>;
  const maxDuration = Math.max(1, ...rows.map((row) => finite(row.durationSeconds) ?? 0));
  return <div className="trade-speed-ledger">
    {rows.map((review, index) => {
      const elapsed = finite(review.durationSeconds);
      const toTarget = finite(review.timeTo05RSeconds);
      const realized = finite(review.realizedR);
      const elapsedWidth = elapsed === null ? null : Math.min(100, elapsed / maxDuration * 100);
      const targetPosition = elapsed !== null && elapsed > 0 && toTarget !== null
        ? Math.min(100, toTarget / elapsed * 100)
        : null;
      return <article key={String(review.tradeId ?? review.positionId ?? index)}>
        <header>
          <b className="ltr">{String(review.symbol ?? 'N/A')} · {String(review.direction ?? 'N/A').toUpperCase()}</b>
          <strong className={realized === null ? 'is-na' : realized >= 0 ? 'is-profit' : 'is-loss'}>{num(realized)}{realized === null ? '' : 'R'}</strong>
        </header>
        <div className="trade-speed-track" title={`مدت کل: ${duration(elapsed)} | رسیدن به 0.5R: ${duration(toTarget)}`}>
          {elapsedWidth !== null ? <i style={{ width: `${elapsedWidth}%` }} /> : null}
          {targetPosition !== null ? <span style={{ left: `${targetPosition}%` }} /> : null}
        </div>
        <p>
          <span>مدت {duration(elapsed)}</span>
          <span>0.5R: {duration(toTarget)}</span>
          <span>{outcomeLabels[String(review.speedClass)] ?? String(review.speedClass ?? 'N/A')}</span>
        </p>
        <small>{outcomeLabels[String(review.directionOutcome)] ?? 'جهت N/A'} · {outcomeLabels[String(review.timingOutcome)] ?? 'زمان N/A'} · {outcomeLabels[String(review.exitOutcome)] ?? 'خروج N/A'}</small>
      </article>;
    })}
  </div>;
}

function ReviewEvidence({ reviews }: { reviews: AnyRecord[] }): React.ReactElement {
  const rows = reviews.slice(0, 6);
  if (!rows.length) return <p className="trade-learning-empty">هنوز بازبینی قابل‌اتکایی ثبت نشده است.</p>;
  return <div className="trade-review-grid">
    {rows.map((review, index) => {
      const factors = list(review.topEntryFactors).slice(0, 4);
      const liquidity = record(review.liquidityContext);
      const evidence = record(review.evidence);
      const untrusted = record(review.untrustedEvidence);
      const missingInputs = Array.isArray(untrusted.missingInputs)
        ? untrusted.missingInputs.filter((item): item is string => typeof item === 'string')
        : [];
      return <article key={String(review.tradeId ?? review.positionId ?? index)}>
        <header>
          <b className="ltr">{String(review.symbol ?? 'N/A')} · {String(review.direction ?? 'N/A').toUpperCase()}</b>
          <strong>{num(review.realizedR)}R</strong>
        </header>
        <p>{factors.length
          ? factors.map((factor) => `${factorLabels[String(factor.factor)] ?? String(factor.factor)} ${num(factor.value)}`).join(' · ')
          : 'عامل ورودی ثبت نشده'}</p>
        <div>
          <span>Sweep+ {num(liquidity.sweepSupport)}</span>
          <span>Sweep risk {num(liquidity.sweepRisk)}</span>
          <span>Fast move {num(liquidity.fastMovePrecursorSupport)}</span>
          <span>Quality {num(liquidity.quality)}</span>
        </div>
        <div className="trade-evidence-reliability">
          <span>اعتماد {num(untrusted.reliability)}</span>
          <span>تعارض {num(untrusted.conflictRisk)}</span>
          <span>ریسک تله {num(untrusted.marketTrapRiskProxy)}</span>
          <span>وضعیت {String(untrusted.status ?? 'N/A')}</span>
        </div>
        {missingInputs.length > 0
          ? <small className="trade-evidence-missing">دادهٔ ناموجود: {missingInputs.join(' · ')}</small>
          : null}
        <small>snapshot: {String(evidence.factorSnapshot ?? 'N/A')} · path: {String(evidence.path ?? 'N/A')} · observations: {num(evidence.pathObservations, 0)}</small>
      </article>;
    })}
  </div>;
}

export function TradeOutcomeCharts({ scorecards }: { scorecards: unknown }): React.ReactElement {
  const source = record(scorecards);
  const summary = record(source.outcomeAttribution);
  const reviews = list(source.recentTradeReviews);
  return <div className="trade-outcome-suite">
    <article>
      <div className="trade-subhead">
        <h3>تفکیک نتیجه: جهت، زمان ورود و خروج</h3>
        <span>یک Sweep زیان‌ده به‌تنهایی سیگنال جهت مفید را حذف نمی‌کند</span>
      </div>
      <OutcomeAttribution summary={summary} />
    </article>
    <article>
      <div className="trade-subhead">
        <h3>مسیر واقعی معاملات اخیر</h3>
        <span>MFE سبز · MAE قرمز · نتیجه نهایی سفید/قرمز؛ بدون اتصال جعلی بین معاملات</span>
      </div>
      <TradePathChart reviews={reviews} />
    </article>
    <article>
      <div className="trade-subhead">
        <h3>سرعت رسیدن به سود</h3>
        <span>خط روشن = مدت معامله · نشانگر = اولین رسیدن به 0.5R</span>
      </div>
      <TradeSpeedLedger reviews={reviews} />
    </article>
    <article>
      <div className="trade-subhead">
        <h3>شواهد تصمیم هر معامله</h3>
        <span>پروکسی قابل‌اندازه‌گیری رفتار قیمت/حجم؛ نه اثبات نیت بانک</span>
      </div>
      <ReviewEvidence reviews={reviews} />
    </article>
  </div>;
}
