import * as React from 'react';
import {
  buildExecutionExitChartData,
  buildRDistribution,
  stopProtectionState,
  type ExecutionTradePoint,
  type OpenProtectionPoint
} from '../lib/chart-data';

const width = 760;
const left = 64;
const right = 728;
const top = 28;
const bottom = 242;

const finite = (value: number | null): value is number => value !== null && Number.isFinite(value);
const clamp = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const num = (value: number | null, digits = 2): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);

function EmptyChart({ children, error = false }: { children: React.ReactNode; error?: boolean }): React.ReactElement {
  return <div className={`chart-empty${error ? ' chart-error' : ''}`} role={error ? 'alert' : 'status'}>
    <span aria-hidden="true">{error ? '!' : '⌁'}</span>
    <p>{children}</p>
  </div>;
}

function RDistribution({ trades }: { trades: ExecutionTradePoint[] }): React.ReactElement {
  const bins = buildRDistribution(trades.map((trade) => trade.rMultiple));
  const total = bins.reduce((sum, bin) => sum + bin.count, 0);
  if (!total) return <EmptyChart>R نهایی برای معاملات Demo اخیر ثبت نشده است؛ مقدار غایب صفر فرض نمی‌شود.</EmptyChart>;
  const labels: Record<(typeof bins)[number]['key'], string> = {
    large_loss: '≤ -1R',
    small_loss: '-1 تا -0.05R',
    flat: 'تقریباً صفر',
    moderate_win: '0.05 تا 1R',
    large_win: '≥ 1R'
  };
  const maximum = Math.max(...bins.map((bin) => bin.count), 1);
  const plotWidth = right - left;
  const slot = plotWidth / bins.length;
  const barWidth = Math.min(82, slot * .58);
  return <div className="exit-chart-canvas">
    <svg viewBox={`0 0 ${width} 300`} role="img" aria-label="توزیع R نهایی معاملات واقعی حساب Demo">
      {[0, .5, 1].map((guide) => {
        const y = bottom - guide * (bottom - top);
        return <g key={guide}>
          <line className="chart-grid-line" x1={left} x2={right} y1={y} y2={y} />
          <text className="chart-axis-label" x={left - 9} y={y + 4}>{num(maximum * guide, 0)}</text>
        </g>;
      })}
      {bins.map((bin, index) => {
        const x = left + slot * (index + .5);
        const height = bin.count / maximum * (bottom - top);
        const tone = index < 2 ? 'loss' : index === 2 ? 'flat' : 'win';
        return <g key={bin.key}>
          <rect className={`risk-bin risk-bin-${tone}`} x={x - barWidth / 2} y={bottom - height} width={barWidth} height={Math.max(2, height)} rx="7">
            <title>{`${labels[bin.key]} | ${bin.count} معامله`}</title>
          </rect>
          <text className="risk-bin-count" x={x} y={Math.max(top + 13, bottom - height - 8)}>{num(bin.count, 0)}</text>
          <text className="risk-bin-label" x={x} y="270">{labels[bin.key]}</text>
        </g>;
      })}
    </svg>
  </div>;
}

function ExcursionScatter({ trades }: { trades: ExecutionTradePoint[] }): React.ReactElement {
  const points = trades.filter((trade) => finite(trade.rMultiple) && finite(trade.maxFavorableR));
  if (!points.length) {
    return <EmptyChart>برای رسم کیفیت خروج، MFE و R نهایی هر دو باید در معامله ثبت شده باشند.</EmptyChart>;
  }
  const xMaximum = Math.max(1, ...points.map((point) => Math.max(0, point.maxFavorableR!))) * 1.08;
  const yMinimum = Math.min(-1, ...points.map((point) => point.rMultiple!)) * 1.08;
  const yMaximum = Math.max(1, ...points.map((point) => point.rMultiple!), xMaximum) * 1.08;
  const xAt = (value: number): number => left + clamp(value, 0, xMaximum) / xMaximum * (right - left);
  const yAt = (value: number): number => bottom - (clamp(value, yMinimum, yMaximum) - yMinimum) / (yMaximum - yMinimum) * (bottom - top);
  const diagonalMaximum = Math.min(xMaximum, yMaximum);
  return <div className="exit-chart-canvas">
    <svg viewBox={`0 0 ${width} 300`} role="img" aria-label="مقایسه MFE با R نهایی معاملات Demo">
      {[0, .5, 1].map((guide) => {
        const value = yMinimum + (yMaximum - yMinimum) * guide;
        const y = yAt(value);
        return <g key={guide}>
          <line className="chart-grid-line" x1={left} x2={right} y1={y} y2={y} />
          <text className="chart-axis-label" x={left - 9} y={y + 4}>{num(value)}R</text>
        </g>;
      })}
      <line className="exit-zero-line" x1={left} x2={right} y1={yAt(0)} y2={yAt(0)} />
      <line className="exit-capture-line" x1={xAt(0)} x2={xAt(diagonalMaximum)} y1={yAt(0)} y2={yAt(diagonalMaximum)} />
      <text className="exit-axis-title" x={right} y="291">MFE (R) ← فرصت سود دیده‌شده</text>
      {points.map((point) => {
        const mfe = Math.max(0, point.maxFavorableR!);
        const giveback = finite(point.givebackR) ? Math.max(0, point.givebackR) : Math.max(0, mfe - point.rMultiple!);
        const givebackRatio = mfe > 0 ? giveback / mfe : 0;
        const tone = point.rMultiple! <= 0 && mfe >= .5
          ? 'critical'
          : givebackRatio >= .5
            ? 'warning'
            : 'good';
        return <circle
          className={`exit-scatter-point exit-point-${tone}`}
          cx={xAt(mfe)}
          cy={yAt(point.rMultiple!)}
          key={point.key}
          r={tone === 'critical' ? 7 : 5}
        >
          <title>{`${point.symbol ?? 'trade'} | MFE ${num(mfe)}R | خروج ${num(point.rMultiple)}R | giveback ${num(giveback)}R | ${point.closedAt ?? 'زمان ناموجود'}`}</title>
        </circle>;
      })}
    </svg>
    <div className="exit-chart-legend">
      <span><i className="exit-point-good" />حفظ مناسب فرصت</span>
      <span><i className="exit-point-warning" />پس‌دادن بیش از نصف MFE</span>
      <span><i className="exit-point-critical" />MFE ≥ 0.5R اما خروج غیرمثبت</span>
      <span><i className="exit-capture-guide" />خط حفظ کامل MFE</span>
    </div>
  </div>;
}

function ActiveProtection({ positions }: { positions: OpenProtectionPoint[] }): React.ReactElement {
  if (!positions.length) {
    return <EmptyChart>در حال حاضر پوزیشن Demo بازی وجود ندارد؛ وضعیت تریل با دادهٔ ساختگی نمایش داده نمی‌شود.</EmptyChart>;
  }
  return <div className="active-protection-list">
    {positions.map((position) => {
      const mfe = finite(position.maxFavorableR) ? Math.max(0, position.maxFavorableR) : null;
      const current = position.currentR;
      const giveback = finite(position.givebackR) ? Math.max(0, position.givebackR) : null;
      const scale = Math.max(1, mfe ?? 0, Math.abs(current ?? 0));
      const currentWidth = current === null ? 0 : Math.min(100, Math.abs(current) / scale * 100);
      const peakWidth = mfe === null ? 0 : Math.min(100, mfe / scale * 100);
      const protectionState = stopProtectionState(position);
      const stopProtected = protectionState === 'improved';
      const protectionLabel = protectionState === 'improved'
        ? 'Stop محافظ واقعاً بهبود یافته'
        : protectionState === 'worsened'
          ? 'Stop نسبت به مقدار اولیه بدتر شده'
          : protectionState === 'unchanged'
            ? 'Stop هنوز جابه‌جا نشده'
            : 'وضعیت حفاظت Stop ناموجود (N/A)';
      return <article key={position.key}>
        <div className="active-protection-head">
          <strong>{position.symbol ?? 'پوزیشن Demo'}</strong>
          <span className={stopProtected ? 'protection-installed' : 'protection-monitoring'}>
            {protectionLabel}
          </span>
        </div>
        <div className="protection-track" aria-label={`R فعلی ${num(current)} و MFE ${num(mfe)}`}>
          <span className="protection-peak" style={{ width: `${peakWidth}%` }} />
          <span className={current !== null && current < 0 ? 'protection-current loss' : 'protection-current'} style={{ width: `${currentWidth}%` }} />
        </div>
        <dl>
          <div><dt>R فعلی</dt><dd>{num(current)}R</dd></div>
          <div><dt>MFE</dt><dd>{num(mfe)}R</dd></div>
          <div><dt>Giveback</dt><dd>{num(giveback)}R</dd></div>
          <div><dt>تصمیم آخر</dt><dd>{position.recommendation ?? 'N/A'}</dd></div>
        </dl>
        <small className="ltr">last mark: {position.markedAt ?? '—'}</small>
      </article>;
    })}
  </div>;
}

export function ExitProtectionCharts({ execution }: { execution: unknown }): React.ReactElement {
  const view = buildExecutionExitChartData(execution);
  const complete = view.trades.filter((trade) => finite(trade.rMultiple) && finite(trade.maxFavorableR));
  const opportunityLosses = complete.filter((trade) => trade.maxFavorableR! >= .5 && trade.rMultiple! <= 0).length;
  const givebacks = complete.flatMap((trade) => finite(trade.givebackR) ? [trade.givebackR] : []);
  const averageGiveback = givebacks.length ? givebacks.reduce((sum, value) => sum + value, 0) / givebacks.length : null;
  return <section className="card exit-observability-card" id="exit-observability">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">MT5 DEMO EXIT OBSERVABILITY</p>
        <h2>کیفیت خروج، تریل و فرصت سود ازدست‌رفته</h2>
        <p className="muted">فقط از معاملات و پوزیشن‌های ثبت‌شدهٔ مسیر MT5 Demo استفاده می‌شود. فاصلهٔ MFE تا R نهایی همان سودی است که پیش از بستن پس داده شده است.</p>
      </div>
      <div className="exit-observability-kpis">
        <span><small>معاملهٔ اخیر</small><b>{num(view.trades.length, 0)}</b></span>
        <span><small>MFE + R کامل</small><b>{num(complete.length, 0)}</b></span>
        <span className={opportunityLosses > 0 ? 'is-negative' : 'is-positive'}><small>فرصت ≥0.5R، خروج ≤0</small><b>{num(opportunityLosses, 0)}</b></span>
        <span><small>میانگین Giveback</small><b>{averageGiveback === null ? '—' : `${num(averageGiveback)}R`}</b></span>
      </div>
    </div>
    {!view.apiAvailable ? <EmptyChart error>endpoint وضعیت اجرای MT5 در دسترس نیست؛ وضعیت قدیمی نمایش داده نمی‌شود.</EmptyChart> : <div className="exit-observability-grid">
      <article className="chart-panel">
        <div className="chart-panel-title"><strong>MFE در برابر R نهایی</strong><small>هر نقطه یک معاملهٔ Demo</small></div>
        <ExcursionScatter trades={view.trades} />
      </article>
      <article className="chart-panel">
        <div className="chart-panel-title"><strong>توزیع R نهایی</strong><small>۵ بازهٔ ثابت و قابل مقایسه</small></div>
        <RDistribution trades={view.trades} />
      </article>
      <article className="chart-panel active-protection-panel">
        <div className="chart-panel-title"><strong>پوزیشن‌های زیر پایش تریل</strong><small>{num(view.openPositions.length, 0)} باز</small></div>
        <ActiveProtection positions={view.openPositions} />
      </article>
    </div>}
    <p className="chart-footnote">این نمودار تشخیصی است: کوچک‌شدن Giveback و کم‌شدن نقاط قرمز در دادهٔ OOS هدف است؛ نتیجهٔ گذشته تضمین سود آینده نیست.</p>
  </section>;
}
