import React from 'react';
import {
  buildBrokerPerformanceChartData,
  finiteNumber,
  type BrokerPerformancePoint
} from '../lib/chart-data';

const width = 720;
const left = 58;
const right = 700;
const top = 20;
const bottom = 190;

const clamp = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const fa = (value: number | null, digits = 2): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const percent = (value: number | null): string => value === null ? '—' : `${fa(value * 100, 2)}٪`;
const dateTime = (value: unknown): string => {
  if (typeof value !== 'string') return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? new Intl.DateTimeFormat('fa-IR', { dateStyle: 'short', timeStyle: 'short' }).format(date)
    : '—';
};
const shortClock = (value: string | undefined): string => {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toISOString().slice(5, 16).replace('T', ' ') : '—';
};
const xAt = (index: number, count: number): number => count <= 1
  ? (left + right) / 2
  : left + ((right - left) * index / (count - 1));

function range(values: number[], includeZero = false): [number, number] | null {
  if (!values.length) return null;
  let minimum = Math.min(...values);
  let maximum = Math.max(...values);
  if (includeZero) {
    minimum = Math.min(0, minimum);
    maximum = Math.max(0, maximum);
  }
  if (minimum === maximum) {
    const padding = Math.max(Math.abs(minimum) * .02, 1);
    return [minimum - padding, maximum + padding];
  }
  const padding = (maximum - minimum) * .1;
  return [minimum - padding, maximum + padding];
}

const yAt = (value: number, minimum: number, maximum: number, chartTop = top, chartBottom = bottom): number => (
  chartBottom - ((value - minimum) / Math.max(maximum - minimum, Number.EPSILON)) * (chartBottom - chartTop)
);

function Empty({ children, error = false }: { children: React.ReactNode; error?: boolean }): React.ReactElement {
  return <div className={`chart-empty${error ? ' chart-error' : ''}`} role={error ? 'alert' : 'status'}>
    <span aria-hidden="true">{error ? '!' : '⌁'}</span><p>{children}</p>
  </div>;
}

function BalanceEquityChart({ points }: { points: BrokerPerformancePoint[] }): React.ReactElement {
  const balances = points.flatMap((point) => point.balance === null ? [] : [point.balance]);
  const equities = points.flatMap((point) => point.equity === null ? [] : [point.equity]);
  const chartRange = range([...balances, ...equities]);
  if (!chartRange || !balances.length) {
    return <Empty>Snapshot موجودی MT5 در دسترس نیست؛ مسیر موجودی ساخته نمی‌شود.</Empty>;
  }
  const [minimum, maximum] = chartRange;
  const balanceNodes = points.flatMap((point, index) => point.balance === null ? [] : [{ point, index }]);
  const line = balanceNodes.map(({ point, index }) => `${xAt(index, points.length)},${yAt(point.balance!, minimum, maximum)}`).join(' ');
  const equityNodes = points.flatMap((point, index) => point.equity === null ? [] : [{ point, index }]);
  const equityLine = equityNodes.map(({ point, index }) => `${xAt(index, points.length)},${yAt(point.equity!, minimum, maximum)}`).join(' ');
  const latestEquityIndex = points.findLastIndex((point) => point.equity !== null);
  const latestEquity = latestEquityIndex >= 0 ? points[latestEquityIndex]?.equity ?? null : null;
  const latestBalance = latestEquityIndex >= 0 ? points[latestEquityIndex]?.balance ?? null : null;
  const guides = [0, .25, .5, .75, 1];
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${width} 230`} role="img" aria-label="مسیر موجودی تحقق‌یافته معاملات ثبت‌شده و Equity لحظه‌ای MT5">
      {guides.map((guide) => {
        const y = top + ((bottom - top) * guide);
        const value = maximum - ((maximum - minimum) * guide);
        return <g key={guide}><line className="chart-grid-line" x1={left} x2={right} y1={y} y2={y} /><text className="chart-axis-label" x={left - 8} y={y + 4}>{fa(value, 0)}</text></g>;
      })}
      {balanceNodes.length > 1 ? <polyline className="equity-line" fill="none" points={line} /> : null}
      {balanceNodes.map(({ point, index }) => <circle className="equity-point" cx={xAt(index, points.length)} cy={yAt(point.balance!, minimum, maximum)} key={point.key} r="3">
        <title>{`${point.kind === 'account_mark' ? 'Snapshot MT5' : point.symbol ?? 'Demo'} | Balance ${fa(point.balance)} | ${point.timestamp}`}</title>
      </circle>)}
      {equityNodes.length > 1 ? <polyline fill="none" points={equityLine} stroke="#ffad4d" strokeLinecap="round" strokeLinejoin="round" strokeWidth="3"><title>Equityهای مستقیم مشاهده‌شده از MT5 از زمان اجرای API</title></polyline> : null}
      {equityNodes.map(({ point, index }) => <circle cx={xAt(index, points.length)} cy={yAt(point.equity!, minimum, maximum)} fill="#ffad4d" key={`equity-${point.key}`} r="3"><title>{`Equity مستقیم MT5: ${fa(point.equity)} | ${point.timestamp}`}</title></circle>)}
      {latestEquity !== null ? <>
        {latestBalance !== null ? <line stroke="#ffad4d" strokeDasharray="5 4" strokeWidth="2" x1={xAt(latestEquityIndex, points.length)} x2={xAt(latestEquityIndex, points.length)} y1={yAt(latestBalance, minimum, maximum)} y2={yAt(latestEquity, minimum, maximum)} /> : null}
        <circle cx={xAt(latestEquityIndex, points.length)} cy={yAt(latestEquity, minimum, maximum)} fill="#ffad4d" r="5" stroke="#07131f" strokeWidth="2"><title>{`Equity زنده MT5: ${fa(latestEquity)}`}</title></circle>
      </> : null}
      <text className="chart-x-label" x={left} y="218">{shortClock(points[0]?.timestamp)}</text>
      <text className="chart-x-label chart-x-label-end" x={right} y="218">{shortClock(points.at(-1)?.timestamp)}</text>
    </svg>
  </div>;
}

function PnlChart({ trades }: { trades: BrokerPerformancePoint[] }): React.ReactElement {
  const values = trades.flatMap((trade) => trade.pnl === null ? [] : [trade.pnl]);
  const chartRange = range(values, true);
  if (!chartRange || !values.length) return <Empty>معاملهٔ بستهٔ Demo با PnL معتبر ثبت نشده است.</Empty>;
  const [minimum, maximum] = chartRange;
  const baseline = yAt(0, minimum, maximum);
  const slot = (right - left) / Math.max(trades.length, 1);
  const barWidth = clamp(slot * .58, 3, 32);
  return <div className="chart-canvas"><svg viewBox={`0 0 ${width} 230`} role="img" aria-label="سود و زیان معاملات واقعی ثبت‌شده روی MT5 Demo">
    <line className="chart-zero-line" x1={left} x2={right} y1={baseline} y2={baseline} />
    {trades.map((trade, index) => {
      if (trade.pnl === null) return null;
      const x = xAt(index, trades.length);
      const valueY = yAt(trade.pnl, minimum, maximum);
      const height = Math.max(1, Math.abs(valueY - baseline));
      return <rect className={trade.pnl > 0 ? 'pnl-bar pnl-positive' : trade.pnl < 0 ? 'pnl-bar pnl-negative' : 'pnl-bar pnl-flat'} height={height} key={trade.key} rx="2" width={barWidth} x={x - barWidth / 2} y={Math.min(baseline, valueY)}>
        <title>{`${trade.symbol ?? 'Demo'} | PnL ${fa(trade.pnl)} | ${trade.timestamp}`}</title>
      </rect>;
    })}
    <text className="chart-x-label" x={left} y="218">{shortClock(trades[0]?.timestamp)}</text><text className="chart-x-label chart-x-label-end" x={right} y="218">{shortClock(trades.at(-1)?.timestamp)}</text>
  </svg></div>;
}

function DrawdownChart({ points }: { points: BrokerPerformancePoint[] }): React.ReactElement {
  const available = points.flatMap((point) => point.drawdown === null ? [] : [point.drawdown]);
  if (!available.length) return <Empty>افت سرمایهٔ معتبر از Risk Snapshot یا مسیر Balance موجود نیست.</Empty>;
  const maximum = Math.max(...available);
  const visualMaximum = maximum > 0 ? maximum * 1.1 : .01;
  const chartTop = 14;
  const chartBottom = 82;
  const nodes = points.flatMap((point, index) => point.drawdown === null ? [] : [{ point, index }]);
  const line = nodes.map(({ point, index }) => `${xAt(index, points.length)},${yAt(point.drawdown!, 0, visualMaximum, chartTop, chartBottom)}`).join(' ');
  return <div className="drawdown-canvas"><svg viewBox={`0 0 ${width} 100`} role="img" aria-label="افت سرمایهٔ تحقق‌یافته و Snapshot فعلی Risk Engine">
    <line className="chart-zero-line" x1={left} x2={right} y1={chartBottom} y2={chartBottom} />
    {nodes.length > 1 ? <polyline className="drawdown-line" fill="none" points={line} /> : null}
    {nodes.map(({ point, index }) => <circle className="drawdown-point" cx={xAt(index, points.length)} cy={yAt(point.drawdown!, 0, visualMaximum, chartTop, chartBottom)} key={point.key} r={point.kind === 'account_mark' ? 5 : 3}><title>{`${point.kind === 'account_mark' ? 'Risk Snapshot فعلی' : point.symbol ?? 'Demo'} | DD ${percent(point.drawdown)} | ${point.timestamp}`}</title></circle>)}
    <text className="chart-axis-label" x={left - 8} y={chartTop + 4}>{percent(maximum)}</text><text className="chart-axis-label" x={left - 8} y={chartBottom + 4}>۰٪</text>
  </svg></div>;
}

function RChart({ trades }: { trades: BrokerPerformancePoint[] }): React.ReactElement {
  const available = trades.filter((trade) => trade.rMultiple !== null);
  const chartRange = range(available.map((trade) => trade.rMultiple!), true);
  if (!chartRange || !available.length) return <Empty>R واقعی برای معاملات اخیر ثبت نشده است؛ مقدار غایب صفر فرض نمی‌شود.</Empty>;
  const [minimum, maximum] = chartRange;
  const baseline = yAt(0, minimum, maximum);
  const slot = (right - left) / Math.max(available.length, 1);
  const barWidth = clamp(slot * .55, 3, 32);
  return <div className="chart-canvas"><svg viewBox={`0 0 ${width} 230`} role="img" aria-label="R multiple معاملات واقعی Demo">
    <line className="chart-zero-line" x1={left} x2={right} y1={baseline} y2={baseline} />
    {available.map((trade, index) => {
      const value = trade.rMultiple!;
      const valueY = yAt(value, minimum, maximum);
      return <rect className={value > 0 ? 'r-bar r-positive' : value < 0 ? 'r-bar r-negative' : 'r-bar r-flat'} height={Math.max(1, Math.abs(valueY - baseline))} key={trade.key} rx="2" width={barWidth} x={xAt(index, available.length) - barWidth / 2} y={Math.min(baseline, valueY)}><title>{`${trade.symbol ?? 'Demo'} | ${fa(value, 3)}R | ${trade.timestamp}`}</title></rect>;
    })}
    <text className="chart-x-label" x={left} y="218">{shortClock(available[0]?.timestamp)}</text><text className="chart-x-label chart-x-label-end" x={right} y="218">{shortClock(available.at(-1)?.timestamp)}</text>
  </svg></div>;
}

function OutcomeChart({ trades }: { trades: BrokerPerformancePoint[] }): React.ReactElement {
  const wins = trades.filter((trade) => trade.outcome === 'win').length;
  const losses = trades.filter((trade) => trade.outcome === 'loss').length;
  const breakeven = trades.filter((trade) => trade.outcome === 'breakeven').length;
  const known = wins + losses + breakeven;
  if (!known) return <Empty>برچسب نتیجهٔ واقعی برای معاملات این پنجره ثبت نشده است.</Empty>;
  const winShare = wins / known * 100;
  const lossEnd = (wins + losses) / known * 100;
  return <div className="outcome-chart">
    <div aria-label={`${wins} برد، ${losses} باخت و ${breakeven} سربه‌سر در معاملات واقعی Demo`} className="outcome-donut" role="img" style={{ '--win-share': `${winShare}%`, '--loss-end': `${lossEnd}%` } as React.CSSProperties}>
      <span><b>{percent(wins / known)}</b><small>برد در پنجره</small></span>
    </div>
    <div className="outcome-breakdown">
      <span className="outcome-win"><i /><small>برد</small><b>{fa(wins, 0)}</b></span>
      <span className="outcome-loss"><i /><small>باخت</small><b>{fa(losses, 0)}</b></span>
      <span className="outcome-flat"><i /><small>سربه‌سر</small><b>{fa(breakeven, 0)}</b></span>
    </div>
  </div>;
}

export function BrokerPerformanceCharts({ performance }: { performance: unknown }): React.ReactElement {
  const view = buildBrokerPerformanceChartData(performance);
  const balance = finiteNumber(view.account.balance);
  const equity = finiteNumber(view.account.equity);
  const totalPnl = finiteNumber(view.metrics.totalPnl);
  const winRate = finiteNumber(view.metrics.winRate);
  const averageR = finiteNumber(view.metrics.averageR);
  const profitFactor = finiteNumber(view.metrics.profitFactor);
  const drawdown = finiteNumber(view.risk.currentDrawdown);
  const currency = typeof view.account.currency === 'string' ? view.account.currency : '';
  const accountObservedAt = view.freshness.accountObservedAt;
  const lastClosedTradeAt = view.freshness.lastClosedTradeAt;
  const accountAvailable = view.account.available === true;
  return <section className="card performance-card">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">MT5 BROKER PERFORMANCE</p>
        <h2>سود، موجودی و افت سرمایهٔ واقعی ربات روی MT5 {view.mode === 'demo' ? 'Demo' : ''}</h2>
        <p className="muted">PnL فقط از معاملات بستهٔ ثبت‌شدهٔ مسیر Demo می‌آید. Balance و Equity مستقیماً از MT5 خوانده می‌شوند. Snapshotهای Equity واقعی به‌صورت محدود در MongoDB ذخیره می‌شوند؛ برای قبل از اولین Snapshot تاریخچهٔ ساختگی رسم نمی‌شود.</p>
      </div>
      <div className="chart-kpis">
        <span><small>Balance زنده MT5</small><b>{fa(balance)} {currency}</b></span>
        <span><small>Equity زنده MT5</small><b>{fa(equity)} {currency}</b></span>
        <span className={totalPnl !== null && totalPnl < 0 ? 'is-negative' : 'is-positive'}><small>PnL معاملات ثبت‌شده</small><b>{fa(totalPnl)}</b></span>
        <span><small>Win rate ثبت‌شده</small><b>{percent(winRate)}</b></span>
        <span><small>Average R</small><b>{averageR === null ? '—' : `${fa(averageR, 2)}R`}</b></span>
        <span><small>Profit factor</small><b>{fa(profitFactor, 2)}</b></span>
        <span className="is-warning"><small>DD فعلی Risk Engine</small><b>{percent(drawdown)}</b></span>
      </div>
    </div>
    <div className="chart-live-status" role="status">
      <span className={`pill ${accountAvailable ? 'good' : 'bad'}`}>{accountAvailable ? 'Snapshot مستقیم MT5 متصل است' : 'Snapshot MT5 در دسترس نیست'}</span>
      <small>مشاهدهٔ اکانت: {dateTime(accountObservedAt)} · شروع تاریخچهٔ Snapshot: {dateTime(view.freshness.accountSnapshotHistoryStartedAt)} · Snapshotها: {fa(finiteNumber(view.freshness.accountSnapshotCount), 0)} · آخرین معاملهٔ بسته: {dateTime(lastClosedTradeAt)} · معاملات نمودار: {fa(view.trades.length, 0)}</small>
    </div>
    {!view.apiAvailable ? <Empty error>endpoint عملکرد بروکر در دسترس نیست؛ دادهٔ Paper جایگزین آن نمی‌شود.</Empty> : !view.points.length ? <Empty>هنوز Snapshot حساب یا معاملهٔ Demo معتبری برای رسم وجود ندارد.</Empty> : <div className="performance-grid">
      <article className="chart-panel"><div className="chart-panel-title"><div><span className="chart-swatch equity" /><strong>Balance تحقق‌یافته + Equity مستقیم MT5</strong></div><small>منبع: MT5 + معاملات Demo ثبت‌شده</small></div><BalanceEquityChart points={view.points} /><p className="chart-footnote">آبی: Balance بازسازی‌شده در پنجره و متصل به Balance فعلی MT5. نارنجی: Snapshotهای مستقیم و ذخیره‌شدهٔ Equity. پیش از اولین Snapshot هیچ Equity تاریخی جعل نشده است.</p></article>
      <article className="chart-panel"><div className="chart-panel-title"><div><span className="chart-swatch pnl" /><strong>PnL هر معاملهٔ واقعی Demo</strong></div><small>Snapshot فعلی ستون صفر تولید نمی‌کند</small></div><PnlChart trades={view.trades} /></article>
      <article className="chart-panel"><div className="chart-panel-title"><div><span className="chart-swatch drawdown" /><strong>Drawdown مسیر + مقدار فعلی Risk Engine</strong></div><small>{percent(drawdown)}</small></div><DrawdownChart points={view.points} /></article>
      <article className="chart-panel"><div className="chart-panel-title"><div><span className="chart-swatch r-multiple" /><strong>R multiple معاملات Demo</strong></div><small>فقط مقادیر ثبت‌شده</small></div><RChart trades={view.trades} /></article>
      <article className="chart-panel"><div className="chart-panel-title"><div><span className="chart-swatch outcomes" /><strong>برد / باخت / سربه‌سر Demo</strong></div><small>فقط برچسب واقعی API</small></div><OutcomeChart trades={view.trades} /></article>
    </div>}
  </section>;
}
