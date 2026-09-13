import type { UnifiedMarketStatus } from '../lib/api';
import {
  buildPaperChartData,
  chronologicalDecisions,
  decisionDistribution,
  finiteNumber,
  paperOutcomeCounts,
  type PaperTradePoint,
  type UnifiedDecision
} from '../lib/chart-data';

type UnifiedHead = NonNullable<UnifiedDecision['heads']>[number];

const chartWidth = 720;
const plotLeft = 58;
const plotRight = 700;
const plotTop = 20;
const plotBottom = 190;

const finite = finiteNumber;
const clamp = (value: number, minimum: number, maximum: number): number => Math.max(minimum, Math.min(maximum, value));
const formatNumber = (value: number | null, digits = 2): string => value === null
  ? '—'
  : new Intl.NumberFormat('fa-IR', { maximumFractionDigits: digits }).format(value);
const formatPercent = (value: number | null): string => value === null ? '—' : `${formatNumber(value * 100, 2)}٪`;
const timestampLabel = (value: string | null): string => {
  if (!value) return 'بدون زمان';
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return 'بدون زمان';
  return date.toISOString().slice(5, 16).replace('T', ' ');
};
const xAt = (index: number, count: number, left = plotLeft, right = plotRight): number => count <= 1
  ? (left + right) / 2
  : left + ((right - left) * index / (count - 1));

function domain(values: number[], includeZero = false): [number, number] {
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

const yAt = (value: number, minimum: number, maximum: number, top = plotTop, bottom = plotBottom): number => (
  bottom - ((value - minimum) / Math.max(maximum - minimum, Number.EPSILON)) * (bottom - top)
);

function ChartEmpty({
  children,
  error = false
}: {
  children: React.ReactNode;
  error?: boolean;
}): React.ReactElement {
  return <div className={`chart-empty${error ? ' chart-error' : ''}`} role={error ? 'alert' : 'status'}>
    <span aria-hidden="true">{error ? '!' : '⌁'}</span>
    <p>{children}</p>
  </div>;
}

function EquityChart({ points }: { points: PaperTradePoint[] }): React.ReactElement {
  const values = points.flatMap((point) => point.equity === null ? [] : [point.equity]);
  if (!values.length) {
    return <ChartEmpty>موجودی نهایی برای ساخت مسیر equity در API موجود نیست.</ChartEmpty>;
  }
  const [minimum, maximum] = domain(values);
  const linePoints = points
    .flatMap((point, index) => point.equity === null ? [] : [`${xAt(index, points.length)},${yAt(point.equity, minimum, maximum)}`])
    .join(' ');
  const areaPoints = `${xAt(0, points.length)},${plotBottom} ${linePoints} ${xAt(points.length - 1, points.length)},${plotBottom}`;
  const guides = [0, .25, .5, .75, 1];
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${chartWidth} 230`} role="img" aria-label="نمودار موجودی حساب پیپر بر اساس معاملات ثبت‌شده">
      <defs>
        <linearGradient id="paper-equity-fill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor="#58b9ff" stopOpacity=".3" />
          <stop offset="1" stopColor="#58b9ff" stopOpacity=".02" />
        </linearGradient>
      </defs>
      {guides.map((guide) => {
        const y = plotTop + ((plotBottom - plotTop) * guide);
        const value = maximum - ((maximum - minimum) * guide);
        return <g key={guide}>
          <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={y} y2={y} />
          <text className="chart-axis-label" x={plotLeft - 8} y={y + 4}>{formatNumber(value, 0)}</text>
        </g>;
      })}
      <polygon className="equity-area" points={areaPoints} />
      {points.length > 1 ? <polyline className="equity-line" points={linePoints} /> : null}
      {points.map((point, index) => point.equity === null ? null : <circle
        className="equity-point"
        cx={xAt(index, points.length)}
        cy={yAt(point.equity, minimum, maximum)}
        key={point.key}
        r={points.length === 1 ? 5 : 3.5}
      >
        <title>{`${point.symbol ?? 'paper'} | equity ${formatNumber(point.equity)} | PnL ${formatNumber(point.pnl)} | ${point.closedAt ?? 'time unavailable'}`}</title>
      </circle>)}
      <text className="chart-x-label" x={plotLeft} y="218">{timestampLabel(points[0]?.closedAt ?? null)}</text>
      <text className="chart-x-label chart-x-label-end" x={plotRight} y="218">{timestampLabel(points.at(-1)?.closedAt ?? null)}</text>
    </svg>
  </div>;
}

function PnlChart({ points }: { points: PaperTradePoint[] }): React.ReactElement {
  const values = points.map((point) => point.pnl);
  if (!values.length) return <ChartEmpty>معاملهٔ بسته‌ای برای نمایش PnL ثبت نشده است.</ChartEmpty>;
  const allZero = values.every((value) => value === 0);
  const [minimum, maximum] = allZero ? [-1, 1] : domain(values, true);
  const baseline = yAt(0, minimum, maximum);
  const slot = (plotRight - plotLeft) / Math.max(points.length, 1);
  const barWidth = clamp(slot * .58, 8, 42);
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${chartWidth} 230`} role="img" aria-label="نمودار سود و زیان معاملات پیپر">
      <line className="chart-zero-line" x1={plotLeft} x2={plotRight} y1={baseline} y2={baseline} />
      <text className="chart-axis-label" x={plotLeft - 8} y={baseline + 4}>۰</text>
      {!allZero ? <>
        <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={plotTop} y2={plotTop} />
        <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={plotBottom} y2={plotBottom} />
        <text className="chart-axis-label" x={plotLeft - 8} y={plotTop + 4}>{formatNumber(maximum, 0)}</text>
        <text className="chart-axis-label" x={plotLeft - 8} y={plotBottom + 4}>{formatNumber(minimum, 0)}</text>
      </> : null}
      {points.map((point, index) => {
        const x = xAt(index, points.length);
        const valueY = yAt(point.pnl, minimum, maximum);
        const y = Math.min(baseline, valueY);
        const height = Math.max(Math.abs(valueY - baseline), point.pnl === 0 ? 2 : 1);
        return <rect
          className={point.pnl > 0 ? 'pnl-bar pnl-positive' : point.pnl < 0 ? 'pnl-bar pnl-negative' : 'pnl-bar pnl-flat'}
          height={height}
          key={point.key}
          rx="3"
          width={barWidth}
          x={x - (barWidth / 2)}
          y={point.pnl === 0 ? baseline - 1 : y}
        >
          <title>{`${point.symbol ?? 'paper'} | PnL ${formatNumber(point.pnl)} | ${point.closedAt ?? 'time unavailable'}`}</title>
        </rect>;
      })}
      <text className="chart-x-label" x={plotLeft} y="218">{timestampLabel(points[0]?.closedAt ?? null)}</text>
      <text className="chart-x-label chart-x-label-end" x={plotRight} y="218">{timestampLabel(points.at(-1)?.closedAt ?? null)}</text>
    </svg>
  </div>;
}

function DrawdownChart({ points }: { points: PaperTradePoint[] }): React.ReactElement {
  const values = points.flatMap((point) => point.drawdown === null ? [] : [point.drawdown]);
  if (!values.length) return <ChartEmpty>مسیر drawdown بدون equity معتبر قابل محاسبه نیست.</ChartEmpty>;
  const maximum = Math.max(...values);
  const visualMaximum = maximum > 0 ? maximum * 1.1 : 1;
  const top = 14;
  const bottom = 82;
  const drawdownY = (value: number): number => bottom - ((value / visualMaximum) * (bottom - top));
  const linePoints = points
    .flatMap((point, index) => point.drawdown === null ? [] : [`${xAt(index, points.length)},${drawdownY(point.drawdown)}`])
    .join(' ');
  const areaPoints = `${xAt(0, points.length)},${top} ${linePoints} ${xAt(points.length - 1, points.length)},${top}`;
  return <div className="drawdown-canvas">
    <svg viewBox={`0 0 ${chartWidth} 100`} role="img" aria-label="نمودار افت سرمایه در بازه معاملات قابل نمایش">
      <line className="chart-zero-line" x1={plotLeft} x2={plotRight} y1={top} y2={top} />
      <text className="chart-axis-label" x={plotLeft - 8} y={top + 4}>۰٪</text>
      {maximum > 0 ? <text className="chart-axis-label" x={plotLeft - 8} y={bottom}>{formatPercent(maximum)}</text> : null}
      <polygon className="drawdown-area" points={areaPoints} />
      {points.length > 1 ? <polyline className="drawdown-line" points={linePoints} /> : null}
      {points.map((point, index) => point.drawdown === null ? null : <circle
        className="drawdown-point"
        cx={xAt(index, points.length)}
        cy={drawdownY(point.drawdown)}
        key={point.key}
        r="3"
      >
        <title>{`${point.symbol ?? 'paper'} | drawdown ${formatPercent(point.drawdown)} | ${point.closedAt ?? 'time unavailable'}`}</title>
      </circle>)}
    </svg>
  </div>;
}

function RMultipleChart({ points }: { points: PaperTradePoint[] }): React.ReactElement {
  const available = points.flatMap((point) => point.rMultiple === null ? [] : [point.rMultiple]);
  if (!available.length) {
    return <ChartEmpty>فیلد R multiple برای معاملات اخیر در پاسخ API موجود نیست.</ChartEmpty>;
  }
  const allZero = available.every((value) => value === 0);
  const [minimum, maximum] = allZero ? [-1, 1] : domain(available, true);
  const baseline = yAt(0, minimum, maximum);
  const slot = (plotRight - plotLeft) / Math.max(points.length, 1);
  const barWidth = clamp(slot * .54, 8, 38);
  return <div className="chart-canvas">
    <svg viewBox={`0 0 ${chartWidth} 230`} role="img" aria-label="نمودار R multiple معاملات پیپر اخیر">
      <line className="chart-zero-line" x1={plotLeft} x2={plotRight} y1={baseline} y2={baseline} />
      <text className="chart-axis-label" x={plotLeft - 8} y={baseline + 4}>0R</text>
      {!allZero ? <>
        <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={plotTop} y2={plotTop} />
        <line className="chart-grid-line" x1={plotLeft} x2={plotRight} y1={plotBottom} y2={plotBottom} />
        <text className="chart-axis-label" x={plotLeft - 8} y={plotTop + 4}>{formatNumber(maximum, 2)}R</text>
        <text className="chart-axis-label" x={plotLeft - 8} y={plotBottom + 4}>{formatNumber(minimum, 2)}R</text>
      </> : null}
      {points.map((point, index) => {
        if (point.rMultiple === null) return null;
        const x = xAt(index, points.length);
        const valueY = yAt(point.rMultiple, minimum, maximum);
        const y = Math.min(baseline, valueY);
        const height = Math.max(Math.abs(valueY - baseline), point.rMultiple === 0 ? 2 : 1);
        return <rect
          className={point.rMultiple > 0 ? 'r-bar r-positive' : point.rMultiple < 0 ? 'r-bar r-negative' : 'r-bar r-flat'}
          height={height}
          key={point.key}
          rx="3"
          width={barWidth}
          x={x - (barWidth / 2)}
          y={point.rMultiple === 0 ? baseline - 1 : y}
        >
          <title>{`${point.symbol ?? 'paper'} | ${formatNumber(point.rMultiple, 3)}R | ${point.closedAt ?? 'time unavailable'}`}</title>
        </rect>;
      })}
      <text className="chart-x-label" x={plotLeft} y="218">{timestampLabel(points[0]?.closedAt ?? null)}</text>
      <text className="chart-x-label chart-x-label-end" x={plotRight} y="218">{timestampLabel(points.at(-1)?.closedAt ?? null)}</text>
    </svg>
  </div>;
}

function OutcomeDonut({ points }: { points: PaperTradePoint[] }): React.ReactElement {
  const outcomes = paperOutcomeCounts(points);
  if (!outcomes.known) {
    return <ChartEmpty>برچسب واقعی win / loss / breakeven برای معاملات اخیر ثبت نشده است؛ نتیجه از روی PnL حدس زده نمی‌شود.</ChartEmpty>;
  }
  const winShare = outcomes.win / outcomes.known * 100;
  const lossEnd = (outcomes.win + outcomes.loss) / outcomes.known * 100;
  const recentWinRate = outcomes.win / outcomes.known;
  return <div className="outcome-chart">
    <div
      aria-label={`نتیجه معاملات دارای برچسب: ${outcomes.win} برد، ${outcomes.loss} باخت و ${outcomes.breakeven} سربه‌سر`}
      className="outcome-donut"
      role="img"
      style={{
        '--win-share': `${winShare}%`,
        '--loss-end': `${lossEnd}%`
      } as React.CSSProperties}
    >
      <span><b>{formatPercent(recentWinRate)}</b><small>برد در بازه</small></span>
    </div>
    <div className="outcome-breakdown">
      <span className="outcome-win"><i /><small>برد</small><b>{formatNumber(outcomes.win, 0)}</b></span>
      <span className="outcome-loss"><i /><small>باخت</small><b>{formatNumber(outcomes.loss, 0)}</b></span>
      <span className="outcome-flat"><i /><small>سربه‌سر</small><b>{formatNumber(outcomes.breakeven, 0)}</b></span>
    </div>
    {outcomes.unknown > 0 ? <p className="chart-footnote">
      {formatNumber(outcomes.unknown, 0)} معاملهٔ بدون برچسب نتیجه از محاسبهٔ نمودار کنار گذاشته شده است.
    </p> : null}
  </div>;
}

export function PaperPerformanceCharts({ paper }: { paper: unknown }): React.ReactElement {
  const { apiAvailable, points, metrics, dataStatus } = buildPaperChartData(paper);
  const finalEquity = finite(metrics.finalEquity);
  const totalPnl = finite(metrics.totalPnl);
  const closedTrades = finite(metrics.closedTrades);
  const hasAggregateTrades = closedTrades === null ? points.length > 0 : closedTrades > 0;
  const maxDrawdown = hasAggregateTrades ? finite(metrics.maxDrawdown) : null;
  const winRate = hasAggregateTrades ? finite(metrics.winRate) : null;
  const averageR = hasAggregateTrades ? finite(metrics.averageR) : null;
  const profitFactor = hasAggregateTrades ? finite(metrics.profitFactor) : null;
  return <section className="card performance-card">
    <div className="chart-section-head">
      <div>
        <p className="eyebrow">PAPER PERFORMANCE</p>
        <h2>مسیر واقعی سود، موجودی و افت سرمایه</h2>
        <p className="muted">بر مبنای آخرین معاملات بسته‌ای که API گزارش کرده است؛ مسیر equity از موجودی نهایی واقعی به عقب بازسازی می‌شود.</p>
      </div>
      <div className="chart-kpis">
        <span><small>Equity نهایی</small><b>{formatNumber(finalEquity)}</b></span>
        <span className={totalPnl !== null && totalPnl < 0 ? 'is-negative' : 'is-positive'}><small>PnL کل</small><b>{formatNumber(totalPnl)}</b></span>
        <span><small>Win rate کل</small><b>{formatPercent(winRate)}</b></span>
        <span className={averageR !== null && averageR < 0 ? 'is-negative' : 'is-positive'}><small>Average R کل</small><b>{averageR === null ? '—' : `${formatNumber(averageR, 2)}R`}</b></span>
        <span><small>Profit factor</small><b>{formatNumber(profitFactor, 2)}</b></span>
        <span className="is-warning"><small>Max DD کل</small><b>{formatPercent(maxDrawdown)}</b></span>
      </div>
    </div>
    {!apiAvailable ? <ChartEmpty error>endpoint گزارش عملکرد پیپر در دسترس نیست؛ آخرین وضعیت معتبر قابل نمایش نیست.</ChartEmpty>
      : !points.length ? <ChartEmpty>{dataStatus === 'no_paper_trading_data_yet'
        ? 'هنوز معاملهٔ پیپر بسته‌شده‌ای وجود ندارد؛ نمودار بدون دادهٔ واقعی رسم نمی‌شود.'
        : 'API معاملهٔ بستهٔ معتبری برای ساخت نمودار برنگرداند.'}</ChartEmpty> : <>
      <div className="performance-grid">
        <article className="chart-panel">
          <div className="chart-panel-title"><div><span className="chart-swatch equity" /><strong>Equity</strong></div><small>{formatNumber(points.length, 0)} معاملهٔ اخیر</small></div>
          <EquityChart points={points} />
          <div className="chart-subsection-title"><div><span className="chart-swatch drawdown" /><strong>Drawdown بازهٔ نمایش</strong></div><small>{formatPercent(Math.max(...points.map((point) => point.drawdown ?? 0)))}</small></div>
          <DrawdownChart points={points} />
        </article>
        <article className="chart-panel">
          <div className="chart-panel-title"><div><span className="chart-swatch pnl" /><strong>PnL هر معامله</strong></div><small>سبز سود · قرمز زیان</small></div>
          <PnlChart points={points} />
          <div className="trade-strip" aria-label="خلاصه معاملات قابل نمایش">
            {points.map((point, index) => <span
              className={point.pnl > 0 ? 'trade-win' : point.pnl < 0 ? 'trade-loss' : 'trade-flat'}
              key={point.key}
              title={`${point.symbol ?? `trade ${index + 1}`}: ${formatNumber(point.pnl)}`}
            />)}
          </div>
          <p className="chart-footnote">هر ستون یک معاملهٔ واقعی است. برای خواندن مقدار دقیق، نشانگر را روی ستون نگه دارید.</p>
        </article>
        <article className="chart-panel">
          <div className="chart-panel-title"><div><span className="chart-swatch outcomes" /><strong>برد / باخت / سربه‌سر</strong></div><small>فقط برچسب ثبت‌شدهٔ API</small></div>
          <OutcomeDonut points={points} />
        </article>
        <article className="chart-panel">
          <div className="chart-panel-title"><div><span className="chart-swatch r-multiple" /><strong>R multiple هر معامله</strong></div><small>ریسک استانداردشدهٔ گزارش‌شده</small></div>
          <RMultipleChart points={points} />
          <p className="chart-footnote">فقط مقدار R ثبت‌شده برای هر معامله رسم می‌شود؛ مقدار غایب به صفر تبدیل نمی‌شود.</p>
        </article>
      </div>
    </>}
  </section>;
}

const decisionClass = (decision: unknown): string => decision === 'buy'
  ? 'decision-buy'
  : decision === 'sell'
    ? 'decision-sell'
    : 'decision-abstain';
const headClass = (head: UnifiedHead | undefined): string => {
  if (!head || head.status !== 'predicted') return 'head-missing';
  return head.prediction === 1 ? 'head-buy' : head.prediction === -1 ? 'head-sell' : 'head-flat';
};
const headLabel = (head: UnifiedHead | undefined): string => {
  if (!head || head.status !== 'predicted') return '؟';
  return head.prediction === 1 ? 'B' : head.prediction === -1 ? 'S' : 'N';
};
const uniqueHorizons = (status: UnifiedMarketStatus | null): number[] => {
  const configured = (status?.horizons ?? []).filter((value): value is number => Number.isFinite(value));
  const registry = (status?.heads ?? []).flatMap((head) => typeof head.horizonMinutes === 'number' && Number.isFinite(head.horizonMinutes) ? [head.horizonMinutes] : []);
  const decisions = (status?.recentDecisions ?? []).flatMap((decision) => (decision.heads ?? []).flatMap((head) => (
    typeof head.horizonMinutes === 'number' && Number.isFinite(head.horizonMinutes) ? [head.horizonMinutes] : []
  )));
  return [...new Set([...configured, ...registry, ...decisions])].sort((left, right) => left - right);
};
function UnifiedTimeline({ decisions }: { decisions: UnifiedDecision[] }): React.ReactElement {
  const width = 840;
  const left = 62;
  const right = 820;
  const confidenceTop = 22;
  const confidenceBottom = 142;
  const edgeBaseline = 211;
  const edgeHeight = 38;
  const x = (index: number): number => xAt(index, decisions.length, left, right);
  const confidenceValues = decisions.map((decision) => {
    const value = finite(decision.confidence);
    return value === null ? null : clamp(value, 0, 1);
  });
  const confidenceY = (value: number): number =>
    confidenceBottom - (value * (confidenceBottom - confidenceTop));
  const confidenceSegments: Array<{ symbol: string; nodes: Array<{ index: number; value: number }> }> = [];
  const activeBySymbol = new Map<string, Array<{ index: number; value: number }>>();
  confidenceValues.forEach((value, index) => {
    const symbol = decisions[index]?.symbol ?? 'market';
    if (value === null) {
      const active = activeBySymbol.get(symbol);
      if (active?.length) confidenceSegments.push({ symbol, nodes: active });
      activeBySymbol.delete(symbol);
      return;
    }
    const active = activeBySymbol.get(symbol) ?? [];
    active.push({ index, value });
    activeBySymbol.set(symbol, active);
  });
  for (const [symbol, nodes] of activeBySymbol.entries()) {
    if (nodes.length) confidenceSegments.push({ symbol, nodes });
  }
  const edges = decisions.map((decision) => finite(decision.edgeR));
  const availableEdges = edges.filter((value): value is number => value !== null);
  const maxAbsEdge = Math.max(...availableEdges.map(Math.abs), 0);
  const edgeY = (edge: number): number => edgeBaseline - (maxAbsEdge ? (edge / maxAbsEdge) * edgeHeight : 0);
  if (!confidenceSegments.length && !availableEdges.length) {
    return <ChartEmpty>confidence و edge برای تصمیم‌های اخیر در API ثبت نشده است؛ مقدار غایب صفر فرض نمی‌شود.</ChartEmpty>;
  }
  return <div className="decision-timeline">
    <svg viewBox={`0 0 ${width} 276`} role="img" aria-label="روند اطمینان و edge تصمیم‌های هماهنگ‌شده">
      {confidenceSegments.length ? [0, .5, 1].map((value) => {
        const y = confidenceBottom - (value * (confidenceBottom - confidenceTop));
        return <g key={value}>
          <line className="chart-grid-line" x1={left} x2={right} y1={y} y2={y} />
          <text className="chart-axis-label" x={left - 9} y={y + 4}>{formatPercent(value)}</text>
        </g>;
      }) : null}
      <text className="chart-band-label" x={left} y="13">
        {confidenceSegments.length ? 'CONFIDENCE' : 'CONFIDENCE · NO RECORDED VALUES'}
      </text>
      {confidenceSegments.map((segment, segmentIndex) => {
        const points = segment.nodes.map((node) => `${x(node.index)},${confidenceY(node.value)}`).join(' ');
        return <g key={`confidence-${segment.symbol}-${segmentIndex}`}>
          {segment.nodes.length > 1 ? <polyline className="decision-confidence-line" points={points}><title>{`Confidence فقط برای ${segment.symbol}`}</title></polyline> : null}
          {segment.nodes.map((node) => {
            const decision = decisions[node.index]!;
            return <circle
              className={`decision-point ${decisionClass(decision.decision)}`}
              cx={x(node.index)}
              cy={confidenceY(node.value)}
              key={`${decision.symbol ?? 'market'}-${decision.timestamp ?? node.index}`}
              r="6"
            >
              <title>{`${decision.symbol ?? 'market'} | ${decision.decision ?? 'unknown'} | confidence ${formatPercent(node.value)} | edge ${formatNumber(finite(decision.edgeR), 3)}R | ${decision.timestamp ?? 'time unavailable'}`}</title>
            </circle>;
          })}
        </g>;
      })}
      <text className="chart-band-label" x={left} y={edgeBaseline - edgeHeight - 9}>
        {availableEdges.length ? 'EDGE (R)' : 'EDGE (R) · NO RECORDED VALUES'}
      </text>
      {availableEdges.length
        ? <line className="chart-zero-line" x1={left} x2={right} y1={edgeBaseline} y2={edgeBaseline} />
        : null}
      {decisions.map((decision, index) => {
        const edge = edges[index];
        if (edge === null || edge === undefined) return null;
        const y = edgeY(edge);
        return <g key={`edge-${decision.symbol ?? 'market'}-${decision.timestamp ?? index}`}>
          <line className={edge >= 0 ? 'edge-bar edge-positive' : 'edge-bar edge-negative'} x1={x(index)} x2={x(index)} y1={edgeBaseline} y2={y} />
          <circle className={edge >= 0 ? 'edge-cap edge-positive' : 'edge-cap edge-negative'} cx={x(index)} cy={y} r="3" />
          <text className={edge >= 0 ? 'edge-label edge-positive' : 'edge-label edge-negative'} x={x(index)} y={edgeBaseline + 18}>{formatNumber(edge, 2)}</text>
        </g>;
      })}
      {decisions.map((decision, index) => <g key={`label-${decision.symbol ?? 'market'}-${decision.timestamp ?? index}`}>
        <text className="decision-symbol-label" x={x(index)} y="252">{decision.symbol ?? '—'}</text>
        <text className="decision-time-label" x={x(index)} y="268">{timestampLabel(typeof decision.timestamp === 'string' ? decision.timestamp : null)}</text>
      </g>)}
    </svg>
  </div>;
}

function DecisionMix({ decisions }: { decisions: UnifiedDecision[] }): React.ReactElement {
  const distribution = decisionDistribution(decisions);
  const width = (value: number): string => `${value / Math.max(distribution.total, 1) * 100}%`;
  return <div className="decision-mix">
    <div
      aria-label={`${distribution.buy} خرید، ${distribution.sell} فروش و ${distribution.noTrade} عدم معامله در تصمیم‌های اخیر`}
      className="decision-mix-bar"
      role="img"
    >
      {distribution.buy > 0
        ? <span className="mix-buy" style={{ width: width(distribution.buy) }} title={`buy: ${distribution.buy}`} />
        : null}
      {distribution.sell > 0
        ? <span className="mix-sell" style={{ width: width(distribution.sell) }} title={`sell: ${distribution.sell}`} />
        : null}
      {distribution.noTrade > 0
        ? <span className="mix-no-trade" style={{ width: width(distribution.noTrade) }} title={`no_trade: ${distribution.noTrade}`} />
        : null}
    </div>
    <div className="decision-mix-counts">
      <span className="decision-buy"><i />buy <b>{formatNumber(distribution.buy, 0)}</b></span>
      <span className="decision-sell"><i />sell <b>{formatNumber(distribution.sell, 0)}</b></span>
      <span className="decision-abstain"><i />no_trade <b>{formatNumber(distribution.noTrade, 0)}</b></span>
    </div>
  </div>;
}

function HorizonMatrix({ decisions, horizons }: { decisions: UnifiedDecision[]; horizons: number[] }): React.ReactElement {
  const hasRecordedHeads = decisions.some((decision) => (decision.heads?.length ?? 0) > 0);
  if (!horizons.length || !hasRecordedHeads) {
    return <ChartEmpty>برای تصمیم‌های اخیر خروجی headهای زمانی ثبت نشده است؛ ماتریس horizon رسم نمی‌شود.</ChartEmpty>;
  }
  return <div className="horizon-matrix-wrap">
    <div className="horizon-matrix" style={{ '--decision-columns': decisions.length } as React.CSSProperties}>
      <span className="matrix-corner">HORIZON</span>
      {decisions.map((decision, index) => <span className="matrix-column-head" key={`head-${decision.symbol ?? index}-${decision.timestamp ?? index}`}>
        {decision.symbol ?? `#${index + 1}`}
      </span>)}
      {horizons.map((horizon) => <div className="matrix-row" key={horizon}>
        <strong>{formatNumber(horizon, 0)}m</strong>
        {decisions.map((decision, index) => {
          const head = decision.heads?.find((item) => item.horizonMinutes === horizon);
          return <span
            className={`matrix-cell ${headClass(head)}`}
            key={`${horizon}-${decision.symbol ?? index}-${decision.timestamp ?? index}`}
            title={head
              ? `${horizon}m | ${head.status ?? 'unknown'} | prediction ${String(head.prediction ?? 'missing')} | confidence ${formatPercent(finite(head.confidence))} | up ${formatPercent(finite(head.pUp))} | flat ${formatPercent(finite(head.pFlat))} | down ${formatPercent(finite(head.pDown))}`
              : `${horizon}m | head unavailable`}
          >{headLabel(head)}</span>;
        })}
      </div>)}
    </div>
    <div className="matrix-legend">
      <span><i className="head-buy" />B خرید</span>
      <span><i className="head-sell" />S فروش</span>
      <span><i className="head-flat" />N خنثی</span>
      <span><i className="head-missing" />؟ فاقد خروجی</span>
    </div>
  </div>;
}

export function UnifiedDecisionChart({ status }: { status: UnifiedMarketStatus | null }): React.ReactElement {
  const decisions = chronologicalDecisions(status, 12);
  const horizons = uniqueHorizons(status);
  const directional = decisions.filter((decision) => decision.decision === 'buy' || decision.decision === 'sell').length;
  const latest = decisions.at(-1);
  return <div className="unified-chart-block">
    <div className="chart-section-head compact">
      <div>
        <p className="eyebrow">COORDINATED DECISIONS</p>
        <h3>روند تصمیم و توافق horizonها</h3>
        <p className="muted">confidence و edge تصمیم نهایی در کنار خروجی واقعی headهای زمانی؛ خط confidence هر نماد مستقل است و بین دو بازار متفاوت اتصال رسم نمی‌شود.</p>
      </div>
      {decisions.length ? <div className="decision-summary">
        <span><small>تصمیم‌ها</small><b>{formatNumber(decisions.length, 0)}</b></span>
        <span><small>جهت‌دار</small><b>{formatNumber(directional, 0)}</b></span>
        <span className={decisionClass(latest?.decision)}><small>آخرین</small><b>{latest?.decision ?? '—'}</b></span>
      </div> : null}
    </div>
    {status === null
      ? <ChartEmpty error>endpoint تصمیم‌های Unified در دسترس نیست؛ وضعیت قدیمی یا نمونه نمایش داده نمی‌شود.</ChartEmpty>
      : !decisions.length
        ? <ChartEmpty>هنوز تصمیم هماهنگ‌شده‌ای در API ثبت نشده است؛ نمودار نمونه نمایش داده نمی‌شود.</ChartEmpty>
        : <>
      <DecisionMix decisions={decisions} />
      <div className="decision-legend">
        <span><i className="decision-buy" />buy</span>
        <span><i className="decision-sell" />sell</span>
        <span><i className="decision-abstain" />no_trade / waiting</span>
      </div>
      <UnifiedTimeline decisions={decisions} />
      <div className="matrix-title"><strong>ماتریس توافق headها</strong><small>قدیمی ← جدید؛ جزئیات احتمال با نگه‌داشتن نشانگر روی هر سلول</small></div>
      <HorizonMatrix decisions={decisions} horizons={horizons} />
    </>}
  </div>;
}
