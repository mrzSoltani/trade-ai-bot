'use client';

import React, { useEffect, useMemo, useState } from 'react';
import type { TradeViewerLive } from '../lib/api';

const fa = (value: number | null | undefined, digits = 2): string =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toLocaleString('fa-IR', { maximumFractionDigits: digits })
    : '—';
const when = (value: string | null | undefined): string => value
  ? new Date(value).toLocaleString('fa-IR')
  : '—';

type ViewerPosition = TradeViewerLive['openPositions'][number];

const positionSelectionKey = (position: ViewerPosition): string =>
  `position:${String(position.positionId ?? position.signalId ?? '')}`;
const chartSelectionKey = (symbol: string): string => `chart:${symbol}`;

export function liveViewerSelectionKeys(data: TradeViewerLive | null): string[] {
  if (!data) return [];
  const positionKeys = data.openPositions
    .filter((position) => Boolean(position.positionId ?? position.signalId))
    .map(positionSelectionKey);
  const positionSymbols = new Set(data.openPositions.map((position) => position.symbol));
  const chartKeys = data.charts
    .map((chart) => chart.symbol)
    .filter((symbol) => !positionSymbols.has(symbol))
    .map(chartSelectionKey);
  return [...positionKeys, ...chartKeys];
}

function CandleChart({ data, symbol, position }: {
  data: TradeViewerLive;
  symbol: string;
  position: ViewerPosition | null;
}): React.ReactElement {
  const chart = data.charts.find((row) => row.symbol === symbol);
  const candles = (chart?.candles ?? []).slice(-120);
  if (candles.length < 2) return <div className="viewer-empty">کندل کافی برای نمایش موجود نیست.</div>;
  const levels = [position?.entryPrice, position?.initialStopLoss, position?.brokerStopLoss ?? position?.stopLoss, position?.takeProfit]
    .filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
  const lows = candles.map((row) => row.low);
  const highs = candles.map((row) => row.high);
  const minimum = Math.min(...lows, ...levels);
  const maximum = Math.max(...highs, ...levels);
  const span = Math.max(maximum - minimum, Number.EPSILON);
  const width = 1120;
  const height = 520;
  const left = 56;
  const right = 1040;
  const top = 24;
  const bottom = 470;
  const x = (index: number): number => left + index / Math.max(1, candles.length - 1) * (right - left);
  const y = (price: number): number => bottom - (price - minimum) / span * (bottom - top);
  const bodyWidth = Math.max(2, Math.min(7, (right - left) / candles.length * .68));
  const levelRows = [
    ['ENTRY', position?.entryPrice, 'viewer-level-entry'],
    ['INITIAL SL', position?.initialStopLoss, 'viewer-level-stop'],
    ['TRAIL SL', position?.brokerStopLoss ?? position?.stopLoss, 'viewer-level-trail'],
    ['TP', position?.takeProfit, 'viewer-level-target']
  ] as const;
  const tickPrice = chart?.tick
    ? (position?.direction === 'sell' ? chart.tick.ask : chart.tick.bid)
    : candles.at(-1)?.close;
  return <div className="viewer-chart-wrap">
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`چارت زنده ${symbol}`}>
      {[0, .25, .5, .75, 1].map((ratio) => {
        const price = minimum + span * ratio;
        return <g key={ratio}><line className="viewer-grid" x1={left} x2={right} y1={y(price)} y2={y(price)} /><text className="viewer-axis" x={right + 8} y={y(price) + 4}>{fa(price, 4)}</text></g>;
      })}
      {candles.map((row, index) => {
        const bullish = row.close >= row.open;
        const bodyTop = y(Math.max(row.open, row.close));
        const bodyHeight = Math.max(1.5, Math.abs(y(row.open) - y(row.close)));
        return <g className={bullish ? 'viewer-candle-up' : 'viewer-candle-down'} key={`${row.timestamp}-${index}`}>
          <line x1={x(index)} x2={x(index)} y1={y(row.high)} y2={y(row.low)} />
          <rect x={x(index) - bodyWidth / 2} y={bodyTop} width={bodyWidth} height={bodyHeight} />
        </g>;
      })}
      {levelRows.map(([label, value, className]) => typeof value === 'number' && Number.isFinite(value)
        ? <g className={className} key={label}><line x1={left} x2={right} y1={y(value)} y2={y(value)} /><text x={left + 8} y={y(value) - 5}>{label} · {fa(value, 4)}</text></g>
        : null)}
      {typeof tickPrice === 'number' && Number.isFinite(tickPrice) ? <g className="viewer-level-price"><line x1={left} x2={right} y1={y(tickPrice)} y2={y(tickPrice)} /><text x={right - 8} y={y(tickPrice) - 5} textAnchor="end">LIVE · {fa(tickPrice, 4)}</text></g> : null}
      <text className="viewer-axis" x={left} y={505}>{when(candles[0]?.timestamp)}</text>
      <text className="viewer-axis" x={right} y={505} textAnchor="end">{when(candles.at(-1)?.timestamp)}</text>
    </svg>
  </div>;
}

export function LiveTradeViewer({ initial }: { initial: TradeViewerLive | null }): React.ReactElement {
  const [data, setData] = useState(initial);
  const [selected, setSelected] = useState(liveViewerSelectionKeys(initial)[0] ?? '');
  const [connection, setConnection] = useState<'live' | 'refreshing' | 'error'>('live');
  useEffect(() => {
    let disposed = false;
    const refresh = async (): Promise<void> => {
      try {
        setConnection('refreshing');
        const response = await fetch('/api/read/v1/execution/viewer?candles=240', { cache: 'no-store', credentials: 'same-origin' });
        const envelope = await response.json() as { success?: boolean; data?: TradeViewerLive };
        if (!response.ok || envelope.success === false || envelope.data?.contractVersion !== 'trade-viewer-live-v1') throw new Error('VIEWER_REFRESH_FAILED');
        if (!disposed) {
          setData(envelope.data);
          setSelected((current) => {
            const available = liveViewerSelectionKeys(envelope.data ?? null);
            return available.includes(current) ? current : (available[0] ?? '');
          });
          setConnection('live');
        }
      } catch {
        if (!disposed) setConnection('error');
      }
    };
    const timer = window.setInterval(refresh, 2_000);
    return () => { disposed = true; window.clearInterval(timer); };
  }, []);
  const selections = useMemo(() => liveViewerSelectionKeys(data), [data]);
  const position = selected.startsWith('position:')
    ? data?.openPositions.find((row) => positionSelectionKey(row) === selected) ?? null
    : null;
  const selectedSymbol = position?.symbol
    ?? (selected.startsWith('chart:') ? selected.slice('chart:'.length) : '');
  const exitShadow = position?.lastMomentumThesisExitShadow ?? null;
  return <main className="trade-viewer-shell">
    <header className="trade-viewer-head"><div><p>READ-ONLY · LIVE</p><h1>نمای زنده معاملات</h1><small>آخرین بروزرسانی: {when(data?.generatedAt)}</small></div><span className={`viewer-connection ${connection}`}>{connection === 'live' ? 'زنده' : connection === 'refreshing' ? 'درحال بروزرسانی' : 'ارتباط ضعیف'}</span></header>
    <nav className="viewer-symbols">{selections.map((selection) => {
      const row = selection.startsWith('position:')
        ? data?.openPositions.find((item) => positionSelectionKey(item) === selection) ?? null
        : null;
      const symbol = row?.symbol ?? selection.slice('chart:'.length);
      const sameSymbol = row
        ? data?.openPositions.filter((item) => item.symbol === row.symbol) ?? []
        : [];
      const duplicateIndex = row
        ? sameSymbol.findIndex((item) => positionSelectionKey(item) === selection) + 1
        : 0;
      return <button
        aria-label={row ? `position ${String(row.positionId ?? row.signalId)} ${symbol}` : `chart ${symbol}`}
        className={selected === selection ? 'active' : ''}
        key={selection}
        onClick={() => setSelected(selection)}
      >{symbol}{sameSymbol.length > 1 ? ` #${duplicateIndex}` : ''}{row ? ` · ${String(row.direction).toUpperCase()}` : ''}</button>;
    })}</nav>
    {position ? <section className="viewer-kpis">
      <article><span>جهت</span><b className={position.direction === 'buy' ? 'positive' : 'negative'}>{String(position.direction).toUpperCase()}</b></article>
      <article><span>سود/ضرر زنده</span><b className={(position.pnl ?? 0) >= 0 ? 'positive' : 'negative'}>{fa(position.pnl)}$</b></article>
      <article><span>R فعلی</span><b>{fa(position.currentR)}R</b></article>
      <article><span>بیشترین سود</span><b>{fa(position.maxFavorableR)}R</b></article>
      <article><span>بیشترین فشار منفی</span><b>{fa(position.maxAdverseR)}R</b></article>
      <article><span>بازگشت از اوج</span><b>{fa(position.givebackR)}R</b></article>
      <article><span>ورود</span><b>{fa(position.entryPrice, 4)}</b></article>
      <article><span>SL فعلی</span><b>{fa(position.brokerStopLoss ?? position.stopLoss, 4)}</b></article>
      <article><span>TP</span><b>{fa(position.takeProfit, 4)}</b></article>
    </section> : <div className="viewer-empty">در حال حاضر معامله بازی وجود ندارد؛ چارت آخرین نماد و تاریخچه پایین صفحه قابل مشاهده است.</div>}
    {data && selectedSymbol ? <CandleChart data={data} symbol={selectedSymbol} position={position} /> : <div className="viewer-empty">داده‌ای برای چارت موجود نیست.</div>}
    {position ? <section className="viewer-timeline"><h2>مسیر زنده معامله</h2><div><b>ورود</b><span>{when(position.openedAt)} · {fa(position.entryPrice, 4)}</span></div><div><b>حفاظت فعلی</b><span>SL {fa(position.brokerStopLoss ?? position.stopLoss, 4)} · {position.lastExitRecommendation ?? 'ادامه پایش'}</span></div><div><b>آخرین Mark بروکر</b><span>{when(position.lastBrokerMarkAt)}</span></div></section> : null}
    {position ? <section className="viewer-timeline"><h2>پایش Shadow مومنتوم و تحلیل معامله</h2><div><b>نظر پژوهشی</b><span>{exitShadow ? `${String(exitShadow.action ?? 'hold').toUpperCase()} · ${String(exitShadow.health ?? 'unavailable')} · ${exitShadow.evidenceAvailable === true ? 'شاهد معتبر موجود' : 'در حال جمع‌آوری شاهد'}` : 'منتظر اولین کندل M1 بسته‌شده'}</span></div>{exitShadow?.adverseWitnesses?.length ? <div><b>شاهدهای منفی</b><span>{exitShadow.adverseWitnesses.join(' · ')}</span></div> : null}<div><b>اختیار Shadow</b><span>فقط پژوهش · بدون تغییر سفارش یا استاپ بروکر</span></div><div><b>آخرین بررسی</b><span>{when(position.lastMomentumThesisExitShadowAt)}</span></div></section> : null}
    <section className="viewer-history"><h2>تاریخچه معاملات بسته اخیر</h2>{data?.recentTrades.length ? data.recentTrades.map((trade) => <article key={trade.tradeId}><strong>{trade.symbol} · {String(trade.direction ?? '').toUpperCase()}</strong><span>{when(trade.closedAt)}</span><b className={(trade.pnl ?? 0) >= 0 ? 'positive' : 'negative'}>{fa(trade.pnl)}$ · {fa(trade.rMultiple)}R</b><small>ورود {fa(trade.entryPrice, 4)} ← خروج {fa(trade.exitPrice, 4)} · {trade.reason ?? trade.result ?? '—'}</small></article>) : <div className="viewer-empty">تاریخچه‌ای ثبت نشده است.</div>}</section>
    <footer>این صفحه فقط مشاهده‌ای است و هیچ مسیر ارسال سفارش یا تغییر تنظیمات ندارد.</footer>
  </main>;
}
