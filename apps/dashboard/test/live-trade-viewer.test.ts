import assert from 'node:assert/strict';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { LiveTradeViewer, liveViewerSelectionKeys } from '../components/live-trade-viewer';
import type { TradeViewerLive } from '../lib/api';

test('viewer renders bounded live geometry and recent history without controls', () => {
  const payload: TradeViewerLive = {
    contractVersion: 'trade-viewer-live-v1', generatedAt: '2026-08-15T10:00:00Z',
    refreshAfterMilliseconds: 2_000, readOnly: true, bounded: true,
    openPositions: [{ positionId: 'p1', signalId: 's1', symbol: 'XAUUSD', direction: 'buy', lot: .01, entryPrice: 2400, stopLoss: 2397, initialStopLoss: 2397, brokerStopLoss: 2399, takeProfit: 2406, pnl: 1.2, currentR: .4, source: 'demo', lastMomentumThesisExitShadowAt: '2026-08-15T09:59:00Z', lastMomentumThesisExitShadow: { contractVersion: 'momentum-thesis-exit-shadow-v1', action: 'hold', health: 'healthy', evidenceAvailable: true, adverseWitnesses: [], researchOnly: true, executionAuthority: false } }],
    recentTrades: [{ tradeId: 't1', symbol: 'XAUUSD', direction: 'buy', entryPrice: 2390, exitPrice: 2396, pnl: 6, rMultiple: 2, source: 'demo', result: 'win' }],
    charts: [{ symbol: 'XAUUSD', timeframe: 'M1', candleLimit: 240, tick: { eventTime: '2026-08-15T10:00:00Z', bid: 2401, ask: 2401.2, last: 2401.1 }, candles: [
      { timestamp: '2026-08-15T09:58:00Z', open: 2399, high: 2400, low: 2398, close: 2399.5, tickVolume: 10 },
      { timestamp: '2026-08-15T09:59:00Z', open: 2399.5, high: 2401, low: 2399, close: 2400.5, tickVolume: 12 }
    ] }]
  };
  const html = renderToStaticMarkup(React.createElement(LiveTradeViewer, { initial: payload }));
  assert.match(html, /نمای زنده معاملات/);
  assert.match(html, /INITIAL SL/);
  assert.match(html, /TRAIL SL/);
  assert.match(html, /پایش Shadow مومنتوم و تحلیل معامله/);
  assert.match(html, /بدون تغییر سفارش یا استاپ بروکر/);
  assert.match(html, /تاریخچه معاملات بسته اخیر/);
  assert.doesNotMatch(html, /type="submit"/);
});

test('viewer keeps same-symbol open positions independently selectable by position identity', () => {
  const payload = {
    contractVersion: 'trade-viewer-live-v1', generatedAt: '2026-08-15T10:00:00Z',
    refreshAfterMilliseconds: 2_000, readOnly: true, bounded: true,
    openPositions: [
      { positionId: 'gold-position-a', signalId: 'gold-signal-a', symbol: 'XAUUSD', direction: 'buy', source: 'demo', lot: .01, entryPrice: 2400, stopLoss: 2397, takeProfit: 2406, pnl: 0 },
      { positionId: 'gold-position-b', signalId: 'gold-signal-b', symbol: 'XAUUSD', direction: 'sell', source: 'demo', lot: .01, entryPrice: 2401, stopLoss: 2404, takeProfit: 2395, pnl: 0 }
    ],
    recentTrades: [],
    charts: [{ symbol: 'XAUUSD', timeframe: 'M1', candleLimit: 240, tick: null, candles: [
      { timestamp: '2026-08-15T09:58:00Z', open: 2399, high: 2400, low: 2398, close: 2399.5, tickVolume: 10 },
      { timestamp: '2026-08-15T09:59:00Z', open: 2399.5, high: 2401, low: 2399, close: 2400.5, tickVolume: 12 }
    ] }]
  } as TradeViewerLive;

  assert.deepEqual(liveViewerSelectionKeys(payload), [
    'position:gold-position-a',
    'position:gold-position-b'
  ]);
  const html = renderToStaticMarkup(React.createElement(LiveTradeViewer, { initial: payload }));
  assert.match(html, /aria-label="position gold-position-a XAUUSD"/);
  assert.match(html, /aria-label="position gold-position-b XAUUSD"/);
  assert.match(html, /XAUUSD #1/);
  assert.match(html, /XAUUSD #2/);
});
