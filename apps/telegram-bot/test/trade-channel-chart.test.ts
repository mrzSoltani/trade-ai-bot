import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildTradeChannelCaption,
  buildTradeChannelChart,
  parseTradeChannelPending,
  parseTradeChannelPublicPresentation,
  renderTradeChannelPng,
  tradeChannelExitReasonLabel,
  type TradeChannelEvent
} from '../src/trade-channel-chart';

const privateOperationalDisclosure = /(?:\b(?:bot|ai|automatic|automated|model|demo|mt5|broker|ticket)\b|بات|ربات|هوش\s*مصنوعی|خودکار|دمو|بروکر|تیکت)/iu;

const event: TradeChannelEvent = {
  contractVersion: 'mt5-trade-channel-v1',
  eventKey: 'entry:mt5_pos_123',
  kind: 'entry',
  id: 'mt5_pos_123',
  positionId: 'mt5_pos_123',
  tradeId: null,
  source: 'demo',
  symbol: 'XAU<&USD',
  brokerSymbol: 'XAUUSD',
  brokerPositionTicket: 123,
  strategy: 'unified_candidate',
  modelVersion: 'bundle-1',
  direction: 'buy',
  lot: .01,
  entryPrice: 2400,
  initialStopLoss: 2397,
  currentStopLoss: 2397,
  takeProfit: 2406,
  effectiveRiskReward: 2,
  exitPrice: null,
  exitPriceProvenance: null,
  pnl: null,
  rMultiple: null,
  maxFavorableR: null,
  maxAdverseR: null,
  peakToExitGivebackR: null,
  barsHeld: 0,
  result: 'open',
  exitReasonCategory: null,
  closedAtProvenance: null,
  signalTiming: 'real_time_condition_confirmed',
  planType: 'runtime_same_cycle_decision',
  durablePlanCreatedAt: null,
  openedAt: '2026-08-10T10:02:00.000Z',
  eventAt: '2026-08-10T10:02:00.000Z',
  entryChannelMessageId: null,
  entryChannelId: null,
  entryChannelThreadId: null,
  technicalAnalysis: {
    version: 'entry-technical-snapshot-v1',
    basis: 'entry_time_only',
    status: 'available',
    provenance: 'decision_snapshot_plus_pre_entry_closed_candles',
    asOf: '2026-08-10T10:02:00.000Z',
    trend: 'aligned',
    momentum: 'neutral',
    volatility: 'normal',
    support: 2398,
    resistance: 2401,
    session: 'london',
    confluence: 'aligned',
    confluenceScore: .22,
    evidenceCount: 6,
    candleCount: 40
  },
  chart: {
    timeframe: 'M1',
    dataStatus: 'available',
    source: 'stored_closed_mt5_candles',
    windowStart: '2026-08-10T10:00:00.000Z',
    windowEnd: '2026-08-10T10:02:00.000Z',
    candles: [
      { timestamp: '2026-08-10T10:00:00.000Z', open: 2399, high: 2400, low: 2398, close: 2399.5, tickVolume: 10 },
      { timestamp: '2026-08-10T10:01:00.000Z', open: 2399.5, high: 2401, low: 2399, close: 2400, tickVolume: 14 }
    ]
  }
};

test('trade chart draws real candle, entry, stop and target levels and escapes labels', () => {
  const chart = buildTradeChannelChart(event);
  assert.match(chart.svg, />ENTRY</);
  assert.match(chart.svg, />INITIAL SL</);
  assert.match(chart.svg, />TARGET</);
  assert.match(chart.svg, />2400\.00</);
  assert.match(chart.svg, />2397\.00</);
  assert.match(chart.svg, />2406\.00</);
  assert.match(chart.svg, /ENTRY TECHNICAL SNAPSHOT/);
  assert.match(chart.svg, /TREND ALIGNED/);
  assert.match(chart.svg, /LOCAL S\/R 2398\.00 \/ 2401\.00/);
  assert.match(chart.svg, /XAU&lt;&amp;USD/);
  assert.doesNotMatch(chart.svg, /<script|<image/i);
  assert.match(chart.caption, /گزارش معاملات \| معامله جدید/);
  assert.match(chart.caption, /BUY · خرید/);
  assert.match(chart.caption, /تحلیل تکنیکال لحظه ورود/);
  assert.match(chart.caption, /حمایت\/مقاومت نزدیک: 2398\.00 \/ 2401\.00/);
  assert.doesNotMatch(`${chart.caption}\n${chart.svg}`, privateOperationalDisclosure);
  assert.ok(chart.caption.length <= 1024);
  assert.doesNotMatch(chart.caption, /(?:Ã|Â|Ø|Ù|ðŸ|â€)/);
});

test('privacy presentation never exposes learning-canary or automation lineage', () => {
  const privateEvent: TradeChannelEvent = {
    ...event,
    strategy: 'unified_learning_canary',
    modelVersion: 'rejected-model-private-bundle',
    source: 'demo',
    brokerPositionTicket: 987654
  };
  const presentation = parseTradeChannelPublicPresentation({
    TELEGRAM_TRADE_CHANNEL_PUBLIC_PRIVACY: 'true',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_STYLE: 'verified',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_ACCOUNT_VISIBILITY: 'mode',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_IDENTITY_VISIBILITY: 'ticket'
  });
  const chart = buildTradeChannelChart(privateEvent, presentation);
  const publicOutput = `${chart.caption}\n${chart.svg}`;

  assert.doesNotMatch(publicOutput, /unified_learning_canary|rejected-model-private-bundle/i);
  assert.doesNotMatch(publicOutput, privateOperationalDisclosure);
  assert.equal(presentation.style, 'discreet');
  assert.equal(presentation.accountVisibility, 'hidden');
  assert.equal(presentation.identityVisibility, 'hidden');
});

test('closed trade chart includes actual exit, pnl and final trailing stop', () => {
  const closed: TradeChannelEvent = {
    ...event,
    eventKey: 'exit:mt5_trade_123',
    kind: 'exit',
    id: 'mt5_trade_123',
    tradeId: 'mt5_trade_123',
    currentStopLoss: 2401,
    exitPrice: 2404,
    exitPriceProvenance: 'mt5_immutable_exit_deal_history',
    pnl: 4.2,
    rMultiple: 1.4,
    maxFavorableR: 1.8,
    maxAdverseR: -.2,
    peakToExitGivebackR: .4,
    barsHeld: 7,
    result: 'win',
    exitReasonCategory: 'trailing_stop_loss',
    closedAtProvenance: 'mt5_exit_deal_time_msc',
    eventAt: '2026-08-10T10:09:00.000Z'
  };
  const chart = buildTradeChannelChart(closed);
  assert.match(chart.svg, />TRAIL SL</);
  assert.match(chart.svg, />EXIT</);
  assert.match(chart.svg, />2401\.00</);
  assert.match(chart.svg, />2404\.00</);
  assert.match(chart.svg, /PnL \+4\.20/);
  assert.match(chart.caption, /استاپ تریل فعال شد و معامله بسته شد/);
  assert.match(chart.caption, /🏆 معامله با سود بسته شد/);
  assert.match(chart.caption, /خروج: 2404\.00/);
  assert.match(chart.svg, /EXIT 2404\.00/);
  assert.match(chart.svg, /ENTRY TECHNICAL SNAPSHOT · LOCKED AT ENTRY/);
  assert.match(chart.caption, /تحلیل ثبت‌شده در لحظه ورود/);
  assert.match(chart.caption, /بازگشت از اوج سود: \+0\.40R/);
  assert.doesNotMatch(`${chart.caption}\n${chart.svg}`, privateOperationalDisclosure);
  assert.ok(chart.caption.length <= 1024);
});

test('channel captions stay valid UTF-8-facing Persian and inside Telegram photo limits', () => {
  const closed: TradeChannelEvent = {
    ...event,
    eventKey: 'exit:mt5_trade_long',
    kind: 'exit',
    id: 'mt5_trade_long',
    tradeId: 'mt5_trade_long',
    exitPrice: 2402,
    exitPriceProvenance: 'mt5_immutable_exit_deal_history',
    pnl: -1.25,
    rMultiple: -.42,
    maxFavorableR: .3,
    maxAdverseR: -.6,
    peakToExitGivebackR: .72,
    barsHeld: 12,
    result: 'loss',
    exitReasonCategory: 'other',
    closedAtProvenance: 'api_receipt_after_verified_history_clock_missing'
  };
  const presentation = parseTradeChannelPublicPresentation({
    TELEGRAM_TRADE_CHANNEL_PUBLIC_PRIVACY: 'true',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_STYLE: 'verified',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_ACCOUNT_VISIBILITY: 'mode',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_IDENTITY_VISIBILITY: 'ticket',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_REASON_STYLE: 'detailed',
    TELEGRAM_TRADE_CHANNEL_PUBLIC_BRAND: '<نام & عمومی بسیار طولانی برای کانال معاملات ۱۲۳>'
  });
  const value = buildTradeChannelCaption(closed, presentation);
  assert.ok(value.length <= 1024);
  assert.match(value, /🛑 معامله با زیان بسته شد/);
  assert.equal(presentation.privacy, true);
  assert.equal(presentation.style, 'discreet');
  assert.equal(presentation.accountVisibility, 'hidden');
  assert.equal(presentation.identityVisibility, 'hidden');
  assert.ok(presentation.brand.length <= 32);
  assert.doesNotMatch(presentation.brand, /[<>&\r\n]/);
  assert.doesNotMatch(value, privateOperationalDisclosure);
  assert.doesNotMatch(value, /(?:Ã|Â|Ø|Ù|ðŸ|â€)/);
});

test('public exit labels are bounded truthful phrases without raw strategy codes', () => {
  assert.equal(tradeChannelExitReasonLabel('full_take_profit'), 'TP کامل شد');
  assert.equal(tradeChannelExitReasonLabel('initial_stop_loss'), 'استاپ اولیه خورد');
  assert.equal(
    tradeChannelExitReasonLabel('trailing_stop_loss'),
    'استاپ تریل فعال شد و معامله بسته شد'
  );
  assert.equal(tradeChannelExitReasonLabel('strategy_exit'), 'خروج طبق پلن مدیریت معامله انجام شد');
  assert.doesNotMatch(tradeChannelExitReasonLabel('other', 'detailed'), /(?:unified|fast_scalp|rl_demo)/i);
});

test('trade pending parser fails closed on invalid exit outcome and future-sized payloads', () => {
  const parsed = parseTradeChannelPending({
    contractVersion: 'mt5-trade-channel-v1',
    generatedAt: '2026-08-10T10:10:00.000Z',
    sources: ['demo'],
    lookbackMinutes: 1440,
    events: [
      event,
      { ...event, kind: 'exit', exitPrice: null, pnl: null },
      {
        ...event,
        kind: 'exit',
        id: 'mt5_trade_unknown',
        tradeId: 'mt5_trade_unknown',
        exitPrice: 2401,
        pnl: 1,
        result: 'win',
        exitReasonCategory: 'raw_internal_strategy_reason'
      }
    ]
  });
  assert.equal(parsed.events.length, 2);
  assert.equal(parsed.events[1]?.exitReasonCategory, 'other');
  assert.throws(() => parseTradeChannelPending({ contractVersion: 'wrong', events: [] }), /CONTRACT_INVALID/);
});

test('technical parser rejects a post-entry recomputation and renders explicit N/A', () => {
  const parsed = parseTradeChannelPending({
    contractVersion: 'mt5-trade-channel-v1',
    generatedAt: '2026-08-10T10:10:00.000Z',
    sources: ['demo'],
    lookbackMinutes: 1_440,
    events: [{
      ...event,
      technicalAnalysis: {
        ...event.technicalAnalysis,
        asOf: '2026-08-10T10:09:00.000Z',
        trend: 'aligned',
        support: 1
      }
    }]
  });
  assert.equal(parsed.events[0]?.technicalAnalysis.status, 'unavailable');
  assert.equal(parsed.events[0]?.technicalAnalysis.support, null);
  const chart = buildTradeChannelChart(parsed.events[0]!);
  assert.match(chart.svg, /TREND N\/A · MOMENTUM N\/A/);
  assert.match(chart.caption, /تحلیل تکنیکال لحظه ورود: N\/A/);
});

test('trade chart is rendered to an in-memory Telegram-compatible PNG', async () => {
  const rendered = await renderTradeChannelPng(event);
  assert.deepEqual([...rendered.png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  assert.ok(rendered.png.length > 5_000);
  assert.match(rendered.filename, /^entry-XAU/);
});
