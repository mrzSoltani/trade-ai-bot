import test from 'node:test';
import assert from 'node:assert/strict';
import { buildPaperChart, type PaperChartKind } from '../src/paper-charts';

const fixture = {
  mode: 'paper',
  initialBalance: 10_000,
  metrics: {
    closedTrades: 4,
    totalPnl: 60,
    netReturn: 0.006,
    winRate: 0.5,
    profitFactor: 2,
    expectancy: 15,
    averageR: 0.25,
    maxDrawdown: 0.005940594,
    maxConsecutiveLosses: 1,
    finalEquity: 10_060
  },
  // The production endpoint returns newest first.
  recentTrades: [
    { symbol: 'EUR<&USD', pnl: 20, result: 'win', closedAt: '2026-07-04T10:00:00.000Z' },
    { symbol: 'USDJPY', pnl: 0, result: 'breakeven', closedAt: '2026-07-03T10:00:00.000Z' },
    { symbol: 'GBPUSD', pnl: -60, result: 'loss', closedAt: '2026-07-02T10:00:00.000Z' },
    { symbol: 'XAUUSD', pnl: 100, result: 'win', closedAt: '2026-07-01T10:00:00.000Z' }
  ],
  dataStatus: 'data_available'
};

function chart(kind: PaperChartKind) {
  const result = buildPaperChart(kind, fixture);
  assert.equal(result.ok, true);
  if (!result.ok) throw new Error(result.message);
  return result.chart;
}

test('performance chart is a bounded local SVG built from paper metrics and escaped trade data', () => {
  const result = chart('performance');

  assert.equal(result.filename, 'paper-performance.svg');
  assert.match(result.svg, /^<\?xml[^]*<svg /);
  assert.match(result.svg, /4 معاملهٔ بسته‌شده/);
  assert.match(result.svg, /\+60\.00/);
  assert.match(result.svg, /EUR&lt;&amp;USD/);
  assert.equal(result.svg.includes('EUR<&USD'), false);
  assert.equal(result.svg.includes('<script'), false);
  assert.equal(result.svg.includes('<image'), false);
  assert.ok(Buffer.byteLength(result.svg, 'utf8') < 100_000);
});

test('equity chart reconstructs only the recent real segment from final equity and trade PnL', () => {
  const result = chart('equity');

  assert.equal(result.filename, 'paper-equity-drawdown.svg');
  assert.match(result.caption, /4 معاملهٔ بسته‌شدهٔ اخیر/);
  assert.match(result.caption, /DD بازه: 0\.59%/);
  assert.match(result.svg, /10,000\.00/);
  assert.match(result.svg, /10,100\.00/);
  assert.match(result.svg, /Scope: latest closed trades returned by API/);
});

test('outcome chart uses recorded result labels without deriving outcomes from PnL', () => {
  const result = chart('outcomes');

  assert.equal(result.filename, 'paper-win-loss.svg');
  assert.match(result.caption, /برد: 2 \| باخت: 1 \| سر‌به‌سر: 1/);
  assert.match(result.svg, /2 · 50\.00%/);
  assert.match(result.svg, /1 · 25\.00%/);

  const unknownResults = {
    ...fixture,
    recentTrades: [{ symbol: 'EURUSD', pnl: 50, result: null, closedAt: '2026-07-01T10:00:00.000Z' }]
  };
  const noOutcome = buildPaperChart('outcomes', unknownResults);
  assert.equal(noOutcome.ok, false);
  if (!noOutcome.ok) assert.match(noOutcome.message, /بدون حدس‌زدن از روی PnL/);
});

const demoExitFixture = {
  execution: {
    recentTrades: [
      { tradeId: 'd1', source: 'demo', symbol: 'XAUUSD', pnl: -10, rMultiple: -0.2, maxFavorableR: 0.8, maxAdverseR: -0.3, peakToExitGivebackR: 1, result: 'loss' },
      { tradeId: 'd2', source: 'demo', symbol: 'EURUSD', pnl: 30, rMultiple: 1.2, maxFavorableR: 1.4, maxAdverseR: -0.1, peakToExitGivebackR: 0.2, result: 'win' },
      { tradeId: 'd3', source: 'demo', symbol: 'GBPUSD', pnl: -50, rMultiple: -1, maxFavorableR: 0.1, maxAdverseR: -1.1, peakToExitGivebackR: 0.1, result: 'loss' },
      { tradeId: 'd4', source: 'demo', symbol: 'USDJPY', pnl: 4, rMultiple: 0.04, maxFavorableR: 0.3, maxAdverseR: -0.05, peakToExitGivebackR: 0.26, result: 'win' }
    ]
  },
  learning: {
    exitLearning: {
      maturedObservations: 299,
      distinctMaturedPositions: 29,
      labels: { exitNow: 94, hold: 139, indifferent: 66 },
      trainingReady: false,
      trainingRequirements: {
        maturedObservations: 1_000,
        distinctPositions: 100,
        exitNowLabels: 50,
        holdLabels: 50
      }
    }
  }
};

test('Demo R chart uses standardized recorded R and fixed non-overlapping buckets', () => {
  const result = buildPaperChart('risk', demoExitFixture);

  assert.equal(result.ok, true);
  if (!result.ok) throw new Error(result.message);
  assert.equal(result.chart.filename, 'demo-r-distribution.svg');
  assert.match(result.chart.caption, /4 معامله/);
  assert.match(result.chart.svg, /Source: \/execution\/status/);
  assert.match(result.chart.svg, /≤ -1R/);
});

test('Demo Telegram charts exclude rows that belong to a Live account', () => {
  const result = buildPaperChart('risk', {
    ...demoExitFixture,
    execution: {
      recentTrades: [
        ...demoExitFixture.execution.recentTrades,
        { tradeId: 'live-1', source: 'live', symbol: 'LIVEONLY', pnl: 500, rMultiple: 5 }
      ]
    }
  });

  assert.equal(result.ok, true);
  if (!result.ok) throw new Error(result.message);
  assert.match(result.chart.caption, /4 معامله/);
  assert.equal(result.chart.svg.includes('LIVEONLY'), false);
});

test('Demo exit chart combines independent-data readiness with MFE versus realized R', () => {
  const result = buildPaperChart('exit', demoExitFixture);

  assert.equal(result.ok, true);
  if (!result.ok) throw new Error(result.message);
  assert.equal(result.chart.filename, 'demo-exit-trailing.svg');
  assert.match(result.chart.caption, /1 فرصت ≥0\.5R با خروج غیرمثبت/);
  assert.match(result.chart.svg, /299 \/ 1,000/);
  assert.match(result.chart.svg, /XAUUSD \| MFE 0\.80R \| exit -0\.20R/);
  assert.match(result.chart.svg, /مدل Exit فقط Shadow/);
});

test('new Demo charts reject missing execution and learning evidence', () => {
  for (const kind of ['risk', 'exit'] as const) {
    const result = buildPaperChart(kind, { execution: {}, learning: {} });
    assert.equal(result.ok, false);
    if (!result.ok) assert.match(result.message, /تولید نشد/);
  }
});

test('all chart kinds return a clear no-data response instead of synthetic series', () => {
  const empty = {
    initialBalance: 10_000,
    metrics: { closedTrades: 0, finalEquity: 10_000 },
    recentTrades: [],
    dataStatus: 'no_paper_trading_data_yet'
  };

  for (const kind of ['performance', 'equity', 'outcomes'] as const) {
    const result = buildPaperChart(kind, empty);
    assert.equal(result.ok, false);
    if (!result.ok) assert.match(result.message, /تولید نشد/);
  }
});
