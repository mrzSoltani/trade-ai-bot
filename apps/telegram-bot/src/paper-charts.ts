export type PaperChartKind = 'performance' | 'equity' | 'outcomes' | 'risk' | 'exit';

export type PaperChart = {
  filename: string;
  caption: string;
  svg: string;
};

export type PaperChartResult =
  | { ok: true; chart: PaperChart }
  | { ok: false; message: string };

type PaperMetrics = {
  closedTrades: number;
  totalPnl: number;
  netReturn: number;
  winRate: number;
  profitFactor: number;
  expectancy: number;
  maxDrawdown: number;
  finalEquity: number | null;
};

type PaperTrade = {
  symbol: string;
  pnl: number;
  rMultiple: number | null;
  maxFavorableR: number | null;
  maxAdverseR: number | null;
  givebackR: number | null;
  result: 'win' | 'loss' | 'breakeven' | null;
  closedAt: string | null;
};

type PaperSnapshot = {
  initialBalance: number | null;
  metrics: PaperMetrics;
  recentTrades: PaperTrade[];
};

type ExitReadiness = {
  label: string;
  current: number | null;
  required: number | null;
};

type ExecutionExitSnapshot = {
  trades: PaperTrade[];
  readiness: ExitReadiness[];
  labelCounts: {
    exitNow: number | null;
    hold: number | null;
    indifferent: number | null;
  };
  trainingReady: boolean | null;
};

const WIDTH = 1000;
const COLORS = {
  background: '#07111f',
  panel: '#101d2e',
  panelLight: '#15263a',
  grid: '#263a51',
  text: '#f0f6ff',
  muted: '#9eb0c5',
  cyan: '#25c2d9',
  green: '#35d07f',
  red: '#ff6474',
  amber: '#f4bc52',
  blue: '#5d8cff'
} as const;

function record(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function metric(value: unknown): number {
  return finite(value) ?? 0;
}

function xml(value: unknown): string {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

function shortSymbol(value: unknown): string {
  const clean = String(value ?? '—').replace(/[\u0000-\u001f\u007f]/g, '').trim();
  return (clean || '—').slice(0, 14);
}

function parseSnapshot(value: unknown): PaperSnapshot {
  const data = record(value);
  const rawMetrics = record(data.metrics);
  const rawTrades = Array.isArray(data.recentTrades) ? data.recentTrades : [];
  const trades = rawTrades.flatMap((item, index): Array<PaperTrade & { index: number; time: number | null }> => {
    const trade = record(item);
    const pnl = finite(trade.pnl);
    if (pnl === null) return [];
    const result = trade.result === 'win' || trade.result === 'loss' || trade.result === 'breakeven'
      ? trade.result
      : null;
    const closedAt = typeof trade.closedAt === 'string' && trade.closedAt.length > 0 ? trade.closedAt : null;
    const parsedTime = closedAt === null ? Number.NaN : Date.parse(closedAt);
    return [{
      symbol: shortSymbol(trade.symbol),
      pnl,
      rMultiple: finite(trade.rMultiple),
      maxFavorableR: finite(trade.maxFavorableR),
      maxAdverseR: finite(trade.maxAdverseR),
      givebackR: finite(trade.peakToExitGivebackR),
      result,
      closedAt,
      index,
      time: Number.isFinite(parsedTime) ? parsedTime : null
    }];
  });

  // /reports/paper currently returns newest-first. Valid timestamps are sorted
  // explicitly; timestamp-less records retain the API order after dated records.
  trades.sort((left, right) => {
    if (left.time !== null && right.time !== null) return left.time - right.time;
    if (left.time !== null) return -1;
    if (right.time !== null) return 1;
    return right.index - left.index;
  });

  return {
    initialBalance: finite(data.initialBalance),
    metrics: {
      closedTrades: Math.max(0, Math.trunc(metric(rawMetrics.closedTrades))),
      totalPnl: metric(rawMetrics.totalPnl),
      netReturn: metric(rawMetrics.netReturn),
      winRate: metric(rawMetrics.winRate),
      profitFactor: metric(rawMetrics.profitFactor),
      expectancy: metric(rawMetrics.expectancy),
      maxDrawdown: metric(rawMetrics.maxDrawdown),
      finalEquity: finite(rawMetrics.finalEquity)
    },
    recentTrades: trades.map(({ symbol, pnl, rMultiple, maxFavorableR, maxAdverseR, givebackR, result, closedAt }) => ({
      symbol,
      pnl,
      rMultiple,
      maxFavorableR,
      maxAdverseR,
      givebackR,
      result,
      closedAt
    }))
  };
}

function parseExecutionExitSnapshot(value: unknown): ExecutionExitSnapshot {
  const root = record(value);
  const execution = record(root.execution);
  const learning = record(root.learning);
  const exit = record(learning.exitLearning);
  const labels = record(exit.labels);
  const requirements = record(exit.trainingRequirements);
  const rawTrades = Array.isArray(execution.recentTrades) ? execution.recentTrades : [];
  const trades = rawTrades.flatMap((item): PaperTrade[] => {
    const trade = record(item);
    if (trade.source !== 'demo') return [];
    const rMultiple = finite(trade.rMultiple);
    const maxFavorableR = finite(trade.maxFavorableR);
    const maxAdverseR = finite(trade.maxAdverseR);
    const givebackR = finite(trade.peakToExitGivebackR);
    const pnl = finite(trade.pnl);
    if (rMultiple === null && maxFavorableR === null && maxAdverseR === null && givebackR === null && pnl === null) return [];
    const closedAt = typeof trade.closedAt === 'string' && trade.closedAt.length > 0 ? trade.closedAt : null;
    return [{
      symbol: shortSymbol(trade.symbol),
      pnl: pnl ?? 0,
      rMultiple,
      maxFavorableR,
      maxAdverseR,
      givebackR,
      result: trade.result === 'win' || trade.result === 'loss' || trade.result === 'breakeven'
        ? trade.result
        : null,
      closedAt
    }];
  });
  const count = (candidate: unknown): number | null => {
    const parsed = finite(candidate);
    return parsed !== null && parsed >= 0 ? parsed : null;
  };
  return {
    trades,
    readiness: [
      { label: 'مشاهده بالغ', current: count(exit.maturedObservations), required: count(requirements.maturedObservations) },
      { label: 'پوزیشن مستقل', current: count(exit.distinctMaturedPositions), required: count(requirements.distinctPositions) },
      { label: 'برچسب خروج بحرانی', current: count(labels.exitNow), required: count(requirements.exitNowLabels) },
      { label: 'برچسب ادامه دادن', current: count(labels.hold), required: count(requirements.holdLabels) }
    ],
    labelCounts: {
      exitNow: count(labels.exitNow),
      hold: count(labels.hold),
      indifferent: count(labels.indifferent)
    },
    trainingReady: typeof exit.trainingReady === 'boolean' ? exit.trainingReady : null
  };
}

const number = (value: number, digits = 2): string => new Intl.NumberFormat('en-US', {
  maximumFractionDigits: digits,
  minimumFractionDigits: digits
}).format(value);

const money = (value: number): string => `${value > 0 ? '+' : ''}${number(value)}`;
const percent = (value: number): string => `${number(value * 100, 2)}%`;

function svgFrame(title: string, description: string, height: number, body: string): string {
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${WIDTH}" height="${height}" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-labelledby="chart-title chart-description">`,
    `<title id="chart-title">${xml(title)}</title>`,
    `<desc id="chart-description">${xml(description)}</desc>`,
    '<defs>',
    '<linearGradient id="background" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#07111f"/><stop offset="1" stop-color="#0b1828"/></linearGradient>',
    '<linearGradient id="equity-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#25c2d9" stop-opacity=".34"/><stop offset="1" stop-color="#25c2d9" stop-opacity=".02"/></linearGradient>',
    '<linearGradient id="drawdown-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff6474" stop-opacity=".08"/><stop offset="1" stop-color="#ff6474" stop-opacity=".42"/></linearGradient>',
    '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="8" stdDeviation="12" flood-color="#000" flood-opacity=".22"/></filter>',
    '</defs>',
    `<rect width="${WIDTH}" height="${height}" fill="url(#background)"/>`,
    '<style>',
    'text{font-family:Tahoma,"Segoe UI",Arial,sans-serif;fill:#f0f6ff} .muted{fill:#9eb0c5} .label{font-size:16px}.value{font-size:27px;font-weight:700}.title{font-size:30px;font-weight:700}.subtitle{font-size:15px;fill:#9eb0c5}.ltr{direction:ltr;unicode-bidi:embed}.rtl{direction:rtl;unicode-bidi:embed}',
    '</style>',
    body,
    '</svg>'
  ].join('');
}

function header(title: string, subtitle: string): string {
  return [
    `<text x="950" y="58" text-anchor="end" class="title rtl">${xml(title)}</text>`,
    `<text x="950" y="88" text-anchor="end" class="subtitle rtl">${xml(subtitle)}</text>`,
    `<circle cx="57" cy="55" r="18" fill="${COLORS.cyan}" opacity=".18"/><circle cx="57" cy="55" r="8" fill="${COLORS.cyan}"/>`
  ].join('');
}

function card(x: number, y: number, width: number, label: string, value: string, color: string): string {
  return [
    `<rect x="${x}" y="${y}" width="${width}" height="112" rx="16" fill="${COLORS.panel}" stroke="${COLORS.grid}" filter="url(#shadow)"/>`,
    `<rect x="${x}" y="${y}" width="5" height="112" rx="3" fill="${color}"/>`,
    `<text x="${x + width - 22}" y="${y + 36}" text-anchor="end" class="label muted rtl">${xml(label)}</text>`,
    `<text x="${x + width - 22}" y="${y + 79}" text-anchor="end" class="value ltr" fill="${color}">${xml(value)}</text>`
  ].join('');
}

function buildPerformance(snapshot: PaperSnapshot): PaperChartResult {
  if (snapshot.metrics.closedTrades < 1) {
    return {
      ok: false,
      message: '📊 هنوز معاملهٔ بسته‌شدهٔ واقعی در حساب پیپر ثبت نشده است؛ نمودار عملکرد بدون دادهٔ ساختگی تولید نشد.'
    };
  }

  const metrics = snapshot.metrics;
  const trades = snapshot.recentTrades;
  const cardWidth = 282;
  const cardX = [50, 359, 668];
  const pnlColor = metrics.totalPnl >= 0 ? COLORS.green : COLORS.red;
  const rows = [
    card(cardX[0], 122, cardWidth, 'سود و زیان کل', money(metrics.totalPnl), pnlColor),
    card(cardX[1], 122, cardWidth, 'بازده خالص', percent(metrics.netReturn), metrics.netReturn >= 0 ? COLORS.green : COLORS.red),
    card(cardX[2], 122, cardWidth, 'نرخ برد', percent(metrics.winRate), COLORS.cyan),
    card(cardX[0], 252, cardWidth, 'Profit factor', number(metrics.profitFactor), COLORS.blue),
    card(cardX[1], 252, cardWidth, 'امید ریاضی هر معامله', money(metrics.expectancy), metrics.expectancy >= 0 ? COLORS.green : COLORS.red),
    card(cardX[2], 252, cardWidth, 'بیشترین افت کل', percent(metrics.maxDrawdown), COLORS.red)
  ];

  const plotX = 70;
  const plotY = 438;
  const plotWidth = 860;
  const plotHeight = 190;
  const zeroY = plotY + plotHeight / 2;
  const maxAbs = Math.max(1, ...trades.map((trade) => Math.abs(trade.pnl)));
  const gap = trades.length > 0 ? 8 : 0;
  const barWidth = trades.length > 0
    ? Math.min(64, Math.max(12, (plotWidth - gap * (trades.length - 1)) / trades.length))
    : 0;
  const usedWidth = trades.length * barWidth + Math.max(0, trades.length - 1) * gap;
  const startX = plotX + (plotWidth - usedWidth) / 2;
  const bars = trades.map((trade, index) => {
    const height = Math.max(trade.pnl === 0 ? 2 : 4, Math.abs(trade.pnl) / maxAbs * (plotHeight / 2 - 24));
    const x = startX + index * (barWidth + gap);
    const y = trade.pnl >= 0 ? zeroY - height : zeroY;
    const color = trade.pnl > 0 ? COLORS.green : trade.pnl < 0 ? COLORS.red : COLORS.amber;
    return [
      `<rect x="${x}" y="${y}" width="${barWidth}" height="${height}" rx="5" fill="${color}" opacity=".9"/>`,
      `<text x="${x + barWidth / 2}" y="${trade.pnl >= 0 ? y - 7 : y + height + 17}" text-anchor="middle" font-size="12" class="ltr">${xml(money(trade.pnl))}</text>`,
      `<text x="${x + barWidth / 2}" y="${plotY + plotHeight + 22}" text-anchor="middle" font-size="11" class="muted ltr">${xml(trade.symbol)}</text>`
    ].join('');
  }).join('');

  const recentPlot = trades.length > 0
    ? [
        `<text x="930" y="415" text-anchor="end" class="label rtl">سود و زیان ${trades.length} معاملهٔ اخیر</text>`,
        `<line x1="${plotX}" y1="${zeroY}" x2="${plotX + plotWidth}" y2="${zeroY}" stroke="${COLORS.grid}" stroke-width="2"/>`,
        bars
      ].join('')
    : '<text x="500" y="535" text-anchor="middle" class="muted rtl">جزئیات معاملات اخیر در پاسخ API موجود نیست؛ فقط معیارهای کل نمایش داده شده‌اند.</text>';

  const body = [
    header('عملکرد حساب پیپر', `${metrics.closedTrades} معاملهٔ بسته‌شده · دادهٔ واقعی /reports/paper`),
    ...rows,
    recentPlot,
    '<text x="50" y="688" class="subtitle ltr">Forex AI Trader · Paper account report</text>'
  ].join('');

  return {
    ok: true,
    chart: {
      filename: 'paper-performance.svg',
      caption: `📊 عملکرد واقعی پیپر — ${metrics.closedTrades} معاملهٔ بسته‌شده | PnL: ${money(metrics.totalPnl)} | بازده: ${percent(metrics.netReturn)}`,
      svg: svgFrame('عملکرد حساب پیپر', 'معیارهای کل حساب پیپر و سود و زیان معاملات اخیر موجود در API', 720, body)
    }
  };
}

type Point = { x: number; y: number };

function seriesPoints(values: number[], x: number, y: number, width: number, height: number): {
  points: Point[];
  minimum: number;
  maximum: number;
} {
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const padding = rawMax === rawMin ? Math.max(1, Math.abs(rawMax) * 0.005) : (rawMax - rawMin) * 0.12;
  const minimum = rawMin - padding;
  const maximum = rawMax + padding;
  const range = maximum - minimum;
  return {
    minimum,
    maximum,
    points: values.map((value, index) => ({
      x: x + (values.length === 1 ? width / 2 : index / (values.length - 1) * width),
      y: y + (maximum - value) / range * height
    }))
  };
}

function path(points: Point[]): string {
  return points.map((point, index) => `${index === 0 ? 'M' : 'L'}${number(point.x, 1)},${number(point.y, 1)}`).join(' ');
}

function dayLabel(value: string | null): string {
  if (!value) return 'بدون زمان';
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(value);
  return match ? `${match[2]}/${match[3]}` : 'بدون زمان';
}

function buildEquity(snapshot: PaperSnapshot): PaperChartResult {
  const trades = snapshot.recentTrades;
  if (trades.length < 1) {
    return {
      ok: false,
      message: '📈 جزئیات معاملهٔ بسته‌شده در گزارش فعلی پیپر موجود نیست؛ منحنی Equity/Drawdown بدون دادهٔ ساختگی تولید نشد.'
    };
  }

  const pnlSum = trades.reduce((sum, trade) => sum + trade.pnl, 0);
  let startingEquity: number | null = null;
  const initialBalance = snapshot.initialBalance;
  const completeHistory = snapshot.metrics.closedTrades === trades.length && initialBalance !== null;
  if (completeHistory && initialBalance !== null) {
    startingEquity = initialBalance;
    const reconstructedFinal = startingEquity + pnlSum;
    const tolerance = Math.max(0.01, Math.abs(reconstructedFinal) * 1e-9);
    if (
      snapshot.metrics.finalEquity !== null
      && Math.abs(reconstructedFinal - snapshot.metrics.finalEquity) > tolerance
    ) {
      return {
        ok: false,
        message: '📈 جمع PnL معاملات با موجودی ابتدا/انتهای گزارش پیپر سازگار نیست؛ برای جلوگیری از نمایش منحنی گمراه‌کننده، نمودار تولید نشد.'
      };
    }
  } else if (snapshot.metrics.finalEquity !== null) {
    // The report endpoint returns only a bounded recent window. When older
    // trades exist, anchor this visible segment to the reported final equity
    // instead of pretending it starts at the account's initial balance.
    startingEquity = snapshot.metrics.finalEquity - pnlSum;
  }
  if (startingEquity === null || !Number.isFinite(startingEquity)) {
    return {
      ok: false,
      message: '📈 موجودی نهایی معتبر در گزارش پیپر موجود نیست؛ برای جلوگیری از ساخت منحنی تخمینی، نمودار تولید نشد.'
    };
  }

  const equity = [startingEquity];
  for (const trade of trades) equity.push(equity[equity.length - 1]! + trade.pnl);
  const endingEquity = equity.at(-1)!;
  const peakEquity = Math.max(...equity);
  let highWater = equity[0]!;
  const drawdown = equity.map((value) => {
    highWater = Math.max(highWater, value);
    return highWater > 0 ? (highWater - value) / highWater : 0;
  });
  const localMaxDrawdown = Math.max(...drawdown);

  const chartX = 90;
  const chartWidth = 820;
  const equityY = 155;
  const equityHeight = 250;
  const equityPlot = seriesPoints(equity, chartX, equityY, chartWidth, equityHeight);
  const equityPath = path(equityPlot.points);
  const equityArea = `${equityPath} L${number(equityPlot.points.at(-1)!.x, 1)},${equityY + equityHeight} L${number(equityPlot.points[0]!.x, 1)},${equityY + equityHeight} Z`;

  const ddY = 505;
  const ddHeight = 118;
  const ddCeiling = Math.max(localMaxDrawdown, 0.001);
  const ddPoints = drawdown.map((value, index) => ({
    x: chartX + (drawdown.length === 1 ? chartWidth / 2 : index / (drawdown.length - 1) * chartWidth),
    y: ddY + value / ddCeiling * ddHeight
  }));
  const ddPath = path(ddPoints);
  const ddArea = `M${chartX},${ddY} ${ddPath.slice(1)} L${number(ddPoints.at(-1)!.x, 1)},${ddY} Z`;

  const grid = Array.from({ length: 5 }, (_, index) => {
    const y = equityY + index / 4 * equityHeight;
    const value = equityPlot.maximum - index / 4 * (equityPlot.maximum - equityPlot.minimum);
    return [
      `<line x1="${chartX}" y1="${y}" x2="${chartX + chartWidth}" y2="${y}" stroke="${COLORS.grid}" stroke-width="1"/>`,
      `<text x="${chartX - 13}" y="${y + 5}" text-anchor="end" class="subtitle ltr">${xml(number(value))}</text>`
    ].join('');
  }).join('');

  const dots = equityPlot.points.map((point, index) => (
    `<circle cx="${number(point.x, 1)}" cy="${number(point.y, 1)}" r="${index === equityPlot.points.length - 1 ? 5 : 3}" fill="${COLORS.cyan}"/>`
  )).join('');
  const firstDay = dayLabel(trades[0]?.closedAt ?? null);
  const lastDay = dayLabel(trades.at(-1)?.closedAt ?? null);

  const body = [
    header('Equity و Drawdown پیپر', `${trades.length} معاملهٔ بسته‌شدهٔ اخیر · منحنی همین بازه`),
    `<rect x="50" y="116" width="900" height="330" rx="18" fill="${COLORS.panel}" stroke="${COLORS.grid}"/>`,
    `<text x="925" y="145" text-anchor="end" class="label rtl">Equity واقعی بازه</text>`,
    `<text x="90" y="145" class="subtitle ltr">Start ${xml(number(startingEquity))} · Peak ${xml(number(peakEquity))} · End ${xml(number(endingEquity))}</text>`,
    grid,
    `<path d="${equityArea}" fill="url(#equity-fill)"/><path d="${equityPath}" fill="none" stroke="${COLORS.cyan}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>`,
    dots,
    `<text x="${chartX}" y="431" class="subtitle ltr">${xml(firstDay)}</text><text x="${chartX + chartWidth}" y="431" text-anchor="end" class="subtitle ltr">${xml(lastDay)}</text>`,
    `<rect x="50" y="470" width="900" height="190" rx="18" fill="${COLORS.panel}" stroke="${COLORS.grid}"/>`,
    `<text x="925" y="497" text-anchor="end" class="label rtl">افت از سقف در همین بازه</text>`,
    `<line x1="${chartX}" y1="${ddY}" x2="${chartX + chartWidth}" y2="${ddY}" stroke="${COLORS.grid}"/>`,
    `<path d="${ddArea}" fill="url(#drawdown-fill)"/><path d="${ddPath}" fill="none" stroke="${COLORS.red}" stroke-width="3" stroke-linejoin="round"/>`,
    `<text x="${chartX - 13}" y="${ddY + 5}" text-anchor="end" class="subtitle ltr">0%</text>`,
    `<text x="${chartX - 13}" y="${ddY + ddHeight}" text-anchor="end" class="subtitle ltr">${xml(percent(ddCeiling))}</text>`,
    `<text x="950" y="695" text-anchor="end" class="subtitle rtl">DD بازه: ${xml(percent(localMaxDrawdown))} · DD کل گزارش API: ${xml(percent(snapshot.metrics.maxDrawdown))}</text>`,
    '<text x="50" y="695" class="subtitle ltr">Scope: latest closed trades returned by API</text>'
  ].join('');

  return {
    ok: true,
    chart: {
      filename: 'paper-equity-drawdown.svg',
      caption: `📈 Equity و Drawdown واقعی برای ${trades.length} معاملهٔ بسته‌شدهٔ اخیر | DD بازه: ${percent(localMaxDrawdown)} | DD کل گزارش: ${percent(snapshot.metrics.maxDrawdown)}`,
      svg: svgFrame('Equity و Drawdown پیپر', 'منحنی موجودی و افت سرمایه برای معاملات اخیر موجود در پاسخ API', 730, body)
    }
  };
}

function buildOutcomes(snapshot: PaperSnapshot): PaperChartResult {
  const outcomes = snapshot.recentTrades.flatMap((trade) => trade.result === null ? [] : [trade.result]);
  if (outcomes.length < 1) {
    return {
      ok: false,
      message: '🎯 نتیجهٔ برد/باخت برای معاملات اخیر در گزارش پیپر موجود نیست؛ نمودار بدون حدس‌زدن از روی PnL تولید نشد.'
    };
  }

  const wins = outcomes.filter((result) => result === 'win').length;
  const losses = outcomes.filter((result) => result === 'loss').length;
  const breakeven = outcomes.filter((result) => result === 'breakeven').length;
  const total = outcomes.length;
  const segments = [
    { label: 'برد', count: wins, color: COLORS.green },
    { label: 'باخت', count: losses, color: COLORS.red },
    { label: 'سر‌به‌سر', count: breakeven, color: COLORS.amber }
  ];
  const radius = 118;
  const circumference = 2 * Math.PI * radius;
  let offset = 0;
  const arcs = segments.map((segment) => {
    const length = segment.count / total * circumference;
    if (length <= 0) return '';
    const arc = `<circle cx="295" cy="365" r="${radius}" fill="none" stroke="${segment.color}" stroke-width="48" stroke-dasharray="${number(length, 2)} ${number(circumference - length, 2)}" stroke-dashoffset="${number(-offset, 2)}" transform="rotate(-90 295 365)"/>`;
    offset += length;
    return arc;
  }).join('');

  const bars = segments.map((segment, index) => {
    const y = 250 + index * 115;
    const width = segment.count / total * 340;
    return [
      `<text x="895" y="${y}" text-anchor="end" class="label rtl">${segment.label}</text>`,
      `<text x="520" y="${y}" class="label ltr" fill="${segment.color}">${segment.count} · ${percent(segment.count / total)}</text>`,
      `<rect x="520" y="${y + 18}" width="340" height="24" rx="12" fill="${COLORS.panelLight}"/>`,
      `<rect x="520" y="${y + 18}" width="${number(width, 1)}" height="24" rx="12" fill="${segment.color}"/>`
    ].join('');
  }).join('');

  const body = [
    header('برد و باخت پیپر', `${total} معاملهٔ اخیر با نتیجهٔ ثبت‌شده · بدون استنباط از PnL`),
    `<rect x="50" y="125" width="900" height="500" rx="20" fill="${COLORS.panel}" stroke="${COLORS.grid}" filter="url(#shadow)"/>`,
    `<circle cx="295" cy="365" r="${radius}" fill="none" stroke="${COLORS.panelLight}" stroke-width="48"/>`,
    arcs,
    `<text x="295" y="355" text-anchor="middle" class="value ltr">${total}</text>`,
    '<text x="295" y="386" text-anchor="middle" class="subtitle rtl">معاملهٔ اخیر</text>',
    bars,
    `<text x="950" y="675" text-anchor="end" class="subtitle rtl">نرخ برد کل حساب در API: ${xml(percent(snapshot.metrics.winRate))}</text>`,
    '<text x="50" y="675" class="subtitle ltr">Outcomes: latest trades returned by API</text>'
  ].join('');

  return {
    ok: true,
    chart: {
      filename: 'paper-win-loss.svg',
      caption: `🎯 نتیجهٔ ${total} معاملهٔ واقعی اخیر — برد: ${wins} | باخت: ${losses} | سر‌به‌سر: ${breakeven}`,
      svg: svgFrame('برد و باخت پیپر', 'توزیع نتیجه معاملات اخیر موجود در پاسخ API', 710, body)
    }
  };
}

function buildRiskDistribution(snapshot: ExecutionExitSnapshot): PaperChartResult {
  const values = snapshot.trades.flatMap((trade) => trade.rMultiple === null ? [] : [trade.rMultiple]);
  if (!values.length) {
    return {
      ok: false,
      message: '📐 هنوز R نهایی معتبری برای معاملات MT5 Demo ثبت نشده است؛ نمودار توزیع بدون دادهٔ ساختگی تولید نشد.'
    };
  }
  const bins = [
    { label: '≤ -1R', count: values.filter((value) => value <= -1).length, color: COLORS.red },
    { label: '-1 .. -0.05R', count: values.filter((value) => value > -1 && value < -.05).length, color: COLORS.red },
    { label: '≈ 0R', count: values.filter((value) => value >= -.05 && value < .05).length, color: COLORS.amber },
    { label: '0.05 .. 1R', count: values.filter((value) => value >= .05 && value < 1).length, color: COLORS.green },
    { label: '≥ 1R', count: values.filter((value) => value >= 1).length, color: COLORS.green }
  ];
  const sorted = [...values].sort((left, right) => left - right);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2
    ? sorted[middle]!
    : (sorted[middle - 1]! + sorted[middle]!) / 2;
  const positive = values.filter((value) => value > .05).length / values.length;
  const maximum = Math.max(...bins.map((bin) => bin.count), 1);
  const plotX = 100;
  const plotY = 278;
  const plotWidth = 800;
  const plotHeight = 290;
  const slot = plotWidth / bins.length;
  const barWidth = 92;
  const grid = [0, .5, 1].map((guide) => {
    const y = plotY + plotHeight - guide * plotHeight;
    return [
      `<line x1="${plotX}" y1="${y}" x2="${plotX + plotWidth}" y2="${y}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="4 6"/>`,
      `<text x="${plotX - 14}" y="${y + 5}" text-anchor="end" class="subtitle ltr">${xml(number(maximum * guide, 0))}</text>`
    ].join('');
  }).join('');
  const bars = bins.map((bin, index) => {
    const x = plotX + slot * (index + .5) - barWidth / 2;
    const height = bin.count / maximum * plotHeight;
    return [
      `<rect x="${x}" y="${plotY + plotHeight - Math.max(3, height)}" width="${barWidth}" height="${Math.max(3, height)}" rx="10" fill="${bin.color}" opacity=".9"/>`,
      `<text x="${x + barWidth / 2}" y="${Math.max(plotY + 20, plotY + plotHeight - height - 10)}" text-anchor="middle" class="label ltr">${bin.count}</text>`,
      `<text x="${x + barWidth / 2}" y="${plotY + plotHeight + 29}" text-anchor="middle" class="subtitle ltr">${xml(bin.label)}</text>`
    ].join('');
  }).join('');
  const body = [
    header('توزیع R معاملات MT5 Demo', `${values.length} معاملهٔ اخیر با R ثبت‌شده · بازه‌های ثابت`),
    card(50, 112, 282, 'میانگین R', `${number(mean)}R`, mean >= 0 ? COLORS.green : COLORS.red),
    card(359, 112, 282, 'میانه R', `${number(median)}R`, median >= 0 ? COLORS.green : COLORS.red),
    card(668, 112, 282, 'سهم خروج مثبت', percent(positive), COLORS.cyan),
    `<rect x="50" y="246" width="900" height="380" rx="20" fill="${COLORS.panel}" stroke="${COLORS.grid}" filter="url(#shadow)"/>`,
    grid,
    bars,
    '<text x="50" y="668" class="subtitle ltr">Source: /execution/status · MT5 Demo recent trades</text>',
    '<text x="950" y="668" text-anchor="end" class="subtitle rtl">مقدار غایب صفر فرض نشده است</text>'
  ].join('');
  return {
    ok: true,
    chart: {
      filename: 'demo-r-distribution.svg',
      caption: `📐 توزیع R واقعی MT5 Demo — ${values.length} معامله | میانگین ${number(mean)}R | میانه ${number(median)}R`,
      svg: svgFrame('توزیع R معاملات MT5 Demo', 'هیستوگرام R معاملات اخیر ثبت‌شده در مسیر اجرای Demo', 700, body)
    }
  };
}

function buildExitProtection(snapshot: ExecutionExitSnapshot): PaperChartResult {
  const trades = snapshot.trades.filter((trade) => trade.rMultiple !== null && trade.maxFavorableR !== null);
  const hasReadiness = snapshot.readiness.some((item) => item.current !== null && item.required !== null);
  if (!trades.length && !hasReadiness) {
    return {
      ok: false,
      message: '🧠 هنوز دادهٔ MFE/R معامله یا شمارندهٔ آمادگی Exit در API موجود نیست؛ نمودار تریل بدون دادهٔ ساختگی تولید نشد.'
    };
  }
  const readinessY = [130, 177, 224, 271];
  const readinessRows = snapshot.readiness.map((item, index) => {
    const progress = item.current === null || item.required === null || item.required <= 0
      ? null
      : Math.min(1, item.current / item.required);
    const y = readinessY[index]!;
    const progressWidth = progress === null ? 0 : progress * 520;
    const color = progress !== null && progress >= 1 ? COLORS.green : COLORS.blue;
    return [
      `<text x="930" y="${y + 6}" text-anchor="end" class="label rtl">${xml(item.label)}</text>`,
      `<rect x="260" y="${y - 10}" width="520" height="18" rx="9" fill="${COLORS.panelLight}"/>`,
      progress === null ? '' : `<rect x="260" y="${y - 10}" width="${number(progressWidth, 1)}" height="18" rx="9" fill="${color}"/>`,
      `<text x="240" y="${y + 5}" text-anchor="end" class="subtitle ltr">${item.current === null ? '—' : number(item.current, 0)} / ${item.required === null ? '—' : number(item.required, 0)}</text>`
    ].join('');
  }).join('');

  const plotX = 100;
  const plotY = 390;
  const plotWidth = 800;
  const plotHeight = 270;
  const xMaximum = Math.max(1, ...trades.map((trade) => Math.max(0, trade.maxFavorableR!))) * 1.08;
  const yMinimum = Math.min(-1, ...trades.map((trade) => trade.rMultiple!)) * 1.08;
  const yMaximum = Math.max(1, xMaximum, ...trades.map((trade) => trade.rMultiple!)) * 1.08;
  const xAt = (value: number): number => plotX + Math.max(0, Math.min(xMaximum, value)) / xMaximum * plotWidth;
  const yAt = (value: number): number => plotY + (yMaximum - Math.max(yMinimum, Math.min(yMaximum, value))) / (yMaximum - yMinimum) * plotHeight;
  const diagonalMaximum = Math.min(xMaximum, yMaximum);
  const guides = [0, .5, 1].map((guide) => {
    const value = yMinimum + (yMaximum - yMinimum) * guide;
    const y = yAt(value);
    return [
      `<line x1="${plotX}" y1="${y}" x2="${plotX + plotWidth}" y2="${y}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="4 6"/>`,
      `<text x="${plotX - 13}" y="${y + 5}" text-anchor="end" class="subtitle ltr">${xml(number(value))}R</text>`
    ].join('');
  }).join('');
  const dots = trades.map((trade) => {
    const mfe = Math.max(0, trade.maxFavorableR!);
    const giveback = trade.givebackR ?? Math.max(0, mfe - trade.rMultiple!);
    const ratio = mfe > 0 ? Math.max(0, giveback) / mfe : 0;
    const critical = mfe >= .5 && trade.rMultiple! <= 0;
    const color = critical ? COLORS.red : ratio >= .5 ? COLORS.amber : COLORS.green;
    return `<circle cx="${number(xAt(mfe), 1)}" cy="${number(yAt(trade.rMultiple!), 1)}" r="${critical ? 9 : 7}" fill="${color}" stroke="${COLORS.background}" stroke-width="3"><title>${xml(`${trade.symbol} | MFE ${number(mfe)}R | exit ${number(trade.rMultiple!)}R | giveback ${number(giveback)}R`)}</title></circle>`;
  }).join('');
  const totalLabels = [snapshot.labelCounts.exitNow, snapshot.labelCounts.hold, snapshot.labelCounts.indifferent]
    .filter((value): value is number => value !== null)
    .reduce((sum, value) => sum + value, 0);
  const criticalCount = trades.filter((trade) => trade.maxFavorableR! >= .5 && trade.rMultiple! <= 0).length;
  const body = [
    header('آمادگی و کیفیت خروج/تریل', `${trades.length} معاملهٔ Demo با MFE و R · مدل Exit فقط Shadow`),
    `<rect x="50" y="108" width="900" height="205" rx="20" fill="${COLORS.panel}" stroke="${COLORS.grid}" filter="url(#shadow)"/>`,
    readinessRows,
    `<text x="50" y="340" class="subtitle ltr">labels: exit_now ${snapshot.labelCounts.exitNow ?? '—'} · hold ${snapshot.labelCounts.hold ?? '—'} · indifferent ${snapshot.labelCounts.indifferent ?? '—'} · total ${totalLabels}</text>`,
    `<text x="950" y="340" text-anchor="end" class="subtitle rtl">آمادگی حجم داده: ${snapshot.trainingReady === true ? 'عبور کرده؛ نیازمند OOS' : snapshot.trainingReady === false ? 'در حال جمع‌آوری' : 'نامشخص'}</text>`,
    `<rect x="50" y="365" width="900" height="355" rx="20" fill="${COLORS.panel}" stroke="${COLORS.grid}"/>`,
    `<text x="930" y="386" text-anchor="end" class="label rtl">MFE افقی · R نهایی عمودی</text>`,
    guides,
    `<line x1="${plotX}" y1="${yAt(0)}" x2="${plotX + plotWidth}" y2="${yAt(0)}" stroke="${COLORS.muted}" stroke-width="2"/>`,
    `<line x1="${xAt(0)}" y1="${yAt(0)}" x2="${xAt(diagonalMaximum)}" y2="${yAt(diagonalMaximum)}" stroke="#b88cff" stroke-width="2" stroke-dasharray="7 5"/>`,
    dots,
    `<text x="${plotX + plotWidth}" y="698" text-anchor="end" class="subtitle rtl">MFE (R) ← فرصت سود دیده‌شده</text>`,
    `<text x="50" y="758" class="subtitle ltr">Green: low giveback · Amber: giveback ≥ 50% MFE · Red: MFE ≥ 0.5R, final R ≤ 0</text>`,
    `<text x="950" y="758" text-anchor="end" class="subtitle rtl">خروج بحرانی اخیر: ${criticalCount}</text>`
  ].join('');
  return {
    ok: true,
    chart: {
      filename: 'demo-exit-trailing.svg',
      caption: `🧠 خروج و تریل MT5 Demo — ${trades.length} معامله قابل مقایسه | ${criticalCount} فرصت ≥0.5R با خروج غیرمثبت | دیتاست Exit: ${snapshot.trainingReady === true ? 'آماده تست OOS' : 'در حال جمع‌آوری'}`,
      svg: svgFrame('آمادگی و کیفیت خروج و تریل', 'پیشرفت حجم دیتاست Exit و مقایسه MFE با R نهایی معاملات Demo', 790, body)
    }
  };
}

export function buildPaperChart(kind: PaperChartKind, value: unknown): PaperChartResult {
  if (kind === 'risk' || kind === 'exit') {
    const execution = parseExecutionExitSnapshot(value);
    return kind === 'risk' ? buildRiskDistribution(execution) : buildExitProtection(execution);
  }
  const snapshot = parseSnapshot(value);
  if (kind === 'performance') return buildPerformance(snapshot);
  if (kind === 'equity') return buildEquity(snapshot);
  return buildOutcomes(snapshot);
}
