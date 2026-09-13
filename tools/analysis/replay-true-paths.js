function pad(s, n) { return String(s).padEnd(n); }
function padS(s, n) { return String(s).padStart(n); }

// Replays the true 30-minute M1 path of every canary trade so exit parameters
// can be chosen from the real distribution instead of from paths the current
// trailing stop already truncated.

var HOLD_MIN = 30;
var trades = db.trades.find(
  { strategy: 'unified_learning_canary', openedAt: { $exists: true }, entryPrice: { $gt: 0 }, stopLoss: { $gt: 0 } },
  { symbol: 1, direction: 1, entryPrice: 1, stopLoss: 1, openedAt: 1, rMultiple: 1, maxFavorableR: 1 }
).toArray();
print('canary trades: ' + trades.length);

// preload candles per symbol over the trade window
var symbols = {};
trades.forEach(function (t) { symbols[t.symbol] = 1; });
var minTs = null, maxTs = null;
trades.forEach(function (t) {
  var ts = t.openedAt.getTime();
  if (minTs === null || ts < minTs) minTs = ts;
  if (maxTs === null || ts > maxTs) maxTs = ts;
});

var bars = {};
Object.keys(symbols).forEach(function (sym) {
  bars[sym] = {};
  db.marketcandles.find(
    { symbol: sym, timeframe: 'M1', timestamp: { $gte: new Date(minTs - 120000), $lte: new Date(maxTs + (HOLD_MIN + 5) * 60000) } },
    { timestamp: 1, open: 1, high: 1, low: 1, close: 1 }
  ).forEach(function (c) {
    bars[sym][c.timestamp.getTime()] = c;
  });
  print('  ' + sym + ' bars loaded: ' + Object.keys(bars[sym]).length);
});

var paths = [];
var skipped = 0;
trades.forEach(function (t) {
  var side = t.direction === 'buy' ? 1 : -1;
  var risk = Math.abs(t.entryPrice - t.stopLoss);
  if (!(risk > 0)) { skipped++; return; }
  var start = Math.floor(t.openedAt.getTime() / 60000) * 60000;
  var mfe = 0, mae = 0, seen = 0;
  var barsTo1R = null, barsTo2R = null, hitStopAt = null;
  var series = [];
  for (var i = 0; i <= HOLD_MIN; i++) {
    var c = bars[t.symbol][start + i * 60000];
    if (!c) continue;
    seen++;
    var favor = side > 0 ? (c.high - t.entryPrice) : (t.entryPrice - c.low);
    var adverse = side > 0 ? (c.low - t.entryPrice) : (t.entryPrice - c.high);
    var fR = favor / risk, aR = adverse / risk;
    if (fR > mfe) mfe = fR;
    if (aR < mae) mae = aR;
    if (barsTo1R === null && fR >= 1) barsTo1R = i;
    if (barsTo2R === null && fR >= 2) barsTo2R = i;
    if (hitStopAt === null && aR <= -1) hitStopAt = i;
    series.push({ i: i, mfe: mfe, mae: mae, fR: fR, aR: aR });
  }
  if (seen < 10) { skipped++; return; }
  paths.push({ sym: t.symbol, side: side, mfe: mfe, mae: mae, barsTo1R: barsTo1R, barsTo2R: barsTo2R,
               hitStopAt: hitStopAt, series: series, actualR: t.rMultiple, obsMfe: t.maxFavorableR });
});
print('replayed: ' + paths.length + '  skipped: ' + skipped);

print('');
print('===== TRUE 30-MINUTE MFE DISTRIBUTION (vs what the current exit captured) =====');
[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0].forEach(function (th) {
  var c = paths.filter(function (p) { return p.mfe >= th; }).length;
  print('  true MFE >= ' + padS(th, 4) + 'R : ' + padS(c, 5) + ' / ' + paths.length + '  (' + padS((100 * c / paths.length).toFixed(1), 5) + '%)');
});
var avgTrueMfe = paths.reduce(function (s, p) { return s + p.mfe; }, 0) / paths.length;
var avgObsMfe = paths.reduce(function (s, p) { return s + (p.obsMfe || 0); }, 0) / paths.length;
print('  avg TRUE 30m MFE = ' + avgTrueMfe.toFixed(3) + 'R   vs recorded MFE under current exit = ' + avgObsMfe.toFixed(3) + 'R');

print('');
print('===== STOP-BEFORE-TARGET RACE (true paths) =====');
var t2 = paths.filter(function (p) { return p.barsTo2R !== null && (p.hitStopAt === null || p.barsTo2R < p.hitStopAt); }).length;
var t1 = paths.filter(function (p) { return p.barsTo1R !== null && (p.hitStopAt === null || p.barsTo1R < p.hitStopAt); }).length;
var st = paths.filter(function (p) { return p.hitStopAt !== null && (p.barsTo1R === null || p.hitStopAt < p.barsTo1R); }).length;
print('  reached 1R before stop: ' + padS(t1, 5) + '  (' + (100 * t1 / paths.length).toFixed(1) + '%)');
print('  reached 2R before stop: ' + padS(t2, 5) + '  (' + (100 * t2 / paths.length).toFixed(1) + '%)');
print('  hit stop before 1R    : ' + padS(st, 5) + '  (' + (100 * st / paths.length).toFixed(1) + '%)');

print('');
print('===== POLICY SWEEP on true paths (net R per trade, cost 0.11R applied) =====');
var COST = 0.11;

function simulate(policy) {
  var total = 0, wins = 0, n = 0;
  paths.forEach(function (p) {
    n++;
    var peak = 0, exitR = null;
    for (var k = 0; k < p.series.length; k++) {
      var s = p.series[k];
      if (s.fR > peak) peak = s.fR;
      // hard stop first (conservative: adverse checked before favorable within the bar)
      var floorR = null;
      if (peak >= policy.fullActivationR) {
        var give = Math.max(policy.minGiveback, peak * policy.givebackFraction);
        floorR = Math.max(policy.breakeven, peak - give);
      } else if (peak >= policy.activationR) {
        floorR = policy.breakeven;
      }
      if (floorR === null) {
        if (s.aR <= -1) { exitR = -1; break; }
      } else {
        if (s.aR <= floorR) { exitR = floorR; break; }
      }
      if (policy.target && s.fR >= policy.target) { exitR = policy.target; break; }
    }
    if (exitR === null) exitR = p.series.length ? p.series[p.series.length - 1].fR * 0 + p.series[p.series.length - 1].aR * 0 + lastClose(p) : 0;
    var net = exitR - COST;
    total += net;
    if (net > 0) wins++;
  });
  return { evR: total / n, win: wins / n, n: n };
}
function lastClose(p) {
  // approximate time-exit at the final replayed bar using its adverse/favorable midpoint
  var s = p.series[p.series.length - 1];
  return (s.fR + s.aR) / 2;
}

var policies = [
  { name: 'current (0.50/1.00/0.45/0.35)', activationR: .50, fullActivationR: 1.00, minGiveback: .45, givebackFraction: .35, breakeven: .05, target: 2 },
  { name: 'looser trail (0.75/1.25/0.60/0.40)', activationR: .75, fullActivationR: 1.25, minGiveback: .60, givebackFraction: .40, breakeven: .05, target: 2 },
  { name: 'tighter trail (0.50/1.00/0.25/0.25)', activationR: .50, fullActivationR: 1.00, minGiveback: .25, givebackFraction: .25, breakeven: .05, target: 2 },
  { name: 'no trail, pure 1R stop / 2R tp', activationR: 99, fullActivationR: 99, minGiveback: 9, givebackFraction: .9, breakeven: 0, target: 2 },
  { name: 'no trail, 1R stop / 1R tp', activationR: 99, fullActivationR: 99, minGiveback: 9, givebackFraction: .9, breakeven: 0, target: 1 },
  { name: 'no trail, 1R stop / 1.5R tp', activationR: 99, fullActivationR: 99, minGiveback: 9, givebackFraction: .9, breakeven: 0, target: 1.5 },
  { name: 'breakeven@1R only, 2R tp', activationR: 1.0, fullActivationR: 99, minGiveback: 9, givebackFraction: .9, breakeven: .05, target: 2 },
  { name: 'wide trail @1.5R (0.75/1.50/0.75/0.40)', activationR: .75, fullActivationR: 1.50, minGiveback: .75, givebackFraction: .40, breakeven: .05, target: 2 }
];
print(pad('policy', 40) + padS('EV R/trade', 13) + padS('win%', 9));
print('-'.repeat(62));
policies.forEach(function (p) {
  var r = simulate(p);
  print(pad(p.name, 40) + padS(r.evR.toFixed(4), 13) + padS((100 * r.win).toFixed(1), 9));
});
print('');
print('note: entries are the model\'s real entries, so this measures the EXIT policy only.');
print('      a positive number here means the exit stops destroying the entry, not that the entry has edge.');
