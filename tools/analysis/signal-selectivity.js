function pad(s, n) { return String(s).padEnd(n); }
function padS(s, n) { return String(s).padStart(n); }

var HOLD_MIN = 30, COST = 0.11;

var trades = db.trades.find(
  { strategy: 'unified_learning_canary', symbol: 'XAUUSD',
    'auditLineage.factorSnapshot.factors.confidence': { $exists: true },
    entryPrice: { $gt: 0 }, stopLoss: { $gt: 0 } },
  { direction: 1, entryPrice: 1, stopLoss: 1, openedAt: 1, 'auditLineage.factorSnapshot.factors': 1 }
).toArray();

var minTs = null, maxTs = null;
trades.forEach(function (t) {
  var ts = t.openedAt.getTime();
  if (minTs === null || ts < minTs) minTs = ts;
  if (maxTs === null || ts > maxTs) maxTs = ts;
});
var bars = {};
db.marketcandles.find(
  { symbol: 'XAUUSD', timeframe: 'M1', timestamp: { $gte: new Date(minTs - 120000), $lte: new Date(maxTs + (HOLD_MIN + 5) * 60000) } },
  { timestamp: 1, open: 1, high: 1, low: 1, close: 1 }
).forEach(function (c) { bars[c.timestamp.getTime()] = c; });

function walk(startMs, side, entry, risk) {
  var series = [], seen = 0;
  for (var i = 0; i <= HOLD_MIN; i++) {
    var c = bars[startMs + i * 60000];
    if (!c) continue;
    seen++;
    series.push({
      fR: (side > 0 ? (c.high - entry) : (entry - c.low)) / risk,
      aR: (side > 0 ? (c.low - entry) : (entry - c.high)) / risk,
      cR: (side > 0 ? (c.close - entry) : (entry - c.close)) / risk
    });
  }
  return seen >= 10 ? series : null;
}
function evaluate(series) {
  var peak = 0;
  for (var k = 0; k < series.length; k++) {
    var s = series[k];
    if (s.fR > peak) peak = s.fR;
    var floorR = -1;
    if (peak >= 1.50) floorR = Math.max(0.05, peak - Math.max(1.00, peak * 0.35));
    if (s.aR <= floorR) return floorR - COST;
    if (s.fR >= 2) return 2 - COST;
  }
  return series[series.length - 1].cR - COST;
}
function lcg(n) { return ((n * 1103515245 + 12345) >>> 16) & 0x7fff; }

// precompute both directions once per trade
var rows = [];
trades.forEach(function (t, idx) {
  var risk = Math.abs(t.entryPrice - t.stopLoss);
  if (!(risk > 0)) return;
  var start = Math.floor(t.openedAt.getTime() / 60000) * 60000;
  var modelSide = t.direction === 'buy' ? 1 : -1;
  var sLong = walk(start, 1, t.entryPrice, risk);
  var sShort = walk(start, -1, t.entryPrice, risk);
  if (!sLong || !sShort) return;
  rows.push({
    idx: idx,
    f: t.auditLineage.factorSnapshot.factors,
    evModel: evaluate(modelSide > 0 ? sLong : sShort),
    evLong: evaluate(sLong),
    evShort: evaluate(sShort)
  });
});
print('usable XAUUSD trades: ' + rows.length);

function stats(list, pick) {
  if (!list.length) return null;
  var vals = list.map(pick);
  var mean = vals.reduce(function (a, b) { return a + b; }, 0) / vals.length;
  var sd = Math.sqrt(vals.reduce(function (a, v) { return a + (v - mean) * (v - mean); }, 0) / vals.length);
  return { mean: mean, se: sd / Math.sqrt(vals.length), n: vals.length };
}
function coinMean(list) {
  var total = 0;
  for (var seed = 1; seed <= 24; seed++) {
    var s = 0;
    list.forEach(function (r) { s += ((lcg(r.idx * 7919 + seed * 104729) % 2) === 0) ? r.evLong : r.evShort; });
    total += s / list.length;
  }
  return total / 24;
}

var factors = ['confidence', 'edgeR', 'directionalMass', 'conditionalConfidence', 'liquidityCostR', 'evidenceReliability'];

factors.forEach(function (fname) {
  var withF = rows.filter(function (r) { return typeof r.f[fname] === 'number' && isFinite(r.f[fname]); });
  if (withF.length < 100) { print(''); print(fname + ': too few samples (' + withF.length + ')'); return; }
  withF.sort(function (a, b) { return a.f[fname] - b.f[fname]; });
  print('');
  print('===== ' + fname + ' =====');
  print(pad('quintile', 12) + padS('n', 6) + padS('range', 20) + padS('model EV', 11) + padS('SE', 9) + padS('coin EV', 10) + padS('lift', 9));
  print('-'.repeat(77));
  var q = Math.floor(withF.length / 5);
  for (var i = 0; i < 5; i++) {
    var slice = withF.slice(i * q, i === 4 ? withF.length : (i + 1) * q);
    var m = stats(slice, function (r) { return r.evModel; });
    var c = coinMean(slice);
    print(pad('Q' + (i + 1), 12) + padS(slice.length, 6) +
      padS(slice[0].f[fname].toFixed(3) + '..' + slice[slice.length - 1].f[fname].toFixed(3), 20) +
      padS(m.mean.toFixed(4), 11) + padS(m.se.toFixed(4), 9) + padS(c.toFixed(4), 10) +
      padS((m.mean - c >= 0 ? '+' : '') + (m.mean - c).toFixed(4), 9));
  }
});

print('');
print('===== TOP-DECILE FILTERS (would trading only these be profitable?) =====');
print(pad('filter', 34) + padS('n', 6) + padS('model EV', 11) + padS('SE', 9) + padS('coin EV', 10) + padS('lift', 9));
print('-'.repeat(79));
[['confidence', .10], ['confidence', .25], ['edgeR', .10], ['edgeR', .25],
 ['directionalMass', .10], ['directionalMass', .25], ['conditionalConfidence', .10]].forEach(function (spec) {
  var fname = spec[0], frac = spec[1];
  var withF = rows.filter(function (r) { return typeof r.f[fname] === 'number' && isFinite(r.f[fname]); });
  withF.sort(function (a, b) { return b.f[fname] - a.f[fname] });
  var top = withF.slice(0, Math.max(20, Math.floor(withF.length * frac)));
  var m = stats(top, function (r) { return r.evModel; });
  var c = coinMean(top);
  print(pad('top ' + (100 * frac) + '% by ' + fname, 34) + padS(top.length, 6) +
    padS(m.mean.toFixed(4), 11) + padS(m.se.toFixed(4), 9) + padS(c.toFixed(4), 10) +
    padS((m.mean - c >= 0 ? '+' : '') + (m.mean - c).toFixed(4), 9));
});

print('');
print('===== LOW-COST FILTER (trade only when spread is cheap relative to risk) =====');
var lc = rows.filter(function (r) { return typeof r.f.liquidityCostR === 'number'; });
lc.sort(function (a, b) { return a.f.liquidityCostR - b.f.liquidityCostR; });
[0.25, 0.5].forEach(function (frac) {
  var cheap = lc.slice(0, Math.floor(lc.length * frac));
  var m = stats(cheap, function (r) { return r.evModel; });
  var c = coinMean(cheap);
  print('  cheapest ' + (100 * frac) + '%  n=' + padS(cheap.length, 5) +
    '  modelEV=' + padS(m.mean.toFixed(4), 10) + ' SE=' + padS(m.se.toFixed(4), 9) +
    '  coinEV=' + padS(c.toFixed(4), 10) + '  lift=' + ((m.mean - c >= 0 ? '+' : '') + (m.mean - c).toFixed(4)));
});
