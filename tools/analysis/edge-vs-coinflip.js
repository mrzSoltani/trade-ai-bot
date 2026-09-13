function pad(s, n) { return String(s).padEnd(n); }
function padS(s, n) { return String(s).padStart(n); }

// The decisive question: do the model's entries beat a coin flip taken at the
// same moment, on the same symbol, with the same risk unit?  Everything else
// measured so far used the model's own labels, which share its assumptions.
// This compares realized 30-minute price paths only.

var HOLD_MIN = 30;
var COST = 0.11;

var trades = db.trades.find(
  { strategy: 'unified_learning_canary', symbol: 'XAUUSD', openedAt: { $exists: true }, entryPrice: { $gt: 0 }, stopLoss: { $gt: 0 } },
  { symbol: 1, direction: 1, entryPrice: 1, stopLoss: 1, openedAt: 1 }
).toArray();
print('XAUUSD canary trades: ' + trades.length);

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
print('M1 bars loaded: ' + Object.keys(bars).length);

// Walk one 30-minute path for a given entry time / direction / risk unit.
function walk(startMs, side, entryPrice, risk) {
  var series = [], seen = 0;
  for (var i = 0; i <= HOLD_MIN; i++) {
    var c = bars[startMs + i * 60000];
    if (!c) continue;
    seen++;
    series.push({
      fR: (side > 0 ? (c.high - entryPrice) : (entryPrice - c.low)) / risk,
      aR: (side > 0 ? (c.low - entryPrice) : (entryPrice - c.high)) / risk,
      cR: (side > 0 ? (c.close - entryPrice) : (entryPrice - c.close)) / risk
    });
  }
  return seen >= 10 ? series : null;
}

// Deployed exit policy: 1R stop, 2R target, protection pushed out past where
// it used to fire.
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

function summarize(name, results) {
  if (!results.length) { print('  ' + name + ': no samples'); return null; }
  var sum = 0, wins = 0, mfe2 = 0, mfe1 = 0;
  results.forEach(function (r) {
    sum += r.ev; if (r.ev > 0) wins++;
    if (r.mfe >= 2) mfe2++;
    if (r.mfe >= 1) mfe1++;
  });
  var mean = sum / results.length;
  var sd = Math.sqrt(results.reduce(function (a, r) { return a + (r.ev - mean) * (r.ev - mean); }, 0) / results.length);
  var se = sd / Math.sqrt(results.length);
  print(pad(name, 28) + padS(results.length, 7) + padS(mean.toFixed(4), 11) + padS(se.toFixed(4), 10) +
    padS((100 * wins / results.length).toFixed(1), 9) + padS((100 * mfe1 / results.length).toFixed(1), 10) +
    padS((100 * mfe2 / results.length).toFixed(1), 10));
  return { mean: mean, se: se, n: results.length };
}

function run(pickSide, label, seedOffset) {
  var out = [];
  trades.forEach(function (t, idx) {
    var risk = Math.abs(t.entryPrice - t.stopLoss);
    if (!(risk > 0)) return;
    var start = Math.floor(t.openedAt.getTime() / 60000) * 60000;
    var entryBar = bars[start];
    if (!entryBar) return;
    var side = pickSide(t, idx, seedOffset);
    var series = walk(start, side, t.entryPrice, risk);
    if (!series) return;
    var mfe = 0;
    series.forEach(function (s) { if (s.fR > mfe) mfe = s.fR; });
    out.push({ ev: evaluate(series), mfe: mfe });
  });
  return out;
}

// deterministic pseudo-random so the run is reproducible
function lcg(n) { return ((n * 1103515245 + 12345) >>> 16) & 0x7fff; }

print('');
print(pad('entry rule', 28) + padS('n', 7) + padS('EV R', 11) + padS('SE', 10) + padS('win%', 9) + padS('MFE>=1R', 10) + padS('MFE>=2R', 10));
print('-'.repeat(85));

var model  = run(function (t) { return t.direction === 'buy' ? 1 : -1; }, 'model direction', 0);
var invert = run(function (t) { return t.direction === 'buy' ? -1 : 1; }, 'inverted direction', 0);
var always = run(function () { return 1; }, 'always buy', 0);
var asell  = run(function () { return -1; }, 'always sell', 0);

var mStat = summarize('model direction', model);
summarize('inverted direction', invert);
summarize('always buy', always);
summarize('always sell', asell);

var coinStats = [];
for (var seed = 1; seed <= 12; seed++) {
  var coin = run(function (t, idx, s) { return (lcg(idx * 7919 + s * 104729) % 2) === 0 ? 1 : -1; }, 'coin', seed);
  var m = coin.reduce(function (a, r) { return a + r.ev; }, 0) / coin.length;
  coinStats.push(m);
}
coinStats.sort(function (a, b) { return a - b; });
var coinMean = coinStats.reduce(function (a, b) { return a + b; }, 0) / coinStats.length;
print('');
print('coin flip, 12 independent seeds:');
print('  mean EV   = ' + coinMean.toFixed(4) + ' R');
print('  range     = ' + coinStats[0].toFixed(4) + ' .. ' + coinStats[coinStats.length - 1].toFixed(4));
print('  model EV  = ' + (mStat ? mStat.mean.toFixed(4) : '?') + ' R');

if (mStat) {
  var better = coinStats.filter(function (c) { return c < mStat.mean; }).length;
  print('  model beats ' + better + ' of 12 coin-flip seeds');
  print('');
  print('  model minus coin = ' + (mStat.mean - coinMean).toFixed(4) + ' R per trade');
  print('  (model SE = ' + mStat.se.toFixed(4) + ')');
  print('');
  if (Math.abs(mStat.mean - coinMean) < mStat.se) {
    print('  VERDICT: the entries are indistinguishable from a coin flip.');
  } else if (mStat.mean > coinMean) {
    print('  VERDICT: the entries carry information beyond a coin flip.');
  } else {
    print('  VERDICT: the entries are WORSE than a coin flip.');
  }
}
