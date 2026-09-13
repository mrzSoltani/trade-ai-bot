function pad(s, n) { return String(s).padEnd(n); }
function padS(s, n) { return String(s).padStart(n); }

// The earlier sweep held cost at a flat 0.11R while changing the stop width.
// That is wrong: the spread is a fixed price amount, so widening the risk unit
// shrinks cost measured in R. The model shows roughly +0.06R of edge over a
// coin flip while paying 0.11R of cost, so the width that minimises cost drag
// is the lever that decides whether that edge survives.

var HOLD_MIN = 30;

var trades = db.trades.find(
  { strategy: 'unified_learning_canary', symbol: 'XAUUSD', entryPrice: { $gt: 0 }, stopLoss: { $gt: 0 },
    'auditLineage.factorSnapshot.factors.liquidityCostR': { $exists: true } },
  { direction: 1, entryPrice: 1, stopLoss: 1, openedAt: 1, 'auditLineage.factorSnapshot.factors.liquidityCostR': 1 }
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

// price-space path, independent of any R unit
var paths = [];
trades.forEach(function (t, idx) {
  var baseRisk = Math.abs(t.entryPrice - t.stopLoss);
  if (!(baseRisk > 0)) return;
  var costR = t.auditLineage.factorSnapshot.factors.liquidityCostR;
  if (!(costR > 0)) return;
  var costPrice = costR * baseRisk;            // spread expressed in price
  var start = Math.floor(t.openedAt.getTime() / 60000) * 60000;
  var side = t.direction === 'buy' ? 1 : -1;
  var seq = [], seen = 0;
  for (var i = 0; i <= HOLD_MIN; i++) {
    var c = bars[start + i * 60000];
    if (!c) continue;
    seen++;
    seq.push({ hi: c.high, lo: c.low, cl: c.close });
  }
  if (seen < 10) return;
  paths.push({ idx: idx, side: side, entry: t.entryPrice, baseRisk: baseRisk, costPrice: costPrice, seq: seq });
});
print('XAUUSD paths: ' + paths.length);

function evalPath(p, side, widthMult, targetR) {
  var risk = p.baseRisk * widthMult;
  var costR = p.costPrice / risk;              // cost shrinks as the unit grows
  var peak = 0;
  for (var k = 0; k < p.seq.length; k++) {
    var b = p.seq[k];
    var fR = (side > 0 ? (b.hi - p.entry) : (p.entry - b.lo)) / risk;
    var aR = (side > 0 ? (b.lo - p.entry) : (p.entry - b.hi)) / risk;
    if (fR > peak) peak = fR;
    var floorR = -1;
    if (peak >= 1.50) floorR = Math.max(0.05, peak - Math.max(1.00, peak * 0.35));
    if (aR <= floorR) return floorR - costR;
    if (fR >= targetR) return targetR - costR;
  }
  var cR = (side > 0 ? (p.seq[p.seq.length - 1].cl - p.entry) : (p.entry - p.seq[p.seq.length - 1].cl)) / risk;
  return cR - costR;
}

function lcg(n) { return ((n * 1103515245 + 12345) >>> 16) & 0x7fff; }

function measure(widthMult, targetR) {
  var mv = [], lv = [], sv = [];
  paths.forEach(function (p) {
    mv.push(evalPath(p, p.side, widthMult, targetR));
    lv.push(evalPath(p, 1, widthMult, targetR));
    sv.push(evalPath(p, -1, widthMult, targetR));
  });
  var mean = mv.reduce(function (a, b) { return a + b; }, 0) / mv.length;
  var sd = Math.sqrt(mv.reduce(function (a, v) { return a + (v - mean) * (v - mean); }, 0) / mv.length);
  var se = sd / Math.sqrt(mv.length);
  var coinTotal = 0;
  for (var seed = 1; seed <= 24; seed++) {
    var s = 0;
    paths.forEach(function (p, i) { s += ((lcg(p.idx * 7919 + seed * 104729) % 2) === 0) ? lv[i] : sv[i]; });
    coinTotal += s / paths.length;
  }
  var coin = coinTotal / 24;
  var wins = mv.filter(function (v) { return v > 0; }).length;
  // account-level return per trade assumes risk stays a fixed % of equity, so a
  // wider stop means a smaller lot and R stays comparable across widths
  return { mean: mean, se: se, coin: coin, lift: mean - coin, win: wins / mv.length };
}

print('');
print('===== STOP WIDTH x TARGET, with cost correctly scaled =====');
print(pad('stop', 8) + pad('target', 9) + padS('avg costR', 11) + padS('model EV', 11) + padS('SE', 9) + padS('coin EV', 10) + padS('lift', 9) + padS('win%', 8));
print('-'.repeat(75));
[0.75, 1.0, 1.5, 2.0, 3.0, 4.0].forEach(function (w) {
  var avgCost = paths.reduce(function (a, p) { return a + p.costPrice / (p.baseRisk * w); }, 0) / paths.length;
  [1.5, 2.0, 3.0].forEach(function (tg) {
    var r = measure(w, tg);
    print(pad(w + 'R', 8) + pad(tg + 'R', 9) + padS(avgCost.toFixed(4), 11) +
      padS(r.mean.toFixed(4), 11) + padS(r.se.toFixed(4), 9) + padS(r.coin.toFixed(4), 10) +
      padS((r.lift >= 0 ? '+' : '') + r.lift.toFixed(4), 9) + padS((100 * r.win).toFixed(1), 8));
  });
});
