function pad(s, n) { return String(s).padEnd(n); }
function padS(s, n) { return String(s).padStart(n); }

var HOLD_MIN = 30;
var trades = db.trades.find(
  { strategy: 'unified_learning_canary', openedAt: { $exists: true }, entryPrice: { $gt: 0 }, stopLoss: { $gt: 0 } },
  { symbol: 1, direction: 1, entryPrice: 1, stopLoss: 1, openedAt: 1 }
).toArray();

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
  ).forEach(function (c) { bars[sym][c.timestamp.getTime()] = c; });
});

var paths = [];
trades.forEach(function (t) {
  var side = t.direction === 'buy' ? 1 : -1;
  var risk = Math.abs(t.entryPrice - t.stopLoss);
  if (!(risk > 0)) return;
  var start = Math.floor(t.openedAt.getTime() / 60000) * 60000;
  var series = [], seen = 0;
  for (var i = 0; i <= HOLD_MIN; i++) {
    var c = bars[t.symbol][start + i * 60000];
    if (!c) continue;
    seen++;
    var fR = (side > 0 ? (c.high - t.entryPrice) : (t.entryPrice - c.low)) / risk;
    var aR = (side > 0 ? (c.low - t.entryPrice) : (t.entryPrice - c.high)) / risk;
    var cR = (side > 0 ? (c.close - t.entryPrice) : (t.entryPrice - c.close)) / risk;
    series.push({ fR: fR, aR: aR, cR: cR });
  }
  if (seen < 10) return;
  paths.push({ sym: t.symbol, series: series });
});
print('replayed paths: ' + paths.length);

var COST = 0.11;

// stopMult widens/narrows the original stop; target is the take-profit in R of
// the ORIGINAL risk unit.  trail=null disables the trailing stop entirely.
function simulate(pol, filterSym) {
  var set = filterSym ? paths.filter(function (p) { return p.sym === filterSym; }) : paths;
  if (!set.length) return null;
  var total = 0, wins = 0;
  set.forEach(function (p) {
    var peak = 0, exitR = null;
    var stopAt = -pol.stopMult;
    for (var k = 0; k < p.series.length; k++) {
      var s = p.series[k];
      if (s.fR > peak) peak = s.fR;
      var floorR = stopAt;
      if (pol.trail && peak >= pol.trail.full) {
        var give = Math.max(pol.trail.minGive, peak * pol.trail.frac);
        floorR = Math.max(pol.trail.breakeven, peak - give);
      } else if (pol.trail && peak >= pol.trail.activate) {
        floorR = pol.trail.breakeven;
      }
      if (s.aR <= floorR) { exitR = floorR; break; }
      if (pol.target && s.fR >= pol.target) { exitR = pol.target; break; }
    }
    if (exitR === null) exitR = p.series[p.series.length - 1].cR;
    var net = exitR - COST;
    total += net;
    if (net > 0) wins++;
  });
  return { evR: total / set.length, win: wins / set.length, n: set.length };
}

print('');
print('===== TARGET SWEEP, no trailing, original 1R stop =====');
print(pad('target', 12) + padS('ALL evR', 11) + padS('ALL win%', 10) + padS('XAU evR', 11) + padS('XAU win%', 10) + padS('XAU n', 8));
print('-'.repeat(62));
[1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 0].forEach(function (tg) {
  var a = simulate({ stopMult: 1, target: tg || null, trail: null });
  var x = simulate({ stopMult: 1, target: tg || null, trail: null }, 'XAUUSD');
  print(pad(tg ? tg + 'R' : 'time exit', 12) + padS(a.evR.toFixed(4), 11) + padS((100 * a.win).toFixed(1), 10) +
    padS(x ? x.evR.toFixed(4) : '-', 11) + padS(x ? (100 * x.win).toFixed(1) : '-', 10) + padS(x ? x.n : 0, 8));
});

print('');
print('===== STOP WIDTH SWEEP (target 2R of original risk, no trailing) =====');
print(pad('stop', 12) + padS('ALL evR', 11) + padS('ALL win%', 10) + padS('XAU evR', 11) + padS('XAU win%', 10));
print('-'.repeat(54));
[0.75, 1.0, 1.25, 1.5, 2.0].forEach(function (sm) {
  var a = simulate({ stopMult: sm, target: 2, trail: null });
  var x = simulate({ stopMult: sm, target: 2, trail: null }, 'XAUUSD');
  print(pad(sm + 'R', 12) + padS(a.evR.toFixed(4), 11) + padS((100 * a.win).toFixed(1), 10) +
    padS(x ? x.evR.toFixed(4) : '-', 11) + padS(x ? (100 * x.win).toFixed(1) : '-', 10));
});

print('');
print('===== TRAILING VARIANTS (stop 1R, target 3R) =====');
print(pad('trail config', 34) + padS('ALL evR', 11) + padS('XAU evR', 11) + padS('XAU win%', 10));
print('-'.repeat(66));
var trails = [
  { name: 'none', t: null },
  { name: 'BE@1R only', t: { activate: 1.0, full: 99, minGive: 9, frac: .9, breakeven: .05 } },
  { name: 'BE@1.5R only', t: { activate: 1.5, full: 99, minGive: 9, frac: .9, breakeven: .05 } },
  { name: 'trail from 2R, give 0.75R', t: { activate: 1.5, full: 2.0, minGive: .75, frac: .35, breakeven: .05 } },
  { name: 'trail from 2R, give 1.00R', t: { activate: 1.5, full: 2.0, minGive: 1.0, frac: .40, breakeven: .05 } },
  { name: 'trail from 1R, give 0.45R (current)', t: { activate: .5, full: 1.0, minGive: .45, frac: .35, breakeven: .05 } }
];
trails.forEach(function (v) {
  var a = simulate({ stopMult: 1, target: 3, trail: v.t });
  var x = simulate({ stopMult: 1, target: 3, trail: v.t }, 'XAUUSD');
  print(pad(v.name, 34) + padS(a.evR.toFixed(4), 11) + padS(x ? x.evR.toFixed(4) : '-', 11) + padS(x ? (100 * x.win).toFixed(1) : '-', 10));
});

print('');
print('===== PER-SYMBOL, best simple policy (1R stop, 2R target, no trail) =====');
print(pad('symbol', 10) + padS('n', 7) + padS('evR', 11) + padS('win%', 9));
print('-'.repeat(37));
Object.keys(symbols).sort().forEach(function (s) {
  var r = simulate({ stopMult: 1, target: 2, trail: null }, s);
  if (r) print(pad(s, 10) + padS(r.n, 7) + padS(r.evR.toFixed(4), 11) + padS((100 * r.win).toFixed(1), 9));
});
