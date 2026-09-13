// Cheap probe: read the newest row of each stream via its index instead of
// counting, so this stays fast against a 36M-document tick collection.
function ageMin(d) { return d ? ((Date.now() - d.getTime()) / 60000) : null; }

var tick = db.marketticks.find({ symbol: 'XAUUSD' }, { timestamp: 1 }).sort({ timestamp: -1 }).limit(1).toArray()[0];
var dec = db.unifieddecisions.find({}, { createdAt: 1, action: 1, symbol: 1 }).sort({ createdAt: -1 }).limit(1).toArray()[0];
var tr = db.trades.find({}, { openedAt: 1 }).sort({ openedAt: -1 }).limit(1).toArray()[0];

var tickAge = ageMin(tick && tick.timestamp);
var decAge = ageMin(dec && dec.createdAt);
var trAge = ageMin(tr && tr.openedAt);

var parts = [];
parts.push('tick=' + (tickAge === null ? 'none' : tickAge.toFixed(1) + 'm'));
parts.push('decision=' + (decAge === null ? 'none' : decAge.toFixed(1) + 'm'));
parts.push('trade=' + (trAge === null ? 'none' : trAge.toFixed(1) + 'm'));

// market is flowing when ticks are less than 3 minutes old
if (tickAge !== null && tickAge < 3) {
  print('OPEN ' + parts.join(' '));
} else {
  print('CLOSED ' + parts.join(' '));
}

// surface any trade opened in the last 20 minutes so the new stop width can be checked
var cut = new Date(Date.now() - 20 * 60 * 1000);
db.trades.find({ openedAt: { $gte: cut } },
  { symbol: 1, direction: 1, entryPrice: 1, stopLoss: 1, takeProfit: 1, lot: 1, strategy: 1, openedAt: 1 })
  .sort({ openedAt: -1 }).limit(3).forEach(function (t) {
    var risk = Math.abs(t.entryPrice - t.stopLoss);
    var rr = t.takeProfit ? Math.abs(t.takeProfit - t.entryPrice) / risk : null;
    print('TRADE ' + t.openedAt.toISOString().slice(11, 19) + ' ' + t.symbol + ' ' + t.direction +
      ' stopDist=' + risk.toFixed(3) + ' RR=' + (rr ? rr.toFixed(2) : '?') + ' lot=' + t.lot + ' ' + t.strategy);
  });
