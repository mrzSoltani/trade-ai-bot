# Analysis scripts

Diagnostics that measure realized behaviour from the live database rather than
from the model's own labels. They exist because a model scored against its own
assumptions can look fine while losing money, so every claim here is grounded in
replayed M1 price paths.

Run the `.js` files against the production database:

```
mongosh forex_ai_trader --quiet --file <script>
```

`stack-health.ps1` runs on the VPS with PowerShell.

> Complex `--eval` strings get mangled by SSH quoting. Copy the file over and use
> `--file`.

## What each one answers

| Script | Question |
|---|---|
| `replay-true-paths.js` | How far did trades actually run in 30 minutes, versus what the exit captured? |
| `exit-policy-sweep.js` | Which exit policy would have kept the most of that? |
| `stop-width-cost-sweep.js` | How much of each risk unit goes to spread, and does a wider stop pay? |
| `edge-vs-coinflip.js` | Do the model's entries beat a coin flip on the same bars? |
| `signal-selectivity.js` | Do higher-confidence signals perform better? |
| `market-probe.js` | Is the market open and is the pipeline producing decisions and trades? |
| `stack-health.ps1` | Are all services, MT5 and the supervisor healthy? |

## Findings as of 2026-09-13

Measured on 421 XAUUSD learning-canary trades replayed over their real M1 paths.

- **The exit was destroying winners.** Average true 30-minute MFE was 2.10R while
  the exit recorded 0.66R. Pushing trailing activation from 0.5R out to 1.5R is
  worth **+0.165R per trade** (t = 3.07, paired on identical paths).
- **Cost was structural.** A 0.75 ATR stop put 11-15% of every risk unit into
  spread. At 2.0 ATR that falls to ~5.5%, and expectancy moves from −0.16R to
  −0.06R.
- **No directional edge survives scrutiny.** Entries beat a coin flip by
  +0.058R ± 0.057 (t ≈ 1.0), filtering to the highest-confidence decile makes
  results *worse* (−0.29R vs −0.16R), and the apparent edge appears at exactly
  one stop width and vanishes at every other. That pattern is noise, not signal.

Re-run `edge-vs-coinflip.js` and `signal-selectivity.js` once a few hundred more
trades have accumulated under the current contract. If the lift over a coin flip
holds at multiple stop widths and grows with sample size, it is real; if it keeps
moving around, it is not.
