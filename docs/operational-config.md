# Operational configuration

`.env` holds credentials and is not in this repo, so the non-secret settings that
were changed deliberately are recorded here with the evidence behind each one.
If the VPS is ever rebuilt, these are the values that matter.

All of these were applied on 2026-09-11..13. The original file was copied to
`.env.backup-20260911` on the server before the first edit.

## Trading scope

| Key | Value | Why |
|---|---|---|
| `TRADE_SYMBOLS` | `XAUUSD` | Over 649 canary trades, XAUUSD ran at −0.041R while DJIUSD lost 0.371R per trade and GBPUSD 0.520R. DJIUSD produced 36% of all R lost from 12% of the trades. `MARKET_DATA_SYMBOLS` still covers all five, so data collection is unaffected. |
| `UNIFIED_STOP_ATR_MULTIPLIER` | `2.0` (was `0.75`) | The spread is a fixed price amount, so a narrow stop spends a larger share of each risk unit on cost. At 0.75 ATR that share was 11-15%; at 2.0 ATR it is ~5.5%, and replayed expectancy improves from −0.16R to −0.06R. The same multiplier drives the label contract, so the quality gate forces a clean retrain rather than scoring old artifacts against a new definition. |

## Exit policy

Replaying every canary trade over its real 30-minute M1 path showed winners
reaching 2.10R on average while the exit recorded 0.66R. The trail fired at 0.5R
of favourable movement and then gave back 0.45R, so it closed trades long before
the thesis resolved. Every trailing variant tested was worse than no trail at
all. These values push each branch out past where it was doing damage without
removing the machinery or its telemetry.

| Key | Value | Was |
|---|---|---|
| `DEMO_PROFIT_PROTECTION_ACTIVATION_R` | `1.50` | `0.50` |
| `DEMO_PROFIT_PROTECTION_FULL_ACTIVATION_R` | `10` | `1.00` |
| `DEMO_PROFIT_PROTECTION_MIN_TRAIL_GIVEBACK_R` | `1.00` | `0.45` |
| `DEMO_PROFIT_PROTECTION_MARKET_EXIT_GIVEBACK_R` | `2.00` | `0.55` |
| `DEMO_PROFIT_PROTECTION_EARLY_WARNING_R` | `1.40` | `0.35` |

Worth **+0.165R per trade**, paired across 421 identical XAUUSD paths, t = 3.07.

## Resources

| Key | Value | Why |
|---|---|---|
| `API_MAX_OLD_SPACE_MB` | `4096` (was `2048`) | The API died of a V8 heap OOM on 2026-09-10 and took the whole stack down with it. The host has 20 GB. |
| `UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS` | `21600` (was `1800`) | 708 rejected runs on one model type, retraining the same configuration on the same data every half hour. Besides the waste, it held memory almost continuously, which is why the neural challengers kept hitting `TRAINING_RESOURCE_GUARD` and deferring. At six hours they get a clear window. |

## Scheduled task

`ForexAiTrader-KeepAlive` runs `start-all.cmd` two minutes after boot and again
every 15 minutes. `start-all.cmd` skips anything already listening or already
owning its marker, so the repeat acts as a watchdog and brings back only what
actually died. Runs as Administrator under S4U, so no password is stored.

Created because the VPS rebooted on 2026-09-12 and the stack stayed down for 26
hours with nothing to restart it.
