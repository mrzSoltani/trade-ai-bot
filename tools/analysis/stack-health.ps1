$ErrorActionPreference = 'Continue'
$root = 'C:\Users\Administrator\Desktop\projects\Trade 1.1.1'

Write-Output ('=== TIME ===')
Write-Output ('  UTC: ' + (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss') + '  (' + (Get-Date).ToUniversalTime().DayOfWeek + ')')

Write-Output ''
Write-Output '=== PORTS ==='
$ports = @{ 27017 = 'mongodb'; 4000 = 'api'; 3000 = 'dashboard'; 5001 = 'feature-engine';
            5002 = 'trading-engine'; 5003 = 'model-inference'; 5004 = 'backtest'; 5005 = 'rl-lab'; 5006 = 'model-training' }
foreach ($p in ($ports.Keys | Sort-Object)) {
  $ok = (Get-NetTCPConnection -State Listen -LocalPort $p -ErrorAction SilentlyContinue) -ne $null
  Write-Output ('  {0,-6} {1,-18} {2}' -f $p, $ports[$p], $(if ($ok) { 'LISTEN' } else { '*** DOWN ***' }))
}

Write-Output ''
Write-Output '=== PROCESSES ==='
foreach ($n in @('workers', 'workers-supervisor', 'api', 'telegram-bot', 'trading-engine')) {
  $f = Join-Path $root ('storage\runtime\' + $n + '.pid')
  if (Test-Path $f) {
    $v = (Get-Content $f -Raw).Trim()
    $alive = $null -ne (Get-Process -Id $v -ErrorAction SilentlyContinue)
    Write-Output ('  {0,-20} pid={1,-8} {2}' -f $n, $v, $(if ($alive) { 'alive' } else { '*** DEAD ***' }))
  } else {
    Write-Output ('  {0,-20} (no pid file)' -f $n)
  }
}
$mt5 = Get-Process terminal64 -ErrorAction SilentlyContinue
Write-Output ('  {0,-20} {1}' -f 'MT5 terminal', $(if ($mt5) { 'running pid=' + $mt5.Id } else { '*** NOT RUNNING ***' }))

Write-Output ''
Write-Output '=== MEMORY ==='
$os = Get-CimInstance Win32_OperatingSystem
Write-Output ('  {0:N2} GB free of {1:N2} GB' -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))

Write-Output ''
Write-Output '=== ACTIVE CONFIG ==='
Select-String -Path (Join-Path $root '.env') -Pattern '^(TRADE_SYMBOLS|UNIFIED_STOP_ATR_MULTIPLIER|UNIFIED_MARKET_TRAINING_INTERVAL_SECONDS|DEMO_PROFIT_PROTECTION_ACTIVATION_R|DEMO_PROFIT_PROTECTION_FULL_ACTIVATION_R|API_MAX_OLD_SPACE_MB|TRADING_MODE|LIVE_TRADING_ENABLED)=' |
  ForEach-Object { Write-Output ('  ' + $_.Line) }

Write-Output ''
Write-Output '=== TRADING ENGINE ==='
try {
  $t = Invoke-RestMethod -Uri 'http://127.0.0.1:5002/health' -TimeoutSec 20
  Write-Output ('  status=' + $t.status + '  mode=' + $t.tradingMode + '  autoTrade=' + $t.autoTradeEnabled +
    '  live=' + $t.liveTradingEnabled + '  mt5=' + $t.mt5Connection.status)
} catch { Write-Output ('  ERROR: ' + $_.Exception.Message) }

Write-Output ''
Write-Output '=== SUPERVISOR STATE ==='
$s = Join-Path $root 'storage\runtime\workers-supervisor.state.json'
if (Test-Path $s) {
  $j = Get-Content $s -Raw | ConvertFrom-Json
  Write-Output ('  status=' + $j.status + '  detail=' + $j.detail)
}
$e = Join-Path $root 'storage\logs\workers-supervisor.events.jsonl'
if (Test-Path $e) {
  Write-Output '  last events:'
  Get-Content $e -Tail 3 | ForEach-Object { Write-Output ('    ' + $_.Substring(0, [Math]::Min(170, $_.Length))) }
}
