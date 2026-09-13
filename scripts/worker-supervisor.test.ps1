[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$supervisor = Join-Path $PSScriptRoot 'worker-supervisor.ps1'
$policy = Join-Path $PSScriptRoot 'worker-supervisor-policy.psm1'
$node = (Get-Command node -ErrorAction Stop).Source
$powershell = (Get-Command powershell.exe -ErrorAction Stop).Source
$testRoots = [System.Collections.Generic.List[string]]::new()
$activeProcesses = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
$assertionCount = 0

function Assert-True([bool]$Condition, [string]$Message) {
  if (-not $Condition) { throw "ASSERTION FAILED: $Message" }
  $script:assertionCount += 1
}

function Assert-Equal($Actual, $Expected, [string]$Message) {
  if ($Actual -ne $Expected) {
    throw "ASSERTION FAILED: $Message (expected=$Expected, actual=$Actual)"
  }
  $script:assertionCount += 1
}

function Assert-PowerShellParses([string]$Path) {
  $tokens = $null
  $errors = $null
  [System.Management.Automation.Language.Parser]::ParseFile(
    (Resolve-Path -LiteralPath $Path),
    [ref]$tokens,
    [ref]$errors
  ) | Out-Null
  Assert-Equal -Actual $errors.Count -Expected 0 -Message "$Path must parse"
}

function New-IsolatedProject([string]$Name, [string]$WorkerBody) {
  $path = Join-Path ([System.IO.Path]::GetTempPath()) "forex-$Name-$PID-$([guid]::NewGuid().ToString('N'))"
  New-Item -ItemType Directory -Force -Path (Join-Path $path 'storage\runtime'), (Join-Path $path 'storage\logs'), (Join-Path $path 'apps\workers') | Out-Null
  Set-Content -LiteralPath (Join-Path $path 'apps\workers\worker.js') -Value $WorkerBody -Encoding UTF8
  $testRoots.Add($path)
  return $path
}

function ConvertTo-ArgumentLine([string[]]$Arguments) {
  return (($Arguments | ForEach-Object {
    $argument = [string]$_
    if ($argument -match '[\s"]') { '"' + $argument.Replace('"', '\"') + '"' } else { $argument }
  }) -join ' ')
}

function Get-SupervisorArguments(
  [string]$ProjectRoot,
  [int]$MaximumRestarts = 2,
  [string]$Backoff = '0,0',
  [string]$ApiStatusUri = 'http://127.0.0.1:4000/v1/agents/status',
  [int]$ApiFailures = 3,
  [int]$HeartbeatFailures = 6,
  [int]$HeartbeatStaleSeconds = 30
) {
  return @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $supervisor,
    '-ProjectRoot', $ProjectRoot,
    '-WorkerExecutable', $node,
    '-WorkerEntry', (Join-Path $ProjectRoot 'apps\workers\worker.js'),
    '-WorkerWorkingDirectory', (Join-Path $ProjectRoot 'apps\workers'),
    '-MaximumRestarts', [string]$MaximumRestarts,
    '-RestartWindowSeconds', '60',
    '-StableRunSeconds', '60',
    '-BackoffSchedule', $Backoff,
    '-PollMilliseconds', '50',
    '-RetainedLogPairs', '4',
    '-ApiAgentStatusUri', $ApiStatusUri,
    '-WatchdogProbeTimeoutMilliseconds', '250',
    '-WatchdogProbeIntervalMilliseconds', '100',
    '-ApiFailureThreshold', [string]$ApiFailures,
    '-WorkerHeartbeatFailureThreshold', [string]$HeartbeatFailures,
    '-WorkerHeartbeatStaleSeconds', [string]$HeartbeatStaleSeconds
  )
}

function Wait-ForJsonState([string]$Path, [string]$Status, [int]$Attempts = 100) {
  for ($attempt = 0; $attempt -lt $Attempts; $attempt += 1) {
    if (Test-Path -LiteralPath $Path) {
      try {
        $state = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
        if ($state.status -eq $Status) { return $state }
      } catch {}
    }
    Start-Sleep -Milliseconds 50
  }
  throw "Timed out waiting for supervisor state '$Status' at $Path"
}

function Wait-ForJsonStateMatching([string]$Path, [scriptblock]$Predicate, [string]$Description, [int]$Attempts = 200) {
  for ($attempt = 0; $attempt -lt $Attempts; $attempt += 1) {
    if (Test-Path -LiteralPath $Path) {
      try {
        $state = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
        if (& $Predicate $state) { return $state }
      } catch {}
    }
    Start-Sleep -Milliseconds 50
  }
  throw "Timed out waiting for supervisor state: $Description at $Path"
}

function Start-AgentApiStub([string]$ProjectRoot, [string]$Mode) {
  $modePath = Join-Path $ProjectRoot 'api-mode.txt'
  $portPath = Join-Path $ProjectRoot 'api-port.txt'
  $stubPath = Join-Path $ProjectRoot 'api-stub.js'
  Set-Content -LiteralPath $modePath -Value $Mode -Encoding ascii
  Set-Content -LiteralPath $stubPath -Encoding UTF8 -Value @'
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const root = process.argv[2];
const modePath = path.join(root, 'api-mode.txt');
const portPath = path.join(root, 'api-port.txt');
const runsPath = path.join(root, 'apps', 'workers', 'runs.txt');
const pidPath = path.join(root, 'storage', 'runtime', 'workers.pid');
const read = (file) => { try { return fs.readFileSync(file, 'utf8').trim(); } catch { return ''; } };
const server = http.createServer((request, response) => {
  if (request.url !== '/v1/agents/status') { response.statusCode = 404; response.end(); return; }
  const mode = read(modePath);
  if (mode === 'hang') return;
  if (mode === 'unhealthy') { response.statusCode = 503; response.end('busy'); return; }
  const runs = read(runsPath).split(/\r?\n/).filter(Boolean).length;
  const workerPid = Number(read(pidPath)) || null;
  const alive = mode === 'alive' || (mode === 'recover-after-restart' && runs >= 2);
  const now = new Date();
  const heartbeatAt = alive ? now.toISOString() : new Date(now.getTime() - 60000).toISOString();
  response.setHeader('content-type', 'application/json');
  response.end(JSON.stringify({ success: true, data: { generatedAt: now.toISOString(), agents: [{
    id: 'orchestrator', heartbeatAlive: alive, heartbeatState: alive ? 'alive' : 'stale',
    lastHeartbeatAt: heartbeatAt, pid: workerPid
  }] } }));
});
server.listen(0, '127.0.0.1', () => fs.writeFileSync(portPath, String(server.address().port)));
'@
  $stubOut = Join-Path $ProjectRoot 'api-stub.out.log'
  $stubErr = Join-Path $ProjectRoot 'api-stub.err.log'
  $stub = Start-Process -FilePath $node -ArgumentList (ConvertTo-ArgumentLine -Arguments @($stubPath, $ProjectRoot)) -WindowStyle Hidden -RedirectStandardOutput $stubOut -RedirectStandardError $stubErr -PassThru
  $activeProcesses.Add($stub)
  for ($attempt = 0; $attempt -lt 100 -and -not (Test-Path -LiteralPath $portPath); $attempt += 1) {
    if ($stub.HasExited) { throw "API stub exited before listening: $(Get-Content -LiteralPath $stubErr -Raw -ErrorAction SilentlyContinue)" }
    Start-Sleep -Milliseconds 50
    $stub.Refresh()
  }
  if (-not (Test-Path -LiteralPath $portPath)) { throw 'Timed out waiting for local API stub.' }
  $port = [int](Get-Content -LiteralPath $portPath -Raw)
  return [pscustomobject]@{ Process = $stub; Uri = "http://127.0.0.1:$port/v1/agents/status"; ModePath = $modePath }
}

try {
  Assert-PowerShellParses -Path $supervisor
  Assert-PowerShellParses -Path $policy
  Assert-PowerShellParses -Path (Join-Path $PSScriptRoot 'start-all.ps1')
  Assert-PowerShellParses -Path (Join-Path $PSScriptRoot 'stop-all.ps1')

  Import-Module -Name $policy -Force
  $now = [datetime]'2026-08-11T12:00:00Z'
  $first = Get-WorkerRestartDecision -CrashTimes @() -Now $now -MaximumRestarts 5 -BackoffSeconds @(2, 5, 15, 30, 60)
  Assert-True -Condition $first.Allowed -Message 'first transient crash must be restartable'
  Assert-Equal -Actual $first.DelaySeconds -Expected 2 -Message 'first crash uses first backoff'
  $fifth = Get-WorkerRestartDecision -CrashTimes @($now.AddSeconds(-4), $now.AddSeconds(-3), $now.AddSeconds(-2), $now.AddSeconds(-1)) -Now $now -MaximumRestarts 5 -BackoffSeconds @(2, 5, 15, 30, 60)
  Assert-True -Condition $fifth.Allowed -Message 'configured fifth restart must be allowed'
  Assert-Equal -Actual $fifth.DelaySeconds -Expected 60 -Message 'backoff must be capped at the final configured delay'
  $exhausted = Get-WorkerRestartDecision -CrashTimes @($now.AddSeconds(-5), $now.AddSeconds(-4), $now.AddSeconds(-3), $now.AddSeconds(-2), $now.AddSeconds(-1)) -Now $now -MaximumRestarts 5 -BackoffSeconds @(2, 5, 15, 30, 60)
  Assert-True -Condition (-not $exhausted.Allowed) -Message 'sixth rapid crash must open the circuit'
  $pruned = Get-WorkerRestartDecision -CrashTimes @($now.AddSeconds(-901)) -Now $now -WindowSeconds 900 -MaximumRestarts 5 -BackoffSeconds @(2, 5)
  Assert-Equal -Actual $pruned.RecentCrashCount -Expected 1 -Message 'crashes outside the rolling window must be pruned'

  $startText = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'start-all.ps1') -Raw
  $stopText = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'stop-all.ps1') -Raw
  Assert-True -Condition ($startText.Contains("Start-ManagedProcess -Name 'workers-supervisor'")) -Message 'start-all must launch the supervisor'
  Assert-True -Condition (-not $startText.Contains("Start-ManagedProcess -Name 'workers' -FilePath")) -Message 'start-all must not launch an unsupervised Worker'
  Assert-True -Condition ($startText.IndexOf("Remove-Item -LiteralPath `$workerStopMarker", [System.StringComparison]::Ordinal) -lt $startText.IndexOf("Start-ManagedProcess -Name 'workers-supervisor'", [System.StringComparison]::Ordinal)) -Message 'start-all must clear the intentional-stop marker before launching the supervisor'
  Assert-True -Condition ($stopText.IndexOf("'workers-supervisor'", [System.StringComparison]::Ordinal) -lt $stopText.IndexOf("'workers',", [System.StringComparison]::Ordinal)) -Message 'stop-all must stop the supervisor before the child'
  Assert-True -Condition ($stopText.IndexOf("workers.stop", [System.StringComparison]::Ordinal) -lt $stopText.IndexOf('foreach ($service in $services)', [System.StringComparison]::Ordinal)) -Message 'stop-all must persist the stop marker before stopping PIDs'
  Assert-True -Condition ($startText.Contains('WorkersOperationalReady')) -Message 'status must expose explicit Worker operational readiness'
  Assert-True -Condition ($startText.Contains('WorkersProcessRunning')) -Message 'status must expose Worker process liveness independently'
  Assert-True -Condition ($startText.Contains('WorkersAutomationOperational')) -Message 'status must expose automation operational health independently'
  Assert-True -Condition ($startText.Contains('WorkersWatchdogStatus')) -Message 'status must expose watchdog classification'
  Assert-True -Condition ($startText.Contains('WorkersApiConsecutiveFailures')) -Message 'status must expose API watchdog failures'
  Assert-True -Condition ($startText.Contains('WorkersApiLastError')) -Message 'status must expose the bounded API probe error'
  Assert-True -Condition ($startText.Contains('WorkersHeartbeatConsecutiveFailures')) -Message 'status must expose exact heartbeat watchdog failures'

  # Integration: a crashing dummy child gets exactly the configured number of
  # bounded restarts, leaves per-attempt logs/diagnostics, then opens a circuit.
  $crashRoot = New-IsolatedProject -Name 'worker-supervisor-crash' -WorkerBody @'
const fs = require('node:fs');
const path = require('node:path');
fs.appendFileSync(path.join(__dirname, 'runs.txt'), 'run\n');
process.exit(17);
'@
  $crashArguments = Get-SupervisorArguments -ProjectRoot $crashRoot -MaximumRestarts 2 -Backoff '0,0'
  $crashProcess = Start-Process -FilePath $powershell -ArgumentList (ConvertTo-ArgumentLine -Arguments $crashArguments) -WindowStyle Hidden -Wait -PassThru
  Assert-Equal -Actual $crashProcess.ExitCode -Expected 75 -Message 'rapid-crash exhaustion must use the circuit-open exit code'
  $crashState = Get-Content -LiteralPath (Join-Path $crashRoot 'storage\runtime\workers-supervisor.state.json') -Raw | ConvertFrom-Json
  Assert-Equal -Actual $crashState.status -Expected 'exhausted' -Message 'rapid crashes must persist exhausted state'
  Assert-Equal -Actual $crashState.restartCount -Expected 2 -Message 'restart count must be bounded'
  Assert-Equal -Actual @((Get-Content -LiteralPath (Join-Path $crashRoot 'apps\workers\runs.txt'))).Count -Expected 3 -Message 'initial run plus two restarts must execute'
  Assert-Equal -Actual @(Get-ChildItem -LiteralPath (Join-Path $crashRoot 'storage\logs') -Filter 'workers-supervised-*.err.log').Count -Expected 3 -Message 'each attempt must have a separate stderr log'
  Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $crashRoot 'storage\runtime\workers.pid'))) -Message 'dead child PID must be removed'
  Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $crashRoot 'storage\runtime\workers-supervisor.pid'))) -Message 'exited supervisor PID must be removed'
  $events = Get-Content -LiteralPath (Join-Path $crashRoot 'storage\logs\workers-supervisor.events.jsonl') -Raw
  Assert-True -Condition ($events.Contains('restart_exhausted')) -Message 'circuit opening must be recorded in diagnostic events'

  # Integration: a durable stop marker prevents a restart, and the exclusive
  # workspace lock rejects a second supervisor while the first is active.
  $stopRoot = New-IsolatedProject -Name 'worker-supervisor-stop' -WorkerBody @'
const fs = require('node:fs');
const path = require('node:path');
fs.appendFileSync(path.join(__dirname, 'runs.txt'), 'run\n');
setInterval(() => {}, 1000);
'@
  $stopArguments = Get-SupervisorArguments -ProjectRoot $stopRoot -MaximumRestarts 2 -Backoff '0,0'
  $supervisorOut = Join-Path $stopRoot 'supervisor.out.log'
  $supervisorErr = Join-Path $stopRoot 'supervisor.err.log'
  $stopProcess = Start-Process -FilePath $powershell -ArgumentList (ConvertTo-ArgumentLine -Arguments $stopArguments) -WindowStyle Hidden -RedirectStandardOutput $supervisorOut -RedirectStandardError $supervisorErr -PassThru
  $activeProcesses.Add($stopProcess)
  $runningState = Wait-ForJsonState -Path (Join-Path $stopRoot 'storage\runtime\workers-supervisor.state.json') -Status 'running'
  $workerPid = [int]$runningState.workerPid
  $trackedDummyWorker = Get-Process -Id $workerPid -ErrorAction SilentlyContinue
  Assert-True -Condition ([bool]$trackedDummyWorker) -Message 'dummy child must be alive before stop test'
  $activeProcesses.Add($trackedDummyWorker)

  $duplicateOut = Join-Path $stopRoot 'duplicate.out.log'
  $duplicateErr = Join-Path $stopRoot 'duplicate.err.log'
  $duplicate = Start-Process -FilePath $powershell -ArgumentList (ConvertTo-ArgumentLine -Arguments $stopArguments) -WindowStyle Hidden -RedirectStandardOutput $duplicateOut -RedirectStandardError $duplicateErr -Wait -PassThru
  Assert-Equal -Actual $duplicate.ExitCode -Expected 73 -Message 'a second supervisor must fail on the exclusive workspace lock'
  Assert-Equal -Actual @((Get-Content -LiteralPath (Join-Path $stopRoot 'apps\workers\runs.txt'))).Count -Expected 1 -Message 'duplicate supervisor must not launch another child'

  Set-Content -LiteralPath (Join-Path $stopRoot 'storage\runtime\workers.stop') -Value ([datetime]::UtcNow.ToString('o')) -Encoding ascii
  Assert-True -Condition $stopProcess.WaitForExit(10000) -Message 'supervisor must exit after an intentional stop marker'
  $stopProcess.Refresh()
  $stoppedState = Wait-ForJsonState -Path (Join-Path $stopRoot 'storage\runtime\workers-supervisor.state.json') -Status 'stopped'
  Assert-True -Condition (-not (Get-Process -Id $workerPid -ErrorAction SilentlyContinue)) -Message 'intentional stop must terminate the owned child'
  Assert-Equal -Actual @((Get-Content -LiteralPath (Join-Path $stopRoot 'apps\workers\runs.txt'))).Count -Expected 1 -Message 'intentional stop must never restart the child'

  # Integration: a slow/unresponsive API degrades operational readiness but
  # must never cause a blind Worker restart. This is the overload-safe branch.
  $apiDegradedRoot = New-IsolatedProject -Name 'worker-supervisor-api-degraded' -WorkerBody @'
const fs = require('node:fs');
const path = require('node:path');
fs.appendFileSync(path.join(__dirname, 'runs.txt'), 'run\n');
setInterval(() => {}, 1000);
'@
  $degradedApi = Start-AgentApiStub -ProjectRoot $apiDegradedRoot -Mode 'hang'
  $degradedArguments = Get-SupervisorArguments -ProjectRoot $apiDegradedRoot -MaximumRestarts 2 -Backoff '0,0' -ApiStatusUri $degradedApi.Uri -ApiFailures 2 -HeartbeatFailures 2 -HeartbeatStaleSeconds 1
  $degradedOut = Join-Path $apiDegradedRoot 'supervisor.out.log'
  $degradedErr = Join-Path $apiDegradedRoot 'supervisor.err.log'
  $degradedProcess = Start-Process -FilePath $powershell -ArgumentList (ConvertTo-ArgumentLine -Arguments $degradedArguments) -WindowStyle Hidden -RedirectStandardOutput $degradedOut -RedirectStandardError $degradedErr -PassThru
  $activeProcesses.Add($degradedProcess)
  $degradedStatePath = Join-Path $apiDegradedRoot 'storage\runtime\workers-supervisor.state.json'
  $degradedState = Wait-ForJsonStateMatching -Path $degradedStatePath -Description 'API degraded without child restart' -Predicate {
    param($state)
    $state.status -eq 'degraded_api' -and $state.watchdog.apiConsecutiveFailures -ge 2
  }
  $degradedWorkerPid = [int]$degradedState.workerPid
  $degradedWorker = Get-Process -Id $degradedWorkerPid -ErrorAction SilentlyContinue
  Assert-True -Condition ([bool]$degradedWorker) -Message 'Worker process must remain alive while API is degraded'
  $activeProcesses.Add($degradedWorker)
  Assert-True -Condition $degradedState.processRunning -Message 'state must distinguish the live process during API degradation'
  Assert-True -Condition (-not $degradedState.automationOperational) -Message 'API degradation must clear automation operational readiness'
  Assert-Equal -Actual $degradedState.watchdog.status -Expected 'degraded_api' -Message 'watchdog must report degraded_api'
  Assert-Equal -Actual $degradedState.restartCount -Expected 0 -Message 'API outage must not restart the Worker'
  Start-Sleep -Milliseconds 600
  $degradedLater = Get-Content -LiteralPath $degradedStatePath -Raw | ConvertFrom-Json
  Assert-Equal -Actual $degradedLater.restartCount -Expected 0 -Message 'repeated API timeouts must continue suppressing Worker restarts'
  Assert-Equal -Actual @((Get-Content -LiteralPath (Join-Path $apiDegradedRoot 'apps\workers\runs.txt'))).Count -Expected 1 -Message 'API saturation must leave exactly one child launch'
  Set-Content -LiteralPath (Join-Path $apiDegradedRoot 'storage\runtime\workers.stop') -Value ([datetime]::UtcNow.ToString('o')) -Encoding ascii
  Assert-True -Condition $degradedProcess.WaitForExit(10000) -Message 'API-degraded supervisor must honor intentional stop'

  # Integration: only a healthy API that repeatedly confirms the exact
  # orchestrator heartbeat is stale may recycle the verified child. The same
  # bounded circuit/backoff path is used, and the replacement must recover.
  $heartbeatRoot = New-IsolatedProject -Name 'worker-supervisor-heartbeat' -WorkerBody @'
const fs = require('node:fs');
const path = require('node:path');
fs.appendFileSync(path.join(__dirname, 'runs.txt'), 'run\n');
setInterval(() => {}, 1000);
'@
  $heartbeatApi = Start-AgentApiStub -ProjectRoot $heartbeatRoot -Mode 'recover-after-restart'
  $heartbeatArguments = Get-SupervisorArguments -ProjectRoot $heartbeatRoot -MaximumRestarts 2 -Backoff '0,0' -ApiStatusUri $heartbeatApi.Uri -ApiFailures 2 -HeartbeatFailures 2 -HeartbeatStaleSeconds 1
  $heartbeatOut = Join-Path $heartbeatRoot 'supervisor.out.log'
  $heartbeatErr = Join-Path $heartbeatRoot 'supervisor.err.log'
  $heartbeatProcess = Start-Process -FilePath $powershell -ArgumentList (ConvertTo-ArgumentLine -Arguments $heartbeatArguments) -WindowStyle Hidden -RedirectStandardOutput $heartbeatOut -RedirectStandardError $heartbeatErr -PassThru
  $activeProcesses.Add($heartbeatProcess)
  $heartbeatStatePath = Join-Path $heartbeatRoot 'storage\runtime\workers-supervisor.state.json'
  $suspectState = Wait-ForJsonStateMatching -Path $heartbeatStatePath -Description 'healthy API with stale Worker heartbeat' -Predicate {
    param($state)
    $state.status -eq 'degraded_worker' -and $state.watchdog.workerHeartbeatConsecutiveFailures -ge 1
  }
  $firstHeartbeatWorkerPid = [int]$suspectState.workerPid
  $firstHeartbeatWorker = Get-Process -Id $firstHeartbeatWorkerPid -ErrorAction SilentlyContinue
  if ($firstHeartbeatWorker) { $activeProcesses.Add($firstHeartbeatWorker) }
  $recoveredState = Wait-ForJsonStateMatching -Path $heartbeatStatePath -Description 'watchdog restart followed by exact heartbeat recovery' -Attempts 300 -Predicate {
    param($state)
    $state.status -eq 'running' -and $state.automationOperational -eq $true -and $state.restartCount -eq 1 -and $state.watchdog.status -eq 'healthy'
  }
  $replacementPid = [int]$recoveredState.workerPid
  $replacement = Get-Process -Id $replacementPid -ErrorAction SilentlyContinue
  Assert-True -Condition ([bool]$replacement) -Message 'replacement Worker must be alive after watchdog recovery'
  $activeProcesses.Add($replacement)
  Assert-True -Condition ($replacementPid -ne $firstHeartbeatWorkerPid) -Message 'watchdog recovery must replace the stale verified child'
  Assert-True -Condition (-not (Get-Process -Id $firstHeartbeatWorkerPid -ErrorAction SilentlyContinue)) -Message 'stale child must be terminated before replacement'
  Assert-Equal -Actual @((Get-Content -LiteralPath (Join-Path $heartbeatRoot 'apps\workers\runs.txt'))).Count -Expected 2 -Message 'one sustained heartbeat failure must cause exactly one bounded restart'
  Assert-Equal -Actual $recoveredState.lastExitReason -Expected 'heartbeat_stale' -Message 'state must retain the watchdog restart reason'
  Assert-True -Condition ((Get-Content -LiteralPath (Join-Path $heartbeatRoot 'storage\logs\workers-supervisor.events.jsonl') -Raw).Contains('watchdog_restart_requested')) -Message 'watchdog restart must be auditable'
  Set-Content -LiteralPath (Join-Path $heartbeatRoot 'storage\runtime\workers.stop') -Value ([datetime]::UtcNow.ToString('o')) -Encoding ascii
  Assert-True -Condition $heartbeatProcess.WaitForExit(10000) -Message 'recovered supervisor must honor intentional stop'

  Write-Host "Worker supervisor tests passed ($assertionCount assertions)."
} finally {
  foreach ($process in $activeProcesses) {
    if ($process -and -not $process.HasExited) {
      Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    }
  }
  foreach ($testRoot in $testRoots) {
    $resolvedTemp = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\')
    $resolvedTest = [System.IO.Path]::GetFullPath($testRoot)
    if ($resolvedTest.StartsWith($resolvedTemp + '\', [System.StringComparison]::OrdinalIgnoreCase) -and $resolvedTest.Contains('forex-worker-supervisor-')) {
      Remove-Item -LiteralPath $resolvedTest -Recurse -Force -ErrorAction SilentlyContinue
    }
  }
}
