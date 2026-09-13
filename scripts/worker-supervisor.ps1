[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$WorkerExecutable,

  [Parameter(Mandatory = $true)]
  [string]$WorkerEntry,

  [Parameter(Mandatory = $true)]
  [string]$WorkerWorkingDirectory,

  [string]$WorkerLoader = '',
  [string]$ProjectRoot = '',

  [ValidateRange(128, 4096)]
  [int]$HeapMb = 512,

  [ValidateRange(1, 100)]
  [int]$MaximumRestarts = 5,

  [ValidateRange(1, 86400)]
  [int]$RestartWindowSeconds = 900,

  [ValidateRange(1, 86400)]
  [int]$StableRunSeconds = 600,

  [ValidatePattern('^\d+(?:,\d+)*$')]
  [string]$BackoffSchedule = '2,5,15,30,60',

  [ValidateRange(50, 10000)]
  [int]$PollMilliseconds = 500,

  [ValidateRange(2, 100)]
  [int]$RetainedLogPairs = 12,

  [ValidateNotNullOrEmpty()]
  [string]$ApiAgentStatusUri = 'http://127.0.0.1:4000/v1/agents/status',

  [ValidateRange(100, 10000)]
  [int]$WatchdogProbeTimeoutMilliseconds = 1500,

  [ValidateRange(100, 60000)]
  [int]$WatchdogProbeIntervalMilliseconds = 5000,

  [ValidateRange(1, 100)]
  [int]$ApiFailureThreshold = 3,

  [ValidateRange(2, 100)]
  [int]$WorkerHeartbeatFailureThreshold = 6,

  [ValidateRange(1, 3600)]
  [int]$WorkerHeartbeatStaleSeconds = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http -ErrorAction Stop

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
  $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot -ErrorAction Stop).Path
$WorkerExecutable = (Resolve-Path -LiteralPath $WorkerExecutable -ErrorAction Stop).Path
$WorkerEntry = (Resolve-Path -LiteralPath $WorkerEntry -ErrorAction Stop).Path
$WorkerWorkingDirectory = (Resolve-Path -LiteralPath $WorkerWorkingDirectory -ErrorAction Stop).Path
if ($WorkerLoader) {
  $WorkerLoader = (Resolve-Path -LiteralPath $WorkerLoader -ErrorAction Stop).Path
}

function Test-DescendantPath([string]$Candidate, [string]$Parent) {
  $normalizedParent = $Parent.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
  return (
    $Candidate.Equals($normalizedParent, [System.StringComparison]::OrdinalIgnoreCase) -or
    $Candidate.StartsWith($normalizedParent + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)
  )
}

if (-not (Test-DescendantPath -Candidate $WorkerEntry -Parent $ProjectRoot)) {
  throw 'WorkerEntry must stay inside ProjectRoot.'
}
if (-not (Test-DescendantPath -Candidate $WorkerWorkingDirectory -Parent $ProjectRoot)) {
  throw 'WorkerWorkingDirectory must stay inside ProjectRoot.'
}
if ($WorkerLoader -and -not (Test-DescendantPath -Candidate $WorkerLoader -Parent $ProjectRoot)) {
  throw 'WorkerLoader must stay inside ProjectRoot.'
}
if ([System.IO.Path]::GetFileName($WorkerExecutable) -notin @('node', 'node.exe')) {
  throw 'The managed Worker executable must be node.exe.'
}
$parsedApiAgentStatusUri = $null
if (-not [uri]::TryCreate($ApiAgentStatusUri, [System.UriKind]::Absolute, [ref]$parsedApiAgentStatusUri)) {
  throw 'ApiAgentStatusUri must be an absolute URI.'
}
if ($parsedApiAgentStatusUri.Scheme -notin @('http', 'https') -or -not $parsedApiAgentStatusUri.IsLoopback) {
  throw 'ApiAgentStatusUri must use HTTP(S) on the local loopback interface.'
}

$policyModule = Join-Path $PSScriptRoot 'worker-supervisor-policy.psm1'
Import-Module -Name $policyModule -Force -ErrorAction Stop

$runtimeDirectory = Join-Path $ProjectRoot 'storage\runtime'
$logsDirectory = Join-Path $ProjectRoot 'storage\logs'
New-Item -ItemType Directory -Force -Path $runtimeDirectory, $logsDirectory | Out-Null

$supervisorPidPath = Join-Path $runtimeDirectory 'workers-supervisor.pid'
$workerPidPath = Join-Path $runtimeDirectory 'workers.pid'
$workerInstancePath = Join-Path $runtimeDirectory 'workers.instance.json'
$stopPath = Join-Path $runtimeDirectory 'workers.stop'
$lockPath = Join-Path $runtimeDirectory 'workers-supervisor.lock'
$statePath = Join-Path $runtimeDirectory 'workers-supervisor.state.json'
$eventLogPath = Join-Path $logsDirectory 'workers-supervisor.events.jsonl'
$backoffSeconds = @($BackoffSchedule.Split(',') | ForEach-Object { [int]$_ })
$lockStream = $null
$currentWorker = $null
$currentWorkerStartedAt = $null
$currentOutLog = $null
$currentErrLog = $null
$launchCount = 0
$restartCount = 0
$crashTimes = @()
$lastExitCode = $null
$lastExitAt = $null
$lastRunDurationSeconds = $null
$lastExitReason = $null
$watchdogStatus = 'awaiting_probe'
$automationOperational = $false
$apiProbeHealthy = $null
$apiConsecutiveFailures = 0
$workerHeartbeatHealthy = $null
$workerHeartbeatConsecutiveFailures = 0
$workerHeartbeatFailureSince = $null
$lastApiProbeAt = $null
$lastApiSuccessAt = $null
$lastApiError = $null
$lastWorkerHeartbeatAt = $null
$lastWorkerHeartbeatPid = $null
$nextWatchdogProbeAt = [datetime]::UtcNow
$watchdogRequestedExitReason = $null
$httpClient = $null

function Write-AtomicText([string]$Path, [string]$Value) {
  $temporary = "$Path.$PID.$([guid]::NewGuid().ToString('N')).tmp"
  $backup = "$Path.$PID.$([guid]::NewGuid().ToString('N')).bak"
  [System.IO.File]::WriteAllText($temporary, $Value, [System.Text.UTF8Encoding]::new($false))
  try {
    for ($attempt = 0; $attempt -lt 6; $attempt += 1) {
      try {
        if (Test-Path -LiteralPath $Path) {
          # File.Replace preserves the old complete JSON/PID until the new
          # file becomes visible. Windows readers can briefly deny the rename,
          # so retry rather than terminating supervision on observability I/O.
          [System.IO.File]::Replace($temporary, $Path, $backup, $true)
          Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
        } else {
          [System.IO.File]::Move($temporary, $Path)
        }
        return
      } catch [System.IO.IOException] {
        if (-not (Test-Path -LiteralPath $temporary) -and (Test-Path -LiteralPath $Path)) { return }
        if ($attempt -ge 5) { throw }
      } catch [System.UnauthorizedAccessException] {
        if ($attempt -ge 5) { throw }
      }
      Start-Sleep -Milliseconds ([Math]::Min(400, 25 * [Math]::Pow(2, $attempt)))
    }
  } finally {
    Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
  }
}

function Remove-OwnedPidFile([string]$Path, [int]$ExpectedPid) {
  if (-not (Test-Path -LiteralPath $Path)) { return }
  $tracked = 0
  $text = (Get-Content -LiteralPath $Path -Raw -ErrorAction SilentlyContinue).Trim()
  if ([int]::TryParse($text, [ref]$tracked) -and $tracked -eq $ExpectedPid) {
    Remove-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
  }
}

function Write-SupervisorState {
  param(
    [Parameter(Mandatory = $true)]
    [string]$Status,
    [string]$Detail = '',
    [Nullable[datetime]]$NextRestartAt = $null
  )

  $workerPid = $null
  $workerStartedAt = $null
  if ($currentWorker -and -not $currentWorker.HasExited) {
    $workerPid = [int]$currentWorker.Id
    if ($currentWorkerStartedAt) { $workerStartedAt = $currentWorkerStartedAt.ToUniversalTime().ToString('o') }
  }
  $payload = [ordered]@{
    schemaVersion = 2
    service = 'workers'
    status = $Status
    # `processRunning` and `automationOperational` are intentionally separate.
    # A live Node process is not sufficient when its exact orchestrator
    # heartbeat cannot reach a healthy local API.
    operational = [bool]$automationOperational
    processRunning = $null -ne $workerPid
    automationOperational = [bool]$automationOperational
    detail = $Detail
    supervisorPid = $PID
    workerPid = $workerPid
    workerStartedAt = $workerStartedAt
    launchCount = $launchCount
    restartCount = $restartCount
    recentCrashCount = $crashTimes.Count
    maximumRestarts = $MaximumRestarts
    restartWindowSeconds = $RestartWindowSeconds
    stableRunSeconds = $StableRunSeconds
    backoffScheduleSeconds = @($backoffSeconds)
    lastExitCode = $lastExitCode
    lastExitReason = $lastExitReason
    lastExitAt = if ($lastExitAt) { $lastExitAt.ToUniversalTime().ToString('o') } else { $null }
    lastRunDurationSeconds = $lastRunDurationSeconds
    nextRestartAt = if ($null -ne $NextRestartAt) { ([datetime]$NextRestartAt).ToUniversalTime().ToString('o') } else { $null }
    stdoutLog = if ($currentOutLog) { [System.IO.Path]::GetFileName($currentOutLog) } else { $null }
    stderrLog = if ($currentErrLog) { [System.IO.Path]::GetFileName($currentErrLog) } else { $null }
    watchdog = [ordered]@{
      status = $watchdogStatus
      agentId = 'orchestrator'
      apiStatusUri = $parsedApiAgentStatusUri.AbsoluteUri
      apiProbeHealthy = $apiProbeHealthy
      apiConsecutiveFailures = $apiConsecutiveFailures
      apiFailureThreshold = $ApiFailureThreshold
      workerHeartbeatHealthy = $workerHeartbeatHealthy
      workerHeartbeatConsecutiveFailures = $workerHeartbeatConsecutiveFailures
      workerHeartbeatFailureThreshold = $WorkerHeartbeatFailureThreshold
      workerHeartbeatStaleSeconds = $WorkerHeartbeatStaleSeconds
      heartbeatFailureSince = if ($workerHeartbeatFailureSince) { $workerHeartbeatFailureSince.ToUniversalTime().ToString('o') } else { $null }
      lastApiProbeAt = if ($lastApiProbeAt) { $lastApiProbeAt.ToUniversalTime().ToString('o') } else { $null }
      lastApiSuccessAt = if ($lastApiSuccessAt) { $lastApiSuccessAt.ToUniversalTime().ToString('o') } else { $null }
      lastApiError = $lastApiError
      lastWorkerHeartbeatAt = $lastWorkerHeartbeatAt
      lastWorkerHeartbeatPid = $lastWorkerHeartbeatPid
      probeTimeoutMilliseconds = $WatchdogProbeTimeoutMilliseconds
      probeIntervalMilliseconds = $WatchdogProbeIntervalMilliseconds
    }
    updatedAt = [datetime]::UtcNow.ToString('o')
  }
  try {
    Write-AtomicText -Path $statePath -Value (($payload | ConvertTo-Json -Depth 5) + [Environment]::NewLine)
  } catch {
    # State is telemetry, not the ownership primitive. A dashboard read that
    # temporarily locks this file must never take down the Worker supervisor.
    Write-Warning "Worker supervisor state update was skipped after bounded retries: $($_.Exception.Message)"
  }
}

function Rotate-SupervisorEventLog {
  if (-not (Test-Path -LiteralPath $eventLogPath)) { return }
  if ((Get-Item -LiteralPath $eventLogPath).Length -lt 2MB) { return }
  $archiveOne = "$eventLogPath.1"
  $archiveTwo = "$eventLogPath.2"
  Remove-Item -LiteralPath $archiveTwo -Force -ErrorAction SilentlyContinue
  if (Test-Path -LiteralPath $archiveOne) {
    Move-Item -LiteralPath $archiveOne -Destination $archiveTwo -Force
  }
  Move-Item -LiteralPath $eventLogPath -Destination $archiveOne -Force
}

function Write-SupervisorEvent([string]$Event, [string]$Detail = '') {
  try {
    Rotate-SupervisorEventLog
    $payload = [ordered]@{
      at = [datetime]::UtcNow.ToString('o')
      event = $Event
      detail = $Detail
      supervisorPid = $PID
      workerPid = if ($currentWorker -and -not $currentWorker.HasExited) { [int]$currentWorker.Id } else { $null }
      launchCount = $launchCount
      restartCount = $restartCount
      lastExitCode = $lastExitCode
    }
    $line = $payload | ConvertTo-Json -Compress
    for ($attempt = 0; $attempt -lt 4; $attempt += 1) {
      try {
        Add-Content -LiteralPath $eventLogPath -Value $line -Encoding UTF8
        return
      } catch [System.IO.IOException] {
        if ($attempt -ge 3) { throw }
        Start-Sleep -Milliseconds (25 * [Math]::Pow(2, $attempt))
      } catch [System.UnauthorizedAccessException] {
        if ($attempt -ge 3) { throw }
        Start-Sleep -Milliseconds (25 * [Math]::Pow(2, $attempt))
      }
    }
  } catch {
    # Diagnostics are deliberately best effort. Restart/stop safety must not
    # depend on a log reader releasing its handle at exactly the right moment.
    Write-Warning "Worker supervisor event logging was skipped after bounded retries: $($_.Exception.Message)"
  }
}

function Get-JsonPropertyValue($Object, [string]$Name) {
  if ($null -eq $Object) { return $null }
  $property = $Object.PSObject.Properties[$Name]
  if ($null -eq $property) { return $null }
  return $property.Value
}

function Get-WatchdogHttpClient {
  if ($script:httpClient) { return $script:httpClient }
  $handler = [System.Net.Http.HttpClientHandler]::new()
  # Never route a loopback liveness check through a system proxy. A proxy
  # outage must not be interpreted as a Worker failure.
  $handler.UseProxy = $false
  $script:httpClient = [System.Net.Http.HttpClient]::new($handler, $true)
  $script:httpClient.Timeout = [timespan]::FromMilliseconds($WatchdogProbeTimeoutMilliseconds)
  return $script:httpClient
}

function Invoke-WorkerOperationalProbe([int]$ExpectedWorkerPid) {
  $client = Get-WatchdogHttpClient
  $response = $null
  try {
    # Keep the timeout over both headers and body. ResponseHeadersRead would
    # release HttpClient's timeout before a stalled response body is consumed.
    $response = $client.GetAsync($parsedApiAgentStatusUri).GetAwaiter().GetResult()
    if (-not $response.IsSuccessStatusCode) {
      throw "API_HTTP_$([int]$response.StatusCode)"
    }
    $json = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
    $envelope = $json | ConvertFrom-Json -ErrorAction Stop
    $success = Get-JsonPropertyValue -Object $envelope -Name 'success'
    $data = Get-JsonPropertyValue -Object $envelope -Name 'data'
    $body = if ($success -eq $true -and $null -ne $data) { $data } else { $envelope }
    $agentsProperty = $body.PSObject.Properties['agents']
    if ($null -eq $agentsProperty -or $null -eq $agentsProperty.Value) {
      throw 'API_AGENT_STATUS_CONTRACT_INVALID'
    }
    $agent = @($agentsProperty.Value | Where-Object { (Get-JsonPropertyValue -Object $_ -Name 'id') -eq 'orchestrator' } | Select-Object -First 1)
    if ($agent.Count -eq 0 -or $null -eq $agent[0]) {
      return [pscustomobject]@{
        ApiHealthy = $true
        WorkerHeartbeatHealthy = $false
        Reason = 'ORCHESTRATOR_HEARTBEAT_MISSING'
        HeartbeatAt = $null
        HeartbeatPid = $null
      }
    }
    $record = $agent[0]
    $heartbeatAlive = (Get-JsonPropertyValue -Object $record -Name 'heartbeatAlive') -eq $true
    $heartbeatState = [string](Get-JsonPropertyValue -Object $record -Name 'heartbeatState')
    $heartbeatAt = Get-JsonPropertyValue -Object $record -Name 'lastHeartbeatAt'
    $heartbeatPidValue = Get-JsonPropertyValue -Object $record -Name 'pid'
    $heartbeatPid = 0
    $pidMatches = [int]::TryParse([string]$heartbeatPidValue, [ref]$heartbeatPid) -and $heartbeatPid -eq $ExpectedWorkerPid
    $healthy = $heartbeatAlive -and $heartbeatState -eq 'alive' -and $pidMatches
    $reason = if (-not $heartbeatAlive -or $heartbeatState -ne 'alive') {
      'ORCHESTRATOR_HEARTBEAT_STALE'
    } elseif (-not $pidMatches) {
      'ORCHESTRATOR_PID_MISMATCH'
    } else {
      'OK'
    }
    return [pscustomobject]@{
      ApiHealthy = $true
      WorkerHeartbeatHealthy = $healthy
      Reason = $reason
      HeartbeatAt = if ($heartbeatAt) { [string]$heartbeatAt } else { $null }
      HeartbeatPid = if ($heartbeatPid -gt 0) { $heartbeatPid } else { $null }
    }
  } catch {
    return [pscustomobject]@{
      ApiHealthy = $false
      WorkerHeartbeatHealthy = $null
      Reason = ([string]$_.Exception.Message).Substring(0, [Math]::Min(300, ([string]$_.Exception.Message).Length))
      HeartbeatAt = $null
      HeartbeatPid = $null
    }
  } finally {
    if ($response) { $response.Dispose() }
  }
}

function Reset-WorkerWatchdogForLaunch {
  $script:watchdogStatus = 'awaiting_probe'
  $script:automationOperational = $false
  $script:apiProbeHealthy = $null
  $script:apiConsecutiveFailures = 0
  $script:workerHeartbeatHealthy = $null
  $script:workerHeartbeatConsecutiveFailures = 0
  $script:workerHeartbeatFailureSince = $null
  $script:lastApiError = $null
  $script:lastWorkerHeartbeatAt = $null
  $script:lastWorkerHeartbeatPid = $null
  $script:nextWatchdogProbeAt = [datetime]::UtcNow
}

function Stop-CurrentWorkerForStaleHeartbeat([string]$Reason) {
  if (-not $currentWorker -or $currentWorker.HasExited) { return }
  if (-not (Test-WorkerProcessOwnership -Process $currentWorker)) {
    Write-SupervisorState -Status 'blocked' -Detail 'Watchdog refused to terminate a child that failed exact ownership validation.'
    Write-SupervisorEvent -Event 'watchdog_ownership_blocked' -Detail "PID $($currentWorker.Id) failed ownership validation."
    throw "Watchdog refused to terminate unverified Worker PID $($currentWorker.Id)."
  }
  $script:watchdogRequestedExitReason = 'heartbeat_stale'
  $script:watchdogStatus = 'restarting_stale_heartbeat'
  $script:automationOperational = $false
  Write-SupervisorState -Status 'restarting' -Detail "API is healthy, but the exact Worker heartbeat stayed unhealthy; restarting the verified child ($Reason)."
  Write-SupervisorEvent -Event 'watchdog_restart_requested' -Detail "Verified Worker PID $($currentWorker.Id) heartbeat remained unhealthy: $Reason"
  Stop-Process -Id $currentWorker.Id -Force -ErrorAction Stop
  try { $currentWorker.WaitForExit(5000) | Out-Null } catch {}
}

function Invoke-WorkerLogRetention {
  foreach ($suffix in @('out', 'err')) {
    $files = @(
      Get-ChildItem -LiteralPath $logsDirectory -Filter "workers-supervised-*.$suffix.log" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending
    )
    foreach ($old in @($files | Select-Object -Skip $RetainedLogPairs)) {
      if (Test-DescendantPath -Candidate $old.FullName -Parent $logsDirectory) {
        Remove-Item -LiteralPath $old.FullName -Force -ErrorAction SilentlyContinue
      }
    }
  }
}

function ConvertTo-ArgumentLine([string[]]$Arguments) {
  return (($Arguments | ForEach-Object {
    $argument = [string]$_
    if ($argument -match '[\s"]') { '"' + $argument.Replace('"', '\"') + '"' } else { $argument }
  }) -join ' ')
}

function Test-WorkerProcessOwnership([System.Diagnostics.Process]$Process) {
  if (-not $Process -or $Process.HasExited -or $Process.ProcessName -ne 'node') { return $false }
  try {
    if ($Process.Path -and -not $Process.Path.Equals($WorkerExecutable, [System.StringComparison]::OrdinalIgnoreCase)) {
      return $false
    }
  } catch {
    # Command-line ownership below remains authoritative when Process.Path is unavailable.
  }
  try {
    $snapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$($Process.Id)" -ErrorAction Stop
    return (
      $snapshot -and
      $snapshot.CommandLine -and
      $snapshot.CommandLine.IndexOf($WorkerEntry, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
    )
  } catch {
    if (-not (Test-Path -LiteralPath $workerInstancePath)) { return $false }
    try {
      $instance = Get-Content -LiteralPath $workerInstancePath -Raw | ConvertFrom-Json
      $actualStart = $Process.StartTime.ToUniversalTime()
      $recordedStart = [datetime]::Parse([string]$instance.startedAt).ToUniversalTime()
      return (
        [int]$instance.pid -eq $Process.Id -and
        ([string]$instance.entry).Equals($WorkerEntry, [System.StringComparison]::OrdinalIgnoreCase) -and
        [Math]::Abs(($actualStart - $recordedStart).TotalSeconds) -le 2
      )
    } catch {
      return $false
    }
  }
}

function Find-ExistingWorkerProcess {
  if (Test-Path -LiteralPath $workerPidPath) {
    $trackedPid = 0
    $trackedText = (Get-Content -LiteralPath $workerPidPath -Raw -ErrorAction SilentlyContinue).Trim()
    if ([int]::TryParse($trackedText, [ref]$trackedPid) -and $trackedPid -gt 0) {
      $tracked = Get-Process -Id $trackedPid -ErrorAction SilentlyContinue
      if ($tracked -and (Test-WorkerProcessOwnership -Process $tracked)) {
        return $tracked
      }
      # Windows recycles the PID of a crashed Worker, so workers.pid can name a
      # live but unrelated process. Refusing to adopt it is right; treating it
      # as fatal is not, because the file never clears and every later launch
      # exits ownership_blocked. Discard the stale record and fall through to
      # discovery, which validates ownership itself.
      if ($tracked) {
        Write-SupervisorEvent -Event 'stale_worker_pid_discarded' `
          -Detail "workers.pid held PID $trackedPid, which is now an unrelated process."
      }
    }
    Remove-Item -LiteralPath $workerPidPath -Force -ErrorAction SilentlyContinue
  }

  try {
    $matches = @(
      Get-CimInstance Win32_Process -Filter "Name='node.exe'" -ErrorAction Stop |
        Where-Object {
          $_.CommandLine -and
          $_.CommandLine.IndexOf($WorkerEntry, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
        }
    )
    if ($matches.Count -gt 1) {
      throw "Multiple Worker processes match the configured entry ($($matches.Count)); refusing to supervise an ambiguous instance."
    }
    if ($matches.Count -eq 1) {
      $candidate = Get-Process -Id ([int]$matches[0].ProcessId) -ErrorAction Stop
      if (-not (Test-WorkerProcessOwnership -Process $candidate)) {
        throw "The discovered Worker PID $($candidate.Id) failed ownership validation."
      }
      Write-AtomicText -Path $workerPidPath -Value ([string]$candidate.Id)
      return $candidate
    }
  } catch {
    if ($_.Exception.Message -like 'Multiple Worker*' -or $_.Exception.Message -like 'The discovered Worker*') { throw }
    # With no tracked PID, a host that denies WMI cannot safely discover an
    # old untracked Worker. start-all normally gives every Worker a PID file.
  }
  return $null
}

function Write-WorkerInstance([System.Diagnostics.Process]$Process, [datetime]$StartedAt) {
  $payload = [ordered]@{
    schemaVersion = 1
    pid = [int]$Process.Id
    supervisorPid = $PID
    startedAt = $StartedAt.ToUniversalTime().ToString('o')
    executable = $WorkerExecutable
    entry = $WorkerEntry
  }
  Write-AtomicText -Path $workerInstancePath -Value (($payload | ConvertTo-Json) + [Environment]::NewLine)
}

function Start-WorkerProcess {
  $script:watchdogRequestedExitReason = $null
  Invoke-WorkerLogRetention
  $script:launchCount += 1
  if ($script:launchCount -gt 1) { $script:restartCount += 1 }
  $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
  $script:currentOutLog = Join-Path $logsDirectory "workers-supervised-$stamp-r$($script:restartCount).out.log"
  $script:currentErrLog = Join-Path $logsDirectory "workers-supervised-$stamp-r$($script:restartCount).err.log"
  $arguments = @("--max-old-space-size=$HeapMb")
  if ($WorkerLoader) { $arguments += $WorkerLoader }
  $arguments += $WorkerEntry
  $argumentLine = ConvertTo-ArgumentLine -Arguments $arguments
  $script:currentWorker = Start-Process -FilePath $WorkerExecutable -ArgumentList $argumentLine -WorkingDirectory $WorkerWorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $currentOutLog -RedirectStandardError $currentErrLog -PassThru
  $script:currentWorkerStartedAt = [datetime]::UtcNow
  try {
    # PID/instance files are ownership primitives, unlike state telemetry. If
    # either cannot be committed, terminate this exact child before retrying
    # so an untracked duplicate can never escape supervision.
    Write-AtomicText -Path $workerPidPath -Value ([string]$currentWorker.Id)
    Write-WorkerInstance -Process $currentWorker -StartedAt $currentWorkerStartedAt
  } catch {
    Stop-Process -Id $currentWorker.Id -Force -ErrorAction SilentlyContinue
    Remove-OwnedPidFile -Path $workerPidPath -ExpectedPid $currentWorker.Id
    Remove-Item -LiteralPath $workerInstancePath -Force -ErrorAction SilentlyContinue
    throw
  }
  Reset-WorkerWatchdogForLaunch
  Write-SupervisorState -Status 'running' -Detail 'Worker process is supervised; operational heartbeat confirmation is pending.'
  Write-SupervisorEvent -Event 'worker_started' -Detail "Worker launch $launchCount started."
}

function Stop-CurrentWorkerForIntentionalStop {
  if (-not $currentWorker -or $currentWorker.HasExited) { return }
  $script:automationOperational = $false
  $script:watchdogStatus = 'intentional_stop'
  Write-SupervisorState -Status 'stopping' -Detail 'Intentional stop marker detected; Worker will not be restarted.'
  Write-SupervisorEvent -Event 'intentional_stop' -Detail 'Stop marker detected.'
  Stop-Process -Id $currentWorker.Id -Force -ErrorAction SilentlyContinue
  try { $currentWorker.WaitForExit(5000) | Out-Null } catch {}
}

function Wait-Interruptible([int]$Seconds) {
  $deadline = [datetime]::UtcNow.AddSeconds($Seconds)
  while ([datetime]::UtcNow -lt $deadline) {
    if (Test-Path -LiteralPath $stopPath) { return $false }
    $remaining = [Math]::Max(1, [int][Math]::Ceiling(($deadline - [datetime]::UtcNow).TotalMilliseconds))
    Start-Sleep -Milliseconds ([Math]::Min($PollMilliseconds, $remaining))
  }
  return -not (Test-Path -LiteralPath $stopPath)
}

try {
  try {
    $lockStream = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
  } catch [System.IO.IOException] {
    # Do not use Write-Error here: ErrorActionPreference=Stop would bypass the
    # explicit duplicate-instance exit code and could reach outer telemetry.
    [Console]::Error.WriteLine('Another Worker supervisor already owns the workspace lock.')
    exit 73
  }

  Write-AtomicText -Path $supervisorPidPath -Value ([string]$PID)
  if (Test-Path -LiteralPath $stopPath) {
    Write-SupervisorState -Status 'stopped' -Detail 'Intentional stop marker was already present.'
    exit 0
  }

  try {
    $currentWorker = Find-ExistingWorkerProcess
  } catch {
    Write-SupervisorState -Status 'blocked' -Detail $_.Exception.Message
    Write-SupervisorEvent -Event 'ownership_blocked' -Detail $_.Exception.Message
    exit 74
  }

  if ($currentWorker) {
    $currentWorkerStartedAt = $currentWorker.StartTime.ToUniversalTime()
    Reset-WorkerWatchdogForLaunch
    Write-SupervisorState -Status 'running' -Detail 'An existing verified Worker process was adopted; operational heartbeat confirmation is pending.'
    Write-SupervisorEvent -Event 'worker_adopted' -Detail "Adopted verified Worker PID $($currentWorker.Id)."
  } else {
    Start-WorkerProcess
  }

  while ($true) {
    while ($currentWorker -and -not $currentWorker.HasExited) {
      if (Test-Path -LiteralPath $stopPath) {
        Stop-CurrentWorkerForIntentionalStop
        break
      }
      if ([datetime]::UtcNow -ge $nextWatchdogProbeAt) {
        $probeStartedAt = [datetime]::UtcNow
        $previousWatchdogStatus = $watchdogStatus
        $probe = Invoke-WorkerOperationalProbe -ExpectedWorkerPid ([int]$currentWorker.Id)
        $lastApiProbeAt = [datetime]::UtcNow
        $nextWatchdogProbeAt = $lastApiProbeAt.AddMilliseconds($WatchdogProbeIntervalMilliseconds)
        if (-not $probe.ApiHealthy) {
          # API saturation/unavailability makes the heartbeat view
          # untrustworthy. Explicitly degrade without killing the Worker;
          # restarting it here would add load to an already unhealthy API.
          $apiProbeHealthy = $false
          $apiConsecutiveFailures += 1
          $lastApiError = [string]$probe.Reason
          $workerHeartbeatHealthy = $null
          $workerHeartbeatConsecutiveFailures = 0
          $workerHeartbeatFailureSince = $null
          $automationOperational = $false
          if ($apiConsecutiveFailures -ge $ApiFailureThreshold) {
            $watchdogStatus = 'degraded_api'
            Write-SupervisorState -Status 'degraded_api' -Detail "Worker process is alive; local API probe failed $apiConsecutiveFailures consecutive times. Child restart is intentionally suppressed."
            if ($apiConsecutiveFailures -eq $ApiFailureThreshold) {
              Write-SupervisorEvent -Event 'api_degraded_no_restart' -Detail "Local API probe crossed the failure threshold: $lastApiError"
            }
          } else {
            $watchdogStatus = 'api_probe_suspect'
            Write-SupervisorState -Status 'running' -Detail "Worker process is alive; local API probe has a transient failure ($apiConsecutiveFailures/$ApiFailureThreshold)."
          }
        } else {
          $apiProbeHealthy = $true
          $apiConsecutiveFailures = 0
          $lastApiSuccessAt = $lastApiProbeAt
          $lastApiError = $null
          $lastWorkerHeartbeatAt = $probe.HeartbeatAt
          $lastWorkerHeartbeatPid = $probe.HeartbeatPid
          if ($probe.WorkerHeartbeatHealthy) {
            $workerHeartbeatHealthy = $true
            $workerHeartbeatConsecutiveFailures = 0
            $workerHeartbeatFailureSince = $null
            $watchdogStatus = 'healthy'
            $automationOperational = $true
            Write-SupervisorState -Status 'running' -Detail 'Worker process and exact orchestrator heartbeat are healthy.'
            if ($previousWatchdogStatus -notin @('healthy', 'awaiting_probe')) {
              Write-SupervisorEvent -Event 'watchdog_recovered' -Detail "Operational heartbeat recovered from $previousWatchdogStatus."
            }
          } else {
            $workerHeartbeatHealthy = $false
            $workerHeartbeatConsecutiveFailures += 1
            if (-not $workerHeartbeatFailureSince) { $workerHeartbeatFailureSince = $probeStartedAt }
            $automationOperational = $false
            $watchdogStatus = 'worker_heartbeat_suspect'
            $staleForSeconds = [Math]::Max(0, [Math]::Round(([datetime]::UtcNow - $workerHeartbeatFailureSince).TotalSeconds, 3))
            Write-SupervisorState -Status 'degraded_worker' -Detail "API is healthy, but the exact Worker heartbeat is unhealthy ($($probe.Reason)); confirmation $workerHeartbeatConsecutiveFailures/$WorkerHeartbeatFailureThreshold, sustained ${staleForSeconds}s/${WorkerHeartbeatStaleSeconds}s."
            if ($workerHeartbeatConsecutiveFailures -eq 1) {
              Write-SupervisorEvent -Event 'worker_heartbeat_suspect' -Detail "Exact orchestrator heartbeat is unhealthy: $($probe.Reason)"
            }
            if (
              $workerHeartbeatConsecutiveFailures -ge $WorkerHeartbeatFailureThreshold -and
              $staleForSeconds -ge $WorkerHeartbeatStaleSeconds
            ) {
              Stop-CurrentWorkerForStaleHeartbeat -Reason ([string]$probe.Reason)
              break
            }
          }
        }
      }
      Start-Sleep -Milliseconds $PollMilliseconds
      $currentWorker.Refresh()
    }

    if (Test-Path -LiteralPath $stopPath) {
      if ($currentWorker) {
        Remove-OwnedPidFile -Path $workerPidPath -ExpectedPid $currentWorker.Id
        Remove-Item -LiteralPath $workerInstancePath -Force -ErrorAction SilentlyContinue
      }
      Write-SupervisorState -Status 'stopped' -Detail 'Worker intentionally stopped; automatic restart is disabled until start-all clears the marker.'
      Write-SupervisorEvent -Event 'supervisor_stopped' -Detail 'Intentional stop completed.'
      exit 0
    }

    $exitedWorkerId = [int]$currentWorker.Id
    $lastExitCode = try {
      $reportedExitCode = $currentWorker.ExitCode
      if ($null -eq $reportedExitCode) { $null } else { [int]$reportedExitCode }
    } catch { $null }
    $lastExitAt = [datetime]::UtcNow
    $lastRunDurationSeconds = [Math]::Max(0, [Math]::Round(($lastExitAt - $currentWorkerStartedAt).TotalSeconds, 3))
    $lastExitReason = if ($watchdogRequestedExitReason) { $watchdogRequestedExitReason } else { 'process_exit' }
    $automationOperational = $false
    if ($watchdogStatus -ne 'restarting_stale_heartbeat') { $watchdogStatus = 'process_exited' }
    Remove-OwnedPidFile -Path $workerPidPath -ExpectedPid $exitedWorkerId
    Remove-Item -LiteralPath $workerInstancePath -Force -ErrorAction SilentlyContinue
    Write-SupervisorEvent -Event 'worker_exited' -Detail "Worker PID $exitedWorkerId exited after $lastRunDurationSeconds seconds (reason=$lastExitReason)."

    if ($lastRunDurationSeconds -ge $StableRunSeconds) {
      $crashTimes = @()
    }
    $decision = Get-WorkerRestartDecision -CrashTimes $crashTimes -Now $lastExitAt -WindowSeconds $RestartWindowSeconds -MaximumRestarts $MaximumRestarts -BackoffSeconds $backoffSeconds
    $crashTimes = @($decision.CrashTimes)
    if (-not $decision.Allowed) {
      $currentWorker = $null
      $currentWorkerStartedAt = $null
      Write-SupervisorState -Status 'exhausted' -Detail "Restart circuit opened after $($decision.RecentCrashCount) crashes inside $RestartWindowSeconds seconds. Manual start-all is required after the root cause is inspected."
      Write-SupervisorEvent -Event 'restart_exhausted' -Detail "Circuit opened after $($decision.RecentCrashCount) recent crashes."
      exit 75
    }

    $nextRestartAt = [datetime]::UtcNow.AddSeconds([int]$decision.DelaySeconds)
    $currentWorker = $null
    $currentWorkerStartedAt = $null
    $restartDetail = if ($lastExitReason -eq 'heartbeat_stale') {
      "Verified Worker heartbeat failure; bounded restart $($decision.RecentCrashCount) of $MaximumRestarts is scheduled."
    } else {
      "Unexpected Worker exit; bounded restart $($decision.RecentCrashCount) of $MaximumRestarts is scheduled."
    }
    Write-SupervisorState -Status 'backoff' -Detail $restartDetail -NextRestartAt $nextRestartAt
    Write-SupervisorEvent -Event 'restart_scheduled' -Detail "Restart in $($decision.DelaySeconds) seconds."
    if (-not (Wait-Interruptible -Seconds ([int]$decision.DelaySeconds))) { continue }

    try {
      Start-WorkerProcess
    } catch {
      $lastExitCode = $null
      $lastExitAt = [datetime]::UtcNow
      $lastRunDurationSeconds = 0
      Write-SupervisorEvent -Event 'worker_start_failed' -Detail $_.Exception.Message
      $currentWorker = [pscustomobject]@{ Id = 0; HasExited = $true; ExitCode = $null }
      $currentWorkerStartedAt = $lastExitAt
    }
  }
} catch {
  try {
    Write-SupervisorState -Status 'failed' -Detail $_.Exception.Message
    Write-SupervisorEvent -Event 'supervisor_failed' -Detail $_.Exception.Message
  } catch {}
  throw
} finally {
  if ($httpClient) { $httpClient.Dispose() }
  if ($lockStream) { $lockStream.Dispose() }
  Remove-OwnedPidFile -Path $supervisorPidPath -ExpectedPid $PID
}
