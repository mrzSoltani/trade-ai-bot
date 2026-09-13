[CmdletBinding()]
param(
  [switch]$Status,
  [switch]$FullResearch,
  [switch]$SkipAutomation
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$logsDirectory = Join-Path $root 'storage\logs'
$runtimeDirectory = Join-Path $root 'storage\runtime'
$node = (Get-Command node -ErrorAction Stop).Source
$powershell = (Get-Command powershell.exe -ErrorAction Stop).Source
$tsx = Join-Path $root 'node_modules\tsx\dist\cli.mjs'
$next = Join-Path $root 'apps\dashboard\node_modules\next\dist\bin\next'
$python = Join-Path $root '.venv312\Scripts\python.exe'
$caddy = Join-Path $root 'tools\caddy\caddy.exe'
$caddyConfig = Join-Path $root 'config\Caddyfile'
$workerSupervisor = Join-Path $root 'scripts\worker-supervisor.ps1'
$launchedManagedPids = @{}

New-Item -ItemType Directory -Force -Path $logsDirectory, $runtimeDirectory | Out-Null

function Get-DotEnvValue([string]$Name, [string]$Fallback = '') {
  $envPath = Join-Path $root '.env'
  if (-not (Test-Path -LiteralPath $envPath)) { return $Fallback }
  $prefix = "$Name="
  $line = Get-Content -LiteralPath $envPath |
    Where-Object { $_.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) } |
    Select-Object -Last 1
  if (-not $line) { return $Fallback }
  return $line.Substring($prefix.Length).Trim()
}

$lowMemoryMode = (Get-DotEnvValue 'LOW_MEMORY_MODE' 'true').ToLowerInvariant() -eq 'true'
$resourceProfile = Get-DotEnvValue 'RESOURCE_PROFILE' 'custom'
$serializeHeavyResearch = (Get-DotEnvValue 'SERIALIZE_HEAVY_RESEARCH' ([string]$lowMemoryMode)).ToLowerInvariant() -eq 'true'
$dashboardHttpsEnabled = (Get-DotEnvValue 'DASHBOARD_HTTPS_ENABLED' 'false').ToLowerInvariant() -eq 'true'
$dashboardPublicDomain = Get-DotEnvValue 'DASHBOARD_PUBLIC_DOMAIN'
$dashboardPublicIpv4 = Get-DotEnvValue 'DASHBOARD_PUBLIC_IPV4'
$dashboardBasicAuthUser = Get-DotEnvValue 'DASHBOARD_BASIC_AUTH_USER'
$dashboardBasicAuthHash = Get-DotEnvValue 'DASHBOARD_BASIC_AUTH_HASH'
$apiHeapMb = 384
$configuredApiHeapMb = 0
if ([int]::TryParse((Get-DotEnvValue 'API_MAX_OLD_SPACE_MB' '384'), [ref]$configuredApiHeapMb)) {
  $apiHeapMb = [Math]::Max(128, [Math]::Min(2048, $configuredApiHeapMb))
}
$workersHeapMb = 512
$configuredWorkersHeapMb = 0
if ([int]::TryParse((Get-DotEnvValue 'WORKERS_MAX_OLD_SPACE_MB' '512'), [ref]$configuredWorkersHeapMb)) {
  $workersHeapMb = [Math]::Max(128, [Math]::Min(2048, $configuredWorkersHeapMb))
}

# Native BLAS/OpenMP libraries read these variables once, during import. Set
# the cap in the parent launcher so every Python child receives it before
# NumPy, LightGBM, Stable-Baselines or PyTorch can create a large thread pool.
$logicalCpuCount = [Math]::Max(1, [Environment]::ProcessorCount)
$safeScientificThreadMaximum = [Math]::Max(1, [int][Math]::Floor($logicalCpuCount / 2))
$configuredScientificThreads = 2
$parsedScientificThreads = 0
if ([int]::TryParse((Get-DotEnvValue 'SCIENTIFIC_CPU_THREADS' '2'), [ref]$parsedScientificThreads)) {
  $configuredScientificThreads = $parsedScientificThreads
}
$scientificCpuThreads = [Math]::Max(1, [Math]::Min($safeScientificThreadMaximum, $configuredScientificThreads))
$configuredTorchInteropThreads = 1
$parsedTorchInteropThreads = 0
if ([int]::TryParse((Get-DotEnvValue 'TORCH_NUM_INTEROP_THREADS' '1'), [ref]$parsedTorchInteropThreads)) {
  $configuredTorchInteropThreads = $parsedTorchInteropThreads
}
$torchInteropThreads = [Math]::Max(1, [Math]::Min($scientificCpuThreads, $configuredTorchInteropThreads))
foreach ($threadVariable in @(
  'OMP_NUM_THREADS',
  'MKL_NUM_THREADS',
  'OPENBLAS_NUM_THREADS',
  'NUMEXPR_NUM_THREADS',
  'VECLIB_MAXIMUM_THREADS',
  'BLIS_NUM_THREADS',
  'TORCH_NUM_THREADS'
)) {
  Set-Item -Path "Env:$threadVariable" -Value ([string]$scientificCpuThreads)
}
$env:TORCH_NUM_INTEROP_THREADS = [string]$torchInteropThreads

function Test-ListeningPort([int]$Port) {
  $client = [System.Net.Sockets.TcpClient]::new()
  try {
    $connect = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
    if (-not $connect.AsyncWaitHandle.WaitOne(300)) { return $false }
    $client.EndConnect($connect)
    return $true
  } catch {
    return $false
  } finally {
    $client.Dispose()
  }
}

function Get-ListeningProcessId([int]$Port) {
  try {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction Stop |
      Select-Object -First 1
    if ($listener -and [int]$listener.OwningProcess -gt 0) {
      return [int]$listener.OwningProcess
    }
  } catch {
    # Locked-down Windows sessions can deny Get-NetTCPConnection. netstat is
    # read-only and still lets us bind an exact listening port to its PID.
  }

  try {
    foreach ($line in @(& netstat.exe -ano -p tcp 2>$null)) {
      $columns = @(($line.Trim() -split '\s+') | Where-Object { $_ })
      if ($columns.Count -lt 5 -or $columns[0] -ne 'TCP' -or $columns[3] -ne 'LISTENING') { continue }
      $portMatch = [regex]::Match([string]$columns[1], ':(\d+)$')
      if (-not $portMatch.Success -or [int]$portMatch.Groups[1].Value -ne $Port) { continue }
      $owner = 0
      if ([int]::TryParse([string]$columns[4], [ref]$owner) -and $owner -gt 0) { return $owner }
    }
  } catch {
    return $null
  }
  return $null
}

function Test-LoopbackOnlyPort([int]$Port) {
  try {
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction Stop)
    if ($listeners.Count -eq 0) { return $false }
    return @($listeners | Where-Object { $_.LocalAddress -notin @('127.0.0.1', '::1') }).Count -eq 0
  } catch {
    $matched = $false
    foreach ($line in @(& netstat.exe -ano -p tcp 2>$null)) {
      $columns = @(($line.Trim() -split '\s+') | Where-Object { $_ })
      if ($columns.Count -lt 5 -or $columns[0] -ne 'TCP' -or $columns[3] -ne 'LISTENING') { continue }
      $portMatch = [regex]::Match([string]$columns[1], ':(\d+)$')
      if (-not $portMatch.Success -or [int]$portMatch.Groups[1].Value -ne $Port) { continue }
      $matched = $true
      $address = ([string]$columns[1]).Substring(0, ([string]$columns[1]).Length - $portMatch.Value.Length)
      if ($address -notin @('127.0.0.1', '[::1]')) { return $false }
    }
    return $matched
  }
}

function Get-ProcessWorkspaceOwnership([int]$ProcessId) {
  try {
    $snapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction Stop
    if (-not $snapshot -or -not $snapshot.CommandLine) { return 'unknown' }
    if ($snapshot.CommandLine.IndexOf($root, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
      return 'workspace'
    }
    return 'foreign'
  } catch {
    return 'unknown'
  }
}

function Test-ProcessDescendsFrom([int]$ProcessId, [int]$AncestorId) {
  if ($ProcessId -eq $AncestorId) { return $true }
  $current = $ProcessId
  $visited = @{}
  try {
    for ($depth = 0; $depth -lt 12; $depth += 1) {
      if ($visited.ContainsKey($current)) { return $false }
      $visited[$current] = $true
      $snapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$current" -ErrorAction Stop
      if (-not $snapshot) { return $false }
      $parentId = [int]$snapshot.ParentProcessId
      if ($parentId -eq $AncestorId) { return $true }
      if ($parentId -le 0 -or $parentId -eq $current) { return $false }
      $current = $parentId
    }
  } catch {
    return $false
  }
  return $false
}

function Register-ManagedListener([string]$Name, [int]$Port) {
  $listenerId = Get-ListeningProcessId -Port $Port
  if (-not $listenerId) { throw "$Name opened port $Port, but its listener PID could not be resolved." }
  $listener = Get-Process -Id $listenerId -ErrorAction SilentlyContinue
  $managed = Get-ManagedProcess -Name $Name
  if (-not $listener -or -not $managed) {
    throw "$Name listener ownership could not be verified on port $Port."
  }
  if ($listener.ProcessName -notin @('node', 'python', 'python3', 'caddy')) {
    throw "$Name port $Port is owned by unexpected process $($listener.ProcessName) (PID $listenerId)."
  }

  $ownership = Get-ProcessWorkspaceOwnership -ProcessId $listenerId
  $verified = $listenerId -eq $managed.Id -or $ownership -eq 'workspace'
  if (-not $verified) {
    $verified = Test-ProcessDescendsFrom -ProcessId $listenerId -AncestorId $managed.Id
  }
  if (-not $verified -and $ownership -eq 'foreign') {
    throw "$Name port $Port belongs to a process outside this workspace and is not a child of managed PID $($managed.Id)."
  }
  if (-not $verified -and $launchedManagedPids.ContainsKey($Name)) {
    # The port was closed before this launcher created the managed process, so
    # the newly appearing listener is attributable to this exact spawn even if
    # WMI command-line access is denied by the host policy.
    $verified = [int]$launchedManagedPids[$Name] -eq $managed.Id
  }
  $listenerPidPath = Join-Path $runtimeDirectory "$Name.listener.pid"
  if (-not $verified -and (Test-Path -LiteralPath $listenerPidPath)) {
    $tracked = 0
    $trackedText = (Get-Content -LiteralPath $listenerPidPath -Raw -ErrorAction SilentlyContinue).Trim()
    $verified = [int]::TryParse($trackedText, [ref]$tracked) -and $tracked -eq $listenerId
  }
  if (-not $verified -and $managed.ProcessName -in @('python', 'python3') -and $listener.ProcessName -in @('python', 'python3')) {
    # A venv python.exe launcher commonly owns a tiny parent process while the
    # base interpreter child owns uvicorn's socket. Matching start times plus
    # the exact expected port is a bounded fallback for hosts that deny WMI.
    try {
      $verified = [Math]::Abs(($listener.StartTime - $managed.StartTime).TotalSeconds) -le 20
    } catch {
      $verified = $false
    }
  }
  if (-not $verified) {
    throw "$Name listener PID $listenerId on port $Port could not be tied to managed PID $($managed.Id)."
  }

  Set-Content -LiteralPath $listenerPidPath -Value $listenerId -Encoding ascii
}

function Wait-ApplicationEndpoint {
  param(
    [string]$Name,
    [string]$Uri,
    [int]$Attempts = 30,
    [switch]$RequireOkStatus
  )
  $lastError = 'NO_RESPONSE'
  for ($attempt = 0; $attempt -lt $Attempts; $attempt += 1) {
    try {
      $payload = Invoke-RestMethod -Uri $Uri -TimeoutSec 8
      $body = if ($payload.success -eq $true -and $payload.data) { $payload.data } else { $payload }
      if (-not $RequireOkStatus -or $body.status -eq 'ok') { return }
      $lastError = "STATUS_$($body.status)"
    } catch {
      $lastError = $_.Exception.Message
    }
    Start-Sleep -Seconds 1
  }
  throw "$Name process/port started, but its application endpoint is not ready: $Uri ($lastError)"
}

function Get-AgentHeartbeat([string]$AgentId, [string]$ManagedName) {
  try {
    $managed = Get-ManagedProcess -Name $ManagedName
    if (-not $managed) { return $null }
    # Status is a liveness probe, not a long-running API request. Keep it
    # bounded so an overloaded API cannot make `start-all.cmd status` hang.
    $envelope = Invoke-RestMethod -Uri 'http://127.0.0.1:4000/v1/agents/status' -TimeoutSec 2
    $body = if ($envelope.success -eq $true) { $envelope.data } else { $envelope }
    $agent = @($body.agents | Where-Object { $_.id -eq $AgentId } | Select-Object -First 1)[0]
    if (-not $agent -or $agent.heartbeatAlive -ne $true -or [int]$agent.pid -ne $managed.Id) { return $null }
    if ($agent.status -in @('offline', 'stale', 'error', 'disabled')) { return $null }
    return $agent
  } catch {
    return $null
  }
}

function Wait-AgentHeartbeat {
  param(
    [string]$AgentId,
    [string]$ManagedName,
    [int]$Attempts = 45,
    [string]$RequiredPhase = ''
  )
  for ($attempt = 0; $attempt -lt $Attempts; $attempt += 1) {
    $agent = Get-AgentHeartbeat -AgentId $AgentId -ManagedName $ManagedName
    if ($agent -and (-not $RequiredPhase -or $agent.phase -eq $RequiredPhase)) { return }
    Start-Sleep -Seconds 1
  }
  $phaseDetail = if ($RequiredPhase) { " in phase $RequiredPhase" } else { '' }
  throw "$ManagedName survived as a process, but no fresh matching $AgentId heartbeat$phaseDetail was observed."
}

function Wait-ListeningPort([int]$Port, [string]$Name, [int]$Attempts = 30) {
  for ($attempt = 0; $attempt -lt $Attempts -and -not (Test-ListeningPort $Port); $attempt += 1) {
    Start-Sleep -Seconds 1
  }
  if (-not (Test-ListeningPort $Port)) {
    throw "$Name did not open port $Port. Check storage\logs."
  }
}

function Find-ProcessByMarker([string]$Marker) {
  return Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Marker) } |
    Select-Object -First 1
}

function Get-ManagedProcess([string]$Name) {
  $pidPath = Join-Path $runtimeDirectory "$Name.pid"
  if (-not (Test-Path -LiteralPath $pidPath)) { return $null }
  $idText = (Get-Content -LiteralPath $pidPath -Raw -ErrorAction SilentlyContinue).Trim()
  $id = 0
  if (-not [int]::TryParse($idText, [ref]$id)) { return $null }
  $process = Get-Process -Id $id -ErrorAction SilentlyContinue
  if (-not $process) { return $null }
  # A stale PID file must never make us treat an unrelated Windows process
  # (for example svchost.exe) as one of the project's managed services.
  if ($process.ProcessName -notin @('node', 'python', 'python3', 'powershell', 'caddy')) { return $null }
  try {
    $snapshot = Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction Stop
    if ($snapshot.CommandLine -and -not $snapshot.CommandLine.Contains($root)) { return $null }
  } catch {
    # Some locked-down Windows accounts deny WMI; the process-name guard above
    # is still safer than trusting an arbitrary PID.
  }
  return $process
}

function Get-WorkerSupervisorState {
  $statePath = Join-Path $runtimeDirectory 'workers-supervisor.state.json'
  if (-not (Test-Path -LiteralPath $statePath)) { return $null }
  try {
    return Get-Content -LiteralPath $statePath -Raw -ErrorAction Stop | ConvertFrom-Json
  } catch {
    return $null
  }
}

function Get-WorkerSupervisorStateValue($State, [string]$Name, $Default = $null) {
  if ($null -eq $State) { return $Default }
  $property = $State.PSObject.Properties[$Name]
  if ($null -eq $property) { return $Default }
  return $property.Value
}

function Test-WorkerOperationalReadiness {
  $supervisor = Get-ManagedProcess 'workers-supervisor'
  $worker = Get-ManagedProcess 'workers'
  $heartbeat = Get-AgentHeartbeat -AgentId 'orchestrator' -ManagedName 'workers'
  $state = Get-WorkerSupervisorState
  return [bool](
    $supervisor -and
    $worker -and
    $heartbeat -and
    $state -and
    $state.status -eq 'running' -and
    (Get-WorkerSupervisorStateValue -State $state -Name 'automationOperational' -Default $false) -eq $true -and
    [int]$state.supervisorPid -eq $supervisor.Id -and
    [int]$state.workerPid -eq $worker.Id
  )
}

function Stop-ManagedProcess([string]$Name) {
  $process = Get-ManagedProcess $Name
  if (-not $process) { return }
  Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $runtimeDirectory "$Name.pid") -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $runtimeDirectory "$Name.listener.pid") -Force -ErrorAction SilentlyContinue
  Write-Host "$Name stopped to preserve memory."
}

function Start-ManagedProcess {
  param(
    [string]$Name,
    [string]$FilePath,
    [string[]]$Arguments,
    [string]$WorkingDirectory,
    [string]$Marker = '',
    [int]$Port = 0
  )

  if ($Port -gt 0 -and (Test-ListeningPort $Port)) {
    Write-Host "$Name already active on port $Port."
    return
  }
  if ((Get-ManagedProcess $Name) -or ($Marker -and (Find-ProcessByMarker $Marker))) {
    Write-Host "$Name already active."
    return
  }

  $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
  $stdout = Join-Path $logsDirectory "$Name-$stamp.out.log"
  $stderr = Join-Path $logsDirectory "$Name-$stamp.err.log"
  # Start-Process joins an array of arguments without quoting. Build one
  # properly quoted command line so paths containing spaces stay intact.
  $argumentLine = (($Arguments | ForEach-Object {
    $argument = [string]$_
    if ($argument -match '\s') { '"' + $argument.Replace('"', '\"') + '"' } else { $argument }
  }) -join ' ')
  $process = Start-Process -FilePath $FilePath -ArgumentList $argumentLine -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
  Set-Content -LiteralPath (Join-Path $runtimeDirectory "$Name.pid") -Value $process.Id -Encoding ascii
  $launchedManagedPids[$Name] = $process.Id
  Write-Host "$Name started (PID $($process.Id))."
}

function Wait-ManagedProcess([string]$Name, [int]$Attempts = 20) {
  for ($attempt = 0; $attempt -lt $Attempts; $attempt += 1) {
    if (Get-ManagedProcess $Name) {
      # A syntax/configuration failure normally terminates a Node process in
      # the first moments after spawn. Require it to survive a short stability
      # window before the launcher reports the full stack as running.
      Start-Sleep -Seconds 2
      if (Get-ManagedProcess $Name) { return }
    }
    Start-Sleep -Milliseconds 500
  }
  throw "$Name terminated during startup. Check storage\logs."
}

function Test-PublicIpv4Literal([string]$Value) {
  # IPAddress.TryParse accepts legacy shorthand such as 127.1. Requiring the
  # canonical round-trip form keeps Caddy's site address an exact IPv4 literal
  # and rejects hostnames, schemes, ports, paths and leading-zero variants.
  $parsed = $null
  if (
    [string]::IsNullOrWhiteSpace($Value) -or
    -not [System.Net.IPAddress]::TryParse($Value, [ref]$parsed) -or
    $parsed.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork -or
    $parsed.ToString() -cne $Value
  ) { return $false }

  $octets = $parsed.GetAddressBytes()
  $first = [int]$octets[0]
  $second = [int]$octets[1]
  if ($first -in @(0, 10, 127) -or $first -ge 224) { return $false }
  if ($first -eq 100 -and $second -ge 64 -and $second -le 127) { return $false }
  if ($first -eq 169 -and $second -eq 254) { return $false }
  if ($first -eq 172 -and $second -ge 16 -and $second -le 31) { return $false }
  if ($first -eq 192 -and $second -eq 168) { return $false }
  return $true
}

function Initialize-DashboardHttpsEnvironment {
  if (-not $dashboardHttpsEnabled) { return }
  if (-not (Test-Path -LiteralPath $caddy)) { throw "Caddy is missing: $caddy" }
  if (-not (Test-Path -LiteralPath $caddyConfig)) { throw "Caddy configuration is missing: $caddyConfig" }
  if ($dashboardPublicDomain -notmatch '^(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$') {
    throw 'DASHBOARD_PUBLIC_DOMAIN must be a DNS hostname without a scheme, port or path.'
  }
  if (-not (Test-PublicIpv4Literal -Value $dashboardPublicIpv4)) {
    throw 'DASHBOARD_PUBLIC_IPV4 must be a canonical, publicly routable IPv4 literal without a scheme, port or path.'
  }
  if ([string]::IsNullOrWhiteSpace($dashboardBasicAuthUser) -or $dashboardBasicAuthUser -match '[\s:]') {
    throw 'DASHBOARD_BASIC_AUTH_USER must be non-empty and cannot contain whitespace or a colon.'
  }
  if ($dashboardBasicAuthHash -notmatch '^\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}$') {
    throw 'DASHBOARD_BASIC_AUTH_HASH must be a Caddy-compatible bcrypt hash, not a plaintext password.'
  }

  # Caddy expands these placeholders while parsing config. They are inherited
  # by the managed child without being rendered into a file or command line.
  $env:DASHBOARD_PUBLIC_DOMAIN = $dashboardPublicDomain
  $env:DASHBOARD_PUBLIC_IPV4 = $dashboardPublicIpv4
  $env:DASHBOARD_BASIC_AUTH_USER = $dashboardBasicAuthUser
  $env:DASHBOARD_BASIC_AUTH_HASH = $dashboardBasicAuthHash
}

function Start-DashboardHttpsProxy {
  if (-not $dashboardHttpsEnabled) {
    $managedCaddy = Get-ManagedProcess 'caddy'
    if ($managedCaddy) {
      $managedCaddyId = $managedCaddy.Id
      Stop-ManagedProcess -Name 'caddy'
      for ($attempt = 0; $attempt -lt 20 -and (Get-Process -Id $managedCaddyId -ErrorAction SilentlyContinue); $attempt += 1) {
        Start-Sleep -Milliseconds 250
      }
      if (Get-Process -Id $managedCaddyId -ErrorAction SilentlyContinue) {
        throw 'Managed Caddy did not stop after remote access was disabled.'
      }
    }
    Write-Host 'Remote dashboard HTTPS is disabled.'
    return
  }
  Initialize-DashboardHttpsEnvironment

  & $caddy 'validate' '--config' $caddyConfig '--adapter' 'caddyfile'
  if ($LASTEXITCODE -ne 0) { throw 'Caddy configuration validation failed.' }

  if (Test-ListeningPort 443) {
    $managed = Get-ManagedProcess 'caddy'
    $listenerId = Get-ListeningProcessId -Port 443
    if (-not $managed -or -not $listenerId -or $listenerId -ne $managed.Id) {
      throw 'HTTPS port 443 is already owned by an unmanaged process; refusing to replace it.'
    }
    Register-ManagedListener -Name 'caddy' -Port 443
    Write-Host "Caddy HTTPS already active: https://$dashboardPublicDomain/ and https://$dashboardPublicIpv4/."
    return
  }

  Start-ManagedProcess -Name 'caddy' -FilePath $caddy -Arguments @(
    'run', '--config', $caddyConfig, '--adapter', 'caddyfile'
  ) -WorkingDirectory $root -Port 443
  Wait-ListeningPort -Port 443 -Name 'Caddy HTTPS' -Attempts 45
  Register-ManagedListener -Name 'caddy' -Port 443
  Wait-ManagedProcess -Name 'caddy'
  Write-Host "Read-only remote dashboard (direct IP): https://$dashboardPublicIpv4/"
  Write-Host "Read-only remote dashboard (hostname fallback): https://$dashboardPublicDomain/"
}

function Show-UnifiedDemoStartupStatus([switch]$NoWait) {
  try {
    $systemEnvelope = Invoke-RestMethod -Uri 'http://127.0.0.1:4000/v1/system/status' -TimeoutSec 10
    $system = if ($systemEnvelope.success -eq $true) { $systemEnvelope.data } else { $systemEnvelope }
    $account = Invoke-RestMethod -Uri 'http://127.0.0.1:5002/account' -TimeoutSec 20
    $runtimeEnvelope = $null
    $runtimeAttempts = if ($NoWait) { 1 } else { 20 }
    for ($attempt = 0; $attempt -lt $runtimeAttempts; $attempt += 1) {
      $runtimeEnvelope = Invoke-RestMethod -Uri 'http://127.0.0.1:4000/v1/settings/runtime' -TimeoutSec 10
      if ($runtimeEnvelope.data.application.workers.status -eq 'applied') { break }
      Start-Sleep -Seconds 1
    }
    $runtime = $runtimeEnvelope.data
    $unifiedExecution = @(
      $runtime.settings |
        Where-Object { $_.key -eq 'unifiedCandidateDemoExecutionEnabled' } |
        Select-Object -First 1
    )[0].value
    $armed = (
      $system.candidateDemoOrderExecutionConfigured -eq $true -and
      $system.liveTradingEnabled -eq $false -and
      $account.available -eq $true -and
      $account.trade_mode -eq 'demo' -and
      $unifiedExecution -eq $true -and
      $runtime.application.workers.status -eq 'applied'
    )
    $workerOperationalReady = Test-WorkerOperationalReadiness
    [pscustomobject]@{
      UnifiedDemoArmed = $armed
      AutomationOperationalReady = $armed -and $workerOperationalReady
      WorkerSupervisorReady = $workerOperationalReady
      ActualAccountMode = if ($account.available) { $account.trade_mode } else { 'unavailable' }
      LiveTradingEnabled = $system.liveTradingEnabled
      UnifiedExecution = $unifiedExecution
      # The value is retained in the runtime schema only for migration. The
      # API, Worker and trading-engine all deny execution authority to a
      # rejected Unified bundle, so startup status must report the effective
      # policy rather than a stale legacy override.
      RejectedModelDemoExploration = $false
      LegacyRejectedSettingIgnored = $true
      RuntimeRevision = $runtime.revision
      TradingEngineSettings = $runtime.application.tradingEngine.status
      WorkerSettings = $runtime.application.workers.status
    } | Format-List
    if ($armed -and $workerOperationalReady) {
      Write-Host 'Unified Demo automation is armed. Orders are still opened only when freshness, model-edge, spread, news/calendar and risk gates pass.'
    } elseif ($armed) {
      Write-Warning 'Unified Demo is configured/armed, but automation is NOT operational because the supervised Worker or its fresh heartbeat is unavailable.'
    } else {
      Write-Warning 'Services started, but Unified Demo is not fully armed yet. Run start-all.cmd status and inspect storage\logs.'
    }
  } catch {
    Write-Warning "Services started, but semantic Demo readiness could not be verified: $($_.Exception.Message)"
  }
}

function Ensure-Mongo {
  $mongo = Get-Service -Name 'MongoDB' -ErrorAction SilentlyContinue
  if (-not $mongo) { Write-Warning 'MongoDB service was not found; API may not start until MongoDB is available.'; return }
  if ($mongo.Status -ne 'Running') { Start-Service -Name 'MongoDB'; Write-Host 'MongoDB started.' }
  else { Write-Host 'MongoDB already active.' }
  # Service Control Manager can report Running while WiredTiger is still
  # recovering after an unclean/OOM shutdown. Starting the API during that
  # window makes every Telegram report fail and can terminate the API process.
  Wait-ListeningPort -Port 27017 -Name 'MongoDB' -Attempts 45
}

function Invoke-StorageMaintenanceIfDue {
  $enabled = (Get-DotEnvValue 'STORAGE_AUTO_MAINTENANCE_ENABLED' 'true').ToLowerInvariant() -eq 'true'
  if (-not $enabled) { return }
  $script = Join-Path $root 'scripts\storage-maintenance.ts'
  if (-not (Test-Path -LiteralPath $script)) { return }
  Write-Host 'Running bounded storage maintenance (models/logs only, training data retained)...'
  & $node $tsx $script '--apply' '--if-due'
  if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Storage maintenance failed; startup will continue without deleting anything else.'
  }
}

function Build-ApiIfNeeded {
  $apiDirectory = Join-Path $root 'apps\api'
  $entry = Join-Path $apiDirectory 'dist\main.js'
  $newestSource = Get-ChildItem -LiteralPath (Join-Path $apiDirectory 'src') -Recurse -Filter '*.ts' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
  if ((Test-Path -LiteralPath $entry) -and $newestSource -and (Get-Item -LiteralPath $entry).LastWriteTimeUtc -ge $newestSource.LastWriteTimeUtc) { return }
  Write-Host 'Building API...'
  & $node '--max-old-space-size=512' (Join-Path $root 'node_modules\typescript\bin\tsc') '-p' (Join-Path $apiDirectory 'tsconfig.json') '--declaration' 'false' '--sourceMap' 'false'
  if ($LASTEXITCODE -ne 0) { throw 'API build failed.' }
}

function Build-WorkersIfNeeded {
  $workersDirectory = Join-Path $root 'apps\workers'
  $entry = Join-Path $workersDirectory 'dist\main.js'
  $newestSource = Get-ChildItem -LiteralPath (Join-Path $workersDirectory 'src') -Recurse -Filter '*.ts' | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
  if ((Test-Path -LiteralPath $entry) -and $newestSource -and (Get-Item -LiteralPath $entry).LastWriteTimeUtc -ge $newestSource.LastWriteTimeUtc) { return }
  Write-Host 'Building workers...'
  & $node '--max-old-space-size=512' (Join-Path $root 'node_modules\typescript\bin\tsc') '-p' (Join-Path $workersDirectory 'tsconfig.json') '--declaration' 'false' '--sourceMap' 'false'
  if ($LASTEXITCODE -ne 0) { throw 'Workers build failed.' }
}

function Build-DashboardIfNeeded {
  $dashboardDirectory = Join-Path $root 'apps\dashboard'
  $buildId = Join-Path $dashboardDirectory '.next\BUILD_ID'
  $sourceRoots = @('app', 'components', 'lib') |
    ForEach-Object { Join-Path $dashboardDirectory $_ } |
    Where-Object { Test-Path -LiteralPath $_ }
  $sourceFiles = @(
    $sourceRoots | ForEach-Object {
      Get-ChildItem -LiteralPath $_ -Recurse -File -ErrorAction SilentlyContinue
    }
    Get-Item -LiteralPath (Join-Path $dashboardDirectory 'package.json')
    Get-Item -LiteralPath (Join-Path $dashboardDirectory 'next.config.ts') -ErrorAction SilentlyContinue
    Get-Item -LiteralPath (Join-Path $dashboardDirectory 'tsconfig.json')
  ) | Where-Object { $_ } | Sort-Object LastWriteTimeUtc -Descending
  $newestSource = $sourceFiles | Select-Object -First 1
  if (
    (Test-Path -LiteralPath $buildId) -and
    $newestSource -and
    (Get-Item -LiteralPath $buildId).LastWriteTimeUtc -ge $newestSource.LastWriteTimeUtc
  ) { return }
  Write-Host 'Building dashboard...'
  Push-Location $dashboardDirectory
  try {
    & $node '--max-old-space-size=768' $next 'build'
    if ($LASTEXITCODE -ne 0) { throw 'Dashboard build failed.' }
  } finally {
    Pop-Location
  }
}

function Test-DashboardBuildConsistency([string]$DashboardDirectory) {
  try {
    $response = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:3000/' -TimeoutSec 10
    if ($response.StatusCode -ne 200 -or -not $response.Content) { return $false }
    $references = @(
      [regex]::Matches(
        $response.Content,
        '(?:src|href)="(/_next/[^"]+\.(?:js|css)(?:\?[^"]*)?)"'
      ) |
        ForEach-Object { $_.Groups[1].Value } |
        Select-Object -Unique
    )
    if (-not $references.Count) { return $false }
    $nextDirectory = Join-Path $DashboardDirectory '.next'
    foreach ($reference in $references) {
      $pathOnly = ($reference -split '\?', 2)[0]
      $relative = $pathOnly.Substring('/_next/'.Length).Replace(
        '/',
        [System.IO.Path]::DirectorySeparatorChar
      )
      if (-not (Test-Path -LiteralPath (Join-Path $nextDirectory $relative))) {
        return $false
      }
    }
    return $true
  } catch {
    return $false
  }
}

function Build-TelegramIfNeeded {
  $telegramDirectory = Join-Path $root 'apps\telegram-bot'
  $entry = Join-Path $telegramDirectory 'dist\main.js'
  $newestSource = Get-ChildItem -LiteralPath (Join-Path $telegramDirectory 'src') -Recurse -Filter '*.ts' |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 1
  if (
    (Test-Path -LiteralPath $entry) -and
    $newestSource -and
    (Get-Item -LiteralPath $entry).LastWriteTimeUtc -ge $newestSource.LastWriteTimeUtc
  ) { return }
  Write-Host 'Building Telegram bot...'
  & $node '--max-old-space-size=384' (Join-Path $root 'node_modules\typescript\bin\tsc') '-p' (Join-Path $telegramDirectory 'tsconfig.json') '--declaration' 'false' '--sourceMap' 'false'
  if ($LASTEXITCODE -ne 0) { throw 'Telegram bot build failed.' }
}

function Show-Status {
  $mongo = Get-Service -Name 'MongoDB' -ErrorAction SilentlyContinue
  $caddyManaged = [bool](Get-ManagedProcess 'caddy')
  $caddyListening = Test-ListeningPort 443
  $dashboardLoopback = Test-LoopbackOnlyPort 3000
  $workersProcess = [bool](Get-ManagedProcess 'workers')
  $workersSupervisorProcess = [bool](Get-ManagedProcess 'workers-supervisor')
  $telegramProcess = [bool](Get-ManagedProcess 'telegram-bot')
  $workersHeartbeat = [bool](Get-AgentHeartbeat -AgentId 'orchestrator' -ManagedName 'workers')
  $telegramHeartbeat = [bool](Get-AgentHeartbeat -AgentId 'telegram_reporter' -ManagedName 'telegram-bot')
  $workersSupervisorState = Get-WorkerSupervisorState
  $workersSupervisorStatus = if ($workersSupervisorState) { [string]$workersSupervisorState.status } else { 'unavailable' }
  $workersRestartCount = if ($workersSupervisorState) { [int]$workersSupervisorState.restartCount } else { 0 }
  $workersLastExitCode = if ($workersSupervisorState -and $null -ne $workersSupervisorState.lastExitCode) { $workersSupervisorState.lastExitCode } else { 'none' }
  $workersNextRestartAt = if ($workersSupervisorState -and $workersSupervisorState.nextRestartAt) { $workersSupervisorState.nextRestartAt } else { 'none' }
  $workersProcessRunning = [bool](Get-WorkerSupervisorStateValue -State $workersSupervisorState -Name 'processRunning' -Default $false)
  $workersAutomationOperational = [bool](Get-WorkerSupervisorStateValue -State $workersSupervisorState -Name 'automationOperational' -Default $false)
  $workersWatchdog = Get-WorkerSupervisorStateValue -State $workersSupervisorState -Name 'watchdog' -Default $null
  $workersWatchdogStatus = if ($workersWatchdog) { [string](Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'status' -Default 'unavailable') } else { 'unavailable' }
  $workersApiProbeHealthy = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'apiProbeHealthy' -Default 'unknown' } else { 'unknown' }
  $workersApiConsecutiveFailures = if ($workersWatchdog) { [int](Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'apiConsecutiveFailures' -Default 0) } else { 0 }
  $workersApiLastError = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'lastApiError' -Default 'none' } else { 'none' }
  if (-not $workersApiLastError) { $workersApiLastError = 'none' }
  $workersLastApiProbeAt = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'lastApiProbeAt' -Default 'none' } else { 'none' }
  if (-not $workersLastApiProbeAt) { $workersLastApiProbeAt = 'none' }
  $workersLastApiSuccessAt = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'lastApiSuccessAt' -Default 'none' } else { 'none' }
  if (-not $workersLastApiSuccessAt) { $workersLastApiSuccessAt = 'none' }
  $workersHeartbeatHealthy = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'workerHeartbeatHealthy' -Default 'unknown' } else { 'unknown' }
  $workersHeartbeatConsecutiveFailures = if ($workersWatchdog) { [int](Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'workerHeartbeatConsecutiveFailures' -Default 0) } else { 0 }
  $workersHeartbeatFailureSince = if ($workersWatchdog) { Get-WorkerSupervisorStateValue -State $workersWatchdog -Name 'heartbeatFailureSince' -Default 'none' } else { 'none' }
  if (-not $workersHeartbeatFailureSince) { $workersHeartbeatFailureSince = 'none' }
  $workersOperationalReady = Test-WorkerOperationalReadiness
  [pscustomobject]@{
    MongoDB = if ($mongo) { $mongo.Status } else { 'not found' }
    ResourceProfile = $resourceProfile
    LowMemoryMode = $lowMemoryMode
    SerializeHeavyResearch = $serializeHeavyResearch
    LogicalCpuCount = $logicalCpuCount
    ScientificCpuThreads = $scientificCpuThreads
    TorchInteropThreads = $torchInteropThreads
    ApiPort4000 = Test-ListeningPort 4000
    DashboardPort3000 = Test-ListeningPort 3000
    DashboardLoopbackOnly = $dashboardLoopback
    DashboardHttpsEnabled = $dashboardHttpsEnabled
    CaddyManaged = $caddyManaged
    CaddyHttpsPort443 = $caddyListening
    CaddyHttpsReady = $dashboardHttpsEnabled -and $caddyManaged -and $caddyListening -and $dashboardLoopback
    DashboardPublicUrl = if ($dashboardHttpsEnabled -and $dashboardPublicIpv4) { "https://$dashboardPublicIpv4/" } else { 'disabled' }
    DashboardHealthUrl = if ($dashboardHttpsEnabled -and $dashboardPublicIpv4) { "https://$dashboardPublicIpv4/_ops/health" } else { 'disabled' }
    DashboardHostnameUrl = if ($dashboardHttpsEnabled -and $dashboardPublicDomain) { "https://$dashboardPublicDomain/" } else { 'disabled' }
    DashboardHostnameHealthUrl = if ($dashboardHttpsEnabled -and $dashboardPublicDomain) { "https://$dashboardPublicDomain/_ops/health" } else { 'disabled' }
    DashboardDirectIpUrl = if ($dashboardHttpsEnabled -and $dashboardPublicIpv4) { "https://$dashboardPublicIpv4/" } else { 'disabled' }
    DashboardDirectIpHealthUrl = if ($dashboardHttpsEnabled -and $dashboardPublicIpv4) { "https://$dashboardPublicIpv4/_ops/health" } else { 'disabled' }
    FeatureEnginePort5001 = Test-ListeningPort 5001
    TradingEnginePort5002 = Test-ListeningPort 5002
    ModelInferencePort5003 = Test-ListeningPort 5003
    BacktestEnginePort5004 = Test-ListeningPort 5004
    RlLabPort5005 = Test-ListeningPort 5005
    ModelTrainingPort5006 = Test-ListeningPort 5006
    Workers = $workersOperationalReady
    WorkersOperationalReady = $workersOperationalReady
    WorkersProcessRunning = $workersProcessRunning
    WorkersAutomationOperational = $workersAutomationOperational
    WorkersSupervisorProcess = $workersSupervisorProcess
    WorkersSupervisorStatus = $workersSupervisorStatus
    WorkersWatchdogStatus = $workersWatchdogStatus
    WorkersApiProbeHealthy = $workersApiProbeHealthy
    WorkersApiConsecutiveFailures = $workersApiConsecutiveFailures
    WorkersApiLastError = $workersApiLastError
    WorkersLastApiProbeAt = $workersLastApiProbeAt
    WorkersLastApiSuccessAt = $workersLastApiSuccessAt
    WorkersHeartbeatHealthy = $workersHeartbeatHealthy
    WorkersHeartbeatConsecutiveFailures = $workersHeartbeatConsecutiveFailures
    WorkersHeartbeatFailureSince = $workersHeartbeatFailureSince
    WorkersRestartCount = $workersRestartCount
    WorkersLastExitCode = $workersLastExitCode
    WorkersNextRestartAt = $workersNextRestartAt
    WorkersProcess = $workersProcess
    WorkersHeartbeat = $workersHeartbeat
    TelegramBot = $telegramProcess -and $telegramHeartbeat
    TelegramProcess = $telegramProcess
    TelegramHeartbeat = $telegramHeartbeat
  } | Format-List
  if (-not $workersOperationalReady) {
    Write-Warning "Worker automation is NOT operational (supervisor=$workersSupervisorProcess, child=$workersProcess, heartbeat=$workersHeartbeat, recovery=$workersSupervisorStatus)."
  }
  if ((Test-ListeningPort 4000) -and (Test-ListeningPort 5002)) {
    Show-UnifiedDemoStartupStatus -NoWait
  }
}

if ($Status) { Show-Status; exit 0 }

Ensure-Mongo
if (-not (Test-ListeningPort 4000)) { Build-ApiIfNeeded }

$apiDirectory = Join-Path $root 'apps\api'
$dashboardDirectory = Join-Path $root 'apps\dashboard'
$workersDirectory = Join-Path $root 'apps\workers'
$telegramDirectory = Join-Path $root 'apps\telegram-bot'
$engineDirectory = Join-Path $root 'services\trading-engine'
if (-not (Test-Path -LiteralPath $python)) { throw 'Python environment is missing: .venv312\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $tsx)) { throw 'tsx is missing. Run corepack pnpm install first.' }
if (-not (Test-Path -LiteralPath $next)) { throw 'Next.js is missing. Run corepack pnpm install first.' }
if (-not (Test-Path -LiteralPath $workerSupervisor)) { throw "Worker supervisor is missing: $workerSupervisor" }

Invoke-StorageMaintenanceIfDue

$apiEntry = Join-Path $apiDirectory 'dist\main.js'
Start-ManagedProcess -Name 'api' -FilePath $node -Arguments @("--max-old-space-size=$apiHeapMb", $apiEntry) -WorkingDirectory $apiDirectory -Port 4000
Wait-ListeningPort -Port 4000 -Name 'API'
Register-ManagedListener -Name 'api' -Port 4000
# This application-level probe remains authoritative even when Windows creates
# empty redirected stdout files for an otherwise healthy detached process.
Wait-ApplicationEndpoint -Name 'API' -Uri 'http://127.0.0.1:4000/v1/system/status'

# Production Next avoids keeping the development compiler in memory. A fresh
# checkout can still fall back to dev until `pnpm --filter @forex-ai/dashboard
# build` has produced .next/BUILD_ID.
$dashboardWasRunning = Test-ListeningPort 3000
$dashboardBuildConsistent = Test-DashboardBuildConsistency -DashboardDirectory $dashboardDirectory
$dashboardLoopbackOnly = Test-LoopbackOnlyPort 3000
if ($dashboardWasRunning -and (-not $dashboardBuildConsistent -or -not $dashboardLoopbackOnly)) {
  $restartReason = if (-not $dashboardBuildConsistent) {
    'stale or missing build assets'
  } else {
    'a non-loopback network binding'
  }
  Write-Warning "Dashboard runtime has $restartReason; restarting only Dashboard."
  Stop-ManagedProcess -Name 'dashboard'
  for ($attempt = 0; $attempt -lt 20 -and (Test-ListeningPort 3000); $attempt += 1) {
    Start-Sleep -Milliseconds 250
  }
  if (Test-ListeningPort 3000) {
    throw 'Dashboard build is inconsistent and its old process could not be stopped. Run start-all.cmd from an elevated terminal.'
  }
  $dashboardWasRunning = $false
}
if (-not $dashboardWasRunning) { Build-DashboardIfNeeded }
$savedNodeOptions = $env:NODE_OPTIONS
$dashboardBuildId = Join-Path $dashboardDirectory '.next\BUILD_ID'
if (Test-Path -LiteralPath $dashboardBuildId) {
  $env:NODE_OPTIONS = '--max-old-space-size=128'
  Start-ManagedProcess -Name 'dashboard' -FilePath $node -Arguments @($next, 'start', '-H', '127.0.0.1', '-p', '3000') -WorkingDirectory $dashboardDirectory -Port 3000
} else {
  $env:NODE_OPTIONS = '--max-old-space-size=160'
  Start-ManagedProcess -Name 'dashboard' -FilePath $node -Arguments @($next, 'dev', '-H', '127.0.0.1', '-p', '3000') -WorkingDirectory $dashboardDirectory -Port 3000
}
$env:NODE_OPTIONS = $savedNodeOptions
Wait-ListeningPort -Port 3000 -Name 'Dashboard'
Register-ManagedListener -Name 'dashboard' -Port 3000
Wait-ApplicationEndpoint -Name 'Dashboard' -Uri 'http://127.0.0.1:3000/api/health' -RequireOkStatus
Start-DashboardHttpsProxy
Start-ManagedProcess -Name 'trading-engine' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5002') -WorkingDirectory $engineDirectory -Port 5002
Wait-ListeningPort -Port 5002 -Name 'Trading engine'
Register-ManagedListener -Name 'trading-engine' -Port 5002
Wait-ApplicationEndpoint -Name 'Trading engine' -Uri 'http://127.0.0.1:5002/health' -RequireOkStatus

$featureDirectory = Join-Path $root 'services\feature-engine'
$inferenceDirectory = Join-Path $root 'services\model-inference'
$backtestDirectory = Join-Path $root 'services\backtest-engine'
$rlDirectory = Join-Path $root 'services\rl-lab'
$trainingDirectory = Join-Path $root 'services\model-training'
Start-ManagedProcess -Name 'feature-engine' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5001') -WorkingDirectory $featureDirectory -Port 5001
Wait-ListeningPort -Port 5001 -Name 'Feature engine'
Register-ManagedListener -Name 'feature-engine' -Port 5001
Wait-ApplicationEndpoint -Name 'Feature engine' -Uri 'http://127.0.0.1:5001/health' -RequireOkStatus
Start-ManagedProcess -Name 'model-inference' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5003') -WorkingDirectory $inferenceDirectory -Port 5003
Wait-ListeningPort -Port 5003 -Name 'Model inference'
Register-ManagedListener -Name 'model-inference' -Port 5003
Wait-ApplicationEndpoint -Name 'Model inference' -Uri 'http://127.0.0.1:5003/health' -RequireOkStatus
Start-ManagedProcess -Name 'backtest-engine' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5004') -WorkingDirectory $backtestDirectory -Port 5004
Wait-ListeningPort -Port 5004 -Name 'Backtest engine'
Register-ManagedListener -Name 'backtest-engine' -Port 5004
Wait-ApplicationEndpoint -Name 'Backtest engine' -Uri 'http://127.0.0.1:5004/health' -RequireOkStatus
Start-ManagedProcess -Name 'rl-lab' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5005') -WorkingDirectory $rlDirectory -Port 5005
Wait-ListeningPort -Port 5005 -Name 'RL lab'
Register-ManagedListener -Name 'rl-lab' -Port 5005
Wait-ApplicationEndpoint -Name 'RL lab' -Uri 'http://127.0.0.1:5005/health' -RequireOkStatus
Start-ManagedProcess -Name 'model-training' -FilePath $python -Arguments @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '5006') -WorkingDirectory $trainingDirectory -Port 5006
Wait-ListeningPort -Port 5006 -Name 'Model training'
Register-ManagedListener -Name 'model-training' -Port 5006
Wait-ApplicationEndpoint -Name 'Model training' -Uri 'http://127.0.0.1:5006/health' -RequireOkStatus
if ($lowMemoryMode -and -not $FullResearch) {
  Write-Host 'Low-memory mode: all services are active; training and inference jobs run sequentially/on schedule.'
}

if ($SkipAutomation) {
  Write-Host 'Core-only mode: workers and Telegram bot were not started.'
} else {
  Build-WorkersIfNeeded
  Build-TelegramIfNeeded
  # Prefer compiled JavaScript so low-memory servers do not keep the tsx and
  # esbuild helper processes alive. Fall back to tsx for a fresh checkout.
  $workersDist = Join-Path $workersDirectory 'dist\main.js'
  $telegramDist = Join-Path $telegramDirectory 'dist\main.js'
  $workerStopMarker = Join-Path $runtimeDirectory 'workers.stop'
  Remove-Item -LiteralPath $workerStopMarker -Force -ErrorAction SilentlyContinue
  if (Test-Path -LiteralPath $workersDist) {
    Start-ManagedProcess -Name 'workers-supervisor' -FilePath $powershell -Arguments @(
      '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $workerSupervisor,
      '-ProjectRoot', $root,
      '-WorkerExecutable', $node,
      '-WorkerEntry', $workersDist,
      '-WorkerWorkingDirectory', $workersDirectory,
      '-HeapMb', [string]$workersHeapMb
    ) -WorkingDirectory $root -Marker $workerSupervisor
  } else {
    $workersSource = Join-Path $workersDirectory 'src\main.ts'
    Start-ManagedProcess -Name 'workers-supervisor' -FilePath $powershell -Arguments @(
      '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $workerSupervisor,
      '-ProjectRoot', $root,
      '-WorkerExecutable', $node,
      '-WorkerLoader', $tsx,
      '-WorkerEntry', $workersSource,
      '-WorkerWorkingDirectory', $workersDirectory,
      '-HeapMb', [string]$workersHeapMb
    ) -WorkingDirectory $root -Marker $workerSupervisor
  }
  if (Test-Path -LiteralPath $telegramDist) {
    Start-ManagedProcess -Name 'telegram-bot' -FilePath $node -Arguments @('--max-old-space-size=72', $telegramDist) -WorkingDirectory $telegramDirectory -Marker $telegramDist
  } else {
    $telegramSource = Join-Path $telegramDirectory 'src\main.ts'
    Start-ManagedProcess -Name 'telegram-bot' -FilePath $node -Arguments @('--max-old-space-size=72', $tsx, $telegramSource) -WorkingDirectory $telegramDirectory -Marker $telegramSource
  }
  Wait-ManagedProcess -Name 'workers-supervisor'
  Wait-ManagedProcess -Name 'workers'
  Wait-ManagedProcess -Name 'telegram-bot'
  Wait-AgentHeartbeat -AgentId 'orchestrator' -ManagedName 'workers'
  try {
    # Telegram depends on an external HTTPS endpoint.  Do not make a healthy
    # Worker/supervisor look crashed merely because that endpoint is blocked;
    # the bot's bounded retry loop will move from `connecting` to `polling`
    # automatically when network access returns.  A dead process or stale
    # heartbeat still fails startup so local regressions remain visible.
    Wait-AgentHeartbeat -AgentId 'telegram_reporter' -ManagedName 'telegram-bot' -Attempts 10 -RequiredPhase 'polling'
  } catch {
    $telegramHeartbeat = Get-AgentHeartbeat -AgentId 'telegram_reporter' -ManagedName 'telegram-bot'
    if (-not $telegramHeartbeat) { throw }
    Write-Warning "Telegram reporter is alive but not polling yet (phase=$($telegramHeartbeat.phase)); external Telegram network access is unavailable. Startup continues in degraded notification mode."
  }
  Show-UnifiedDemoStartupStatus
}

Write-Host 'Forex AI Trader full project is running.'
Write-Host 'Use start-all.cmd status to inspect them.'
