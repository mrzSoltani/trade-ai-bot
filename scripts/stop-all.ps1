[CmdletBinding()]
param(
  [switch]$KeepMongoDB,
  [switch]$WhatIf
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtimeDirectory = Join-Path $root 'storage\runtime'

$services = @(
  'workers-supervisor',
  'caddy',
  'workers',
  'telegram-bot',
  'model-training',
  'rl-lab',
  'backtest-engine',
  'model-inference',
  'feature-engine',
  'trading-engine',
  'dashboard',
  'api'
)

$caddyWasTracked = (
  (Test-Path -LiteralPath (Join-Path $runtimeDirectory 'caddy.pid')) -or
  (Test-Path -LiteralPath (Join-Path $runtimeDirectory 'caddy.listener.pid'))
)
$ports = @(3000, 4000, 5001, 5002, 5003, 5004, 5005, 5006)
if ($caddyWasTracked) { $ports = @(443) + $ports }
$servicePorts = @{
  'caddy' = 443
  'dashboard' = 3000
  'api' = 4000
  'feature-engine' = 5001
  'trading-engine' = 5002
  'model-inference' = 5003
  'backtest-engine' = 5004
  'rl-lab' = 5005
  'model-training' = 5006
}
$processSnapshot = @()
$processTreeAvailable = $false
try {
  $processSnapshot = @(Get-CimInstance Win32_Process -ErrorAction Stop)
  $processTreeAvailable = $true
} catch {
  Write-Warning 'Process-tree inspection is unavailable; only exact tracked parent/listener PIDs will be stopped.'
}

function Get-ListeningProcessId([int]$Port) {
  try {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction Stop |
      Select-Object -First 1
    if ($listener -and [int]$listener.OwningProcess -gt 0) { return [int]$listener.OwningProcess }
  } catch {
    # Fall back to read-only netstat when the Windows account cannot query the
    # TCP provider directly.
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

function Get-SnapshotProcess([int]$ProcessId) {
  if (-not $processTreeAvailable) { return $null }
  return @($processSnapshot | Where-Object { [int]$_.ProcessId -eq $ProcessId } | Select-Object -First 1)[0]
}

function Test-SnapshotDescendant([int]$ProcessId, [int]$AncestorId) {
  if (-not $processTreeAvailable) { return $false }
  if ($ProcessId -eq $AncestorId) { return $true }
  $current = $ProcessId
  $visited = @{}
  for ($depth = 0; $depth -lt 12; $depth += 1) {
    if ($visited.ContainsKey($current)) { return $false }
    $visited[$current] = $true
    $record = Get-SnapshotProcess -ProcessId $current
    if (-not $record) { return $false }
    $parentId = [int]$record.ParentProcessId
    if ($parentId -eq $AncestorId) { return $true }
    if ($parentId -le 0 -or $parentId -eq $current) { return $false }
    $current = $parentId
  }
  return $false
}

function Get-WorkspaceOwnership([int]$ProcessId) {
  $record = Get-SnapshotProcess -ProcessId $ProcessId
  if (-not $record -or -not $record.CommandLine) { return 'unknown' }
  if ($record.CommandLine.IndexOf($root, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
    return 'workspace'
  }
  return 'foreign'
}

function Test-SafeStopTarget {
  param(
    [string]$Name,
    [int]$ProcessId,
    [int]$ManagedProcessId,
    [int]$Port,
    [switch]$Listener,
    [switch]$TrackedListener
  )
  $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
  if (-not $process) { return $false }
  if ($process.ProcessName -notin @('node', 'python', 'python3', 'powershell', 'caddy')) { return $false }

  $ownership = Get-WorkspaceOwnership -ProcessId $ProcessId
  if ($ownership -eq 'workspace') { return $true }

  if ($Listener) {
    if ($Port -le 0 -or (Get-ListeningProcessId -Port $Port) -ne $ProcessId) { return $false }
    if ($ProcessId -eq $ManagedProcessId) { return $true }
    if ($ManagedProcessId -gt 0 -and (Test-SnapshotDescendant -ProcessId $ProcessId -AncestorId $ManagedProcessId)) {
      return $true
    }
    if ($ownership -eq 'foreign') { return $false }
    if ($TrackedListener -and $ManagedProcessId -le 0) {
      # Recovery path for a missing parent PID file: the listener PID was
      # durably recorded by start-all and still owns this service's exact port.
      return $true
    }
    $managed = Get-Process -Id $ManagedProcessId -ErrorAction SilentlyContinue
    if ($managed -and $managed.ProcessName -in @('python', 'python3') -and $process.ProcessName -in @('python', 'python3')) {
      try {
        return [Math]::Abs(($process.StartTime - $managed.StartTime).TotalSeconds) -le 20
      } catch {
        return $false
      }
    }
    return $false
  }

  if ($ownership -eq 'foreign') { return $false }

  # The exact PID came from this workspace's per-service PID file. With WMI
  # unavailable, constrain the fallback further by expected executable type;
  # port listeners are handled and validated separately above.
  if ($Name -in @('workers', 'telegram-bot', 'api', 'dashboard')) {
    return $process.ProcessName -eq 'node'
  }
  if ($Name -eq 'caddy') { return $process.ProcessName -eq 'caddy' }
  return $process.ProcessName -in @('python', 'python3', 'powershell')
}

function Stop-WorkspaceProcessTree([int]$ProcessId) {
  $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
  if (-not $process) { return }
  if ($WhatIf) {
    Write-Host "Would stop verified workspace PID $ProcessId ($($process.ProcessName))."
    return
  }
  if ($processTreeAvailable) {
    $children = @(
      $processSnapshot |
        Where-Object { [int]$_.ParentProcessId -eq $ProcessId } |
        Where-Object {
          $_.CommandLine -and $_.CommandLine.IndexOf($root, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
        } |
        Select-Object -ExpandProperty ProcessId
    )
    foreach ($childId in $children) {
      Stop-WorkspaceProcessTree -ProcessId ([int]$childId)
    }
  }
  Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
}

function Stop-ManagedService([string]$Name) {
  $pidPath = Join-Path $runtimeDirectory "$Name.pid"
  $listenerPidPath = Join-Path $runtimeDirectory "$Name.listener.pid"
  if (-not (Test-Path -LiteralPath $pidPath) -and -not (Test-Path -LiteralPath $listenerPidPath)) {
    Write-Host "$Name is not managed/running."
    return
  }

  $processId = 0
  if (Test-Path -LiteralPath $pidPath) {
    $idText = (Get-Content -LiteralPath $pidPath -Raw -ErrorAction SilentlyContinue).Trim()
    if (-not [int]::TryParse($idText, [ref]$processId)) {
      Write-Warning "$Name has an invalid PID file."
      $processId = 0
    }
  }

  $port = if ($servicePorts.ContainsKey($Name)) { [int]$servicePorts[$Name] } else { 0 }
  $listenerIds = @()
  $trackedListenerIds = @()
  if (Test-Path -LiteralPath $listenerPidPath) {
    $trackedListener = 0
    $trackedText = (Get-Content -LiteralPath $listenerPidPath -Raw -ErrorAction SilentlyContinue).Trim()
    if ([int]::TryParse($trackedText, [ref]$trackedListener) -and $trackedListener -gt 0) {
      $listenerIds += $trackedListener
      $trackedListenerIds += $trackedListener
    }
  }
  if ($port -gt 0) {
    $currentListener = Get-ListeningProcessId -Port $port
    if ($currentListener) { $listenerIds += [int]$currentListener }
  }
  $listenerIds = @($listenerIds | Select-Object -Unique)
  $refused = $false

  # Stop the exact uvicorn/base-interpreter listener before its small venv
  # launcher parent. This prevents orphan listeners without broad image-name or
  # system-wide port kills.
  foreach ($listenerId in $listenerIds) {
    if (-not (Get-Process -Id $listenerId -ErrorAction SilentlyContinue)) { continue }
    $isTrackedListener = $listenerId -in $trackedListenerIds
    if (-not (Test-SafeStopTarget -Name $Name -ProcessId $listenerId -ManagedProcessId $processId -Port $port -Listener -TrackedListener:$isTrackedListener)) {
      Write-Warning "Refusing to stop unverified listener PID $listenerId for $Name on port $port."
      $refused = $true
      continue
    }
    Stop-WorkspaceProcessTree -ProcessId $listenerId
  }

  if ($processId -gt 0 -and $processId -notin $listenerIds) {
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if ($process) {
      if (Test-SafeStopTarget -Name $Name -ProcessId $processId -ManagedProcessId $processId -Port $port) {
        Stop-WorkspaceProcessTree -ProcessId $processId
      } else {
        Write-Warning "Refusing to stop unverified managed PID $processId for $Name."
        $refused = $true
      }
    }
  }

  if ($WhatIf) {
    Write-Host "$Name stop preview completed."
  } elseif ($refused) {
    Write-Warning "$Name was not fully stopped because at least one PID failed workspace ownership checks."
  } else {
    Write-Host "$Name stopped."
  }

  if (-not $WhatIf -and -not $refused) {
    Remove-Item -LiteralPath $pidPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $listenerPidPath -Force -ErrorAction SilentlyContinue
  }
}

if (-not $WhatIf) {
  # This durable marker is written before either PID is stopped. The
  # supervisor observes it during backoff and while the child is running, so
  # an intentional stop can never race with an automatic Worker restart.
  New-Item -ItemType Directory -Force -Path $runtimeDirectory | Out-Null
  $workerStopPath = Join-Path $runtimeDirectory 'workers.stop'
  $temporaryStopPath = "$workerStopPath.$PID.tmp"
  Set-Content -LiteralPath $temporaryStopPath -Value ([datetime]::UtcNow.ToString('o')) -Encoding ascii
  Move-Item -LiteralPath $temporaryStopPath -Destination $workerStopPath -Force
}

foreach ($service in $services) {
  Stop-ManagedService -Name $service
}

if (-not $KeepMongoDB) {
  $mongo = Get-Service -Name 'MongoDB' -ErrorAction SilentlyContinue
  if (-not $mongo) {
    Write-Host 'MongoDB service was not found.'
  } elseif ($mongo.Status -eq 'Stopped') {
    Write-Host 'MongoDB is already stopped.'
  } elseif ($WhatIf) {
    Write-Host 'Would stop MongoDB service.'
  } else {
    try {
      Stop-Service -Name 'MongoDB' -Force -ErrorAction Stop
      Write-Host 'MongoDB stopped.'
    } catch {
      Write-Warning 'Project processes were stopped, but MongoDB needs an Administrator CMD to stop.'
    }
  }
} else {
  Write-Host 'MongoDB was left running.'
}

if ($WhatIf) {
  Write-Host 'Preview completed; no process or service was stopped.'
  exit 0
}

Start-Sleep -Milliseconds 500
$remainingPorts = @(
  foreach ($port in $ports) {
    if (Get-ListeningProcessId -Port $port) { $port }
  }
)

if ($remainingPorts.Count -gt 0) {
  Write-Warning "These project ports are still listening: $($remainingPorts -join ', '). Run CMD as Administrator and retry if needed."
} else {
  Write-Host 'Forex AI Trader is stopped.'
}
