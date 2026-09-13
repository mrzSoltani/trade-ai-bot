[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [ValidateRange(1, 2147483647)]
  [int]$ExpectedWorkerPid,

  [ValidateRange(250, 10000)]
  [int]$PollMilliseconds = 500,

  [ValidateRange(1, 1440)]
  [int]$MaximumWaitMinutes = 720
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$runtimeRoot = Join-Path $projectRoot 'storage\runtime'
$workerPidPath = Join-Path $runtimeRoot 'workers.pid'
$heavyLockPath = Join-Path $runtimeRoot 'heavy-training.lock'
$checkpointPath = Join-Path $projectRoot 'storage\training-checkpoints\unified-neural-challenger-eurusd.json'
$statePath = Join-Path $runtimeRoot 'worker-safe-reload-state.json'
$expectedEntry = (Join-Path $projectRoot 'apps\workers\dist\main.js').ToLowerInvariant()
$deadline = [datetime]::UtcNow.AddMinutes($MaximumWaitMinutes)

function Write-ReloadState {
  param(
    [Parameter(Mandatory = $true)][string]$Status,
    [Parameter(Mandatory = $true)][string]$Detail,
    [hashtable]$Evidence = @{}
  )
  $payload = [ordered]@{
    contractVersion = 'worker-safe-reload-state-v1'
    status = $Status
    detail = $Detail
    expectedWorkerPid = $ExpectedWorkerPid
    updatedAt = [datetime]::UtcNow.ToString('o')
    evidence = $Evidence
  }
  $temporary = "$statePath.$PID.tmp"
  [IO.File]::WriteAllText(
    $temporary,
    ($payload | ConvertTo-Json -Depth 6 -Compress),
    [Text.UTF8Encoding]::new($false)
  )
  Move-Item -LiteralPath $temporary -Destination $statePath -Force
}

function Read-TrackedWorkerPid {
  if (-not (Test-Path -LiteralPath $workerPidPath)) { return $null }
  $parsed = 0
  if (-not [int]::TryParse((Get-Content -LiteralPath $workerPidPath -Raw).Trim(), [ref]$parsed)) {
    return $null
  }
  return $parsed
}

function Read-CompletedHeadCount {
  if (-not (Test-Path -LiteralPath $checkpointPath)) { return 0 }
  try {
    $checkpoint = Get-Content -LiteralPath $checkpointPath -Raw -Encoding UTF8 | ConvertFrom-Json
    return @($checkpoint.heads).Count
  } catch {
    return 0
  }
}

function Test-TrainingIdle {
  try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:5006/health' -TimeoutSec 3
    return $health.trainingBusy -eq $false
  } catch {
    return $false
  }
}

function Test-NoOpenPositions {
  try {
    $positions = Invoke-RestMethod -Uri 'http://127.0.0.1:5002/positions' -TimeoutSec 3
    return @($positions).Count -eq 0
  } catch {
    return $false
  }
}

function Test-ExpectedWorker {
  $tracked = Read-TrackedWorkerPid
  if ($tracked -ne $ExpectedWorkerPid) { return $false }
  $process = Get-CimInstance Win32_Process -Filter "ProcessId = $ExpectedWorkerPid" -ErrorAction SilentlyContinue
  if ($null -eq $process) { return $false }
  $commandLine = [string]$process.CommandLine
  return $commandLine.ToLowerInvariant().Contains($expectedEntry)
}

Write-ReloadState -Status 'waiting' -Detail 'Waiting for a durable neural checkpoint and an idle, flat runtime boundary.'

while ([datetime]::UtcNow -lt $deadline) {
  $trackedPid = Read-TrackedWorkerPid
  if ($trackedPid -ne $ExpectedWorkerPid) {
    Write-ReloadState -Status 'superseded' -Detail 'The tracked Worker PID changed before this watcher acted.' -Evidence @{
      observedWorkerPid = $trackedPid
    }
    exit 0
  }

  $completedHeads = Read-CompletedHeadCount
  $safe = $completedHeads -ge 1 `
    -and (Test-TrainingIdle) `
    -and -not (Test-Path -LiteralPath $heavyLockPath) `
    -and (Test-NoOpenPositions) `
    -and (Test-ExpectedWorker)

  if ($safe) {
    # Recheck after a short race window. If the next head/task has already
    # acquired either lock, the watcher returns to waiting without mutation.
    Start-Sleep -Milliseconds 250
    $stillSafe = (Read-CompletedHeadCount) -ge 1 `
      -and (Test-TrainingIdle) `
      -and -not (Test-Path -LiteralPath $heavyLockPath) `
      -and (Test-NoOpenPositions) `
      -and (Test-ExpectedWorker)
    if (-not $stillSafe) {
      Start-Sleep -Milliseconds $PollMilliseconds
      continue
    }

    Write-ReloadState -Status 'restarting' -Detail 'Durable checkpoint and flat idle boundary verified; stopping only the expected Worker child.' -Evidence @{
      completedHeads = $completedHeads
      openPositions = 0
      trainingBusy = $false
      heavyLockPresent = $false
    }
    Stop-Process -Id $ExpectedWorkerPid -Force

    $restartDeadline = [datetime]::UtcNow.AddMinutes(3)
    do {
      Start-Sleep -Milliseconds 500
      $newPid = Read-TrackedWorkerPid
      if ($null -ne $newPid -and $newPid -ne $ExpectedWorkerPid) {
        $newProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $newPid" -ErrorAction SilentlyContinue
        if ($null -ne $newProcess -and ([string]$newProcess.CommandLine).ToLowerInvariant().Contains($expectedEntry)) {
          Write-ReloadState -Status 'complete' -Detail 'Supervisor started the current Worker build at the safe boundary.' -Evidence @{
            previousWorkerPid = $ExpectedWorkerPid
            newWorkerPid = $newPid
            completedHeads = $completedHeads
          }
          exit 0
        }
      }
    } while ([datetime]::UtcNow -lt $restartDeadline)

    Write-ReloadState -Status 'restart_unconfirmed' -Detail 'Expected Worker stopped safely, but the supervisor restart was not confirmed before the bounded deadline.' -Evidence @{
      previousWorkerPid = $ExpectedWorkerPid
      completedHeads = $completedHeads
    }
    exit 2
  }

  Start-Sleep -Milliseconds $PollMilliseconds
}

Write-ReloadState -Status 'timed_out' -Detail 'No safe reload boundary was observed before the bounded wait expired; no process was changed.' -Evidence @{
  completedHeads = Read-CompletedHeadCount
  trackedWorkerPid = Read-TrackedWorkerPid
}
exit 3
