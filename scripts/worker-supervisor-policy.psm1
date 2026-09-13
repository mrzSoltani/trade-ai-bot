Set-StrictMode -Version Latest

function Get-WorkerRestartDecision {
  [CmdletBinding()]
  param(
    [Parameter(Mandatory = $true)]
    [AllowEmptyCollection()]
    [object[]]$CrashTimes,

    [Parameter(Mandatory = $true)]
    [datetime]$Now,

    [ValidateRange(1, 86400)]
    [int]$WindowSeconds = 900,

    [ValidateRange(0, 100)]
    [int]$MaximumRestarts = 5,

    [ValidateNotNullOrEmpty()]
    [int[]]$BackoffSeconds = @(2, 5, 15, 30, 60)
  )

  $cutoff = $Now.ToUniversalTime().AddSeconds(-$WindowSeconds)
  $recent = @(
    $CrashTimes |
      ForEach-Object {
        if ($_ -is [datetime]) { $_.ToUniversalTime() }
        else { [datetime]::Parse([string]$_).ToUniversalTime() }
      } |
      Where-Object { $_ -gt $cutoff -and $_ -le $Now.ToUniversalTime() } |
      Sort-Object
  )
  $recent += $Now.ToUniversalTime()

  $allowed = $recent.Count -le $MaximumRestarts
  $delay = 0
  if ($allowed -and $recent.Count -gt 0) {
    $index = [Math]::Min($recent.Count - 1, $BackoffSeconds.Count - 1)
    $delay = [Math]::Max(0, [int]$BackoffSeconds[$index])
  }

  return [pscustomobject]@{
    Allowed = $allowed
    DelaySeconds = $delay
    RecentCrashCount = $recent.Count
    CrashTimes = @($recent)
  }
}

Export-ModuleMember -Function Get-WorkerRestartDecision
