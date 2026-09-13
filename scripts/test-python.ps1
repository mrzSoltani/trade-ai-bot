$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv312\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }

& $python -m compileall -q (Join-Path $root 'services')
if ($LASTEXITCODE -ne 0) { throw 'Python compileall failed.' }

$suites = @(
  'backtest-engine',
  'feature-engine',
  'rl-lab',
  'trading-engine',
  'model-training',
  'model-inference',
  'foundation-model',
  'specialist-models'
)
foreach ($service in $suites) {
  $directory = Join-Path $root "services\$service"
  $tests = Join-Path $directory 'tests'
  if (-not (Test-Path -LiteralPath $tests)) { continue }
  # Tests must never contend with or reclaim the real runtime training lease.
  # A live PatchTST/TabM/PPO fit can legitimately hold the production lock
  # while CI/unit tests exercise endpoint error handling in another process.
  $previousTrainingLock = $env:HEAVY_TRAINING_LOCK_PATH
  $runtimeRoot = [System.IO.Path]::GetFullPath((Join-Path $root 'storage\runtime'))
  $testTrainingLock = [System.IO.Path]::GetFullPath((Join-Path $runtimeRoot "test-heavy-training-$service-$PID.lock"))
  if (-not $testTrainingLock.StartsWith($runtimeRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Test training lock escaped runtime root: $testTrainingLock"
  }
  $env:HEAVY_TRAINING_LOCK_PATH = $testTrainingLock
  Push-Location $directory
  try {
    & $python -m unittest discover -s tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { throw "Python tests failed: $service" }
  } finally {
    Pop-Location
    if ($null -eq $previousTrainingLock) {
      Remove-Item Env:HEAVY_TRAINING_LOCK_PATH -ErrorAction SilentlyContinue
    } else {
      $env:HEAVY_TRAINING_LOCK_PATH = $previousTrainingLock
    }
    $testLockExists = Test-Path -LiteralPath $testTrainingLock
    $safeTestLockName = [System.IO.Path]::GetFileName($testTrainingLock).StartsWith('test-heavy-training-')
    if ($testLockExists -and $safeTestLockName) {
      Remove-Item -LiteralPath $testTrainingLock -Recurse -Force
    }
  }
}
