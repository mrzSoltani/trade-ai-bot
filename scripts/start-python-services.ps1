$root = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $root '.env'
function Get-ProjectEnvValue([string]$Name, [string]$Fallback) {
  if (-not (Test-Path -LiteralPath $envPath)) { return $Fallback }
  $prefix = "$Name="
  $line = Get-Content -LiteralPath $envPath |
    Where-Object { $_.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) } |
    Select-Object -Last 1
  if (-not $line) { return $Fallback }
  return $line.Substring($prefix.Length).Trim()
}
$logicalCpuCount = [Math]::Max(1, [Environment]::ProcessorCount)
$safeMaximum = [Math]::Max(1, [int][Math]::Floor($logicalCpuCount / 2))
$requestedThreads = 2
$parsedThreads = 0
if ([int]::TryParse((Get-ProjectEnvValue 'SCIENTIFIC_CPU_THREADS' '2'), [ref]$parsedThreads)) {
  $requestedThreads = $parsedThreads
}
$scientificThreads = [Math]::Max(1, [Math]::Min($safeMaximum, $requestedThreads))
foreach ($name in @('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'TORCH_NUM_THREADS')) {
  Set-Item -Path "Env:$name" -Value ([string]$scientificThreads)
}
$env:TORCH_NUM_INTEROP_THREADS = Get-ProjectEnvValue 'TORCH_NUM_INTEROP_THREADS' '1'

$services = @(
  @{ Name = 'feature-engine'; Port = 5001 },
  @{ Name = 'trading-engine'; Port = 5002 },
  @{ Name = 'model-inference'; Port = 5003 },
  @{ Name = 'backtest-engine'; Port = 5004 },
  @{ Name = 'rl-lab'; Port = 5005 }
)
foreach ($service in $services) {
  $path = Join-Path $PSScriptRoot "..\services\$($service.Name)"
  Start-Process -FilePath python -ArgumentList '-m', 'uvicorn', 'app.main:app', '--host', '0.0.0.0', '--port', $service.Port -WorkingDirectory $path -WindowStyle Hidden
}
Write-Output 'Python services started in hidden processes. Use Docker Compose for a fully isolated stack.'
