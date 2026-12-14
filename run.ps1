param(
    [switch]$CompatibleBLAS,
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArgs
)
$ErrorActionPreference = 'Stop'
if ($CompatibleBLAS) {
    $env:OPENBLAS_CORETYPE = 'Haswell'
    $env:OPENBLAS_NUM_THREADS = '1'
}
if (-not $PythonArgs) { $PythonArgs = @('--check') }
& python (Join-Path $PSScriptRoot 'test.py') @PythonArgs
exit $LASTEXITCODE
