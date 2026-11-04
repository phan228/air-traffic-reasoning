$project = 'D:\Projects\AirTrafficLLM'
$python = Join-Path $project 'envs\finetune-test\python.exe'
$evaluator = Join-Path $PSScriptRoot 'evaluate_raw.py'
$adapter = Join-Path $project 'runs\raw_lora_4gpu_v2\checkpoint-step004000'
$output = Join-Path $project 'runs\raw_lora_eval_step4000'

New-Item -ItemType Directory -Force $output | Out-Null
$processes = @()
foreach ($gpu in 0..3) {
    $arguments = @(
        $evaluator, '--adapter', $adapter, '--output', $output,
        '--gpu', [string]$gpu, '--workers', '4', '--max-new-tokens', '192',
        '--splits', 'val', 'test'
    )
    $processes += Start-Process -FilePath $python -ArgumentList $arguments `
        -WorkingDirectory $project -PassThru `
        -RedirectStandardOutput (Join-Path $output "gpu$gpu.log") `
        -RedirectStandardError (Join-Path $output "gpu$gpu.err")
}

$failed = $false
foreach ($process in $processes) {
    $process.WaitForExit()
    $process.Refresh()
    if ($process.ExitCode -ne 0) {
        Write-Error "Evaluation process $($process.Id) failed with exit code $($process.ExitCode)"
        $failed = $true
    }
}
if ($failed) { exit 1 }
exit 0
