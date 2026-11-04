$ErrorActionPreference = 'Stop'
$project = 'D:\Projects\AirTrafficLLM'
$python = Join-Path $project 'envs\finetune-test\python.exe'
$root = Join-Path $project 'evaluation'
$data = Join-Path $root 'data'
$predictions = Join-Path $root 'predictions'
$results = Join-Path $root 'results'
$model = 'D:\Models\Qwen2.5-1.5B-Instruct'
New-Item -ItemType Directory -Force $results | Out-Null

$jobs = @(
    @{ Name = 'teacher_test_round'; Gpu = 0; Split = 'test'; Pred = 'teacher'; Tol = 'round' },
    @{ Name = 'raw_test_task'; Gpu = 1; Split = 'test'; Pred = (Join-Path $predictions 'predictions_shared_test.jsonl'); Tol = 'task' },
    @{ Name = 'raw_val_task'; Gpu = 2; Split = 'val'; Pred = (Join-Path $predictions 'predictions_shared_val.jsonl'); Tol = 'task' }
)
$processes = @()
foreach ($job in $jobs) {
    $args = @(
        '-m', 'evaluation.extract',
        '--test', (Join-Path $data "summary_$($job.Split).jsonl"),
        '--train', (Join-Path $data 'summary_train.jsonl'),
        '--pred', $job.Pred,
        '--out', (Join-Path $results $job.Name),
        '--model', $model,
        '--device', "cuda:$($job.Gpu)",
        '--tol', $job.Tol
    )
    $processes += [pscustomobject]@{
        Name = $job.Name
        Process = (Start-Process -FilePath $python -ArgumentList $args `
            -WorkingDirectory $project -PassThru `
            -RedirectStandardOutput (Join-Path $results "$($job.Name).log") `
            -RedirectStandardError (Join-Path $results "$($job.Name).err"))
    }
}
$codes = @{}
foreach ($entry in $processes) {
    $entry.Process.WaitForExit()
    $entry.Process.Refresh()
    $codes[$entry.Name] = $entry.Process.ExitCode
}
$codes | ConvertTo-Json | Set-Content (Join-Path $results 'exit_codes.json')
if (@($codes.Values | Where-Object { $_ -ne 0 }).Count -gt 0) { exit 1 }
exit 0
