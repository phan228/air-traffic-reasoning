$project = 'D:\Projects\AirTrafficLLM'
$python = Join-Path $project 'envs\finetune-test\python.exe'
$trainer = Join-Path $project 'training\train_raw_lora.py'
$output = Join-Path $project 'runs\raw_lora_4gpu_v2'
$resume = Join-Path $project 'runs\raw_lora_4gpu_v1\checkpoint-step000800'
$log = Join-Path $project 'runs\raw_lora_4gpu_v2.log'

New-Item -ItemType Directory -Force (Join-Path $project 'runs') | Out-Null
& $python $trainer `
    --output $output `
    --resume $resume `
    --epochs 1 `
    --lr 5e-5 `
    --allow-lr-change `
    --max-grad-norm 1.0 `
    --max-nonfinite-steps 5 `
    --eval-samples 128 `
    --eval-before-train `
    --eval-every 100 `
    --save-every 100 `
    --log-every 10 *> $log
exit $LASTEXITCODE
