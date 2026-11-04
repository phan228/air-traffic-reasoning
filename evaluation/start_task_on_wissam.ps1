$ErrorActionPreference = 'Stop'
$taskName = 'AirTrafficLLM-SharedEvaluator'
$launcher = 'D:\Projects\AirTrafficLLM\evaluation\run_on_wissam.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File $launcher"
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1)
$principal = New-ScheduledTaskPrincipal -UserId 'exx' -LogonType S4U -RunLevel Limited
$settings = (Get-ScheduledTask -TaskName 'AirTrafficLLM-RawLoRA-v2').Settings
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State
