param(
    [ValidateSet('lysios-131072-fp8-r12','lysios-131072-fp8-r13','rollback')]
    [Parameter(Mandatory=$true)]
    [string]$Profile,
    [string]$AppRoot = $env:LYSIOS_APP_ROOT,
    [string]$TaskName = 'Lysios Local Inference',
    [string]$Endpoint = 'http://127.0.0.1:8080',
    [string]$ModelId = 'qwen4-35b-a3b'
)
# Reversible Windows Scheduled Task profile switcher for Lysios Round 12 / Round 13.
# Enforces authoritative /v1/stats.queue idle verification under a named mutex and mutates User
# environment variables strictly after stopping the idle listener inside a rollback-protected block.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if ([string]::IsNullOrWhiteSpace($AppRoot)) {
    throw 'Supply -AppRoot <path> or set LYSIOS_APP_ROOT before running promote_profile_template.ps1.'
}
$uriObj = [Uri]$Endpoint
if (!$uriObj.IsAbsoluteUri -or $uriObj.Scheme -ne 'http' -or $uriObj.Host -ne '127.0.0.1' -or
    $uriObj.UserInfo -or $uriObj.AbsolutePath -ne '/' -or $uriObj.Query -or $uriObj.Fragment) {
    throw 'Supply an HTTP loopback origin such as http://127.0.0.1:8080.'
}
if ($ModelId -notmatch '^[a-zA-Z0-9][a-zA-Z0-9._-]*$') {
    throw 'ModelId must be a local model alias without whitespace or quotes.'
}
$Endpoint = $uriObj.GetLeftPart([UriPartial]::Authority)

$backup = Join-Path $AppRoot 'backups\previous-task-action.json'

$baseLoopEnvKeys = @(
    'SEPPIA_LOOP_ADAPTER',
    'SEPPIA_LOOP_DEPTH',
    'SEPPIA_LOOP_AUTO_EFFORT',
    'SEPPIA_LOOP_HIGH_DEPTH',
    'SEPPIA_DEFAULT_LOOP_BREAK',
    'SEPPIA_VERIFY_THRESHOLD'
)

$r13ExtraEnvKeys = @(
    'SEPPIA_EXACT_WIDE',
    'SEPPIA_FAST_EXACT_DOWN',
    'SEPPIA_FAST_EXACT_LMHEAD',
    'SEPPIA_FAST_EXACT_DENSE',
    'SEPPIA_OVERLAP_RB',
    'SEPPIA_HIST_BYPASS',
    'SEPPIA_HIST_MIN_PROMPT',
    'SEPPIA_HIST_MIN_GEN',
    'SEPPIA_HIST_MAX_K',
    'SEPPIA_DFLASH_TC',
    'SEPPIA_DFLASH_BLOCK_SIZE',
    'SEPPIA_DFLASH_ADAPTIVE_B16',
    'SEPPIA_SPARSE_WIDTHS',
    'SEPPIA_VERIFY_MODE',
    'SEPPIA_AV_MIN_K',
    'SEPPIA_AV_ONLINE_COST',
    'SEPPIA_AV_LR',
    'SEPPIA_AV_INIT_W',
    'SEPPIA_AV_B_SLOTS',
    'SEPPIA_AV_COSTS'
)

$allManagedEnvKeys = $baseLoopEnvKeys + $r13ExtraEnvKeys

function Clear-R13ExtraEnv {
    foreach ($ek in $r13ExtraEnvKeys) {
        [Environment]::SetEnvironmentVariable($ek, $null, 'User')
    }
}

function Set-R13CalibratedEnv {
    $shortCosts = '5.9674,5.9139,6.4842,6.9077,7.4588,8.0602,8.5656,9.0406,9.8432,10.6458,11.4484,12.2510,12.7913,13.3316,13.8719,14.4122'
    $sparseCosts = '6.5722,6.5843,7.1068,7.4573,8.2410,8.8410,9.6760,10.2470,10.8873,11.5276,12.1679,12.8082,13.4076,14.0069,14.6062,15.2056'
    $costs4Bkt = "$shortCosts;$sparseCosts;$sparseCosts;$sparseCosts"
    $bSlotsStock = '-0.4101,-0.3783,-0.4329,-0.7612,-0.5090,-0.1865,-0.1642,-0.1822,-0.0015,-0.2844,-0.4193,0.0105,-0.1178,-0.0083,-0.2026,-0.2026'

    [Environment]::SetEnvironmentVariable('SEPPIA_EXACT_WIDE', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_FAST_EXACT_DOWN', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_FAST_EXACT_LMHEAD', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_FAST_EXACT_DENSE', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_OVERLAP_RB', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_HIST_BYPASS', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_HIST_MIN_PROMPT', '12', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_HIST_MIN_GEN', '16', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_HIST_MAX_K', '15', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_DFLASH_TC', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_DFLASH_BLOCK_SIZE', '16', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_DFLASH_ADAPTIVE_B16', '3', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_SPARSE_WIDTHS', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_VERIFY_MODE', 'hybridspec', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_MIN_K', '1', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_ONLINE_COST', '0', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_LR', '0.04', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_INIT_W', '0.8966', 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_B_SLOTS', $bSlotsStock, 'User')
    [Environment]::SetEnvironmentVariable('SEPPIA_AV_COSTS', $costs4Bkt, 'User')
}

function Wait-Ready([int]$ExpectedCtx) {
    $deadline = [DateTime]::UtcNow.AddSeconds(55)
    do {
        try {
            $models = Invoke-RestMethod -Uri "$Endpoint/v1/models" -TimeoutSec 2
            $selected = $models.data | Where-Object id -eq $ModelId | Select-Object -First 1
            if ($selected -and (!$ExpectedCtx -or $selected.max_model_len -eq $ExpectedCtx)) { return $true }
        } catch {}
        Start-Sleep -Milliseconds 400
    } while ([DateTime]::UtcNow -lt $deadline)
    return $false
}

function Stop-Idle([switch]$Unready) {
    if ((Get-ScheduledTask -TaskName $TaskName).State -ne 'Running') { return }
    $queue = $null
    try {
        $queue = (Invoke-RestMethod -Uri "$Endpoint/v1/stats" -TimeoutSec 3).queue
    } catch {
        if (!$Unready) { throw }
    }
    if ($null -ne $queue) {
        $waiting = $queue.waiting
        if ($queue.running -isnot [bool] -or
            ($waiting -isnot [int] -and $waiting -isnot [long]) -or $waiting -lt 0) {
            throw 'Endpoint returned invalid /v1/stats.queue data.'
        }
        if ($queue.running -or $waiting -gt 0) {
            throw 'Endpoint has an active or waiting request in /v1/stats.queue.'
        }
    } elseif (!$Unready) {
        throw 'Authoritative /v1/stats.queue unavailable; refusing to stop active task.'
    }
    if (!$Unready) {
        $health = Invoke-RestMethod -Uri "$Endpoint/health" -TimeoutSec 3
        if ($health.running -gt 0 -or $health.waiting -gt 0) {
            throw 'Endpoint has an active request in /health.'
        }
    }
    Stop-ScheduledTask -TaskName $TaskName
    $deadline = [DateTime]::UtcNow.AddSeconds(12)
    while ((Get-ScheduledTask -TaskName $TaskName).State -eq 'Running') {
        if ([DateTime]::UtcNow -gt $deadline) { throw 'The previous Scheduled Task did not stop.' }
        Start-Sleep -Milliseconds 300
    }
}

function Set-Action($Spec) {
    $action = New-ScheduledTaskAction -Execute $Spec.Execute -Argument $Spec.Arguments -WorkingDirectory $Spec.WorkingDirectory
    Set-ScheduledTask -TaskName $TaskName -Action $action | Out-Null
    Start-ScheduledTask -TaskName $TaskName
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\LysiosProfileTransition')
if (!$mutex.WaitOne(0)) { throw 'Another profile state transition is already in progress.' }
try {
    $current = Get-ScheduledTask -TaskName $TaskName
    $prevUserEnv = @{}
    $curU = [Environment]::GetEnvironmentVariables('User')
    foreach ($ek in $allManagedEnvKeys) {
        $prevUserEnv[$ek] = if ($curU.ContainsKey($ek)) { $curU[$ek] } else { $null }
    }

    if ($Profile -eq 'rollback') {
        if (!(Test-Path -LiteralPath $backup)) { throw "Backup file not found: $backup" }
        $previous = Get-Content -LiteralPath $backup -Raw | ConvertFrom-Json
        Stop-Idle
        Clear-R13ExtraEnv
        Set-Action $previous
        if (!(Wait-Ready 0)) { throw 'Rollback server did not reach readiness.' }
        Write-Output 'Pre-Seppia backup action restored.'
        return
    }

    $round13 = ($Profile -eq 'lysios-131072-fp8-r13')
    $runtimeDir = if ($round13) { Join-Path $AppRoot 'runtimes\seppia-v050-round13' } else { Join-Path $AppRoot 'runtimes\seppia-v050-round12' }
    $adapterPath = Join-Path $AppRoot 'adapters\loop-adapter\loop_adapter_mlx.safetensors'
    $seppia = Get-ChildItem -LiteralPath $runtimeDir -Recurse -Filter seppia.exe | Select-Object -First 1
    $model = Join-Path $AppRoot 'models\lysios-ud-iq4-xs\Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf'
    $ple = $model.Replace('-00001-of-', '-00002-of-')
    $draft = Join-Path $AppRoot 'drafter\dflash2'

    if (!$seppia -or !(Test-Path -LiteralPath $model) -or !(Test-Path -LiteralPath $ple) -or
        !(Test-Path -LiteralPath $adapterPath) -or !(Test-Path -LiteralPath (Join-Path $draft 'model.safetensors'))) {
        throw 'One or more pinned runtime, GGUF shard, drafter, or loop-adapter files are missing.'
    }

    $next = [pscustomobject]@{
        Execute = $seppia.FullName
        WorkingDirectory = $seppia.DirectoryName
        Arguments = ('serve "{0}" --embed-host --ctx 131072 --quant kv=fp8,draft=int8 --host {1} --port {2} --model-id {3} --temperature 1 --top-p 0.95 --top-k 20 --drafter dflash2 --drafter-path "{4}"' -f
            $model, $uriObj.Host, $uriObj.Port, $ModelId, $draft)
    }

    Stop-Idle
    try {
        [Environment]::SetEnvironmentVariable('SEPPIA_LOOP_ADAPTER', $adapterPath, 'User')
        [Environment]::SetEnvironmentVariable('SEPPIA_LOOP_DEPTH', '1', 'User')
        [Environment]::SetEnvironmentVariable('SEPPIA_LOOP_AUTO_EFFORT', '1', 'User')
        [Environment]::SetEnvironmentVariable('SEPPIA_LOOP_HIGH_DEPTH', '1', 'User')
        [Environment]::SetEnvironmentVariable('SEPPIA_DEFAULT_LOOP_BREAK', '1', 'User')
        [Environment]::SetEnvironmentVariable('SEPPIA_VERIFY_THRESHOLD', '0.25', 'User')
        if ($round13) {
            Set-R13CalibratedEnv
        } else {
            Clear-R13ExtraEnv
        }
        Set-Action $next
        if (!(Wait-Ready 131072)) { throw 'Server failed to advertise the requested model and 131072 context.' }
        Write-Output "Lysios is live on profile $Profile (131072 context, fp8 KV, draft=int8)."
    } catch {
        Stop-Idle -Unready
        foreach ($ek in $allManagedEnvKeys) {
            [Environment]::SetEnvironmentVariable($ek, $prevUserEnv[$ek], 'User')
        }
        Set-Action $current.Actions[0]
        if (!(Wait-Ready 0)) { throw 'Automatic rollback did not reach readiness.' }
        throw
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
