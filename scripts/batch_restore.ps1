#Requires -Version 5.1
<#
.SYNOPSIS
Restore a directory of WAV files with Apollo followed by AudioSR.
.DESCRIPTION
Calls the packaged native launcher. Python, model dependencies and model files
are prepared automatically. Every intermediate is retained by the batch runner.
.EXAMPLE
.\scripts\batch_restore.ps1 -InputDir "D:\Music\Source" -OutputDir "D:\Music\Restored" -Backend rocm -Recursive
.EXAMPLE
.\scripts\batch_restore.ps1 -InputDir "D:\Music\Source" -OutputDir "D:\Music\Restored" -Backend rocm -Recursive -Resume
.EXAMPLE
.\scripts\batch_restore.ps1 -InputDir "D:\Music\Source" -OutputDir "D:\Music\Retried" -RetryFailedFrom "D:\Music\Restored" -Backend rocm -Recursive
#>
[CmdletBinding()]
param(
    [string]$InputDir,
    [string]$OutputDir,
    [string]$RetryFailedFrom,
    [ValidateSet('auto', 'cpu', 'rocm', 'cuda', 'mps')]
    [string]$Backend = 'auto',
    [string]$RuntimeDir,
    [string]$ModelDir,
    [switch]$Recursive,
    [switch]$Resume,
    [switch]$FailFast,
    [double]$ApolloStrength = 0.25,
    [double]$AudioSrStrength = 0.25,
    [double]$Cutoff = 12000,
    [double]$Transition = 2000,
    [double]$ResidualDb = -12,
    [double]$CeilingDbfs = -1,
    [switch]$RemoveDc,
    [int]$AudioSrSteps = 50,
    [long]$Seed = 42,
    [int]$Threads = 4,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function ConvertTo-InvariantNumber {
    param([System.IFormattable]$Value)
    if ($Value -is [double]) {
        return $Value.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
    }
    return $Value.ToString($null, [Globalization.CultureInfo]::InvariantCulture)
}

function ConvertTo-WindowsArgument {
    param([string]$Value)
    # Windows PowerShell 5.1 lacks ProcessStartInfo.ArgumentList. Encode one
    # argument using the standard Windows CRT backslash/quote rules; no shell
    # or expression evaluation participates in launching the native executable.
    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append('"')
    $backslashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq [char]92) {
            $backslashes++
            continue
        }
        if ($character -eq [char]34) {
            [void]$builder.Append([char]92, (2 * $backslashes + 1))
            [void]$builder.Append([char]34)
        } else {
            [void]$builder.Append([char]92, $backslashes)
            [void]$builder.Append($character)
        }
        $backslashes = 0
    }
    [void]$builder.Append([char]92, (2 * $backslashes))
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Resolve-DirectoryArgument {
    param([string]$Value)
    # Resolve relative paths against PowerShell's current location, which can
    # differ from the process-level current directory used by native children.
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Value)
}

$process = $null
$started = $false
$exitCode = 1
try {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
        throw 'This PowerShell wrapper is for Windows. Use sonora-restore --batch-restore directly on Linux or macOS.'
    }
    $packageDir = Split-Path -Parent $PSScriptRoot
    $executable = Join-Path $packageDir 'sonora-restore.exe'
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw 'The packaged sonora-restore.exe is missing. Extract the entire release archive before running this script.'
    }
    $nativeArguments = [System.Collections.Generic.List[string]]::new()
    $nativeArguments.Add('--batch-restore')
    if ($Help) {
        $nativeArguments.Add('--help')
    } else {
        if ([string]::IsNullOrWhiteSpace($InputDir) -or [string]::IsNullOrWhiteSpace($OutputDir)) {
            throw '-InputDir and -OutputDir are required. Use -Help to see the native batch options.'
        }
        foreach ($value in @('--input-dir', (Resolve-DirectoryArgument $InputDir),
                '--output-dir', (Resolve-DirectoryArgument $OutputDir),
                '--backend', $Backend.ToLowerInvariant(),
                '--apollo-strength', (ConvertTo-InvariantNumber $ApolloStrength),
                '--audiosr-strength', (ConvertTo-InvariantNumber $AudioSrStrength),
                '--cutoff', (ConvertTo-InvariantNumber $Cutoff),
                '--transition', (ConvertTo-InvariantNumber $Transition),
                '--residual-db', (ConvertTo-InvariantNumber $ResidualDb),
                '--ceiling-dbfs', (ConvertTo-InvariantNumber $CeilingDbfs),
                '--audiosr-steps', (ConvertTo-InvariantNumber $AudioSrSteps),
                '--seed', (ConvertTo-InvariantNumber $Seed),
                '--threads', (ConvertTo-InvariantNumber $Threads))) {
            $nativeArguments.Add($value)
        }
        if (-not [string]::IsNullOrWhiteSpace($RuntimeDir)) {
            $nativeArguments.Add('--runtime-dir')
            $nativeArguments.Add((Resolve-DirectoryArgument $RuntimeDir))
        }
        if (-not [string]::IsNullOrWhiteSpace($ModelDir)) {
            $nativeArguments.Add('--model-dir')
            $nativeArguments.Add((Resolve-DirectoryArgument $ModelDir))
        }
        if (-not [string]::IsNullOrWhiteSpace($RetryFailedFrom)) {
            $nativeArguments.Add('--retry-failed-from')
            $nativeArguments.Add((Resolve-DirectoryArgument $RetryFailedFrom))
        }
        if ($Recursive) { $nativeArguments.Add('--recursive') }
        if ($Resume) { $nativeArguments.Add('--resume') }
        if ($FailFast) { $nativeArguments.Add('--fail-fast') }
        if ($RemoveDc) { $nativeArguments.Add('--remove-dc') }
    }

    $encoding = New-Object System.Text.UTF8Encoding($false)
    [Console]::OutputEncoding = $encoding
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $executable
    $start.WorkingDirectory = $packageDir
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = $encoding
    $start.StandardErrorEncoding = $encoding
    if ($null -ne $start.PSObject.Properties['ArgumentList']) {
        foreach ($argument in $nativeArguments) { $start.ArgumentList.Add($argument) }
    } else {
        $quoted = foreach ($argument in $nativeArguments) { ConvertTo-WindowsArgument $argument }
        $start.Arguments = $quoted -join ' '
    }
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $start
    $started = $process.Start()
    if (-not $started) { throw 'Could not start Sonora Restore.' }
    $stdout = $process.StandardOutput.ReadLineAsync()
    $stderr = $process.StandardError.ReadLineAsync()
    while ($null -ne $stdout -or $null -ne $stderr -or -not $process.HasExited) {
        if ($null -ne $stdout -and $stdout.IsCompleted) {
            $line = $stdout.GetAwaiter().GetResult()
            if ($null -eq $line) { $stdout = $null }
            else {
                [Console]::Out.WriteLine($line)
                $stdout = $process.StandardOutput.ReadLineAsync()
            }
        }
        if ($null -ne $stderr -and $stderr.IsCompleted) {
            $line = $stderr.GetAwaiter().GetResult()
            if ($null -eq $line) { $stderr = $null }
            else {
                [Console]::Error.WriteLine($line)
                $stderr = $process.StandardError.ReadLineAsync()
            }
        }
        if ($null -ne $stdout -or $null -ne $stderr -or -not $process.HasExited) {
            Start-Sleep -Milliseconds 20
        }
    }
    $process.WaitForExit()
    $exitCode = $process.ExitCode
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    $exitCode = 1
} finally {
    if ($started -and $null -ne $process -and -not $process.HasExited) {
        # Ctrl+C also reaches finally. Terminating this owned native process
        # closes its KILL_ON_JOB_CLOSE handles and ends the active child tree.
        $process.Kill()
        $process.WaitForExit()
    }
    if ($null -ne $process) { $process.Dispose() }
}
exit $exitCode
