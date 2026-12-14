param(
    [Parameter(Mandatory = $true)][string]$Directory,
    [Parameter(Mandatory = $true)][ValidateSet('terminal', 'release')][string]$Kind
)
# G0 fixture only. No service, training command, installation or persistent setting.
$ErrorActionPreference = 'Stop'
$spec = Get-Content -LiteralPath (Join-Path $Directory 'shell_launch.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$probePython = [string]$spec.python
$probeEntry = [string]$spec.host_matrix
$shellVersion = @{ version = $PSVersionTable.PSVersion.ToString(); edition = $PSVersionTable.PSEdition; pid = $PID; kind = $Kind }
[IO.File]::WriteAllText((Join-Path $Directory 'powershell.version.json'), ($shellVersion | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
& $probePython -B $probeEntry --role shell-snapshot --directory $Directory
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$probeDeadline = [DateTime]::UtcNow.AddSeconds(40)
while ([DateTime]::UtcNow -lt $probeDeadline) {
    $probeGate = Join-Path $Directory 'shell.allow_api.json'
    if (Test-Path -LiteralPath $probeGate) {
        $probeAuthorization = Get-Content -LiteralPath $probeGate -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($probeAuthorization.nonce -eq $spec.nonce) { break }
    }
    Start-Sleep -Milliseconds 50
}
if ([DateTime]::UtcNow -ge $probeDeadline) { exit 88 }
if ($Kind -eq 'terminal') {
    # Equivalent to a normal foreground `& python ...` from PowerShell.
    & $probePython -B ([string]$spec.probe) --role host --directory $Directory --mode selected_launch
} else {
    # One-shot launch bridge; it owns no Job/lock and never schedules anything.
    & $probePython -B $probeEntry --role release-launch --directory $Directory
}
$probeExit = $LASTEXITCODE
$returned = @{ nonce = $spec.nonce; child_exit_code = $probeExit; kind = $Kind }
[IO.File]::WriteAllText((Join-Path $Directory 'powershell.returned.json'), ($returned | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
# Test-only stand-in for returning to the user's prompt. It records a real
# console-close event, or exits on a matching file request. No product daemon.
& $probePython -B $probeEntry --role console-wait --directory $Directory
exit $LASTEXITCODE
