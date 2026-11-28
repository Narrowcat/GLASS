# Run locally on the laptop. No password is read, saved, or embedded.
param([switch]$NoPause)
$ErrorActionPreference = 'Stop'

function Add-LaptopPasswordRule([string]$Text) {
    $begin = '# GPUWBPP laptop password access BEGIN'
    $end = '# GPUWBPP laptop password access END'
    $pattern = '(?ms)^' + [regex]::Escape($begin) + '\r?\n.*?^' + [regex]::Escape($end) + '\r?\n?'
    $clean = [regex]::Replace($Text, $pattern, '')
    $newline = if ($clean.Contains("`r`n")) { "`r`n" } else { "`n" }
    $rule = @(
        $begin, 'Match User 22507', '    PasswordAuthentication yes',
        # Space-separated alternatives: one public key OR one password.
        # Windows 9.5 rejects "any" here when global methods already exist.
        '    AuthenticationMethods publickey password', 'Match all', $end, ''
    ) -join $newline
    # Keep all global directives global, and precede any existing Match rules.
    $firstMatch = [regex]::Match($clean, '(?im)^\s*Match\s+')
    if ($firstMatch.Success) {
        return $clean.Insert($firstMatch.Index, $rule)
    }
    return $clean.TrimEnd([char[]]"`r`n") + $newline + $rule
}

if ($MyInvocation.InvocationName -eq '.') { return }
$exitCode = 0
$stage = $null
try {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        $arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '"'
        if ($NoPause) { $arguments += ' -NoPause' }
        $child = Start-Process -FilePath "$PSHOME/powershell.exe" -ArgumentList $arguments -Verb RunAs -Wait -PassThru
        exit $child.ExitCode
    }
    $account = Get-LocalUser -Name '22507' -ErrorAction Stop
    if (-not $account.Enabled) { throw 'Local account 22507 is disabled. No changes made.' }
    $service = Get-CimInstance -ClassName Win32_Service -Filter "Name='sshd'"
    if (-not $service) { throw 'OpenSSH Server service sshd is not installed. No changes made.' }
    if ($service.PathName -match '(?i)(?:^|\s)-f(?:\s|$)') {
        throw 'sshd uses a custom config path. No changes made; report its service PathName.'
    }
    $exeMatch = [regex]::Match($service.PathName, '^\s*"([^"]+\.exe)"|^\s*(.+?\.exe)(?:\s|$)', 'IgnoreCase')
    if (-not $exeMatch.Success) { throw 'Cannot identify sshd executable. No changes made.' }
    $sshd = if ($exeMatch.Groups[1].Success) { $exeMatch.Groups[1].Value } else { $exeMatch.Groups[2].Value }
    if (-not (Test-Path -LiteralPath $sshd -PathType Leaf)) { throw 'sshd executable not found. No changes made.' }
    $config = Join-Path $env:ProgramData 'ssh/sshd_config'
    $original = [IO.File]::ReadAllBytes($config)
    $text = [IO.File]::ReadAllText($config)
    $candidate = Add-LaptopPasswordRule $text
    $stage = $config + '.gpuwbpp-check-' + [guid]::NewGuid().ToString('N')
    [IO.File]::WriteAllText($stage, $candidate, [Text.UTF8Encoding]::new($false))
    $syntax = & $sshd -t -f $stage 2>&1
    if ($LASTEXITCODE -ne 0) { throw ('Candidate config rejected: ' + ($syntax -join "`n")) }
    $effective = & $sshd -T -f $stage -C 'user=22507,host=localhost,addr=127.0.0.1' 2>&1
    if ($LASTEXITCODE -ne 0 -or -not ($effective -contains 'passwordauthentication yes') -or
        -not ($effective -contains 'authenticationmethods publickey password')) {
        throw ('Password-only login was not enabled for 22507: ' + ($effective -join "`n"))
    }
    # Do not overwrite a concurrently edited configuration.
    $current = [IO.File]::ReadAllBytes($config)
    if ([Convert]::ToBase64String($current) -cne [Convert]::ToBase64String($original)) {
        throw 'sshd_config changed while being checked. No changes made.'
    }
    $backup = $config + '.before-gpuwbpp-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
    Copy-Item -LiteralPath $config -Destination $backup -ErrorAction Stop
    Set-Acl -LiteralPath $backup -AclObject (Get-Acl -LiteralPath $config)
    try {
        # Write through the existing file to preserve its access control entries.
        [IO.File]::WriteAllBytes($config, [IO.File]::ReadAllBytes($stage))
        Restart-Service -Name sshd -ErrorAction Stop
        (Get-Service -Name sshd).WaitForStatus('Running', [TimeSpan]::FromSeconds(15))
    } catch {
        $failure = $_
        [IO.File]::WriteAllBytes($config, $original)
        try { Restart-Service -Name sshd -ErrorAction Stop } catch { Write-Warning $_.Exception.Message }
        throw ('Original config restored after failure: ' + $failure.Exception.Message)
    }
    Write-Host 'SUCCESS: SSH password login is enabled for local user 22507.' -ForegroundColor Green
    Write-Host "Original config backup: $backup"
} catch {
    $exitCode = 1
    Write-Host ('FAILED: ' + $_.Exception.Message) -ForegroundColor Red
    Write-Host "Current Windows identity: $([Security.Principal.WindowsIdentity]::GetCurrent().Name)"
} finally {
    if ($stage -and (Test-Path -LiteralPath $stage)) { Remove-Item -LiteralPath $stage -ErrorAction SilentlyContinue }
}
if (-not $NoPause) { [void](Read-Host 'Press Enter to close') }
exit $exitCode
