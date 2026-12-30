# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Windows: installs Celeris from this unpacked release (install.bat starts this file; it also runs on its own in
# PowerShell 5.1 or 7:  powershell -ExecutionPolicy Bypass -File install.ps1).
# It finds uv (the helper that installs Python) or downloads it into this folder, then starts the guided installer.
# Options for the installer go after the name, for example:  install.bat --help

# The folder install was started from: a relative --prefix (or a folder typed later) is taken from there.
$env:CELERIS_INSTALL_CWD = (Get-Location -PSProvider FileSystem).ProviderPath

# Work in the folder that holds this script, wherever it was started from.
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'celeris\installer.py'))) {
    Write-Host 'Unpack the whole zip first, then run install from the unpacked folder.'
    exit 1
}
$boot = Join-Path $PSScriptRoot '.celeris-bootstrap'

# GitHub and astral.sh need TLS 1.2, which PowerShell 5.1 does not always turn on.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
# The installer writes UTF-8 (check marks, boxes).
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

# Nothing from other Python setups, or from the user's uv settings, may reach the installer. Kept: the three uv
# settings that do not change what is installed (as the installer keeps them).
$cleared = @('PYTHONPATH', 'PYTHONHOME', 'PYTHONSAFEPATH', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'CARGO_DIST_FORCE_INSTALL_DIR')
$cleared += @(Get-ChildItem Env: | Where-Object { $_.Name -like 'UV_*' -and $_.Name -notin 'UV_NATIVE_TLS', 'UV_SYSTEM_CERTS', 'UV_HTTP_TIMEOUT' } |
              ForEach-Object { $_.Name })
foreach ($name in $cleared) {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}

try {
    New-Item -ItemType Directory -Force -Path $boot -ErrorAction Stop | Out-Null
} catch {
    Write-Host 'Could not write in this folder. Move the unpacked Celeris folder to your Documents folder, then run install again.'
    exit 1
}
# uv keeps the Python it downloads, and its download cache, inside this folder; it runs the installer with its own
# Python, never one found on this computer.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $boot 'python'
$env:UV_CACHE_DIR = Join-Path $boot 'cache'
$env:UV_PYTHON_PREFERENCE = 'only-managed'

# True when the program at $path is uv 0.6 or newer (the installer's uv flags were checked on 0.6).
function Test-RecentUv($path) {
    try {
        $out = & $path --version 2>$null | Select-Object -First 1
    } catch {
        return $false
    }
    if ("$out" -match '^uv (\d+)\.(\d+)') {
        return ([int]$Matches[1] -gt 0) -or ([int]$Matches[2] -ge 6)
    }
    return $false
}

# The uv this script downloads when none is found: a fixed release (the one the installs of this version ran with), so
# that a new uv release cannot change a published version's install.
$uvVersion = '0.14.0'

$uv = $null
$found = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$local = Join-Path $boot 'uv.exe'
if ($found -and (Test-RecentUv $found.Source)) {
    $uv = $found.Source
} elseif ((Test-Path -LiteralPath $local) -and (Test-RecentUv $local)) {
    $uv = $local
} else {
    Write-Host "Downloading uv $uvVersion (the helper that installs Python) ..."
    # uv's own installer, in a separate PowerShell so that its ending cannot close this one.
    $env:UV_UNMANAGED_INSTALL = $boot
    $env:UV_NO_MODIFY_PATH = '1'
    $shell = (Get-Process -Id $PID).Path
    $command = '[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor ' +
               "[Net.SecurityProtocolType]::Tls12; irm https://astral.sh/uv/$uvVersion/install.ps1 | iex"
    try {
        & $shell -NoProfile -ExecutionPolicy Bypass -Command $command
    } catch { }
    Remove-Item -LiteralPath 'Env:UV_UNMANAGED_INSTALL', 'Env:UV_NO_MODIFY_PATH' -ErrorAction SilentlyContinue
    if ((Test-Path -LiteralPath $local) -and (Test-RecentUv $local)) {
        $uv = $local
    } else {
        Write-Host 'Could not download uv (the helper that installs Python). Check the internet connection, then run install again.'
        exit 1
    }
}

# The installer runs its own steps with the same uv.
$env:UV = $uv

# The installer itself: Python 3.12 (downloaded by uv when this computer has none), this folder's celeris\installer.py.
& $uv run --isolated --no-config --no-project --python 3.12 -- python -m celeris.installer @args
exit $LASTEXITCODE
