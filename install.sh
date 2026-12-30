#!/bin/sh
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# Installs Celeris from this unpacked release (Linux, WSL, a cluster's login node, macOS).
# Open a terminal in this folder and type:  sh install.sh
# It finds uv (the helper that installs Python) or downloads it into this folder, then starts the guided installer.
# Options for the installer go after the name, for example:  sh install.sh --help

# The folder install was started from: a relative --prefix (or a folder typed later) is taken from there.
# install.command sets it before it moves to this folder.
CELERIS_INSTALL_CWD=${CELERIS_INSTALL_CWD:-$(pwd)}
export CELERIS_INSTALL_CWD

# Work in the folder that holds this script, wherever it was started from.
here=$(dirname -- "$0")
cd -- "$here" || {
    echo "Could not open the folder that holds install.sh. Open a terminal in that folder, then type: sh install.sh"
    exit 1
}
if [ ! -f celeris/installer.py ]; then
    echo "Unpack the whole zip first, then run install from the unpacked folder."
    exit 1
fi
boot="$(pwd)/.celeris-bootstrap"

# Android (Termux): uv, its Python builds and PyTorch publish nothing for Android's C library, so every download below
# would fail with a message about the internet connection. Say what works instead. A Linux system installed inside
# Termux (proot-distro) reports GNU/Linux here and installs as any 64-bit ARM Linux computer.
if [ "$(uname -o 2>/dev/null)" = "Android" ] || [ -n "${TERMUX_VERSION:-}" ]; then
    echo "Celeris cannot be installed directly on Android: uv, Python and PyTorch publish no builds for Android."
    echo "In Termux, install a Linux system and run install there:"
    echo "    pkg install proot-distro"
    echo "    proot-distro install debian"
    echo "    proot-distro login debian"
    echo "then, inside Debian: apt update && apt install -y curl unzip, unpack Celeris there and type: sh install.sh"
    echo "Celeris then runs on the CPU only (phones have no supported GPU), which is slow for real data sets."
    echo "To use a Celeris dashboard from a phone or tablet, open the address of a computer that runs it in the browser."
    exit 1
fi

# Nothing from other Python setups, or from the user's uv settings, may reach the installer. Kept: the three uv
# settings that do not change what is installed (as the installer keeps them).
unset PYTHONPATH PYTHONHOME PYTHONSAFEPATH VIRTUAL_ENV CONDA_PREFIX CARGO_DIST_FORCE_INSTALL_DIR
for name in $(env | sed -n 's/^\(UV_[A-Za-z0-9_]*\)=.*/\1/p'); do
    case "$name" in
        UV_NATIVE_TLS | UV_SYSTEM_CERTS | UV_HTTP_TIMEOUT) ;;
        *) unset "$name" ;;
    esac
done

if ! mkdir -p "$boot" 2>/dev/null || [ ! -w "$boot" ]; then
    echo "Could not write in this folder. Move the unpacked Celeris folder to your home folder, then run install again."
    exit 1
fi
# uv keeps the Python it downloads, and its download cache, inside this folder; it runs the installer with its own
# Python, never one found on this computer (another Python's settings or architecture, Rosetta on a Mac).
UV_PYTHON_INSTALL_DIR="$boot/python"
UV_CACHE_DIR="$boot/cache"
UV_PYTHON_PREFERENCE=only-managed
export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR UV_PYTHON_PREFERENCE

# Succeeds when the program named in $1 is uv 0.6 or newer (the installer's uv flags were checked on 0.6).
recent_uv() {
    version=$("$1" --version 2>/dev/null) || return 1
    version=${version#uv }
    version=${version%% *}
    major=${version%%.*}
    minor=${version#*.}
    minor=${minor%%.*}
    case "$major$minor" in
        '' | *[!0-9]*) return 1 ;;
    esac
    [ "$major" -gt 0 ] || [ "$minor" -ge 6 ]
}

# The uv this launcher downloads when none is found: a fixed release (the one the installs of this version ran with),
# so that a new uv release cannot change a published version's install.
UV_VERSION=0.14.0

uv=""
if command -v uv >/dev/null 2>&1 && recent_uv uv; then
    uv=$(command -v uv)
elif [ -x "$boot/uv" ] && recent_uv "$boot/uv"; then
    uv="$boot/uv"
else
    echo "Downloading uv $UV_VERSION (the helper that installs Python) ..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$boot" UV_NO_MODIFY_PATH=1 sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_UNMANAGED_INSTALL="$boot" UV_NO_MODIFY_PATH=1 sh
    else
        echo "This computer has neither curl nor wget: install one of them, then run install again."
        echo "For example: sudo apt install curl (Ubuntu, Debian), sudo dnf install curl (Fedora, Rocky, RHEL),"
        echo "or ask the computer's administrator."
        exit 1
    fi
    if [ -x "$boot/uv" ] && recent_uv "$boot/uv"; then
        uv="$boot/uv"
    else
        echo "Could not download uv (the helper that installs Python). Check the internet connection, then run install again."
        echo "If the message above says there is no download for your platform, this system is not supported: Celeris"
        echo "installs on 64-bit Linux (x86-64 or ARM), macOS and Windows."
        exit 1
    fi
fi

# The installer runs its own steps with the same uv.
UV="$uv"
export UV

# The installer itself: Python 3.12 (downloaded by uv when this computer has none), this folder's celeris/installer.py.
"$uv" run --isolated --no-config --no-project --python 3.12 -- python -m celeris.installer "$@"
exit $?
