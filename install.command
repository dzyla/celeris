#!/bin/sh
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

# macOS: double-click this file to install Celeris. It runs install.sh (next to it) in a Terminal window,
# then keeps the window open so the result can be read.
CELERIS_INSTALL_CWD=$(pwd)    # the folder a relative --prefix is taken from (install.sh)
export CELERIS_INSTALL_CWD
cd "$(dirname "$0")" || {
    echo "Could not open the folder that holds install.command. Open Terminal, type  sh  and a space, drag install.sh into the window, then press Enter."
    exit 1
}
# The installer opens a window of its own (--text stays here); it makes the second file when its result was read there.
CELERIS_INSTALL_WINDOW=${CELERIS_INSTALL_WINDOW:-1}
shown=$(mktemp -d 2>/dev/null) && CELERIS_INSTALL_SHOWN="$shown/shown" || CELERIS_INSTALL_SHOWN=
export CELERIS_INSTALL_WINDOW CELERIS_INSTALL_SHOWN
if [ -f celeris/installer.py ] && [ -f install.sh ]; then
    sh ./install.sh "$@"
    status=$?
else
    echo "Unpack the whole zip first, then run install from the unpacked folder."
    status=1
fi
read_there=0
if [ -n "$CELERIS_INSTALL_SHOWN" ]; then
    [ -f "$CELERIS_INSTALL_SHOWN" ] && read_there=1
    rm -f "$CELERIS_INSTALL_SHOWN"
    rmdir "$shown"
fi
if [ $read_there = 1 ]; then
    echo "Finished. You can close this window."
    exit $status
fi
echo
echo "Press Enter to close this window."
read -r _
exit $status
