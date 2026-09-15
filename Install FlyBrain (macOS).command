#!/bin/bash
# FlyBrain installer for macOS - double-click this file.
#
# Gatekeeper: the first time, macOS may refuse with "cannot be opened because it is from an unidentified developer"
# (this script is not signed by Apple). Control-click (right-click) it > Open > Open. On macOS 15 or newer: double-click
# it once, click Done, then System Settings > Privacy & Security > scroll down > "Open Anyway".
# Or open Terminal, type "bash " (with a space), drag this file into the window and press Return.
#
# The work is shared with the Linux installer, install-flybrain-linux.sh: it installs uv (Astral's Python manager) if
# missing and runs install/install.py. Options are passed through: --cpu --dry-run --yes --data-dir PATH
cd "$(dirname "$0")" || exit 1
exec bash ./install-flybrain-linux.sh "$@"
