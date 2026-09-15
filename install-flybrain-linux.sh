#!/usr/bin/env bash
# FlyBrain installer for Linux (the macOS "Install FlyBrain (macOS).command" runs this file too).
#
# Start it: right-click it in your file manager > "Run as a Program", or in a terminal:  bash install-flybrain-linux.sh
# It installs uv (Astral's Python manager, into ~/.local/bin) if missing, then runs install/install.py with Python 3.12,
# which uv downloads by itself - no system Python needed. Options are passed through:
#   --cpu   --dry-run   --yes   --data-dir PATH        (see install/README-install.md)
cd "$(dirname "$0")" || exit 1

# Started from a file manager without a terminal: reopen in one so progress and questions are visible.
if [ ! -t 0 ] && [ -z "${FLYBRAIN_TERM:-}" ] && [ "$(uname)" = Linux ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export FLYBRAIN_TERM=1; me="$PWD/$(basename "$0")"
  for t in gnome-terminal kgx ptyxis konsole xfce4-terminal mate-terminal xterm; do
    command -v "$t" >/dev/null || continue
    case $t in
      gnome-terminal|kgx|ptyxis) exec "$t" -- bash "$me" "$@" ;;
      xfce4-terminal|mate-terminal) exec "$t" -x bash "$me" "$@" ;;
      *) exec "$t" -e bash "$me" "$@" ;;
    esac
  done
fi

finish() {  # $1 = exit code. Keep the window open so the result can be read.
  echo
  if [ "$1" -eq 0 ]; then echo "Done."
  else echo "The installation did NOT finish. Read the messages above; details are in install/install.log"; fi
  [ -t 0 ] && read -r -p "Press Enter to close this window..." _
  exit "$1"
}

[ -f install/install.py ] || { echo "install/install.py is missing: unzip the whole FlyBrain folder, then run this from inside it."; finish 1; }

find_uv() {
  command -v uv && return
  for c in "${XDG_BIN_HOME:-$HOME/.local/bin}/uv" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    [ -x "$c" ] && { echo "$c"; return; }
  done
  return 1
}
UV=$(find_uv)
if [ -z "$UV" ]; then
  echo "Installing uv (Astral's Python installer) into your home folder..."
  if command -v curl >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null; then wget -qO- https://astral.sh/uv/install.sh | sh
  else echo "Neither curl nor wget is installed. Install one (e.g. sudo apt install curl) and try again."; finish 1; fi
  UV=$(find_uv) || { echo "uv could not be installed (see the messages above)."; finish 1; }
fi

"$UV" run --no-project --python 3.12 install/install.py "$@"
finish $?
