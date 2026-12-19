#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PS3_PORT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${1:-$PS3_PORT_DIR/build}"
DEST_DIR="${RPCS3_GAME_DIR:-$HOME/.config/rpcs3/dev_hdd0/game/GHPORT001}"
ISO_SRC="${GODHAND_ISO:-}"
RPCS3_BIN="${RPCS3_BIN:-rpcs3}"

mkdir -p "$DEST_DIR/USRDIR"
cp -f "$BUILD_DIR/EBOOT.BIN" "$DEST_DIR/USRDIR/EBOOT.BIN"
if [ ! -e "$DEST_DIR/USRDIR/godhand_usa.iso" ] && [ -n "$ISO_SRC" ] && [ -f "$ISO_SRC" ]; then
    ln -s "$ISO_SRC" "$DEST_DIR/USRDIR/godhand_usa.iso"
fi
ls -lh "$DEST_DIR/USRDIR/EBOOT.BIN"
echo "Installed! Launch with: $RPCS3_BIN $DEST_DIR/USRDIR/EBOOT.BIN"
