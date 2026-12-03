#!/usr/bin/env bash
# Install the fonts that the animations use: CMU Serif (text), Latin Modern Math (math symbols), DejaVu Sans (arrows and symbols).
# Usage: ./setup/install_fonts.sh [font_dir]   (default font_dir: ~/.local/share/fonts on Linux, ~/Library/Fonts on macOS)
set -euo pipefail
if [ "$(uname)" = Darwin ]; then DEF="$HOME/Library/Fonts"; else DEF="$HOME/.local/share/fonts"; fi
DEST="${1:-$DEF}"
mkdir -p "$DEST"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
curl -fsSL -o cmu.tar.xz "https://downloads.sourceforge.net/project/cm-unicode/cm-unicode/0.7.0/cm-unicode-0.7.0-ttf.tar.xz"
tar --no-same-owner -xf cmu.tar.xz
cp cm-unicode-*/cmunrm.ttf cm-unicode-*/cmunbx.ttf cm-unicode-*/cmunti.ttf cm-unicode-*/cmunbi.ttf "$DEST/"
curl -fsSL -o lmm.zip "https://www.gust.org.pl/projects/e-foundry/lm-math/download/latinmodern-math-1959.zip"
python3 -m zipfile -e lmm.zip .
cp "$(find . -name latinmodern-math.otf | head -1)" "$DEST/"
curl -fsSL -o dejavu.tar.bz2 "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.tar.bz2"
tar --no-same-owner -xf dejavu.tar.bz2
cp dejavu-fonts-ttf-*/ttf/DejaVuSans.ttf dejavu-fonts-ttf-*/ttf/DejaVuSans-Bold.ttf "$DEST/"
command -v fc-cache >/dev/null && fc-cache -f "$DEST" >/dev/null || true
echo "Installed fonts in $DEST"
command -v fc-list >/dev/null && fc-list | grep -E "CMU Serif|Latin Modern Math|DejaVu Sans:" | sed 's/^/  /' | sort -u | head -8 || true
