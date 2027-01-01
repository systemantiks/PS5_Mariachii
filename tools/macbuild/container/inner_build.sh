#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Runs inside the build container: one emulator build of the mirrored checkout.
#   VARIANT=dev|public  LABEL=<on-screen version, optional>  OUT_NAME=<subfolder, optional>
set -euo pipefail
: "${VARIANT:?dev or public}"
cd /build/PS5_Mariachii
source tools/macbuild/container/ccache_env.sh
rev=$(git rev-parse --short=7 HEAD)
dirty=""
[[ -n "$(git status --porcelain --untracked-files=no | head -1)" ]] && dirty="+"
label=${LABEL:-Local-${rev}${dirty}}
jobs=${JOBS:-4}
export MARIACHII_DISPLAY_VERSION="$label" MARIACHII_TESTER_BUILD=0 PS5_PGO=off JOBS="$jobs"
export MARIACHII_DIST_DIR="/build/PS5_Mariachii/dist/$VARIANT"
case "$VARIANT" in
public) bdir=build/ps5-public ;;
dev) bdir=build/ps5 ;;
*)
    echo "unknown VARIANT $VARIANT" >&2
    exit 2
    ;;
esac
# tools/build.sh configures on every run and needs its own environment to do so,
# so the launcher is only recorded here; a fresh tree takes it from the environment.
if ccache_missing_in "$bdir"; then
    printf '%s\n' 'CMAKE_C_COMPILER_LAUNCHER:STRING=ccache' 'CMAKE_CXX_COMPILER_LAUNCHER:STRING=ccache' >> "$bdir/CMakeCache.txt"
fi
case "$VARIANT" in
public)
    MARIACHII_PUBLIC_BUILD=1 MARIACHII_SHADER_CHECK_MODE=validate ./tools/build.sh -j"$jobs"
    ;;
dev)
    MARIACHII_PUBLIC_BUILD=0 ./tools/build.sh -j"$jobs"
    ;;
esac
title=$(python3 -B tools/package_homebrew.py --title-id)
out="/host-state/out/${OUT_NAME:-}$VARIANT"
rm -rf "$out"
mkdir -p "$out"
cp -a "$MARIACHII_DIST_DIR/$title" "$out/$title"
cp "$bdir/bin/link/llvm-pie.elf" "$out/llvm-pie.elf"
printf '%s\n' "$label" > "$out/LABEL"
sha256sum "$out/$title/eboot.bin" | tee "$out/eboot.sha256"
echo "built $VARIANT $label -> $out"
