#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Runs inside the build container, after prepare_sources.sh: the same cold public
# build the nightly workflow runs, then the two inputs a developer build
# (MARIACHII_PUBLIC_BUILD=0) expects in a sibling PS5_Mariachii_deps folder, which
# the source kit does not ship prebuilt. Both come out of the public build tree.
#   first_build.sh [label]
set -euo pipefail
src=/build/PS5_Mariachii
cd "$src"
source tools/macbuild/container/ccache_env.sh
label=${1:-Local-$(git rev-parse --short=7 HEAD)}
DISPLAY_VERSION="$label" MARIACHII_MESA_REV="$(cat sources/.ps5_mesa_ref)" JOBS="${JOBS:-4}" \
    bash tools/ci_nightly_container.sh

deps=/build/PS5_Mariachii_deps
zbic="$deps/cpm/zbic/11b08f2712264bbed731545085cbd9702096ceb7/src"
mkdir -p "$deps/lib" "$zbic"
cp "$src/build/ps5-public/external/zstd/lib/libzstd.a" "$deps/lib/libzstd.a"
cp -a "$src/sources/hexkyz-zstd/lib/." "$zbic/"
cp "$src/build/ps5-public/hexkyz-zstd/zstd.c" "$zbic/zstd.c"
ls -la "$deps/lib/libzstd.a" "$zbic/zstd.c"
echo "first build done ($label); developer builds can now run"
