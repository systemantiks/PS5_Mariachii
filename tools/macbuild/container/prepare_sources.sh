#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Runs inside the build container. Same steps as the nightly workflow's
# "Fetch Verified Source Kit & Latest PS5_Mesa" stage: unpack the third-party
# sources from the verified source kit and pin the driver to one commit.
set -euo pipefail
: "${PS5_MESA_REF:?}"
cd /build/PS5_Mariachii
(cd /host-state && grep 'Mariachii-Source.tar.gz$' SHA256SUMS | sha256sum --check --strict)
rm -rf sources
tar -xzf /host-state/Mariachii-Source.tar.gz --strip-components=1 "PS5_Mariachii/sources"
if [[ -d sources/PS5_Lichii ]]; then
    [[ -d sources/zstd ]] || mv sources/PS5_Lichii/.cache/cpm/zstd/33618c8 sources/zstd
    [[ -d sources/opus ]] || mv sources/PS5_Lichii/.cache/cpm/opus/a3f0ec02b3 sources/opus
    [[ -d sources/spirv-headers ]] || mv sources/PS5_Lichii/.cache/cpm/spirv-headers/vulkan-sdk-1.4.341.0 sources/spirv-headers
    [[ -d sources/stb ]] || mv sources/PS5_Lichii/externals/stb sources/stb
    rm -rf sources/PS5_Lichii
fi
for req in sources/zstd/build/cmake/CMakeLists.txt sources/opus/CMakeLists.txt \
           sources/spirv-headers/include/spirv/unified1/spirv.hpp sources/stb/stb_image.h \
           sources/hexkyz-zstd/lib; do
    [[ -e "$req" ]] || { echo "Missing required source input: $req" >&2; exit 1; }
done
tmp=$(mktemp -d)
cp -a sources/PS5_Mesa/subprojects/packagecache "$tmp/packagecache"
rm -rf sources/PS5_Mesa
git clone --filter=blob:none --no-checkout https://github.com/mihawk-99/PS5_Mesa.git sources/PS5_Mesa
git -C sources/PS5_Mesa checkout --detach "$PS5_MESA_REF"
rm -rf sources/PS5_Mesa/.git
mkdir -p sources/PS5_Mesa/subprojects
cp -a "$tmp/packagecache" sources/PS5_Mesa/subprojects/packagecache
rm -rf "$tmp"
printf '%s\n' "$PS5_MESA_REF" > sources/.ps5_mesa_ref
echo "sources ready (PS5_Mesa ${PS5_MESA_REF:0:12})"
