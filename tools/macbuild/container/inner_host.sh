#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Runs inside the build container: configure and build the Linux host tools of
# the mirrored checkout, then optionally run ctest or one command in build-host.
#   inner_host.sh build [target ...] | test [ctest args ...] | run <command ...>
# For `run`, the tool to build first is taken from a leading ./mariachii-* word
# or from MACBUILD_TARGETS (space separated).
set -euo pipefail
cd /build/PS5_Mariachii
source tools/macbuild/container/ccache_env.sh
mode=${1:?build|test|run}
shift
jobs=${JOBS:-4}

if [[ ! -f build-host/build.ninja ]]; then
    cmake -S host -B build-host -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo "${launcher_args[@]}"
elif ccache_missing_in build-host; then
    cmake "${launcher_args[@]}" build-host > /dev/null
fi

case "$mode" in
build)
    cmake --build build-host -j"$jobs" -- "$@"
    ;;
test)
    cmake --build build-host -j"$jobs"
    ctest --test-dir build-host --output-on-failure "$@"
    ;;
run)
    [[ $# -gt 0 ]] || { echo "inner_host.sh: run needs a command" >&2; exit 2; }
    read -r -a targets <<< "${MACBUILD_TARGETS:-}"
    if [[ ${#targets[@]} -eq 0 && "$1" == ./mariachii-* && "${1#./}" != */* ]]; then
        targets=("${1#./}")
    fi
    [[ ${#targets[@]} -eq 0 ]] || cmake --build build-host -j"$jobs" -- "${targets[@]}" >&2
    cd build-host
    exec "$@"
    ;;
*)
    echo "inner_host.sh: unknown mode $mode" >&2
    exit 2
    ;;
esac
