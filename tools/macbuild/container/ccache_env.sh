# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Sourced by the container scripts. One build copy serves every worktree, so a
# compiler cache keeps a switch between two of them from recompiling unchanged code.
launcher_args=()
if command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR=/build/ccache CCACHE_MAXSIZE=30G
    # Files rewritten by the mirror are new by timestamp but may be old by content.
    export CCACHE_SLOPPINESS=include_file_mtime,include_file_ctime
    # Picked up by CMake when a build tree is first configured.
    export CMAKE_C_COMPILER_LAUNCHER=ccache CMAKE_CXX_COMPILER_LAUNCHER=ccache
    launcher_args=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi

# True for a configured build tree that does not use the cache yet.
ccache_missing_in() {
    local cache=$1/CMakeCache.txt
    [[ ${#launcher_args[@]} -gt 0 && -f "$cache" ]] || return 1
    ! grep -q '^CMAKE_CXX_COMPILER_LAUNCHER:' "$cache"
}
