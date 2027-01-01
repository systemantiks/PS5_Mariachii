#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Build and test PS5_Mariachii from an Apple silicon Mac. All work runs in one
# x86-64 Arch Linux container (Apple `container` under Rosetta); this is the
# Mac-side driver. See tools/macbuild/README.md.
#
#   macbuild.sh setup                       create or start the container, install packages
#   macbuild.sh sources <PS5_Mesa commit>   unpack the verified source kit (once)
#   macbuild.sh first-build [label]         cold public build, then the developer-build inputs
#   macbuild.sh dev|public [label]          build this checkout; artifacts land in <state>/out/
#   macbuild.sh stage dev|public            copy a build into dist/ and build/ for tools/run.sh
#   macbuild.sh host build [target ...]     build the Linux host tools and tests
#   macbuild.sh host test [ctest args ...]  build everything, then run ctest
#   macbuild.sh host run <command ...>      build the named tool, then run it in build-host
#   macbuild.sh shell                       interactive shell in the container
#
# Every build command mirrors the checkout it is run from (the main checkout or a
# git worktree below it) into the container and holds one lock from the mirror to
# the end of the command, so work from several worktrees never mixes.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
tree=$(cd -- "$here/../.." && pwd -P)
state=${MARIACHII_MACBUILD_STATE:-$HOME/.local/state/mariachii/macbuild}
name=${MARIACHII_MACBUILD_CONTAINER:-mariachii-build}

# The container sees only the main checkout (as /work), so a worktree must live below it.
common=$(git -C "$tree" rev-parse --path-format=absolute --git-common-dir)
main=$(cd -- "$common/.." && pwd -P)
case "$tree" in
    "$main") ctree=/work; out_name="" ;;
    "$main"/*) ctree="/work/${tree#"$main"/}"; out_name="trees/$(basename "$tree")/" ;;
    *) echo "macbuild.sh: $tree is not inside the main checkout $main" >&2; exit 1 ;;
esac

in_container() {
    container start "$name" >/dev/null 2>&1 || true
    container exec --env TREE="$ctree" --env TREE_HEAD="$(git -C "$tree" rev-parse HEAD)" \
        --env OUT_NAME="$out_name" --env JOBS="${JOBS:-4}" \
        --env MACBUILD_TARGETS="${MACBUILD_TARGETS:-}" --env PS5_MESA_REF="${PS5_MESA_REF:-}" \
        "$name" bash "$ctree/tools/macbuild/container/entry.sh" "$@"
}

cmd=${1:-}
[[ -n "$cmd" ]] || { awk 'NR >= 5 && !/^#/ { exit } NR >= 5 { sub(/^# ?/, ""); print }' "$0"; exit 2; }
shift
case "$cmd" in
setup)
    command -v container >/dev/null || { echo "macbuild.sh: install Apple container first (https://github.com/apple/container)" >&2; exit 1; }
    container system start >/dev/null 2>&1 || true
    mkdir -p "$state"
    if ! container list --all --quiet | grep -qx "$name"; then
        container volume create "$name" >/dev/null
        mounts=(--volume "$main:/work" --volume "$state:/host-state" --volume "$name:/build")
        container run -d --name "$name" --arch amd64 --cpus "${MARIACHII_MACBUILD_CPUS:-6}" \
            --memory "${MARIACHII_MACBUILD_MEMORY:-16g}" "${mounts[@]}" \
            docker.io/library/archlinux:latest sleep infinity >/dev/null
    fi
    container start "$name" >/dev/null 2>&1 || true
    container exec "$name" bash "$ctree/tools/macbuild/container/setup_container.sh"
    ;;
sources)
    PS5_MESA_REF=${1:?PS5_Mesa commit, as named in the notes of the nightly you are matching}
    for f in Mariachii-Source.tar.gz SHA256SUMS; do
        [[ -f "$state/$f" ]] || { echo "macbuild.sh: download $f from the source-kit release into $state first" >&2; exit 1; }
    done
    export PS5_MESA_REF
    in_container sources
    ;;
first-build | dev | public)
    in_container "$cmd" "${1:-}"
    ;;
stage)
    variant=${1:?dev|public}
    from="$state/out/${out_name}$variant"
    title=$(cd "$tree" && python3 -B tools/package_homebrew.py --title-id)
    mkdir -p "$tree/dist" "$tree/build/ps5/bin/link"
    rm -rf "$tree/dist/$title"
    cp -R "$from/$title" "$tree/dist/$title"
    cp "$from/llvm-pie.elf" "$tree/build/ps5/bin/link/llvm-pie.elf"
    echo "staged $variant ($(cat "$from/LABEL")) -> dist/$title"
    ;;
host)
    in_container host "$@"
    ;;
shell)
    container start "$name" >/dev/null 2>&1 || true
    exec container exec -it --workdir /build/PS5_Mariachii "$name" bash
    ;;
*)
    echo "macbuild.sh: unknown command $cmd" >&2
    exit 2
    ;;
esac
