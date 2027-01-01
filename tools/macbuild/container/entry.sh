#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Container-side entry point of tools/macbuild/macbuild.sh. Takes the one build lock,
# mirrors the requested checkout into the Linux volume and runs one action there.
#   TREE=<container path of a checkout or worktree> TREE_HEAD=<commit> entry.sh <action> [args ...]
set -euo pipefail
: "${TREE:?}" "${TREE_HEAD:?}"
action=${1:?sources|first-build|dev|public|host}
shift

# Held by this shell and everything it starts, so a build whose Mac-side caller
# was interrupted still keeps the next one out until it has really stopped.
exec 9> /build/macbuild.lock
flock -n 9 || { echo "macbuild: waiting for another build or test run to finish" >&2; flock 9; }

dst=/build/PS5_Mariachii
mkdir -p "$dst"
# Compare by content and never copy timestamps: a file is rewritten, and so looks
# new to ninja, exactly when its bytes differ from the tree that was built last.
# Building on the volume also keeps sources/, build/ and dist/ out of the checkout.
rsync -rlpc --delete \
    --exclude '/.git' --exclude '/.claude/' --exclude '/build/' --exclude '/build-host*/' \
    --exclude '/dist/' --exclude '/sources/' --exclude '/ci-cache/' --exclude '.DS_Store' \
    "$TREE/" "$dst/"
# History comes from the main checkout (a worktree's .git is only a pointer to it);
# the copy is then put on the caller's commit so version labels and the dirty mark are right.
rsync -a --delete --exclude '/worktrees/' /work/.git/ "$dst/.git/"
git config --global --get-all safe.directory | grep -qxF "$dst" || git config --global --add safe.directory "$dst"
git -C "$dst" update-ref --no-deref HEAD "$TREE_HEAD"
git -C "$dst" reset -q
echo "macbuild: $TREE at $(git -C "$dst" rev-parse --short=12 HEAD)"

cd "$dst"
tools=tools/macbuild/container
case "$action" in
sources) exec bash "$tools/prepare_sources.sh" ;;
first-build) exec bash "$tools/first_build.sh" "${1:-}" ;;
dev | public) VARIANT="$action" LABEL="${1:-}" exec bash "$tools/inner_build.sh" ;;
host) exec bash "$tools/inner_host.sh" "$@" ;;
*) echo "macbuild: unknown action $action" >&2; exit 2 ;;
esac
