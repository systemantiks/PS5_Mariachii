#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Deploy a built title folder into the folder the console already has installed
# for the emulator, whatever that folder is called, then report what was sent.
# Run it inside a tools/ps5_lock.py reservation, with the console settings
# (console_env.example.sh) in the environment.
#   deploy_inplace.sh LOCAL_TITLE_FOLDER [--all]
# An install made from a release zip can sit in a folder that is not named after
# the title id, and a second folder with the same title id would conflict, so the
# local copy is staged under the remote folder's name (PS5_Vulkan's deploy tool
# uploads to /data/homebrew/<folder name>).
set -euo pipefail
: "${PS5_HOST:?set the console settings first (see console_env.example.sh)}"
: "${REMOTE_TITLE_DIR:?name of the emulator folder under /data/homebrew on the console}"
: "${VULKAN_TOOLS:?path of PS5_Vulkan/tools}"
local_folder=${1:?local title folder}
shift
title_id=$(basename "$local_folder")
[[ -f "$local_folder/eboot.bin" && -f "$local_folder/sce_sys/param.json" ]] || { echo "not a title folder: $local_folder" >&2; exit 1; }
grep -q "\"titleId\"[[:space:]]*:[[:space:]]*\"$title_id\"" "$local_folder/sce_sys/param.json" || { echo "param.json does not name $title_id" >&2; exit 1; }

stage=$(mktemp -d "${TMPDIR:-/tmp}/mariachii-deploy.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp -R "$local_folder" "$stage/$REMOTE_TITLE_DIR"
echo "deploying $(shasum -a 256 "$local_folder/eboot.bin" | cut -c1-16) ($(wc -c < "$local_folder/eboot.bin" | tr -d ' ') bytes) to /data/homebrew/$REMOTE_TITLE_DIR"
python3 -B "$VULKAN_TOOLS/deploy-title-folder.py" --always eboot.bin --always sce_sys/param.json "$@" "$stage/$REMOTE_TITLE_DIR" | tail -4
