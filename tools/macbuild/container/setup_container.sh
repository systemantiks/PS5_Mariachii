#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
#
# Runs inside a fresh build container: packages for the mirror, the compiler cache
# and the Linux host tools and tests. The PS5 toolchain itself is installed by
# tools/ci_nightly_container.sh during `macbuild first-build`.
set -euo pipefail
# pacman's syscall filter cannot be installed under Rosetta
# ("error restricting syscalls via seccomp: 22").
sed -i 's/^#DisableSandboxSyscalls/DisableSandboxSyscalls/' /etc/pacman.conf
pacman -Sy --noconfirm archlinux-keyring
pacman -Syu --noconfirm --needed \
    rsync git ccache python base-devel cmake ninja \
    libpng opus ffmpeg minizip freetype2 fribidi spirv-headers \
    vulkan-headers vulkan-icd-loader vulkan-swrast vulkan-validation-layers vulkan-tools \
    python-pillow python-numpy
mkdir -p /host-state/out /host-state/logs
echo "container ready"
