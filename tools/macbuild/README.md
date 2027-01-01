<!--
SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
SPDX-License-Identifier: GPL-3.0-only
-->
# Building on an Apple silicon Mac

The PS5 toolchain and the host test suite are x86-64 Linux only. `tools/macbuild/macbuild.sh`
runs both inside one x86-64 Arch Linux container (Apple
[`container`](https://github.com/apple/container) under Rosetta), so a Mac can build
`eboot.bin`, run the host tools and tests, and replay `.mframe` captures on software Vulkan.
It wraps the project's own scripts (`tools/ci_nightly_container.sh`, `tools/build.sh`,
`host/CMakeLists.txt`); it does not replace them.

## One-time setup

1. Install Apple `container` and Rosetta (`softwareupdate --install-rosetta`).
2. `tools/macbuild/macbuild.sh setup` creates the container `mariachii-build` (6 CPUs, 16 GB;
   the tool's defaults of 4 CPUs and 1 GB are too small) and installs its packages.
3. Download the verified source kit into the state folder
   (`~/.local/state/mariachii/macbuild`, or `$MARIACHII_MACBUILD_STATE`). The tag is
   `SOURCE_KIT_TAG` in `.github/workflows/nightly.yml`:
   `gh release download <tag> --repo mihawk-99/PS5_Mariachii --pattern Mariachii-Source.tar.gz --pattern SHA256SUMS --dir ~/.local/state/mariachii/macbuild`
4. `tools/macbuild/macbuild.sh sources <PS5_Mesa commit>` unpacks it and pins the driver. To
   match a nightly, use the PS5_Mesa revision named in that nightly's release notes.
5. `tools/macbuild/macbuild.sh first-build` runs the same cold public build as the nightly
   workflow (about half an hour) and then prepares the two inputs a developer build needs.

After a reboot: `container system start && container start mariachii-build`.

## Everyday commands

| Command | Result |
|---|---|
| `macbuild.sh dev [label]` | Developer build (`MARIACHII_PUBLIC_BUILD=0`, debug server). Output in `<state>/out/dev/` |
| `macbuild.sh public [label]` | Public build, as shipped. Output in `<state>/out/public/` |
| `macbuild.sh stage dev\|public` | Copies that build into `dist/` and `build/ps5/` where `tools/run.sh` expects it |
| `macbuild.sh host build [target ...]` | Builds the Linux host tools and tests (`build-host`) |
| `macbuild.sh host test [ctest args ...]` | Builds everything, then runs `ctest` |
| `macbuild.sh host run ./mariachii-replay <capture> --out <png>` | Builds that tool, then runs it in `build-host` |
| `macbuild.sh shell` | Interactive shell in the container |

The state folder is mounted in the container as `/host-state`, so captures and outputs for
`host run` go there. Set `MACBUILD_TARGETS="a b"` to name the targets `host run` should build
when the command does not start with `./mariachii-<tool>`.

## How it works

- **The build never writes into the checkout.** Each command mirrors the checkout it was
  started from into `/build/PS5_Mariachii` on the container's Linux volume and builds there
  (`sources/`, `build/`, `dist/` and `ci-cache/` stay on the volume).
- **Worktrees share one build copy.** Run `macbuild.sh` from a git worktree below the main
  checkout and that worktree is what gets mirrored and built; its outputs go to
  `<state>/out/trees/<worktree name>/`. The mirror compares file contents and never copies
  timestamps, so ninja rebuilds exactly the files that differ from the tree built before,
  and `ccache` turns a switch back to code it has already compiled into cache hits.
- **One lock.** A command holds the container-side lock from the mirror until it ends, so a
  `host run` or `host test` always executes what it just built, and parallel callers queue.
- Builds run at `-j4` (`JOBS` overrides), the project's cap for heavy host work.

## Limits

- GPU tests run on llvmpipe. A few that need a hardware driver fail there, and the
  `mariachii_nro_*` conformance tests need the ounce devkit's `.nro` files, which this setup
  does not build. Compare against the same run on an unmodified checkout.
- Performance numbers from the container mean nothing; measure on the console.
- `setup`, `sources` and `first-build` start from an empty container and take a long time.

## Console helpers (`console/`)

Small scripts for a console that runs the usual open payloads (ELF loader, `ftpsrv`,
`klogsrv`) and PS5_Vulkan's control payload. Copy `console/console_env.example.sh` outside the
repository, fill it in and `source` it. Use them inside a `tools/ps5_lock.py` reservation,
except `klog_capture.py` and `analyze_run.py`, which only read.

| Script | Use |
|---|---|
| `probe.py` | Which service ports answer |
| `send_elf.py <payload.elf>` | Start a payload through the ELF loader |
| `ctl.py status` / `launch <title id>` / `kill <title id>` | Talk to the control payload |
| `deploy_inplace.sh <title folder> [--all]` | Upload a build into the folder the console already uses |
| `ftp_file.py put\|get\|del\|text ...`, `ftp_ls.py <depth> <folder>` | Exact-path FTP (never `NLST`) |
| `klog_capture.py <out> <stop file> <seconds> [control command]` | Record the kernel log, optionally launching the title once the backlog has drained |
| `analyze_run.py <log>` | Frame-time percentiles and the per-stage breakdown from the `Present #` lines |

The control payload must be built against a payload SDK that supports the console's
firmware; the SDK pinned by the source kit can be older than the firmware.
