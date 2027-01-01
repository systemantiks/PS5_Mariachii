#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Send one command to the resident control payload: ctl.py status | procs | 'kill PPSA99021' ..."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("VULKAN_TOOLS") or
                str(Path(__file__).resolve().parents[3].parent / "PS5_Vulkan/tools"))
import ps5_console  # noqa: E402

command = " ".join(sys.argv[1:])
timeout = 180 if command.split()[0] in ("launch", "kill", "restart") else 25
try:
    print(ps5_console.ps5vkctl_command(ps5_console.load_settings(), command, timeout=timeout).strip())
except SystemExit as exc:
    print(f"failed: {exc}")
    sys.exit(1)
