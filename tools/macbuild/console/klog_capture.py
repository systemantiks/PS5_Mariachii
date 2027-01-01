#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Capture the console's kernel log to a file until a stop file appears.

  klog_capture.py OUT STOP_FILE MAX_SECONDS [CONTROL_COMMAND]

Each line is written with a local wall-clock prefix. After the stream's replayed
backlog has gone quiet a marker line is written and, if given, CONTROL_COMMAND
(for example "launch PPSA99021") is sent to the resident control payload.
Connection settings come from PS5_HOST / KLOG_PORT / PS5VKCTL_PORT (see console_env.example.sh).
Run it outside a tools/ps5_lock.py reservation: it only reads the log stream.
"""
import datetime
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("VULKAN_TOOLS") or
                str(Path(__file__).resolve().parents[3].parent / "PS5_Vulkan/tools"))
import ps5_console  # noqa: E402

out_path, stop_path, max_seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
command = sys.argv[4] if len(sys.argv) > 4 else ""
settings = ps5_console.load_settings()


def stamp():
    return datetime.datetime.now().strftime("[%H:%M:%S.%f")[:-3] + "] "


def connect():
    sock = socket.create_connection((settings["host"], settings["klog_port"]), timeout=10)
    sock.settimeout(0.25)
    return sock


Path(out_path).parent.mkdir(parents=True, exist_ok=True)
if os.path.exists(stop_path):
    os.remove(stop_path)
start = time.time()
sock = connect()
pending = b""
armed = False
last_data = time.time()
lines = presents = 0
with open(out_path, "w", errors="replace") as out:
    out.write(stamp() + "=== capture connected ===\n")
    while time.time() - start < max_seconds and not os.path.exists(stop_path):
        try:
            chunk = sock.recv(65536)
        except socket.timeout:
            chunk = None
        except OSError:
            chunk = b""
        if chunk == b"":
            out.write(stamp() + "=== klog closed; reconnecting ===\n")
            out.flush()
            sock.close()
            time.sleep(2)
            try:
                sock = connect()
            except OSError:
                continue
            continue
        if chunk:
            last_data = time.time()
            pending += chunk
            *whole, pending = pending.split(b"\n")
            for raw in whole:
                text = raw.decode("utf-8", "replace").rstrip("\r")
                out.write(stamp() + text + "\n")
                lines += 1
                presents += "nx2:vi2: Present #" in text
            out.flush()
        if not armed and (time.time() - last_data > 0.75 or time.time() - start > 5.0):
            armed = True
            out.write(stamp() + "=== capture armed (backlog above this line) ===\n")
            if command:
                try:
                    reply = ps5_console.ps5vkctl_command(settings, command, timeout=180).strip()
                except BaseException as exc:  # SystemExit from the helper included
                    reply = f"failed: {exc}"
                out.write(stamp() + f"=== control '{command}' -> {reply} ===\n")
                print(f"control '{command}' -> {reply}", flush=True)
            out.flush()
    reason = "stop file" if os.path.exists(stop_path) else "time limit"
    out.write(stamp() + f"=== capture ended ({reason}) ===\n")
sock.close()
print(f"captured {lines} lines, {presents} present samples in {time.time() - start:.0f} s ({reason}): {out_path}")
