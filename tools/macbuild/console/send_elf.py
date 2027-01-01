#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Send one payload ELF to the console's ELF loader and print what the loader answers.

  send_elf.py PAYLOAD.elf     (PS5_HOST, ELFLDR_PORT default 9021)
"""
import os
import socket
import sys

host = os.environ["PS5_HOST"]
port = int(os.environ.get("ELFLDR_PORT", "9021"))
path = sys.argv[1]
data = open(path, "rb").read()
if data[:4] != b"\x7fELF":
    raise SystemExit(f"{path} is not an ELF file")
sock = socket.create_connection((host, port), timeout=5)
sock.sendall(data)
sock.shutdown(socket.SHUT_WR)
sock.settimeout(4.0)
reply = b""
try:
    while len(reply) < 4000:
        chunk = sock.recv(4000)
        if not chunk:
            break
        reply += chunk
except OSError:
    pass
sock.close()
print(f"sent {len(data)} bytes of {os.path.basename(path)}; loader output: {reply[:600]!r}")
