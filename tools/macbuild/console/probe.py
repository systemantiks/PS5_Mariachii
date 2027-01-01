#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Report which of the usual homebrew service ports answer on the console (connect only).

  probe.py     (PS5_HOST)
"""
import os
import socket

host = os.environ["PS5_HOST"]
ports = {
    2121: "FTP (ftpsrv payload)", 1337: "FTP (etaHEN)", 3232: "kernel log (klogsrv payload)",
    9081: "kernel log (etaHEN)", 9021: "ELF loader", 9111: "ps5vkctl control payload",
    6546: "Mariachii debug server (developer build, title running)", 2323: "shell (shsrv)",
    8080: "web server (websrv)",
}
for port, name in sorted(ports.items()):
    sock = socket.socket()
    sock.settimeout(1.5)
    try:
        sock.connect((host, port))
    except OSError as exc:
        print(f"{port:>6}  closed  {name}  ({type(exc).__name__})")
    else:
        print(f"{port:>6}  OPEN    {name}")
    finally:
        sock.close()
