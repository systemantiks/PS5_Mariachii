#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Exact-path FTP helper (never NLST): ftp_file.py put LOCAL REMOTE | get REMOTE LOCAL | del REMOTE | text REMOTE 'content'"""
import io
import os
import sys
from ftplib import FTP, error_perm

host = os.environ["PS5_HOST"]
port = int(os.environ.get("FTP_PORT", "2121"))
action = sys.argv[1]
ftp = FTP()
ftp.connect(host, port, timeout=20)
ftp.login()
ftp.voidcmd("TYPE I")
try:
    if action == "put":
        with open(sys.argv[2], "rb") as stream:
            ftp.storbinary(f"STOR {sys.argv[3]}", stream)
        print(f"stored {sys.argv[3]} ({ftp.size(sys.argv[3])} bytes)")
    elif action == "text":
        data = sys.argv[3].encode()
        ftp.storbinary(f"STOR {sys.argv[2]}", io.BytesIO(data))
        print(f"stored {sys.argv[2]} ({len(data)} bytes)")
    elif action == "get":
        with open(sys.argv[3], "wb") as stream:
            ftp.retrbinary(f"RETR {sys.argv[2]}", stream.write)
        print(f"fetched {sys.argv[2]} ({os.path.getsize(sys.argv[3])} bytes)")
    elif action == "del":
        try:
            ftp.sendcmd(f"DELE {sys.argv[2]}")
            print(f"deleted {sys.argv[2]}")
        except error_perm as exc:
            print(f"not deleted {sys.argv[2]}: {exc}")
    else:
        raise SystemExit("unknown action")
finally:
    ftp.quit()
