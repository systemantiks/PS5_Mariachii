#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only recursive listing of exact console folders (MLSD after CWD; never NLST).

  ftp_ls.py DEPTH FOLDER [FOLDER ...]
"""
import os
import sys
from ftplib import FTP, error_perm

host = os.environ["PS5_HOST"]
port = int(os.environ.get("FTP_PORT", "2121"))
depth_limit = int(sys.argv[1])
roots = sys.argv[2:]


def walk(ftp, path, depth, rows):
    try:
        ftp.cwd(path)
    except error_perm as exc:
        rows.append((path, "missing", str(exc)))
        return
    entries = [(n, f) for n, f in ftp.mlsd() if n not in (".", "..")]
    for name, facts in sorted(entries):
        full = f"{path}/{name}"
        kind = facts.get("type", "?")
        rows.append((full, kind, facts.get("size", "")))
        if kind == "dir" and depth < depth_limit:
            walk(ftp, full, depth + 1, rows)


ftp = FTP()
ftp.connect(host, port, timeout=15)
ftp.login()
for root in roots:
    rows = []
    walk(ftp, root, 1, rows)
    files = [r for r in rows if r[1] == "file"]
    total = sum(int(r[2] or 0) for r in files)
    print(f"[{root}] {len(files)} files, {total} bytes")
    for full, kind, size in rows:
        print(f"    {kind:<7} {size:>12}  {full[len(root) + 1:]}")
ftp.quit()
