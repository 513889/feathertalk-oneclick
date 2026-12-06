# -*- coding: utf-8 -*-
"""Detach-start _overnight_to_end.py and exit immediately."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "_overnight_to_end.py"
OUT = ROOT / "overnight_supervisor.out.log"
ERR = ROOT / "overnight_supervisor.err.log"

CANDS = [
    ROOT / ".venv" / "Scripts" / "python.exe",
    Path(r"C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"),
    Path(r"C:\pinokio\bin\miniforge\python.exe"),
    Path(sys.executable),
]
PY = next((c for c in CANDS if c.exists()), Path(sys.executable))

CREATE_NEW_PROCESS_GROUP = 0x00000200
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000

out_f = open(OUT, "a", encoding="utf-8", errors="replace")
err_f = open(ERR, "a", encoding="utf-8", errors="replace")
out_f.write(f"\n--- launch {PY} ---\n")
out_f.flush()

proc = subprocess.Popen(
    [str(PY), "-u", str(SCRIPT)],
    cwd=str(ROOT),
    stdout=out_f,
    stderr=err_f,
    stdin=subprocess.DEVNULL,
    creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW,
    close_fds=True,
)
print(f"launched pid={proc.pid} py={PY}", flush=True)
