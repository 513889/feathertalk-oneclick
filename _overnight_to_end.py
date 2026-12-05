# -*- coding: utf-8 -*-
"""Overnight supervisor: wait idle, then force-rebuild 正光/正德, full 正益."""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\AI_Experiments\feathertalk_oneclick")
PY = Path(r"C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe")
LOG = ROOT / "overnight_to_end.log"
DONE = ROOT / "overnight_DONE.txt"


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def gpu_busy() -> bool:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        mem_s, util_s = [p.strip() for p in raw.split(",")]
        return int(float(mem_s)) > 2500 or int(float(util_s)) > 15
    except Exception:
        return True


def work_busy() -> bool:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_Process | "
                    "Where-Object { $_.CommandLine -and "
                    "($_.CommandLine -match 'train\\.py' -or $_.CommandLine -match 'run_teacher\\.py') "
                    "-and ($_.CommandLine -notmatch 'overnight_to_end') } | "
                    "Measure-Object | Select-Object -ExpandProperty Count"
                ),
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        return int(out or "0") > 0
    except Exception:
        return True


def run_teacher(name: str, *extra: str) -> int:
    cmd = [str(PY), "-u", "run_teacher.py", name, "180", "60", *extra]
    log(f"EXEC {' '.join(cmd)}")
    with LOG.open("a", encoding="utf-8") as f:
        p = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    return int(p.returncode)


def main() -> int:
    LOG.write_text(f"overnight-start {datetime.now().isoformat()}\n", encoding="utf-8")
    if DONE.exists():
        DONE.unlink()
    log("wait for current batch / train to finish...")
    while True:
        if not gpu_busy() and not work_busy():
            time.sleep(90)
            if not gpu_busy() and not work_busy():
                break
        time.sleep(60)

    log("GPU idle. Phase1 正光 --force-rebuild")
    rc1 = run_teacher("正光老師", "--force-rebuild")
    log(f"phase1 exit={rc1}")

    log("Phase2 正德 --force-rebuild")
    rc2 = run_teacher("正德老師", "--force-rebuild")
    log(f"phase2 exit={rc2}")

    log("Phase3 正益 full")
    rc3 = run_teacher("正益老師")
    log(f"phase3 exit={rc3}")

    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except Exception:
        head = "unknown"
    msg = f"OVERNIGHT DONE {datetime.now().isoformat()} HEAD={head} rc={rc1},{rc2},{rc3}"
    DONE.write_text(msg + "\n", encoding="utf-8")
    log(msg)
    return 0 if (rc1 == 0 and rc2 == 0 and rc3 == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
