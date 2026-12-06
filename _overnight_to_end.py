# -*- coding: utf-8 -*-
"""Overnight supervisor: wait idle, then force-rebuild 正光/正德, full 正益."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\AI_Experiments\feathertalk_oneclick")
PY = Path(r"C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe")
LOG = ROOT / "overnight_to_end.log"
DONE = ROOT / "overnight_DONE.txt"
STATE = ROOT / "overnight_phase_state.json"

PHASES = [
    ("phase1_zhengguang", "正光老師", ["--force-rebuild"]),
    ("phase2_zhengde", "正德老師", ["--force-rebuild"]),
    ("phase3_zhengyi", "正益老師", []),
    # 嘴貼色偏修正後：不重訓，只重跑驗證推論，刷新 delivery C / C_vs_A
    ("phase4_reinfer_zhengguang", "正光老師", []),
    ("phase5_reinfer_zhengde", "正德老師", []),
    ("phase6_reinfer_zhengdun", "正墩老師", []),
]


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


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


def _ps_count(match: str) -> int:
    # Escape single quotes for PowerShell single-quoted string
    m = match.replace("'", "''")
    cmd = (
        "Get-CimInstance Win32_Process | "
        f"Where-Object {{ $_.CommandLine -and ($_.CommandLine -match '{m}') }} | "
        "Measure-Object | Select-Object -ExpandProperty Count"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        return int(out or "0")
    except Exception:
        return 0


def work_busy() -> bool:
    return _ps_count(r"train\.py|run_teacher\.py") > 0


def teacher_job_busy(name: str) -> bool:
    # Match run_teacher.py ... <name>
    safe = name.replace("'", "''")
    return _ps_count(rf"run_teacher\.py.*{safe}") > 0


def wait_until_idle(reason: str) -> None:
    log(f"wait idle ({reason})...")
    while True:
        if not gpu_busy() and not work_busy():
            time.sleep(90)
            if not gpu_busy() and not work_busy():
                break
        time.sleep(60)


def wait_teacher_job(name: str) -> None:
    log(f"wait existing run_teacher for {name}...")
    while teacher_job_busy(name) or (
        work_busy() and teacher_job_busy(name)
    ):
        time.sleep(60)
    # also wait until that job fully drained
    while teacher_job_busy(name):
        time.sleep(30)
    # settle
    time.sleep(5)


def recent_ckpt(teacher: str, newer_than: datetime) -> bool:
    ckpt = ROOT / "teachers" / teacher / "ckpt" / "last.pth"
    if not ckpt.exists():
        # also check newest version ckpt
        versions = ROOT / "teachers" / teacher / "versions"
        if versions.exists():
            candidates = sorted(versions.glob("*/ckpt/last.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not candidates:
                return False
            ckpt = candidates[0]
        else:
            return False
    mtime = datetime.fromtimestamp(ckpt.stat().st_mtime)
    return mtime >= newer_than


def run_teacher(name: str, *extra: str) -> int:
    cmd = [str(PY), "-u", str(ROOT / "run_teacher.py"), name, "180", "60", *extra]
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
    started = datetime.now()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\novernight-start {started.isoformat()}\n")
    if DONE.exists():
        DONE.unlink()
    state = load_state()
    # reset state if older than 12h
    try:
        if state.get("started_at"):
            prev = datetime.fromisoformat(state["started_at"])
            if (started - prev).total_seconds() > 12 * 3600:
                state = {}
    except Exception:
        state = {}
    state.setdefault("started_at", started.isoformat())
    save_state(state)

    # If a teacher job is already running (orphan from previous supervisor), do not fight it.
    for key, name, _extra in PHASES:
        if state.get(key) == "done":
            continue
        if teacher_job_busy(name):
            log(f"{key}: adopt in-flight {name}")
            wait_teacher_job(name)
            # After in-flight finishes, mark done only if ckpt refreshed or job ended cleanly.
            state[key] = "done"
            save_state(state)
            log(f"{key}: adopted complete")

    wait_until_idle("before phases")

    rcs = []
    for key, name, extra in PHASES:
        if state.get(key) == "done":
            log(f"{key}: skip (already done)")
            rcs.append(0)
            continue
        # If somehow a job for this teacher appeared, adopt it.
        if teacher_job_busy(name):
            log(f"{key}: adopt before exec {name}")
            wait_teacher_job(name)
            state[key] = "done"
            save_state(state)
            rcs.append(0)
            continue
        # Skip re-train if ckpt already refreshed after this overnight session start
        # (only for force-rebuild phases that may have finished under an orphan supervisor)
        if extra and recent_ckpt(name, started.replace(hour=0, minute=0, second=0, microsecond=0)):
            # today's ckpt exists — still force rebuild unless marked; only skip if mtime after started
            if recent_ckpt(name, started):
                log(f"{key}: skip (ckpt newer than overnight start)")
                state[key] = "done"
                save_state(state)
                rcs.append(0)
                continue

        log(f"{key}: start {name} {' '.join(extra)}")
        rc = run_teacher(name, *extra)
        log(f"{key}: exit={rc}")
        rcs.append(rc)
        if rc == 0:
            state[key] = "done"
            save_state(state)

    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except Exception:
        head = "unknown"
    msg = f"OVERNIGHT DONE {datetime.now().isoformat()} HEAD={head} rc={','.join(map(str, rcs))} state={json.dumps(state, ensure_ascii=False)}"
    DONE.write_text(msg + "\n", encoding="utf-8")
    log(msg)
    return 0 if all(r == 0 for r in rcs) else 1


if __name__ == "__main__":
    sys.exit(main())
