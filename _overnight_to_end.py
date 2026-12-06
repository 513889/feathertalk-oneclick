# -*- coding: utf-8 -*-
"""Overnight supervisor: rebuild train+infer then reinfer with AI mouth QC gate.

規則：每個 phase 跑完 → qc_mouth_ai_check → 通過才標 done 並繼續；
失敗 → 寫 overnight_QC_FAIL.txt、不標 done、exit 1（外層可 debug→推 GitHub→再跑）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "overnight_log.txt"
DONE = ROOT / "overnight_DONE.txt"
FAIL = ROOT / "overnight_QC_FAIL.txt"
STATE = ROOT / "overnight_state.json"
API = "http://127.0.0.1:18765"

PHASES = [
    # key, teacher, extra args for run_teacher.py, require_ai_qc
    ("phase1_zhengguang_force", "正光老師", ["--force-rebuild"], True),
    ("phase2_zhengde_force", "正德老師", ["--force-rebuild"], True),
    ("phase3_zhengyi", "正益老師", [], True),
    ("phase4_zhengguang_reinfer", "正光老師", [], True),
    ("phase5_zhengde_reinfer", "正德老師", [], True),
    ("phase6_zhengdun_reinfer", "正墩老師", [], True),
]


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def api_json(path: str):
    try:
        import urllib.request

        with urllib.request.urlopen(API + path, timeout=8) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def teacher_job_busy(teacher: str) -> bool:
    data = api_json("/api/jobs")
    if not data:
        return False
    for j in data.get("jobs") or []:
        if j.get("teacher") == teacher and j.get("status") in ("queued", "running"):
            return True
    return False


def wait_until_idle(label: str, poll: float = 20.0) -> None:
    while True:
        data = api_json("/api/jobs")
        busy = []
        if data:
            for j in data.get("jobs") or []:
                if j.get("status") in ("queued", "running"):
                    busy.append(f"{j.get('id')}({j.get('teacher')}:{j.get('status')})")
        if not busy:
            log(f"idle ok ({label})")
            return
        log(f"wait idle ({label}): {', '.join(busy[:4])}")
        time.sleep(poll)


def wait_teacher_job(teacher: str, poll: float = 20.0) -> None:
    while teacher_job_busy(teacher):
        log(f"adopt wait: {teacher} still busy")
        time.sleep(poll)
    log(f"adopt wait: {teacher} idle")


def recent_ckpt(teacher: str, newer_than: datetime) -> bool:
    ckpt = ROOT / "teachers" / teacher / "ckpt" / "last.pth"
    if not ckpt.exists():
        versions = ROOT / "teachers" / teacher / "versions"
        if versions.exists():
            candidates = sorted(
                versions.glob("*/ckpt/last.pth"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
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


def ai_qc(teacher: str, phase_key: str) -> dict:
    out = ROOT / "qc_mouth" / f"{phase_key}_{teacher}.json"
    cmd = [
        str(PY),
        "-u",
        str(ROOT / "qc_mouth_ai_check.py"),
        "--teacher",
        teacher,
        "--out",
        str(out),
    ]
    log(f"AI-QC EXEC {' '.join(cmd)}")
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    except Exception:
        data = {}
    if not data:
        data = {
            "ok": False,
            "reason": f"QC 無結果 stdout={p.stdout[-500:]} stderr={p.stderr[-500:]}",
            "teacher": teacher,
            "phase": phase_key,
        }
    data["phase"] = phase_key
    data["qc_exit"] = int(p.returncode)
    log(f"AI-QC {phase_key}/{teacher}: ok={data.get('ok')} reason={data.get('reason')}")
    return data


def mark_qc_fail(phase_key: str, teacher: str, report: dict) -> None:
    payload = {
        "failed_at": datetime.now().isoformat(timespec="seconds"),
        "phase": phase_key,
        "teacher": teacher,
        "report": report,
        "hint": "先 debug 修正→推 GitHub→5060 pull→重跑 overnight（會從未 done 的 phase 續跑）",
    }
    FAIL.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"QC FAIL written → {FAIL}")


def process_phase(key: str, name: str, extra: list[str], need_qc: bool, state: dict, started: datetime) -> int:
    """Run one phase. Return 0 ok, non-zero stop overnight."""
    if state.get(key) == "done":
        log(f"{key}: skip (already done)")
        return 0

    ran_infer = False
    if teacher_job_busy(name):
        log(f"{key}: adopt before exec {name}")
        wait_teacher_job(name)
        ran_infer = True  # in-flight job includes infer
    elif extra and recent_ckpt(name, started):
        # force-rebuild 已在本次 overnight 完成；色修靠後續 reinfer phase，此處不 QC 舊黃片
        log(f"{key}: skip (ckpt newer than overnight start); defer color QC to reinfer")
        state[key] = "done"
        save_state(state)
        return 0
    else:
        log(f"{key}: start {name} {' '.join(extra)}")
        rc = run_teacher(name, *extra)
        log(f"{key}: exit={rc}")
        if rc != 0:
            mark_qc_fail(key, name, {"ok": False, "reason": f"run_teacher exit={rc}"})
            return rc
        ran_infer = True

    # QC only after a real infer this phase (or adopted job that just finished)
    if need_qc and ran_infer:
        report = ai_qc(name, key)
        if not report.get("ok"):
            mark_qc_fail(key, name, report)
            return 2

    state[key] = "done"
    save_state(state)
    log(f"{key}: done (QC pass)" if (need_qc and ran_infer) else f"{key}: done")
    return 0


def main() -> int:
    started = datetime.now()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\novernight-start {started.isoformat()}\n")
    if DONE.exists():
        DONE.unlink()
    if FAIL.exists():
        FAIL.unlink()

    state = load_state()
    try:
        if state.get("started_at"):
            prev = datetime.fromisoformat(state["started_at"])
            if (started - prev).total_seconds() > 12 * 3600:
                state = {}
    except Exception:
        state = {}
    state.setdefault("started_at", started.isoformat())
    save_state(state)

    # Adopt any orphan in-flight teacher jobs for unfinished phases (do not mark done yet).
    for key, name, _extra, _qc in PHASES:
        if state.get(key) == "done":
            continue
        if teacher_job_busy(name):
            log(f"{key}: adopt in-flight {name} (will QC after idle)")
            wait_teacher_job(name)

    wait_until_idle("before phases")

    rcs: list[int] = []
    for key, name, extra, need_qc in PHASES:
        rc = process_phase(key, name, extra, need_qc, state, started)
        rcs.append(rc)
        if rc != 0:
            log(f"STOP overnight after {key} rc={rc}")
            return rc

    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except Exception:
        head = "unknown"
    msg = (
        f"OVERNIGHT DONE {datetime.now().isoformat()} HEAD={head} "
        f"rc={','.join(map(str, rcs))} state={json.dumps(state, ensure_ascii=False)}"
    )
    DONE.write_text(msg + "\n", encoding="utf-8")
    log(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
