# -*- coding: utf-8 -*-
"""Overnight supervisor: rebuild/reinfer with AI mouth QC gate.

每個 phase 跑完 → qc_mouth_ai_check → 通過才標 done 並繼續；
失敗 → overnight_QC_FAIL.txt、不標 done、exit 1。

忙碌偵測：看本機 run_teacher/train 行程（不依賴 web API；CLI 批次本來就不進 JOBS）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "overnight_log.txt"
DONE = ROOT / "overnight_DONE.txt"
FAIL = ROOT / "overnight_QC_FAIL.txt"
STATE = ROOT / "overnight_state.json"
LEGACY_STATE = ROOT / "overnight_phase_state.json"

PHASES = [
    # key, teacher, extra args, require_ai_qc_after_infer
    ("phase1_zhengguang_force", "正光老師", ["--force-rebuild"], True),
    ("phase2_zhengde_force", "正德老師", ["--force-rebuild"], True),
    ("phase3_zhengyi", "正益老師", [], True),
    ("phase4_zhengguang_reinfer", "正光老師", [], True),
    ("phase5_zhengde_reinfer", "正德老師", [], True),
    ("phase6_zhengdun_reinfer", "正墩老師", [], True),
]

# 舊 overnight_phase_state 鍵 → 新鍵
LEGACY_KEY_MAP = {
    "phase1_zhengguang": "phase1_zhengguang_force",
    "phase2_zhengde": "phase2_zhengde_force",
    "phase3_zhengyi": "phase3_zhengyi",
}


def resolve_py() -> Path:
    cands = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        Path(r"C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe"),
        Path(sys.executable),
    ]
    for c in cands:
        if c.exists():
            return c
    return Path(sys.executable)


PY = resolve_py()


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    state: dict = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    # merge legacy done flags once
    if LEGACY_STATE.exists():
        try:
            legacy = json.loads(LEGACY_STATE.read_text(encoding="utf-8"))
            for old_k, new_k in LEGACY_KEY_MAP.items():
                if legacy.get(old_k) == "done" and state.get(new_k) != "done":
                    # force phases already finished earlier this overnight — mark done
                    state[new_k] = "done"
            if legacy.get("started_at") and not state.get("started_at"):
                state["started_at"] = legacy["started_at"]
        except Exception:
            pass
    return state


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _proc_cmdlines() -> list[str]:
    """Return CommandLine strings for python processes (Windows)."""
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                    "ForEach-Object { $_.CommandLine }"
                ),
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    except Exception as e:
        log(f"proc list err: {e}")
        return []


def teacher_job_busy(teacher: str) -> bool:
    """True if run_teacher/train/infer for this teacher is active."""
    needles = [
        f"run_teacher.py {teacher}",
        f"run_teacher.py  {teacher}",
        f"teachers\\{teacher}",
        f"teachers/{teacher}",
    ]
    # also match unicode path fragments
    for cl in _proc_cmdlines():
        if "_overnight_to_end.py" in cl:
            continue
        if "feathertalk_oneclick" not in cl and "run_teacher.py" not in cl:
            # still allow latentsync train.py if save_dir points at teacher
            if "train.py" not in cl and "inference" not in cl:
                continue
        for n in needles:
            if n in cl:
                return True
        # run_teacher without path but with teacher arg
        if "run_teacher.py" in cl and teacher in cl:
            return True
        if "train.py" in cl and teacher in cl:
            return True
    return False


def any_teacher_busy() -> list[str]:
    busy = []
    for _k, name, _e, _q in PHASES:
        if teacher_job_busy(name) and name not in busy:
            busy.append(name)
    return busy


def wait_until_idle(label: str, poll: float = 20.0) -> None:
    while True:
        busy = any_teacher_busy()
        if not busy:
            log(f"idle ok ({label})")
            return
        log(f"wait idle ({label}): {', '.join(busy)}")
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


def process_phase(
    key: str,
    name: str,
    extra: list[str],
    need_qc: bool,
    state: dict,
    started: datetime,
) -> int:
    if state.get(key) == "done":
        log(f"{key}: skip (already done)")
        return 0

    ran_infer = False
    if teacher_job_busy(name):
        log(f"{key}: adopt in-flight {name}")
        wait_teacher_job(name)
        ran_infer = True
    elif extra and recent_ckpt(name, started):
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
        f.write(f"\novernight-start {started.isoformat()} py={PY}\n")
    if DONE.exists():
        DONE.unlink()
    if FAIL.exists():
        FAIL.unlink()

    state = load_state()
    try:
        if state.get("started_at"):
            prev = datetime.fromisoformat(state["started_at"])
            if (started - prev).total_seconds() > 36 * 3600:
                # keep done flags for force phases if ckpt today, but refresh clock
                keep = {k: v for k, v in state.items() if k.startswith("phase") and v == "done"}
                state = {"started_at": started.isoformat(), **keep}
    except Exception:
        state = {"started_at": started.isoformat()}
    state.setdefault("started_at", started.isoformat())
    save_state(state)
    log(f"state loaded: {json.dumps(state, ensure_ascii=False)}")

    # 先接手進行中的老師：等結束 → AI QC → 標 done（避免後面又重跑一次）
    for key, name, _extra, need_qc in PHASES:
        if state.get(key) == "done":
            continue
        if teacher_job_busy(name):
            log(f"{key}: pre-adopt wait {name}")
            wait_teacher_job(name)
            if need_qc:
                report = ai_qc(name, key)
                if not report.get("ok"):
                    mark_qc_fail(key, name, report)
                    return 2
            state[key] = "done"
            save_state(state)
            log(f"{key}: adopted + QC done")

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
