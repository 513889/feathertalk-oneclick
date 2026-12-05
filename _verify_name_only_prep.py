# -*- coding: utf-8 -*-
"""Verify name-only create path up to sync gate (no GPU train)."""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pipeline import create_teacher

NAME = "正益老師"

def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

log(f"=== name-only prep verify: {NAME} (auto_train=False) ===")
try:
    out = create_teacher(
        name=NAME,
        page_url=None,
        uploaded_a_path=None,
        target_train_sec=180.0,
        log_cb=log,
        auto_train=False,
        force_rebuild=True,
        set_active=False,
    )
    log(f"OK status={out.get('status')} active={out.get('active_version')}")
    age = out.get("age") or {}
    sync = out.get("sync_gate") or {}
    src = out.get("source") or {}
    log(f"source={src.get('page_url')} {src.get('width')}x{src.get('height')}")
    log(f"age={age.get('summary')} is_old={age.get('is_old')}")
    log(f"sync passed={sync.get('passed')} corr={sync.get('best_corr')} lag={sync.get('best_lag_frames')}")
    log(f"a_train={out.get('a_train_path')}")
except Exception as e:
    log(f"FAIL: {e}")
    raise