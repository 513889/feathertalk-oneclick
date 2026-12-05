# -*- coding: utf-8 -*-
"""成片／對照片倉庫：路徑可設定，不綁死某個槽位。

優先順序：
1) 環境變數 FT_DELIVERY_ROOT
2) 本機設定檔 local_settings.json 的 delivery_root
3) 預設：安裝目錄下的 delivery/（跟程式同機，不假設 D: 或 C:）
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent
SETTINGS_PATH = APP_ROOT / "local_settings.json"
DEFAULT_DELIVERY = APP_ROOT / "delivery"


def _read_settings() -> dict[str, Any]:
    if not SETTINGS_PATH.exists():
        return {}
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_settings(data: dict[str, Any]) -> None:
    cur = _read_settings()
    cur.update(data)
    SETTINGS_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")


def get_delivery_root() -> Path:
    env = (os.environ.get("FT_DELIVERY_ROOT") or "").strip()
    if env:
        root = Path(env)
    else:
        cfg = (_read_settings().get("delivery_root") or "").strip()
        root = Path(cfg) if cfg else DEFAULT_DELIVERY
    root.mkdir(parents=True, exist_ok=True)
    (root / "trial").mkdir(parents=True, exist_ok=True)
    (root / "prod").mkdir(parents=True, exist_ok=True)
    return root.resolve()


def set_delivery_root(path: str) -> Path:
    p = Path(path.strip()).expanduser()
    if not str(p):
        raise ValueError("倉庫路徑不可為空")
    p.mkdir(parents=True, exist_ok=True)
    (p / "trial").mkdir(parents=True, exist_ok=True)
    (p / "prod").mkdir(parents=True, exist_ok=True)
    _write_settings({"delivery_root": str(p.resolve())})
    return p.resolve()


def suggest_delivery_roots(limit: int = 8) -> list[dict[str, Any]]:
    """列出本機可用槽位剩餘空間，方便選大容量當倉庫（不自動改設定）。"""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    candidates: list[Path] = [DEFAULT_DELIVERY]
    if os.name == "nt":
        import string

        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:/")
            if drive.exists():
                candidates.append(drive / "FeatherTalk_delivery")
    else:
        candidates.append(Path.home() / "FeatherTalk_delivery")

    for cand in candidates:
        try:
            anchor = cand if cand.exists() else cand.parent
            if not anchor.exists():
                continue
            usage = shutil.disk_usage(str(anchor))
            key = str(anchor.resolve())
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "suggested_path": str(cand),
                    "drive_or_mount": key,
                    "free_gb": round(usage.free / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                    "is_default": cand.resolve() == DEFAULT_DELIVERY.resolve()
                    if DEFAULT_DELIVERY.parent.exists()
                    else False,
                }
            )
        except Exception:
            continue
    rows.sort(key=lambda r: r["free_gb"], reverse=True)
    return rows[:limit]


def archive_outputs(
    *,
    mode: str,
    teacher_name: str,
    job_id: str,
    files: dict[str, Path | None],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把成片／對照片拷進倉庫：delivery/{trial|prod}/{老師}/{時間_job}/"""
    mode_key = "trial" if str(mode).lower().startswith("trial") else "prod"
    root = get_delivery_root()
    safe_teacher = "".join(ch if ch.isalnum() or ch in "-_." or "\u4e00" <= ch <= "\u9fff" else "_" for ch in teacher_name).strip("_") or "teacher"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = root / mode_key / safe_teacher / f"{stamp}_{job_id}"
    dest.mkdir(parents=True, exist_ok=True)

    copied: dict[str, str] = {}
    for key, src in files.items():
        if not src:
            continue
        p = Path(src)
        if not p.exists():
            continue
        target = dest / p.name
        shutil.copy2(p, target)
        copied[key] = str(target)

    payload = {
        "mode": mode_key,
        "teacher": teacher_name,
        "job_id": job_id,
        "archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "delivery_root": str(root),
        "folder": str(dest),
        "files": copied,
        "meta": meta or {},
    }
    (dest / "meta.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
