# -*- coding: utf-8 -*-
"""老師參數庫版本化：新舊並存、可選 active；不覆蓋舊版。提煉版預留 kind=refined。"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any


def versions_root(teacher_dir: Path) -> Path:
    return teacher_dir / "versions"


def new_version_id(tag: str = "") -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (tag or ""))[:40].strip("_")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"v_{stamp}_{safe}" if safe else f"v_{stamp}"


def list_versions(profile: dict[str, Any]) -> list[dict[str, Any]]:
    return list(profile.get("versions") or [])


def resolve_version(profile: dict[str, Any], version_id: str | None = None) -> dict[str, Any]:
    versions = list_versions(profile)
    if not versions:
        # 相容舊 profile：把頂層路徑視為單一版本
        return {
            "id": profile.get("active_version") or "legacy",
            "kind": "train",
            "a_train_path": profile.get("a_train_path"),
            "a_carrier_path": profile.get("a_carrier_path"),
            "local_ckpt_path": profile.get("local_ckpt_path"),
            "source": profile.get("source"),
            "status": profile.get("status"),
        }
    vid = version_id or profile.get("active_version") or versions[-1]["id"]
    for v in versions:
        if v.get("id") == vid:
            return v
    raise FileNotFoundError(f"找不到參數庫版本：{vid}")


def create_version_dir(teacher_dir: Path, tag: str = "") -> tuple[str, Path]:
    vid = new_version_id(tag)
    vdir = versions_root(teacher_dir) / vid
    vdir.mkdir(parents=True, exist_ok=False)
    (vdir / "ckpt").mkdir(parents=True, exist_ok=True)
    return vid, vdir


def register_version(
    profile: dict[str, Any],
    version: dict[str, Any],
    *,
    set_active: bool = True,
) -> dict[str, Any]:
    versions = list_versions(profile)
    versions.append(version)
    profile["versions"] = versions
    if set_active:
        profile["active_version"] = version["id"]
        profile["a_train_path"] = version.get("a_train_path")
        profile["a_carrier_path"] = version.get("a_carrier_path")
        profile["local_ckpt_path"] = version.get("local_ckpt_path")
        profile["source"] = version.get("source") or profile.get("source")
        profile["sync_gate"] = version.get("sync_gate") or profile.get("sync_gate")
        profile["quality"] = version.get("quality")
        profile["age"] = version.get("age")
    profile["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return profile


def set_active_version(profile: dict[str, Any], version_id: str) -> dict[str, Any]:
    v = resolve_version(profile, version_id)
    profile["active_version"] = v["id"]
    profile["a_train_path"] = v.get("a_train_path")
    profile["a_carrier_path"] = v.get("a_carrier_path")
    profile["local_ckpt_path"] = v.get("local_ckpt_path")
    profile["source"] = v.get("source") or profile.get("source")
    profile["sync_gate"] = v.get("sync_gate") or profile.get("sync_gate")
    profile["quality"] = v.get("quality")
    profile["age"] = v.get("age")
    profile["status"] = v.get("status") or profile.get("status")
    profile["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return profile


def migrate_legacy_to_version_if_needed(teacher_dir: Path, profile: dict[str, Any]) -> dict[str, Any]:
    """舊版單一 ckpt 結構升級為 versions/，不刪除舊檔。"""
    if profile.get("versions"):
        return profile
    a_train = Path(profile.get("a_train_path") or "")
    a_carrier = Path(profile.get("a_carrier_path") or "")
    ckpt = Path(profile.get("local_ckpt_path") or "")
    # Path("") 在 Windows 會變成「.」且 exists()=True，不可當成有效訓練片去 copy2
    if not (a_train.is_file() and a_carrier.is_file()):
        return profile
    vid, vdir = create_version_dir(teacher_dir, tag="legacy")
    for src, name in ((a_train, "A_train.mp4"), (a_carrier, "A_carrier.mp4")):
        dst = vdir / name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
    ckpt_dst = vdir / "ckpt" / "last.pth"
    if ckpt.exists():
        shutil.copy2(ckpt, ckpt_dst)
    meta = {
        "id": vid,
        "kind": "train",
        "status": profile.get("status"),
        "a_train_path": str(vdir / "A_train.mp4"),
        "a_carrier_path": str(vdir / "A_carrier.mp4"),
        "local_ckpt_path": str(ckpt_dst) if ckpt_dst.exists() else profile.get("local_ckpt_path"),
        "source": profile.get("source"),
        "sync_gate": profile.get("sync_gate"),
        "note": "由舊版單一庫遷移，原檔保留",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (vdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    register_version(profile, meta, set_active=True)
    return profile
