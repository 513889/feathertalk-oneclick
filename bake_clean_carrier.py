# -*- coding: utf-8 -*-
"""把老師 A_carrier 去標題／字幕後回寫為參數庫「乾淨母片」。

產出：
  teachers/<id>/A_carrier_raw.mp4   ← 保留原片（有字）
  teachers/<id>/A_carrier_clean.mp4 ← 乾淨母片（去字）
  profile：a_carrier_raw_path / a_carrier_clean_path / a_carrier_path→clean
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from carrier_clean import clean_video_overlays
from pipeline import TEACHERS_DIR


def bake_teacher(teacher_id: str, *, force: bool = False) -> dict:
    tdir = TEACHERS_DIR / teacher_id
    prof_path = tdir / "profile.json"
    if not prof_path.exists():
        raise FileNotFoundError(f"找不到 profile：{prof_path}")
    prof = json.loads(prof_path.read_text(encoding="utf-8-sig"))

    raw = tdir / "A_carrier_raw.mp4"
    clean = tdir / "A_carrier_clean.mp4"
    legacy = tdir / "A_carrier.mp4"

    src = Path(prof.get("a_carrier_path") or legacy)
    if not src.exists() and legacy.exists():
        src = legacy
    if not src.exists():
        raise FileNotFoundError(f"找不到載體：{src}")

    # 先保全原片
    if not raw.exists() or force:
        if src.resolve() != raw.resolve():
            shutil.copy2(src, raw)
            print(f"[{time.strftime('%H:%M:%S')}] RAW 已保存 → {raw.name} ({raw.stat().st_size})", flush=True)
        else:
            print(f"[{time.strftime('%H:%M:%S')}] RAW 已存在：{raw.name}", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] 沿用既有 RAW：{raw.name}", flush=True)

    if clean.exists() and not force and clean.stat().st_size > 100_000:
        print(f"[{time.strftime('%H:%M:%S')}] 乾淨母片已存在，略過去字：{clean.name}", flush=True)
    else:
        tmp = tdir / "_A_carrier_clean_tmp.mp4"
        if tmp.exists():
            tmp.unlink()
        print(f"[{time.strftime('%H:%M:%S')}] 開始去標題／字幕 → 乾淨母片…", flush=True)

        def log(m: str) -> None:
            print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

        clean_video_overlays(raw, tmp, log_cb=log)
        if not tmp.exists() or tmp.stat().st_size < 100_000:
            raise RuntimeError("去字失敗：輸出檔異常")
        if clean.exists():
            clean.unlink()
        tmp.rename(clean)
        print(f"[{time.strftime('%H:%M:%S')}] CLEAN 完成 → {clean.name} ({clean.stat().st_size})", flush=True)

    # 參數庫預設母片改指向乾淨版；並同步一份到 A_carrier.mp4 給舊路徑
    shutil.copy2(clean, legacy)
    prof["a_carrier_raw_path"] = str(raw)
    prof["a_carrier_clean_path"] = str(clean)
    prof["a_carrier_path"] = str(clean)
    prof["carrier_clean"] = {
        "status": "READY",
        "baked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw": raw.name,
        "clean": clean.name,
        "note": "標題＋字幕已抹除；對嘴預設用乾淨母片，不必再去字",
    }
    prof_path.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] profile 已更新：a_carrier_path → clean", flush=True)
    return {
        "teacher_id": teacher_id,
        "raw": str(raw),
        "clean": str(clean),
        "legacy_a_carrier": str(legacy),
        "raw_bytes": raw.stat().st_size,
        "clean_bytes": clean.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher_id", nargs="?", default="gao")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--all-ready", action="store_true", help="對所有 READY 老師烘焙")
    args = ap.parse_args()
    ids: list[str]
    if args.all_ready:
        ids = []
        for p in sorted(TEACHERS_DIR.glob("*/profile.json")):
            try:
                j = json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if (j.get("status") or "").upper() == "READY":
                ids.append(p.parent.name)
    else:
        ids = [args.teacher_id]
    for tid in ids:
        print(f"=== bake {tid} ===", flush=True)
        info = bake_teacher(tid, force=args.force)
        print("OK", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
