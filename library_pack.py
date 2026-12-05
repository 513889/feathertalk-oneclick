# -*- coding: utf-8 -*-
"""參數庫一鍵匯出／匯入（zip）。給同事下載用，不走 GitHub。"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from pipeline import TEACHERS_DIR, load_teacher, save_teacher


MANIFEST_NAME = "feathertalk_library_manifest.json"


def _safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." or "\u4e00" <= ch <= "\u9fff" else "_" for ch in s).strip("_") or "teacher"


def _collect_files(teacher_dir: Path, *, include_train: bool, include_source: bool) -> list[Path]:
    files: list[Path] = []
    for p in teacher_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(teacher_dir).as_posix().lower()
        name = p.name.lower()
        # 一律排除巨大／可重建暫存
        if name.endswith((".log", ".tmp", ".pyc")):
            continue
        if "/__pycache__/" in f"/{rel}/":
            continue
        if not include_source and name in {"source_raw.mp4", "carrier_catalog_raw.mp4"}:
            continue
        if not include_train and name in {"a_train.mp4"}:
            continue
        files.append(p)
    return files


def export_teacher_library(
    teacher_id: str,
    out_zip: Path,
    *,
    include_train: bool = True,
    include_source: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """把老師參數庫打成 zip（權重＋profile＋載體；訓練片可選）。"""
    log = log_cb or (lambda _m: None)
    tid = teacher_id.strip()
    tdir = TEACHERS_DIR / tid
    if not tdir.exists():
        raise FileNotFoundError(f"找不到參數庫資料夾：{tdir}")
    prof = load_teacher(tid)
    files = _collect_files(tdir, include_train=include_train, include_source=include_source)
    if not files:
        raise RuntimeError("參數庫資料夾是空的，無法匯出。")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "feathertalk_library_v1",
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "teacher_id": tid,
        "teacher_name": prof.get("name") or tid,
        "include_train": include_train,
        "include_source": include_source,
        "file_count": len(files),
        "note": "給同事下載／匯入用。勿整包推進 GitHub。",
    }
    log(f"匯出「{manifest['teacher_name']}」共 {len(files)} 個檔…")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
        for f in files:
            arc = Path(tid) / f.relative_to(tdir)
            zf.write(f, arcname=arc.as_posix())
            log(f"  + {arc.as_posix()} ({f.stat().st_size/1024/1024:.1f} MB)")
    size_mb = out_zip.stat().st_size / 1024 / 1024
    log(f"完成：{out_zip}（{size_mb:.1f} MB）")
    return {
        "teacher_id": tid,
        "teacher_name": manifest["teacher_name"],
        "zip_path": str(out_zip),
        "size_mb": round(size_mb, 1),
        "file_count": len(files),
        "manifest": manifest,
    }


def _rewrite_paths_in_obj(obj: Any, old_roots: list[str], new_teacher_dir: Path) -> Any:
    """把舊機器絕對路徑改寫到本機 teacher 資料夾。"""
    if isinstance(obj, dict):
        return {k: _rewrite_paths_in_obj(v, old_roots, new_teacher_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_paths_in_obj(v, old_roots, new_teacher_dir) for v in obj]
    if isinstance(obj, str):
        s = obj
        # 常見：整段舊 teachers/<id>/... 路徑
        m = re.search(r"[\\/]teachers[\\/]([^\\/]+)[\\/](.+)$", s.replace("/", "\\"))
        if m:
            rest = m.group(2).replace("\\", "/")
            return str((new_teacher_dir / rest).resolve())
        for old in old_roots:
            if old and s.startswith(old):
                tail = s[len(old) :].lstrip("\\/")
                return str((new_teacher_dir / Path(tail)).resolve())
        return s
    return obj


def import_teacher_library(
    zip_path: Path,
    *,
    overwrite: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """從 zip 匯入參數庫到本機 teachers/。"""
    log = log_cb or (lambda _m: None)
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到匯入檔：{zip_path}")

    with tempfile.TemporaryDirectory(prefix="ft_lib_import_") as tmp:
        tmpdir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir)
        manifest_path = tmpdir / MANIFEST_NAME
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # zip 內應有 <teacher_id>/...
        candidates = [p for p in tmpdir.iterdir() if p.is_dir()]
        if not candidates:
            raise RuntimeError("zip 內容不正確：找不到老師資料夾。")
        src_dir = candidates[0]
        tid = _safe_name(manifest.get("teacher_id") or src_dir.name)
        dest = TEACHERS_DIR / tid
        if dest.exists() and not overwrite:
            raise FileExistsError(f"本機已有參數庫「{tid}」。若要覆蓋請勾選覆蓋後再匯入。")
        if dest.exists() and overwrite:
            log(f"覆蓋既有參數庫：{dest}")
            shutil.rmtree(dest)
        shutil.copytree(src_dir, dest)
        log(f"已解壓到：{dest}")

        prof_path = dest / "profile.json"
        if not prof_path.exists():
            raise RuntimeError("匯入包缺少 profile.json")
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        prof = _rewrite_paths_in_obj(prof, [], dest)

        def _fix(obj: dict[str, Any], base: Path) -> None:
            mapping = {
                "a_train_path": "A_train.mp4",
                "a_carrier_path": "A_carrier.mp4",
                "local_ckpt_path": str(Path("ckpt") / "last.pth"),
            }
            for key, rel in mapping.items():
                cur = Path(str(obj.get(key) or ""))
                if obj.get(key) and cur.exists():
                    continue
                guess = base / rel
                if guess.exists():
                    obj[key] = str(guess.resolve())

        _fix(prof, dest)
        for v in prof.get("versions") or []:
            vid = v.get("id")
            base = dest / "versions" / vid if vid else dest
            _fix(v, base)

        prof["id"] = tid
        prof["imported_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_teacher(tid, prof)
        log(f"匯入完成：{prof.get('name') or tid}（{tid}）")
        return {
            "teacher_id": tid,
            "teacher_name": prof.get("name") or tid,
            "path": str(dest),
            "status": prof.get("status"),
            "manifest": manifest,
        }
