# -*- coding: utf-8 -*-
"""FeatherTalk 一鍵量產管線 Web 伺服器（FastAPI, 預設 port 8792）。"""
from __future__ import annotations

import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from enlighten_crawler import (
    crawl_enlighten_catalog,
    get_teacher_episodes,
    load_enlighten_catalog,
)
from delivery_store import get_delivery_root, set_delivery_root, suggest_delivery_roots
from library_pack import export_teacher_library, import_teacher_library
from library_versions import list_versions, set_active_version
from pipeline import (
    APP_ROOT,
    JOBS_DIR,
    TEACHERS_DIR,
    create_teacher_from_source,
    list_teachers,
    load_teacher,
    run_lipsync_job,
    save_teacher,
    seed_initial_teachers,
)
import rules

STATIC_DIR = APP_ROOT / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = APP_ROOT / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = APP_ROOT / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

HOST = os.environ.get("FT_HOST", "0.0.0.0")
PORT = int(os.environ.get("FT_PORT", "8792"))

app = FastAPI(title="FeatherTalk 一鍵量產管線", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


def _job_log(jid: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with JOBS_LOCK:
        j = JOBS.setdefault(jid, {"id": jid, "status": "RUNNING", "logs": []})
        j["logs"].append(f"[{ts}] {msg}")
        j["last_message"] = msg


def _job_update(jid: str, **kw: Any) -> None:
    with JOBS_LOCK:
        j = JOBS.setdefault(jid, {"id": jid, "status": "RUNNING", "logs": []})
        j.update(kw)


@app.on_event("startup")
def _on_startup() -> None:
    seed_initial_teachers()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/rules")
def get_rules() -> dict[str, Any]:
    return {
        "resolution": f"{rules.TARGET_WIDTH}x{rules.TARGET_HEIGHT}",
        "fps": rules.TARGET_FPS,
        "a_train_min_sec": rules.A_TRAIN_MIN_SEC,
        "a_train_recommended_sec": rules.A_TRAIN_RECOMMENDED_SEC,
        "a_train_max_sec": rules.A_TRAIN_MAX_SEC,
        "a_carrier_min_sec": rules.A_CARRIER_MIN_SEC,
        "allow_carrier_splice": rules.ALLOW_CARRIER_SPLICE,
        "enable_pingpong_loop": rules.ENABLE_PINGPONG_LOOP,
        "sync_min_corr": rules.SYNC_MIN_CORR,
        "sync_max_abs_lag_frames": rules.SYNC_MAX_ABS_LAG_FRAMES,
        "epochs": rules.FT_EPOCHS,
        "mouth_weight": rules.FT_MOUTH_WEIGHT,
        "a_min_series": rules.A_MIN_SERIES,
        "a_visual_sharp_min": rules.A_VISUAL_SHARP_MIN,
        "a_visual_sat_min": rules.A_VISUAL_SAT_MIN,
        "allow_old_a_env": rules.ALLOW_OLD_A,
        "output_audio_sr": rules.OUTPUT_AUDIO_SR,
        "delivery_root": str(get_delivery_root()),
        "github_syncs_libraries": False,
        "teachers_dir": str(TEACHERS_DIR.resolve()),
        "exports_dir": str(EXPORTS_DIR.resolve()),
        "app_root": str(APP_ROOT.resolve()),
        "data_on_system_drive": str(TEACHERS_DIR.resolve()).lower().startswith("c:"),
    }


@app.get("/api/settings/delivery")
def api_get_delivery() -> dict[str, Any]:
    root = get_delivery_root()
    return {
        "delivery_root": str(root),
        "trial_dir": str(root / "trial"),
        "prod_dir": str(root / "prod"),
        "note": "倉庫路徑可改；不要假設一定是 D:。可用環境變數 FT_DELIVERY_ROOT 或下方 API 設定。",
        "suggestions": suggest_delivery_roots(),
    }


@app.post("/api/settings/delivery")
async def api_set_delivery(path: str = Form(...)) -> dict[str, Any]:
    try:
        root = set_delivery_root(path)
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {
        "status": "OK",
        "delivery_root": str(root),
        "trial_dir": str(root / "trial"),
        "prod_dir": str(root / "prod"),
    }


@app.get("/api/enlighten/catalog")
def api_enlighten_catalog() -> dict[str, Any]:
    cat = load_enlighten_catalog()
    teachers_summary = [
        {
            "name": tname,
            "episode_count": len(eps),
            "latest_series": eps[0]["series"] if eps else "",
            "sample_url": eps[0]["url"] if eps else "",
        }
        for tname, eps in cat.get("teachers", {}).items()
    ]
    return {
        "updated_at": cat.get("updated_at"),
        "series_count": cat.get("series_count", 0),
        "teacher_count": cat.get("teacher_count", 0),
        "episode_count": cat.get("episode_count", 0),
        "teachers": teachers_summary,
    }


@app.post("/api/enlighten/crawl")
def api_enlighten_crawl() -> dict[str, Any]:
    cat = crawl_enlighten_catalog()
    return {
        "status": "DONE",
        "updated_at": cat.get("updated_at"),
        "series_count": cat.get("series_count", 0),
        "teacher_count": cat.get("teacher_count", 0),
        "episode_count": cat.get("episode_count", 0),
    }


@app.get("/api/enlighten/teachers/{teacher_name}/episodes")
def api_enlighten_teacher_episodes(teacher_name: str) -> dict[str, Any]:
    eps = get_teacher_episodes(teacher_name, auto_crawl=False)
    return {"teacher": teacher_name, "episode_count": len(eps), "episodes": eps}


@app.get("/api/teachers")
def api_list_teachers() -> dict[str, Any]:
    return {"teachers": list_teachers()}


@app.post("/api/teachers/create")
async def api_create_teacher(
    name: str = Form(...),
    page_url: str = Form(""),
    target_train_sec: float = Form(rules.A_TRAIN_RECOMMENDED_SEC),
    a_video: UploadFile | None = File(None),
    force_rebuild: str = Form("0"),
    allow_old: str = Form("0"),
    set_active: str = Form("1"),
) -> dict[str, Any]:
    if not name.strip():
        raise HTTPException(400, "請輸入或選取老師名稱")

    raw_urls = [u.strip() for u in page_url.replace(",", "\n").splitlines() if u.strip()]
    force = force_rebuild.strip() in ("1", "true", "True", "yes")
    allow = allow_old.strip() in ("1", "true", "True", "yes")
    active = set_active.strip() not in ("0", "false", "False", "no")

    jid = f"train_{uuid.uuid4().hex[:10]}"
    saved_a: Path | None = None
    if a_video is not None and a_video.filename:
        saved_a = UPLOADS_DIR / f"{jid}_{a_video.filename}"
        with saved_a.open("wb") as f:
            shutil.copyfileobj(a_video.file, f)

    _job_update(jid, type="create_teacher", status="RUNNING", name=name.strip(), logs=[])

    def _worker() -> None:
        try:
            prof = create_teacher_from_source(
                name=name.strip(),
                log_cb=lambda m: _job_log(jid, m),
                page_urls=raw_urls or None,
                uploaded_a_path=saved_a,
                target_train_sec=max(rules.A_TRAIN_MIN_SEC, min(target_train_sec, rules.A_TRAIN_MAX_SEC)),
                auto_train=True,
                auto_fallback_enlighten=True,
                force_rebuild=force,
                allow_old=allow if allow else None,
                set_active=active,
            )
            _job_update(jid, status="DONE", result=prof)
        except Exception as e:
            _job_log(jid, f"失敗：{e}")
            _job_update(jid, status="ERROR", error=str(e), traceback=traceback.format_exc())

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": jid, "status": "RUNNING"}


@app.post("/api/teachers/{teacher_id}/bake_clean_carrier")
def api_bake_clean_carrier(teacher_id: str, force: str = Form("0")) -> dict[str, Any]:
    """把參數庫原片去標題／字幕後回寫為乾淨母片。"""
    jid = f"bake_{uuid.uuid4().hex[:10]}"
    do_force = force.strip().lower() in ("1", "true", "yes", "on")
    _job_update(jid, type="bake_clean", status="RUNNING", teacher_id=teacher_id, logs=[])

    def _worker() -> None:
        try:
            from bake_clean_carrier import bake_teacher

            info = bake_teacher(teacher_id, force=do_force)
            _job_update(jid, status="DONE", result=info)
        except Exception as e:
            _job_log(jid, f"失敗：{e}")
            _job_update(jid, status="ERROR", error=str(e), traceback=traceback.format_exc())

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": jid, "status": "RUNNING"}


@app.get("/api/teachers/{teacher_id}/versions")
def api_teacher_versions(teacher_id: str) -> dict[str, Any]:
    try:
        prof = load_teacher(teacher_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {
        "teacher_id": teacher_id,
        "active_version": prof.get("active_version"),
        "versions": list_versions(prof),
    }


@app.post("/api/teachers/{teacher_id}/active_version")
async def api_set_active_version(teacher_id: str, version_id: str = Form(...)) -> dict[str, Any]:
    try:
        prof = load_teacher(teacher_id)
        set_active_version(prof, version_id)
        save_teacher(teacher_id, prof)
    except Exception as e:
        raise HTTPException(400, str(e)) from e
    return {"teacher_id": teacher_id, "active_version": version_id, "status": "OK"}


@app.post("/api/teachers/{teacher_id}/export")
async def api_export_teacher(
    teacher_id: str,
    include_train: str = Form("1"),
    include_source: str = Form("0"),
) -> dict[str, Any]:
    """匯出參數庫 zip（放 exports/，給同事下載／上傳 Google Drive）。"""
    jid = f"export_{uuid.uuid4().hex[:10]}"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_zip = EXPORTS_DIR / f"feathertalk_library_{teacher_id}_{stamp}.zip"
    _job_update(jid, type="export_library", status="RUNNING", teacher_id=teacher_id, logs=[])

    def _worker() -> None:
        try:
            res = export_teacher_library(
                teacher_id,
                out_zip,
                include_train=include_train.strip() in ("1", "true", "True", "yes"),
                include_source=include_source.strip() in ("1", "true", "True", "yes"),
                log_cb=lambda m: _job_log(jid, m),
            )
            _job_update(jid, status="DONE", result=res)
        except Exception as e:
            _job_log(jid, f"失敗：{e}")
            _job_update(jid, status="ERROR", error=str(e), traceback=traceback.format_exc())

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": jid, "status": "RUNNING"}


@app.get("/api/exports/{filename}")
def api_download_export(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = EXPORTS_DIR / safe
    if not p.exists() or not p.is_file():
        raise HTTPException(404, "找不到匯出檔")
    return FileResponse(str(p), filename=safe, media_type="application/zip")


@app.post("/api/teachers/import")
async def api_import_teacher(
    library_zip: UploadFile = File(...),
    overwrite: str = Form("0"),
) -> dict[str, Any]:
    """匯入同事提供的參數庫 zip。"""
    if not library_zip.filename:
        raise HTTPException(400, "請上傳 zip")
    jid = f"import_{uuid.uuid4().hex[:10]}"
    saved = UPLOADS_DIR / f"{jid}_{Path(library_zip.filename).name}"
    with saved.open("wb") as f:
        shutil.copyfileobj(library_zip.file, f)
    _job_update(jid, type="import_library", status="RUNNING", logs=[])

    def _worker() -> None:
        try:
            res = import_teacher_library(
                saved,
                overwrite=overwrite.strip() in ("1", "true", "True", "yes"),
                log_cb=lambda m: _job_log(jid, m),
            )
            _job_update(jid, status="DONE", result=res)
        except Exception as e:
            _job_log(jid, f"失敗：{e}")
            _job_update(jid, status="ERROR", error=str(e), traceback=traceback.format_exc())

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": jid, "status": "RUNNING"}


def _save_upload(upload: UploadFile | None, folder: Path, prefix: str) -> Path | None:
    if upload is None or not upload.filename:
        return None
    dest = folder / f"{prefix}_{Path(upload.filename).name}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dest


def _flag01(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


@app.post("/api/jobs/infer")
async def api_infer(
    teacher_id: str = Form(...),
    b_audio: UploadFile = File(...),
    b_ref_video: UploadFile | None = File(None),
    carrier_video: UploadFile | None = File(None),
    greenscreen_video: UploadFile | None = File(None),
    background_image: UploadFile | None = File(None),
    book_image: UploadFile | None = File(None),
    transcript_file: UploadFile | None = File(None),
    title_left_main_image: UploadFile | None = File(None),
    title_left_sub_image: UploadFile | None = File(None),
    title_right_image: UploadFile | None = File(None),
    library_version: str = Form(""),
    mode: str = Form("prod"),
    carrier_source: str = Form("auto"),
    carrier_page_url: str = Form(""),
    clean_overlays: str = Form(""),
    no_book: str = Form("0"),
    title_left_main: str = Form(""),
    title_left_sub: str = Form(""),
    title_right: str = Form(""),
    title_right_start_sec: str = Form("0"),
    title_right_end_sec: str = Form(""),
    title_right_interval_sec: str = Form("0"),
    title_right_show_sec: str = Form("3"),
    transcript_burn: str = Form("0"),
    transcript_help_timing: str = Form("0"),
    transcript_archive: str = Form("0"),
    transplant_b_overlays: str = Form("0"),
    bookend_intro: UploadFile | None = File(None),
    bookend_opening: UploadFile | None = File(None),
    bookend_closing: UploadFile | None = File(None),
    bookend_outro: UploadFile | None = File(None),
    bookend_xfade_sec: str = Form(""),
    extreme_mouth_paste: str = Form("1"),
    audio_offset_ms: str = Form("0"),
) -> dict[str, Any]:
    jid = f"infer_{uuid.uuid4().hex[:10]}"
    j_up = UPLOADS_DIR / jid
    j_up.mkdir(parents=True, exist_ok=True)

    b_path = j_up / (b_audio.filename or "B_audio.wav")
    with b_path.open("wb") as f:
        shutil.copyfileobj(b_audio.file, f)

    b_ref_path = _save_upload(b_ref_video, j_up, "ref")
    carrier_path = _save_upload(carrier_video, j_up, "carrier")
    greenscreen_path = _save_upload(greenscreen_video, j_up, "gs")
    bg_path = _save_upload(background_image, j_up, "bg")
    book_path = _save_upload(book_image, j_up, "book")
    transcript_path = _save_upload(transcript_file, j_up, "tr")
    t_main_img = _save_upload(title_left_main_image, j_up, "tmain")
    t_sub_img = _save_upload(title_left_sub_image, j_up, "tsub")
    t_right_img = _save_upload(title_right_image, j_up, "tright")
    be_intro = _save_upload(bookend_intro, j_up, "be_intro")
    be_opening = _save_upload(bookend_opening, j_up, "be_opening")
    be_closing = _save_upload(bookend_closing, j_up, "be_closing")
    be_outro = _save_upload(bookend_outro, j_up, "be_outro")
    try:
        be_xfade = float(bookend_xfade_sec) if (bookend_xfade_sec or "").strip() else None
    except ValueError:
        be_xfade = None
    ext_flag = (extreme_mouth_paste or "1").strip().lower() not in ("0", "false", "no", "off")
    try:
        off_ms = max(-600.0, min(600.0, float(audio_offset_ms or "0")))
    except ValueError:
        off_ms = 0.0

    mode_key = "trial" if mode.strip().lower().startswith("trial") else "prod"
    src_key = (carrier_source or "auto").strip().lower()
    clean_flag: bool | None
    _co = (clean_overlays or "").strip().lower()
    if _co in ("1", "true", "yes", "on"):
        clean_flag = True
    elif _co in ("0", "false", "no", "off"):
        clean_flag = False
    else:
        clean_flag = None

    try:
        right_start = float(title_right_start_sec or "0")
    except ValueError:
        right_start = 0.0
    right_end: float | None
    try:
        right_end = float(title_right_end_sec) if (title_right_end_sec or "").strip() else None
    except ValueError:
        right_end = None
    try:
        right_interval = float(title_right_interval_sec or "0")
    except ValueError:
        right_interval = 0.0
    try:
        right_show = float(title_right_show_sec or "3")
    except ValueError:
        right_show = 3.0
    # 載體來源決定是否去字：
    # - library／library_clean：用已烘焙乾淨母片 → 不去字
    # - library_raw／catalog：原片／目錄集 → 強制去字
    # - greenscreen：本來就乾淨 → 不去字
    if src_key in ("catalog", "library_raw", "library_reclean"):
        clean_flag = True
    elif src_key in ("library", "library_clean", "greenscreen", "chroma"):
        clean_flag = False

    _job_update(
        jid,
        type="infer",
        status="RUNNING",
        teacher_id=teacher_id,
        mode=mode_key,
        carrier_source=src_key,
        clean_overlays=clean_flag,
        logs=[],
    )

    def _worker() -> None:
        try:
            res = run_lipsync_job(
                teacher_id=teacher_id,
                b_input_path=b_path,
                job_id=jid,
                log_cb=lambda m: _job_log(jid, m),
                b_ref_video_path=b_ref_path,
                carrier_mp4=carrier_path,
                library_version=library_version.strip() or None,
                mode=mode_key,
                carrier_source=src_key,
                carrier_page_url=carrier_page_url.strip() or None,
                clean_overlays=clean_flag,
                greenscreen_mp4=greenscreen_path,
                background_image=bg_path,
                book_image_path=book_path,
                no_book=_flag01(no_book),
                title_left_main=title_left_main,
                title_left_sub=title_left_sub,
                title_right=title_right,
                title_right_start_sec=right_start,
                title_right_end_sec=right_end,
                title_right_interval_sec=right_interval,
                title_right_show_sec=right_show,
                title_left_main_image=t_main_img,
                title_left_sub_image=t_sub_img,
                title_right_image=t_right_img,
                transcript_path=transcript_path,
                transcript_burn=_flag01(transcript_burn),
                transcript_help_timing=_flag01(transcript_help_timing),
                transcript_archive=_flag01(transcript_archive),
                transplant_b_overlays=_flag01(transplant_b_overlays),
                bookend_intro=be_intro,
                bookend_opening=be_opening,
                bookend_closing=be_closing,
                bookend_outro=be_outro,
                bookend_xfade_sec=be_xfade,
                extreme_mouth_paste=ext_flag,
                audio_offset_ms=off_ms,
            )
            _job_update(jid, status="DONE", result=res)
        except Exception as e:
            _job_log(jid, f"失敗：{e}")
            _job_update(jid, status="ERROR", error=str(e), traceback=traceback.format_exc())

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": jid, "status": "RUNNING", "mode": mode_key}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        j = JOBS.get(job_id)
    if not j:
        raise HTTPException(404, "找不到任務")
    return j


@app.get("/api/jobs/{job_id}/video")
def api_job_video(job_id: str) -> FileResponse:
    jdir = JOBS_DIR / job_id
    for name in (
        "C_1080p25_bookended.mp4",
        "C_1080p25_b_overlays.mp4",
        "C_1080p25_sub.mp4",
        "C_1080p25_titled.mp4",
        "C_1080p25.mp4",
    ):
        p = jdir / name
        if p.exists():
            return FileResponse(str(p), media_type="video/mp4", filename=f"{job_id}_{name}")
    raise HTTPException(404, "成片尚未產生")


@app.get("/api/jobs/{job_id}/video_raw")
def api_job_video_raw(job_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "C_1080p25.mp4"
    if not p.exists():
        raise HTTPException(404, "純對嘴裸片尚未產生")
    return FileResponse(str(p), media_type="video/mp4", filename=f"{job_id}_C_1080p25.mp4")


@app.get("/api/jobs/{job_id}/report")
def api_job_report(job_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "report.txt"
    if not p.exists():
        raise HTTPException(404, "文字報告尚未產生")
    return FileResponse(str(p), media_type="text/plain; charset=utf-8", filename=f"{job_id}_report.txt")


@app.get("/api/jobs/{job_id}/qc.md")
def api_job_qc_md(job_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "qc_scorecard.md"
    if not p.exists():
        raise HTTPException(404, "品管計分卡尚未產生")
    return FileResponse(str(p), media_type="text/markdown; charset=utf-8", filename=f"{job_id}_qc_scorecard.md")


@app.get("/api/jobs/{job_id}/metrics.json")
def api_job_metrics(job_id: str) -> FileResponse:
    p = JOBS_DIR / job_id / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "指標 JSON 尚未產生")
    return FileResponse(str(p), media_type="application/json", filename=f"{job_id}_metrics.json")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
