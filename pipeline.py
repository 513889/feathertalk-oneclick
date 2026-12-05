# -*- coding: utf-8 -*-
"""FeatherTalk 一鍵量產管線：老師數據庫管理 + 網頁鏈接自動建庫 + 一鍵對嘴推論。"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from autodl_runner import infer_on_autodl, train_teacher_on_autodl
from enlighten_crawler import get_teacher_episodes, rank_episodes_newest_first
from local_gpu_runner import DEFAULT_FT_DIR, infer_local, train_teacher_local
from media_utils import (
    build_a_train_and_carrier,
    build_pingpong_carrier,
    check_sync_gate,
    check_sync_gate_with_auto_resync,
    detect_speaker_segments,
    download_video_1080p,
    evaluate_output_and_write_report,
    extract_wav_16k,
    ffprobe_info,
    normalize_video_1080p25,
    run_cmd,
)
from rules import (
    A_MIN_HEIGHT,
    A_MIN_SERIES,
    A_MIN_WIDTH,
    A_REQUIRE_AUDIO,
    A_TRAIN_MIN_SEC,
    A_TRAIN_RECOMMENDED_SEC,
    OUTPUT_AUDIO_SR,
)

APP_ROOT = Path(__file__).resolve().parent
TEACHERS_DIR = APP_ROOT / "teachers"
JOBS_DIR = APP_ROOT / "jobs"
TEACHERS_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)


def _assert_a_source_quality(dl_info: dict[str, Any], page_url: str = "") -> None:
    """A 入庫前畫面／音訊硬門檻（母片會重複用於之後所有推論）。"""
    width = int(dl_info.get("width") or 0)
    height = int(dl_info.get("height") or 0)
    has_audio = bool(dl_info.get("has_audio"))
    label = page_url or "A 來源"
    if width < A_MIN_WIDTH or height < A_MIN_HEIGHT:
        raise ValueError(
            f"{label} 解析度 {width}x{height} 低於 A 入庫標準 {A_MIN_WIDTH}x{A_MIN_HEIGHT}。"
        )
    if A_REQUIRE_AUDIO and not has_audio:
        raise ValueError(f"{label} 無音訊軌，無法保證音畫同步訓練，拒絕入庫。")


def _use_local_gpu() -> bool:
    """後端預設為本機 GPU。只有明確設定 FT_BACKEND=autodl 才會走 AutoDL。"""
    mode = os.environ.get("FT_BACKEND", "local").lower()
    if mode == "autodl":
        return False
    if not (DEFAULT_FT_DIR / "feather_hubert.pth").exists():
        raise RuntimeError(
            f"找不到本機 FeatherTalk（{DEFAULT_FT_DIR}）。請先執行部署，或設定環境變數 FEATHERTALK_DIR 指向 FeatherTalk 目錄；"
            "若要改用 AutoDL，請設定 FT_BACKEND=autodl 與 AUTODL_RELAY_DIR。"
        )
    return True


def _slugify(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", name.strip())
    return s.strip("_") or f"teacher_{int(time.time())}"


def seed_initial_teachers() -> None:
    """將已通過人眼驗證的 v4 三位老師（正國、正偉、正村）預先建入老師數據庫。"""
    v4_base = Path(r"C:\Users\ye\autodl-relay\out\three_prod_20261130")
    seeds = [
        ("gao", "正國老師", v4_base / "prep_v4" / "gao", "/root/autodl-tmp/three_prod/feathertalk_v4_work/gao/ckpt/last.pth"),
        ("wei", "正偉老師", v4_base / "prep_v4" / "wei", "/root/autodl-tmp/three_prod/feathertalk_v4_work/wei/ckpt/last.pth"),
        ("cun", "正村老師", v4_base / "prep_v4" / "cun", "/root/autodl-tmp/three_prod/feathertalk_v4_work/cun/ckpt/last.pth"),
    ]
    for tid, display_name, prep_dir, remote_ckpt in seeds:
        tdir = TEACHERS_DIR / tid
        prof_path = tdir / "profile.json"
        if prof_path.exists():
            continue
        a_train = prep_dir / "A_train.mp4"
        a_carrier = prep_dir / "A_carrier_60s.mp4"
        if not a_train.exists() or not a_carrier.exists():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a_train, tdir / "A_train.mp4")
        shutil.copy2(a_carrier, tdir / "A_carrier.mp4")
        profile = {
            "id": tid,
            "name": display_name,
            "status": "READY",
            "source_type": "v4_validated",
            "a_train_path": str(tdir / "A_train.mp4"),
            "a_carrier_path": str(tdir / "A_carrier.mp4"),
            "local_ckpt_path": str(tdir / "ckpt" / "last.pth"),
            "remote_ckpt_path": remote_ckpt,
            "sync_gate": {"passed": True, "note": "v4 人眼與 AI 雙通過"},
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        prof_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")


def list_teachers() -> list[dict[str, Any]]:
    seed_initial_teachers()
    items = []
    for p in sorted(TEACHERS_DIR.glob("*/profile.json")):
        try:
            items.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return items


def load_teacher(tid: str) -> dict[str, Any]:
    prof = TEACHERS_DIR / tid / "profile.json"
    if not prof.exists():
        raise FileNotFoundError(f"找不到老師數據庫：{tid}")
    return json.loads(prof.read_text(encoding="utf-8"))


def save_teacher(tid: str, data: dict[str, Any]) -> None:
    tdir = TEACHERS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "profile.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def create_teacher_from_source(
    name: str,
    log_cb: Callable[[str], None],
    page_url: str | None = None,
    page_urls: list[str] | None = None,
    uploaded_a_path: Path | None = None,
    target_train_sec: float = A_TRAIN_RECOMMENDED_SEC,
    auto_train: bool = True,
    auto_fallback_enlighten: bool = True,
    max_candidate_attempts: int = 40,
) -> dict[str, Any]:
    """
    建立新老師數據庫（具全自動換集備援機制）：
    - 支援「直接選取 Enlighten 老師名稱」、「單一或多組網頁鏈接」或「本地上傳 A 影片」
    - 若指定集數同步閘門未過，會自動從 Enlighten 目錄搜尋同一位老師的其他集數接續嘗試，直到成功
    - 自動扣除前後音樂與字卡、切出達標長度 A_train（>= 120s）與單一完整連續段 A_carrier
    - 自動執行同步閘門檢查
    - 自動在本機 GPU（預設）或 AutoDL 背景訓練 FeatherTalk 模型
    """
    tid = _slugify(name)
    tdir = TEACHERS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)

    # 斷線續跑：若老師已切好 A_train/A_carrier，略過重新下載，直接接續／完成訓練
    prof_path = tdir / "profile.json"
    if auto_train and uploaded_a_path is None and prof_path.exists():
        try:
            existing = json.loads(prof_path.read_text(encoding="utf-8"))
            a_train_mp4 = Path(existing.get("a_train_path") or "")
            a_carrier_mp4 = Path(existing.get("a_carrier_path") or "")
            local_ckpt = Path(existing.get("local_ckpt_path") or (tdir / "ckpt" / "last.pth"))
            if a_train_mp4.exists() and a_carrier_mp4.exists():
                log_cb(f"偵測到老師「{name}」已備妥 A_train/A_carrier，略過重新取樣，直接接續訓練...")
                if _use_local_gpu():
                    train_teacher_local(
                        teacher_id=tid,
                        a_train_mp4=a_train_mp4,
                        local_ckpt_dst=local_ckpt,
                        log_cb=log_cb,
                    )
                else:
                    train_teacher_on_autodl(
                        teacher_id=tid,
                        a_train_mp4=a_train_mp4,
                        local_ckpt_dst=local_ckpt,
                        log_cb=log_cb,
                        auto_poweroff=True,
                    )
                existing["status"] = "READY"
                existing["resumed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_teacher(tid, existing)
                log_cb(f"老師「{name}」訓練接續完成！")
                return existing
        except Exception as e:
            log_cb(f"接續既有老師資料失敗（改走完整建庫流程）：{e}")

    urls = [u.strip() for u in (page_urls or []) if u and u.strip()]
    if page_url and page_url.strip() and page_url.strip() not in urls:
        urls.insert(0, page_url.strip())

    catalog_eps: list[dict[str, str]] = []
    if uploaded_a_path is None and auto_fallback_enlighten:
        catalog_eps = get_teacher_episodes(name, auto_crawl=True, log_cb=log_cb)
        if catalog_eps:
            ranked = rank_episodes_newest_first(catalog_eps, min_series=A_MIN_SERIES)
            added = 0
            # 明確指定的 URL 仍置頂；其餘依系列由新到舊，避開太舊世代
            for ep in ranked:
                u = ep["url"]
                if u not in urls:
                    urls.append(u)
                    added += 1
            log_cb(
                f"Enlighten 老師目錄已載入「{name}」共 {len(catalog_eps)} 集"
                f"（過濾系列>={A_MIN_SERIES} 後候選 {added} 集，由新到舊嘗試；失敗自動換集）。"
            )

    prep = None
    gate = None
    source_meta: dict[str, Any] = {}
    if urls:
        last_err = None
        # 不再全庫亂抽：優先新系列；僅在前段小範圍輕微打散，避免永遠卡同一集
        try_urls = list(urls[:max_candidate_attempts])
        head = try_urls[: min(8, len(try_urls))]
        random.shuffle(head)
        try_urls = head + try_urls[len(head) :]
        for idx, u in enumerate(try_urls, 1):
            try:
                log_cb(f"步驟 1/4（候選 {idx}/{len(try_urls)}）：解析網頁鏈接並下載 1080p 來源影片：{u}")
                raw_mp4 = tdir / "source_raw.mp4"
                dl_info = download_video_1080p(u, raw_mp4)
                _assert_a_source_quality(dl_info, page_url=u)
                log_cb(
                    "步驟 2/4：偵測講者人臉段落（自動扣除前後音樂與經文字卡），"
                    "切出 A_train 與單一連續段 A_carrier（1080p 25格；此母片之後每次推論共用）..."
                )
                prep = build_a_train_and_carrier(raw_mp4, tdir, target_train_sec=target_train_sec)
                a_train_mp4 = Path(prep["A_train"]["path"])
                a_carrier_mp4 = Path(prep["A_carrier"]["path"])
                log_cb("步驟 3/4：執行同步閘門檢查（相關達標但延遲偏大時自動校正音畫）...")
                gate, _ = check_sync_gate_with_auto_resync(a_train_mp4, companion_mp4s=[a_carrier_mp4])
                if gate["passed"]:
                    source_meta = {"type": "url", "page_url": u, **dl_info}
                    if gate.get("auto_resync_applied"):
                        log_cb(
                            f"同步閘門通過（自動校正延遲 {gate.get('pre_resync_lag_frames')}→{gate['best_lag_frames']} 格，"
                            f"相關={gate['best_corr']}）！"
                        )
                    else:
                        log_cb(f"同步閘門通過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格）！")
                    break
                extra = ""
                if gate.get("auto_resync_error"):
                    extra = f"；自動校正失敗：{gate['auto_resync_error']}"
                elif gate.get("auto_resync_attempted"):
                    extra = "；已嘗試自動校正但仍未過"
                last_err = f"候選 {u} 同步未過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格{extra}）"
                log_cb(f"{last_err}，自動切換同老師下一集重試...")
                prep, gate = None, None
            except Exception as e:
                last_err = f"候選 {u} 處理失敗：{e}"
                log_cb(f"{last_err}，自動切換同老師下一集重試...")
                prep, gate = None, None
        if prep is None or gate is None:
            raise ValueError(
                f"已連續嘗試 {len(try_urls)} 集候選影片皆未通過同步閘門或長度檢查。最後錯誤：{last_err}"
            )
    elif uploaded_a_path and uploaded_a_path.exists():
        log_cb("步驟 1/4：檢查上傳的 A 影片...")
        info = ffprobe_info(uploaded_a_path)
        if info["duration"] < A_TRAIN_MIN_SEC:
            raise ValueError(
                f"上傳的 A 影片長度為 {info['duration']:.1f} 秒，低於硬性規定最低 {A_TRAIN_MIN_SEC:.0f} 秒。"
            )
        _assert_a_source_quality(info, page_url=uploaded_a_path.name)
        source_meta = {"type": "upload", "filename": uploaded_a_path.name, **info}
        log_cb(
            "步驟 2/4：偵測講者人臉段落（自動扣除前後音樂與經文字卡），"
            "切出 A_train 與單一連續段 A_carrier（1080p 25格；此母片之後每次推論共用）..."
        )
        prep = build_a_train_and_carrier(uploaded_a_path, tdir, target_train_sec=target_train_sec)
        a_train_mp4 = Path(prep["A_train"]["path"])
        a_carrier_mp4 = Path(prep["A_carrier"]["path"])
        log_cb("步驟 3/4：執行同步閘門檢查（相關達標但延遲偏大時自動校正音畫）...")
        gate, _ = check_sync_gate_with_auto_resync(a_train_mp4, companion_mp4s=[a_carrier_mp4])
        if not gate["passed"]:
            raise ValueError(
                f"同步閘門未通過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格，人臉率={gate['face_detect_rate']}）。"
                "請更換音畫同步良好的來源影片，避免訓練出不同步模型。"
            )
    else:
        raise ValueError("請提供網頁鏈接或上傳 A 影片。")

    a_train_mp4 = Path(prep["A_train"]["path"])
    a_carrier_mp4 = Path(prep["A_carrier"]["path"])

    profile: dict[str, Any] = {
        "id": tid,
        "name": name.strip(),
        "status": "PREPARED",
        "source": source_meta,
        "prep": prep,
        "a_train_path": str(a_train_mp4),
        "a_carrier_path": str(a_carrier_mp4),
        "local_ckpt_path": str(tdir / "ckpt" / "last.pth"),
        "remote_ckpt_path": f"/root/autodl-tmp/feathertalk_oneclick/teachers/{tid}/ckpt/last.pth",
        "sync_gate": gate,
        "catalog_episode_count": len(catalog_eps),
        "episode_urls": [ep["url"] for ep in catalog_eps],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_teacher(tid, profile)

    if auto_train:
        if _use_local_gpu():
            log_cb("步驟 4/4：使用本機 NVIDIA GPU（如 5060 Ti 16GB）進行專人訓練...")
            train_teacher_local(
                teacher_id=tid,
                a_train_mp4=a_train_mp4,
                local_ckpt_dst=tdir / "ckpt" / "last.pth",
                log_cb=log_cb,
            )
        else:
            log_cb("步驟 4/4：啟動 AutoDL GPU 進行專人訓練（完成後自動關機）...")
            train_teacher_on_autodl(
                teacher_id=tid,
                a_train_mp4=a_train_mp4,
                local_ckpt_dst=tdir / "ckpt" / "last.pth",
                log_cb=log_cb,
                auto_poweroff=True,
            )
        profile["status"] = "READY"
        save_teacher(tid, profile)
        log_cb(f"老師「{name}」數據庫建置與訓練完成！")
    return profile


def run_lipsync_job(
    teacher_id: str,
    b_input_path: Path,
    job_id: str,
    log_cb: Callable[[str], None],
    b_ref_video_path: Path | None = None,
) -> dict[str, Any]:
    """
    一鍵對嘴推論流程：
    1) 抽取 B 的 16kHz 音訊（不把 B 影片給模型）
    2) 讀取老師數據庫中的「單一完整連續段 A_carrier」，若短於 B 自動往回格（Ping-Pong）延伸至 B 結束
    3) AutoDL 執行 FeatherTalk 推論並輸出 1080p 25格成片 C（自動關機）
    4) 自動量測關鍵參數並產出 report.txt 與 metrics.json
    """
    teacher = load_teacher(teacher_id)
    if teacher.get("status") != "READY":
        raise RuntimeError(f"老師 {teacher['name']} 尚未完成訓練（狀態：{teacher.get('status')}）。")

    jdir = JOBS_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)

    log_cb("步驟 1/4：抽取 B 音訊（16kHz 單聲道）...")
    b_wav = jdir / "B_drive_16k.wav"
    b_dur = extract_wav_16k(b_input_path, b_wav)
    if b_dur < 1.0:
        raise ValueError("B 音訊長度異常（不足 1 秒）。")

    log_cb(f"步驟 2/4：準備推論載體 A_carrier（目標 {b_dur:.1f} 秒，單一完整段 + 不足自動往回格延伸，1080p 25格）...")
    carrier_src = Path(teacher["a_carrier_path"])
    carrier_ext = jdir / "A_carrier_extended_1080p25.mp4"
    ext_info = build_pingpong_carrier(carrier_src, target_sec=b_dur, out_mp4=carrier_ext)

    out_c = jdir / "C_1080p25.mp4"
    local_ckpt = Path(teacher["local_ckpt_path"]) if teacher.get("local_ckpt_path") else None
    if _use_local_gpu():
        log_cb("步驟 3/4：使用本機 NVIDIA GPU 執行 FeatherTalk 推論（1080p 25格）...")
        if not local_ckpt or not local_ckpt.exists():
            raise FileNotFoundError(f"本機找不到老師 {teacher_id} 的權重檔：{local_ckpt}")
        infer_local(
            carrier_ext_mp4=carrier_ext,
            b_wav=b_wav,
            local_ckpt=local_ckpt,
            local_out_c_mp4=out_c,
            log_cb=log_cb,
            teacher_id=teacher_id,
        )
    else:
        log_cb("步驟 3/4：送往 AutoDL 執行 FeatherTalk 推論（完成後自動關機）...")
        infer_on_autodl(
            teacher_id=teacher_id,
            job_id=job_id,
            carrier_ext_mp4=carrier_ext,
            b_wav=b_wav,
            local_ckpt=local_ckpt,
            remote_ckpt_fallback=teacher.get("remote_ckpt_path"),
            local_out_c_mp4=out_c,
            log_cb=log_cb,
            auto_poweroff=True,
        )

    log_cb("步驟 4/4：計算量化指標並產出文字報告...")
    report_txt = jdir / "report.txt"
    metrics_json = jdir / "metrics.json"
    b_ref_norm = None
    if b_ref_video_path and b_ref_video_path.exists():
        b_ref_norm = jdir / "B_ref_1080p25.mp4"
        normalize_video_1080p25(b_ref_video_path, b_ref_norm, keep_audio=False, start_sec=0.0, duration_sec=b_dur)

    metrics = evaluate_output_and_write_report(
        c_mp4=out_c,
        b_wav=b_wav,
        report_txt=report_txt,
        metrics_json=metrics_json,
        teacher_name=teacher["name"],
        used_pingpong=ext_info["used_pingpong"],
        b_ref_mp4=b_ref_norm,
    )
    log_cb("全部完成！")
    return {
        "job_id": job_id,
        "teacher": teacher["name"],
        "output_video": str(out_c),
        "report_txt": str(report_txt),
        "metrics_json": str(metrics_json),
        "metrics": metrics,
        "report_text": report_txt.read_text(encoding="utf-8"),
    }


def run_full_auto(
    name: str,
    log_cb: Callable[[str], None],
    target_train_sec: float = A_TRAIN_RECOMMENDED_SEC,
    b_max_sec: float = 60.0,
    b_max_candidates: int = 8,
) -> dict[str, Any]:
    """
    全自動一條龍（驗證向）：
    1) 嚴選 A 入素材庫（新系列、1080p、有音訊、音畫同步閘門）→ 訓練
       A_carrier 之後每次推論共用，故畫面／音訊／同步標準最高。
    2) 自動取一段 B 僅供驗證管線（正式量產 B 應改接外部全新音訊，不從集數取樣）
    3) 推論成片 C + 並排 + 報告
    """
    prof = create_teacher_from_source(
        name=name,
        log_cb=log_cb,
        target_train_sec=target_train_sec,
        auto_train=True,
        auto_fallback_enlighten=True,
    )
    tid = prof["id"]
    a_url = (prof.get("source") or {}).get("page_url", "")
    a_norm = a_url.rstrip("/")

    # 驗證用 B：優先較新系列；不與 A 同集，避免「把訓練原音再當驅動」造成虛假樂觀
    ranked_b = rank_episodes_newest_first(
        get_teacher_episodes(name, auto_crawl=False), min_series=A_MIN_SERIES
    )
    b_pool = [ep["url"] for ep in ranked_b if ep["url"].rstrip("/") != a_norm]
    if not b_pool:
        raise ValueError(f"老師「{name}」沒有可用的驗證用 B 候選集。")

    # job 目錄名避免中文：Windows OpenCV 無法可靠讀取含非 ASCII 的路徑
    job_tag = hashlib.sha1(tid.encode("utf-8")).hexdigest()[:10]
    job_id = f"auto_{job_tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    jdir = JOBS_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    log_cb(
        f"步驟 5/5：選驗證用 B（非正式量產音訊；同老師較新系列、不與 A 同集；"
        f"候選 {len(b_pool)}，最多試 {b_max_candidates}）..."
    )

    b_clip = None
    b_url_used = None
    last_err = None
    for idx, u in enumerate(b_pool[:b_max_candidates], 1):
        try:
            log_cb(f"B 驗證候選 {idx}/{min(len(b_pool), b_max_candidates)}：下載 {u}")
            raw_b = jdir / "B_source_raw.mp4"
            download_video_1080p(u, raw_b)
            runs = detect_speaker_segments(raw_b)
            b_start = 25.0
            if runs:
                longest = max(runs, key=lambda r: r[1] - r[0])
                b_start = float(longest[0] + 1)
            b_clip = jdir / "B_clip.mp4"
            run_cmd(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-ss", f"{b_start:.2f}",
                    "-i", str(raw_b),
                    "-t", f"{b_max_sec:.2f}",
                    "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=25",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "128k",
                    str(b_clip),
                ],
                timeout=900,
            )
            b_url_used = u
            break
        except Exception as e:
            last_err = f"B 候選 {u} 失敗：{e}"
            log_cb(f"{last_err}，自動換下一集重試...")
            b_clip = None
    if b_clip is None:
        raise ValueError(f"所有驗證用 B 候選皆失敗。最後錯誤：{last_err}")

    log_cb(f"驗證用 B 確定：{b_url_used}（{b_max_sec:.0f} 秒），開始推論...")
    result = run_lipsync_job(
        teacher_id=tid,
        b_input_path=b_clip,
        job_id=job_id,
        log_cb=log_cb,
        b_ref_video_path=b_clip,
    )

    side_mp4 = jdir / "C_vs_B_side.mp4"
    out_c = Path(result["output_video"])
    b_ref = jdir / "B_ref_1080p25.mp4"
    if out_c.exists() and b_ref.exists():
        log_cb("自動合成左右並排對照影片 C_vs_B_side.mp4（左=生成C，右=原片B）...")
        run_cmd(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(out_c),
                "-i", str(b_ref),
                "-filter_complex", "[0:v]scale=960:540[v0];[1:v]scale=960:540[v1];[v0][v1]hstack=inputs=2[v]",
                "-map", "[v]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "128k", "-shortest",
                str(side_mp4),
            ],
            timeout=600,
        )
        result["side_video"] = str(side_mp4)

    log_cb(f"一條龍完成：老師={name}，A={a_url}，B(驗證)={b_url_used}，成片={result['output_video']}，並排={side_mp4}")
    return {"teacher": prof, "a_url": a_url, "b_url": b_url_used, "job": result}

