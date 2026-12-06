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
from a_quality import (
    assess_visual_quality,
    classify_episode_age,
    enrich_episode_meta,
)
from enlighten_crawler import get_teacher_episodes, rank_episodes_newest_first, series_sort_key
from library_versions import (
    create_version_dir,
    migrate_legacy_to_version_if_needed,
    register_version,
    resolve_version,
    set_active_version,
)
from carrier_clean import maybe_clean_carrier
from delivery_store import archive_outputs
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
    ALLOW_OLD_A,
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
    force_rebuild: bool = False,
    allow_old: bool | None = None,
    set_active: bool = True,
) -> dict[str, Any]:
    """
    建立／追加老師參數庫版本（訓練用 A）：
    - 網頁自動選最近集，或上傳本地訓練 A；兩者並存
    - 新舊判定：YouTube 上架日優先，否則系列；畫面清晰／飽和度為品質閘門
    - 僅有舊片時預設拒絕（allow_old / FT_ALLOW_OLD 可仍訓練）
    - 已 READY 預設接續訓練；force_rebuild=True 時新建版本、不覆蓋舊庫
    """
    tid = _slugify(name)
    tdir = TEACHERS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)
    allow_old_flag = ALLOW_OLD_A if allow_old is None else bool(allow_old)

    prof_path = tdir / "profile.json"
    existing: dict[str, Any] | None = None
    if prof_path.exists():
        try:
            existing = json.loads(prof_path.read_text(encoding="utf-8"))
            existing = migrate_legacy_to_version_if_needed(tdir, existing)
            save_teacher(tid, existing)
        except Exception as e:
            log_cb(f"讀取既有 profile 失敗，改走新建：{e}")
            existing = None

    # 斷線續跑（非強制重建）
    if (
        auto_train
        and not force_rebuild
        and uploaded_a_path is None
        and existing
        and existing.get("a_train_path")
        and existing.get("a_carrier_path")
    ):
        try:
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
                # 同步 active 版本狀態
                for v in existing.get("versions") or []:
                    if v.get("id") == existing.get("active_version"):
                        v["status"] = "READY"
                save_teacher(tid, existing)
                log_cb(f"老師「{name}」訓練接續完成！")
                return existing
        except Exception as e:
            log_cb(f"接續既有老師資料失敗（改走完整建庫流程）：{e}")

    if force_rebuild:
        log_cb(f"強制重建：將為「{name}」新增參數庫版本（舊版保留、不覆蓋）。")

    # 版本工作目錄（避免覆寫舊 A_train/ckpt）
    tag = "upload" if uploaded_a_path else "web"
    version_id, vdir = create_version_dir(tdir, tag=tag)

    urls = [u.strip() for u in (page_urls or []) if u and u.strip()]
    if page_url and page_url.strip() and page_url.strip() not in urls:
        urls.insert(0, page_url.strip())

    catalog_eps: list[dict[str, Any]] = []
    url_to_ep: dict[str, dict[str, Any]] = {}
    if uploaded_a_path is None and auto_fallback_enlighten:
        catalog_eps = get_teacher_episodes(name, auto_crawl=True, log_cb=log_cb)
        if catalog_eps:
            ranked = rank_episodes_newest_first(catalog_eps, min_series=A_MIN_SERIES)
            # 對前幾個候選補日期（避免全庫都打 YouTube）
            enriched: list[dict[str, Any]] = []
            for i, ep in enumerate(ranked[: max(12, max_candidate_attempts)]):
                if i < 8:
                    log_cb(f"補齊候選新舊資訊（日期優先）：{ep.get('url')}")
                    ep = enrich_episode_meta(ep)
                enriched.append(ep)
            enriched_rest = ranked[len(enriched) :]
            ranked = rank_episodes_newest_first(enriched + enriched_rest, min_series=None)
            added = 0
            for ep in ranked:
                u = ep["url"]
                url_to_ep[u] = ep
                if u not in urls:
                    urls.append(u)
                    added += 1
            only_below = all(
                series_sort_key(ep.get("series", "")) < series_sort_key(A_MIN_SERIES)
                for ep in catalog_eps
            )
            log_cb(
                f"Enlighten「{name}」共 {len(catalog_eps)} 集；候選 {added}（日期優先否則系列；門檻 {A_MIN_SERIES}"
                f"{'；注意：目錄幾乎都低於門檻' if only_below else ''}）。"
            )

    prep = None
    gate = None
    source_meta: dict[str, Any] = {}
    quality_meta: dict[str, Any] | None = None
    age_meta: dict[str, Any] | None = None
    chosen_ep: dict[str, Any] | None = None
    old_rejects = 0

    def _handle_visual_gate(raw_mp4: Path, ep: dict[str, Any] | None, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal old_rejects
        q = assess_visual_quality(raw_mp4)
        age = classify_episode_age(ep, visual=q, min_series=A_MIN_SERIES)
        log_cb(f"A 新舊／畫質：{age['summary']} → {'舊片警示' if age['is_old'] else '可接受'}")
        if age["is_old"]:
            old_rejects += 1
            if not allow_old_flag:
                raise ValueError(
                    f"{label} 判定為舊片／畫質不足（{age['summary']}）。"
                    "請換更新或更清晰的訓練 A，或加 --allow-old／FT_ALLOW_OLD=1 仍要訓練。"
                )
            log_cb("已啟用 allow-old：舊片仍繼續訓練（請確認你知情）。")
        return q, age

    if urls:
        last_err = None
        try_urls = list(urls[:max_candidate_attempts])
        for idx, u in enumerate(try_urls, 1):
            try:
                ep = url_to_ep.get(u) or {"url": u}
                log_cb(f"步驟 1/4（候選 {idx}/{len(try_urls)}）：下載訓練用 A：{u}")
                raw_mp4 = vdir / "source_raw.mp4"
                dl_info = download_video_1080p(u, raw_mp4)
                _assert_a_source_quality(dl_info, page_url=u)
                quality_meta, age_meta = _handle_visual_gate(raw_mp4, ep, label=u)
                log_cb(
                    "步驟 2/4：切出訓練 A_train 與驗證用連續段 A_carrier"
                    "（量產推論請另傳正面半身載體，不必綁這條）..."
                )
                prep = build_a_train_and_carrier(raw_mp4, vdir, target_train_sec=target_train_sec)
                a_train_mp4 = Path(prep["A_train"]["path"])
                a_carrier_mp4 = Path(prep["A_carrier"]["path"])
                log_cb("步驟 3/4：同步閘門（音畫時間軸；訓練相似度關鍵）...")
                gate, _ = check_sync_gate_with_auto_resync(a_train_mp4, companion_mp4s=[a_carrier_mp4])
                if gate["passed"]:
                    source_meta = {"type": "url", "page_url": u, **dl_info, **{k: ep.get(k) for k in ("series", "episode", "title", "upload_date", "youtube_id") if ep.get(k)}}
                    chosen_ep = ep
                    if gate.get("auto_resync_applied"):
                        log_cb(
                            f"同步通過（自動校正 {gate.get('pre_resync_lag_frames')}→{gate['best_lag_frames']} 格，"
                            f"相關={gate['best_corr']}）"
                        )
                    else:
                        log_cb(f"同步通過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格）")
                    break
                last_err = f"候選 {u} 同步未過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格）"
                log_cb(f"{last_err}，換集...")
                prep, gate = None, None
            except Exception as e:
                last_err = f"候選 {u} 失敗：{e}"
                log_cb(f"{last_err}")
                prep, gate = None, None
                # 舊片拒絕時繼續試下一集；若全部舊片會在結束時彙總
                continue
        if prep is None or gate is None:
            hint = ""
            if old_rejects and not allow_old_flag:
                hint = "（多個候選因舊片／畫質被拒；若仍要訓加 --allow-old）"
            raise ValueError(
                f"已嘗試 {len(try_urls)} 集皆未建成訓練 A。最後錯誤：{last_err}{hint}"
            )
    elif uploaded_a_path and uploaded_a_path.exists():
        log_cb("步驟 1/4：使用上傳的訓練用 A...")
        info = ffprobe_info(uploaded_a_path)
        if info["duration"] < A_TRAIN_MIN_SEC:
            raise ValueError(
                f"上傳的 A 長度 {info['duration']:.1f}s < 最低 {A_TRAIN_MIN_SEC:.0f}s。"
            )
        _assert_a_source_quality(info, page_url=uploaded_a_path.name)
        raw_mp4 = vdir / "source_raw.mp4"
        shutil.copy2(uploaded_a_path, raw_mp4)
        quality_meta, age_meta = _handle_visual_gate(raw_mp4, {"url": uploaded_a_path.name}, label=uploaded_a_path.name)
        source_meta = {"type": "upload", "filename": uploaded_a_path.name, **info}
        log_cb("步驟 2/4：切出 A_train 與驗證用 A_carrier...")
        prep = build_a_train_and_carrier(raw_mp4, vdir, target_train_sec=target_train_sec)
        a_train_mp4 = Path(prep["A_train"]["path"])
        a_carrier_mp4 = Path(prep["A_carrier"]["path"])
        log_cb("步驟 3/4：同步閘門...")
        gate, _ = check_sync_gate_with_auto_resync(a_train_mp4, companion_mp4s=[a_carrier_mp4])
        if not gate["passed"]:
            raise ValueError(
                f"同步閘門未通過（相關={gate['best_corr']}，延遲={gate['best_lag_frames']}格）。"
            )
    else:
        raise ValueError("請提供網頁鏈接或上傳訓練用 A 影片。")

    a_train_mp4 = Path(prep["A_train"]["path"])
    a_carrier_mp4 = Path(prep["A_carrier"]["path"])
    ckpt_path = vdir / "ckpt" / "last.pth"

    version_rec: dict[str, Any] = {
        "id": version_id,
        "kind": "train",
        "status": "PREPARED",
        "a_train_path": str(a_train_mp4),
        "a_carrier_path": str(a_carrier_mp4),
        "local_ckpt_path": str(ckpt_path),
        "source": source_meta,
        "prep": {
            "speaker_segments": prep.get("speaker_segments"),
            "total_speaker_sec": prep.get("total_speaker_sec"),
            "A_train_segments": prep.get("A_train_segments"),
            "A_carrier_segment": prep.get("A_carrier_segment"),
        },
        "sync_gate": gate,
        "quality": quality_meta,
        "age": age_meta,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "訓練參數庫版本；量產推論請另選／上傳正面半身載體。提煉版(kind=refined)可日後由多版合成。",
    }
    (vdir / "meta.json").write_text(json.dumps(version_rec, ensure_ascii=False, indent=2), encoding="utf-8")

    profile = existing or {
        "id": tid,
        "name": name.strip(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "versions": [],
    }
    profile["name"] = name.strip()
    profile["catalog_episode_count"] = len(catalog_eps)
    register_version(profile, version_rec, set_active=set_active)
    profile["status"] = "PREPARED"
    save_teacher(tid, profile)

    if auto_train:
        if _use_local_gpu():
            log_cb(f"步驟 4/4：本機 GPU 訓練參數庫版本 {version_id}...")
            train_teacher_local(
                teacher_id=tid,
                a_train_mp4=a_train_mp4,
                local_ckpt_dst=ckpt_path,
                log_cb=log_cb,
            )
        else:
            log_cb(f"步驟 4/4：AutoDL 訓練參數庫版本 {version_id}...")
            train_teacher_on_autodl(
                teacher_id=tid,
                a_train_mp4=a_train_mp4,
                local_ckpt_dst=ckpt_path,
                log_cb=log_cb,
                auto_poweroff=True,
            )
        version_rec["status"] = "READY"
        for v in profile.get("versions") or []:
            if v.get("id") == version_id:
                v["status"] = "READY"
        if set_active:
            profile["status"] = "READY"
            profile["local_ckpt_path"] = str(ckpt_path)
        else:
            # 非 active 時老師整體狀態仍以既有 active 為準
            profile["status"] = existing.get("status", "READY") if existing else "READY"
        (vdir / "meta.json").write_text(json.dumps(version_rec, ensure_ascii=False, indent=2), encoding="utf-8")
        save_teacher(tid, profile)
        log_cb(f"老師「{name}」參數庫版本 {version_id} 訓練完成（active={profile.get('active_version')}）。")
    return profile


def _prepare_infer_carrier(
    *,
    src: Path,
    jdir: Path,
    log_cb: Callable[[str], None],
    label: str,
    clean_overlays: bool | None = None,
) -> Path:
    """長片取最長講者連續段，正規化成 1080p25 無聲載體核心。

    clean_overlays=True／環境變數 FT_CLEAN_CATALOG_A=1 時，會抹除標題／字幕後再當推論載體。
    """
    try:
        runs = detect_speaker_segments(Path(src))
    except Exception:
        runs = []
    prepared = jdir / "infer_carrier_source.mp4"
    if runs:
        longest = max(runs, key=lambda r: r[1] - r[0])
        c0 = float(longest[0] + 1)
        cdur = min(float(longest[1] - longest[0] - 2), 120.0)
        normalize_video_1080p25(
            Path(src), prepared, keep_audio=False, start_sec=c0, duration_sec=max(cdur, 30.0)
        )
    else:
        normalize_video_1080p25(Path(src), prepared, keep_audio=False)
    prepared = maybe_clean_carrier(
        prepared, jdir, log_cb, clean_overlays=clean_overlays, label=label
    )
    log_cb(f"載體已備妥（{label}）：{prepared.name}")
    return prepared


def _make_side_by_side(left: Path, right: Path, out_mp4: Path, log_cb: Callable[[str], None], note: str) -> Path | None:
    if not (left.exists() and right.exists()):
        return None
    log_cb(note)
    run_cmd(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(left),
            "-i", str(right),
            "-filter_complex",
            # 1280x720 半邊：對照用，避免舊 960x540 過度下採樣造成「糊」誤判
            "[0:v]scale=1280:720:flags=lanczos,setsar=1[v0];[1:v]scale=1280:720:flags=lanczos,setsar=1[v1];[v0][v1]hstack=inputs=2[v]",
            "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(OUTPUT_AUDIO_SR), "-ac", "1", "-b:a", "128k", "-shortest",
            str(out_mp4),
        ],
        timeout=600,
    )
    return out_mp4 if out_mp4.exists() else None


def run_lipsync_job(
    teacher_id: str,
    b_input_path: Path,
    job_id: str,
    log_cb: Callable[[str], None],
    b_ref_video_path: Path | None = None,
    carrier_mp4: Path | None = None,
    library_version: str | None = None,
    mode: str = "prod",
    carrier_source: str = "auto",
    carrier_page_url: str | None = None,
    clean_overlays: bool | None = None,
) -> dict[str, Any]:
    """
    對嘴推論（試產／量產）：
    - mode=trial：量產前驗證；載體可用參數庫 A_carrier、目錄集數 A、或自備片
    - mode=prod：正式量產；建議自備正面半身載體 + 外部音訊 B
    - 成片與 C/B（或 C/A）對照片會歸檔到可設定的輸出倉庫（非寫死槽位）
    """
    teacher = load_teacher(teacher_id)
    teacher = migrate_legacy_to_version_if_needed(TEACHERS_DIR / teacher_id, teacher)
    save_teacher(teacher_id, teacher)
    ver = resolve_version(teacher, library_version)
    if (ver.get("status") or teacher.get("status")) != "READY":
        if ver.get("status") and ver.get("status") != "READY":
            raise RuntimeError(f"參數庫版本 {ver.get('id')} 尚未 READY（{ver.get('status')}）。")
        if teacher.get("status") != "READY":
            raise RuntimeError(f"老師 {teacher['name']} 尚未完成訓練（狀態：{teacher.get('status')}）。")

    mode_key = "trial" if str(mode).lower().startswith("trial") else "prod"
    src_key = (carrier_source or "auto").strip().lower()
    jdir = JOBS_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)

    log_cb(f"步驟 1/5：抽取 B 音訊（16kHz 單聲道）…［模式={'試產驗證' if mode_key=='trial' else '正式量產'}］")
    b_wav = jdir / "B_drive_16k.wav"
    b_dur = extract_wav_16k(b_input_path, b_wav)
    if b_dur < 1.0:
        raise ValueError("B 音訊長度異常（不足 1 秒）。")

    carrier_label = ""
    carrier_src: Path
    if src_key in ("upload", "provided") or (src_key == "auto" and carrier_mp4 and Path(carrier_mp4).exists()):
        if not carrier_mp4 or not Path(carrier_mp4).exists():
            raise ValueError("已選「自己提供載體」，但未上傳影片。")
        carrier_label = "自備正面半身載體"
        log_cb(f"步驟 2/5：{carrier_label}")
        carrier_src = _prepare_infer_carrier(
            src=Path(carrier_mp4),
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=clean_overlays,
        )
    elif src_key == "catalog" or (src_key == "auto" and carrier_page_url):
        url = (carrier_page_url or "").strip()
        if not url:
            # 自動抓這位老師較新一集當試產載體
            eps = rank_episodes_newest_first(
                get_teacher_episodes(teacher["name"], auto_crawl=True, log_cb=log_cb),
                min_series=A_MIN_SERIES,
            )
            if not eps:
                raise ValueError(f"老師「{teacher['name']}」目錄沒有可用集數當載體。")
            url = eps[0]["url"]
            log_cb(f"步驟 2/5：未指定集數，自動用較新集當試產載體：{url}")
        else:
            log_cb(f"步驟 2/5：用目錄集數當試產載體：{url}")
        raw = jdir / "carrier_catalog_raw.mp4"
        download_video_1080p(url, raw)
        carrier_label = f"目錄集數載體（{url}）"
        # 集數載體預設去字卡；FT_CLEAN_CATALOG_A=0 或 clean_overlays=False 可關
        if clean_overlays is None:
            import os as _os

            _env = _os.environ.get("FT_CLEAN_CATALOG_A", "1").strip().lower()
            catalog_clean = _env not in ("0", "false", "no", "off")
        else:
            catalog_clean = bool(clean_overlays)
        carrier_src = _prepare_infer_carrier(
            src=raw,
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=catalog_clean,
        )
    else:
        # library / auto fallback
        carrier_label = f"參數庫驗證載體 A_carrier（版本 {ver.get('id')}）"
        log_cb(f"步驟 2/5：{carrier_label}")
        carrier_src = Path(ver.get("a_carrier_path") or teacher["a_carrier_path"])
        if not carrier_src.exists():
            raise FileNotFoundError(f"找不到參數庫驗證載體：{carrier_src}")

    if mode_key == "prod" and src_key in ("library", "catalog"):
        log_cb("提醒：正式量產仍建議改用自備正面半身載體；本次依你的選擇繼續。")

    carrier_ext = jdir / "A_carrier_extended_1080p25.mp4"
    ext_info = build_pingpong_carrier(carrier_src, target_sec=b_dur, out_mp4=carrier_ext)

    out_c = jdir / "C_1080p25.mp4"
    local_ckpt = Path(ver.get("local_ckpt_path") or teacher.get("local_ckpt_path") or "")
    if _use_local_gpu():
        log_cb("步驟 3/5：本機 GPU FeatherTalk 推論（1080p 25格）...")
        if not local_ckpt.exists():
            raise FileNotFoundError(f"找不到參數庫權重：{local_ckpt}")
        infer_local(
            carrier_ext_mp4=carrier_ext,
            b_wav=b_wav,
            local_ckpt=local_ckpt,
            local_out_c_mp4=out_c,
            log_cb=log_cb,
            teacher_id=teacher_id,
        )
    else:
        log_cb("步驟 3/5：AutoDL FeatherTalk 推論...")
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

    log_cb("步驟 4/5：品管計分、合成對照片...")
    report_txt = jdir / "report.txt"
    report_md = jdir / "qc_scorecard.md"
    metrics_json = jdir / "metrics.json"
    b_ref_norm = None
    if b_ref_video_path and Path(b_ref_video_path).exists():
        b_ref_norm = jdir / "B_ref_1080p25.mp4"
        normalize_video_1080p25(Path(b_ref_video_path), b_ref_norm, keep_audio=False, start_sec=0.0, duration_sec=b_dur)

    metrics = evaluate_output_and_write_report(
        c_mp4=out_c,
        b_wav=b_wav,
        report_txt=report_txt,
        metrics_json=metrics_json,
        teacher_name=teacher["name"],
        used_pingpong=ext_info["used_pingpong"],
        b_ref_mp4=b_ref_norm,
        report_md=report_md,
    )
    log_cb(
        f"品管評分 {metrics.get('qc_score')}/{metrics.get('qc_score_max')} "
        f"（等級 {metrics.get('qc_grade')}）｜判定：{metrics.get('verdict')}"
    )

    side_b = None
    side_a = None
    if b_ref_norm and b_ref_norm.exists():
        side_b = _make_side_by_side(
            out_c, b_ref_norm, jdir / "C_vs_B_side.mp4", log_cb,
            "合成左右並排 C_vs_B（左=成片C，右=對照B畫面）...",
        )
    # 試產時再做 C vs 載體 A，方便看嘴型貼得準不準
    if mode_key == "trial" and carrier_ext.exists():
        side_a = _make_side_by_side(
            out_c, carrier_ext, jdir / "C_vs_A_side.mp4", log_cb,
            "合成左右並排 C_vs_A（左=成片C，右=載體A）...",
        )

    log_cb("步驟 5/5：歸檔到輸出倉庫（C 與對照片）...")
    archived = archive_outputs(
        mode=mode_key,
        teacher_name=teacher["name"],
        job_id=job_id,
        files={
            "C": out_c,
            "C_vs_B": side_b,
            "C_vs_A": side_a,
            "report_txt": report_txt,
            "report_md": report_md,
            "metrics": metrics_json,
        },
        meta={
            "library_version": ver.get("id"),
            "carrier_source": src_key,
            "carrier_label": carrier_label,
            "carrier_page_url": carrier_page_url,
            "mode": mode_key,
            "qc_score": metrics.get("qc_score"),
            "qc_grade": metrics.get("qc_grade"),
            "verdict": metrics.get("verdict"),
        },
    )
    log_cb(f"已歸檔：{archived.get('folder')}")
    log_cb("全部完成！")
    return {
        "job_id": job_id,
        "teacher": teacher["name"],
        "mode": mode_key,
        "library_version": ver.get("id"),
        "carrier_mode": src_key if src_key != "auto" else ("upload" if carrier_mp4 else ("catalog" if carrier_page_url else "library")),
        "carrier_label": carrier_label,
        "output_video": str(out_c),
        "side_video": str(side_b) if side_b else None,
        "side_video_a": str(side_a) if side_a else None,
        "report_txt": str(report_txt),
        "metrics_json": str(metrics_json),
        "metrics": metrics,
        "report_text": report_txt.read_text(encoding="utf-8"),
        "delivery": archived,
    }


def run_full_auto(
    name: str,
    log_cb: Callable[[str], None],
    target_train_sec: float = A_TRAIN_RECOMMENDED_SEC,
    b_max_sec: float = 60.0,
    b_max_candidates: int = 8,
    force_rebuild: bool = False,
    allow_old: bool | None = None,
    carrier_mp4: Path | None = None,
    library_version: str | None = None,
) -> dict[str, Any]:
    """
    全自動一條龍（驗證向）：
    1) 訓練用 A → 新參數庫版本（可 force_rebuild；舊版並存）
    2) 驗證用 B（正式量產請改外部音訊）
    3) 推論：可另傳量產載體 carrier_mp4；否則用該版本驗證 A_carrier
    """
    prof = create_teacher_from_source(
        name=name,
        log_cb=log_cb,
        target_train_sec=target_train_sec,
        auto_train=True,
        auto_fallback_enlighten=True,
        force_rebuild=force_rebuild,
        allow_old=allow_old,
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
        carrier_mp4=carrier_mp4,
        library_version=library_version or prof.get("active_version"),
        mode="trial",
        carrier_source="upload" if carrier_mp4 else "library",
    )

    log_cb(
        f"一條龍完成：老師={name}，A={a_url}，B(驗證)={b_url_used}，"
        f"成片={result['output_video']}，並排={result.get('side_video')}，"
        f"倉庫={((result.get('delivery') or {}).get('folder'))}"
    )
    return {"teacher": prof, "a_url": a_url, "b_url": b_url_used, "job": result}

