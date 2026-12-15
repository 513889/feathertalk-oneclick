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

import cv2
import numpy as np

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
    A_INFER_SHARP_MIN,
    OUTPUT_AUDIO_SR,
)

APP_ROOT = Path(__file__).resolve().parent
TEACHERS_DIR = APP_ROOT / "teachers"
JOBS_DIR = APP_ROOT / "jobs"
TEACHERS_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)


def _assert_a_source_quality(
    dl_info: dict[str, Any],
    page_url: str = "",
    *,
    require_audio: bool | None = None,
) -> None:
    """A 來源畫面硬門檻：入庫訓練與推論載體共用。

    只認「檔案標示為 1920x1080」不夠——360p 拉上的假 1080 也會長這樣。
    推論路徑另用銳度閘門擋假高清（見 _assert_infer_carrier_quality）。
    """
    width = int(dl_info.get("width") or 0)
    height = int(dl_info.get("height") or 0)
    has_audio = bool(dl_info.get("has_audio"))
    label = page_url or "A 來源"
    if width < A_MIN_WIDTH or height < A_MIN_HEIGHT:
        raise ValueError(
            f"{label} 解析度 {width}x{height} 低於 A 標準 {A_MIN_WIDTH}x{A_MIN_HEIGHT}。"
            f"禁止用低清放大冒充 1080p；請改抓真 1080p 再跑。"
        )
    need_audio = A_REQUIRE_AUDIO if require_audio is None else bool(require_audio)
    if need_audio and not has_audio:
        raise ValueError(f"{label} 無音訊軌，無法保證音畫同步訓練，拒絕入庫。")


def _face_sharpness_median(mp4: Path, times: tuple[float, ...] = (5.0, 20.0, 40.0, 60.0, 90.0)) -> float:
    """談話臉區 Laplacian 中位；經文字卡（超高銳度）剔除。"""
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return 0.0
    vals: list[float] = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, fr = cap.read()
            if not ok:
                continue
            h, w = fr.shape[:2]
            face = fr[int(h * 0.18) : int(h * 0.62), int(w * 0.30) : int(w * 0.70)]
            if face.size < 100:
                continue
            g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if float(g.std()) < 12.0:
                continue
            sh = float(cv2.Laplacian(g, cv2.CV_32F).var())
            if sh > 400.0:
                continue
            vals.append(sh)
    finally:
        cap.release()
    if not vals:
        return 0.0
    return float(np.median(vals))


def _assert_infer_carrier_quality(src: Path, *, label: str, log_cb: Callable[[str], None] | None = None) -> None:
    """推論載體硬閘：必須真 1080p，且臉銳度不得像「低清拉大」。"""
    info = ffprobe_info(Path(src))
    # 推論載體可無音（常靜音）；解析度仍硬擋
    _assert_a_source_quality(info, page_url=label, require_audio=False)
    sharp = _face_sharpness_median(Path(src))
    if log_cb:
        log_cb(
            f"載體畫質檢查：{info.get('width')}x{info.get('height')} "
            f"臉銳度~{sharp:.1f}（推論下限 {A_INFER_SHARP_MIN:.0f}）"
        )
    if sharp > 0.0 and sharp < float(A_INFER_SHARP_MIN):
        raise ValueError(
            f"{label} 臉銳度 {sharp:.1f} < 推論下限 {A_INFER_SHARP_MIN:.0f}。"
            f"很像低清放大的假 1080p（例如 360p→1920x1080）。請改用真 1080p 原片重切 A，禁止繼續推論。"
        )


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
            j = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        tid = p.parent.name
        clean_p = Path(j.get("a_carrier_clean_path") or (p.parent / "A_carrier_clean.mp4"))
        raw_p = Path(j.get("a_carrier_raw_path") or (p.parent / "A_carrier_raw.mp4"))
        j["id"] = j.get("id") or tid
        j["has_clean_carrier"] = clean_p.exists() and clean_p.stat().st_size > 100_000
        j["has_raw_carrier"] = raw_p.exists() and raw_p.stat().st_size > 100_000
        j["carrier_clean_status"] = (j.get("carrier_clean") or {}).get("status") or (
            "READY" if j["has_clean_carrier"] else "MISSING"
        )
        items.append(j)
    return items


def load_teacher(tid: str) -> dict[str, Any]:
    prof = TEACHERS_DIR / tid / "profile.json"
    if not prof.exists():
        raise FileNotFoundError(f"找不到老師數據庫：{tid}")
    return json.loads(prof.read_text(encoding="utf-8-sig"))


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
    book_image_path: Path | None = None,
    no_book: bool = False,
) -> Path:
    """長片取最長講者連續段，正規化成 1080p25 無聲載體核心。

    clean_overlays=True／環境變數 FT_CLEAN_CATALOG_A=1 時，會抹除標題／字幕後再當推論載體。
    """
    from rules import A_CARRIER_MIN_SEC, A_CARRIER_TARGET_SEC

    prepared = jdir / "infer_carrier_source.mp4"
    # 硬閘：非真 1080／假高清（低清放大）一律停，禁止 normalize 後再跑
    _assert_infer_carrier_quality(Path(src), label=label, log_cb=log_cb)
    src_info = ffprobe_info(Path(src))
    src_dur = float(src_info.get("duration") or 0.0)
    # 已提供足夠長的乾淨載體：整段使用，不再被講者偵測裁短
    if clean_overlays is False and src_dur >= float(A_CARRIER_MIN_SEC):
        use_dur = min(src_dur, float(A_CARRIER_TARGET_SEC))
        log_cb(f"載體已達 {src_dur:.1f}s（≥{A_CARRIER_MIN_SEC:.0f}s），整段使用 {use_dur:.1f}s（不裁講者段）")
        normalize_video_1080p25(
            Path(src), prepared, keep_audio=False, start_sec=0.0, duration_sec=use_dur
        )
    else:
        try:
            runs = detect_speaker_segments(Path(src))
        except Exception:
            runs = []
        if runs:
            longest = max(runs, key=lambda r: r[1] - r[0])
            c0 = float(longest[0] + 1)
            raw_len = float(longest[1] - longest[0] - 2)
            cdur = min(raw_len, float(A_CARRIER_TARGET_SEC))
            cdur = max(cdur, min(raw_len, float(A_CARRIER_MIN_SEC)))
            if cdur < float(A_CARRIER_MIN_SEC):
                log_cb(
                    f"警告：最長講者段僅 {cdur:.1f}s，低於建議下限 {A_CARRIER_MIN_SEC:.0f}s；仍繼續（短於 B 會 pingpong）"
                )
            normalize_video_1080p25(
                Path(src), prepared, keep_audio=False, start_sec=c0, duration_sec=max(cdur, 30.0)
            )
        else:
            normalize_video_1080p25(Path(src), prepared, keep_audio=False)
    prepared = maybe_clean_carrier(
        prepared,
        jdir,
        log_cb,
        clean_overlays=clean_overlays,
        label=label,
        book_image_path=book_image_path,
        no_book=no_book,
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
    *,
    greenscreen_mp4: Path | None = None,
    background_image: Path | None = None,
    book_image_path: Path | None = None,
    no_book: bool = False,
    title_left_main: str = "",
    title_left_sub: str = "",
    title_right: str = "",
    title_right_start_sec: float = 0.0,
    title_right_end_sec: float | None = None,
    title_right_interval_sec: float = 0.0,
    title_right_show_sec: float = 3.0,
    title_left_main_image: Path | None = None,
    title_left_sub_image: Path | None = None,
    title_right_image: Path | None = None,
    transcript_path: Path | None = None,
    transcript_burn: bool = False,
    transcript_help_timing: bool = False,
    transcript_archive: bool = False,
    transplant_b_overlays: bool = False,
    bookend_intro: Path | None = None,
    bookend_opening: Path | None = None,
    bookend_closing: Path | None = None,
    bookend_outro: Path | None = None,
    bookend_xfade_sec: float | None = None,
    overlay_regions_path: Path | None = None,
    extreme_mouth_paste: bool | None = None,
    audio_offset_ms: float = 0.0,
) -> dict[str, Any]:
    """
    對嘴推論（試產／量產）：
    - library／library_clean：用參數庫已烘焙乾淨母片（不去字）
    - library_raw：用原片再跑去字（驗收去字）
    - catalog：下載集數後強制去字
    - upload／greenscreen：自備載體／綠幕合成
    - 本集字卡在對嘴完成後再疊到成片畫面
    - transplant_b_overlays：把 B 畫面字幕／字卡移植到 C
    - bookend_*：片頭／開場白／結尾語／片尾依序接到 C 前後（段間交叉淡化）
    """
    from catalog_overlay import CatalogTitles, apply_catalog_titles, load_overlay_layout
    from chroma_composite import composite_greenscreen_to_bg
    from transcript_util import parse_transcript, save_timing_sidecar, burn_subtitles_ffmpeg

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

    # 死規矩：禁止 A 從本次 B 倒切／同檔
    from rules import assert_carrier_not_sliced_from_b

    assert_carrier_not_sliced_from_b(carrier_mp4, b_input_path)

    # 逐字稿先收檔（A/B/C 皆可選）
    transcript_meta: dict[str, Any] = {}
    if transcript_path and Path(transcript_path).exists():
        archived_tr = jdir / f"B_transcript{Path(transcript_path).suffix.lower() or '.txt'}"
        if Path(transcript_path).resolve() != archived_tr.resolve():
            shutil.copy2(transcript_path, archived_tr)
        transcript_meta = {
            "path": str(archived_tr),
            "burn": bool(transcript_burn),
            "help_timing": bool(transcript_help_timing),
            "archive": bool(transcript_archive) or True,
        }
        log_cb(f"已收 B 逐字稿／字幕：{archived_tr.name}（燒字幕={transcript_burn} 對時={transcript_help_timing}）")
        if transcript_help_timing or transcript_archive or transcript_burn:
            try:
                cues = parse_transcript(archived_tr)
                save_timing_sidecar(cues, jdir / "B_transcript_cues.json")
                log_cb(f"逐字稿解析 {len(cues)} 段 → B_transcript_cues.json")
            except Exception as e:
                log_cb(f"逐字稿解析警告：{e}")
        transcript_path = archived_tr

    log_cb(
        f"步驟 1/5：抽取 B 音訊（16kHz 單聲道）… "
        f"[模式={'試產驗證' if mode_key=='trial' else '正式量產'}]"
    )
    b_wav = jdir / "B_drive_16k.wav"
    b_dur = extract_wav_16k(b_input_path, b_wav)
    if b_dur < 1.0:
        raise ValueError("B 音訊長度異常（不足 1 秒）。")

    carrier_label = ""
    carrier_src: Path
    has_chroma = bool(
        greenscreen_mp4
        and background_image
        and Path(greenscreen_mp4).exists()
        and Path(background_image).exists()
    )
    # 綠幕＋靜態背景 → 乾淨載體（不再跑去字卡）
    use_chroma = src_key in ("greenscreen", "chroma") or (
        has_chroma and src_key in ("upload", "provided", "auto") and not (carrier_mp4 and Path(carrier_mp4).exists())
    )
    if use_chroma:
        if not has_chroma:
            raise ValueError("綠幕模式需要同時提供綠幕影片與背景圖。")
        src_key = "greenscreen"
        composed = jdir / "carrier_greenscreen_composed.mp4"
        log_cb("步驟 2/5：綠幕＋背景圖合成乾淨載體（不含原集數字卡）")
        composite_greenscreen_to_bg(Path(greenscreen_mp4), Path(background_image), composed, log_cb=log_cb)
        carrier_label = "綠幕合成載體"
        carrier_src = _prepare_infer_carrier(
            src=composed,
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=False,
        )
    elif has_chroma and src_key in ("upload", "provided") and carrier_mp4 and Path(carrier_mp4).exists():
        # 同時丟了現成載體＋綠幕時：以綠幕合成為準（更接近「一條龍做集數感」）
        src_key = "greenscreen"
        composed = jdir / "carrier_greenscreen_composed.mp4"
        log_cb("步驟 2/5：偵測到綠幕＋背景圖，改走合成載體（略過現成載體片）")
        composite_greenscreen_to_bg(Path(greenscreen_mp4), Path(background_image), composed, log_cb=log_cb)
        carrier_label = "綠幕合成載體"
        carrier_src = _prepare_infer_carrier(
            src=composed,
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=False,
        )
    elif src_key in ("upload", "provided") or (src_key == "auto" and carrier_mp4 and Path(carrier_mp4).exists()):
        if not carrier_mp4 or not Path(carrier_mp4).exists():
            raise ValueError("已選「自己提供載體」，但未上傳影片（或改提供綠幕＋背景圖）。")
        carrier_label = "自備正面半身載體"
        log_cb(f"步驟 2/5：{carrier_label}")
        carrier_src = _prepare_infer_carrier(
            src=Path(carrier_mp4),
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=clean_overlays,
            book_image_path=book_image_path,
            no_book=no_book,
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
        # 無綠幕：一律 R10 去舊字卡，還原背景／袍／動作 → 乾淨載體再推論
        log_cb("目錄集數：強制 R10 去字卡（還原莊嚴底與袍），再當推論載體")
        carrier_src = _prepare_infer_carrier(
            src=raw,
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=True,
            book_image_path=book_image_path,
            no_book=no_book,
        )
    elif src_key in ("library_raw", "library_reclean"):
        # 參數庫「原片現抹」：用未去字 RAW 再跑去字（驗收去字規則）
        raw = Path(
            ver.get("a_carrier_raw_path")
            or teacher.get("a_carrier_raw_path")
            or ver.get("a_carrier_path")
            or teacher.get("a_carrier_path")
            or ""
        )
        if not raw.exists():
            raise FileNotFoundError(f"找不到參數庫原片（RAW）：{raw}")
        carrier_label = f"參數庫原片現抹（版本 {ver.get('id')}）"
        log_cb(f"步驟 2/5：{carrier_label} → 強制去標題／字幕")
        carrier_src = _prepare_infer_carrier(
            src=raw,
            jdir=jdir,
            log_cb=log_cb,
            label=carrier_label,
            clean_overlays=True,
            book_image_path=book_image_path,
            no_book=no_book,
        )
    else:
        # library / library_clean / auto fallback → 優先用已烘焙的乾淨母片
        clean = Path(
            ver.get("a_carrier_clean_path")
            or teacher.get("a_carrier_clean_path")
            or ""
        )
        default = Path(ver.get("a_carrier_path") or teacher.get("a_carrier_path") or "")
        if clean.exists():
            carrier_label = f"參數庫乾淨母片（版本 {ver.get('id')}）"
            log_cb(f"步驟 2/5：{carrier_label}（已去標題／字幕，不再重抹）")
            carrier_src = _prepare_infer_carrier(
                src=clean,
                jdir=jdir,
                log_cb=log_cb,
                label=carrier_label,
                clean_overlays=False,
                book_image_path=book_image_path,
                no_book=no_book,
            )
        else:
            if not default.exists():
                raise FileNotFoundError(f"找不到參數庫載體：{default}")
            carrier_label = f"參數庫載體（尚未烘焙乾淨母片；版本 {ver.get('id')}）"
            log_cb(f"步驟 2/5：{carrier_label} → 臨時去字（建議稍後 bake_clean_carrier）")
            carrier_src = _prepare_infer_carrier(
                src=default,
                jdir=jdir,
                log_cb=log_cb,
                label=carrier_label,
                clean_overlays=True,
                book_image_path=book_image_path,
                no_book=no_book,
            )

    layout = load_overlay_layout(overlay_regions_path)
    if layout:
        # 歸檔到 job 目錄，方便 QC／重跑
        try:
            (jdir / "overlay_regions.json").write_text(
                json.dumps(layout, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
    titles = CatalogTitles(
        left_main=title_left_main or "",
        left_sub=title_left_sub or "",
        right_title=title_right or "",
        right_start_sec=float(title_right_start_sec or 0.0),
        right_end_sec=title_right_end_sec,
        right_interval_sec=float(title_right_interval_sec or 0.0),
        right_show_sec=float(title_right_show_sec or 3.0),
        left_main_image=title_left_main_image,
        left_sub_image=title_left_sub_image,
        right_title_image=title_right_image,
        layout=layout,
    )
    has_titles = any(
        [
            titles.left_main.strip(),
            titles.left_sub.strip(),
            titles.right_title.strip(),
            titles.left_main_image,
            titles.left_sub_image,
            titles.right_title_image,
        ]
    )

    if mode_key == "prod" and src_key in ("library", "catalog"):
        log_cb("提醒：正式量產仍建議改用自備正面半身載體；本次依你的選擇繼續。")

    # 有 B 對照且開啟對齊時：先把 A 載體清晰／銳利／亮度拉近 B，再 pingpong／推論
    look_on = os.environ.get("FT_MATCH_LOOK_TO_B", "1").strip().lower() not in (
        "0",
        "false",
        "False",
        "no",
        "off",
    )
    b_ref_norm_early: Path | None = None
    if look_on and b_ref_video_path and Path(b_ref_video_path).exists():
        try:
            from look_match import match_look_to_ref

            b_ref_norm_early = jdir / "B_ref_1080p25.mp4"
            if not b_ref_norm_early.exists() or b_ref_norm_early.stat().st_size < 1024:
                normalize_video_1080p25(
                    Path(b_ref_video_path),
                    b_ref_norm_early,
                    keep_audio=False,
                    start_sec=0.0,
                    duration_sec=b_dur,
                )
            a_matched = jdir / "A_carrier_lookmatched.mp4"
            match_look_to_ref(carrier_src, b_ref_norm_early, a_matched, log_cb=log_cb, force=True)
            if a_matched.exists() and a_matched.stat().st_size > 1024:
                carrier_src = a_matched
                log_cb(f"推論前已對齊 A→B 清晰／銳利／亮度：{a_matched.name}")
        except Exception as e:
            log_cb(f"推論前對齊 A 失敗（沿用原載體）：{e}")

    carrier_ext = jdir / "A_carrier_extended_1080p25.mp4"
    ext_info = build_pingpong_carrier(carrier_src, target_sec=b_dur, out_mp4=carrier_ext)

    out_c = jdir / "C_1080p25.mp4"
    local_ckpt = Path(ver.get("local_ckpt_path") or teacher.get("local_ckpt_path") or "")
    if extreme_mouth_paste is None:
        use_extreme = os.environ.get("FT_EXTREME_B", "1").strip().lower() not in ("0", "false", "off", "no")
    else:
        use_extreme = bool(extreme_mouth_paste)
    prof_off_50hz = int(ver.get("sync_offset_50hz", teacher.get("sync_offset_50hz", 0)) or 0)
    ui_off_50hz = int(round(max(-600.0, min(600.0, float(audio_offset_ms or 0.0))) / 20.0))
    total_off_50hz = prof_off_50hz + ui_off_50hz
    log_cb(
        f"對嘴貼合與同步：極致嘴周貼合={'開啟' if use_extreme else '關閉'}；"
        f"音畫微調={total_off_50hz * 20:+d}ms（老師庫預設={prof_off_50hz * 20:+d}ms，介面微調={ui_off_50hz * 20:+d}ms）"
    )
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
            extreme_mouth_paste=use_extreme,
            sync_offset_50hz=total_off_50hz,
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

    # 畫面環節：本集字卡加在對嘴成片上（載體推論時保持乾淨、無字卡）
    if has_titles:
        titled_c = jdir / "C_1080p25_titled.mp4"
        try:
            out_c = apply_catalog_titles(out_c, titled_c, titles, log_cb=log_cb)
            log_cb("已在成片疊加本集字卡（左主／副標＋右定時標）")
        except Exception as e:
            log_cb(f"疊加字卡失敗（成片仍保留無字卡版）：{e}")

    # 可選：把逐字稿當字幕燒進成片畫面
    if transcript_burn and transcript_path and Path(transcript_path).exists():
        burned = jdir / "C_1080p25_sub.mp4"
        try:
            burn_subtitles_ffmpeg(out_c, Path(transcript_path), burned, log_cb=log_cb)
            if burned.exists():
                out_c = burned
                log_cb("已把逐字稿當字幕燒進成片畫面")
        except Exception as e:
            log_cb(f"燒字幕失敗（成片仍保留無字幕版）：{e}")

    log_cb("步驟 4/5：品管計分、合成對照片...")
    report_txt = jdir / "report.txt"
    report_md = jdir / "qc_scorecard.md"
    metrics_json = jdir / "metrics.json"
    b_ref_norm = None
    if b_ref_video_path and Path(b_ref_video_path).exists():
        b_ref_norm = jdir / "B_ref_1080p25.mp4"
        normalize_video_1080p25(Path(b_ref_video_path), b_ref_norm, keep_audio=False, start_sec=0.0, duration_sec=b_dur)

    # 對齊 B 清晰度／銳利度／亮度（A 常比 B 軟；與抹字無關）
    if b_ref_norm and b_ref_norm.exists():
        try:
            from look_match import match_look_to_ref

            matched = jdir / "C_1080p25_lookmatched.mp4"
            if look_on:
                match_look_to_ref(out_c, b_ref_norm, matched, log_cb=log_cb, force=True)
                if matched.exists() and matched.stat().st_size > 1024:
                    # 以對齊後版本作為正式 C（保留 raw 供排查）
                    raw_keep = jdir / "C_1080p25_prelook.mp4"
                    try:
                        if out_c.exists() and out_c.resolve() != raw_keep.resolve():
                            shutil.copy2(out_c, raw_keep)
                    except Exception:
                        pass
                    shutil.copy2(matched, out_c)
                    log_cb(f"已用對齊 B 清晰／銳利／亮度的 C 覆寫成片（備份 {raw_keep.name}）")
            else:
                log_cb("FT_MATCH_LOOK_TO_B=0：跳過對齊 B 清晰／銳利／亮度")
        except Exception as e:
            log_cb(f"對齊 B 清晰／銳利／亮度失敗（沿用原 C）：{e}")

    # 驗證線：把 B 畫面「指定區」像素移植到 C（預設只貼下方字幕，不貼左標題）
    # 量產線：不走 B 移植；改由全新字幕／UI 拖拉框決定字卡位置
    # C＝對嘴原片；C+＝黑底＋移植字幕（保留兩份，不覆寫 C）
    c_plus = None
    if transplant_b_overlays and b_ref_norm and b_ref_norm.exists():
        if mode_key != "trial":
            log_cb("提醒：正式量產不建議移植 B 字卡（應使用全新字幕／拖拉框）；本次仍依勾選執行。")
        try:
            from overlay_transplant import transplant_b_overlays_onto_c

            ovr = jdir / "C_1080p25_b_overlays.mp4"
            # 驗證預設 bottom；可用環境變數 FT_TRANSPLANT_REGIONS=bottom|left|bottom,left 覆寫
            regions = os.environ.get("FT_TRANSPLANT_REGIONS", "bottom")
            black_plate = os.environ.get("FT_TRANSPLANT_BLACK_PLATE", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            match_bright = os.environ.get("FT_TRANSPLANT_MATCH_BRIGHTNESS", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            c_plus = transplant_b_overlays_onto_c(
                out_c,
                b_ref_norm,
                ovr,
                regions=regions,
                match_brightness=match_bright,
                black_plate=black_plate,
                log_cb=log_cb,
            )
            log_cb(
                f"已產出 C（無移植）與 C+（{'黑底＋' if black_plate else '透明'}移植 B 字幕）："
                f"{out_c.name} / {c_plus.name}"
            )
        except Exception as e:
            log_cb(f"B 字幕移植失敗（成片仍保留無移植版）：{e}")

    deliver_c = c_plus if c_plus is not None else out_c

    metrics: dict[str, Any] = {}
    try:
        metrics = evaluate_output_and_write_report(
            c_mp4=deliver_c,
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
    except Exception as e:
        log_cb(f"品管計分略過（不阻擋成片／並排）：{e}")
        metrics = {"qc_score": None, "verdict": f"qc_skip:{e}"}

    side_b = None
    side_a = None
    if b_ref_norm and b_ref_norm.exists():
        side_b = _make_side_by_side(
            deliver_c, b_ref_norm, jdir / "C_plus_vs_B_side.mp4", log_cb,
            "合成左右並排 C+↔B（左=C+黑底字幕，右=對照B）...",
        )
        # 相容舊檔名
        try:
            legacy = jdir / "C_vs_B_side.mp4"
            if side_b and side_b.exists() and not legacy.exists():
                shutil.copy2(side_b, legacy)
        except Exception:
            pass
    # 試產時再做 C vs 載體 A，方便看嘴型貼得準不準（用未移植 C）
    if mode_key == "trial" and carrier_ext.exists():
        side_a = _make_side_by_side(
            out_c, carrier_ext, jdir / "C_vs_A_side.mp4", log_cb,
            "合成左右並排 C↔A（左=對嘴C，右=載體A）...",
        )

    # 片頭／開場白／結尾語／片尾（品管與對照已完成後再接，避免拉長影響對嘴評分）
    has_bookend = any(
        p and Path(p).exists()
        for p in (bookend_intro, bookend_opening, bookend_closing, bookend_outro)
    )
    if has_bookend:
        try:
            from bookend_util import apply_bookends_to_c

            be = jdir / "C_1080p25_bookended.mp4"
            out_c = apply_bookends_to_c(
                out_c,
                be,
                intro=bookend_intro,
                opening=bookend_opening,
                closing=bookend_closing,
                outro=bookend_outro,
                xfade_sec=bookend_xfade_sec,
                log_cb=log_cb,
            )
        except Exception as e:
            log_cb(f"前後綴拼接失敗（成片仍保留本體）：{e}")

    log_cb("步驟 5/5：歸檔到輸出倉庫（C／C+／對照片）...")
    archive_files: dict[str, Any] = {
        "C": out_c,
        "C_plus": c_plus,
        "C_vs_B": side_b,
        "C_plus_vs_B": side_b,
        "C_vs_A": side_a,
        "report_txt": report_txt,
        "report_md": report_md,
        "metrics": metrics_json,
    }
    if transcript_path and Path(transcript_path).exists():
        archive_files["B_transcript"] = Path(transcript_path)
        cues_p = jdir / "B_transcript_cues.json"
        if cues_p.exists():
            archive_files["B_transcript_cues"] = cues_p
    archived = archive_outputs(
        mode=mode_key,
        teacher_name=teacher["name"],
        job_id=job_id,
        files=archive_files,
        meta={
            "library_version": ver.get("id"),
            "carrier_source": src_key,
            "carrier_label": carrier_label,
            "carrier_page_url": carrier_page_url,
            "mode": mode_key,
            "qc_score": metrics.get("qc_score"),
            "qc_grade": metrics.get("qc_grade"),
            "verdict": metrics.get("verdict"),
            "transcript": transcript_meta,
            "no_book": no_book,
            "book_image": str(book_image_path) if book_image_path else "",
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
        "output_video_plus": str(c_plus) if c_plus else None,
        "side_video": str(side_b) if side_b else None,
        "side_video_a": str(side_a) if side_a else None,
        "report_txt": str(report_txt),
        "metrics_json": str(metrics_json),
        "metrics": metrics,
        "report_text": report_txt.read_text(encoding="utf-8"),
        "delivery": archived,
        "transcript": transcript_meta,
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

