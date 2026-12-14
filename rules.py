# -*- coding: utf-8 -*-
"""FeatherTalk 一鍵量產管線硬性規則（寫死，不可違反）。"""
from __future__ import annotations

import os

# 1. 輸出影像規格（寫死）
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TARGET_FPS = 25
# 模型／特徵用 16k；成片交付用 44.1k（16k AAC 在不少播放器會變成「有軌無聲」）
TARGET_AUDIO_SR = 16000
OUTPUT_AUDIO_SR = 44100

# ---------------------------------------------------------------------------
# 訓練用 A：建立老師「參數庫／素材庫」。量產推論另給正面半身載體 A + 外部 B。
# B 從集數取樣僅供驗證；正式量產 B 為外部全新音訊。
# ---------------------------------------------------------------------------
# 新舊排序：YouTube upload_date 優先；否則 Enlighten 系列代號（a01 舊 → a29 新）。
A_MIN_SERIES = (os.environ.get("FT_MIN_SERIES") or "a20").strip().lower()
# 畫面品質閘門（Laplacian 清晰度、HSV 飽和度）。低於此視為「舊片／畫質不足」。
A_VISUAL_SHARP_MIN = float(os.environ.get("FT_A_SHARP_MIN") or 80.0)
A_VISUAL_SAT_MIN = float(os.environ.get("FT_A_SAT_MIN") or 35.0)
# 推論載體：擋「低清放大假 1080」（實測 360→1080 臉銳度≈13；真 1080 同集≈65–76）
# 不可用訓練用 80 當推論下限，否則真 1080 談話鏡也會被誤殺。
A_INFER_SHARP_MIN = float(os.environ.get("FT_A_INFER_SHARP_MIN") or 40.0)
# 僅有舊片時預設拒絕訓練；FT_ALLOW_OLD=1 或 --allow-old 可強制仍訓練。
ALLOW_OLD_A = (os.environ.get("FT_ALLOW_OLD") or "0").strip() in ("1", "true", "True", "yes", "YES")

A_MIN_WIDTH = 1920
A_MIN_HEIGHT = 1080
A_REQUIRE_AUDIO = True

# 2. A 素材長度規則（寫死）
A_TRAIN_MIN_SEC = 120.0
A_TRAIN_RECOMMENDED_SEC = 180.0
A_TRAIN_MAX_SEC = 300.0

# 訓練切出的連續段／驗證用載體（量產推論請另傳 carrier）
# 首長／量產：乾淨 A 不得短於 3 分鐘；上限不硬砍（短於 B 時 pingpong）
A_CARRIER_MIN_SEC = float(os.environ.get("FT_A_CARRIER_MIN_SEC") or 180.0)
A_CARRIER_TARGET_SEC = float(os.environ.get("FT_A_CARRIER_TARGET_SEC") or 600.0)
ALLOW_CARRIER_SPLICE = False
ENABLE_PINGPONG_LOOP = True

# A／B 選片死規矩：A 不得從本次 B 倒切；須同集（或極近）另一段連續談話鏡
FORBIDDEN_A_NAME_MARKERS = (
    "a_from_b",
    "from_b_raw",
    "cut_from_b",
    "b_as_a",
)


def assert_carrier_not_sliced_from_b(
    carrier_mp4: "os.PathLike[str] | str | None",
    b_input_path: "os.PathLike[str] | str | None" = None,
) -> None:
    """違規立即拋錯，禁止繼續去字／推論。"""
    if carrier_mp4 is None:
        return
    from pathlib import Path

    c = Path(carrier_mp4)
    name = c.name.lower()
    for m in FORBIDDEN_A_NAME_MARKERS:
        if m in name:
            raise RuntimeError(
                f"A／B 選片違規：載體檔名含「{m}」（{c.name}）。"
                "A 必須是同集另一段連續≥180s 談話鏡，禁止從本次 B 倒切。"
            )
    if b_input_path is not None:
        b = Path(b_input_path)
        try:
            if c.resolve() == b.resolve():
                raise RuntimeError(
                    "A／B 選片違規：A 載體與 B 是同一檔。禁止用 B 當 A。"
                )
        except FileNotFoundError:
            pass
# 片頭／開場白／結尾語／片尾 段間交叉淡化秒數
BOOKEND_XFADE_SEC = float(os.environ.get("FT_BOOKEND_XFADE_SEC") or 0.8)

# 3. 講者段落偵測
INTRO_SKIP_SEC = 20
OUTRO_SKIP_SEC = 6
MIN_SPEAKER_RUN_SEC = 5

# 4. 同步閘門
SYNC_MIN_CORR = 0.15
SYNC_MAX_ABS_LAG_FRAMES = 5
SYNC_AUTO_RESYNC_MAX_LAG_FRAMES = 25

# 5. FeatherTalk 訓練參數
FT_EPOCHS = 200
FT_BATCH_SIZE = 16
FT_MOUTH_WEIGHT = 6.0
FT_TEMPORAL_MOUTH_WEIGHT = 6.0
FT_SAVE_EVERY = 25
