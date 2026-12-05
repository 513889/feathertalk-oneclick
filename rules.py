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
# A 素材庫（量產核心）：每位老師的訓練片 + 之後每次推論共用的母片 A_carrier
# 必須同時滿足：畫面高標準、有音訊、音畫時間軸同步。B 僅供管線驗證，正式量產 B
# 會是外部全新音訊，不會從現有集數取樣。
# ---------------------------------------------------------------------------
# Enlighten 目錄沒有上架日期欄；系列代號近似世代（a01 舊 → a29 新）。
# 可用 FT_MIN_SERIES 覆寫（例如 a18）。
A_MIN_SERIES = (os.environ.get("FT_MIN_SERIES") or "a20").strip().lower()
A_MIN_WIDTH = 1920
A_MIN_HEIGHT = 1080
A_REQUIRE_AUDIO = True

# 2. A 素材長度規則（寫死）
# - 訓練用 A_train：允許拼接多段純講者片段，但總長必須 >= 120 秒（建議 180~300 秒）
A_TRAIN_MIN_SEC = 120.0
A_TRAIN_RECOMMENDED_SEC = 180.0
A_TRAIN_MAX_SEC = 300.0

# - 推論用 A_carrier：必須是「單一完整、無剪接」的連續講者片段
#   若 A_carrier 短於 B 音訊，強制使用「往回格（Ping-Pong 折返）」無縫延伸至 B 結束
A_CARRIER_MIN_SEC = 30.0
A_CARRIER_TARGET_SEC = 120.0
ALLOW_CARRIER_SPLICE = False
ENABLE_PINGPONG_LOOP = True

# 3. 講者段落偵測規則（自動扣除前後音樂與經文字卡）
INTRO_SKIP_SEC = 20
OUTRO_SKIP_SEC = 6
MIN_SPEAKER_RUN_SEC = 5

# 4. 同步閘門規則（嘴型開合 vs 聲音能量）— 入庫前必過，否則換集
SYNC_MIN_CORR = 0.15
SYNC_MAX_ABS_LAG_FRAMES = 5
# 若相關達標但延遲偏大（常見於部分老師片源），允許自動校正音畫後再驗一次
SYNC_AUTO_RESYNC_MAX_LAG_FRAMES = 25

# 5. FeatherTalk 訓練參數（v4 驗證達標參數）
FT_EPOCHS = 200
FT_BATCH_SIZE = 16
FT_MOUTH_WEIGHT = 6.0
FT_TEMPORAL_MOUTH_WEIGHT = 6.0
FT_SAVE_EVERY = 25
