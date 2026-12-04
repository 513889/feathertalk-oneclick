# -*- coding: utf-8 -*-
"""FeatherTalk 一鍵量產管線硬性規則（寫死，不可違反）。"""
from __future__ import annotations

# 1. 輸出影像規格（寫死）
TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TARGET_FPS = 25
TARGET_AUDIO_SR = 16000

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

# 3. 講者段落偵測規則（自動扣除片頭音樂、經文字卡、片尾音樂）
INTRO_SKIP_SEC = 20
OUTRO_SKIP_SEC = 6
MIN_SPEAKER_RUN_SEC = 5

# 4. 同步閘門規則（嘴型開合 vs 聲音能量）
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
