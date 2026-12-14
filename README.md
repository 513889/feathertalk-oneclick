# FeatherTalk 一鍵量產管線（FeatherTalk OneClick）

專為多講師對嘴影片量產設計的自動化 Web 管線（1080p / 25 fps）。

## 5060 執行環境與路徑
- **執行目錄**：`D:\AI_Experiments\feathertalk_oneclick`
- **Python 路徑**：`C:\pinokio\api\latentsync15-numeric-5060-test\env\Scripts\python.exe`
- **啟動方式**：雙擊桌面 `啟動FeatherTalk一鍵管線.bat`，或於執行目錄執行 `_start_ui_8792.cmd`
- **Web UI 網址**：本機 `http://127.0.0.1:8792/`（或 Tailscale `http://100.89.9.65:8792/`）
- **老師參數庫（`teachers/`）**：權重與素材體積過大，**不在本 repo 內**。請向同事取得以 UI「匯出參數庫 ZIP」打包的檔案（如經由 Google Drive），再於 UI「匯入同事的參數庫 ZIP」匯入使用。

## 核心規格（已寫死在 `rules.py`）
- **輸出規格**：1920×1080、25 fps、yuv420p、AAC 192k
- **A 訓練素材**：自動扣除片頭／片尾音樂與經文字卡，最低 120 秒（建議 180–300 秒），支援多段拼接
- **A 推論載體**：嚴格強制「單一完整無剪接」連續段落；若短於 B 音訊，自動以「往回格（Ping-Pong 折返）」無縫延伸，消除跳格頓感
- **同步閘門**：建庫前自動量測嘴型與聲音相關（門檻 `>= 0.20`、延遲 `<= ±6` 影格）
- **模型訓練**：FeatherTalk 200 輪、`mouth_weight=6.0`、`temporal_mouth_weight=6.0`
- **質檢報告**：產出後自動顯示關鍵指標並寫入 `report.txt` 與 `metrics.json`

## 快速部署（全新環境）
1. `git clone https://github.com/513889/feathertalk-oneclick.git D:\AI_Experiments\feathertalk_oneclick`
2. 使用上方 Pinokio Python 3.10 環境（或自行 `pip install -r requirements.txt` 並確保系統 `ffmpeg` 含 `libass`）。
3. 執行 `_start_ui_8792.cmd` 後開啟 `http://127.0.0.1:8792/`。
