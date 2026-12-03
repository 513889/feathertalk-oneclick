# FeatherTalk 一鍵量產管線（FeatherTalk OneClick）

專為多講師對嘴影片量產設計的自動化 Web 管線（1080p / 25 fps）。

## 核心規格（已寫死在 `rules.py`）
- **輸出規格**：1920×1080、25 fps、yuv420p、AAC 192k
- **A 訓練素材**：自動扣除片頭／片尾音樂與經文字卡，最低 120 秒（建議 180–300 秒），支援多段拼接
- **A 推論載體**：嚴格強制「單一完整無剪接」連續段落；若短於 B 音訊，自動以「往回格（Ping-Pong 折返）」無縫延伸，消除跳格頓感
- **同步閘門**：建庫前自動量測嘴型與聲音相關（門檻 `>= 0.20`、延遲 `<= ±6` 影格）
- **模型訓練**：FeatherTalk 200 輪、`mouth_weight=6.0`、`temporal_mouth_weight=6.0`
- **質檢報告**：產出後自動顯示關鍵指標並寫入 `report.txt` 與 `metrics.json`

## 快速部署（Windows + NVIDIA GPU 16GB，如 RTX 5060 Ti / 4090）
1. 安裝 Python 3.10、`ffmpeg`、`git`。
2. 建立虛擬環境並安裝依賴：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. 啟動 Web 服務：
   ```powershell
   .\start_server.ps1
   ```
4. 瀏覽器開啟：`http://127.0.0.1:8792`
