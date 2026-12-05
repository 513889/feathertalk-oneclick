# 過夜批次狀態

- 更新時間：2026-12-05 08:15（台北）
- Git：`972dcca` / 執行中程式為 `c0fe0fa` 起的批次（ASCII 路徑 + 編碼修復）
- 機器：RTX 5060 Ti（VRAM ~8.4GB 使用中）

## 進度
| 老師 | 狀態 |
|------|------|
| 正墩老師 | **訓練中 Epoch 8/200**（約 136 frame/s，預估整輪 ~4–5 小時） |
| 正光老師 | 排隊 |
| 正德老師 | 排隊 |

## 已確認修好
- 同步閘門可過（含自動校正）
- OpenCV ASCII `_ft_work` → **4484 影格**抽出成功
- 訓練 loss 正常下降中（~0.14–0.20）

## 醒來請看
- 日誌：`D:\AI_Experiments\feathertalk_oneclick\run_batch.log`
- 摘要：`D:\AI_Experiments\feathertalk_oneclick\run_batch_summary.json`
- 成片（完成後）：`teachers\<老師>\jobs\*\C_1080p25.mp4`、`C_vs_B_side.mp4`
- 領導報告：`work\從Ditto到FeatherTalk_技術探索與試錯歷程_20261205.md`
