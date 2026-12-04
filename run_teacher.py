# -*- coding: utf-8 -*-
"""一條龍全自動啟動器：支援單一或多位老師（逗號分隔），全程自動完成 取樣→閘門→建庫→訓練→自動挑 B→推論→並排對照→報告。

用法：
  python run_teacher.py 正墩老師 180 60
  python run_teacher.py 正墩老師,正光老師,正德老師 180 60
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

from pipeline import APP_ROOT, run_full_auto


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python run_teacher.py <老師名稱(可逗號分隔)> [A目標秒數=180] [B秒數=60]")
        sys.exit(1)

    names = [n.strip() for n in sys.argv[1].split(",") if n.strip()]
    target_sec = float(sys.argv[2]) if len(sys.argv) >= 3 else 180.0
    b_sec = float(sys.argv[3]) if len(sys.argv) >= 4 else 60.0

    log_name = f"run_{names[0]}.log" if len(names) == 1 else "run_batch.log"
    log_path = APP_ROOT / log_name
    summary_path = APP_ROOT / "run_batch_summary.json"
    summary: list[dict] = []

    with log_path.open("w", encoding="utf-8", buffering=1) as logf:
        def log(m: str) -> None:
            s = f"[{time.strftime('%H:%M:%S')}] {m}"
            try:
                print(s, flush=True)
            except UnicodeEncodeError:
                print(s.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8", "replace"), flush=True)
            logf.write(s + "\n")

        log(f"=== 一條龍批次開始：{names}（A目標 {target_sec:.0f}s，B {b_sec:.0f}s，全自動） ===")
        for idx, name in enumerate(names, 1):
            log(f"\n--- [{idx}/{len(names)}] 開始處理：{name} ---")
            t0 = time.time()
            try:
                out = run_full_auto(name=name, log_cb=log, target_train_sec=target_sec, b_max_sec=b_sec)
                job = out["job"]
                elapsed = round(time.time() - t0, 1)
                rec = {
                    "teacher": name,
                    "status": "DONE",
                    "elapsed_sec": elapsed,
                    "a_url": out["a_url"],
                    "b_url": out["b_url"],
                    "output_video": job.get("output_video"),
                    "side_video": job.get("side_video"),
                    "report_txt": job.get("report_txt"),
                    "metrics": job.get("metrics"),
                }
                summary.append(rec)
                log(
                    f"=== [{idx}/{len(names)}] {name} 完成（耗時 {elapsed}s）｜"
                    f"C={rec['output_video']} ｜ 並排={rec['side_video']} ｜ 報告={rec['report_txt']} ==="
                )
            except Exception as e:
                elapsed = round(time.time() - t0, 1)
                log(f"=== [{idx}/{len(names)}] {name} 失敗（耗時 {elapsed}s）：{e} ===")
                log(traceback.format_exc())
                summary.append({"teacher": name, "status": "ERROR", "elapsed_sec": elapsed, "error": str(e)})
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        log("=== 全部批次任務結束 ===")


if __name__ == "__main__":
    main()
