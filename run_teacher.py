# -*- coding: utf-8 -*-
"""一條龍啟動器：訓練參數庫 +（可選）驗證推論。

用法：
  python run_teacher.py 正墩老師 180 60
  python run_teacher.py 正光老師 --force-rebuild
  python run_teacher.py 正光老師 --force-rebuild --allow-old
  python run_teacher.py 正墩老師 --carrier D:\\path\\front.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from pipeline import APP_ROOT, run_full_auto


def main() -> None:
    parser = argparse.ArgumentParser(description="FeatherTalk 老師一條龍（參數庫可版本並存）")
    parser.add_argument("names", help="老師名稱，逗號分隔")
    parser.add_argument("target_sec", nargs="?", type=float, default=180.0, help="訓練 A 目標秒數")
    parser.add_argument("b_sec", nargs="?", type=float, default=60.0, help="驗證 B 秒數")
    parser.add_argument("--force-rebuild", action="store_true", help="已 READY 也新建參數庫版本（不覆蓋舊版）")
    parser.add_argument("--allow-old", action="store_true", help="允許舊片／低畫質訓練 A 仍訓練")
    parser.add_argument("--carrier", type=str, default="", help="量產／指定推論載體（正面半身影片路徑）")
    parser.add_argument("--library-version", type=str, default="", help="指定參數庫版本 id；預設 active")
    args = parser.parse_args()

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    if not names:
        parser.error("請提供老師名稱")

    carrier = Path(args.carrier) if args.carrier.strip() else None
    if carrier and not carrier.exists():
        raise SystemExit(f"找不到 --carrier：{carrier}")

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
                enc = sys.stdout.encoding or "utf-8"
                print(s.encode(enc, "replace").decode(enc, "replace"), flush=True)
            logf.write(s + "\n")

        log(
            f"=== 一條龍開始：{names}（A={args.target_sec:.0f}s，B驗證={args.b_sec:.0f}s，"
            f"force_rebuild={args.force_rebuild}，allow_old={args.allow_old}） ==="
        )
        for idx, name in enumerate(names, 1):
            log(f"\n--- [{idx}/{len(names)}] {name} ---")
            t0 = time.time()
            try:
                out = run_full_auto(
                    name=name,
                    log_cb=log,
                    target_train_sec=args.target_sec,
                    b_max_sec=args.b_sec,
                    force_rebuild=args.force_rebuild,
                    allow_old=True if args.allow_old else None,
                    carrier_mp4=carrier,
                    library_version=args.library_version or None,
                )
                job = out["job"]
                elapsed = round(time.time() - t0, 1)
                rec = {
                    "teacher": name,
                    "status": "DONE",
                    "elapsed_sec": elapsed,
                    "a_url": out["a_url"],
                    "b_url": out["b_url"],
                    "active_version": (out.get("teacher") or {}).get("active_version"),
                    "output_video": job.get("output_video"),
                    "side_video": job.get("side_video"),
                    "report_txt": job.get("report_txt"),
                    "metrics": job.get("metrics"),
                }
                summary.append(rec)
                log(
                    f"=== [{idx}/{len(names)}] {name} 完成（{elapsed}s）｜"
                    f"ver={rec.get('active_version')}｜C={rec['output_video']}｜並排={rec['side_video']} ==="
                )
            except Exception as e:
                elapsed = round(time.time() - t0, 1)
                log(f"=== [{idx}/{len(names)}] {name} 失敗（{elapsed}s）：{e} ===")
                log(traceback.format_exc())
                summary.append({"teacher": name, "status": "ERROR", "elapsed_sec": elapsed, "error": str(e)})
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        log("=== 全部結束 ===")


if __name__ == "__main__":
    main()
