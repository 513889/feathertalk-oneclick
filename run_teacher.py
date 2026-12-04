# -*- coding: utf-8 -*-
"""一條龍全自動啟動器：傳入老師名稱即可完成 取樣→閘門→建庫→訓練→自動挑 B→推論→報告，全程無人工介入。

用法：python run_teacher.py <老師名稱> [A目標秒數=180] [B秒數=60]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from pipeline import run_full_auto


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python run_teacher.py <老師名稱> [A目標秒數=180] [B秒數=60]")
        sys.exit(1)
    name = sys.argv[1].strip()
    target_sec = float(sys.argv[2]) if len(sys.argv) >= 3 else 180.0
    b_sec = float(sys.argv[3]) if len(sys.argv) >= 4 else 60.0
    log_path = Path(__file__).resolve().parent / f"run_{name}.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as logf:
        def log(m: str) -> None:
            s = f"[{time.strftime('%H:%M:%S')}] {m}"
            print(s, flush=True)
            logf.write(s + "\n")

        log(f"=== 一條龍開始：{name}（A目標 {target_sec:.0f}s，B {b_sec:.0f}s，全自動） ===")
        out = run_full_auto(name=name, log_cb=log, target_train_sec=target_sec, b_max_sec=b_sec)
        job = out["job"]
        log(f"=== 完成！A來源={out['a_url']} ｜ B來源={out['b_url']} ｜ 成片={job['output_video']} ｜ 報告={job['report_txt']} ===")


if __name__ == "__main__":
    main()
