# -*- coding: utf-8 -*-
"""通用老師建庫＋訓練啟動器：傳入老師名稱，自動從 Enlighten 目錄取樣並於同步未過時自動換集。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from pipeline import create_teacher_from_source


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python run_teacher.py <老師名稱> [目標秒數=180]")
        sys.exit(1)
    name = sys.argv[1].strip()
    target_sec = float(sys.argv[2]) if len(sys.argv) >= 3 else 180.0
    log_path = Path(__file__).resolve().parent / f"run_{name}.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as logf:
        def log(m: str) -> None:
            s = f"[{time.strftime('%H:%M:%S')}] {m}"
            print(s, flush=True)
            logf.write(s + "\n")

        log(f"=== 開始自動建庫與訓練：{name}（目標 {target_sec:.0f}s，啟用 Enlighten 全集自動換集） ===")
        prof = create_teacher_from_source(
            name=name,
            log_cb=log,
            target_train_sec=target_sec,
            auto_train=True,
            auto_fallback_enlighten=True,
        )
        log(f"=== 完成！id={prof['id']}, status={prof['status']}, source={prof.get('source', {}).get('page_url')} ===")


if __name__ == "__main__":
    main()
