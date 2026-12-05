# -*- coding: utf-8 -*-
"""對已訓練完成的老師只重跑推論，不覆寫 run_batch_summary.json。

權重已達 200 輪時會略過訓練。成片寫到新的 jobs 目錄。
"""
from __future__ import annotations

import sys
import time

from pipeline import APP_ROOT, run_full_auto


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python reinfer_one.py <老師名稱>")
        sys.exit(1)
    name = sys.argv[1].strip()
    log_path = APP_ROOT / "reinfer_one.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as logf:
        def log(message: str) -> None:
            line = f"[{time.strftime('%H:%M:%S')}] {message}"
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                enc = sys.stdout.encoding or "utf-8"
                print(line.encode(enc, "replace").decode(enc, "replace"), flush=True)
            logf.write(line + "\n")

        log(f"=== 只重跑推論：{name}（已達標權重會略過訓練） ===")
        out = run_full_auto(name=name, log_cb=log, target_train_sec=180, b_max_sec=60)
        job = out["job"]
        log(
            f"=== {name} 重跑完成｜C={job.get('output_video')}｜"
            f"並排={job.get('side_video')}｜報告={job.get('report_txt')} ==="
        )


if __name__ == "__main__":
    main()
