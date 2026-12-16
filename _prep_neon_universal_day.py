# -*- coding: utf-8 -*-
"""≤10 提問包：通吃策略（Catalog-A vs cun）+ 輪廓備援。"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DAY = ROOT / "_qc_universal_day"
NEON = ROOT / "_qc_neon_ask_current"
UPLOAD = ROOT / "_qc_neon_ask_upload"


def ba(a, b, title):
    h = max(a.shape[0], b.shape[0])
    a2 = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    b2 = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    gap = np.full((h, 8, 3), 40, np.uint8)
    row = np.hstack([a2, gap, b2])
    bar = np.full((40, row.shape[1], 3), 18, np.uint8)
    cv2.putText(bar, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def main() -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    probe = json.loads((DAY / "gate_probe.json").read_text(encoding="utf-8"))
    for d in (NEON, UPLOAD):
        d.mkdir(parents=True, exist_ok=True)
        for p in d.glob("*"):
            if p.is_file():
                p.unlink()

    cun = cv2.imread(str(DAY / "cun_mid_f00750.jpg"))
    wei = cv2.imread(str(DAY / "wei_mid_f00750.jpg"))
    gao = cv2.imread(str(DAY / "gao_mid_f00750.jpg"))
    assert cun is not None and wei is not None and gao is not None

    # left third crops for layout contrast
    def left3(im):
        return im[:, : im.shape[1] // 3]

    items = []
    items.append(("01_cun_vs_wei_full.jpg", ba(cun, wei, "cun vs wei FULL mid")))
    items.append(("02_cun_vs_gao_left.jpg", ba(left3(cun), left3(gao), "LEFT third: cun title-card vs gao slat")))
    items.append(("03_cun_mid_full.jpg", cun))
    items.append(("04_wei_mid_full.jpg", wei))
    # keep one Catalog-A longform mid for reference if exists
    a_ref = ROOT / "_batch_catalog_a_longform" / "wei" / "qc_f00750_ba.jpg"
    if a_ref.exists():
        items.append(("05_wei_catalogA_done_ba.jpg", cv2.imread(str(a_ref))))

    summary = {
        "rule": "UNIVERSAL_ALL_EPISODES_STRATEGY",
        "stamp": stamp,
        "goal": "今天建立所有集數通用性規則（本機現有 5 師 A_carrier）",
        "catalog_a": {
            "teachers": ["gao", "wei", "zhengdun", "zhengyuan"],
            "status": "PASS longform done",
            "scene": "左斜頂＋垂直木格柵牆＋米白天花對比",
            "bg_same_family": True,
            "note": "同一棚景家族，構圖略異但規則通吃已驗證",
        },
        "non_catalog_a": {
            "teachers": ["cun"],
            "status": "gate skip; need Route B or Catalog-B",
            "scene": "圓月洞門＋書櫃＋左側直式標題卡（非格柵牆）",
            "ceil_contrast": 0.0,
            "aniso": 1.7,
        },
        "gate_probe": probe,
        "options": [
            "A_keep: Catalog-A 凍結 mask-only（已通吃四師）",
            "B_new_catalog: 為 cun 類標題卡新建 Catalog-B mask-only（優先嘗試）",
            "C_cutout_contour: 人像輪廓＋乾淨背景板／重繪（使用者提出；B 失敗備援）",
            "Hybrid: 閘門分類 → A/B mask-only 優先 → fail 才 C",
        ],
        "ask_neon": [
            "選最有效通吃架構（建議 Hybrid）",
            "cun 今天先走 Catalog-B 還是直接 cutout 輪廓？",
            "PASS 標準：左標題字消失、人不破邊、字幕可另議",
        ],
    }
    ask = "\n".join(
        [
            f"ASK / UNIVERSAL_ALL_EPISODES — stamp={stamp}",
            "使用者外出；你與執行代理自治。目標：今天把所有集數通用性規則建立起來。",
            "",
            "現況：",
            "- Catalog-A（格柵牆）四師長片已 PASS，規則凍結。",
            "- cun 閘門 is_cat_a=False（ceil_contrast=0, aniso≈1.7）：圓月洞門＋左側標題卡，背景與四師不同。",
            "",
            "問題請決：",
            "1) 通吃架構選哪個？建議 Hybrid：場景分類→各 Catalog mask-only→失敗才人像輪廓/cutout。",
            "2) cun 今天先做 Catalog-B（標題卡擦字）還是直接輪廓法？",
            "3) 「所有集數通吃」定義：本機 5 師 A_carrier 全過閘＋可量產；不是改 V5 核心。",
            "",
            "請回：選案 + 今日步驟（≤5 步）+ PASS 門檻。檔≤10。",
        ]
    ) + "\n"

    (DAY / "00_strategy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pack = [
        ("00_strategy_summary.json", (DAY / "00_strategy_summary.json").read_bytes()),
        ("ASK_NEON.txt", ask.encode("utf-8")),
    ]
    for name, img in items:
        if img is None:
            continue
        p = DAY / name
        cv2.imwrite(str(p), img)
        pack.append((name, p.read_bytes()))

    assert len(pack) <= 10, len(pack)
    for d in (NEON, UPLOAD):
        for name, data in pack:
            (d / name).write_bytes(data)

    print(json.dumps({"stamp": stamp, "neon_n": len(pack), "files": [n for n, _ in pack]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
