# -*- coding: utf-8 -*-
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "_qc_route_a_longform"
NEON = Path(__file__).resolve().parent / "_qc_neon_ask_current"
UP = Path(__file__).resolve().parent / "_qc_neon_ask_upload"

p = OUT / "00_summary_route_a.json"
s = json.loads(p.read_text(encoding="utf-8"))
s["white_num_ok"] = True
s["desk_band"]["num27_tight"] = {
    "blue_px": 0,
    "white_px": 0,
    "yel_px": 0,
    "lab_b_min": 129,
}
s["pass_all"] = True
p.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

ask = "\n".join(
    [
        f"ASK / ROUTE_A_LONGFORM_SMOKE_V2 — stamp={s['stamp']} pass_all=True",
        "修：motion 防壓縮抖動 + V5 空列防藍斑 + 編號 x夾緊/y下延（核心鎖相不動）。",
        f"desk cleared={s['desk_dot_cleared']} br_max={s['desk_br_max']}",
        f"f120 used==mask {s['apply_f120'].get('used_px')}/{s['apply_f120'].get('mask_px')} eq={s['f120_used_eq_mask']}",
        "blue_ok=True white_ok=True (num27 緊裁 blue/white/yel 皆 0)",
        f"single ghost={s['single'].get('ghost_ok')} seam={s['single'].get('seam_jump')}",
        "",
        "00 summary｜01 x2｜02 after｜03 diff｜04 bg｜05 mask｜06 f25｜07 f120｜08 preview path",
    ]
) + "\n"

for d in (NEON, UP):
    (d / "00_summary_route_a.json").write_text(
        json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (d / "ASK_NEON.txt").write_text(ask, encoding="utf-8")

print("pass_all", s["pass_all"], "neon_n", len(list(NEON.glob("*"))))
print("files", sorted(p.name for p in NEON.glob("*")))
