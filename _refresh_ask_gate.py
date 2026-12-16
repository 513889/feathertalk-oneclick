from pathlib import Path
import json

p = Path(__file__).resolve().parent / "_qc_neon_ask_current" / "summary.json"
s = json.loads(p.read_text(encoding="utf-8"))
lines = [
    "ASK / GATE+ROI — fix243 外層包裝重驗",
    "rule=universal_20261207_fix243_frozen + active_roi_gate",
    f"h_trim_ok(perp)={s['h_trim_ok_count']}/{s['ok_n']}",
    f"d_bot_near_cap={s['d_bot_near_cap_count']}/{s['ok_n']}",
    "",
    "監控：d_bot/s>=15.2 近上限；h_perp/s in [6.5,13]。",
    "外層：Active ROI 去黑邊 + Catalog-A 閘門；fix243 核心凍結。",
    "",
]
for r in s["rows"]:
    lines.append(
        f"- {r['teacher']} route={r.get('route')} aniso={r.get('aniso')} "
        f"d_bot/s={r.get('d_bot_off_over_s')} fb={r.get('used_fallback')} "
        f"h_perp/s={r.get('h_perp_over_s')} h_ok={r.get('h_trim_ok')} yel={r.get('left_yel')}"
    )
out = Path(__file__).resolve().parent / "_qc_neon_ask_current" / "ASK_NEON.txt"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ask updated:", out)
