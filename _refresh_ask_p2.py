from pathlib import Path
import json

s = json.loads(Path("_qc_wall_p2/summary.json").read_text(encoding="utf-8"))
lines = [
    "ASK / WALL_P2_PHASELOCK — d>0 普遍規則落地重驗",
    "d<=0 凍結；P1 保留；P2=雙翼暗溝+透視整數條+鄰近波形+週期消毒",
    "",
]
for r in s["rows"]:
    lines.append(
        f"- {r['teacher']} seam={r['seam_jump']:.3f} ghost={r['ghost_ok']} "
        f"hf={r['hf_x_ratio']:.3f} contrast={r['contrast_ratio']:.3f} "
        f"p_L={r['p_L']} p_R={r['p_R']} n_int={r['n_int']}"
    )
lines += [
    "",
    "圖：06 wei｜10 zhengyuan｜12 gao 木牆x2｜11 zhengyuan after｜13 wei diff",
    "seam 已壓回≤4；ghost 卡在 contrast_ratio（洞內仍偏軟），請目視條寬/暖棕。",
]
Path("_qc_neon_ask_current/ASK_NEON.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ask updated")
