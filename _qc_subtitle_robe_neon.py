# -*- coding: utf-8 -*-
"""字幕／袍 V2 專驗：每師必抽有字幀＋乾淨袍底參照；送 Neon。"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

import cutout_bg_rebuild as m
import subtitle_robe_rule as sr

importlib.reload(sr)
importlib.reload(m)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_qc_sub_robe_day"
NEON = ROOT / "_qc_neon_ask_current"
UPLOAD = ROOT / "_qc_neon_ask_upload"

CASES = [
    ("gao", ROOT / "teachers" / "gao" / "A_carrier.mp4"),
    ("wei", ROOT / "teachers" / "wei" / "A_carrier.mp4"),
    ("cun", ROOT / "teachers" / "cun" / "A_carrier.mp4"),
    ("zhengdun", ROOT / "teachers" / "正墩老師" / "A_carrier.mp4"),
    ("zhengyuan", ROOT / "teachers" / "正源老師" / "A_carrier.mp4"),
]


def sub_crop(fr):
    H, W = fr.shape[:2]
    return fr[int(0.82 * H) : min(H, int(0.98 * H)), int(0.14 * W) : int(0.86 * W)]


def white_in_mask(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = mask > 0
    if not np.any(m):
        return 0
    return int(np.count_nonzero((hsv[:, :, 1] <= 80) & (hsv[:, :, 2] >= 175) & m))


def dark_in_mask(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = mask > 0
    if not np.any(m):
        return 0
    return int(np.count_nonzero((g < 25) & m))


def find_subtitle_frame(path: Path, *, min_white: int = 5000) -> tuple[int, np.ndarray] | None:
    """優先抽跨袍長字幕幀；粗估白像素後再正式 mask（避免每幀跑標題擦除）。"""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, n // 40)
    candidates = list(range(0, max(1, n), step))[:40]
    ranked: list[tuple[int, int, np.ndarray]] = []
    for fi in candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        H, W = fr.shape[:2]
        band = fr[int(0.85 * H) : int(0.97 * H), int(0.18 * W) : int(0.82 * W)]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        rough = int(cv2.countNonZero(cv2.inRange(hsv, (0, 0, 175), (180, 70, 255))))
        if rough < 800:
            continue
        mask = sr.build_subtitle_glyph_mask(fr)
        wb = white_in_mask(fr, mask)
        if wb >= 800 and int(cv2.countNonZero(mask)) > 200:
            ranked.append((wb, fi, fr.copy()))
    cap.release()
    if not ranked:
        return None
    ranked.sort(key=lambda t: t[0], reverse=True)
    for wb, fi, fr in ranked:
        if wb >= min_white:
            return fi, fr
    return ranked[0][1], ranked[0][2]


def ba(a, b, title):
    h = max(a.shape[0], b.shape[0])
    a2 = cv2.resize(a, (max(1, int(a.shape[1] * h / max(1, a.shape[0]))), h))
    b2 = cv2.resize(b, (max(1, int(b.shape[1] * h / max(1, b.shape[0]))), h))
    gap = np.full((h, 6, 3), 40, np.uint8)
    row = np.hstack([a2, gap, b2])
    bar = np.full((34, row.shape[1], 3), 18, np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def main():
    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows = []
    for i, (tag, path) in enumerate(CASES, start=1):
        hit = find_subtitle_frame(path)
        if hit is None:
            rows.append({"teacher": tag, "ok": False, "reason": "no_subtitle_frame"})
            print(tag, "NO_SUB_FRAME")
            continue
        fi, fr = hit
        ref, ref_info = sr.build_clean_band_from_video(path, max_samples=24, step=10)
        valid = ref_info.pop("valid_mask", None)
        sr.set_clean_band_ref(ref, trust=bool(ref_info.get("trust")), valid=valid)
        # 標題擦除後還原底帶，避免上游先糊字幕；左圖對比用還原後有字幀
        title_raw, meta_t = m.erase_text_lock_original(fr, subtitle_robe=False)
        title_only = sr.restore_bottom_band_from_original(title_raw, fr)
        er, meta_sr = sr.apply_after_title_erase(title_raw, original=fr)
        mask = sr.build_subtitle_glyph_mask(title_only)
        wb = white_in_mask(title_only, mask)
        wr = white_in_mask(er, mask)
        db = dark_in_mask(title_only, mask)
        dr = dark_in_mask(er, mask)
        # MAD：字罩外（含羽化外）不得動——抓地磚／袖外溢塗
        allow = cv2.dilate(mask, np.ones((5, 5), np.uint8), 2)
        outside = allow == 0
        mad = float(
            np.mean(np.abs(er.astype(np.int16) - title_only.astype(np.int16))[outside])
        )
        # 刀3：smear 改相對未動原圖的額外漂移（真袍自然色差不再當死線）
        ys, xs = np.where(mask > 0)
        smear = 0.0
        smear_nonA = 0.0
        smear_excess = 0.0
        patch_mismatch = 0.0
        charcoal_ratio = 0.0
        H, W = fr.shape[:2]
        gray_er = cv2.cvtColor(er, cv2.COLOR_BGR2GRAY)
        chroma_er = er.max(axis=2).astype(np.int16) - er.min(axis=2).astype(np.int16)
        lb = sr._letterbox_h(gray_er)
        y_active = H - lb if lb > 0 else H
        if ys.size:
            y0 = max(0, int(ys.min()) - 30)
            y1 = max(0, int(ys.min()) - 4)
            x0z, x1z = int(xs.min()), int(xs.max()) + 1
            zy0, zy1 = int(ys.min()), int(ys.max()) + 1
            ya0c = max(0, int(ys.min()) - 40)
            ya1c = max(0, int(ys.min()) - 2)
            gray_t = cv2.cvtColor(title_only, cv2.COLOR_BGR2GRAY).astype(np.float32)
            col_above = sr._column_above_floor(
                gray_t, ya0c, ya1c, x0z, x1z, smooth=29
            )
            cf_map = np.repeat(col_above[np.newaxis, :], H, axis=0)
            bright_col = np.isfinite(cf_map) & (cf_map >= 28)
            # 亮欄才評 smear／patch／炭殘（暗袖／椅縫不進閘）
            if y1 > y0:
                above_m = bright_col[y0:y1, x0z:x1z]
                zone_m = bright_col[zy0:zy1, x0z:x1z]
                above = title_only[y0:y1, x0z:x1z]
                zone = er[zy0:zy1, x0z:x1z]
                if np.count_nonzero(above_m) >= 40 and np.count_nonzero(zone_m) >= 40:
                    med_above = np.median(above[above_m].reshape(-1, 3), axis=0).astype(np.float32)
                    smear = float(
                        np.linalg.norm(
                            med_above - np.median(zone[zone_m].reshape(-1, 3), axis=0).astype(np.float32)
                        )
                    )
                zone_full = np.zeros((H, W), bool)
                zone_full[zy0:zy1, x0z:x1z] = True
                nonA = zone_full & (allow == 0) & bright_col & (np.arange(H)[:, None] < y_active)
                if np.count_nonzero(nonA) >= 40 and np.count_nonzero(above_m) >= 40:
                    smear_nonA = float(
                        np.linalg.norm(
                            np.median(above[above_m].reshape(-1, 3), axis=0).astype(np.float32)
                            - np.median(title_only[nonA].reshape(-1, 3), axis=0).astype(np.float32)
                        )
                    )
                smear_excess = max(0.0, smear - smear_nonA)
                core_m = (mask > 0) & bright_col
                if np.count_nonzero(core_m) >= 40 and np.count_nonzero(above_m) >= 40:
                    patch_mismatch = float(
                        np.linalg.norm(
                            np.median(er[core_m].reshape(-1, 3), axis=0).astype(np.float32)
                            - np.median(above[above_m].reshape(-1, 3), axis=0).astype(np.float32)
                        )
                    )
                    patch_mismatch = max(0.0, patch_mismatch - smear_nonA)
            # 炭殘：亮欄＋避開貼底 letterbox 過渡帶
            y_hi = max(0, y_active - 12) if lb > 0 else H
            robe = (
                (cv2.dilate(mask, np.ones((5, 5), np.uint8), 1) > 0)
                & bright_col
                & (np.arange(H)[:, None] < y_hi)
            )
            if np.count_nonzero(robe) > 0:
                # 對齊 Neon：只計字腔級真黑炭塊；暗袖／暗木（灰階常 45–70）不算
                cand = (
                    robe
                    & (gray_er < cf_map - 28)
                    & (chroma_er <= 12)
                    & (gray_er < 42)
                ).astype(np.uint8) * 255
                nlab, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
                area_min = max(25, int(round(80 * (H / 1080.0) ** 2)))
                keep_c = np.zeros_like(cand)
                for li in range(1, nlab):
                    if int(stats[li, cv2.CC_STAT_AREA]) >= area_min:
                        keep_c[labels == li] = 255
                charcoal_ratio = float(
                    cv2.countNonZero(keep_c) / max(1, int(np.count_nonzero(robe)))
                )
        # 灰齒梯度：罩內梯度不得遠高於上方乾淨帶（防 white=0 假過關）
        grad_ratio = 0.0
        if ys.size:
            y0g = max(0, int(ys.min()) - 28)
            y1g = max(0, int(ys.min()) - 4)
            if y1g > y0g:
                above_g = cv2.Laplacian(
                    cv2.cvtColor(title_only[y0g:y1g, int(xs.min()) : int(xs.max()) + 1], cv2.COLOR_BGR2GRAY),
                    cv2.CV_32F,
                )
                zone_g = cv2.Laplacian(
                    cv2.cvtColor(er[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1], cv2.COLOR_BGR2GRAY),
                    cv2.CV_32F,
                )
                a_e = float(np.mean(np.abs(above_g))) + 1e-3
                z_e = float(np.mean(np.abs(zone_g)))
                grad_ratio = z_e / a_e
        ok = (
            wr <= max(30, int(0.03 * max(1, wb)))
            and mad < 0.05
            and dr <= db + max(200, int(0.65 * wb) + 300)
            and smear_excess < 10.0
            and patch_mismatch < 15.0
            and charcoal_ratio < 0.10
            and grad_ratio < 2.4
        )
        cv2.imwrite(
            str(OUT / f"{i:02d}_{tag}_sub_ba.jpg"),
            ba(
                sub_crop(title_only),
                sub_crop(er),
                f"{tag} f{fi} {wb}->{wr} dark{db}->{dr} sx={smear_excess:.1f} pm={patch_mismatch:.1f}",
            ),
        )
        full = ba(
            cv2.resize(fr, (0, 0), fx=0.42, fy=0.42),
            cv2.resize(er, (0, 0), fx=0.42, fy=0.42),
            f"{tag} FULL f{fi} mode={meta_sr.get('mode')}",
        )
        cv2.imwrite(str(OUT / f"{i:02d}_{tag}_full_ba.jpg"), full)
        rows.append({
            "teacher": tag,
            "frame": fi,
            "route": meta_t.get("route"),
            "ref": ref_info,
            "sub_mask_px": int(cv2.countNonZero(mask)),
            "white_before": wb,
            "white_after": wr,
            "dark_before": db,
            "dark_after": dr,
            "mad_outside": mad,
            "smear_score": round(smear, 2),
            "smear_nonA": round(smear_nonA, 2),
            "smear_excess": round(smear_excess, 2),
            "patch_mismatch": round(patch_mismatch, 2),
            "charcoal_ratio": round(charcoal_ratio, 4),
            "grad_ratio": round(grad_ratio, 2),
            "mode": meta_sr.get("mode"),
            "ok": ok,
        })
        print(tag, {k: rows[-1][k] for k in ("teacher", "frame", "white_after", "dark_after", "smear_excess", "patch_mismatch", "charcoal_ratio", "ok")})
        sr.set_clean_band_ref(None)

    pass_all = all(r.get("ok") for r in rows) and len(rows) == 5
    summary = {
        "rule": "SUBTITLE_ROBE_V2",
        "stamp": stamp,
        "pass_all": pass_all,
        "rows": rows,
        "neon_fail_fix": "clean_ref + column_extend + no letterbox + gray AA + must-have-sub frames",
    }
    (OUT / "00_sub_robe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ask = "\n".join([
        f"ASK / SUBTITLE_ROBE_V2 — stamp={stamp} pass_all={pass_all}",
        "全集數規則：永久字幕禁毒化 clean_ref；主路徑＝左右同材質水平插值＋上緣亮度對齊＋TELEA 備援。",
        "trust gate：僅 n_clean0>=3 才貼 clean_ref。letterbox=y_active 純黑；羽化硬核不混回白字。",
        "請目視 01–05 *_sub_ba：無灰齒、無橫霧帶、無垂直 barcode、無袖口黑洞、袍褶可接。",
        "回 PASS/CONDITIONAL/FAIL（非 PASS 最多三刀）。",
    ]) + "\n"
    for d in (NEON, UPLOAD):
        d.mkdir(parents=True, exist_ok=True)
        for p in d.glob("*"):
            if p.is_file():
                p.unlink()
    pack = [
        ("00_sub_robe_summary.json", (OUT / "00_sub_robe_summary.json").read_bytes()),
        ("ASK_NEON.txt", ask.encode("utf-8")),
    ]
    for i, (tag, _) in enumerate(CASES, start=1):
        p = OUT / f"{i:02d}_{tag}_sub_ba.jpg"
        if p.exists():
            pack.append((p.name, p.read_bytes()))
    # wei + cun full
    for name in ("02_wei_full_ba.jpg", "03_cun_full_ba.jpg"):
        p = OUT / name
        if p.exists() and len(pack) < 10:
            pack.append((name.replace("02_", "06_").replace("03_", "07_"), p.read_bytes()))
    for d in (NEON, UPLOAD):
        for name, data in pack:
            (d / name).write_bytes(data)
    print(json.dumps({"stamp": stamp, "pass_all": pass_all, "neon_n": len(pack)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
