# -*- coding: utf-8 -*-
"""One-shot patch: Neon FAIL three knives into subtitle_robe_rule.py"""
from pathlib import Path

p = Path(__file__).with_name("subtitle_robe_rule.py")
text = p.read_text(encoding="utf-8")

# --- knife1: tight mask ---
start = text.index("def build_subtitle_glyph_mask")
end = text.index("\ndef _letterbox_h")
new_mask = '''def build_subtitle_glyph_mask(bgr: np.ndarray) -> np.ndarray:
    """貼筆畫緊罩：白核＋細描邊；禁膨脹成矩形橫帶。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    black_h = _letterbox_h(gray)
    y1 = h - black_h if black_h > 0 else h
    y0 = int(h * 0.855)
    if y1 - y0 < 12:
        y0 = max(0, y1 - 40)
    bottom = np.zeros((h, w), np.uint8)
    bottom[y0:y1, int(w * 0.14) : int(w * 0.86)] = 255

    white = cv2.inRange(hsv, (0, 0, 175), (180, 80, 255))
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), 1)
    bright = cv2.inRange(gray, 185, 255)
    core = cv2.bitwise_and(cv2.bitwise_or(white, cv2.bitwise_and(bright, edges)), bottom)
    pale = (
        (hsv[:, :, 1] <= 90)
        & (hsv[:, :, 2] >= 120)
        & (hsv[:, :, 2] <= 230)
        & (bottom > 0)
    ).astype(np.uint8) * 255
    pale = cv2.bitwise_and(pale, cv2.dilate(core, np.ones((5, 7), np.uint8), 1))
    core2 = cv2.bitwise_or(core, pale)
    ring = cv2.subtract(cv2.dilate(core2, np.ones((3, 3), np.uint8), 2), core2)
    ring = cv2.bitwise_and(ring, bottom)
    near4 = cv2.dilate(core2, np.ones((3, 3), np.uint8), 2) > 0
    dark_edge = (gray < 45) & (gray > 8) & near4 & (bottom > 0)
    gray_aa = (
        (gray >= 90) & (gray <= 200) & (hsv[:, :, 1] <= 50) & (bottom > 0)
    ).astype(np.uint8) * 255
    aa = cv2.bitwise_and(gray_aa, cv2.dilate(core2, np.ones((3, 3), np.uint8), 1))
    m = cv2.bitwise_or(core2, ring)
    m[dark_edge] = 255
    m = cv2.bitwise_or(m, aa)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, 1)
    m = cv2.dilate(m, k, 1)
    ys, xs = np.where(core2 > 0)
    if ys.size:
        y_bot = h - black_h if black_h > 0 else y1
        yy_ext = min(y_bot, int(ys.max()) + 6)
        xx0 = max(int(w * 0.14), int(xs.min()) - 2)
        xx1 = min(int(w * 0.86), int(xs.max()) + 2)
        if yy_ext > int(ys.max()) and xx1 > xx0:
            sub = m[int(ys.max()) : yy_ext, xx0:xx1]
            col_has = (core2[int(ys.min()) : int(ys.max()) + 1, xx0:xx1] > 0).any(axis=0)
            for i, okc in enumerate(col_has.tolist()):
                if okc:
                    sub[:, i] = 255
            m[int(ys.max()) : yy_ext, xx0:xx1] = sub
    m[: int(h * 0.62), :] = 0
    m[:, : int(w * 0.14)] = 0
    m[:, int(w * 0.86) :] = 0
    if black_h > 0:
        m[h - black_h :, :] = 0
    return m
'''
text = text[:start] + new_mask + text[end:]

# --- knife3: replace column_extend with small inpaint ---
start = text.index("def _column_extend_fill")
end = text.index("\ndef _subtitle_band_roi")
new_col = '''def _column_extend_fill(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """殘洞小半徑 2D inpaint（禁 1D 垂直柱／跨材質左右插值）。"""
    out = bgr.copy()
    m = mask > 0
    if not np.any(m):
        return out
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lb = _letterbox_h(gray)
    h = gray.shape[0]
    y_active = h - lb if lb > 0 else h
    work = bgr.copy()
    if lb > 0 and h > lb + 1:
        work[y_active:] = work[y_active - 1]
    sm = (m.astype(np.uint8) * 255)
    telea = cv2.inpaint(work, sm, 3, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(work, sm, 3, cv2.INPAINT_NS)
    # 同材質偏好：與洞口環帶色差較小者
    dil = cv2.dilate(sm, np.ones((7, 7), np.uint8), 1)
    ring = (dil > 0) & (~m)
    out_u8 = ns.copy()
    if np.count_nonzero(ring) >= 20:
        med = np.median(bgr.astype(np.float32)[ring], axis=0)
        d_ns = np.linalg.norm(ns.astype(np.float32) - med, axis=2)
        d_te = np.linalg.norm(telea.astype(np.float32) - med, axis=2)
        prefer_te = m & (d_te < d_ns - 2.0)
        out_u8[prefer_te] = telea[prefer_te]
    else:
        out_u8[m] = telea[m]
    # 輕水平混合壓殘柱
    blur_h = cv2.blur(out_u8, (5, 1))
    out_u8[m] = (
        0.75 * out_u8[m].astype(np.float32) + 0.25 * blur_h[m].astype(np.float32)
    ).astype(np.uint8)
    if lb > 0:
        out_u8[y_active:] = 0
    return out_u8
'''
text = text[:start] + new_col + text[end:]

# --- knife2: build_clean_band returns valid pixel mask; trust if coverage ---
# Replace pixel_exclude branch trust logic and return valid
old_ret = '''    trust = mode == "clean_frames" and n_clean0 >= 3
    return ref, {
        "ok": True,
        "n": n_used,
        "white_min": white_min,
        "white_max_used": white_max_used,
        "shape": [h, w],
        "n_clean0": n_clean0,
        "ref_mode": mode,
        "trust": trust,
    }'''
# Find has = cnt >= 2 block and strengthen to cnt>=5 nanmedian + valid
old_has = '''        has = cnt >= 2
        for c in range(3):
            mean_c = acc[:, :, c] / np.maximum(cnt, 1.0)
            # 有足夠非字樣本用中位均值；否則保持 nanmedian 排除後結果
            ch = stack[:, :, :, c].copy()
            ch[bad] = np.nan
            with np.errstate(all="ignore"):
                med = np.nanmedian(ch, axis=0)
            fallback = np.where(np.isfinite(med), med, ref[:, :, c].astype(np.float64))
            # All-NaN 列維持原 median；有樣本用均值
            ref[:, :, c] = np.where(has, mean_c, fallback).astype(np.uint8)
        still = band & ((~has) | _tight_sub_exclude_mask(ref))
        if np.any(still):
            sm = (still.astype(np.uint8) * 255)
            ref = _column_extend_fill(ref, sm)
            work = ref.copy()
            lb = _letterbox_h(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY))
            if lb > 0 and work.shape[0] > lb + 1:
                work[-lb:] = work[-(lb + 1)]
            work = cv2.inpaint(work, sm, 4, cv2.INPAINT_TELEA)
            if lb > 0:
                work[-lb:] = 0
            ref = work
        mode = "pixel_exclude_median"
        white_min = int(scored[0][0])
        white_max_used = int(scored[min(4, len(scored) - 1)][0])
        n_used = len(pool)

    trust = mode == "clean_frames" and n_clean0 >= 3
    return ref, {
        "ok": True,
        "n": n_used,
        "white_min": white_min,
        "white_max_used": white_max_used,
        "shape": [h, w],
        "n_clean0": n_clean0,
        "ref_mode": mode,
        "trust": trust,
    }'''
new_has = '''        has = cnt >= 5
        for c in range(3):
            ch = stack[:, :, :, c].copy()
            ch[bad] = np.nan
            with np.errstate(all="ignore"):
                med = np.nanmedian(ch, axis=0)
            fallback = np.where(np.isfinite(med), med, ref[:, :, c].astype(np.float64))
            # 優先 nanmedian（抑殘影）；樣本足夠處用 nanmedian
            ref[:, :, c] = np.where(np.isfinite(med), med, fallback).astype(np.uint8)
        valid_px = has.copy()
        still = band & ((~has) | _tight_sub_exclude_mask(ref))
        if np.any(still):
            sm = (still.astype(np.uint8) * 255)
            ref = _column_extend_fill(ref, sm)
            work = ref.copy()
            lb = _letterbox_h(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY))
            if lb > 0 and work.shape[0] > lb + 1:
                work[-lb:] = work[-(lb + 1)]
            work = cv2.inpaint(work, sm, 3, cv2.INPAINT_TELEA)
            if lb > 0:
                work[-lb:] = 0
            ref = work
        mode = "pixel_exclude_median"
        white_min = int(scored[0][0])
        white_max_used = int(scored[min(4, len(scored) - 1)][0])
        n_used = len(pool)

    if mode == "clean_frames":
        valid_px = np.ones((h, w), bool)
        trust = n_clean0 >= 3
    else:
        trust = bool(np.count_nonzero(valid_px & band) >= 200)
    return ref, {
        "ok": True,
        "n": n_used,
        "white_min": white_min,
        "white_max_used": white_max_used,
        "shape": [h, w],
        "n_clean0": n_clean0,
        "ref_mode": mode,
        "trust": trust,
        "valid_px": int(np.count_nonzero(valid_px & band)) if mode != "clean_frames" else h * w,
        "valid_mask": valid_px,
    }'''
if old_has not in text:
    raise SystemExit("has-block not found")
text = text.replace(old_has, new_has, 1)

# --- erase path: use valid_mask temporal paste; allow dilate 1 ---
old_erase_mid = '''    # 允許修補＝字罩輕外擴；貼底 8–12px 異常灰齒併入罩（刀3）
    allow = cv2.dilate(mask, np.ones((3, 3), np.uint8), 2)'''
new_erase_mid = '''    # 允許修補＝字罩極輕外擴（≤2px）；貼底灰齒併入
    allow = cv2.dilate(mask, np.ones((3, 3), np.uint8), 1)'''
if old_erase_mid not in text:
    raise SystemExit("allow block not found")
text = text.replace(old_erase_mid, new_erase_mid, 1)

old_primary = '''    # 永久字幕通吃主路徑：上緣同材質雙側列延（禁毒化 clean_ref；禁鄰域整罩覆寫）
    col0 = _column_extend_fill(frame, allow)
    out = frame.copy()
    a = allow > 0
    out[a] = col0[a]
    mode = "column_material"

    # 僅當有真實無字幀時才用 clean_ref 羽化（全集數規則：trust gate）
    if _CLEAN_BAND_REF is not None and _CLEAN_BAND_TRUST:
        ref_out = _apply_clean_ref(out, mask, _CLEAN_BAND_REF)
        changed = np.any(ref_out != out, axis=2) & a
        out[changed] = ref_out[changed]
        mode = "clean_ref+column"'''
new_primary = '''    out = frame.copy()
    a = allow > 0
    mode = "spatial_inpaint"

    # 逐像素時間參照：valid 處優先貼 clean_ref（常駐字幕句長差露出的袍底）
    if _CLEAN_BAND_REF is not None and _CLEAN_BAND_TRUST:
        ref_out = _apply_clean_ref(frame, mask, _CLEAN_BAND_REF)
        if _CLEAN_BAND_VALID is not None and _CLEAN_BAND_VALID.shape[:2] == (h, w):
            use = a & _CLEAN_BAND_VALID
        else:
            use = a
        out[use] = ref_out[use]
        mode = "pixel_temporal+inpaint"
        hole = a & (~use if _CLEAN_BAND_VALID is not None else False)
        if np.any(hole):
            filled = _column_extend_fill(out, (hole.astype(np.uint8) * 255))
            out[hole] = filled[hole]
        else:
            # valid 全蓋後仍清殘字
            pass
    else:
        col0 = _column_extend_fill(frame, allow)
        out[a] = col0[a]'''
if old_primary not in text:
    raise SystemExit("primary path not found")
text = text.replace(old_primary, new_primary, 1)

# soften harmonize - keep light only
old_harm = '''def _harmonize_patch(frame: np.ndarray, out: np.ndarray, allow: np.ndarray) -> np.ndarray:
    """列向低頻對齊上方乾淨帶（壓 smear）；保留高頻褶，禁跨材質 ring。"""
    a = allow > 0
    if not np.any(a):
        return out
    res = out.copy()
    gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_o = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.where(a)
    for x in set(xs.tolist()):
        col_ys = ys[xs == x]
        y_top = int(col_ys.min())
        y_a = max(0, y_top - 36)
        y_b = max(0, y_top - 2)
        if y_b <= y_a:
            continue
        above_ok = allow[y_a:y_b, x] == 0
        if np.count_nonzero(above_ok) < 3:
            continue
        med = np.median(frame[y_a:y_b, x][above_ok].astype(np.float32), axis=0)
        g_med = float(np.median(gray_f[y_a:y_b, x][above_ok]))
        for y in col_ys.tolist():
            pix = res[y, x].astype(np.float32)
            g = float(gray_o[y, x])
            # 過亮／過暗離群 → 拉回上方中位；其餘低頻對齊 55%
            if g > g_med + 16 or g < g_med - 18:
                hi = pix - float(np.mean(pix))
                pix = med + np.clip(hi, -12, 12)
            else:
                dlt = np.clip(med - pix, -16, 16)
                pix = pix + dlt * 0.55
            res[y, x] = np.clip(pix, 0, 255).astype(np.uint8)
    return res'''
new_harm = '''def _harmonize_patch(frame: np.ndarray, out: np.ndarray, allow: np.ndarray) -> np.ndarray:
    """僅修過亮／過暗離群；禁整列垂直鎖死造成 barcode。"""
    a = allow > 0
    if not np.any(a):
        return out
    res = out.copy()
    gray_f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_o = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.where(a)
    for x in set(xs.tolist()):
        col_ys = ys[xs == x]
        y_top = int(col_ys.min())
        y_a = max(0, y_top - 28)
        y_b = max(0, y_top - 2)
        if y_b <= y_a:
            continue
        above_ok = allow[y_a:y_b, x] == 0
        if np.count_nonzero(above_ok) < 3:
            continue
        med = np.median(frame[y_a:y_b, x][above_ok].astype(np.float32), axis=0)
        g_med = float(np.median(gray_f[y_a:y_b, x][above_ok]))
        for y in col_ys.tolist():
            g = float(gray_o[y, x])
            if g > g_med + 22 or g < g_med - 24:
                pix = res[y, x].astype(np.float32)
                hi = pix - float(np.mean(pix))
                res[y, x] = np.clip(med + np.clip(hi, -10, 10), 0, 255).astype(np.uint8)
    return res'''
if old_harm not in text:
    raise SystemExit("harmonize not found")
text = text.replace(old_harm, new_harm, 1)

p.write_text(text, encoding="utf-8")
print("patched", p)
