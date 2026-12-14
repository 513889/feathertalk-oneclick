# -*- coding: utf-8 -*-
"""普遍去字規則（Gemini 2026-12-07 + fix2）：

三區自估（斜框精修）+ 自適應字罩 + 同欄優先 + 寬洞整欄相位搬移/std gain。
硬限制：只改 mask 內；final=where(mask>0, repaired, frame)；s=W/1280。
"""
from __future__ import annotations

import cv2
import numpy as np

from newpath_ceil import apply_newpath

_LAST_GEO_META: dict | None = None
_LAST_WALL_P2_INFO: list[dict] = []


def odd(v: float, min_val: int = 3) -> int:
    n = max(min_val, int(round(v)))
    return n if n % 2 == 1 else n + 1


def _nanmed(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.median(a))


def coarse_pre_text_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab_b = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 2]
    yellow = (
        (hsv[:, :, 0] >= 12)
        & (hsv[:, :, 0] <= 45)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 110)
        & (lab_b >= 145)
    )
    white = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 165)
    m = (yellow | white).astype(np.uint8) * 255
    s = frame.shape[1] / 1280.0
    return cv2.dilate(m, np.ones((odd(7 * s), odd(7 * s)), np.uint8), iterations=1) > 0


def estimate_three_regions(frame: np.ndarray, *, use_last_fallback: bool = True):
    """估 wall / ceiling_smooth / trim_band / desk；斜框次像素精修。"""
    global _LAST_GEO_META
    h, w = frame.shape[:2]
    s = w / 1280.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pre_text = coarse_pre_text_mask(frame)
    valid = ~pre_text

    x_min, x_max = int(0.10 * w), int(0.32 * w)
    ym1, ym2 = int(0.35 * h), int(0.70 * h)
    gx_abs = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    col_v = np.full(w, np.nan, dtype=np.float32)
    col_gx = np.full(w, np.nan, dtype=np.float32)
    for x in range(x_min, x_max):
        ok = valid[ym1:ym2, x]
        if np.count_nonzero(ok) > 0.3 * (ym2 - ym1):
            col_v[x] = np.median(gray[ym1:ym2, x][ok])
            col_gx[x] = np.median(gx_abs[ym1:ym2, x][ok])

    win = max(6, int(round(18 * s)))
    x_right = int(round(0.185 * w))
    v_vals = col_v[x_min:x_max]
    if np.isfinite(v_vals).sum() > 20:
        v_dark_thr = float(np.nanpercentile(v_vals[np.isfinite(v_vals)], 18))
        best_score, best_x = -1e9, None
        for x in range(x_min + 2, x_max - win):
            if not np.isfinite(col_v[x]) or col_v[x] > v_dark_thr:
                continue
            right_v = _nanmed(col_v[x + 4 : x + win])
            left_gx = _nanmed(col_gx[max(x_min, x - win) : x])
            right_gx = _nanmed(col_gx[x + 4 : x + win])
            if np.isfinite(right_v) and np.isfinite(left_gx) and np.isfinite(right_gx):
                score = (right_v - col_v[x]) + 1.5 * (left_gx - right_gx)
                if right_v - col_v[x] > 35.0 and score > best_score:
                    best_score, best_x = score, x
        if best_x is not None:
            x_right = int(best_x)

    margin_x = max(3, int(round(6 * s)))
    x_wall_end = max(int(0.08 * w), x_right - margin_x)

    yt1, yt2 = int(0.03 * h), int(0.50 * h)
    k_box = (odd(9 * s), odd(11 * s))
    ex_map = cv2.boxFilter(gx_abs * valid.astype(np.float32), -1, k_box)
    v_smooth = cv2.boxFilter(gray * valid.astype(np.float32), -1, k_box)
    den_map = np.maximum(cv2.boxFilter(valid.astype(np.float32), -1, k_box), 1e-3)
    ex_map /= den_map
    v_smooth /= den_map

    ref_slice = ex_map[int(0.45 * h) : int(0.68 * h), :x_wall_end][
        valid[int(0.45 * h) : int(0.68 * h), :x_wall_end]
    ]
    ex_thr = float(np.percentile(ref_slice, 35)) if ref_slice.size > 50 else 8.0

    pts: list[list[int]] = []
    step_x = max(2, int(round(4 * s)))
    for x in range(int(0.01 * w), x_wall_end, step_x):
        col_ok = valid[yt1:yt2, x]
        if np.count_nonzero(col_ok) < 0.5 * (yt2 - yt1):
            continue
        col_vsm = v_smooth[yt1:yt2, x]
        ok_idx = np.where(col_ok)[0]
        p70 = float(np.percentile(col_vsm[ok_idx], 70)) if ok_idx.size else 255.0
        is_wall_like = (ex_map[yt1:yt2, x] >= ex_thr) & (col_vsm < p70)
        run_len = max(6, int(round(14 * s)))
        for dy in range(0, len(is_wall_like) - run_len):
            if np.mean(is_wall_like[dy : dy + run_len]) >= 0.75:
                pts.append([x, yt1 + dy])
                break

    a_slope = (0.34 * h - 0.06 * h) / max(x_wall_end, 1)
    b_inter = 0.06 * h
    if len(pts) >= 8:
        pts_arr = np.array(pts, dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(float(vx)) > 1e-4:
            cand_a = float(vy / vx)
            cand_b = float(y0 - cand_a * x0)
            if 0.25 <= cand_a <= 2.2 and -0.05 * h <= cand_b <= 0.28 * h:
                a_slope, b_inter = cand_a, cand_b
            elif use_last_fallback and _LAST_GEO_META is not None:
                a_slope = float(_LAST_GEO_META.get("a_slope", a_slope))
                b_inter = float(_LAST_GEO_META.get("b_inter", b_inter))

    # --- 斜頂木線腳次像素精修 ---
    band_r = max(8, int(round(16 * s)))
    trim_pts: list[list[int]] = []
    trim_ths: list[int] = []
    for x in range(int(0.02 * w), x_wall_end, max(2, int(round(3 * s)))):
        yc = int(round(a_slope * x + b_inter))
        y0b, y1b = max(0, yc - band_r), min(h, yc + band_r)
        if y1b - y0b < 6 or np.any(pre_text[y0b:y1b, x]):
            continue
        col = gray[y0b:y1b, x]
        idx_min = int(np.argmin(col))
        y_min = y0b + idx_min
        y_above = max(0, y_min - max(5, int(round(8 * s))))
        if gray[y_above, x] - col[idx_min] > 16.0:
            trim_pts.append([x, y_min])
            # 含多層線腳暗帶（+28），不全只算最深核心
            trim_ths.append(int(np.count_nonzero(col <= col[idx_min] + 28.0)))

    trim_half = max(5, int(round(8 * s)))
    if len(trim_pts) >= 8:
        vx, vy, x0, y0 = cv2.fitLine(
            np.array(trim_pts, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).flatten()
        if abs(float(vx)) > 1e-4 and 0.25 <= float(vy / vx) <= 2.2:
            a_slope = float(vy / vx)
            b_inter = float(y0 - a_slope * x0)
            # Gemini fix90：沿法向量暗帶跨度估 trim_half（夾到 10s~28s）
            yy_i, xx_i = np.indices((h, w), dtype=np.float32)
            d_sg = yy_i - (a_slope * xx_i + b_inter)
            lab_e = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            near = (xx_i < x_wall_end) & (np.abs(d_sg) <= 45.0 * s) & (~pre_text)
            # 暫用「非亮天花」：L 低於近線腳區 p45
            if np.any(near):
                l_thr = float(np.percentile(lab_e[near, 0], 45))
                dark_m = near & (lab_e[:, :, 0] <= l_thr)
                widths = []
                xs_d = np.where(np.any(dark_m, axis=0))[0]
                step = max(1, int(round(4 * s)))
                for x in xs_d[::step]:
                    ds = d_sg[dark_m[:, x], x]
                    if ds.size >= 2:
                        widths.append(float(np.percentile(ds, 90) - np.percentile(ds, 10)))
                if widths:
                    est_half = float(
                        np.clip(np.median(widths) * 0.55, max(8.0, 10.0 * s), 28.0 * s)
                    )
                    trim_half = max(int(round(est_half)), int(round(0.50 * float(np.median(trim_ths)))))
                else:
                    trim_half = max(5, int(round(max(8 * s, 0.50 * float(np.median(trim_ths))))))
            else:
                trim_half = max(5, int(round(max(8 * s, 0.50 * float(np.median(trim_ths))))))

    # NEWPATH3 上游：暗谷中線 (a_c,b_c) → 底緣 b_bot（沿 d=const 木條振盪能量）
    a_c, b_c = float(a_slope), float(b_inter)
    H_u, W_u = h, w
    s_u = s
    lab_L_u = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    x_u0 = max(2, int(round(0.015 * W_u)))
    x_u1 = max(x_u0 + 10, int(x_wall_end) - max(2, int(round(3 * s_u))))
    xs_u = np.arange(x_u0, x_u1, dtype=np.float32)
    step_d = max(0.5, 0.5 * s_u)
    d_grid_u = np.arange(
        -14.0 * s_u, 22.0 * s_u + 0.5 * step_d, step_d, dtype=np.float32
    )
    ys_u = (a_c * xs_u + b_c)[None, :] + d_grid_u[:, None]
    map_xu = np.broadcast_to(xs_u[None, :], ys_u.shape).astype(np.float32).copy()
    map_yu = ys_u.astype(np.float32)
    rect_L = cv2.remap(
        lab_L_u, map_xu, map_yu, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    in_img = (map_yu >= 1.0) & (map_yu < H_u - 2.0)
    rect_cln = in_img & (
        cv2.remap(
            (~pre_text).astype(np.uint8),
            map_xu,
            map_yu,
            cv2.INTER_NEAREST,
            borderValue=0,
        )
        > 0
    )
    kw_u = max(7, int(round(17 * s_u)) | 1)
    vf = rect_cln.astype(np.float32)
    low_x = cv2.boxFilter(rect_L * vf, -1, (kw_u, 1), normalize=False) / np.maximum(
        cv2.boxFilter(vf, -1, (kw_u, 1), normalize=False), 1e-3
    )
    hp_x = np.where(rect_cln, np.abs(rect_L - low_x), np.nan)
    L_nan = np.where(rect_cln, rect_L, np.nan)
    with np.errstate(all="ignore"):
        slat_e = np.nanmedian(hp_x, axis=1)
        med_L = np.nanmedian(L_nan, axis=1)
    wall_band = (
        (d_grid_u >= 11.0 * s_u)
        & (d_grid_u <= 20.0 * s_u)
        & np.isfinite(slat_e)
    )
    trim_band_u = (
        (d_grid_u >= -4.0 * s_u)
        & (d_grid_u <= 4.0 * s_u)
        & np.isfinite(slat_e)
        & np.isfinite(med_L)
    )
    wall_ref = float(np.nanmedian(slat_e[wall_band])) if np.any(wall_band) else 6.0
    trim_floor = (
        float(np.nanpercentile(slat_e[trim_band_u], 25))
        if np.any(trim_band_u)
        else 1.0
    )
    e_thr = max(
        trim_floor + 1.2, trim_floor + 0.32 * max(wall_ref - trim_floor, 2.0)
    )
    e_hold = max(
        trim_floor + 1.6, trim_floor + 0.42 * max(wall_ref - trim_floor, 2.0)
    )
    dark_idxs = np.where(trim_band_u)[0]
    k_dk = (
        int(dark_idxs[int(np.nanargmin(med_L[dark_idxs]))])
        if dark_idxs.size
        else int(np.argmin(np.abs(d_grid_u)))
    )
    hold_n = max(3, int(round(3.0 * s_u / step_d)))
    d_bot_off = 5.5 * s_u
    found_bot = False
    for k in range(k_dk + 1, len(d_grid_u) - hold_n):
        if not np.isfinite(slat_e[k]):
            continue
        if slat_e[k] >= e_thr and float(
            np.nanmedian(slat_e[k : k + hold_n])
        ) >= e_hold:
            if (
                k > 0
                and np.isfinite(slat_e[k - 1])
                and slat_e[k] > slat_e[k - 1]
            ):
                frac = float(
                    np.clip(
                        (e_thr - slat_e[k - 1]) / (slat_e[k] - slat_e[k - 1]),
                        0.0,
                        1.0,
                    )
                )
                d_bot_off = float(d_grid_u[k - 1] + frac * step_d)
            else:
                d_bot_off = float(d_grid_u[k])
            found_bot = True
            break
    d_bot_off = float(np.clip(d_bot_off, 0.5 * s_u, 16.0 * s_u))
    b_inter = float(b_c + d_bot_off)
    a_slope = a_c
    used_fallback = not found_bot
    print(
        f"[UPSTREAM_BBOT] d_bot_off={d_bot_off:.2f}px b_bot={b_inter:.2f} "
        f"fallback={used_fallback}"
    )

    yd1, yd2 = int(0.60 * h), int(0.88 * h)
    gy_abs = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    x_d1, x_d2 = int(0.25 * x_wall_end), x_wall_end
    row_ex = np.zeros(yd2 - yd1, dtype=np.float32)
    row_ey = np.zeros(yd2 - yd1, dtype=np.float32)
    for i, y in enumerate(range(yd1, yd2)):
        ok = valid[y, x_d1:x_d2]
        if np.count_nonzero(ok) > 10:
            row_ex[i] = float(np.median(gx_abs[y, x_d1:x_d2][ok]))
            row_ey[i] = float(np.median(gy_abs[y, x_d1:x_d2][ok]))

    y_desk = int(round(0.755 * h))
    wall_ex_med = (
        float(np.percentile(row_ex[: max(10, int(0.35 * len(row_ex)))], 60))
        if len(row_ex) > 15
        else 10.0
    )
    k_span = max(5, int(round(10 * s)))
    best_desk_score, best_y = -1e9, None
    for i in range(k_span, len(row_ex) - k_span):
        above_ex = float(np.mean(row_ex[i - k_span : i]))
        below_ex = float(np.mean(row_ex[i : i + k_span]))
        if above_ex > 0.6 * wall_ex_med and below_ex < 0.55 * above_ex:
            score = (above_ex - below_ex) + 1.2 * row_ey[i]
            if score > best_desk_score:
                best_desk_score, best_y = score, yd1 + i
    if best_y is not None:
        y_desk = int(best_y)

    yy, xx = np.indices((h, w))
    margin_bot = max(4, int(round(6 * s)))
    y_trim = a_slope * xx + b_inter

    # NEWPATH：b 已是底緣；wall 與 d<=0 零縫互補（不再扣 trim_half 死帶）
    trim_half_geo = int(max(3, min(trim_half, round(7 * s))))
    ceiling_smooth = (xx < x_right) & (yy < y_trim)
    trim_band = (xx < x_right) & (yy <= y_trim) & (yy >= (y_trim - 2.0 * trim_half))
    wall_region = (xx < x_wall_end) & (yy > y_trim) & (yy < (y_desk - margin_bot))
    desk_band = (xx < x_right) & (yy >= (y_desk - margin_bot))
    ceiling_band = ceiling_smooth | trim_band

    meta = {
        "x_right": int(x_right),
        "x_wall_end": int(x_wall_end),
        "a_slope": float(a_slope),
        "b_inter": float(b_inter),
        "y_desk": int(y_desk),
        "trim_half": int(trim_half),
        "trim_half_geo": int(trim_half_geo),
        "trim_band": trim_band,
        "ceiling_smooth": ceiling_smooth,
        "d_bot_off": float(d_bot_off),
        "used_fallback": bool(used_fallback),
    }
    _LAST_GEO_META = {k: v for k, v in meta.items() if k not in ("trim_band", "ceiling_smooth")}
    return wall_region, ceiling_band, desk_band, meta


def estimate_text_masks_adaptive(frame: np.ndarray, meta: dict):
    h, w = frame.shape[:2]
    s = w / 1280.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab_b = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    lx2 = min(w, int(meta["x_right"] + 4 * s))
    ly1, ly2 = int(0.05 * h), int(0.86 * h)
    sub_hsv = hsv[ly1:ly2, :lx2]
    sub_b = lab_b[ly1:ly2, :lx2]
    sub_g = gray[ly1:ly2, :lx2]

    b_med = float(np.median(sub_b))
    b_mad = float(np.median(np.abs(sub_b - b_med))) + 1.0
    v_p75 = float(np.percentile(sub_hsv[:, :, 2], 75))
    s_p50 = float(np.percentile(sub_hsv[:, :, 1], 50))

    yellow_core = (
        (sub_b >= max(140.0, b_med + 2.6 * b_mad))
        & (sub_hsv[:, :, 0] >= 12)
        & (sub_hsv[:, :, 0] <= 45)
        & (sub_hsv[:, :, 1] >= max(50, int(s_p50 + 12)))
        & (sub_hsv[:, :, 2] >= max(95, int(v_p75 + 8)))
    )

    # 左題右界：黃字外接框 + 16s，且不超過 x_wall_end（避開椅牛角／香爐）
    x_wall_end = int(meta.get("x_wall_end", lx2))
    yel_right_gate = int(0.10 * w)
    yel_xmin = int(0.08 * w)
    yel_xmax = yel_right_gate
    if np.any(yellow_core):
        xs_y = np.where(yellow_core)[1]
        yel_xmin = int(xs_y.min())
        yel_xmax = int(xs_y.max())
        yel_right_gate = yel_xmax + int(round(16 * s))
        new_lx2 = min(lx2, x_wall_end, max(int(0.08 * w), yel_right_gate))
        if new_lx2 != lx2:
            lx2 = new_lx2
            sub_hsv = hsv[ly1:ly2, :lx2]
            sub_b = lab_b[ly1:ly2, :lx2]
            sub_g = gray[ly1:ly2, :lx2]
            yellow_core = (
                (sub_b >= max(140.0, b_med + 2.6 * b_mad))
                & (sub_hsv[:, :, 0] >= 12)
                & (sub_hsv[:, :, 0] <= 45)
                & (sub_hsv[:, :, 1] >= max(50, int(s_p50 + 12)))
                & (sub_hsv[:, :, 2] >= max(95, int(v_p75 + 8)))
            )
            if np.any(yellow_core):
                xs_y = np.where(yellow_core)[1]
                yel_xmin = int(xs_y.min())
                yel_xmax = int(xs_y.max())
                yel_right_gate = yel_xmax + int(round(16 * s))
    lx2 = min(lx2, x_wall_end)

    k_med = odd(15 * s)
    local_bg = cv2.medianBlur(sub_g.astype(np.uint8), k_med).astype(np.float32)
    local_diff = sub_g - local_bg
    diff_mad = float(np.median(np.abs(local_diff))) + 1.0
    white_core = (
        (sub_hsv[:, :, 1] <= min(78, int(s_p50 + 20)))
        & (sub_hsv[:, :, 2] >= max(115, int(v_p75 + 20)))
        & (local_diff >= max(15.0, 2.8 * diff_mad))
    )

    raw_core = (yellow_core | white_core).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(5 * s), odd(5 * s)))
    closed_core = cv2.morphologyEx(raw_core, cv2.MORPH_CLOSE, k_close)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(closed_core)
    filtered_core = np.zeros_like(raw_core)
    min_area, max_area = max(4, int(5 * s * s)), int(4500 * s * s)
    max_cc_w, max_cc_h = int(75 * s), int(85 * s)
    for i in range(1, n_lbl):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_area <= area <= max_area and cw <= max_cc_w and ch <= max_cc_h:
            filtered_core[labels == i] = 255

    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(7 * s), odd(7 * s)))
    ring_zone = (cv2.dilate(filtered_core, k_ring, iterations=1) > 0) & (filtered_core == 0)
    v_dark_outline = float(np.percentile(sub_g, 25))
    outline_and_halo = ring_zone & (
        (sub_g <= max(50.0, v_dark_outline)) | (sub_b >= b_med + 2.0 * b_mad)
    )

    left_sub = (filtered_core > 0) | outline_and_halo
    k_final = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(5 * s), odd(5 * s)))
    left_sub = cv2.dilate(left_sub.astype(np.uint8) * 255, k_final, iterations=1)

    left_text_mask = np.zeros((h, w), dtype=np.uint8)
    left_text_mask[ly1:ly2, :lx2] = left_sub
    # 硬右界：黃直題外接框右緣 +16s 以右一律清掉（攔桌緣／香爐高光誤入）
    left_text_mask[:, min(w, int(yel_right_gate)) :] = 0

    # 桌帶誤抓閘門：desk 區連通元件水平中心超出黃直題右緣+16s → 剔除（香爐／椅牛角高光）
    y_desk = int(meta.get("y_desk", int(round(0.755 * h))))
    margin_bot = max(4, int(round(6 * s)))
    desk_y0 = max(0, y_desk - margin_bot)
    if desk_y0 < h and np.any(left_text_mask[desk_y0:, :]):
        desk_slice = left_text_mask[desk_y0:, :].copy()
        n_d, lbl_d, st_d, cen_d = cv2.connectedComponentsWithStats(desk_slice, connectivity=8)
        for i in range(1, n_d):
            cx = float(cen_d[i, 0])
            if cx > float(yel_right_gate):
                left_text_mask[desk_y0:, :][lbl_d == i] = 0

    # 集數編號區：x 夾黃字主體 ±6s（遠離香爐），y 下延 8s + 垂直膨脹包白底邊
    num_x0 = max(0, int(yel_xmin - round(6 * s)))
    num_x1 = min(w, int(yel_xmax + round(6 * s)))
    num_y0 = max(0, desk_y0 - int(round(30 * s)))
    num_y1 = min(h, int(ly2 + round(8 * s)))
    if num_x1 > num_x0 and num_y1 > num_y0:
        k_v = np.ones((odd(5 * s), 1), np.uint8)
        band = left_text_mask[num_y0:num_y1, num_x0:num_x1].copy()
        if np.any(band):
            band = cv2.dilate(band, k_v, iterations=1)
            left_text_mask[num_y0:num_y1, num_x0:num_x1] = np.maximum(
                left_text_mask[num_y0:num_y1, num_x0:num_x1], band
            )
        # ly2 以下僅在黃字主體欄補抓白描邊底端，避免桌面／香爐誤入
        if num_y1 > ly2:
            strip_g = gray[ly2:num_y1, num_x0:num_x1]
            strip_hsv = hsv[ly2:num_y1, num_x0:num_x1]
            extra = (
                (strip_hsv[:, :, 1] <= 75)
                & (strip_hsv[:, :, 2] >= 140)
                & (strip_g >= 120)
            ).astype(np.uint8) * 255
            if np.any(extra):
                extra = cv2.dilate(extra, k_v, iterations=1)
                left_text_mask[ly2:num_y1, num_x0:num_x1] = np.maximum(
                    left_text_mask[ly2:num_y1, num_x0:num_x1], extra
                )
        # 編號帶以外的桌緣仍清掉，防香爐回流
        if desk_y0 < h:
            if num_x0 > 0:
                left_text_mask[desk_y0:, :num_x0] = 0
            if num_x1 < w:
                left_text_mask[desk_y0:, num_x1:] = 0

    sy1, sy2 = int(0.78 * h), int(0.97 * h)
    sx1, sx2 = int(0.12 * w), int(0.88 * w)
    s_hsv = hsv[sy1:sy2, sx1:sx2]
    s_g = gray[sy1:sy2, sx1:sx2]
    s_bg = cv2.medianBlur(s_g.astype(np.uint8), odd(19 * s)).astype(np.float32)
    sub_v_thr = max(165.0, float(np.percentile(s_hsv[:, :, 2], 92)))
    sub_core = (s_hsv[:, :, 1] <= 65) & (s_hsv[:, :, 2] >= sub_v_thr) & ((s_g - s_bg) >= 22.0)

    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(sub_core.astype(np.uint8) * 255)
    sub_clean = np.zeros_like(sub_core, dtype=np.uint8)
    for i in range(1, n2):
        cw = int(st2[i, cv2.CC_STAT_WIDTH])
        ch = int(st2[i, cv2.CC_STAT_HEIGHT])
        area = int(st2[i, cv2.CC_STAT_AREA])
        if max(4, int(6 * s * s)) <= area <= int(5000 * s * s) and ch <= int(75 * s) and cw <= int(80 * s):
            sub_clean[lbl2 == i] = 255

    k_sub_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(9 * s), odd(9 * s)))
    sub_dil = cv2.dilate(sub_clean, k_sub_ring, iterations=1)
    sub_text_mask = np.zeros((h, w), dtype=np.uint8)
    sub_text_mask[sy1:sy2, sx1:sx2] = sub_dil
    # 左家具帶夾限：黃直題右緣+16s ～ 左牆外家具帶，擋香爐／木座高光被當底欄字幕
    furn_x1 = max(int(x_wall_end + round(64 * s)), int(0.28 * w))
    g0 = min(w, max(0, int(yel_right_gate)))
    g1 = min(w, max(g0, furn_x1))
    if g1 > g0:
        sub_text_mask[:, g0:g1] = 0
    return left_text_mask, sub_text_mask


def build_frozen_clean_pool(text_mask: np.ndarray, region_mask: np.ndarray, s: float):
    forbid_radius = max(4, int(round(8 * s)))
    k_forbid = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * forbid_radius + 1, 2 * forbid_radius + 1)
    )
    forbidden = cv2.dilate((text_mask > 0).astype(np.uint8), k_forbid, iterations=1) > 0
    clean_pool = (region_mask & (~forbidden)).copy()
    return clean_pool, forbidden


def _est_period(sig: np.ndarray, valid: np.ndarray, s: float) -> float:
    """1D 自相關 + 拋物線次像素內插，降低寬洞累積錯相。"""
    lo, hi = max(4, int(round(5 * s))), max(10, int(round(26 * s)))
    idxs = np.where(valid)[0]
    if idxs.size < hi + 4:
        return 12.0 * s
    runs = np.split(idxs, np.where(np.diff(idxs) > 1)[0] + 1)
    best = max(runs, key=lambda r: r.size)
    if best.size < hi + 4:
        return 12.0 * s
    v = sig[best] - np.mean(sig[best])
    ac = np.correlate(v, v, mode="full")[v.size - 1 :]
    hi_c = min(hi, ac.size - 2)
    if hi_c <= lo:
        return 12.0 * s
    k = lo + int(np.argmax(ac[lo : hi_c + 1]))
    if k <= 0 or k >= ac.size - 1:
        return float(k)
    denom = float(ac[k - 1] - 2.0 * ac[k] + ac[k + 1])
    delta = 0.5 * (float(ac[k - 1]) - float(ac[k + 1])) / denom if abs(denom) > 1e-6 else 0.0
    return float(k + np.clip(delta, -0.5, 0.5))



def wall_p2_phaselock(
    frame: np.ndarray,
    out: np.ndarray,
    target_m: np.ndarray,
    wall_region: np.ndarray,
    pool: np.ndarray,
    filled_by_col: np.ndarray,
    s: float,
    x_wall_end: int,
) -> tuple[np.ndarray, list[dict]]:
    """WALL_P2_PHASELOCK_V5：雙層自身 HP（長淨段嚴格＋緊貼短淨段閘門）直寫＋乾淨自身欄預先擴充側翼＋盲欄針孔週期律積分＋盲邊加權雙側 1D 鎖相（gain 1.10／cap 1.95）＋同欄優先邊界殘差。"""
    global _LAST_WALL_P2_INFO
    H, W = frame.shape[:2]
    infos: list[dict] = []

    # 1. target_m 內孤島補洞
    inv_m = ((target_m == 0) & wall_region).astype(np.uint8)
    n_isl, lbl_isl, st_isl, _ = cv2.connectedComponentsWithStats(inv_m, connectivity=4)
    max_isl_area = max(30, int(round(450 * s * s)))
    for i in range(1, n_isl):
        ix, iy, iw, ih, ia = st_isl[i]
        if ia <= max_isl_area and ix > 0 and iy > 0 and (ix + iw) < W and (iy + ih) < H:
            target_m[lbl_isl == i] = 1

    # 2. low / hp 分解與欄剖面
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    bleed = max(3, int(round(4 * s)))
    wall_in = (
        cv2.erode(wall_region.astype(np.uint8), np.ones((2 * bleed + 1, 1), np.uint8), 1) > 0
    )
    pool_w = pool & wall_in

    kw, kh = odd(27 * s), odd(13 * s)
    vf = pool_w.astype(np.float32)
    den_low = np.maximum(cv2.boxFilter(vf, -1, (kw, kh), normalize=False), 1e-3)
    low_lab = np.stack(
        [
            cv2.boxFilter(lab[:, :, c] * vf, -1, (kw, kh), normalize=False) / den_low
            for c in range(3)
        ],
        axis=-1,
    )
    hp_lab = lab - low_lab
    wall_hp_std = (
        float(np.std(hp_lab[:, :, 0][pool_w])) if np.count_nonzero(pool_w) >= 80 else 6.0
    )

    col_cnt = np.sum(pool_w, axis=0)
    col_ok = col_cnt >= max(15, int(round(25 * s)))
    prof_hp = np.zeros((W, 3), dtype=np.float32)
    for c in range(3):
        prof_hp[:, c] = np.where(
            col_ok,
            np.sum(hp_lab[:, :, c] * pool_w, axis=0) / np.maximum(col_cnt, 1),
            0.0,
        )

    # 3. 雙層自身 HP：pool_long（嚴格長淨段）優先；不足時用緊貼目標外的 pool_tight，需過 L 中位數／std 閘門
    k_open_y = max(5, odd(7 * s))
    k_open = np.ones((k_open_y, 1), np.uint8)
    pool_long = cv2.morphologyEx(pool_w.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    min_self_strict = max(10, int(round(14 * s)))

    tgt_dil = (
        cv2.dilate(
            target_m.astype(np.uint8), np.ones((odd(7 * s), odd(3 * s)), np.uint8), 1
        )
        > 0
    )
    pool_tight_raw = (~tgt_dil) & wall_in
    pool_tight = cv2.morphologyEx(pool_tight_raw.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    min_self_tight = max(14, int(round(20 * s)))

    prof_ok_L = prof_hp[col_ok, 0]
    if prof_ok_L.size >= 8:
        hp_p1, hp_p99 = (float(v) for v in np.percentile(prof_ok_L, [1, 99]))
    elif np.count_nonzero(pool_w) >= 80:
        hp_p1, hp_p99 = (float(v) for v in np.percentile(hp_lab[:, :, 0][pool_w], [1, 99]))
    else:
        hp_p1, hp_p99 = -2.0 * wall_hp_std, 2.0 * wall_hp_std
    tight_std_max = max(8.0, 1.5 * wall_hp_std)

    cnt_long = np.sum(pool_long, axis=0)
    cnt_tight = np.sum(pool_tight, axis=0)
    self_ok_col = np.zeros(W, dtype=bool)
    hp_self = np.zeros((W, 3), dtype=np.float32)
    for x in range(W):
        if cnt_long[x] >= min_self_strict:
            ys_l = np.where(pool_long[:, x])[0]
            hp_self[x] = np.median(hp_lab[ys_l, x, :], axis=0)
            self_ok_col[x] = True
        elif cnt_tight[x] >= min_self_tight:
            ys_t = np.where(pool_tight[:, x])[0]
            vals_L = hp_lab[ys_t, x, 0]
            med_L = float(np.median(vals_L))
            if (hp_p1 - 4.0) <= med_L <= (hp_p99 + 4.0) and float(
                np.std(vals_L)
            ) <= tight_std_max:
                hp_self[x] = np.median(hp_lab[ys_t, x, :], axis=0)
                self_ok_col[x] = True

    # 4. 輔助函式
    def _est_flank_period_ac(prof_L, x_a, x_b, ok_mask, s_val):
        x_a, x_b = max(0, int(x_a)), min(W, int(x_b))
        idx = np.where(ok_mask[x_a:x_b])[0] + x_a
        if idx.size < max(16, int(round(18 * s_val))):
            return None
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        best = max(runs, key=lambda r: r.size)
        lo, hi = max(5, int(round(5.0 * s_val))), max(12, int(round(24.0 * s_val)))
        hi_c = min(hi, best.size - 4)
        if hi_c <= lo + 1:
            return None
        v = prof_L[best] - float(np.mean(prof_L[best]))
        ac = np.correlate(v, v, mode="full")[v.size - 1 :]
        seg_ac = ac[lo : hi_c + 1]
        pmax = float(np.max(seg_ac))
        if pmax <= 1e-3:
            return None
        for k in range(1, seg_ac.size - 1):
            if (
                seg_ac[k] >= seg_ac[k - 1]
                and seg_ac[k] > seg_ac[k + 1]
                and seg_ac[k] >= 0.55 * pmax
            ):
                return float(lo + k)
        return float(lo + int(np.argmax(seg_ac)))

    def _detect_clean_troughs(prof_L, x_a, x_b, ok_mask, s_val, min_sep_hint=None):
        x_a, x_b = max(1, int(x_a)), min(W - 1, int(x_b))
        if x_b - x_a < max(5, int(round(6 * s_val))):
            return np.array([], dtype=np.float32)
        sm = prof_L.copy()
        sm[1:-1] = 0.25 * prof_L[:-2] + 0.50 * prof_L[1:-1] + 0.25 * prof_L[2:]
        valid_vals = sm[x_a:x_b][ok_mask[x_a:x_b]]
        if valid_vals.size < 4:
            return np.array([], dtype=np.float32)

        p_ac = _est_flank_period_ac(prof_L, x_a, x_b, ok_mask, s_val)
        if min_sep_hint is not None:
            min_sep = float(np.clip(min_sep_hint, 4.8 * s_val, 18.0 * s_val))
        elif p_ac is not None:
            min_sep = float(np.clip(0.65 * p_ac, 4.8 * s_val, 18.0 * s_val))
        else:
            min_sep = max(4.5, 5.5 * s_val)

        std_v = max(float(np.std(valid_vals)), 1.0)
        win_p = max(3, int(round(0.65 * min_sep)))

        def _pick(depth_k, prom_hi_k, prom_lo_k):
            thr = min(-depth_k * std_v, float(np.percentile(valid_vals, 38)))
            cands = []
            for x in range(x_a, x_b):
                if ok_mask[x - 1] and ok_mask[x] and ok_mask[x + 1]:
                    if sm[x] <= sm[x - 1] and sm[x] < sm[x + 1] and sm[x] < thr:
                        l_seg = sm[max(x_a - 1, x - win_p) : x]
                        r_seg = sm[x + 1 : min(x_b + 1, x + win_p + 1)]
                        lp = float(np.max(l_seg)) if l_seg.size else float(sm[x])
                        rp = float(np.max(r_seg)) if r_seg.size else float(sm[x])
                        if (max(lp, rp) - sm[x]) >= prom_hi_k * std_v and (
                            min(lp, rp) - sm[x]
                        ) >= prom_lo_k * std_v:
                            cands.append((float(sm[x]), x))
            cands.sort(key=lambda t: t[0])
            picked = []
            for _, x in cands:
                if all(abs(x - px) >= min_sep for px in picked):
                    picked.append(x)
            picked.sort()
            return picked

        picked = _pick(0.35, 0.65, 0.25)
        if len(picked) < 2 and (x_b - x_a) >= int(round(1.6 * min_sep)):
            picked = _pick(0.20, 0.35, 0.10)
        if len(picked) == 0:
            picked = _pick(0.10, 0.20, 0.0)

        sub_pts = []
        for k in picked:
            den = sm[k - 1] - 2.0 * sm[k] + sm[k + 1]
            off = (
                float(np.clip(0.5 * (sm[k - 1] - sm[k + 1]) / den, -0.5, 0.5))
                if abs(den) > 1e-5
                else 0.0
            )
            sub_pts.append(float(k) + off)
        return np.array(sub_pts, dtype=np.float32)

    def _extract_wave_lut(troughs, prof_3ch, ok_mask, s_val, n_bins=64):
        waves = []
        u_norm = np.linspace(0.0, 1.0, n_bins, endpoint=False, dtype=np.float32)
        xs_all = np.arange(W, dtype=np.float32)
        for i in range(len(troughs) - 1):
            ta, tb = float(troughs[i]), float(troughs[i + 1])
            if not (4.5 * s_val <= (tb - ta) <= 26.0 * s_val):
                continue
            ia, ib = max(0, int(np.floor(ta))), min(W - 1, int(np.ceil(tb)))
            if not np.all(ok_mask[ia : ib + 1]):
                continue
            xq = ta + (tb - ta) * u_norm
            w_i = np.stack(
                [np.interp(xq, xs_all, prof_3ch[:, c]) for c in range(3)], axis=-1
            )
            waves.append(w_i)
        if not waves:
            return None
        w_med = np.median(np.stack(waves, axis=0), axis=0).astype(np.float32)
        return w_med - np.mean(w_med, axis=0, keepdims=True)

    def _contiguous_flank_run(ok_mask, x_edge, direction, max_skip, max_len, x_lim):
        c = x_edge + direction
        skipped = 0
        while 0 <= c < x_lim and skipped < max_skip and (not ok_mask[c]):
            c += direction
            skipped += 1
        if not (0 <= c < x_lim) or (not ok_mask[c]):
            return None
        if direction < 0:
            r_hi = c + 1
            while c >= 0 and (r_hi - c) <= max_len and ok_mask[c]:
                c -= 1
            return c + 1, r_hi
        r_lo = c
        while c < x_lim and (c - r_lo) < max_len and ok_mask[c]:
            c += 1
        return r_lo, c

    def _flank_2d_std(hp_L_2d, pool_2d, x_a, x_b):
        x_a, x_b = max(0, int(x_a)), min(W, int(x_b))
        if x_b <= x_a:
            return None
        m = pool_2d[:, x_a:x_b]
        return (
            float(np.std(hp_L_2d[:, x_a:x_b][m])) if np.count_nonzero(m) >= 35 else None
        )

    def _align_flank_phase(
        cols, phi_at_cols, wave_1d, target_1d, p_side, edge_side="L", n_bins=64
    ):
        cols = np.asarray(cols, dtype=np.float32)
        if cols.size < max(6, int(round(6 * s))):
            return None, None
        phi = np.asarray(phi_at_cols, dtype=np.float32)
        tgt = np.asarray(target_1d, dtype=np.float32)
        wave = np.asarray(wave_1d, dtype=np.float32)
        dist = (cols[-1] - cols) if edge_side == "L" else (cols - cols[0])
        wv = np.exp(-dist / max(4.0, 0.75 * float(p_side))).astype(np.float32)
        wv_sum = max(float(np.sum(wv)), 1e-6)
        adj = (np.diff(cols) <= 1.5).astype(np.float32)
        wd = 0.5 * (wv[:-1] + wv[1:]) * adj
        wd_sum = float(np.sum(wd))
        d_tgt = np.diff(tgt)
        best_d, best_cost = 0.0, np.inf
        for d in np.linspace(-0.35, 0.35, 71):
            ph = ((phi + d) % 1.0) * n_bins
            b0 = np.floor(ph).astype(np.int64) % n_bins
            b1 = (b0 + 1) % n_bins
            fr = (ph - np.floor(ph)).astype(np.float32)
            pred = (1.0 - fr) * wave[b0] + fr * wave[b1]
            cost = float(np.sum(wv * np.abs(pred - tgt))) / wv_sum
            if wd_sum > 1e-6:
                cost += 0.65 * float(np.sum(wd * np.abs(np.diff(pred) - d_tgt))) / wd_sum
            cost += 0.10 * abs(float(d))
            if cost < best_cost:
                best_cost, best_d = cost, float(d)
        return best_d, float(best_cost)

    # 5. 全域針孔律 sqrt(P) = m*x + c
    N_BINS = 64
    ok_xs_all = np.where(col_ok[:x_wall_end])[0]
    ok_runs_all = (
        np.split(ok_xs_all, np.where(np.diff(ok_xs_all) > 1)[0] + 1)
        if ok_xs_all.size
        else []
    )
    global_pairs, global_waves = [], []
    for r_ok in ok_runs_all:
        if r_ok.size < max(16, int(round(18 * s))):
            continue
        tr_g = _detect_clean_troughs(
            prof_hp[:, 0], int(r_ok[0]), int(r_ok[-1]) + 1, col_ok, s
        )
        for i in range(len(tr_g) - 1):
            ta, tb = float(tr_g[i]), float(tr_g[i + 1])
            per = tb - ta
            ia, ib = max(0, int(np.floor(ta))), min(W - 1, int(np.ceil(tb)))
            if 4.5 * s <= per <= 26.0 * s and np.all(col_ok[ia : ib + 1]):
                xm = 0.5 * (ta + tb)
                global_pairs.append((xm, per))
                w_one = _extract_wave_lut(
                    np.array([ta, tb], np.float32), prof_hp, col_ok, s, N_BINS
                )
                if w_one is not None:
                    global_waves.append((xm, w_one))

    law_m, law_c, has_law = 0.0, float(np.sqrt(11.0 * s)), False
    if len(global_pairs) >= 3:
        gx_p = np.array([p[0] for p in global_pairs], dtype=np.float32)
        gy_p = np.sqrt(np.array([p[1] for p in global_pairs], dtype=np.float32))
        if (gx_p.max() - gx_p.min()) >= 40.0 * s:
            m0, c0 = np.polyfit(gx_p, gy_p, 1)
            res0 = np.abs(gy_p - (m0 * gx_p + c0))
            inl = res0 <= max(0.35, 2.2 * float(np.median(res0)))
            if np.count_nonzero(inl) >= 3 and (gx_p[inl].max() - gx_p[inl].min()) >= 40.0 * s:
                m0, c0 = np.polyfit(gx_p[inl], gy_p[inl], 1)
            if (-0.030 / np.sqrt(s)) <= m0 <= (0.002 / np.sqrt(s)):
                law_m, law_c, has_law = float(m0), float(c0), True
        if not has_law:
            law_m, law_c, has_law = 0.0, float(np.median(gy_p)), True

    def _eval_p_law(x_val):
        val = law_m * float(x_val) + law_c
        return float(np.clip(val * val, 4.8 * s, 26.0 * s))

    def _nearest_wave(x_target):
        if not global_waves:
            return None
        ws = sorted(global_waves, key=lambda item: abs(item[0] - float(x_target)))[:2]
        w_m = np.mean(np.stack([w for _, w in ws], axis=0), axis=0).astype(np.float32)
        return w_m - np.mean(w_m, axis=0, keepdims=True)

    # 6. 逐髒段
    unresolved = (target_m > 0) & (~filled_by_col)
    dirty_cols = np.where(np.any(unresolved, axis=0))[0]
    flank_w = int(round(72 * s))
    std_w = int(round(32 * s))
    max_skip = max(6, int(round(10 * s)))
    w_ref = max(3, int(round(5 * s)))
    segments = (
        np.split(dirty_cols, np.where(np.diff(dirty_cols) > 1)[0] + 1)
        if dirty_cols.size
        else []
    )

    col_ok_ext = col_ok.copy()
    prof_hp_ext = prof_hp.copy()

    # 6-pre. 非髒欄若自身 HP 合格但 col_ok 不足，先擴充為側翼錨
    dirty_any = np.any(unresolved, axis=0)
    for x in range(min(int(x_wall_end), W)):
        if (not col_ok_ext[x]) and self_ok_col[x] and (not dirty_any[x]):
            col_ok_ext[x] = True
            prof_hp_ext[x] = hp_self[x]

    for seg in segments:
        if seg.size == 0:
            continue
        x0, x1 = int(seg[0]), int(seg[-1])
        seg_m = np.zeros_like(unresolved)
        seg_m[:, x0 : x1 + 1] = unresolved[:, x0 : x1 + 1]

        # 6a. low_t_map：逐列左右淨點內插，再縱向平滑
        ys_seg = np.unique(np.where(seg_m)[0])
        low_t_map = np.zeros((H, seg.size, 3), dtype=np.float32)
        seg_f = seg_m[:, seg].astype(np.float32)
        valid_rows = np.zeros(H, dtype=bool)
        for y in ys_seg:
            cxs = np.where(pool_w[y])[0]
            lc, rc = cxs[cxs < x0], cxs[cxs > x1]
            if lc.size and rc.size:
                uL, uR = lc[-w_ref:], rc[:w_ref]
                vL = np.median(low_lab[y, uL], axis=0)
                vR = np.median(low_lab[y, uR], axis=0)
                xLm, xRm = float(np.mean(uL)), float(np.mean(uR))
                ts = np.clip(
                    (seg.astype(np.float32) - xLm) / max(xRm - xLm, 1.0), 0.0, 1.0
                )[:, None]
                low_t_map[y] = (1.0 - ts) * vL[None, :] + ts * vR[None, :]
                valid_rows[y] = True
            elif lc.size:
                low_t_map[y] = np.median(low_lab[y, lc[-w_ref:]], axis=0)[None, :]
                valid_rows[y] = True
            elif rc.size:
                low_t_map[y] = np.median(low_lab[y, rc[:w_ref]], axis=0)[None, :]
                valid_rows[y] = True

        # 填補 wall_in 垂直腐蝕造成的頂/底 bleed 空列，避免 Lab[0,0,0] 拉低 b* 出藍斑
        v_ys = np.where(valid_rows)[0]
        if v_ys.size:
            for y in ys_seg:
                if not valid_rows[y]:
                    y_near = int(v_ys[int(np.argmin(np.abs(v_ys - y)))])
                    low_t_map[y] = low_t_map[y_near]

        k_vy = odd(17 * s)
        den_y = np.maximum(cv2.GaussianBlur(seg_f, (1, k_vy), 0), 1e-3)
        for c in range(3):
            low_t_map[:, :, c] = (
                cv2.GaussianBlur(low_t_map[:, :, c] * seg_f, (1, k_vy), 0) / den_y
            )

        # 6b. 自身 HP 欄：直寫 self HP，並擴充成盲欄的側翼錨
        col_ok_ext[x0 : x1 + 1] = self_ok_col[x0 : x1 + 1]
        n_self = 0
        for j, x in enumerate(seg):
            if not self_ok_col[x]:
                continue
            prof_hp_ext[x] = hp_self[x]
            ys_x = np.where(seg_m[:, x])[0]
            if ys_x.size == 0:
                continue
            n_self += 1
            for c in range(3):
                lab_out[ys_x, x, c] = np.clip(
                    low_t_map[ys_x, j, c] + hp_self[x, c], 0.0, 255.0
                )

        blind_cols = np.array([x for x in seg if not self_ok_col[x]], dtype=np.int64)
        info = {
            "x0": x0,
            "x1": x1,
            "p_L": None,
            "p_R": None,
            "n_int": None,
            "both_sides": False,
            "gL": None,
            "gR": None,
            "has_law": bool(has_law),
            "dL": None,
            "dR": None,
            "n_self": int(n_self),
            "n_blind": int(blind_cols.size),
        }
        if blind_cols.size == 0:
            infos.append(info)
            continue

        # 6c. 盲欄：每條連續盲 run 做針孔積分＋盲邊加權雙側 1D 鎖相；info 記最寬 run
        blind_runs = np.split(blind_cols, np.where(np.diff(blind_cols) > 1)[0] + 1)
        best_w = -1
        for brun in blind_runs:
            bx0, bx1 = int(brun[0]), int(brun[-1])

            run_L = _contiguous_flank_run(col_ok_ext, bx0, -1, max_skip, flank_w, x_wall_end)
            run_R = _contiguous_flank_run(col_ok_ext, bx1, +1, max_skip, flank_w, x_wall_end)

            hint_L = (
                (0.65 * _eval_p_law(0.5 * (run_L[0] + run_L[1])))
                if (has_law and run_L is not None)
                else None
            )
            hint_R = (
                (0.65 * _eval_p_law(0.5 * (run_R[0] + run_R[1])))
                if (has_law and run_R is not None)
                else None
            )
            tr_L = (
                _detect_clean_troughs(
                    prof_hp_ext[:, 0], run_L[0], run_L[1], col_ok_ext, s, min_sep_hint=hint_L
                )
                if run_L
                else np.array([], np.float32)
            )
            tr_R = (
                _detect_clean_troughs(
                    prof_hp_ext[:, 0], run_R[0], run_R[1], col_ok_ext, s, min_sep_hint=hint_R
                )
                if run_R
                else np.array([], np.float32)
            )

            has_L_anc, has_R_anc = (tr_L.size >= 1), (tr_R.size >= 1)
            xL0 = float(tr_L[-1]) if has_L_anc else None
            xR0 = float(tr_R[0]) if has_R_anc else None

            p_L = (
                float(np.median(np.diff(tr_L[-4:])))
                if tr_L.size >= 2
                else (_eval_p_law(xL0 if has_L_anc else bx0) if has_law else None)
            )
            p_R = (
                float(np.median(np.diff(tr_R[:4])))
                if tr_R.size >= 2
                else (_eval_p_law(xR0 if has_R_anc else bx1) if has_law else None)
            )
            if has_law and p_L is not None:
                p_exp_L = _eval_p_law(xL0 if has_L_anc else bx0)
                if not (0.72 * p_exp_L <= p_L <= 1.32 * p_exp_L):
                    p_L = p_exp_L
            if has_law and p_R is not None:
                p_exp_R = _eval_p_law(xR0 if has_R_anc else bx1)
                if not (0.72 * p_exp_R <= p_R <= 1.32 * p_exp_R):
                    p_R = p_exp_R
            if p_L is None and p_R is None:
                continue
            if p_L is None:
                p_L = float(np.clip(p_R * 1.15, 5.0 * s, 26.0 * s))
            if p_R is None:
                p_R = float(np.clip(p_L * 0.85, 5.0 * s, 26.0 * s))
            if p_R > p_L * 1.08:
                p_R = p_L

            w_L = (
                _extract_wave_lut(tr_L[-4:], prof_hp_ext, col_ok_ext, s, N_BINS)
                if tr_L.size >= 2
                else _nearest_wave(bx0)
            )
            w_R = (
                _extract_wave_lut(tr_R[:4], prof_hp_ext, col_ok_ext, s, N_BINS)
                if tr_R.size >= 2
                else _nearest_wave(bx1)
            )
            if w_L is None and w_R is None:
                continue
            if w_L is None:
                w_L = w_R.copy()
            if w_R is None:
                w_R = w_L.copy()

            sL_lo, sL_hi = (
                (max(run_L[0], run_L[1] - std_w), run_L[1]) if run_L else (bx0 - std_w, bx0)
            )
            sR_lo, sR_hi = (
                (run_R[0], min(run_R[1], run_R[0] + std_w))
                if run_R
                else (bx1 + 1, bx1 + 1 + std_w)
            )
            std_2d_L = _flank_2d_std(hp_lab[:, :, 0], pool_w, sL_lo, sL_hi)
            std_2d_R = _flank_2d_std(hp_lab[:, :, 0], pool_w, sR_lo, sR_hi)
            if std_2d_L is None:
                std_2d_L = std_2d_R if std_2d_R is not None else wall_hp_std
            if std_2d_R is None:
                std_2d_R = std_2d_L

            tgt_2d_L = max(std_2d_L, 0.92 * wall_hp_std) * 1.10
            tgt_2d_R = max(std_2d_R, 0.92 * wall_hp_std) * 1.10
            gL = float(np.clip(tgt_2d_L / max(float(np.std(w_L[:, 0])), 1.0), 1.0, 1.95))
            gR = float(np.clip(tgt_2d_R / max(float(np.std(w_R[:, 0])), 1.0), 1.0, 1.95))
            w_L = w_L.copy()
            w_L[:, 0] *= gL
            w_L[:, 1:] *= min(gL, 1.35)
            w_R = w_R.copy()
            w_R[:, 0] *= gR
            w_R[:, 1:] *= min(gR, 1.35)

            # 針孔律相位積分 psi(x) = ∫ dx / P(x)，網格涵蓋兩側翼供鎖相
            both_sides = has_L_anc and has_R_anc
            xL_anc = xL0 if has_L_anc else float(bx0 - p_L)
            xR_anc = xR0 if has_R_anc else float(bx1 + p_R)
            xg_lo = min(xL_anc, float(bx0), float(run_L[0]) if run_L else float(bx0)) - 2.0
            xg_hi = max(xR_anc, float(bx1), float(run_R[1]) if run_R else float(bx1)) + 2.0
            xg = np.linspace(
                xg_lo, xg_hi, max(64, int(round((xg_hi - xg_lo) * 4.0))) + 1, dtype=np.float32
            )
            dx_g = float(xg[1] - xg[0])
            px_g = np.clip(
                p_L + (p_R - p_L) * (xg - xL_anc) / max(xR_anc - xL_anc, 1.0),
                4.5 * s,
                26.0 * s,
            )
            inv_p = 1.0 / px_g
            psi_g = np.concatenate(
                ([0.0], np.cumsum(0.5 * (inv_p[:-1] + inv_p[1:]) * dx_g))
            ).astype(np.float32)

            psi_L0 = float(np.interp(xL_anc, xg, psi_g))
            psi_R0 = float(np.interp(xR_anc, xg, psi_g))
            brun_f = brun.astype(np.float32)
            n_int = None
            if both_sides:
                n_raw = max(psi_R0 - psi_L0, 0.5)
                n_int = max(1, int(round(n_raw)))
                ph_ref, ph_scale = psi_L0, float(n_int) / n_raw
            elif has_R_anc:
                ph_ref, ph_scale = psi_R0, 1.0
            else:
                ph_ref, ph_scale = psi_L0, 1.0
            phi_run = (np.interp(brun_f, xg, psi_g) - ph_ref) * ph_scale

            # 盲邊加權雙側 1D 鎖相：近翼約 2.5 週期，權重隨離盲邊距離指數衰減
            best_dL, best_dR = None, None
            if run_L is not None:
                aL_lo = max(int(run_L[0]), int(run_L[1]) - int(round(2.5 * p_L)))
                cols_L = np.arange(aL_lo, int(run_L[1]))
                cols_L = cols_L[col_ok_ext[cols_L]]
                if cols_L.size:
                    phi_L = (
                        np.interp(cols_L.astype(np.float32), xg, psi_g) - ph_ref
                    ) * ph_scale
                    best_dL, _ = _align_flank_phase(
                        cols_L, phi_L, w_L[:, 0], prof_hp_ext[cols_L, 0], p_L,
                        edge_side="L", n_bins=N_BINS,
                    )
            if run_R is not None:
                aR_hi = min(int(run_R[1]), int(run_R[0]) + int(round(2.5 * p_R)))
                cols_R = np.arange(int(run_R[0]), aR_hi)
                cols_R = cols_R[col_ok_ext[cols_R]]
                if cols_R.size:
                    phi_R = (
                        np.interp(cols_R.astype(np.float32), xg, psi_g) - ph_ref
                    ) * ph_scale
                    best_dR, _ = _align_flank_phase(
                        cols_R, phi_R, w_R[:, 0], prof_hp_ext[cols_R, 0], p_R,
                        edge_side="R", n_bins=N_BINS,
                    )
            t_run = np.clip(
                (brun_f - float(bx0)) / max(float(bx1 - bx0), 1.0), 0.0, 1.0
            )
            if best_dL is not None and best_dR is not None:
                phi_run = phi_run + (1.0 - t_run) * best_dL + t_run * best_dR
            elif best_dL is not None:
                phi_run = phi_run + best_dL
            elif best_dR is not None:
                phi_run = phi_run + best_dR

            for jb, x in enumerate(brun):
                ys_x = np.where(seg_m[:, x])[0]
                if ys_x.size == 0:
                    continue
                j = int(x) - x0
                ph = float(phi_run[jb] % 1.0) * N_BINS
                b0 = int(np.floor(ph)) % N_BINS
                b1 = (b0 + 1) % N_BINS
                fr = ph - np.floor(ph)
                t_x = float(t_run[jb])
                w_blend = (1.0 - t_x) * w_L + t_x * w_R
                tgt_std = (1.0 - t_x) * tgt_2d_L + t_x * tgt_2d_R
                b_comp = float(
                    np.clip(tgt_std / max(float(np.std(w_blend[:, 0])), 1.0), 1.0, 1.25)
                )
                w_col = (1.0 - fr) * w_blend[b0] + fr * w_blend[b1]
                lab_out[ys_x, x, 0] = np.clip(
                    low_t_map[ys_x, j, 0] + w_col[0] * b_comp, 0.0, 255.0
                )
                lab_out[ys_x, x, 1] = np.clip(low_t_map[ys_x, j, 1] + w_col[1], 0.0, 255.0)
                lab_out[ys_x, x, 2] = np.clip(low_t_map[ys_x, j, 2] + w_col[2], 0.0, 255.0)

            if brun.size > best_w:
                best_w = int(brun.size)
                info.update(
                    {
                        "p_L": round(float(p_L), 3),
                        "p_R": round(float(p_R), 3),
                        "n_int": int(n_int) if n_int is not None else None,
                        "both_sides": bool(both_sides),
                        "gL": round(gL, 3),
                        "gR": round(gR, 3),
                        "dL": round(float(best_dL), 4) if best_dL is not None else None,
                        "dR": round(float(best_dR), 4) if best_dR is not None else None,
                    }
                )

        infos.append(info)

    # 7. 邊界殘差（僅 L 通道，r_b = 2.5*s）：同欄（縱向 3x1）外圈優先，無則退回 3x3
    k3 = np.ones((3, 3), np.uint8)
    outer = (cv2.dilate(target_m, k3, 1) > 0) & (target_m == 0) & wall_region
    inner = (target_m - cv2.erode(target_m, k3, 1)) > 0
    if np.any(outer) and np.any(inner):
        r_b = max(2, int(round(2.5 * s)))
        k_xy = (odd(2 * r_b + 1), odd(2.5 * r_b + 1))
        decay = (
            np.clip(
                1.0
                - (
                    cv2.distanceTransform(target_m.astype(np.uint8), cv2.DIST_L2, 3)
                    - 1.0
                )
                / float(r_b),
                0.0,
                1.0,
            )
            * (target_m > 0)
        )
        outer_f = outer.astype(np.float32)
        L_outer = lab[:, :, 0] * outer_f
        kv = np.ones((3, 1), np.float32)
        cnt_v = cv2.filter2D(outer_f, -1, kv)
        sum_v = cv2.filter2D(L_outer, -1, kv)
        cnt_2d = cv2.boxFilter(outer_f, -1, (3, 3), normalize=False)
        sum_2d = cv2.boxFilter(L_outer, -1, (3, 3), normalize=False)
        has_v = cnt_v > 0.5
        out_L = np.where(
            has_v,
            sum_v / np.maximum(cnt_v, 1e-3),
            sum_2d / np.maximum(cnt_2d, 1e-3),
        )
        inner_ok = inner & (cnt_2d > 0.5)
        e_lim = np.where(has_v[inner_ok], 14.0, 8.0).astype(np.float32)
        e_ring = np.zeros((H, W), dtype=np.float32)
        e_ring[inner_ok] = np.clip(out_L[inner_ok] - lab_out[inner_ok, 0], -e_lim, e_lim)
        w_sm = np.maximum(
            cv2.GaussianBlur(
                inner_ok.astype(np.float32), k_xy, 0.30 * r_b, sigmaY=0.65 * r_b
            ),
            1e-3,
        )
        lab_out[:, :, 0] = np.clip(
            lab_out[:, :, 0]
            + (cv2.GaussianBlur(e_ring, k_xy, 0.30 * r_b, sigmaY=0.65 * r_b) / w_sm)
            * decay,
            0.0,
            255.0,
        )

    repaired = cv2.cvtColor(np.clip(lab_out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out2 = np.where(target_m[:, :, None] > 0, repaired, frame).astype(np.uint8)
    _LAST_WALL_P2_INFO = infos
    return out2, infos



def repair_wall_region(
    frame: np.ndarray, left_text_mask: np.ndarray, wall_region: np.ndarray, meta: dict
) -> tuple[np.ndarray, np.ndarray]:
    """P1 同欄短洞凍結 + WALL_P2_PHASELOCK 寬洞（不動 d<=0）。"""
    h, w = frame.shape[:2]
    s = w / 1280.0
    x_wall_end = int(meta.get("x_wall_end", int(0.16 * w)))
    target_m = ((left_text_mask > 0) & wall_region).astype(np.uint8)
    if not np.any(target_m):
        return frame.copy(), target_m

    clean_pool, _ = build_frozen_clean_pool(left_text_mask, wall_region, s)
    bleed = max(3, int(round(4 * s)))
    wall_inner = (
        cv2.erode(wall_region.astype(np.uint8), np.ones((2 * bleed + 1, 1), np.uint8), 1)
        > 0
    )
    pool = clean_pool & wall_inner

    # 僅縱向 CLOSE 吞字間窄縫
    target_m = (
        (
            cv2.morphologyEx(
                target_m,
                cv2.MORPH_CLOSE,
                np.ones((odd(13 * s), odd(3 * s)), np.uint8),
            )
            > 0
        )
        & wall_region
    ).astype(np.uint8)

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_L = lab[:, :, 0]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    clean_cols = np.where(np.sum(pool, axis=0) >= max(12, int(round(20 * s))))[0]
    if clean_cols.size >= 3 and np.any(target_m):
        l_ref_row = np.median(lab_L[:, clean_cols], axis=1)
        white_diff = (
            ((lab_L - l_ref_row[:, None]) > 32.0) & (hsv[:, :, 1] < 85) & wall_region
        )
        yellow_halo = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 42)
            & (hsv[:, :, 1] > 55)
            & (hsv[:, :, 2] > 95)
            & wall_region
        )
        near = (
            cv2.dilate(target_m, np.ones((odd(21 * s), odd(17 * s)), np.uint8), 1) > 0
        )
        extra = (white_diff | yellow_halo) & near & (target_m == 0)
        if np.any(extra):
            k_dil = odd(5 * s)
            target_m = np.clip(
                target_m
                + cv2.dilate(
                    extra.astype(np.uint8), np.ones((k_dil, k_dil), np.uint8), 1
                ),
                0,
                1,
            ).astype(np.uint8)
            clean_pool, _ = build_frozen_clean_pool(
                (target_m * 255).astype(np.uint8), wall_region, s
            )
            pool = clean_pool & wall_inner

    kw, kh = odd(27 * s), odd(11 * s)
    vf = pool.astype(np.float32)
    num = cv2.boxFilter(lab_L * vf, -1, (kw, kh), normalize=False)
    den = cv2.boxFilter(vf, -1, (kw, kh), normalize=False)
    L_low = np.where(den > 1e-3, num / np.maximum(den, 1e-3), lab_L)

    pool_col = (
        cv2.morphologyEx(
            pool.astype(np.uint8), cv2.MORPH_OPEN, np.ones((odd(5 * s), 1), np.uint8)
        )
        > 0
    )

    ys_all, xs_all = np.where(target_m > 0)
    row_clean_xs = {int(y): np.where(pool[y])[0] for y in np.unique(ys_all)}
    col_clean_ys = {
        int(x): np.where(pool_col[:, x])[0]
        for x in np.unique(xs_all)
        if np.any(pool_col[:, x])
    }

    max_sy = min(int(round(96 * s)), int(round(0.14 * h)))
    lab_out = lab.copy()
    filled_by_col = np.zeros((h, w), dtype=bool)

    # Priority 1：同欄短洞
    for c in np.unique(xs_all).tolist():
        cys = col_clean_ys.get(int(c))
        if cys is None or cys.size == 0:
            continue
        pad_c = np.concatenate(([0], (target_m[:, c] > 0).astype(np.uint8), [0]))
        flips = np.where(pad_c[:-1] != pad_c[1:])[0]
        if flips.size < 2:
            continue
        for y0, y1 in flips.reshape(-1, 2):
            mid = (int(y0) + int(y1)) // 2
            below, above = cys[cys > mid], cys[cys < mid]
            sy = None
            if below.size and int(below[0] - mid) <= max_sy:
                sy = int(below[0])
            elif above.size and int(mid - above[-1]) <= max_sy:
                sy = int(above[-1])
            if sy is None:
                continue
            hp = float(lab[sy, c, 0] - L_low[sy, c])
            ab = lab[sy, c, 1:].copy()
            for y in range(int(y0), int(y1)):
                cxs = row_clean_xs.get(y, np.array([], dtype=np.int64))
                lc, rc = cxs[cxs < c], cxs[cxs > c]
                if lc.size and rc.size:
                    L_t = (
                        (rc[0] - c) * float(L_low[y, lc[-1]])
                        + (c - lc[-1]) * float(L_low[y, rc[0]])
                    ) / float(rc[0] - lc[-1])
                elif lc.size:
                    L_t = float(L_low[y, int(lc[-1])])
                else:
                    L_t = float(L_low[sy, c])
                lab_out[y, c, 0] = np.clip(L_t + hp, 0, 255)
                lab_out[y, c, 1:] = ab
                filled_by_col[y, c] = True

    # 單段連續遮罩 > 2*max_sy 才整欄交 P2
    for c in range(w):
        if not np.any(target_m[:, c]):
            continue
        pad_c = np.concatenate(([0], (target_m[:, c] > 0).astype(np.uint8), [0]))
        flips = np.where(pad_c[:-1] != pad_c[1:])[0]
        if flips.size < 2:
            continue
        runs = flips.reshape(-1, 2)
        if int(np.max(runs[:, 1] - runs[:, 0])) > int(2.0 * max_sy):
            filled_by_col[:, c] = False

    out_bgr = cv2.cvtColor(np.clip(lab_out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    repaired, p2_infos = wall_p2_phaselock(
        frame, out_bgr, target_m, wall_region, pool, filled_by_col, s, x_wall_end
    )
    if p2_infos:
        print("[WALL_P2_PHASELOCK_V5]", p2_infos, flush=True)
    return repaired.astype(np.uint8), target_m


def repair_non_wall_branches(
    frame: np.ndarray,
    work_img: np.ndarray,
    left_text_mask: np.ndarray,
    sub_text_mask: np.ndarray,
    ceiling_band: np.ndarray,
    desk_band: np.ndarray,
    meta: dict,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = frame.shape[:2]
    s = w / 1280.0
    out = work_img.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pre_text = coarse_pre_text_mask(frame)
    trim_band = meta.get("trim_band")
    ceiling_smooth = meta.get("ceiling_smooth")
    if trim_band is None:
        trim_band = np.zeros((h, w), dtype=bool)
    if ceiling_smooth is None:
        ceiling_smooth = ceiling_band & (~trim_band)

    # Gemini fix66：trim_guard 禁區 → 亮天花 → 後寫連續線腳骨架
    a_sl = float(meta.get("a_slope", 0.77))
    b_inter = float(meta.get("b_inter", 0.0))
    trim_half = float(meta.get("trim_half", max(3.0, 5.0 * s)))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    yy, xx = np.indices((h, w), dtype=np.float32)
    x_right = int(meta.get("x_right", int(0.2 * w)))
    x_lim = int(x_right + 48 * s)
    # 真黃字：高飽和；米色天花常落在 H12-42 但 S 較低 → 不可當 yel
    yel_chroma = (
        (hsv[:, :, 0] >= 18)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] > 110)
        & (hsv[:, :, 2] > 140)
    )
    yel_any = yel_chroma | ((left_text_mask > 0) & (hsv[:, :, 1] > 70) & (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42))
    y_line = a_sl * xx + b_inter
    k_guard = 1.35
    guard_half = max(2.5, float(trim_half) * k_guard)
    trim_guard = (np.abs(yy - y_line) <= guard_half) & (xx < x_lim)
    # 水平頂框：只護深棕，膨脹後仍必須 L 偏低，禁吃亮米色
    top_dark = (
        ceiling_smooth
        & (xx < x_lim)
        & (L < 85.0)
        & (yy < (0.22 * h))
    )
    if np.any(top_dark):
        top_guard = cv2.dilate(top_dark.astype(np.uint8), np.ones((odd(3 * s), odd(7 * s)), np.uint8), 1) > 0
        top_guard = top_guard & (L < 100.0) & ceiling_smooth
    else:
        top_guard = np.zeros((h, w), dtype=bool)
    # 只護「深棕線腳核心」，亮側／黃字穿過帶仍交給天花平面填
    keep_guard = ((trim_guard & (L < 110.0)) | top_guard) & (~yel_chroma) & (left_text_mask == 0)

    seed = ((left_text_mask > 0) | yel_any | yel_chroma | pre_text) & (
        (ceiling_smooth | trim_guard | top_guard) & (xx < x_lim)
    )
    m_raw = (
        cv2.dilate(seed.astype(np.uint8), np.ones((odd(9 * s), odd(9 * s)), np.uint8), 1) > 0
    )
    soft_ex = cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8), 1) > 0
    m = m_raw & (ceiling_smooth | trim_guard | top_guard) & (xx < x_lim)
    m_ceil_smooth = m

    repaired = out.astype(np.float32)
    src_f = frame.astype(np.float32)

    # --- 1) 天花寫入嚴格避開 keep_guard ---
    top_band = yy < (0.28 * h)
    x_med_c = float(np.median(xx[ceiling_smooth])) if np.any(ceiling_smooth) else (0.5 * w)
    ref_pool = (
        ceiling_smooth
        & (~keep_guard)
        & (~yel_chroma)
        & (left_text_mask == 0)
        & (top_band | (xx > x_med_c))
        & (L > 110.0)
    )
    if np.count_nonzero(ref_pool) < 50:
        ref_pool = ceiling_smooth & (~keep_guard) & (~yel_chroma) & (L > 120.0)
    if np.any(ref_pool):
        p75_L = float(np.percentile(L[ref_pool], 75))
        p50_L = float(np.percentile(L[ref_pool], 50))
    else:
        p75_L, p50_L = 165.0, 155.0
    L_ceil_min = max(130.0, min(p50_L * 0.88, p75_L * 0.85))
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    grad_th = float(np.percentile(grad_mag[ref_pool], 45)) if np.any(ref_pool) else 8.0
    # 來源池：禁字罩／禁線腳／禁真黃；米色低 S 高 L 必須可進池
    bright_plane = (
        ceiling_smooth
        & (~keep_guard)
        & (~yel_chroma)
        & (left_text_mask == 0)
        & (L >= L_ceil_min)
        & (grad_mag <= max(4.0, grad_th * 1.35))
    )
    if np.count_nonzero(bright_plane) < 40:
        bright_plane = ceiling_smooth & (~keep_guard) & (~yel_chroma) & (L >= L_ceil_min)
    c_tgt = (m & ceiling_smooth & (~keep_guard)) | (
        m & ceiling_smooth & (yel_chroma | (left_text_mask > 0)) & (L >= 90.0)
    )
    c_tgt = c_tgt & (~top_guard)
    # 早期 nearest 勿填靠近斜線腳：留給後期 tone_field，避免米色方塊先咬斷線腳
    a0 = float(meta.get("a_slope", 0.77))
    b0 = float(meta.get("b_inter", 0.0))
    th0 = float(meta.get("trim_half", max(3.0, 5.0 * s)))
    c_tgt = c_tgt & (np.abs(yy - (a0 * xx + b0)) > max(4.0, th0 * 1.05))
    if np.any(c_tgt) and np.any(bright_plane):
        cy, cx = np.where(bright_plane)
        step = max(1, len(cx) // 2000)
        sx_p, sy_p = cx[::step], cy[::step]
        A = np.column_stack(
            [np.ones(sx_p.shape[0], dtype=np.float64), sx_p.astype(np.float64), sy_p.astype(np.float64)]
        )
        coeffs_L, *_ = np.linalg.lstsq(A, L[sy_p, sx_p].astype(np.float64), rcond=None)
        # 色度取中位，但壓低 B 避免 HSV 假黃
        med_A = float(np.median(lab[bright_plane, 1]))
        # 色度完全換成亮米色中位（禁殘留黃字 B 通道）；B 硬上限防 left_yel 假陽／真殘黃
        med_B = float(min(np.median(lab[bright_plane, 2]), 142.0))
        out_lab = cv2.cvtColor(
            np.clip(repaired, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB
        ).astype(np.float32)
        ys_t, xs_t = np.where(c_tgt)
        L_pred = np.clip(
            coeffs_L[0] + coeffs_L[1] * xs_t.astype(np.float64) + coeffs_L[2] * ys_t.astype(np.float64),
            L_ceil_min,
            245.0,
        )
        rad_c = max(14.0, 36.0 * s)
        rad2 = rad_c * rad_c
        for i, (y, x) in enumerate(zip(ys_t.tolist(), xs_t.tolist())):
            d2 = (cy - y) ** 2 + (cx - x) ** 2
            near = d2 <= rad2
            if np.any(near):
                ww = 1.0 / (d2[near] + 1.0)
                L_pred[i] = 0.55 * float(np.average(L[cy[near], cx[near]], weights=ww)) + 0.45 * L_pred[i]
            out_lab[y, x, 0] = max(float(L_pred[i]), L_ceil_min)
            out_lab[y, x, 1] = med_A
            out_lab[y, x, 2] = med_B
        repaired = cv2.cvtColor(
            np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
        ).astype(np.float32)

    # --- 2) 後寫連續線腳骨架（斜向 + 頂框），只從乾淨深棕 ---
    trim_skel = (
        (np.abs(yy - y_line) <= max(1.5, float(trim_half) * 0.95)) & m & (xx < x_lim)
    ) | (top_guard & m)
    trim_clean_src = (
        (np.abs(yy - y_line) <= max(2.0, float(trim_half) * 1.15))
        | top_guard
    ) & (~m_raw) & (~yel_any) & (L < 125.0) & (L > 8.0) & (xx < x_lim)
    if not np.any(trim_clean_src):
        trim_clean_src = (
            (np.abs(yy - y_line) <= max(2.5, float(trim_half) * 1.4)) | top_guard
        ) & (left_text_mask == 0) & (~yel_any) & (L < 130.0) & (xx < x_lim)
    if np.any(trim_skel) and np.any(trim_clean_src):
        sy, sx = np.where(trim_clean_src)
        sk = sy.astype(np.float64) - a_sl * sx.astype(np.float64)
        for y, x in zip(*np.where(trim_skel)):
            idx = int(
                np.argmin(
                    (sy - y) ** 2
                    + (sx - x) ** 2
                    + 6.0 * (sk - (float(y) - a_sl * float(x))) ** 2
                )
            )
            repaired[y, x] = src_f[int(sy[idx]), int(sx[idx])]
        # 再沿整條斜線用剖面中位補洞（保證連續）
        xs_line = np.where(np.any(trim_guard, axis=0))[0]
        half_w = int(max(1, round(guard_half * 0.85)))
        default_dark = np.median(src_f[trim_clean_src], axis=0).astype(np.float32)
        for x in xs_line.tolist():
            y0 = int(round(a_sl * x + b_inter))
            for dy in range(-half_w, half_w + 1):
                y = y0 + dy
                if y < 0 or y >= h or x >= x_lim:
                    continue
                if not m[y, x]:
                    continue
                if not trim_guard[y, x]:
                    continue
                # 若仍偏亮（被米色咬），強制深棕
                if ceiling_smooth[y, x] and (L[y, x] >= L_ceil_min) and (not trim_guard[y, x]):
                    continue  # 絕不把亮天花蓋成深棕
                if float(np.mean(repaired[y, x])) > 95.0 or trim_skel[y, x]:
                    near = (np.abs(sx - x) <= max(8, int(18 * s))) & (
                        np.abs((sy.astype(np.float64) - a_sl * sx) - (y - a_sl * x)) <= 2.0
                    )
                    if np.any(near):
                        repaired[y, x] = np.median(src_f[sy[near], sx[near]], axis=0)
                    else:
                        repaired[y, x] = default_dark
        m_ceil_smooth = m | trim_skel

    # NEWPATH：停用舊天花平面／線腳骨架寫入；out 維持木牆 work_img，僅接 desk/sub
    out = out.astype(np.uint8)
    m_ceil_smooth = np.zeros((h, w), dtype=bool)

    # desk
    m_desk = ((left_text_mask > 0) & desk_band).astype(np.uint8)
    # 桌帶同樣鎖右界：黃直題外接框右緣 +16s（防香爐／木座高光）
    yel_cols = np.where(
        np.any(
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 45)
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 110)
            & (xx < int(meta.get("x_wall_end", w // 6))),
            axis=0,
        )
    )[0]
    if yel_cols.size:
        m_desk[:, min(w, int(yel_cols.max()) + int(round(16 * s))) :] = 0
    if np.any(m_desk):
        clean_desk, _ = build_frozen_clean_pool(left_text_mask, desk_band, s)
        y_desk = int(meta.get("y_desk", int(round(0.755 * h))))
        desk_pref_y = int(y_desk - round(4 * s))
        n_ref = max(5, int(round(7 * s)))
        max_dx = int(110 * s)
        filled = np.zeros((h, w), dtype=np.uint8)
        unresolved = np.zeros((h, w), dtype=np.uint8)
        before_desk = out.copy()
        patched = out.copy()
        ys_d, xs_d = np.where(m_desk > 0)
        # 右側桌面優先／雙側內插，避免左側暗牆陰影被水平拉成深色方塊
        for y, x in zip(ys_d.tolist(), xs_d.tolist()):
            cxs = np.where(clean_desk[y])[0]
            if cxs.size == 0:
                unresolved[y, x] = 255
                continue
            cL = cxs[cxs < x]
            cR = cxs[cxs > x]
            col = None
            if cR.size and int(cR[0] - x) <= max_dx:
                uR = cR[:n_ref]
                col_R = np.median(frame[y, uR].astype(np.float32), axis=0)
                if y >= desk_pref_y:
                    col = col_R
                elif cL.size and int(x - cL[-1]) <= max_dx:
                    uL = cL[-n_ref:]
                    col_L = np.median(frame[y, uL].astype(np.float32), axis=0)
                    if abs(float(col_R.mean()) - float(col_L.mean())) <= 18.0:
                        xLm, xRm = float(np.mean(uL)), float(np.mean(uR))
                        t = float(np.clip((x - xLm) / max(xRm - xLm, 1.0), 0.0, 1.0))
                        col = (1.0 - t) * col_L + t * col_R
                    else:
                        col = col_R
                else:
                    col = col_R
            elif cL.size and int(x - cL[-1]) <= max_dx:
                uL = cL[-n_ref:]
                col = np.median(frame[y, uL].astype(np.float32), axis=0)
            if col is None:
                unresolved[y, x] = 255
            else:
                patched[y, x] = np.clip(col, 0, 255).astype(np.uint8)
                filled[y, x] = 255
        if np.any(unresolved):
            telea_d = cv2.inpaint(
                patched, unresolved, inpaintRadius=max(3, int(round(3 * s))), flags=cv2.INPAINT_TELEA
            )
            patched = np.where(unresolved[:, :, None] > 0, telea_d, patched)
            filled = np.maximum(filled, unresolved)
        # 羽化對「修補前底」混合，禁止對原字幀混合（否則會把黃白字貼回）
        if np.any(filled):
            soft = cv2.GaussianBlur(filled.astype(np.float32) / 255.0, (0, 0), 1.2)
            soft = np.clip(soft, 0.0, 1.0)[:, :, None]
            out = np.clip(
                patched.astype(np.float32) * soft
                + before_desk.astype(np.float32) * (1.0 - soft),
                0,
                255,
            ).astype(np.uint8)
        else:
            out = patched

    # subtitle
    m_sub = (sub_text_mask > 0).astype(np.uint8) * 255
    if np.any(m_sub):
        base_sub = cv2.inpaint(
            out, m_sub, inpaintRadius=max(2, int(round(3 * s))), flags=cv2.INPAINT_NS
        )
        k_o = np.ones((odd(13 * s), odd(13 * s)), np.uint8)
        k_i = np.ones((odd(5 * s), odd(5 * s)), np.uint8)
        ring = (cv2.dilate(m_sub, k_o, 1) > 0) & (cv2.dilate(m_sub, k_i, 1) == 0)
        hsv_b = cv2.cvtColor(base_sub, cv2.COLOR_BGR2HSV)
        lab_b = cv2.cvtColor(base_sub, cv2.COLOR_BGR2LAB)[:, :, 2]
        ring_v_p85 = float(np.percentile(hsv_b[:, :, 2][ring], 85)) if np.any(ring) else 95.0
        ring_b_p90 = float(np.percentile(lab_b[ring], 90)) if np.any(ring) else 140.0
        bad_sub = (m_sub > 0) & (
            (hsv_b[:, :, 2] > ring_v_p85 + 22.0) | (lab_b > max(145.0, ring_b_p90 + 12.0))
        )
        if np.any(bad_sub):
            safe_sub = cv2.inpaint(
                out, m_sub, inpaintRadius=max(4, int(round(5 * s))), flags=cv2.INPAINT_TELEA
            )
            base_sub[bad_sub] = safe_sub[bad_sub]
        out = np.where(m_sub[:, :, None] > 0, base_sub, out)

    # fix243 凍結：d<=0 天花／斜線腳／凹框交 NEWPATH3；禁止再往此段疊刀
    # fix243 凍結：d<=0 天花／斜線腳／凹框交 NEWPATH3；禁止再往此段疊刀
    left_zone = xx < x_lim
    cur = out.astype(np.uint8)
    repaired, m_up_u8 = apply_newpath(
        frame,
        cur,
        left_text_mask,
        left_zone,
        float(a_sl),
        float(b_inter),
        float(s),
    )
    return repaired.astype(np.uint8), m_up_u8



def evaluate_frame_quality(
    orig: np.ndarray, res: np.ndarray, wall_text_mask: np.ndarray, clean_pool: np.ndarray
):
    g_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_res = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = (wall_text_mask > 0).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    inner_ring = (m - cv2.erode(m, k3, 1)) > 0
    outer_ring = (cv2.dilate(m, k3, 1) - m) > 0
    outer_mean_map = cv2.boxFilter(
        g_res * outer_ring.astype(np.float32), -1, (3, 3), normalize=False
    ) / np.maximum(
        cv2.boxFilter(outer_ring.astype(np.float32), -1, (3, 3), normalize=False), 1e-3
    )
    seam_jump = (
        float(np.median(np.abs(g_res[inner_ring] - outer_mean_map[inner_ring])))
        if np.any(inner_ring)
        else 0.0
    )
    std_res = float(np.std(g_res[m > 0])) if np.any(m > 0) else 0.0
    std_ref = float(np.std(g_orig[clean_pool])) if np.any(clean_pool) else 1.0
    contrast_ratio = std_res / max(std_ref, 1e-3)

    gx_r = np.abs(cv2.Sobel(g_res, cv2.CV_32F, 1, 0, ksize=3))
    gy_r = np.abs(cv2.Sobel(g_res, cv2.CV_32F, 0, 1, ksize=3))
    gx_o = np.abs(cv2.Sobel(g_orig, cv2.CV_32F, 1, 0, ksize=3))
    gy_o = np.abs(cv2.Sobel(g_orig, cv2.CV_32F, 0, 1, ksize=3))
    hf_x_ratio = float(np.mean(gx_r[m > 0])) / max(float(np.mean(gx_o[clean_pool])), 1e-3) if np.any(m > 0) and np.any(clean_pool) else 1.0
    # aniso 在 erode(mask) 內核量測，排除「修補|原圖」接縫假 |Gy|（Gemini）
    s_an = orig.shape[1] / 1280.0
    k_seam = odd(13 * s_an)
    core_m = cv2.erode(m, np.ones((k_seam, k_seam), np.uint8), 1) > 0
    if not np.any(core_m):
        core_m = m > 0
    # 僅對修補結果折減木條自身 Gy；ref 維持原定義以免比值被抬高的分母壓低
    gy_r_eff = np.where(gx_r >= 1.5 * gy_r, gy_r * 0.20, gy_r)
    aniso_res = (
        float(np.mean(gx_r[core_m])) / max(float(np.mean(gy_r_eff[core_m])), 1e-3)
        if np.any(core_m)
        else 1.0
    )
    aniso_ref = (
        float(np.mean(gx_o[clean_pool])) / max(float(np.mean(gy_o[clean_pool])), 1e-3)
        if np.any(clean_pool)
        else 1.0
    )
    aniso_ratio = aniso_res / max(aniso_ref, 1e-3)

    hsv_r = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)
    lab_b_r = cv2.cvtColor(res, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
    b_ref = (
        float(np.median(cv2.cvtColor(orig, cv2.COLOR_BGR2LAB)[:, :, 2][clean_pool]))
        if np.any(clean_pool)
        else 132.0
    )
    v_ref = float(np.percentile(g_orig[clean_pool], 95)) if np.any(clean_pool) else 140.0
    still_yellow = (lab_b_r >= max(144.0, b_ref + 14.0)) & (hsv_r[:, :, 1] >= 65) & (
        hsv_r[:, :, 2] >= 115
    )
    still_white = (hsv_r[:, :, 1] <= 65) & (hsv_r[:, :, 2] >= max(175.0, v_ref + 35.0))
    residual_rate = float(np.count_nonzero((still_yellow | still_white) & (m > 0))) / max(
        int(np.count_nonzero(m > 0)), 1
    )
    passed = (
        (seam_jump <= 4.5)
        and (0.75 <= contrast_ratio <= 1.25)
        and (residual_rate < 0.005)
        and (0.80 <= hf_x_ratio <= 1.25)
        and (aniso_ratio >= 0.75)
    )
    return passed, {
        "seam_jump": seam_jump,
        "contrast_ratio": contrast_ratio,
        "residual_rate": residual_rate,
        "hf_x_ratio": hf_x_ratio,
        "aniso_ratio": aniso_ratio,
    }


def _erase_universal_core(frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """凍結版 fix243 核心（假設輸入已是 Active ROI）。"""
    orig = frame
    wall_region, ceiling_band, desk_band, geo = estimate_three_regions(orig)
    left_m, sub_m = estimate_text_masks_adaptive(orig, geo)
    work, wall_target = repair_wall_region(orig, left_m, wall_region, geo)
    final, ceil_target = repair_non_wall_branches(
        orig, work, left_m, sub_m, ceiling_band, desk_band, geo
    )
    # 含木牆／天花板寬罩，避免修補被鎖回原字
    union = (
        (wall_target > 0) | (left_m > 0) | (sub_m > 0) | (ceil_target > 0)
    ).astype(np.uint8) * 255
    final = np.where(union[:, :, None] > 0, final, orig).astype(np.uint8)

    # WALL_P2_PHASELOCK 已負責木牆寬洞相位／色度；不再跑舊 KNIFE147 左緣週期再注 HP
    s = orig.shape[1] / 1280.0

    clean_pool, _ = build_frozen_clean_pool(left_m, wall_region, s)
    wall_text = (wall_target > 0).astype(np.uint8) * 255
    passed, q = evaluate_frame_quality(orig, final, wall_text, clean_pool)
    # Gemini fix41：僅當 hf／contrast 過衝時條件式收斂（gao 不觸發）
    if (q["contrast_ratio"] > 1.18) or (q["hf_x_ratio"] > 1.18):
        lab_f = cv2.cvtColor(final, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_cur = lab_f[:, :, 0]
        l_blur = cv2.GaussianBlur(l_cur, (0, 0), max(1.0, 1.4 * s))
        hf_map = l_cur - l_blur
        gain_hf = float(
            np.clip(
                1.12 / max(float(q["hf_x_ratio"]), float(q["contrast_ratio"]), 1e-3),
                0.55,
                0.90,
            )
        )
        l_v = cv2.GaussianBlur(l_cur, (1, odd(5 * s)), 0)
        l_adj = 0.75 * (l_blur + gain_hf * hf_map) + 0.25 * l_v
        work_m = wall_target > 0
        lab_f[:, :, 0] = np.where(work_m, np.clip(l_adj, 0, 255), l_cur)
        damp = cv2.cvtColor(lab_f.astype(np.uint8), cv2.COLOR_LAB2BGR)
        final = np.where(union[:, :, None] > 0, damp, orig).astype(np.uint8)
        passed, q = evaluate_frame_quality(orig, final, wall_text, clean_pool)
    # 殘白／殘黃像素：用同欄上下非殘像素插值蓋掉（壓 residual）
    if q["residual_rate"] >= 0.0045:
        hsv_f = cv2.cvtColor(final, cv2.COLOR_BGR2HSV)
        lab_fb = cv2.cvtColor(final, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
        g_f = cv2.cvtColor(final, cv2.COLOR_BGR2GRAY).astype(np.float32)
        v_ref = float(np.percentile(g_f[clean_pool], 95)) if np.any(clean_pool) else 140.0
        b_ref = (
            float(np.median(cv2.cvtColor(orig, cv2.COLOR_BGR2LAB)[:, :, 2][clean_pool]))
            if np.any(clean_pool)
            else 132.0
        )
        still = (
            ((hsv_f[:, :, 1] <= 65) & (hsv_f[:, :, 2] >= max(175.0, v_ref + 35.0)))
            | (
                (lab_fb >= max(144.0, b_ref + 14.0))
                & (hsv_f[:, :, 1] >= 65)
                & (hsv_f[:, :, 2] >= 115)
            )
        ) & (wall_target > 0)
        if np.any(still):
            lab_fix = cv2.cvtColor(final, cv2.COLOR_BGR2LAB).astype(np.float32)
            ys_s, xs_s = np.where(still)
            for y, x in zip(ys_s.tolist(), xs_s.tolist()):
                up = y - 1
                while up >= 0 and still[up, x]:
                    up -= 1
                dn = y + 1
                while dn < final.shape[0] and still[dn, x]:
                    dn += 1
                if up >= 0 and dn < final.shape[0]:
                    lab_fix[y, x] = 0.5 * lab_fix[up, x] + 0.5 * lab_fix[dn, x]
                elif up >= 0:
                    lab_fix[y, x] = lab_fix[up, x]
                elif dn < final.shape[0]:
                    lab_fix[y, x] = lab_fix[dn, x]
            fixed = cv2.cvtColor(lab_fix.astype(np.uint8), cv2.COLOR_LAB2BGR)
            final = np.where(still[:, :, None], fixed, final)
            final = np.where(union[:, :, None] > 0, final, orig).astype(np.uint8)
            passed, q = evaluate_frame_quality(orig, final, wall_text, clean_pool)
    x1 = int(geo["x_wall_end"])
    # fix148：左牆殘黃即使不在 union 也必須蓋掉（未罩到的字腳）
    # fix218：僅 d>0 木牆側；禁在天花／線腳用深棕中位回填（會造棕上亮）
    hsv_left = cv2.cvtColor(final, cv2.COLOR_BGR2HSV)
    yy_e, xx_e = np.indices(final.shape[:2], dtype=np.float32)
    d_e = yy_e - (
        float(geo.get("a_slope", 0.77)) * xx_e + float(geo.get("b_inter", 0.0))
    )
    yel_m = (
        (np.arange(final.shape[1])[None, :] < max(x1 + int(24 * s), 1))
        & (hsv_left[:, :, 0] >= 18)
        & (hsv_left[:, :, 0] <= 38)
        & (hsv_left[:, :, 1] >= 110)
        & (hsv_left[:, :, 2] >= 140)
        & (d_e > 0.0)
    )
    if np.any(yel_m):
        lab_y = cv2.cvtColor(final, cv2.COLOR_BGR2LAB).astype(np.float32)
        yy_i, xx_i = np.indices(final.shape[:2])
        for x in np.unique(np.where(yel_m)[1]):
            ys = np.where(yel_m[:, x])[0]
            col_ok = (~yel_m[:, x]) & (lab_y[:, x, 0] < 120) & (xx_i[:, x] < x1 + int(40 * s))
            if np.any(col_ok):
                med = np.median(lab_y[col_ok, x], axis=0)
            else:
                med = np.array([40.0, 128.0, 128.0], dtype=np.float32)
            lab_y[ys, x] = med
        final = cv2.cvtColor(np.clip(lab_y, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        passed, q = evaluate_frame_quality(orig, final, wall_text, clean_pool)
        if (q["contrast_ratio"] > 1.18) or (q["hf_x_ratio"] > 1.18):
            lab_f2 = cv2.cvtColor(final, cv2.COLOR_BGR2LAB).astype(np.float32)
            l_cur = lab_f2[:, :, 0]
            l_blur = cv2.GaussianBlur(l_cur, (0, 0), max(1.0, 1.4 * s))
            hf_map = l_cur - l_blur
            gain_hf = float(
                np.clip(
                    1.12 / max(float(q["hf_x_ratio"]), float(q["contrast_ratio"]), 1e-3),
                    0.55,
                    0.90,
                )
            )
            l_v = cv2.GaussianBlur(l_cur, (1, odd(5 * s)), 0)
            l_adj = 0.75 * (l_blur + gain_hf * hf_map) + 0.25 * l_v
            work_m = wall_target > 0
            lab_f2[:, :, 0] = np.where(work_m, np.clip(l_adj, 0, 255), l_cur)
            damp = cv2.cvtColor(lab_f2.astype(np.uint8), cv2.COLOR_LAB2BGR)
            final = np.where(union[:, :, None] > 0, damp, final).astype(np.uint8)
            final = np.where(
                yel_m[..., None],
                cv2.cvtColor(np.clip(lab_y, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR),
                final,
            )
            passed, q = evaluate_frame_quality(orig, final, wall_text, clean_pool)
    yel = int(
        cv2.inRange(
            cv2.cvtColor(final[:, : max(x1, 1)], cv2.COLOR_BGR2HSV),
            (18, 110, 140),
            (38, 255, 255),
        ).sum()
        // 255
    )
    from newpath_ceil import get_last_newpath_health

    d_bot = float(geo.get("d_bot_off", float("nan")))
    d_bot_s = float(d_bot / s) if np.isfinite(d_bot) and s > 0 else float("nan")
    np_h = get_last_newpath_health()
    a_sl_h = float(geo.get("a_slope", np_h.get("a_t", 0.77)))
    h_med = np_h.get("h_trim_med_px")
    h_perp = (
        float(h_med) / float(np.hypot(1.0, a_sl_h))
        if h_med is not None and np.isfinite(float(h_med))
        else float("nan")
    )
    h_perp_s = float(h_perp / s) if np.isfinite(h_perp) and s > 0 else float("nan")
    ceil_health = {
        "d_bot_off_px": d_bot,
        "d_bot_off_over_s": d_bot_s,
        "d_bot_near_cap": bool(np.isfinite(d_bot_s) and d_bot_s >= 15.2),
        "used_fallback": bool(geo.get("used_fallback", False)),
        "h_trim_med_px": h_med,
        "h_trim_over_s": np_h.get("h_trim_over_s"),
        "h_perp_over_s": h_perp_s,
        "h_trim_ok": bool(
            np.isfinite(h_perp_s) and 6.5 <= h_perp_s <= 13.0
        ),
        "has_upper_mold": np_h.get("has_upper_mold"),
        "ceil_trim_frozen": True,
    }
    meta = {
        "mask_px": int(union.sum() // 255),
        "left_yel": yel,
        "seam_jump": q["seam_jump"],
        "contrast_ratio": q["contrast_ratio"],
        "residual_rate": q["residual_rate"],
        "hf_x_ratio": q["hf_x_ratio"],
        "aniso_ratio": q["aniso_ratio"],
        "ghost_ok": bool(passed),
        "geo": {k: v for k, v in geo.items() if k not in ("trim_band", "ceiling_smooth")},
        "ceil_health": ceil_health,
        "wall_p2": list(_LAST_WALL_P2_INFO),
        "locked": True,
        "rule": "universal_20261207_fix243_frozen",
    }
    return final, meta


def erase_universal(frame: np.ndarray) -> tuple[np.ndarray, dict]:
    """外層：Active ROI 去黑邊 + Catalog-A 閘門 → 凍結 fix243。"""
    from active_roi_gate import run_with_roi_and_gate

    return run_with_roi_and_gate(frame, _erase_universal_core)
