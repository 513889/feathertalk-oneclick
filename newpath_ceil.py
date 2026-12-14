# NEWPATH3（fix243 凍結封版）：亮天花先決真上緣 + 凹框斜邊保護 + 非對稱防暗暈膜
# 凍結範圍：d<=0 天花／斜線腳／凹框；禁止再往本檔疊新刀。跨集只做健康監控。
from __future__ import annotations

import cv2
import numpy as np

# 最近一次 NEWPATH3 健康指標（供 erase_universal / 跨集監控讀取）
_LAST_NEWPATH_HEALTH: dict = {}


def get_last_newpath_health() -> dict:
    return dict(_LAST_NEWPATH_HEALTH)


def apply_newpath(
    orig: np.ndarray,
    cur: np.ndarray,
    left_text_mask: np.ndarray,
    left_zone: np.ndarray,
    a: float,
    b: float,
    s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (repaired, m_up_u8)。只改 m_up；d<=0 非字區鎖回 orig；不碰 d>0。"""
    H, W = cur.shape[:2]
    yy, xx = np.indices((H, W), dtype=np.float32)
    d = yy - (a * xx + b)
    up_zone = (d <= 0.0) & left_zone

    repaired = cur.copy()
    repaired[up_zone] = orig[up_zone]

    lab_orig = cv2.cvtColor(orig, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_L = lab_orig[:, :, 0]
    lab_b = lab_orig[:, :, 2]

    t_base = (left_text_mask > 0) & up_zone
    k_h = max(3, int(round(3.5 * s)) | 1)
    ring_h = (
        (cv2.dilate(t_base.astype(np.uint8), np.ones((k_h, k_h), np.uint8), 1) > 0)
        & (~t_base)
        & up_zone
    )
    k_ref = max(3, int(round(9 * s)) | 1)
    near_ref = (
        (cv2.dilate(t_base.astype(np.uint8), np.ones((k_ref, k_ref), np.uint8), 1) > 0)
        & (~t_base)
        & up_zone
        & (d <= -2.0 * s)
    )
    if np.count_nonzero(near_ref & (lab_L > 70.0)) >= 12:
        L_ref = float(np.median(lab_L[near_ref & (lab_L > 70.0)]))
    elif np.any(up_zone & (lab_L > 70.0)):
        L_ref = float(np.median(lab_L[up_zone & (lab_L > 70.0)]))
    else:
        L_ref = 110.0
    soft = ring_h & (d <= -1.0 * s) & (lab_L < L_ref - 5.0) & (lab_L > 55.0)

    k_tr = max(3, int(round(10 * s)) | 1)
    trim_ref_m = (
        ~(
            cv2.dilate(t_base.astype(np.uint8), np.ones((k_tr, k_tr), np.uint8), 1).astype(
                bool
            )
        )
        & left_zone
        & (d <= 0.0)
        & (d >= -12.0 * s)
        & (lab_L < 60.0)
    )
    trim_b_med = (
        float(np.median(lab_b[trim_ref_m])) if np.any(trim_ref_m) else 134.0
    )
    k_h2 = max(3, int(round(5 * s)) | 1)
    ring_trim = (
        (cv2.dilate(t_base.astype(np.uint8), np.ones((k_h2, k_h2), np.uint8), 1) > 0)
        & (~t_base)
        & up_zone
    )
    halo_trim = ring_trim & (d >= -14.0 * s) & (lab_b > trim_b_med + 7.0)
    m_up = t_base | soft | halo_trim

    if not np.any(m_up):
        return repaired.astype(np.uint8), (m_up.astype(np.uint8) * 255)

    gx_L = cv2.Sobel(lab_L, cv2.CV_32F, 1, 0, ksize=3)
    gy_L = cv2.Sobel(lab_L, cv2.CV_32F, 0, 1, ksize=3)

    k_cln = max(3, int(round(10 * s)) | 1)
    clean = (
        ~(
            cv2.dilate(m_up.astype(np.uint8), np.ones((k_cln, k_cln), np.uint8), 1).astype(
                bool
            )
        )
        & left_zone
    )

    beam_rows = []
    for y in range(int(0.28 * H)):
        c = clean[y] & (d[y] < -12.0 * s)
        if int(c.sum()) >= max(6, int(8 * s)) and float(
            np.percentile(lab_L[y, c], 75)
        ) < 70.0:
            beam_rows.append(y)
    y_beam_bot = (max(beam_rows) + int(round(2.5 * s))) if beam_rows else 0

    m_trim_near = m_up & (d >= -20.0 * s)
    xs_near = np.where(np.any(m_trim_near, axis=0))[0]
    if xs_near.size:
        x_t0, x_t1 = int(xs_near.min()), int(xs_near.max())
    else:
        xs_all = np.where(m_up)[1]
        x_t0, x_t1 = int(xs_all.min()), int(xs_all.max())

    corr_hi = (
        clean
        & (yy > y_beam_bot + 3.0 * s)
        & (d < -12.0 * s)
        & (d > -38.0 * s)
    )
    L_ceil_global = (
        float(np.percentile(lab_L[corr_hi], 70))
        if np.count_nonzero(corr_hi) >= 15
        else 110.0
    )

    def _scan_trim_top_down(x_lo_f: int, x_hi_f: int):
        pts = []
        abv_span = max(3, int(round(4.0 * s)))
        for x in range(max(int(0.01 * W), x_lo_f), min(W - 1, x_hi_f) + 1):
            y0 = int(round(a * x + b))
            r_up = max(y_beam_bot + 2, y0 - int(round(22 * s)))
            r_dn = min(H - 3, y0 - max(2, int(round(2.5 * s))))
            if r_dn <= r_up + 4 or float(
                np.mean(clean[r_up : min(H, y0 + 1), x].astype(np.float32))
            ) < 0.85:
                continue
            c_top_end = max(r_up + 3, y0 - int(round(9 * s)))
            L_col_ceil = float(
                np.percentile(lab_L[r_up : min(c_top_end, r_dn + 1), x], 80)
            )
            L_col_ceil = max(L_col_ceil, L_ceil_global - 18.0)
            L_col_dk = float(
                np.percentile(
                    lab_L[max(r_up, y0 - int(round(8 * s))) : min(H, y0 + 1), x],
                    20,
                )
            )
            if (L_col_ceil - L_col_dk) <= 22.0 or L_col_dk >= 65.0:
                continue
            L_mid = 0.5 * (L_col_ceil + L_col_dk)
            for y in range(r_up + 3, r_dn + 1):
                if not (
                    bool(clean[y - 1, x])
                    and bool(clean[y, x])
                    and bool(clean[y + 1, x])
                ):
                    continue
                y_abv0 = max(r_up, y - abv_span)
                if y - 1 <= y_abv0 or float(
                    np.min(lab_L[y_abv0 : y - 1, x])
                ) < (L_col_ceil - 16.0):
                    continue
                g0 = float(gy_L[y, x])
                if (
                    g0 < -14.0
                    and g0 <= float(gy_L[y - 1, x])
                    and g0 <= float(gy_L[y + 1, x])
                ):
                    if (float(lab_L[y - 2, x]) - float(lab_L[y + 2, x])) > 18.0 and float(
                        lab_L[y + 2, x]
                    ) < (L_mid + 8.0):
                        gm, gp = float(gy_L[y - 1, x]), float(gy_L[y + 1, x])
                        den = gm - 2.0 * g0 + gp
                        sub = (
                            float(np.clip(0.5 * (gm - gp) / den, -0.5, 0.5))
                            if abs(den) > 1e-4
                            else 0.0
                        )
                        ysub = float(y) + sub
                        if 3.0 * s <= ((a * x + b) - ysub) <= 18.0 * s:
                            pts.append((float(x), ysub))
                            break
        return pts

    pts_L = _scan_trim_top_down(
        x_t0 - int(round(38 * s)), x_t0 - max(2, int(round(3 * s)))
    )
    pts_R = _scan_trim_top_down(
        x_t1 + max(2, int(round(3 * s))), x_t1 + int(round(38 * s))
    )
    if len(pts_L) >= 3 and len(pts_R) >= 3:
        xL = float(np.median([p[0] for p in pts_L]))
        yL = a * xL + float(np.median([p[1] - a * p[0] for p in pts_L]))
        xR = float(np.median([p[0] for p in pts_R]))
        yR = a * xR + float(np.median([p[1] - a * p[0] for p in pts_R]))
        a_t = (yR - yL) / max(xR - xL, 1.0)
        b_t = yL - a_t * xL
        if abs(a_t - a) > 0.12:
            a_t, b_t = float(a), float(
                np.median([p[1] - a * p[0] for p in (pts_L + pts_R)])
            )
    elif pts_L or pts_R:
        a_t, b_t = float(a), float(
            np.median([p[1] - a * p[0] for p in (pts_L + pts_R)])
        )
    else:
        a_t, b_t = float(a), float(b - 7.5 * s)

    y_bot_x = a * xx + b
    y_top_x = a_t * xx + b_t
    h_trim_map = np.maximum(y_bot_x - y_top_x, 3.0 * s)
    v_map = (yy - y_top_x) / h_trim_map

    corr_seed = (
        clean
        & (yy > y_beam_bot + 2.0 * s)
        & (v_map < -0.5)
        & (v_map > -5.5)
    )
    L_corr_ref = (
        float(np.median(lab_L[corr_seed]))
        if np.count_nonzero(corr_seed) >= 15
        else L_ceil_global
    )
    L_mold_thr = min(88.0, L_corr_ref - 16.0)

    up_pts = []
    lz_xs = np.where(left_zone)[1]
    x_lmin, x_lmax = int(lz_xs.min()), int(lz_xs.max())
    step_x = max(1, int(round(2 * s)))
    for x in range(
        max(2, x_lmin + int(round(4 * s))),
        min(W - 2, x_lmax - int(round(2 * s))),
        step_x,
    ):
        yt_c = int(round(a_t * x + b_t))
        y_st = yt_c - max(6, int(round(8 * s)))
        y_en = y_beam_bot + max(6, int(round(8 * s)))
        if y_st <= y_en + 4:
            continue
        for y in range(min(H - 3, y_st), y_en, -1):
            if not (
                bool(clean[y - 1, x]) and bool(clean[y, x]) and bool(clean[y + 1, x])
            ):
                continue
            g_y, g_x = float(gy_L[y, x]), float(gx_L[y, x])
            if (
                g_y > 14.0
                and g_y >= float(gy_L[y - 1, x])
                and g_y >= float(gy_L[y + 1, x])
                and g_x < -4.0
            ):
                slope_loc = -g_x / max(g_y, 1e-4)
                if (
                    0.45 * a <= slope_loc <= 1.85 * a
                    and float(lab_L[y - 2, x]) < L_mold_thr
                    and (float(lab_L[y + 2, x]) - float(lab_L[y - 2, x])) > 14.0
                ):
                    gm, gp = float(gy_L[y - 1, x]), float(gy_L[y + 1, x])
                    den = gm - 2.0 * g_y + gp
                    sub = (
                        float(np.clip(0.5 * (gm - gp) / den, -0.5, 0.5))
                        if abs(den) > 1e-4
                        else 0.0
                    )
                    up_pts.append([float(x), float(y) + sub])
                    break

    has_upper_mold = False
    a_2, b_2 = float(a_t), float(
        b_t
        - max(
            55.0 * s,
            float(np.max(y_top_x[m_up] - yy[m_up])) + 12.0 * s,
        )
    )
    if len(up_pts) >= 8:
        arr_u = np.array(up_pts, dtype=np.float32)
        line = cv2.fitLine(arr_u, cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0_u, y0_u = [float(v) for v in np.asarray(line).reshape(-1)[:4]]
        if abs(vx) > 1e-4:
            ca2, cb2 = float(vy / vx), float(y0_u - (vy / vx) * x0_u)
            inl = arr_u[
                np.abs(arr_u[:, 1] - (ca2 * arr_u[:, 0] + cb2))
                <= max(2.5, 3.5 * s)
            ]
            if inl.shape[0] >= 6:
                line = cv2.fitLine(inl, cv2.DIST_HUBER, 0, 0.01, 0.01)
                vx, vy, x0_u, y0_u = [
                    float(v) for v in np.asarray(line).reshape(-1)[:4]
                ]
                if abs(vx) > 1e-4:
                    ca2, cb2 = float(vy / vx), float(y0_u - (vy / vx) * x0_u)
            mx_all = np.where(m_up)[1].astype(np.float32)
            gap_chk = (a_t * mx_all + b_t) - (ca2 * mx_all + cb2)
            if (
                0.50 * a <= ca2 <= 1.55 * a
                and float(np.percentile(gap_chk, 10)) >= 10.0 * s
            ):
                a_2, b_2 = ca2, cb2
                has_upper_mold = True

    y_2_x = a_2 * xx + b_2
    d2_map = yy - y_2_x
    gap_map = np.maximum(y_top_x - y_2_x, 8.0 * s)
    u_map = (y_top_x - yy) / gap_map

    I_trim_lab = lab_orig.copy()
    trim_valid = np.zeros((H, W), dtype=bool)
    v_grid = np.linspace(-0.95, 1.0, max(32, int(round(44 * s))) + 1, dtype=np.float32)

    def _extract_v_prof(xs_start: int, xs_end: int):
        xs_c = np.arange(max(0, xs_start), min(W, xs_end + 1), dtype=np.float32)
        if xs_c.size == 0:
            return None, None
        yt_c = a_t * xs_c + b_t
        ht_c = np.maximum((a * xs_c + b) - yt_c, 3.0 * s)
        ys_q = yt_c[None, :] + v_grid[:, None] * ht_c[None, :]
        y0 = np.floor(ys_q).astype(np.int32)
        fr = (ys_q - y0)[:, :, None]
        xi = xs_c.astype(np.int32)[None, :]
        in_b = (y0 >= max(y_beam_bot, 0)) & (y0 < H - 1)
        y0c = np.clip(y0, 0, H - 2)
        ok = in_b & clean[y0c, xi] & clean[y0c + 1, xi]
        if np.count_nonzero(ok) < max(10, int(8 * s)):
            return None, None
        samp = (1.0 - fr) * lab_orig[y0c, xi] + fr * lab_orig[y0c + 1, xi]
        bad_bright = (v_grid[:, None] >= 0.35) & (samp[:, :, 0] > 74.0)
        ok_f = ok & (~bad_bright)
        samp = samp.copy()
        samp[~ok_f] = np.nan
        with np.errstate(all="ignore"):
            p_lab = np.nanmedian(samp, axis=1)
        fin = np.isfinite(p_lab[:, 0])
        if np.count_nonzero(fin) < 6:
            return None, None
        idx_v = np.arange(v_grid.size, dtype=np.float32)
        for ch in range(3):
            p_lab[:, ch] = np.interp(idx_v, idx_v[fin], p_lab[fin, ch]).astype(
                np.float32
            )
        valid_x = np.where(
            np.sum(ok_f, axis=0) >= max(4, int(v_grid.size * 0.3))
        )[0]
        x_ref = (
            float(np.median(xs_c[valid_x]))
            if valid_x.size
            else float(np.median(xs_c))
        )
        return p_lab, x_ref

    if xs_near.size > 0:
        splits = np.where(np.diff(xs_near) > max(4, int(round(12 * s))))[0] + 1
        for seg in np.split(xs_near, splits):
            x0, x1 = int(seg[0]), int(seg[-1])
            pL, xL_r = _extract_v_prof(
                x0 - int(round(18 * s)), x0 - max(2, int(round(3 * s)))
            )
            if pL is None:
                pL, xL_r = _extract_v_prof(
                    x0 - int(round(38 * s)), x0 - max(2, int(round(3 * s)))
                )
            pR, xR_r = _extract_v_prof(
                x1 + max(2, int(round(3 * s))), x1 + int(round(18 * s))
            )
            if pR is None:
                pR, xR_r = _extract_v_prof(
                    x1 + max(2, int(round(3 * s))), x1 + int(round(38 * s))
                )
            if pL is None and pR is None:
                continue
            if pL is None:
                pL, xL_r = pR, float(x0)
            if pR is None:
                pR, xR_r = pL, float(x1)
            seg_t = m_up & (xx >= x0) & (xx <= x1) & (v_map >= -0.90)
            sy, sx = np.where(seg_t)
            if sy.size:
                t_x = np.clip(
                    (sx.astype(np.float32) - xL_r) / max(xR_r - xL_r, 1.0),
                    0.0,
                    1.0,
                )
                vs = np.clip(v_map[sy, sx], float(v_grid[0]), float(v_grid[-1]))
                for ch in range(3):
                    I_trim_lab[sy, sx, ch] = (1.0 - t_x) * np.interp(
                        vs, v_grid, pL[:, ch]
                    ) + t_x * np.interp(vs, v_grid, pR[:, ch])
                trim_valid[sy, sx] = True

    I_mold2_lab = lab_orig.copy()
    mold2_valid = np.zeros((H, W), dtype=bool)
    if has_upper_mold and np.any(m_up & (d2_map <= 4.5 * s)):
        d2_grid = np.linspace(
            -10.0 * s, 5.5 * s, max(24, int(round(32 * s))) + 1, dtype=np.float32
        )

        def _extract_d2_prof(xs_start: int, xs_end: int):
            xs_c = np.arange(max(0, xs_start), min(W, xs_end + 1), dtype=np.float32)
            if xs_c.size == 0:
                return None, None
            ys_q = (a_2 * xs_c + b_2)[None, :] + d2_grid[:, None]
            y0 = np.floor(ys_q).astype(np.int32)
            fr = (ys_q - y0)[:, :, None]
            xi = xs_c.astype(np.int32)[None, :]
            in_b = (y0 >= max(y_beam_bot, 0)) & (y0 < H - 1)
            y0c = np.clip(y0, 0, H - 2)
            ok = in_b & clean[y0c, xi] & clean[y0c + 1, xi]
            if np.count_nonzero(ok) < max(10, int(8 * s)):
                return None, None
            samp = (1.0 - fr) * lab_orig[y0c, xi] + fr * lab_orig[y0c + 1, xi]
            samp = samp.copy()
            samp[~ok] = np.nan
            with np.errstate(all="ignore"):
                p_lab = np.nanmedian(samp, axis=1)
            fin = np.isfinite(p_lab[:, 0])
            if np.count_nonzero(fin) < 6:
                return None, None
            idx_d = np.arange(d2_grid.size, dtype=np.float32)
            for ch in range(3):
                p_lab[:, ch] = np.interp(
                    idx_d, idx_d[fin], p_lab[fin, ch]
                ).astype(np.float32)
            valid_x = np.where(
                np.sum(ok, axis=0) >= max(4, int(d2_grid.size * 0.25))
            )[0]
            x_ref = (
                float(np.median(xs_c[valid_x]))
                if valid_x.size
                else float(np.median(xs_c))
            )
            return p_lab, x_ref

        xs_u2 = np.where(np.any(m_up & (d2_map <= 4.5 * s), axis=0))[0]
        splits2 = np.where(np.diff(xs_u2) > max(4, int(round(12 * s))))[0] + 1
        for seg in np.split(xs_u2, splits2):
            u0, u1 = int(seg[0]), int(seg[-1])
            pL2, xL2 = _extract_d2_prof(
                u0 - int(round(20 * s)), u0 - max(2, int(round(3 * s)))
            )
            pR2, xR2 = _extract_d2_prof(
                u1 + max(2, int(round(3 * s))), u1 + int(round(20 * s))
            )
            if pL2 is None and pR2 is None:
                continue
            if pL2 is None:
                pL2, xL2 = pR2, float(u0)
            if pR2 is None:
                pR2, xR2 = pL2, float(u1)
            seg_m2 = m_up & (xx >= u0) & (xx <= u1) & (d2_map <= 4.5 * s)
            sy, sx = np.where(seg_m2)
            if sy.size:
                t_x = np.clip(
                    (sx.astype(np.float32) - xL2) / max(xR2 - xL2, 1.0),
                    0.0,
                    1.0,
                )
                ds2 = np.clip(
                    d2_map[sy, sx], float(d2_grid[0]), float(d2_grid[-1])
                )
                for ch in range(3):
                    I_mold2_lab[sy, sx, ch] = (1.0 - t_x) * np.interp(
                        ds2, d2_grid, pL2[:, ch]
                    ) + t_x * np.interp(ds2, d2_grid, pR2[:, ch])
                mold2_valid[sy, sx] = True

    I_corr_lab = lab_orig.copy()
    m_corr = m_up & (v_map < -0.20)
    if np.any(m_corr):
        cy_m, cx_m = np.where(m_corr)
        max_dx = int(round(52 * s))
        x_lo = max(0, int(cx_m.min()) - max_dx)
        x_hi = min(W - 1, int(cx_m.max()) + max_dx)
        u_min = -0.08
        u_max = float(
            np.clip(np.percentile(u_map[m_corr], 99.5) + 0.06, 1.04, 1.35)
        )
        Nu = max(
            48,
            int(round(1.5 * float(np.median(gap_map[m_corr])) * (u_max - u_min))),
        )
        Nx = x_hi - x_lo + 1

        xs_r = np.arange(x_lo, x_hi + 1, dtype=np.float32)
        us_r = np.linspace(u_min, u_max, Nu, dtype=np.float32)
        yt_r = a_t * xs_r + b_t
        gap_r = np.maximum(yt_r - (a_2 * xs_r + b_2), 8.0 * s)
        map_x = np.broadcast_to(xs_r[None, :], (Nu, Nx)).astype(np.float32).copy()
        map_y = (yt_r[None, :] - us_r[:, None] * gap_r[None, :]).astype(np.float32)

        if has_upper_mold:
            is_upper_mold = (d2_map <= 1.5 * s) & (lab_L < L_mold_thr)
        else:
            is_upper_mold = np.zeros((H, W), dtype=bool)
        k_cln_c = max(5, int(round(14 * s)) | 1)
        clean_c = (
            ~(
                cv2.dilate(
                    m_up.astype(np.uint8),
                    np.ones((k_cln_c, k_cln_c), np.uint8),
                    1,
                ).astype(bool)
            )
            & left_zone
        )
        clean_corr = (
            clean_c
            & (yy > y_beam_bot + 1.0 * s)
            & (v_map < -0.20)
            & (~is_upper_mold)
        )

        rect_lab = cv2.remap(
            lab_orig, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        rect_cln = (
            cv2.remap(
                clean_corr.astype(np.uint8),
                map_x,
                map_y,
                cv2.INTER_NEAREST,
                borderValue=0,
            )
            > 0
        )
        rect_hol = (
            cv2.remap(
                m_corr.astype(np.uint8),
                map_x,
                map_y,
                cv2.INTER_NEAREST,
                borderValue=0,
            )
            > 0
        )
        rect_fill = rect_lab.copy()

        w_anc = max(4, int(round(8 * s)))
        row_slopes = np.full((Nu, 3), np.nan, dtype=np.float32)
        one_side_jobs = []
        for iu in range(Nu):
            if not np.any(rect_hol[iu]):
                continue
            c_idx = np.where(rect_cln[iu])[0]
            if c_idx.size == 0:
                continue
            h_idx = np.where(rect_hol[iu])[0]
            for run in np.split(h_idx, np.where(np.diff(h_idx) > 1)[0] + 1):
                j0, j1 = int(run[0]), int(run[-1])
                cL = c_idx[(c_idx < j0) & ((j0 - c_idx) <= max_dx)]
                cR = c_idx[(c_idx > j1) & ((c_idx - j1) <= max_dx)]
                if cL.size and cR.size:
                    uL, uR = cL[-w_anc:], cR[:w_anc]
                    vL = np.median(rect_lab[iu, uL], axis=0)
                    vR = np.median(rect_lab[iu, uR], axis=0)
                    jL, jR = float(np.mean(uL)), float(np.mean(uR))
                    t = np.clip(
                        (run.astype(np.float32) - jL) / max(jR - jL, 1.0),
                        0.0,
                        1.0,
                    )[:, None]
                    rect_fill[iu, run] = (1.0 - t) * vL[None, :] + t * vR[None, :]
                    row_slopes[iu] = (vR - vL) / max(jR - jL, 1.0)
                elif cL.size or cR.size:
                    side = cL[-w_anc:] if cL.size else cR[:w_anc]
                    one_side_jobs.append(
                        (
                            iu,
                            run,
                            np.median(rect_lab[iu, side], axis=0),
                            float(np.mean(side)),
                        )
                    )

        fin_sl = np.isfinite(row_slopes[:, 0])
        med_sl = (
            np.nanmedian(row_slopes[fin_sl], axis=0)
            if np.any(fin_sl)
            else np.zeros(3, np.float32)
        )
        cap_sl = np.array(
            [0.45 / max(s, 0.5), 0.15 / max(s, 0.5), 0.15 / max(s, 0.5)],
            np.float32,
        )
        for iu, run, v_anc, j_anc in one_side_jobs:
            nb = np.where(
                fin_sl
                & (np.abs(np.arange(Nu) - iu) <= max(6, int(round(10 * s))))
            )[0]
            sl = np.clip(
                np.median(row_slopes[nb], axis=0) if nb.size else med_sl,
                -cap_sl,
                cap_sl,
            )
            rect_fill[iu, run] = np.clip(
                v_anc[None, :]
                + (run.astype(np.float32) - j_anc)[:, None] * sl[None, :],
                0.0,
                255.0,
            )

        fu = np.clip(
            (u_map[cy_m, cx_m] - u_min) / (u_max - u_min) * (Nu - 1),
            0.0,
            Nu - 1.001,
        )
        u0 = fu.astype(np.int32)
        du = (fu - u0)[:, None]
        ix_q = np.clip(cx_m - x_lo, 0, Nx - 1)
        I_corr_lab[cy_m, cx_m] = (1.0 - du) * rect_fill[u0, ix_q] + du * rect_fill[
            u0 + 1, ix_q
        ]

    my, mx = np.where(m_up)
    t_lo = np.clip((-0.25 - v_map[my, mx]) / 0.55, 0.0, 1.0)
    w_corr = np.where(
        trim_valid[my, mx], t_lo * t_lo * (3.0 - 2.0 * t_lo), 1.0
    )[:, None]
    res_lab = (1.0 - w_corr) * I_trim_lab[my, mx] + w_corr * I_corr_lab[my, mx]

    if np.any(mold2_valid[my, mx]):
        t_hi = np.clip((d2_map[my, mx] - 1.5 * s) / (3.0 * s), 0.0, 1.0)
        w_m2 = np.where(
            mold2_valid[my, mx],
            1.0 - (t_hi * t_hi * (3.0 - 2.0 * t_hi)),
            0.0,
        )[:, None]
        res_lab = (1.0 - w_m2) * res_lab + w_m2 * I_mold2_lab[my, mx]

    lab_rep = lab_orig.copy()
    lab_rep[my, mx] = res_lab

    if has_upper_mold:
        corr_only = m_up & (v_map < -0.45) & (d2_map > 3.5 * s)
    else:
        corr_only = m_up & (v_map < -0.45)
    if np.any(corr_only):
        if has_upper_mold:
            outer_r = (
                (
                    cv2.dilate(
                        corr_only.astype(np.uint8), np.ones((3, 3), np.uint8), 1
                    )
                    > 0
                )
                & (~m_up)
                & up_zone
                & (v_map < -0.35)
                & (d2_map > 2.5 * s)
            )
        else:
            outer_r = (
                (
                    cv2.dilate(
                        corr_only.astype(np.uint8), np.ones((3, 3), np.uint8), 1
                    )
                    > 0
                )
                & (~m_up)
                & up_zone
                & (v_map < -0.35)
            )
        if np.any(outer_r):
            ref_blur = cv2.GaussianBlur(lab_rep, (3, 3), 0.8)
            e_raw = lab_orig - ref_blur
            ok_e = (
                outer_r
                & (e_raw[:, :, 0] >= -1.2)
                & (e_raw[:, :, 0] <= 6.0)
                & (np.abs(e_raw[:, :, 1]) <= 3.0)
                & (np.abs(e_raw[:, :, 2]) <= 3.0)
            )
            if np.any(ok_e):
                e_map = np.zeros_like(lab_orig)
                e_map[ok_e, 0] = np.clip(e_raw[ok_e, 0], -1.0, 4.0)
                e_map[ok_e, 1:] = np.clip(e_raw[ok_e, 1:], -2.0, 2.0)
                sig = max(2.0, 4.0 * s)
                k_g = max(5, int(round(sig * 4.0)) | 1)
                w_g = np.maximum(
                    cv2.GaussianBlur(ok_e.astype(np.float32), (k_g, k_g), sig),
                    1e-4,
                )
                e_smooth = cv2.GaussianBlur(e_map, (k_g, k_g), sig) / w_g[
                    :, :, None
                ]
                dist_in = cv2.distanceTransform(
                    corr_only.astype(np.uint8), cv2.DIST_L2, 3
                )
                decay = (
                    np.exp(-dist_in / max(3.0, 4.5 * s))
                    * corr_only.astype(np.float32)
                )
                lab_rep = np.clip(
                    lab_rep + e_smooth * decay[:, :, None], 0.0, 255.0
                )

        if has_upper_mold:
            flat_c = (
                clean
                & (yy > y_beam_bot + 2.0 * s)
                & (v_map < -0.5)
                & (d2_map > 3.0 * s)
            )
        else:
            flat_c = clean & (yy > y_beam_bot + 2.0 * s) & (v_map < -0.5)
        hp_L = lab_L - cv2.GaussianBlur(lab_L, (3, 3), 0.8)
        sig_n = (
            float(np.clip(1.4826 * np.median(np.abs(hp_L[flat_c])), 0.0, 1.0))
            if np.any(flat_c)
            else 0.4
        )
        if sig_n > 0.15:
            rng = np.random.default_rng(2026)
            noise_L = rng.normal(
                0.0, sig_n, size=int(np.count_nonzero(corr_only))
            ).astype(np.float32)
            lab_rep[corr_only, 0] = np.clip(
                lab_rep[corr_only, 0] + noise_L, 0.0, 255.0
            )

    rep_bgr = cv2.cvtColor(
        np.clip(lab_rep, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    repaired[my, mx] = rep_bgr[my, mx]

    global _LAST_NEWPATH_HEALTH
    h_med = float(np.median(h_trim_map[m_up])) if np.any(m_up) else float("nan")
    h_over_s = float(h_med / s) if np.isfinite(h_med) and s > 0 else float("nan")
    _LAST_NEWPATH_HEALTH = {
        "has_upper_mold": bool(has_upper_mold),
        "h_trim_med_px": h_med,
        "h_trim_over_s": h_over_s,
        "h_trim_ok": bool(np.isfinite(h_over_s) and 6.0 <= h_over_s <= 11.0),
        "a_t": float(a_t),
        "b_t": float(b_t),
        "m_up_px": int(np.count_nonzero(m_up)),
    }
    print(
        f"[NEWPATH3] has_upper_mold={has_upper_mold} median(h_trim)={h_med:.2f}px "
        f"h/s={h_over_s:.2f} ok={_LAST_NEWPATH_HEALTH['h_trim_ok']} a_t={a_t:.4f} b_t={b_t:.2f}"
    )

    return repaired.astype(np.uint8), (m_up.astype(np.uint8) * 255)
