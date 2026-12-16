# -*- coding: utf-8 -*-
"""還原 wall_p2_phaselock + repair_wall_region（P1 保留 + P2 PHASELOCK）。"""
from pathlib import Path

path = Path(__file__).resolve().parent / "universal_erase_rule.py"
text = path.read_text(encoding="utf-8")

start = text.find("def wall_p2_phaselock(")
end = text.find("def repair_non_wall_branches(")
if start < 0 or end < 0:
    raise SystemExit(f"markers missing start={start} end={end}")

block = r'''def wall_p2_phaselock(
    frame: np.ndarray,
    out: np.ndarray,
    target_m: np.ndarray,
    wall_region: np.ndarray,
    pool: np.ndarray,
    filled_by_col: np.ndarray,
    s: float,
    x_wall_end: int,
) -> tuple[np.ndarray, list[dict]]:
    """WALL_P2_PHASELOCK：雙翼暗溝次像素＋透視整數條數＋鄰近波形融合（通用規則）。"""
    global _LAST_WALL_P2_INFO
    H, W = frame.shape[:2]
    infos: list[dict] = []

    # 1) 封閉 target_m 內部被完全包圍的微小字間孤島（不外擴外緣）
    inv_m = ((target_m == 0) & wall_region).astype(np.uint8)
    n_isl, lbl_isl, st_isl, _ = cv2.connectedComponentsWithStats(inv_m, connectivity=4)
    max_isl_area = max(30, int(round(450 * s * s)))
    for i in range(1, n_isl):
        ix, iy, iw, ih, ia = st_isl[i]
        if ia <= max_isl_area and ix > 0 and iy > 0 and (ix + iw) < W and (iy + ih) < H:
            target_m[lbl_isl == i] = 1

    # 2) 3 通道 Lab 低頻背景 low_lab 與零均值高頻 hp_lab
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

    col_cnt = np.sum(pool_w, axis=0)
    col_ok = col_cnt >= max(15, int(round(25 * s)))
    prof_hp = np.zeros((W, 3), dtype=np.float32)
    for c in range(3):
        prof_hp[:, c] = np.where(
            col_ok,
            np.sum(hp_lab[:, :, c] * pool_w, axis=0) / np.maximum(col_cnt, 1),
            0.0,
        )

    def _detect_clean_troughs(prof_L, x_a, x_b, ok_mask, s_val):
        x_a, x_b = max(1, int(x_a)), min(W - 2, int(x_b))
        if x_b - x_a < max(8, int(round(10 * s_val))):
            return np.array([], dtype=np.float32)
        sm = prof_L.copy()
        sm[1:-1] = 0.25 * prof_L[:-2] + 0.50 * prof_L[1:-1] + 0.25 * prof_L[2:]
        valid_vals = sm[x_a:x_b][ok_mask[x_a:x_b]]
        if valid_vals.size < 6:
            return np.array([], dtype=np.float32)
        thr = -0.15 * float(np.std(valid_vals))
        cands = []
        for x in range(x_a, x_b):
            if ok_mask[x - 1] and ok_mask[x] and ok_mask[x + 1]:
                if sm[x] <= sm[x - 1] and sm[x] < sm[x + 1] and sm[x] < thr:
                    cands.append((float(sm[x]), x))
        cands.sort(key=lambda t: t[0])
        min_sep = max(4.0, 5.0 * s_val)
        picked = []
        for _, x in cands:
            if all(abs(x - px) >= min_sep for px in picked):
                picked.append(x)
        picked.sort()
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
            if not (4.2 * s_val <= (tb - ta) <= 22.0 * s_val):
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

    unresolved = (target_m > 0) & (~filled_by_col)
    dirty_cols = np.where(np.any(unresolved, axis=0))[0]
    flank_w = int(round(68 * s))
    w_ref = max(3, int(round(5 * s)))
    N_BINS = 64
    segments = (
        np.split(dirty_cols, np.where(np.diff(dirty_cols) > 1)[0] + 1)
        if dirty_cols.size
        else []
    )

    for seg in segments:
        if seg.size == 0:
            continue
        x0, x1 = int(seg[0]), int(seg[-1])
        seg_m = np.zeros_like(unresolved)
        seg_m[:, x0 : x1 + 1] = unresolved[:, x0 : x1 + 1]

        tr_L = _detect_clean_troughs(prof_hp[:, 0], x0 - flank_w, x0, col_ok, s)
        tr_R = _detect_clean_troughs(
            prof_hp[:, 0], x1 + 1, min(x_wall_end, x1 + 1 + flank_w), col_ok, s
        )
        use_L = tr_L[-4:] if tr_L.size >= 2 else np.array([], dtype=np.float32)
        use_R = tr_R[:4] if tr_R.size >= 2 else np.array([], dtype=np.float32)

        p_L = float(np.median(np.diff(use_L))) if use_L.size >= 2 else None
        p_R = float(np.median(np.diff(use_R))) if use_R.size >= 2 else None
        if p_L is None and p_R is None:
            continue
        if p_L is None:
            p_L = float(np.clip(p_R * 1.15, 4.5 * s, 22.0 * s))
        if p_R is None:
            p_R = float(np.clip(p_L * 0.87, 4.5 * s, 22.0 * s))
        if p_R > p_L * 1.12:
            p_R = p_L

        w_L = (
            _extract_wave_lut(use_L, prof_hp, col_ok, s, N_BINS)
            if use_L.size >= 2
            else None
        )
        w_R = (
            _extract_wave_lut(use_R, prof_hp, col_ok, s, N_BINS)
            if use_R.size >= 2
            else None
        )
        if w_L is None and w_R is None:
            continue
        if w_L is None:
            w_L = w_R
        if w_R is None:
            w_R = w_L

        both_sides = (use_L.size >= 2) and (use_R.size >= 2)
        xL0 = float(use_L[-1]) if use_L.size >= 2 else float(x0 - p_L)
        xR0 = float(use_R[0]) if use_R.size >= 2 else float(x1 + p_R)
        xg_lo = min(xL0, float(x0)) - 2.0
        xg_hi = max(xR0, float(x1)) + 2.0
        xg = np.linspace(
            xg_lo, xg_hi, max(64, int(round((xg_hi - xg_lo) * 4.0))) + 1, dtype=np.float32
        )
        dx_g = float(xg[1] - xg[0])
        px_g = np.clip(
            p_L + (p_R - p_L) * (xg - xL0) / max(xR0 - xL0, 1.0), 4.2 * s, 22.0 * s
        )
        inv_p = 1.0 / px_g
        psi_g = np.concatenate(
            ([0.0], np.cumsum(0.5 * (inv_p[:-1] + inv_p[1:]) * dx_g))
        ).astype(np.float32)

        psi_L0 = float(np.interp(xL0, xg, psi_g))
        psi_R0 = float(np.interp(xR0, xg, psi_g))
        n_int = None
        if both_sides:
            n_raw = max(psi_R0 - psi_L0, 0.5)
            n_int = max(1, int(round(n_raw)))
            phi_seg = (np.interp(seg.astype(np.float32), xg, psi_g) - psi_L0) * (
                float(n_int) / n_raw
            )
        elif use_L.size >= 2:
            phi_seg = np.interp(seg.astype(np.float32), xg, psi_g) - psi_L0
        else:
            phi_seg = np.interp(seg.astype(np.float32), xg, psi_g) - psi_R0

        ys_seg = np.unique(np.where(seg_m)[0])
        low_t_map = np.zeros((H, seg.size, 3), dtype=np.float32)
        seg_f = seg_m[:, seg].astype(np.float32)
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
            elif lc.size:
                low_t_map[y] = np.median(low_lab[y, lc[-w_ref:]], axis=0)[None, :]
            elif rc.size:
                low_t_map[y] = np.median(low_lab[y, rc[:w_ref]], axis=0)[None, :]

        k_vy = odd(17 * s)
        den_y = np.maximum(cv2.GaussianBlur(seg_f, (1, k_vy), 0), 1e-3)
        for c in range(3):
            low_t_map[:, :, c] = (
                cv2.GaussianBlur(low_t_map[:, :, c] * seg_f, (1, k_vy), 0) / den_y
            )

        for j, x in enumerate(seg):
            ys_x = np.where(seg_m[:, x])[0]
            if ys_x.size == 0:
                continue
            ph = float(phi_seg[j] % 1.0) * N_BINS
            b0 = int(np.floor(ph)) % N_BINS
            b1 = (b0 + 1) % N_BINS
            fr = ph - np.floor(ph)
            t_x = float(np.clip((x - x0) / max(float(x1 - x0), 1.0), 0.0, 1.0))
            w_col = (1.0 - t_x) * ((1.0 - fr) * w_L[b0] + fr * w_L[b1]) + t_x * (
                (1.0 - fr) * w_R[b0] + fr * w_R[b1]
            )
            for c in range(3):
                lab_out[ys_x, x, c] = np.clip(
                    low_t_map[ys_x, j, c] + w_col[c], 0.0, 255.0
                )

        infos.append(
            {
                "x0": x0,
                "x1": x1,
                "p_L": round(float(p_L), 3),
                "p_R": round(float(p_R), 3),
                "n_int": int(n_int) if n_int is not None else None,
                "both_sides": bool(both_sides),
            }
        )

    # 4) 僅對 Lab L 做小半徑各向異性邊界殘差銜接
    k3 = np.ones((3, 3), np.uint8)
    outer = (cv2.dilate(target_m, k3, 1) > 0) & (target_m == 0) & wall_region
    inner = (target_m - cv2.erode(target_m, k3, 1)) > 0
    if np.any(outer) and np.any(inner):
        r_b = max(3, int(round(4 * s)))
        k_xy = (odd(2 * r_b + 1), odd(3 * r_b + 1))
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
        out_L = cv2.boxFilter(
            lab[:, :, 0] * outer.astype(np.float32), -1, (3, 3), normalize=False
        ) / np.maximum(
            cv2.boxFilter(outer.astype(np.float32), -1, (3, 3), normalize=False), 1e-3
        )
        e_ring = np.zeros((H, W), dtype=np.float32)
        e_ring[inner] = np.clip(out_L[inner] - lab_out[inner, 0], -12.0, 12.0)
        w_sm = np.maximum(
            cv2.GaussianBlur(
                inner.astype(np.float32), k_xy, 0.35 * r_b, sigmaY=0.8 * r_b
            ),
            1e-3,
        )
        lab_out[:, :, 0] = np.clip(
            lab_out[:, :, 0]
            + (cv2.GaussianBlur(e_ring, k_xy, 0.35 * r_b, sigmaY=0.8 * r_b) / w_sm)
            * decay,
            0.0,
            255.0,
        )

    repaired_wall = cv2.cvtColor(
        np.clip(lab_out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    out2 = np.where(target_m[:, :, None] > 0, repaired_wall, frame)
    _LAST_WALL_P2_INFO = infos
    return out2.astype(np.uint8), infos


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
        print("[WALL_P2_PHASELOCK]", p2_infos, flush=True)
    return repaired.astype(np.uint8), target_m


'''

path.write_text(text[:start] + block + text[end:], encoding="utf-8")
print("restored", path)
