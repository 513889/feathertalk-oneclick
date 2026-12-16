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
