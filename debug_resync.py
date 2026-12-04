# -*- coding: utf-8 -*-
from pathlib import Path
from media_utils import check_sync_gate, check_sync_gate_with_auto_resync, resync_av_by_lag

p = Path(r"D:\AI_Experiments\feathertalk_oneclick\teachers\正墩老師\A_train.mp4")
print("exists", p.exists(), p.stat().st_size if p.exists() else 0)
g = check_sync_gate(p)
print("gate1", g)
lag = int(g["best_lag_frames"])
tmp = p.with_name("A_train_debug_resync.mp4")
resync_av_by_lag(p, lag, tmp)
g_same = check_sync_gate(tmp)
print("after_same_dir_lag", lag, g_same)
tmp2 = p.with_name("A_train_debug_resync_inv.mp4")
resync_av_by_lag(p, -lag, tmp2)
g_inv = check_sync_gate(tmp2)
print("after_inv_lag", -lag, g_inv)
g2, p2 = check_sync_gate_with_auto_resync(p)
print("auto", g2)
