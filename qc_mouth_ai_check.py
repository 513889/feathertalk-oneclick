# -*- coding: utf-8 -*-
"""成片嘴區 AI 數據檢查：色偏（黃嘴）＋相對清晰度。

輸入優先：
1) 最新 delivery/{trial|prod}/{老師}/*/C_1080p25.mp4 + 同 job 的 A（若無則用 teachers 載體）
2) 或直接給 --c / --a

通過條件（可調）：
- 嘴區 LAB b 通道 |C-A| 均值 < max_abs_b
- 嘴區 LAB a 通道 |C-A| 均值 < max_abs_a
- 下巴下緣（脖子接縫帶）|C-A| b < max_neck_b
- C 嘴區 Laplacian 清晰度不得低於 A 嘴區的 min_sharp_ratio
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULTS = {
    "max_abs_b": 3.5,
    "max_abs_a": 3.0,
    "max_neck_b": 2.8,
    "min_sharp_ratio": 0.55,
    "sample_times": (1.5, 3.0, 5.0, 8.0, 12.0),
}


def _ffmpeg_frame(mp4: Path, t: float, out_jpg: Path) -> bool:
    try:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-ss", f"{t:.3f}",
                "-i", str(mp4),
                "-frames:v", "1",
                str(out_jpg),
            ],
            check=True,
            timeout=60,
        )
        return out_jpg.exists() and out_jpg.stat().st_size > 0
    except Exception:
        return False


def _mouth_rois(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    mouth = img[int(h * 0.48) : int(h * 0.62), int(w * 0.38) : int(w * 0.62)]
    neck = img[int(h * 0.60) : int(h * 0.70), int(w * 0.40) : int(w * 0.60)]
    cheek = img[int(h * 0.40) : int(h * 0.50), int(w * 0.28) : int(w * 0.38)]
    return {"mouth": mouth, "neck": neck, "cheek": cheek}


def _lab_mean(bgr: np.ndarray) -> np.ndarray:
    if bgr is None or bgr.size == 0:
        return np.zeros(3, np.float64)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    return lab.reshape(-1, 3).mean(axis=0)


def _lap_var(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def latest_delivery_bundle(teacher: str) -> dict[str, Path] | None:
    base = ROOT / "delivery"
    cands: list[Path] = []
    for mode in ("trial", "prod"):
        d = base / mode / teacher
        if d.exists():
            cands.extend([p for p in d.iterdir() if p.is_dir()])
    if not cands:
        return None
    newest = max(cands, key=lambda p: p.stat().st_mtime)
    c = newest / "C_1080p25.mp4"
    if not c.exists():
        return None
    # job id 藏在資料夾名：{stamp}_{job_id}
    name = newest.name
    job_id = name.split("_", 2)[-1] if name.count("_") >= 2 else ""
    # stamp is YYYYMMDD_HHMMSS → after first two underscores join rest
    parts = name.split("_")
    job_id = "_".join(parts[2:]) if len(parts) >= 3 else name
    job_dir = ROOT / "jobs" / job_id
    a = job_dir / "A_carrier_extended_1080p25.mp4"
    if not a.exists():
        # fallback: teacher active carrier
        a = ROOT / "teachers" / teacher / "A_carrier.mp4"
    return {"folder": newest, "C": c, "A": a, "job_dir": job_dir}


def evaluate_pair(c_mp4: Path, a_mp4: Path, **kwargs: Any) -> dict[str, Any]:
    cfg = {**DEFAULTS, **kwargs}
    times = list(cfg["sample_times"])
    deltas_b: list[float] = []
    deltas_a: list[float] = []
    neck_b: list[float] = []
    sharp_c: list[float] = []
    sharp_a: list[float] = []
    used = 0
    with tempfile.TemporaryDirectory(prefix="ft_mouth_qc_") as tmp:
        td = Path(tmp)
        for i, t in enumerate(times):
            jc = td / f"c_{i}.jpg"
            ja = td / f"a_{i}.jpg"
            if not (_ffmpeg_frame(c_mp4, t, jc) and _ffmpeg_frame(a_mp4, t, ja)):
                continue
            ic = cv2.imread(str(jc))
            ia = cv2.imread(str(ja))
            if ic is None or ia is None:
                continue
            rc = _mouth_rois(ic)
            ra = _mouth_rois(ia)
            lc, la = _lab_mean(rc["mouth"]), _lab_mean(ra["mouth"])
            nc, na = _lab_mean(rc["neck"]), _lab_mean(ra["neck"])
            deltas_b.append(float(lc[2] - la[2]))
            deltas_a.append(float(lc[1] - la[1]))
            neck_b.append(float(nc[2] - na[2]))
            sharp_c.append(_lap_var(rc["mouth"]))
            sharp_a.append(_lap_var(ra["mouth"]))
            used += 1

    if used < 2:
        return {
            "ok": False,
            "reason": f"有效取樣不足（{used}）",
            "samples": used,
            "checked_at": datetime.now().isoformat(timespec="seconds"),
            "c": str(c_mp4),
            "a": str(a_mp4),
        }

    mean_abs_b = float(np.mean(np.abs(deltas_b)))
    mean_abs_a = float(np.mean(np.abs(deltas_a)))
    mean_abs_neck_b = float(np.mean(np.abs(neck_b)))
    mean_sharp_c = float(np.mean(sharp_c))
    mean_sharp_a = float(np.mean(sharp_a)) + 1e-6
    sharp_ratio = mean_sharp_c / mean_sharp_a

    fails: list[str] = []
    if mean_abs_b > float(cfg["max_abs_b"]):
        fails.append(f"嘴區黃偏 |Δb|={mean_abs_b:.2f}>{cfg['max_abs_b']}")
    if mean_abs_a > float(cfg["max_abs_a"]):
        fails.append(f"嘴區紅偏 |Δa|={mean_abs_a:.2f}>{cfg['max_abs_a']}")
    if mean_abs_neck_b > float(cfg["max_neck_b"]):
        fails.append(f"下巴脖子接縫 |Δb|={mean_abs_neck_b:.2f}>{cfg['max_neck_b']}")
    if sharp_ratio < float(cfg["min_sharp_ratio"]):
        fails.append(f"嘴區過糊 sharp_ratio={sharp_ratio:.2f}<{cfg['min_sharp_ratio']}")

    return {
        "ok": len(fails) == 0,
        "fails": fails,
        "reason": "通過" if not fails else "；".join(fails),
        "samples": used,
        "mean_abs_delta_lab_b": round(mean_abs_b, 3),
        "mean_abs_delta_lab_a": round(mean_abs_a, 3),
        "mean_abs_neck_delta_b": round(mean_abs_neck_b, 3),
        "mouth_sharp_C": round(mean_sharp_c, 2),
        "mouth_sharp_A": round(mean_sharp_a, 2),
        "sharp_ratio_C_over_A": round(sharp_ratio, 3),
        "thresholds": {
            "max_abs_b": cfg["max_abs_b"],
            "max_abs_a": cfg["max_abs_a"],
            "max_neck_b": cfg["max_neck_b"],
            "min_sharp_ratio": cfg["min_sharp_ratio"],
        },
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "c": str(c_mp4),
        "a": str(a_mp4),
    }


def check_teacher(teacher: str, out_json: Path | None = None) -> dict[str, Any]:
    bundle = latest_delivery_bundle(teacher)
    if not bundle:
        # fallback: newest job with C
        jobs = sorted((ROOT / "jobs").glob("auto_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        hit = None
        for j in jobs:
            c = j / "C_1080p25.mp4"
            a = j / "A_carrier_extended_1080p25.mp4"
            if c.exists() and a.exists():
                # crude: teacher hash embedded; accept first recent with both
                hit = {"C": c, "A": a, "folder": j}
                break
        if not hit:
            res = {
                "ok": False,
                "teacher": teacher,
                "reason": "找不到可檢查的 C/A 成片",
                "checked_at": datetime.now().isoformat(timespec="seconds"),
            }
            if out_json:
                out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            return res
        res = evaluate_pair(hit["C"], hit["A"])
        res["teacher"] = teacher
        res["bundle"] = str(hit["folder"])
    else:
        if not bundle["A"].exists():
            res = {
                "ok": False,
                "teacher": teacher,
                "reason": f"找不到對照 A：{bundle['A']}",
                "c": str(bundle["C"]),
                "checked_at": datetime.now().isoformat(timespec="seconds"),
            }
        else:
            res = evaluate_pair(bundle["C"], bundle["A"])
            res["teacher"] = teacher
            res["bundle"] = str(bundle["folder"])
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="FeatherTalk 嘴區 AI 數據檢查")
    ap.add_argument("--teacher", required=True, help="老師顯示名，如 正光老師")
    ap.add_argument("--out", default="", help="結果 json 路徑")
    ap.add_argument("--c", default="", help="直接指定 C mp4")
    ap.add_argument("--a", default="", help="直接指定 A mp4")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "qc_mouth" / f"{args.teacher}_latest.json"
    if args.c and args.a:
        res = evaluate_pair(Path(args.c), Path(args.a))
        res["teacher"] = args.teacher
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        res = check_teacher(args.teacher, out_json=out)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
