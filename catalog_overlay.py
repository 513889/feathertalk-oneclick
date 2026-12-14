# -*- coding: utf-8 -*-
"""集數感字卡：左豎主標／副標，右定時橫／直標（可打字或貼圖；支援 UI 拖拉框＋字體）。"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

LogCb = Callable[[str], None]

# UI font id（＝Windows 字型族名）→ 字型檔；含書法／宋楷等可展現漢字之美者
_USER_FONTS = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"
_FONT_FILES: dict[str, list[str]] = {
    # 無襯線
    "Microsoft JhengHei": [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjhbd.ttc"],
    "Microsoft JhengHei Bold": [r"C:\Windows\Fonts\msjhbd.ttc", r"C:\Windows\Fonts\msjh.ttc"],
    "Microsoft YaHei": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"],
    "Noto Sans TC": [
        r"C:\Windows\Fonts\NotoSansTC-VF.ttf",
        r"C:\Windows\Fonts\NotoSansTC-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ],
    "Noto Sans HK": [r"C:\Windows\Fonts\NotoSansHK-VF.ttf"],
    "华文细黑": [r"C:\Windows\Fonts\STXIHEI.TTF"],
    "汉仪中黑 197": [r"C:\Windows\Fonts\HYZhongHeiTi-197.ttf"],
    "汉仪旗黑-55": [r"C:\Windows\Fonts\旗黑55扩B6字.ttf"],
    # 宋／仿宋／明體
    "Noto Serif TC": [r"C:\Windows\Fonts\NotoSerifTC-VF.ttf"],
    "Noto Serif HK": [r"C:\Windows\Fonts\NotoSerifHK-VF.ttf"],
    "华文宋体": [r"C:\Windows\Fonts\STSONG.TTF"],
    "华文中宋": [r"C:\Windows\Fonts\STZHONGS.TTF"],
    "华文仿宋": [r"C:\Windows\Fonts\STFANGSO.TTF"],
    "仿宋": [r"C:\Windows\Fonts\simfang.ttf"],
    "宋体": [r"C:\Windows\Fonts\simsun.ttc"],
    "新細明體": [r"C:\Windows\Fonts\mingliu.ttc"],
    "MingLiU": [r"C:\Windows\Fonts\mingliu.ttc", r"C:\Windows\Fonts\mingliub.ttc"],
    "方正粗黑宋简体": [r"C:\Windows\Fonts\方正粗黑宋简体.ttf"],
    # 楷／行／書法
    "DFKai-SB": [r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\kaiu.ttc"],
    "標楷體": [r"C:\Windows\Fonts\kaiu.ttf"],
    "华文楷体": [r"C:\Windows\Fonts\STKAITI.TTF"],
    "楷体": [r"C:\Windows\Fonts\simkai.ttf"],
    "华文行楷": [r"C:\Windows\Fonts\STXINGKA.TTF"],
    "華康特粗楷體": [r"C:\Windows\Fonts\特粗楷體.TTC"],
    "方正舒体": [r"C:\Windows\Fonts\FZSTK.TTF"],
    "方正姚体": [r"C:\Windows\Fonts\FZYTK.TTF"],
    "Hanyi Senty Tang 汉仪新蒂唐朝体": [r"C:\Windows\Fonts\SentyTang.ttf"],
    "Hanyi Senty Wen 汉仪新蒂文徵明體": [r"C:\Windows\Fonts\SentyWEN2017 (1).ttf"],
    "蔡云汉硬笔行书繁书法字体": [r"C:\Windows\Fonts\蔡云汉.ttf"],
    # 展示／海報
    "華康海報單框體-W9": [r"C:\Windows\Fonts\海報單框體w9.ttf"],
    "华康圆体W7(P)": [str(_USER_FONTS / "华康圆体W7(P).ttf")],
    "新蒂黑板报": [r"C:\Windows\Fonts\SentyChalk.ttf"],
    "Segoe UI": [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"],
}


@dataclass
class CatalogTitles:
    left_main: str = ""
    left_sub: str = ""
    right_title: str = ""
    right_start_sec: float = 0.0
    right_end_sec: float | None = None  # None = 播到結束
    # 右標節奏：每隔 interval 秒出現一次，每次顯示 show 秒；interval<=0 表示區間內常駐
    right_interval_sec: float = 0.0
    right_show_sec: float = 3.0
    left_main_image: Path | None = None
    left_sub_image: Path | None = None
    right_title_image: Path | None = None
    # UI 拖拉框＋字體（相對 1080p 百分比／像素）
    layout: dict[str, Any] = field(default_factory=dict)


def _right_title_visible(titles: CatalogTitles, t_sec: float) -> bool:
    t1 = titles.right_start_sec
    t2 = titles.right_end_sec if titles.right_end_sec is not None else 1e9
    if t_sec < t1 or t_sec > t2:
        return False
    interval = float(titles.right_interval_sec or 0.0)
    if interval <= 0:
        return True
    show = max(0.2, float(titles.right_show_sec or 3.0))
    show = min(show, interval)  # 顯示時長不可超過週期
    phase = (t_sec - t1) % interval
    return phase < show


def _find_font(preferred: str | None = None) -> str | None:
    if preferred:
        for p in _FONT_FILES.get(preferred, []):
            if Path(p).exists():
                return p
        # 也接受直接路徑
        if preferred and Path(preferred).exists():
            return preferred
    candidates = [
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\STKAITI.TTF",
        r"C:\Windows\Fonts\STXINGKA.TTF",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def _load_truetype(font_path: str, font_size: int) -> Any:
    """載入字型；可變字重（VF）優先切到 Regular，避免標題過細。"""
    from PIL import ImageFont

    font = ImageFont.truetype(font_path, max(8, int(font_size)))
    # 1) 具名字重
    try:
        names = list(font.get_variation_names() or [])
    except Exception:
        names = []
    if names:
        for want in (b"Regular", b"Medium", "Regular", "Medium"):
            if want in names:
                try:
                    font.set_variation_by_name(want)
                    return font
                except Exception:
                    pass
    # 2) 軸值（wght≈400/500）
    try:
        axes = font.get_variation_axes()
    except Exception:
        axes = None
    if axes:
        try:
            vals: list[float] = []
            for ax in axes:
                nm = ax.get("name", b"")
                is_weight = nm in (b"Weight", b"wght") or (
                    isinstance(nm, str) and nm.lower() in ("weight", "wght")
                )
                if is_weight:
                    lo = float(ax.get("minimum", 200))
                    hi = float(ax.get("maximum", 900))
                    vals.append(max(lo, min(hi, 400.0)))
                else:
                    vals.append(float(ax.get("default", ax.get("minimum", 0))))
            font.set_variation_by_axes(vals)
        except Exception:
            pass
    return font


def _glyph_has_ink(font: Any, ch: str, *, size: int = 64) -> bool:
    """判斷字型是否畫得出該字（缺字／.notdef 會接近空白）。"""
    if not ch or ch in ("\n", "\r", "\t"):
        return True
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return True
    im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(im)
    try:
        draw.text((4, 4), ch, font=font, fill=255)
    except Exception:
        return False
    return any(p > 8 for p in im.getdata())


def _font_stack(preferred: str | None) -> list[str]:
    """主字型＋繁體保底（正黑／標楷），逐字缺字時換下一支。"""
    stack: list[str] = []
    for name in (
        preferred,
        "Microsoft JhengHei Bold",
        "Microsoft JhengHei",
        "標楷體",
        "DFKai-SB",
        "新細明體",
        "Noto Serif TC",
        "Noto Sans TC",
    ):
        if name and name not in stack:
            stack.append(name)
    return stack


def _prepare_font_faces(preferred: str | None, font_size: int) -> list[Any]:
    faces: list[Any] = []
    seen: set[str] = set()
    for name in _font_stack(preferred):
        path = _find_font(name)
        if not path or path in seen:
            continue
        seen.add(path)
        try:
            faces.append(_load_truetype(path, font_size))
        except Exception:
            continue
    return faces


def _pick_face(faces: list[Any], ch: str) -> Any | None:
    if not faces:
        return None
    for face in faces:
        if _glyph_has_ink(face, ch):
            return face
    return faces[0]


def _hex_to_rgb(color: str, fallback: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    s = (color or "").strip()
    if s.startswith("#") and len(s) == 7:
        try:
            return int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
        except ValueError:
            return fallback
    return fallback


def _box(layout: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    if not layout:
        return None
    b = layout.get(key)
    return b if isinstance(b, dict) else None


def _resolve_orient(box: dict[str, Any] | None, default_vertical: bool) -> bool:
    if not box:
        return default_vertical
    o = str(box.get("orient") or "auto").lower()
    if o in ("vertical", "v", "直書"):
        return True
    if o in ("horizontal", "h", "橫書"):
        return False
    try:
        return float(box.get("h", 0)) > float(box.get("w", 0)) * 1.15
    except Exception:
        return default_vertical


def _box_px(box: dict[str, Any] | None, w: int, h: int, defaults: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    dx, dy, dw, dh = defaults
    if box:
        try:
            dx = float(box.get("x", dx))
            dy = float(box.get("y", dy))
            dw = float(box.get("w", dw))
            dh = float(box.get("h", dh))
        except Exception:
            pass
    x = int(max(0, min(w - 1, round(dx * w))))
    y = int(max(0, min(h - 1, round(dy * h))))
    bw = int(max(8, min(w - x, round(dw * w))))
    bh = int(max(8, min(h - y, round(dh * h))))
    return x, y, bw, bh


def _font_size(box: dict[str, Any] | None, h: int, fallback_div: int) -> int:
    if box and box.get("size") is not None:
        try:
            # UI 以 1080p 像素存；依實際高度縮放
            return max(12, int(round(float(box["size"]) * (h / 1080.0))))
        except Exception:
            pass
    return max(14, h // max(1, fallback_div))


def _tracking_px(box: dict[str, Any] | None, h: int) -> int:
    if not box:
        return 0
    try:
        return max(0, int(round(float(box.get("tracking") or 0) * (h / 1080.0))))
    except Exception:
        return 0


def _tokenize_vertical_runs(text: str) -> list[tuple[str, str]]:
    """將直書字串拆為單字與括號橫排群組，例如 '講義(四)' -> [('char','講'),('char','義'),('paren','(四)')]。"""
    clean = "".join(ch for ch in text if ch not in ("\n", "\r", " ", "\t"))
    runs: list[tuple[str, str]] = []
    pos = 0
    for m in re.finditer(r"[(\uff08]([^)\uff09]{1,4})[)\uff09]", clean):
        if m.start() > pos:
            for ch in clean[pos : m.start()]:
                runs.append(("char", ch))
        runs.append(("paren", f"({m.group(1)})"))
        pos = m.end()
    if pos < len(clean):
        for ch in clean[pos:]:
            runs.append(("char", ch))
    return runs


def _draw_outline_glyph(
    draw: Any,
    px: int,
    py: int,
    ch: str,
    font: Any,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] | None,
    radius: int,
) -> None:
    if outline is not None and radius > 0:
        r = radius
        for dx, dy in (
            (-r, 0), (r, 0), (0, -r), (0, r),
            (-r, -r), (r, r), (-r, r), (r, -r),
        ):
            draw.text((px + dx, py + dy), ch, font=font, fill=outline)
    draw.text((px, py), ch, font=font, fill=color)


def _draw_vertical_text(
    canvas: np.ndarray,
    text: str,
    *,
    x: int,
    y0: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] | None,
    font_size: int,
    font_name: str | None = None,
    max_h: int | None = None,
    tracking: int = 0,
) -> None:
    if not text:
        return
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    faces = _prepare_font_faces(font_name, font_size)
    if not faces:
        return
    runs = _tokenize_vertical_runs(text)
    if not runs:
        return
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    cur_y = float(y0)
    limit = float(y0 + max_h) if max_h else 1e9
    gap = max(0, int(tracking))
    cell_h = int(round(font_size * 1.08)) + gap
    outline_r = max(2, int(round(font_size * 0.05)))

    for kind, val in runs:
        if cur_y + font_size > limit:
            break
        cy = cur_y + font_size * 0.5
        if kind == "char":
            font = _pick_face(faces, val)
            if font is None:
                continue
            bb = draw.textbbox((0, 0), val, font=font)
            px = int(round(x - (bb[0] + bb[2]) / 2.0))
            py = int(round(cy - (bb[1] + bb[3]) / 2.0))
            _draw_outline_glyph(draw, px, py, val, font, color, outline, outline_r)
        else:
            # 括號群組（如 (四)）採單行左右橫排，水平置中於直欄軸線 x
            sub_size = max(12, int(round(font_size * 0.68)))
            max_cluster_w = max(font_size, int(round(font_size * 1.35)))
            layout_items: list[tuple[str, Any, tuple[int, int, int, int], int]] = []
            total_w = 0
            while True:
                sub_faces = _prepare_font_faces(font_name, sub_size)
                pad = max(1, sub_size // 12)
                layout_items = []
                total_w = 0
                for idx_c, ch in enumerate(val):
                    sf = _pick_face(sub_faces, ch)
                    if sf is None:
                        continue
                    bb = draw.textbbox((0, 0), ch, font=sf)
                    cw = max(1, bb[2] - bb[0])
                    layout_items.append((ch, sf, bb, cw))
                    total_w += cw + (pad if idx_c < len(val) - 1 else 0)
                if total_w <= max_cluster_w or sub_size <= 12:
                    break
                sub_size -= 1
            sub_r = max(1, int(round(sub_size * 0.06)))
            cursor_x = x - total_w / 2.0
            pad = max(1, sub_size // 12)
            for idx_c, (ch, sf, bb, cw) in enumerate(layout_items):
                px = int(round(cursor_x - bb[0]))
                py = int(round(cy - (bb[1] + bb[3]) / 2.0))
                _draw_outline_glyph(draw, px, py, ch, sf, color, outline, sub_r)
                cursor_x += cw + (pad if idx_c < len(layout_items) - 1 else 0)
        cur_y += cell_h
    canvas[:, :, :] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _draw_horizontal_text(
    canvas: np.ndarray,
    text: str,
    *,
    x: int,
    y: int,
    max_w: int,
    max_h: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] | None,
    font_size: int,
    font_name: str | None = None,
    align: str = "center",
    tracking: int = 0,
) -> None:
    if not text:
        return
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    # 橫書：逐字＋字間距；缺繁體字形時自動改用標楷／正黑保底
    size = max(10, int(font_size))
    gap = max(0, int(tracking))
    chars = [ch for ch in text if ch not in ("\n", "\r")]
    if not chars:
        return
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)

    def _measure(faces: list[Any]) -> tuple[int, int, list[Any]]:
        widths: list[int] = []
        max_th = 0
        picked: list[Any] = []
        for ch in chars:
            face = _pick_face(faces, ch)
            picked.append(face)
            if face is None:
                widths.append(0)
                continue
            bb = draw.textbbox((0, 0), ch, font=face)
            widths.append(bb[2] - bb[0])
            max_th = max(max_th, bb[3] - bb[1])
        total = sum(widths) + gap * max(0, len(chars) - 1)
        return total, max_th, picked

    faces = _prepare_font_faces(font_name, size)
    if not faces:
        return
    tw, th, picked = _measure(faces)
    while size > 10 and (tw > max_w or th > max_h):
        size -= 1
        faces = _prepare_font_faces(font_name, size)
        tw, th, picked = _measure(faces)
    if align == "right":
        tx = x + max_w - tw
    elif align == "left":
        tx = x
    else:
        tx = x + (max_w - tw) // 2
    ty = y + max(0, (max_h - th) // 2)
    cursor = tx
    for i, ch in enumerate(chars):
        font = picked[i] if i < len(picked) else _pick_face(faces, ch)
        if font is None:
            continue
        bb = draw.textbbox((0, 0), ch, font=font)
        cw = bb[2] - bb[0]
        if outline is not None:
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                draw.text((cursor + dx, ty + dy), ch, font=font, fill=outline)
        draw.text((cursor, ty), ch, font=font, fill=color)
        cursor += cw + (gap if i < len(chars) - 1 else 0)
    canvas[:, :, :] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _paste_image(canvas: np.ndarray, img_path: Path, x: int, y: int, max_w: int, max_h: int) -> None:
    im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return
    h, w = im.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(canvas.shape[1], x1 + nw), min(canvas.shape[0], y1 + nh)
    roi = canvas[y1:y2, x1:x2]
    patch = im[: y2 - y1, : x2 - x1]
    if patch.shape[2] == 4:
        a = (patch[:, :, 3:4].astype(np.float32) / 255.0)
        bgr = patch[:, :, :3].astype(np.float32)
        roi[:] = (bgr * a + roi.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    else:
        roi[:] = patch


def load_overlay_layout(path: Path | None) -> dict[str, Any]:
    if not path or not Path(path).exists():
        return {}
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def render_titles_on_frame(frame: np.ndarray, titles: CatalogTitles, t_sec: float) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    layout = titles.layout or {}

    # 左豎主標（黃）／副標（白）— 可用 UI 框覆蓋位置／字體
    main_box = _box(layout, "left_main")
    mx, my, mw, mh = _box_px(main_box, w, h, (0.06, 0.08, 0.08, 0.75))
    if titles.left_main_image and titles.left_main_image.exists():
        _paste_image(out, titles.left_main_image, mx, my, mw, mh)
    elif titles.left_main.strip():
        color = _hex_to_rgb((main_box or {}).get("color", "#fbbf24"), (251, 191, 36))
        # UI 存 RGB；OpenCV/PIL draw 用 RGB tuple
        if _resolve_orient(main_box, True):
            _draw_vertical_text(
                out,
                titles.left_main.strip(),
                x=mx + mw // 2,
                y0=my,
                color=color,
                outline=(20, 20, 20),
                font_size=_font_size(main_box, h, 28),
                font_name=(main_box or {}).get("font"),
                max_h=mh,
                tracking=_tracking_px(main_box, h),
            )
        else:
            _draw_horizontal_text(
                out,
                titles.left_main.strip(),
                x=mx,
                y=my,
                max_w=mw,
                max_h=mh,
                color=color,
                outline=(20, 20, 20),
                font_size=_font_size(main_box, h, 28),
                font_name=(main_box or {}).get("font"),
                tracking=_tracking_px(main_box, h),
            )

    sub_box = _box(layout, "left_sub")
    sx, sy, sw, sh = _box_px(sub_box, w, h, (0.02, 0.10, 0.06, 0.70))
    if titles.left_sub_image and titles.left_sub_image.exists():
        _paste_image(out, titles.left_sub_image, sx, sy, sw, sh)
    elif titles.left_sub.strip():
        color = _hex_to_rgb((sub_box or {}).get("color", "#f5f5f5"), (245, 245, 245))
        if _resolve_orient(sub_box, True):
            _draw_vertical_text(
                out,
                titles.left_sub.strip(),
                x=sx + sw // 2,
                y0=sy,
                color=color,
                outline=(10, 10, 10),
                font_size=_font_size(sub_box, h, 36),
                font_name=(sub_box or {}).get("font"),
                max_h=sh,
                tracking=_tracking_px(sub_box, h),
            )
        else:
            _draw_horizontal_text(
                out,
                titles.left_sub.strip(),
                x=sx,
                y=sy,
                max_w=sw,
                max_h=sh,
                color=color,
                outline=(10, 10, 10),
                font_size=_font_size(sub_box, h, 36),
                font_name=(sub_box or {}).get("font"),
                tracking=_tracking_px(sub_box, h),
            )

    # 右定時標題
    if _right_title_visible(titles, t_sec):
        right_box = _box(layout, "right")
        rx, ry, rw, rh = _box_px(right_box, w, h, (0.72, 0.08, 0.24, 0.20))
        if titles.right_title_image and titles.right_title_image.exists():
            _paste_image(out, titles.right_title_image, rx, ry, rw, rh)
        elif titles.right_title.strip():
            color = _hex_to_rgb((right_box or {}).get("color", "#ffe650"), (255, 230, 80))
            if _resolve_orient(right_box, False):
                _draw_vertical_text(
                    out,
                    titles.right_title.strip(),
                    x=rx + rw // 2,
                    y0=ry,
                    color=color,
                    outline=(20, 20, 20),
                    font_size=_font_size(right_box, h, 32),
                    font_name=(right_box or {}).get("font"),
                    max_h=rh,
                    tracking=_tracking_px(right_box, h),
                )
            else:
                _draw_horizontal_text(
                    out,
                    titles.right_title.strip(),
                    x=rx,
                    y=ry,
                    max_w=rw,
                    max_h=rh,
                    color=color,
                    outline=(20, 20, 20),
                    font_size=_font_size(right_box, h, 32),
                    font_name=(right_box or {}).get("font"),
                    align="right" if not right_box else "center",
                    tracking=_tracking_px(right_box, h),
                )
    return out


def apply_catalog_titles(
    src_mp4: Path,
    out_mp4: Path,
    titles: CatalogTitles,
    *,
    log_cb: LogCb | None = None,
) -> Path:
    """把集數感字卡燒進載體（推論前）。"""
    log = log_cb or (lambda m: None)
    has_any = any(
        [
            titles.left_main.strip(),
            titles.left_sub.strip(),
            titles.right_title.strip(),
            titles.left_main_image,
            titles.left_sub_image,
            titles.right_title_image,
        ]
    )
    if not has_any:
        return src_mp4

    cap = cv2.VideoCapture(str(src_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟載體：{src_mp4}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert ff.stdin is not None
    idx = 0
    layout_note = f"；已套 UI 框／字體 {list((titles.layout or {}).keys())}" if titles.layout else ""
    log(f"疊加集數感字卡（左主／副標＋右定時標）{layout_note}…")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / max(fps, 1e-6)
            painted = render_titles_on_frame(frame, titles, t)
            ff.stdin.write(painted.tobytes())
            idx += 1
    finally:
        cap.release()
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.wait(timeout=120)
    if ff.returncode:
        raise RuntimeError(f"字卡影片編碼失敗：ffmpeg exit={ff.returncode}")
    # Raw BGR input contains video only. Restore the source audio after drawing,
    # and retain the BT.709 interpretation of the normalized pipeline footage.
    muxed = out_mp4.with_name(out_mp4.stem + "_av_mux.mp4")
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(out_mp4), "-i", str(src_mp4),
            "-map", "0:v:0", "-map", "1:a:0?", "-c", "copy",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart",
            str(muxed),
        ],
        check=True,
        timeout=600,
    )
    muxed.replace(out_mp4)
    log("字卡已保留原音軌與 BT.709 標記")
    log(f"字卡完成：{out_mp4.name}")
    return out_mp4
